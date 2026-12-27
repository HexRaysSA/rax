//! GDB RSP command handlers.

use std::io::{Read, Write};
use std::net::TcpStream;
use std::time::Duration;

use tracing::debug;

/// x86_64 target description XML for GDB/IDA Pro.
use super::non_stop::NonStopState;
use super::protocol::{
    decode_hex, parse_addr, parse_len, send_empty, send_error, send_ok, send_packet,
};
use super::watchpoints::WatchpointKind;
use super::{GdbChannels, GdbCommand, GdbResponse};
use crate::config::ArchKind;

/// Interrupts the running target and returns the stop that ends its run.
///
/// The target can have stopped by itself a moment before. The interrupt is then
/// answered by a second stop, which no later request may take for its own reply.
/// A query behind the interrupt shows where the stops end.
fn interrupt(channels: &GdbChannels) -> GdbResponse {
    for command in [GdbCommand::Interrupt, GdbCommand::CurrentThread] {
        if channels.cmd_tx.send(command).is_err() {
            return GdbResponse::Error(1);
        }
    }
    let mut stop = None;
    loop {
        match channels.resp_rx.recv() {
            Ok(GdbResponse::Text(_)) | Err(_) => return stop.unwrap_or(GdbResponse::Error(1)),
            Ok(GdbResponse::Exited(code)) => return GdbResponse::Exited(code),
            Ok(response) => {
                stop.get_or_insert(response);
            }
        }
    }
}

/// Wait for a stop response from VMM while also checking for interrupt (`0x03`)
/// from the debugger. Preserves any non-`0x03` bytes read from the TCP stream
/// in `pending` so pipelined client packets are never lost.
pub(super) fn wait_for_stop_or_interrupt(
    stream: &mut TcpStream,
    channels: &GdbChannels,
    pending: &mut Vec<u8>,
) -> std::io::Result<GdbResponse> {
    // Check if an interrupt was already buffered in `pending`.
    if let Some(pos) = pending.iter().position(|&b| b == 0x03) {
        pending.remove(pos);
        debug!("Received buffered interrupt (0x03) during execution");
        return Ok(interrupt(channels));
    }

    // Set stream to non-blocking so we can poll for interrupts
    stream.set_nonblocking(true)?;

    let mut buf = [0u8; 64];
    loop {
        // Check for response from VMM (non-blocking)
        match channels.resp_rx.try_recv() {
            Ok(resp) => {
                stream.set_nonblocking(false)?;
                return Ok(resp);
            }
            Err(std::sync::mpsc::TryRecvError::Empty) => {}
            Err(std::sync::mpsc::TryRecvError::Disconnected) => {
                stream.set_nonblocking(false)?;
                return Ok(GdbResponse::Error(1));
            }
        }

        // Check for incoming data from debugger (0x03 interrupt)
        match stream.read(&mut buf) {
            Ok(0) => {
                stream.set_nonblocking(false)?;
                return Ok(GdbResponse::Error(1));
            }
            Ok(n) => {
                if let Some(pos) = buf[..n].iter().position(|&b| b == 0x03) {
                    // Retain any non-interrupt bytes around the 0x03 byte.
                    pending.extend_from_slice(&buf[..pos]);
                    pending.extend_from_slice(&buf[pos + 1..n]);
                    debug!("Received interrupt (0x03) during execution");
                    stream.set_nonblocking(false)?;
                    return Ok(interrupt(channels));
                }
                // Preserve non-ACK bytes (e.g., pipelined packets) for the main loop.
                for &b in &buf[..n] {
                    if b != b'+' {
                        pending.push(b);
                    }
                }
            }
            Err(e) if e.kind() == std::io::ErrorKind::WouldBlock => {
                std::thread::sleep(Duration::from_millis(1));
            }
            Err(e) => {
                stream.set_nonblocking(false)?;
                return Err(e);
            }
        }
    }
}

/// Handle a GDB RSP command using default all-stop session state.
/// Returns Ok(true) to continue, Ok(false) to disconnect.
pub fn handle_command(
    packet: &str,
    stream: &mut TcpStream,
    channels: &GdbChannels,
) -> std::io::Result<bool> {
    let mut pending = Vec::new();
    let mut non_stop = NonStopState::new();
    let mut cached_arch = None;
    handle_command_stateful(
        packet,
        stream,
        channels,
        &mut pending,
        &mut non_stop,
        &mut cached_arch,
    )
}

/// Handle a GDB RSP command with persistent session state (buffer, `QNonStop`, target arch).
pub(super) fn handle_command_stateful(
    packet: &str,
    stream: &mut TcpStream,
    channels: &GdbChannels,
    pending: &mut Vec<u8>,
    non_stop: &mut NonStopState,
    cached_arch: &mut Option<ArchKind>,
) -> std::io::Result<bool> {
    if let Some(keep) = super::thread_commands::handle(packet, stream, channels, pending, non_stop)?
    {
        return Ok(keep);
    }
    // Get first character (command type)
    let mut characters = packet.chars();
    let cmd = characters.next().unwrap_or(' ');
    let args = characters.as_str();

    match cmd {
        // Read registers
        'g' => {
            channels.cmd_tx.send(GdbCommand::ReadRegisters).ok();
            match channels.resp_rx.recv_timeout(Duration::from_secs(5)) {
                Ok(GdbResponse::Registers(hex)) => {
                    send_packet(stream, &hex)?;
                }
                Ok(GdbResponse::Error(code)) => {
                    send_error(stream, code)?;
                }
                _ => {
                    send_error(stream, 1)?;
                }
            }
        }

        // Write registers
        'G' => {
            let data = match decode_hex(args) {
                Some(d) => d,
                None => {
                    send_error(stream, 1)?;
                    return Ok(true);
                }
            };
            channels.cmd_tx.send(GdbCommand::WriteRegisters(data)).ok();
            match channels.resp_rx.recv_timeout(Duration::from_secs(5)) {
                Ok(GdbResponse::Ok) => send_ok(stream)?,
                _ => send_error(stream, 1)?,
            }
        }

        // Read single register (p<reg_num>)
        'p' => {
            let reg_num = match usize::from_str_radix(args, 16) {
                Ok(n) => n,
                Err(_) => {
                    send_error(stream, 1)?;
                    return Ok(true);
                }
            };
            // We need to get all registers and extract the one requested
            channels.cmd_tx.send(GdbCommand::ReadRegisters).ok();
            match channels.resp_rx.recv_timeout(Duration::from_secs(5)) {
                Ok(GdbResponse::Registers(hex)) => {
                    // Extract the specific register from the full register set
                    if let Some(reg_data) = extract_register(&hex, reg_num) {
                        send_packet(stream, &reg_data)?;
                    } else {
                        send_error(stream, 1)?;
                    }
                }
                _ => {
                    send_error(stream, 1)?;
                }
            }
        }

        // Read memory
        'm' => {
            let parts: Vec<&str> = args.split(',').collect();
            if parts.len() != 2 {
                send_error(stream, 1)?;
                return Ok(true);
            }
            let addr = match parse_addr(parts[0]) {
                Some(a) => a,
                None => {
                    send_error(stream, 1)?;
                    return Ok(true);
                }
            };
            let len = match parse_len(parts[1]) {
                Some(l) => l,
                None => {
                    send_error(stream, 1)?;
                    return Ok(true);
                }
            };

            channels
                .cmd_tx
                .send(GdbCommand::ReadMemory { addr, len })
                .ok();
            match channels.resp_rx.recv_timeout(Duration::from_secs(5)) {
                Ok(GdbResponse::Memory(hex)) => {
                    send_packet(stream, &hex)?;
                }
                Ok(GdbResponse::Error(code)) => {
                    send_error(stream, code)?;
                }
                _ => {
                    send_error(stream, 1)?;
                }
            }
        }

        // Write memory
        'M' => {
            let colon_pos = match args.find(':') {
                Some(p) => p,
                None => {
                    send_error(stream, 1)?;
                    return Ok(true);
                }
            };
            let header = &args[..colon_pos];
            let hex_data = &args[colon_pos + 1..];

            let parts: Vec<&str> = header.split(',').collect();
            if parts.len() != 2 {
                send_error(stream, 1)?;
                return Ok(true);
            }

            let addr = match parse_addr(parts[0]) {
                Some(a) => a,
                None => {
                    send_error(stream, 1)?;
                    return Ok(true);
                }
            };

            let data = match decode_hex(hex_data) {
                Some(d) => d,
                None => {
                    send_error(stream, 1)?;
                    return Ok(true);
                }
            };

            if parse_len(parts[1]) != Some(data.len()) {
                send_error(stream, 1)?;
                return Ok(true);
            }
            channels
                .cmd_tx
                .send(GdbCommand::WriteMemory { addr, data })
                .ok();
            match channels.resp_rx.recv_timeout(Duration::from_secs(5)) {
                Ok(GdbResponse::Ok) => send_ok(stream)?,
                _ => send_error(stream, 1)?,
            }
        }

        // Set/remove breakpoint or watchpoint (Z0/z0, Z1/z1, Z2/z2, Z3/z3, Z4/z4)
        'Z' | 'z' => {
            let parts: Vec<&str> = args.split(',').collect();
            if parts.len() < 2 {
                send_error(stream, 1)?;
                return Ok(true);
            }

            let bp_type = parts[0];
            let addr = match parse_addr(parts[1]) {
                Some(a) => a,
                None => {
                    send_error(stream, 1)?;
                    return Ok(true);
                }
            };

            if bp_type == "0" || bp_type == "1" {
                let req = if cmd == 'Z' {
                    GdbCommand::SetBreakpoint { addr }
                } else {
                    GdbCommand::RemoveBreakpoint { addr }
                };
                channels.cmd_tx.send(req).ok();
            } else if let Some(kind) = WatchpointKind::from_rsp_type(bp_type) {
                let len = parts.get(2).and_then(|s| parse_addr(s)).unwrap_or(1).max(1);
                let req = if cmd == 'Z' {
                    GdbCommand::SetWatchpoint { kind, addr, len }
                } else {
                    GdbCommand::RemoveWatchpoint { kind, addr, len }
                };
                channels.cmd_tx.send(req).ok();
            } else {
                send_empty(stream)?; // Unsupported breakpoint type
                return Ok(true);
            }

            match channels.resp_rx.recv_timeout(Duration::from_secs(5)) {
                Ok(GdbResponse::Ok) => send_ok(stream)?,
                _ => send_error(stream, 1)?,
            }
        }

        // Kill
        'k' => {
            channels.cmd_tx.send(GdbCommand::Kill).ok();
            return Ok(false);
        }

        // Query commands
        'q' => {
            let arch = if args.starts_with("Xfer:features:read:target.xml:") {
                if let Some(a) = *cached_arch {
                    a
                } else {
                    let queried = match super::thread_commands::request(
                        channels,
                        GdbCommand::QueryTargetArch,
                    ) {
                        Ok(GdbResponse::TargetArch(a)) => a,
                        _ => ArchKind::X86_64,
                    };
                    *cached_arch = Some(queried);
                    queried
                }
            } else {
                cached_arch.unwrap_or(ArchKind::X86_64)
            };
            super::queries::handle_query_for_arch(args, stream, arch)?;
        }

        // Unknown command
        _ => {
            debug!(cmd = %cmd, "Unknown GDB command");
            send_empty(stream)?;
        }
    }

    Ok(true)
}

/// Extract a single register from the full register hex string.
/// Returns "xxxxxxxx..." for 64-bit regs (0-16), "xxxx" for 32-bit (17-23)
fn extract_register(hex: &str, reg_num: usize) -> Option<String> {
    let (offset, width) = super::x86_registers::location(reg_num)?;
    hex.get(offset * 2..(offset + width) * 2)
        .map(str::to_string)
}
