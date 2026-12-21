//! GDB Remote Serial Protocol server for `rax-user` processes (Linux, Darwin, Windows).
//!
//! Exposes every live guest thread (`TID`) as a GDB RSP thread (`qfThreadInfo`,
//! `qsThreadInfo`, `qC`, `Hg`, `Hc`, `T`), serves multi-architecture `target.xml`
//! (`x86_64`, `aarch64`, `riscv64`, `arm32`), supports memory read/write (`m`/`M`),
//! register read/write (`g`/`G`/`P`), software breakpoints (`Z0`/`z0`), single-step
//! (`s`), continue (`c`/`vCont`), `QNonStop:0|1` + `vStopped`, and Ctrl-C (`0x03`).
//!
//! This module is intentionally independent of the `debug` Cargo feature so
//! `rax-user --gdb <PORT>` works in every build configuration.

use std::collections::{HashSet, VecDeque};
use std::fmt::Write as _;
use std::io::{self, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Duration;

use rax_core::guest::ArchKind;

pub use rax_user_cpu::debug::{UserDebugRunResult, UserDebugTarget};

/// Generate a compact, well-formed GDB RSP `target.xml` for `arch`.
pub fn user_target_xml(arch: ArchKind) -> String {
    let mut xml = String::from("<?xml version=\"1.0\"?>\n<target version=\"1.0\">\n");
    match arch {
        ArchKind::X86_64 => {
            xml.push_str("  <architecture>i386:x86-64</architecture>\n");
            xml.push_str("  <feature name=\"org.gnu.gdb.i386.core\">\n");
            for (name, bits, ty) in [
                ("rax", 64, "int64"),
                ("rbx", 64, "int64"),
                ("rcx", 64, "int64"),
                ("rdx", 64, "int64"),
                ("rsi", 64, "int64"),
                ("rdi", 64, "int64"),
                ("rbp", 64, "data_ptr"),
                ("rsp", 64, "data_ptr"),
                ("r8", 64, "int64"),
                ("r9", 64, "int64"),
                ("r10", 64, "int64"),
                ("r11", 64, "int64"),
                ("r12", 64, "int64"),
                ("r13", 64, "int64"),
                ("r14", 64, "int64"),
                ("r15", 64, "int64"),
                ("rip", 64, "code_ptr"),
                ("eflags", 32, "int32"),
                ("cs", 32, "int32"),
                ("ss", 32, "int32"),
                ("ds", 32, "int32"),
                ("es", 32, "int32"),
                ("fs", 32, "int32"),
                ("gs", 32, "int32"),
            ] {
                let _ = writeln!(
                    xml,
                    "    <reg name=\"{name}\" bitsize=\"{bits}\" type=\"{ty}\"/>"
                );
            }
            xml.push_str("  </feature>\n");
        }
        ArchKind::Aarch64 => {
            xml.push_str("  <architecture>aarch64</architecture>\n");
            xml.push_str("  <feature name=\"org.gnu.gdb.aarch64.core\">\n");
            for i in 0..31 {
                let _ = writeln!(xml, "    <reg name=\"x{i}\" bitsize=\"64\"/>");
            }
            xml.push_str("    <reg name=\"sp\" bitsize=\"64\" type=\"data_ptr\"/>\n");
            xml.push_str("    <reg name=\"pc\" bitsize=\"64\" type=\"code_ptr\"/>\n");
            xml.push_str("    <reg name=\"cpsr\" bitsize=\"32\"/>\n");
            xml.push_str("  </feature>\n");
        }
        ArchKind::Riscv64 => {
            const RV_REGS: [&str; 32] = [
                "zero", "ra", "sp", "gp", "tp", "t0", "t1", "t2", "fp", "s1", "a0", "a1", "a2",
                "a3", "a4", "a5", "a6", "a7", "s2", "s3", "s4", "s5", "s6", "s7", "s8", "s9",
                "s10", "s11", "t3", "t4", "t5", "t6",
            ];
            xml.push_str("  <architecture>riscv:rv64</architecture>\n");
            xml.push_str("  <feature name=\"org.gnu.gdb.riscv.cpu\">\n");
            for (idx, name) in RV_REGS.iter().enumerate() {
                let ty = if idx == 2 { " type=\"data_ptr\"" } else { "" };
                let _ = writeln!(xml, "    <reg name=\"{name}\" bitsize=\"64\"{ty}/>");
            }
            xml.push_str("    <reg name=\"pc\" bitsize=\"64\" type=\"code_ptr\"/>\n");
            xml.push_str("  </feature>\n");
        }
        ArchKind::Armv7a
        | ArchKind::Armv8a32
        | ArchKind::CortexR
        | ArchKind::Armv5tej
        | ArchKind::CortexM => {
            xml.push_str("  <architecture>arm</architecture>\n");
            xml.push_str("  <feature name=\"org.gnu.gdb.arm.core\">\n");
            for i in 0..13 {
                let _ = writeln!(xml, "    <reg name=\"r{i}\" bitsize=\"32\"/>");
            }
            xml.push_str("    <reg name=\"sp\" bitsize=\"32\" type=\"data_ptr\"/>\n");
            xml.push_str("    <reg name=\"lr\" bitsize=\"32\"/>\n");
            xml.push_str("    <reg name=\"pc\" bitsize=\"32\" type=\"code_ptr\"/>\n");
            xml.push_str("    <reg name=\"cpsr\" bitsize=\"32\"/>\n");
            xml.push_str("  </feature>\n");
        }
        ArchKind::Hexagon => {
            xml.push_str("  <architecture>hexagon</architecture>\n");
            xml.push_str("  <feature name=\"org.gnu.gdb.hexagon.core\">\n");
            for i in 0..32 {
                let _ = writeln!(xml, "    <reg name=\"r{i}\" bitsize=\"32\"/>");
            }
            xml.push_str("    <reg name=\"pc\" bitsize=\"32\" type=\"code_ptr\"/>\n");
            xml.push_str("  </feature>\n");
        }
    }
    xml.push_str("</target>\n");
    xml
}

// ---------------------------------------------------------------------------
// Minimal self-contained RSP framing + UserGdbServer
// ---------------------------------------------------------------------------

fn rsp_checksum(data: &[u8]) -> u8 {
    data.iter().fold(0u8, |a, &b| a.wrapping_add(b))
}

fn send_rsp<W: Write>(w: &mut W, payload: &str) -> io::Result<()> {
    let cs = rsp_checksum(payload.as_bytes());
    write!(w, "${payload}#{cs:02x}")?;
    w.flush()
}

fn send_notif<W: Write>(w: &mut W, payload: &str) -> io::Result<()> {
    let cs = rsp_checksum(payload.as_bytes());
    write!(w, "%{payload}#{cs:02x}")?;
    w.flush()
}

fn parse_rsp(buf: &[u8]) -> Option<(String, usize)> {
    let start = buf.iter().position(|&b| b == b'$')?;
    let hash = buf[start..].iter().position(|&b| b == b'#')? + start;
    if buf.len() < hash + 3 {
        return None;
    }
    let data = &buf[start + 1..hash];
    let cs_str = std::str::from_utf8(&buf[hash + 1..hash + 3]).ok()?;
    let expected = u8::from_str_radix(cs_str, 16).ok()?;
    if rsp_checksum(data) != expected {
        return None;
    }
    Some((String::from_utf8_lossy(data).into_owned(), hash + 3))
}

fn hex_encode(bytes: &[u8]) -> String {
    let mut s = String::with_capacity(bytes.len() * 2);
    for b in bytes {
        let _ = write!(s, "{b:02x}");
    }
    s
}

fn hex_decode(s: &str) -> Option<Vec<u8>> {
    if s.len() % 2 != 0 {
        return None;
    }
    let mut out = Vec::with_capacity(s.len() / 2);
    for pair in s.as_bytes().chunks_exact(2) {
        let txt = std::str::from_utf8(pair).ok()?;
        out.push(u8::from_str_radix(txt, 16).ok()?);
    }
    Some(out)
}

/// Interactive GDB RSP server driving a [`UserDebugTarget`].
pub struct UserGdbServer;

impl UserGdbServer {
    /// Listen on `127.0.0.1:<port>`, serve one debugger session, and return
    /// the guest process's exit code.
    pub fn serve_port<T: UserDebugTarget>(port: u16, target: &mut T) -> io::Result<i32> {
        let listener = TcpListener::bind(("127.0.0.1", port))?;
        eprintln!(
            "rax-user: GDB server listening on 127.0.0.1:{}",
            listener.local_addr()?.port()
        );
        Self::serve_listener(&listener, target)
    }

    /// Accept one GDB client on `listener`, debug `target`, and return the exit code.
    pub fn serve_listener<T: UserDebugTarget>(
        listener: &TcpListener,
        target: &mut T,
    ) -> io::Result<i32> {
        let (mut stream, _) = listener.accept()?;
        stream.set_nodelay(true)?;
        Self::handle_session(&mut stream, target)
    }

    fn handle_session<T: UserDebugTarget>(
        stream: &mut TcpStream,
        target: &mut T,
    ) -> io::Result<i32> {
        let mut breakpoints: HashSet<u64> = HashSet::new();
        let mut selected_tid: u64 = target.thread_ids().first().copied().unwrap_or(1);
        let mut last_signal: u8 = 5;
        let mut non_stop = false;
        let mut non_stop_queue: VecDeque<String> = VecDeque::new();
        let mut buf = [0u8; 4096];
        let mut pending: Vec<u8> = Vec::new();
        let target_xml = user_target_xml(target.arch());

        loop {
            let has_packet = parse_rsp(&pending).is_some() || pending.first() == Some(&0x03);
            if !has_packet {
                match stream.read(&mut buf) {
                    Ok(0) => return Ok(target.finish_detached()),
                    Ok(n) => pending.extend_from_slice(&buf[..n]),
                    Err(e) if e.kind() == io::ErrorKind::WouldBlock => continue,
                    Err(e) => return Err(e),
                }
            }
            while !pending.is_empty() && (pending[0] == b'+' || pending[0] == b'-') {
                pending.remove(0);
            }
            if !pending.is_empty() && pending[0] == 0x03 {
                pending.remove(0);
                send_rsp(stream, &format!("T02thread:{selected_tid:x};"))?;
                continue;
            }
            while let Some((packet, consumed)) = parse_rsp(&pending) {
                pending.drain(..consumed);
                stream.write_all(b"+")?;
                stream.flush()?;

                if packet == "?" {
                    send_rsp(
                        stream,
                        &format!("T{last_signal:02x}thread:{selected_tid:x};"),
                    )?;
                } else if packet.starts_with("qSupported") {
                    send_rsp(
                        stream,
                        "PacketSize=4096;swbreak+;vContSupported+;QNonStop+;qXfer:features:read+",
                    )?;
                } else if let Some(val) = packet.strip_prefix("QNonStop:") {
                    match val {
                        "0" => {
                            non_stop = false;
                            non_stop_queue.clear();
                            send_rsp(stream, "OK")?;
                        }
                        "1" => {
                            non_stop = true;
                            send_rsp(stream, "OK")?;
                        }
                        _ => send_rsp(stream, "E01")?,
                    }
                } else if packet == "vStopped" {
                    if let Some(next) = non_stop_queue.pop_front() {
                        send_rsp(stream, &next)?;
                    } else {
                        send_rsp(stream, "OK")?;
                    }
                } else if let Some(params) = packet.strip_prefix("qXfer:features:read:target.xml:")
                {
                    if let Some((off_s, len_s)) = params.split_once(',')
                        && let (Ok(off), Ok(len)) = (
                            usize::from_str_radix(off_s, 16),
                            usize::from_str_radix(len_s, 16),
                        )
                        && len > 0
                    {
                        if off >= target_xml.len() {
                            send_rsp(stream, "l")?;
                        } else {
                            let rem = &target_xml[off..];
                            let n = rem.len().min(len);
                            let pfx = if n == rem.len() { 'l' } else { 'm' };
                            send_rsp(stream, &format!("{pfx}{}", &rem[..n]))?;
                        }
                    } else {
                        send_rsp(stream, "E01")?;
                    }
                } else if packet == "qAttached" {
                    send_rsp(stream, "1")?;
                } else if packet == "qfThreadInfo" {
                    let tids = target.thread_ids();
                    if tids.is_empty() {
                        send_rsp(stream, "l")?;
                    } else {
                        let list = tids
                            .iter()
                            .map(|t| format!("{t:x}"))
                            .collect::<Vec<_>>()
                            .join(",");
                        send_rsp(stream, &format!("m{list}"))?;
                    }
                } else if packet == "qsThreadInfo" {
                    send_rsp(stream, "l")?;
                } else if packet == "qC" {
                    send_rsp(stream, &format!("QC{selected_tid:x}"))?;
                } else if let Some(rest) = packet.strip_prefix('H') {
                    let arg = &rest[rest.len().min(1)..];
                    if arg == "0" || arg == "-1" {
                        selected_tid = target.thread_ids().first().copied().unwrap_or(selected_tid);
                        send_rsp(stream, "OK")?;
                    } else if let Ok(tid) = u64::from_str_radix(arg, 16)
                        && target.thread_ids().contains(&tid)
                    {
                        selected_tid = tid;
                        send_rsp(stream, "OK")?;
                    } else {
                        send_rsp(stream, "E01")?;
                    }
                } else if let Some(tid_s) = packet.strip_prefix('T') {
                    if let Ok(tid) = u64::from_str_radix(tid_s, 16)
                        && target.thread_ids().contains(&tid)
                    {
                        send_rsp(stream, "OK")?;
                    } else {
                        send_rsp(stream, "E01")?;
                    }
                } else if packet == "g" {
                    let tid = if target.thread_ids().contains(&selected_tid) {
                        selected_tid
                    } else {
                        target.thread_ids().first().copied().unwrap_or(selected_tid)
                    };
                    match target.read_registers(tid) {
                        Some(bytes) => send_rsp(stream, &hex_encode(&bytes))?,
                        None => send_rsp(stream, "E01")?,
                    }
                } else if let Some(hex) = packet.strip_prefix('G') {
                    if let Some(bytes) = hex_decode(hex)
                        && target.write_registers(selected_tid, &bytes)
                    {
                        send_rsp(stream, "OK")?;
                    } else {
                        send_rsp(stream, "E01")?;
                    }
                } else if let Some(rest) = packet.strip_prefix('m') {
                    if let Some((addr_s, len_s)) = rest.split_once(',')
                        && let (Ok(addr), Ok(len)) = (
                            u64::from_str_radix(addr_s, 16),
                            usize::from_str_radix(len_s, 16),
                        )
                        && len <= 2048
                    {
                        let mut data = vec![0u8; len];
                        if target.address_space().read_raw(addr, &mut data).is_ok() {
                            send_rsp(stream, &hex_encode(&data))?;
                        } else {
                            send_rsp(stream, "E01")?;
                        }
                    } else {
                        send_rsp(stream, "E01")?;
                    }
                } else if let Some(rest) = packet.strip_prefix('M') {
                    if let Some((hdr, hex)) = rest.split_once(':')
                        && let Some((addr_s, len_s)) = hdr.split_once(',')
                        && let (Ok(addr), Ok(len), Some(data)) = (
                            u64::from_str_radix(addr_s, 16),
                            usize::from_str_radix(len_s, 16),
                            hex_decode(hex),
                        )
                        && data.len() == len
                        && target.address_space().write_raw(addr, &data).is_ok()
                    {
                        send_rsp(stream, "OK")?;
                    } else {
                        send_rsp(stream, "E01")?;
                    }
                } else if packet.starts_with('Z') || packet.starts_with('z') {
                    let insert = packet.starts_with('Z');
                    let parts: Vec<&str> = packet[1..].split(',').collect();
                    if parts.len() >= 2
                        && (parts[0] == "0" || parts[0] == "1")
                        && let Ok(addr) = u64::from_str_radix(parts[1], 16)
                    {
                        if insert {
                            breakpoints.insert(addr);
                        } else {
                            breakpoints.remove(&addr);
                        }
                        send_rsp(stream, "OK")?;
                    } else {
                        send_rsp(stream, "")?;
                    }
                } else if packet == "vCont?" {
                    send_rsp(stream, "vCont;c;s;t")?;
                } else if packet == "s" || packet.starts_with("vCont;s") {
                    if non_stop {
                        send_rsp(stream, "OK")?;
                    }
                    let cancel = AtomicBool::new(false);
                    match target.step_slice(1, &cancel) {
                        UserDebugRunResult::Exited(code) => {
                            send_rsp(stream, &format!("W{:02x}", code & 0xFF))?;
                            return Ok(code);
                        }
                        UserDebugRunResult::Stopped { signal, tid } => {
                            last_signal = signal;
                            selected_tid = tid;
                            let reply = format!("T{signal:02x}thread:{tid:x};");
                            if non_stop {
                                send_notif(stream, &format!("Stop:{reply}"))?;
                            } else {
                                send_rsp(stream, &reply)?;
                            }
                        }
                    }
                } else if packet == "c" || packet.starts_with("vCont;c") {
                    if non_stop {
                        send_rsp(stream, "OK")?;
                    }
                    let cancel = AtomicBool::new(false);
                    let res = Self::continue_with_interrupt(
                        stream,
                        target,
                        &breakpoints,
                        &cancel,
                        &mut pending,
                    )?;
                    match res {
                        UserDebugRunResult::Exited(code) => {
                            send_rsp(stream, &format!("W{:02x}", code & 0xFF))?;
                            return Ok(code);
                        }
                        UserDebugRunResult::Stopped { signal, tid } => {
                            last_signal = signal;
                            selected_tid = tid;
                            let reply = format!("T{signal:02x}thread:{tid:x};");
                            if non_stop {
                                send_notif(stream, &format!("Stop:{reply}"))?;
                            } else {
                                send_rsp(stream, &reply)?;
                            }
                        }
                    }
                } else if packet == "D" {
                    send_rsp(stream, "OK")?;
                    return Ok(target.finish_detached());
                } else if packet == "k" {
                    return Ok(0);
                } else {
                    send_rsp(stream, "")?;
                }
            }
        }
    }

    fn continue_with_interrupt<T: UserDebugTarget>(
        stream: &mut TcpStream,
        target: &mut T,
        breakpoints: &HashSet<u64>,
        cancel: &AtomicBool,
        pending: &mut Vec<u8>,
    ) -> io::Result<UserDebugRunResult> {
        // Spawn a tiny reader watcher on a cloned non-blocking socket handle to
        // intercept Ctrl-C (`0x03`) immediately while `target` runs.
        let poll_stream = stream.try_clone()?;
        poll_stream.set_nonblocking(true)?;
        let done = AtomicBool::new(false);
        let leftover = std::sync::Mutex::new(Vec::new());

        let result = std::thread::scope(|scope| {
            let cancel_ref = cancel;
            let done_ref = &done;
            let leftover_ref = &leftover;
            let mut s = poll_stream;
            scope.spawn(move || {
                let mut b = [0u8; 64];
                while !done_ref.load(Ordering::Acquire) {
                    match s.read(&mut b) {
                        Ok(0) => {
                            cancel_ref.store(true, Ordering::Release);
                            break;
                        }
                        Ok(n) => {
                            if let Some(pos) = b[..n].iter().position(|&c| c == 0x03) {
                                let mut lo = leftover_ref.lock().unwrap_or_else(|e| e.into_inner());
                                lo.extend_from_slice(&b[..pos]);
                                lo.extend_from_slice(&b[pos + 1..n]);
                                cancel_ref.store(true, Ordering::Release);
                                break;
                            }
                            let mut lo = leftover_ref.lock().unwrap_or_else(|e| e.into_inner());
                            for &c in &b[..n] {
                                if c != b'+' {
                                    lo.push(c);
                                }
                            }
                        }
                        Err(e) if e.kind() == io::ErrorKind::WouldBlock => {
                            std::thread::sleep(Duration::from_millis(2));
                        }
                        Err(_) => break,
                    }
                }
            });

            let res = target.continue_until(breakpoints, cancel);
            done.store(true, Ordering::Release);
            res
        });

        pending.extend(leftover.into_inner().unwrap_or_else(|e| e.into_inner()));
        Ok(result)
    }
}
