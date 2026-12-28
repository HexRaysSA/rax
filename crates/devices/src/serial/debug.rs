//! PC debug console port (Bochs/QEMU `isa-debugcon`, default port `0x00E9`).

use std::fs::File;
use std::io::{BufWriter, Write};

use crate::bus::{IoDevice, MmioDevice};

/// Default I/O port that firmware and guests write debug characters to.
pub const PORT_BASE: u16 = 0x00e9;
pub const PORT_LEN: u16 = 1;

/// Presence signature returned on reads (`inb(port) == 0xE9`).
pub const DEBUGCON_SIGNATURE: u8 = 0xE9;

enum DebugSink {
    Stderr,
    File(BufWriter<File>),
}

pub struct DebugPort {
    sink: DebugSink,
}

impl Default for DebugPort {
    fn default() -> Self {
        Self::new()
    }
}

impl DebugPort {
    pub fn new() -> Self {
        Self {
            sink: DebugSink::Stderr,
        }
    }

    pub fn with_file(file: File) -> Self {
        Self {
            sink: DebugSink::File(BufWriter::new(file)),
        }
    }

    pub fn write_bytes(&mut self, bytes: &[u8]) {
        match &mut self.sink {
            DebugSink::Stderr => {
                for &byte in bytes {
                    eprint!("{}", byte as char);
                }
            }
            DebugSink::File(writer) => {
                let _ = writer.write_all(bytes);
                if bytes.contains(&b'\n') {
                    let _ = writer.flush();
                }
            }
        }
    }

    pub fn flush(&mut self) -> std::io::Result<()> {
        match &mut self.sink {
            DebugSink::Stderr => std::io::stderr().flush(),
            DebugSink::File(writer) => writer.flush(),
        }
    }
}

impl IoDevice for DebugPort {
    fn read(&mut self, _port: u16) -> u8 {
        DEBUGCON_SIGNATURE
    }

    fn write(&mut self, _port: u16, value: u8) {
        self.write_bytes(&[value]);
    }
}

impl MmioDevice for DebugPort {
    fn read(&mut self, _addr: u64, data: &mut [u8]) {
        if let Some(first) = data.first_mut() {
            *first = DEBUGCON_SIGNATURE;
        }
    }

    fn write(&mut self, _addr: u64, data: &[u8]) {
        if let Some(&first) = data.first() {
            self.write_bytes(&[first]);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn debug_port_returns_e9_signature_and_writes_to_file() {
        let dir = std::env::temp_dir().join(format!("rax_debugcon_{}", std::process::id()));
        let _ = std::fs::create_dir_all(&dir);
        let path = dir.join("debugcon.log");
        {
            let file = File::create(&path).unwrap();
            let mut port = DebugPort::with_file(file);
            assert_eq!(IoDevice::read(&mut port, PORT_BASE), DEBUGCON_SIGNATURE);
            port.write_bytes(b"SeaBIOS\n");
            port.flush().unwrap();
        }
        assert_eq!(std::fs::read(&path).unwrap(), b"SeaBIOS\n");
        let _ = std::fs::remove_file(&path);
        let _ = std::fs::remove_dir(&dir);
    }
}
