//! Opt-in copies of native code for profilers.
//!
//! A sampling profiler reports addresses of native code without symbols.
//! `RAX_JIT_DUMP` names a file that receives the address, the bytes and the
//! guest instructions of every piece of native code, which is what a disassembly
//! of a hot address needs.

use std::fs::{File, OpenOptions};
use std::io::Write;
use std::sync::{Mutex, OnceLock};

use crate::lower::positions::{self, Position};

/// Append `code`, which was made executable at `address`, to the file that
/// `RAX_JIT_DUMP` names. A later line for the same address replaces an earlier
/// one, because the memory of dropped code is used again.
pub(super) fn record(address: *const u8, code: &[u8]) {
    static OUTPUT: OnceLock<Option<Mutex<File>>> = OnceLock::new();
    let output = OUTPUT.get_or_init(|| {
        let path = std::env::var_os("RAX_JIT_DUMP")?;
        match OpenOptions::new().append(true).create(true).open(&path) {
            Ok(file) => Some(Mutex::new(file)),
            Err(error) => {
                eprintln!("RAX_JIT_DUMP: {}: {error}", path.display());
                None
            }
        }
    });
    let Some(output) = output else {
        return;
    };
    let line = line(address as usize, code, &positions::take());
    let mut file = output.lock().unwrap_or_else(|error| error.into_inner());
    // A diagnostic must not end the guest when the disk is full.
    let _ = file.write_all(line.as_bytes());
}

/// `<address> <code> <offset>:<guest address>,...`, all in hexadecimal digits.
/// Code that runs rarely has `-` in the place of the guest address.
fn line(address: usize, code: &[u8], positions: &[(usize, Position)]) -> String {
    use std::fmt::Write;

    let mut line = String::with_capacity(20 + 2 * code.len() + 16 * positions.len());
    let _ = write!(line, "{address:x} ");
    for byte in code {
        let _ = write!(line, "{byte:02x}");
    }
    line.push(' ');
    for (index, (offset, position)) in positions.iter().enumerate() {
        let separator = if index == 0 { "" } else { "," };
        let _ = match position {
            Position::Instruction(pc) => write!(line, "{separator}{offset:x}:{pc:x}"),
            Position::Cold => write!(line, "{separator}{offset:x}:-"),
        };
    }
    line.push('\n');
    line
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_line_has_the_address_the_code_and_its_guest_instructions() {
        let positions = [
            (0, Position::Cold),
            (0x10, Position::Instruction(0x40_1000)),
        ];
        assert_eq!(
            line(0x1_2340, &[0xc3, 0x00, 0x0f], &positions),
            "12340 c3000f 0:-,10:401000\n"
        );
        assert_eq!(line(0x40, &[0xc3], &[]), "40 c3 \n");
    }
}
