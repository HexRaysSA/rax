//! Mandatory prefixes of the legacy maps 0F, 0F38 and 0F3A.
//!
//! For the opcodes below, the prefixes 66, F3 and F2 select an instruction
//! (Intel SDM Vol. 2, tables A-3 to A-5). The SDM reserves a 66 next to F2 or F3
//! (§2.1.1); this decoder ignores the 66 there. A prefix without an instruction
//! raises #UD.

const NP: u8 = 1 << 0;
const OPSIZE: u8 = 1 << 1;
const F3: u8 = 1 << 2;
const F2: u8 = 1 << 3;

const MMX_XMM: u8 = NP | OPSIZE;
const ANY: u8 = NP | OPSIZE | F3 | F2;

/// Prefixes that select an instruction in map 0F. Opcodes for which the
/// prefixes have another meaning accept all of them.
const fn map_0f(opcode: u8) -> u8 {
    match opcode {
        0x13..=0x15 | 0x17 => MMX_XMM,
        0x16 => NP | OPSIZE | F3,
        0x28 | 0x29 | 0x2E | 0x2F => MMX_XMM,
        0x50 | 0x54..=0x57 => MMX_XMM,
        0x52 | 0x53 => NP | F3,
        0x5B => NP | OPSIZE | F3,
        0x60..=0x6B | 0x6E => MMX_XMM,
        0x6C | 0x6D => OPSIZE,
        0x6F | 0x7E | 0x7F => NP | OPSIZE | F3,
        0x71..=0x76 => MMX_XMM,
        0x7C | 0x7D | 0xD0 => OPSIZE | F2,
        // POPCNT. The other prefixes select JMPE, which exists on Itanium only.
        0xB8 => F3,
        0xC3 => NP,
        0xC4..=0xC6 | 0xD1..=0xD5 | 0xD7..=0xE5 | 0xE7..=0xEF => MMX_XMM,
        0xD6 | 0xE6 => OPSIZE | F3 | F2,
        0xF0 => F2,
        0xF1..=0xFE => MMX_XMM,
        _ => ANY,
    }
}

/// Prefixes that select an instruction in map 0F38.
const fn map_0f38(opcode: u8) -> u8 {
    match opcode {
        0x00..=0x0B | 0x1C..=0x1E => MMX_XMM,
        0x10 | 0x14 | 0x15 | 0x17 => OPSIZE,
        0x20..=0x25 | 0x28..=0x2B | 0x30..=0x35 | 0x37..=0x41 => OPSIZE,
        // The SHA instructions accept no prefix.
        0xC8..=0xCD => NP,
        0xCF | 0xDB..=0xDF => OPSIZE,
        // MOVBE and CRC32.
        0xF0 | 0xF1 => NP | OPSIZE | F2,
        _ => ANY,
    }
}

/// Prefixes that select an instruction in map 0F3A.
const fn map_0f3a(opcode: u8) -> u8 {
    match opcode {
        0x0F => MMX_XMM,
        0x08..=0x0E | 0x14..=0x17 | 0x20..=0x22 | 0x40..=0x42 | 0x44 => OPSIZE,
        0x60..=0x63 | 0xCE | 0xCF | 0xDF => OPSIZE,
        // SHA1RNDS4.
        0xCC => NP,
        _ => ANY,
    }
}

const fn table(map: u8) -> [u8; 256] {
    let mut table = [0; 256];
    let mut opcode = 0;
    while opcode < 256 {
        table[opcode] = match map {
            1 => map_0f(opcode as u8),
            2 => map_0f38(opcode as u8),
            _ => map_0f3a(opcode as u8),
        };
        opcode += 1;
    }
    table
}

static MAP_0F: [u8; 256] = table(1);
static MAP_0F38: [u8; 256] = table(2);
static MAP_0F3A: [u8; 256] = table(3);

/// Whether the prefixes of a legacy instruction select no instruction. `map` is
/// 1 for 0F, 2 for 0F38 and 3 for 0F3A.
#[inline(always)]
pub(crate) fn prefix_is_reserved(
    map: u8,
    opcode: u8,
    operand_size: bool,
    repeat: Option<u8>,
) -> bool {
    let table = match map {
        1 => &MAP_0F,
        2 => &MAP_0F38,
        _ => &MAP_0F3A,
    };
    let prefix = match repeat {
        Some(0xF2) => F2,
        Some(_) => F3,
        None if operand_size => OPSIZE,
        None => NP,
    };
    table[usize::from(opcode)] & prefix == 0
}

#[cfg(test)]
mod tests {
    use super::prefix_is_reserved;

    #[test]
    fn repeat_prefixes_take_precedence_over_operand_size() {
        // PADDB has MMX and XMM forms only.
        assert!(!prefix_is_reserved(1, 0xFC, false, None));
        assert!(!prefix_is_reserved(1, 0xFC, true, None));
        assert!(prefix_is_reserved(1, 0xFC, true, Some(0xF2)));
        assert!(prefix_is_reserved(1, 0xFC, false, Some(0xF3)));
        // ADDSUBPS stays selected with a redundant 66.
        assert!(!prefix_is_reserved(1, 0xD0, true, Some(0xF2)));
        assert!(prefix_is_reserved(1, 0xD0, false, Some(0xF3)));
    }

    #[test]
    fn scalar_forms_and_other_opcodes_accept_every_prefix() {
        for repeat in [None, Some(0xF2), Some(0xF3)] {
            for operand_size in [false, true] {
                // ADDPS family, IMUL and a conditional jump
                for opcode in [0x58, 0xAF, 0x84] {
                    assert!(!prefix_is_reserved(1, opcode, operand_size, repeat));
                }
            }
        }
    }

    #[test]
    fn popcnt_and_movbe_name_their_prefixes() {
        assert!(prefix_is_reserved(1, 0xB8, false, None));
        assert!(!prefix_is_reserved(1, 0xB8, true, Some(0xF3)));
        assert!(prefix_is_reserved(2, 0xF1, false, Some(0xF3)));
        assert!(!prefix_is_reserved(2, 0xF1, true, Some(0xF2)));
        assert!(prefix_is_reserved(3, 0x44, false, None));
    }
}
