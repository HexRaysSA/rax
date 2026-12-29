//! Operand fields of A64 instructions.

use super::hints::{ABSENT, Hints};
use crate::arch::aarch64::{SP, V};
use crate::form::Site;
use crate::rule::{Extend, Shift, Width};

/// The value of a logical immediate (Arm ARM, `DecodeBitMasks`).
fn logical_immediate(word: u32) -> Option<u64> {
    let (n, rotate, ones) = (word >> 22 & 1, word >> 16 & 63, word >> 10 & 63);
    // The element size is the highest bit of N:NOT(imms).
    let length = (n << 6 | !ones & 63)
        .checked_ilog2()
        .filter(|log| *log > 0)?;
    let size = 1u32 << length;
    let (rotate, ones) = (rotate & (size - 1), ones & (size - 1));
    let element = u64::MAX >> (63 - ones);
    let mask = u64::MAX >> (64 - size);
    let rotated = match rotate {
        0 => element,
        _ => (element >> rotate | element << (size - rotate)) & mask,
    };
    Some((0..64 / size).fold(0, |value, index| value | rotated << (index * size)))
}

fn signed(word: u32, low: u32, bits: u32) -> u64 {
    let field = u64::from(word >> low) << (64 - bits);
    (field as i64 >> (64 - bits)) as u64
}

pub fn hints(site: &Site) -> Hints {
    let word = match <[u8; 4]>::try_from(&site.bytes[..]) {
        Ok(bytes) => u32::from_le_bytes(bytes),
        Err(_) => 0,
    };
    let field = |low: u32, bits: u32| word >> low & ((1 << bits) - 1);
    let register = |low: u32| field(low, 5) as u16;
    // Register 31 is SP or zero. The constant 0 covers the second meaning.
    let cell = |low: u32| register(low);
    let pc = site.address;
    let page = pc & !0xfff;
    let address = (signed(word, 5, 19) << 2 | u64::from(field(29, 2))) as i64;
    let size = field(30, 2);
    let wide = u64::from(field(5, 16)) << (16 * field(21, 2));
    let pair_scale = 2 + u32::from(field(26, 1) == 1 && size != 0) * (size) + u32::from(size == 2);
    let extension = [
        Extend::Zero8,
        Extend::Zero16,
        Extend::Zero32,
        Extend::None,
        Extend::Sign8,
        Extend::Sign16,
        Extend::Sign32,
        Extend::None,
    ][field(13, 3) as usize];
    let left = |amount: u32| Shift {
        kind: 0,
        amount: amount as u8,
    };
    let shifted = Shift {
        kind: field(22, 2) as u8,
        amount: field(10, 6) as u8,
    };
    // Scaled register offsets: the shift is the access size.
    let offset_scale = if field(12, 1) == 1 {
        size + 4 * field(26, 1) * field(23, 1)
    } else {
        0
    };
    let lanes = |register: u16| [V + 2 * register, V + 2 * register + 1];
    let key = opcode_key(word);
    let (first, last) = (field(16, 6), field(10, 6));
    let condition = field(12, 4) as u8;
    Hints {
        opcode: u64::from(key),
        cells: vec![
            cell(5),
            cell(16),
            cell(0),
            cell(10),
            SP,
            if field(0, 5) == 31 { ABSENT } else { cell(0) },
        ],
        vectors: [cell(5), cell(16), cell(0), cell(10)]
            .into_iter()
            .flat_map(lanes)
            .collect(),
        constants: vec![
            0,
            u64::from(field(10, 12)),
            u64::from(field(10, 12)) << 12,
            logical_immediate(word).unwrap_or(0),
            logical_immediate(word).map_or(0, |value| u64::from(value as u32)),
            wide,
            !wide,
            u64::from(!wide as u32),
            pc.wrapping_add(address as u64),
            page.wrapping_add((address as u64) << 12),
            pc.wrapping_add(4),
            pc.wrapping_add(signed(word, 5, 19) << 2),
            u64::from(field(10, 12)) << size,
            u64::from(field(10, 12)) << 4,
            signed(word, 12, 9),
            signed(word, 15, 7) << pair_scale.min(6),
            (signed(word, 15, 7) << pair_scale.min(6)).wrapping_add(4 << size.min(2)),
            (signed(word, 15, 7) << pair_scale.min(6)).wrapping_add(8),
            (signed(word, 15, 7) << pair_scale.min(6)).wrapping_add(16),
            4,
            8,
            16,
            1,
            u64::MAX,
            u64::from(field(16, 5)),
        ],
        modifiers: vec![
            (Extend::None, shifted),
            (Extend::None, Shift::default()),
            (extension, left(field(10, 3))),
            (extension, left(offset_scale)),
            (Extend::None, left(offset_scale)),
            (Extend::Zero32, Shift::default()),
            (Extend::Sign32, Shift::default()),
        ],
        conditions: vec![condition, condition ^ 1],
        fields: vec![u64::from(first | last << 8), u64::from(last)],
        comparison: Some(u64::from(
            condition as u32
                | field(0, 4) << 4
                | field(30, 1) << 8
                | field(11, 1) << 9
                | field(16, 5) << 16,
        )),
        // Bit 31 selects 64-bit operands, except in loads and vector code.
        widths: match (word >> 25 & 15, word >> 31) {
            (0b0101 | 0b1101 | 0b1000 | 0b1001, 0) => vec![Width::W32],
            (0b0101 | 0b1101 | 0b1000 | 0b1001, _) => vec![Width::W64],
            _ => vec![Width::W64, Width::W32],
        },
        address: Width::W64,
        dividend: None,
    }
}

/// The word without its register and immediate fields.
fn opcode_key(word: u32) -> u32 {
    // Bits 25 to 28 select the encoding group.
    match word >> 25 & 15 {
        // Data processing with an immediate: all but bits 0 to 22 selects.
        0b1000 | 0b1001 => word & 0xff80_0000 | u32::from(word & 31 == 31),
        // Branches and system instructions.
        0b1010 | 0b1011 => word & 0xffc0_0000,
        // Loads and stores. Bits 10, 11 and 21 select the addressing mode.
        0b0100 | 0b0110 | 0b1100 | 0b1110 if word >> 24 & 1 == 0 => word & 0xffe0_0c00,
        0b0100 | 0b0110 | 0b1100 | 0b1110 => word & 0xffc0_0000,
        // Data processing with registers. The amount of a shift is a field.
        0b0101 if word >> 24 & 1 == 0 => word & 0xffe0_0000 | u32::from(word & 31 == 31),
        0b0101 => word & 0xffe0_0000,
        0b1101 => word & 0xffe0_0c00 | word >> 15 & 1,
        // Floating point and vectors.
        _ => word & 0xffe0_fc00,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn decode(word: u32) -> Hints {
        hints(&Site {
            address: 0x1_0000,
            bytes: word.to_le_bytes().to_vec(),
            ..Site::default()
        })
    }

    #[test]
    fn logical_immediates_match_the_architecture() {
        // and x0, x1, #0xff; and w0, w1, #0xfffffffe; orr x0, xzr, #0x5555...
        assert_eq!(logical_immediate(0x9240_1c20), Some(0xff));
        assert_eq!(
            logical_immediate(0x121f_7820).map(|value| value as u32),
            Some(0xffff_fffe)
        );
        assert_eq!(logical_immediate(0xb200_f3e0), Some(0x5555_5555_5555_5555));
        // All ones is reserved.
        assert_eq!(logical_immediate(0x9240_fc20), Some(u64::MAX));
    }

    #[test]
    fn operand_fields_reach_their_roles() {
        // eor w7, w7, w10, ror #19
        let hints = decode(0x4aca_4ce7);
        assert_eq!(hints.cells[..3], [7, 10, 7]);
        let shift = Shift {
            kind: 3,
            amount: 19,
        };
        assert_eq!(hints.modifiers[0], (Extend::None, shift));
        // stp x29, x30, [sp, #-32]!
        let hints = decode(0xa9be_7bfd);
        assert_eq!(hints.cells[0], SP);
        assert!(hints.constants.contains(&(-32i64 as u64)));
        // adrp x0, #0x11000
        let hints = decode(0xb000_0000);
        assert!(hints.constants.contains(&0x1_1000));
    }

    #[test]
    fn arbitrary_words_do_not_panic() {
        let mut state = 3u32;
        for _ in 0..200_000 {
            state = state.wrapping_mul(0x9e37_79b1).wrapping_add(0x7f4a_7c15);
            decode(state);
        }
        hints(&Site::default());
    }
}
