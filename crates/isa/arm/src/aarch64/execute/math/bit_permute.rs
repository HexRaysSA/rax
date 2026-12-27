//! Bit permutations of `FEAT_SVE_BitPerm`.

use super::{elem_mask, read_elem, write_elem};

/// The bits of `value` that `mask` selects, next to each other from bit 0 on.
fn extract_bits(value: u64, mut mask: u64) -> u64 {
    let mut result = 0;
    let mut position = 0;
    while mask != 0 {
        result |= (value >> mask.trailing_zeros() & 1) << position;
        position += 1;
        mask &= mask - 1;
    }
    result
}

/// The low bits of `value` at the positions that `mask` selects.
fn deposit_bits(value: u64, mut mask: u64) -> u64 {
    let mut result = 0;
    let mut position = 0;
    while mask != 0 {
        result |= (value >> position & 1) << mask.trailing_zeros();
        position += 1;
        mask &= mask - 1;
    }
    result
}

/// `BEXT`, `BDEP` and `BGRP` for `operation` 0, 1 and 2 on the elements of
/// `esize` bytes in `value` and `mask`. There is no other operation.
pub(crate) fn permute_bits(operation: u32, esize: usize, value: u128, mask: u128) -> Option<u128> {
    let function: fn(u64, u64, u64) -> u64 = match operation {
        0 => |value, mask, _| extract_bits(value, mask),
        1 => |value, mask, _| deposit_bits(value, mask),
        2 => |value, mask, all| {
            // The other bits follow the selected ones, if there are any.
            let others = extract_bits(value, !mask & all);
            let selected = mask.count_ones();
            extract_bits(value, mask) | others.checked_shl(selected).unwrap_or(0)
        },
        _ => return None,
    };
    let all = elem_mask(8 * esize as u32);
    let (value, mask) = (value.to_le_bytes(), mask.to_le_bytes());
    let mut result = [0; 16];
    for offset in (0..16).step_by(esize) {
        let element = function(
            read_elem(&value, offset, esize),
            read_elem(&mask, offset, esize),
            all,
        );
        write_elem(&mut result, offset, esize, element);
    }
    Some(u128::from_le_bytes(result))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn selected_bits_are_gathered_scattered_and_grouped() {
        let permute = |operation, esize, value: u64, mask: u64| {
            permute_bits(operation, esize, value.into(), mask.into()).unwrap() as u64
        };
        for (value, mask, extracted, deposited, grouped) in [
            (0b1011_0010, 0b1111_0000, 0b1011, 0b0010_0000, 0b0010_1011),
            (0b1010_1010, 0b1010_1010, 0b1111, 0b1000_1000, 0b0000_1111),
            (0x5a, 0, 0, 0, 0x5a),
            (0x5a, 0xff, 0x5a, 0x5a, 0x5a),
        ] {
            let context = format!("{value:#x} with {mask:#x}");
            assert_eq!(permute(0, 1, value, mask), extracted, "bext {context}");
            assert_eq!(permute(1, 1, value, mask), deposited, "bdep {context}");
            assert_eq!(permute(2, 1, value, mask), grouped, "bgrp {context}");
        }
        // Every element has its own mask.
        assert_eq!(permute(0, 1, 0xff_ff, 0x03_80), 0x03_01);
        assert_eq!(permute(0, 2, 0xff_ff, 0x03_80), 0x07);
        assert_eq!(permute(2, 8, 1 << 63 | 1, 1 << 63), 0b11);
        assert_eq!(permute_bits(3, 1, 0, 0), None);
    }
}
