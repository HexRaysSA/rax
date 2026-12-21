//! Extended precision significand arithmetic.

use super::*;

impl SmirInterpreter {
    pub(crate) fn x86_x87_big_from_raw(raw: &[u8; 10]) -> Vec<u64> {
        let significand = u64::from_le_bytes(raw[..8].try_into().unwrap());
        if significand == 0 {
            return Vec::new();
        }
        let exponent = u16::from_le_bytes(raw[8..].try_into().unwrap()) & 0x7FFF;
        let shift = if exponent == 0 {
            0usize
        } else {
            exponent as usize - 1
        };
        let word = shift / 64;
        let bit = shift % 64;
        let mut result = vec![0; word + usize::from(bit != 0) + 1];
        result[word] = significand << bit;
        if bit != 0 {
            result[word + 1] = significand >> (64 - bit);
        }
        Self::x86_x87_big_trim(&mut result);
        result
    }

    pub(crate) fn x86_x87_big_shl(value: &[u64], shift: usize) -> Vec<u64> {
        if value.is_empty() {
            return Vec::new();
        }
        let word_shift = shift / 64;
        let bit_shift = shift % 64;
        let mut result = vec![0; value.len() + word_shift + usize::from(bit_shift != 0)];
        for (index, word) in value.iter().copied().enumerate() {
            result[index + word_shift] |= word << bit_shift;
            if bit_shift != 0 {
                result[index + word_shift + 1] |= word >> (64 - bit_shift);
            }
        }
        Self::x86_x87_big_trim(&mut result);
        result
    }

    pub(crate) fn x86_x87_big_mul_u128(value: &[u64], multiplier: u128) -> Vec<u64> {
        if value.is_empty() || multiplier == 0 {
            return Vec::new();
        }
        let multiplier_words = [multiplier as u64, (multiplier >> 64) as u64];
        let mut result = vec![0u64; value.len() + 2];
        for (multiplier_index, multiplier_word) in multiplier_words.into_iter().enumerate() {
            if multiplier_word == 0 {
                continue;
            }
            let mut carry = 0u128;
            for (value_index, value_word) in value.iter().copied().enumerate() {
                let result_index = value_index + multiplier_index;
                let product = (value_word as u128) * (multiplier_word as u128)
                    + result[result_index] as u128
                    + carry;
                result[result_index] = product as u64;
                carry = product >> 64;
            }
            let mut result_index = value.len() + multiplier_index;
            while carry != 0 {
                let sum = result[result_index] as u128 + carry;
                result[result_index] = sum as u64;
                carry = sum >> 64;
                result_index += 1;
                if result_index == result.len() && carry != 0 {
                    result.push(0);
                }
            }
        }
        Self::x86_x87_big_trim(&mut result);
        result
    }

    pub(crate) fn x86_x87_big_to_raw(value: &[u64], sign: bool) -> [u8; 10] {
        let bit_length = Self::x86_x87_big_bit_len(value);
        if bit_length == 0 {
            return Self::x86_x87_from_raw_parts(0, (sign as u16) << 15);
        }
        let highest = bit_length - 1;
        if highest < 63 {
            return Self::x86_x87_from_raw_parts(
                value.first().copied().unwrap_or(0),
                (sign as u16) << 15,
            );
        }
        let shift = highest - 63;
        debug_assert!(!Self::x86_x87_big_any_below(value, shift));
        let significand = Self::x86_x87_big_shr_u64(value, shift);
        let true_exponent = highest as i32 - 16_445;
        debug_assert!((-16_382..=16_383).contains(&true_exponent));
        Self::x86_x87_from_raw_parts(
            significand,
            (true_exponent + 16_383) as u16 | ((sign as u16) << 15),
        )
    }

    pub(crate) fn x86_x87_big_trim(value: &mut Vec<u64>) {
        while value.last() == Some(&0) {
            value.pop();
        }
    }

    pub(crate) fn x86_x87_big_cmp(lhs: &[u64], rhs: &[u64]) -> Ordering {
        lhs.len().cmp(&rhs.len()).then_with(|| {
            lhs.iter()
                .rev()
                .zip(rhs.iter().rev())
                .find_map(|(lhs, rhs)| (lhs != rhs).then(|| lhs.cmp(rhs)))
                .unwrap_or(Ordering::Equal)
        })
    }

    pub(crate) fn x86_x87_big_add(lhs: &[u64], rhs: &[u64]) -> Vec<u64> {
        let length = lhs.len().max(rhs.len());
        let mut result = Vec::with_capacity(length + 1);
        let mut carry = 0u128;
        for index in 0..length {
            let sum = lhs.get(index).copied().unwrap_or(0) as u128
                + rhs.get(index).copied().unwrap_or(0) as u128
                + carry;
            result.push(sum as u64);
            carry = sum >> 64;
        }
        if carry != 0 {
            result.push(carry as u64);
        }
        result
    }

    pub(crate) fn x86_x87_big_sub(lhs: &[u64], rhs: &[u64]) -> Vec<u64> {
        debug_assert!(Self::x86_x87_big_cmp(lhs, rhs) != Ordering::Less);
        let mut result = Vec::with_capacity(lhs.len());
        let mut borrow = false;
        for (index, lhs_word) in lhs.iter().copied().enumerate() {
            let (partial, borrow_rhs) =
                lhs_word.overflowing_sub(rhs.get(index).copied().unwrap_or(0));
            let (word, borrow_carry) = partial.overflowing_sub(u64::from(borrow));
            result.push(word);
            borrow = borrow_rhs || borrow_carry;
        }
        debug_assert!(!borrow);
        Self::x86_x87_big_trim(&mut result);
        result
    }

    pub(crate) fn x86_x87_big_bit_len(value: &[u64]) -> usize {
        value
            .last()
            .map(|word| (value.len() - 1) * 64 + (64 - word.leading_zeros() as usize))
            .unwrap_or(0)
    }

    pub(crate) fn x86_x87_big_any_below(value: &[u64], bit_count: usize) -> bool {
        if bit_count == 0 {
            return false;
        }
        let complete_words = bit_count / 64;
        if value.iter().take(complete_words).any(|word| *word != 0) {
            return true;
        }
        let remaining = bit_count % 64;
        remaining != 0
            && value
                .get(complete_words)
                .is_some_and(|word| word & ((1u64 << remaining) - 1) != 0)
    }

    pub(crate) fn x86_x87_big_bit(value: &[u64], bit: usize) -> bool {
        value
            .get(bit / 64)
            .is_some_and(|word| word & (1u64 << (bit % 64)) != 0)
    }

    pub(crate) fn x86_x87_big_shr_u64(value: &[u64], shift: usize) -> u64 {
        let word = shift / 64;
        let bit = shift % 64;
        let low = value.get(word).copied().unwrap_or(0) >> bit;
        if bit == 0 {
            low
        } else {
            low | (value.get(word + 1).copied().unwrap_or(0) << (64 - bit))
        }
    }

    pub(crate) fn x86_x87_big_round_shift(
        value: &[u64],
        shift: i32,
        rounding: u16,
        sign: bool,
    ) -> (u128, bool, bool) {
        if shift <= 0 {
            let left = (-shift) as u32;
            let unshifted = value.first().copied().unwrap_or(0) as u128;
            return (unshifted << left, false, false);
        }
        let shift = shift as usize;
        let truncated = Self::x86_x87_big_shr_u64(value, shift) as u128;
        let inexact = Self::x86_x87_big_any_below(value, shift);
        let half_cmp = if !Self::x86_x87_big_bit(value, shift - 1) {
            Ordering::Less
        } else if Self::x86_x87_big_any_below(value, shift - 1) {
            Ordering::Greater
        } else {
            Ordering::Equal
        };
        let increment = inexact
            && match rounding & 3 {
                0 => {
                    half_cmp == Ordering::Greater
                        || (half_cmp == Ordering::Equal && truncated & 1 != 0)
                }
                1 => sign,
                2 => !sign,
                3 => false,
                _ => unreachable!(),
            };
        (truncated + u128::from(increment), inexact, increment)
    }
}
