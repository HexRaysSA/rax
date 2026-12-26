//! Known-bits domain for 64-bit register values.

use crate::ir::types::OpWidth;

/// Bits of a 64-bit register value that are the same on every execution.
///
/// `zeros` and `ones` are disjoint. `sign_bits` counts the leading bits that
/// equal bit 63, including bit 63 itself, so it is between 1 and 64. A value
/// that was sign-extended from bit 31 has at least 33 sign bits even when none
/// of its bits is known.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::optimize) struct KnownBits {
    pub(in crate::optimize) zeros: u64,
    pub(in crate::optimize) ones: u64,
    pub(in crate::optimize) sign_bits: u32,
}

/// Mask of the low `bits` bits. `bits` may be 64 or more.
pub(in crate::optimize) const fn low_mask(bits: u32) -> u64 {
    if bits >= 64 {
        u64::MAX
    } else {
        (1u64 << bits) - 1
    }
}

/// Sign-extend the low `bits` bits of `value`. `bits` is between 1 and 64.
pub(in crate::optimize) const fn sign_extend(value: u64, bits: u32) -> u64 {
    let shift = 64 - bits;
    (((value << shift) as i64) >> shift) as u64
}

impl KnownBits {
    pub(in crate::optimize) const UNKNOWN: Self = Self {
        zeros: 0,
        ones: 0,
        sign_bits: 1,
    };

    fn new(zeros: u64, ones: u64, sign_bits: u32) -> Self {
        let leading = zeros.leading_ones().max(ones.leading_ones());
        Self {
            zeros,
            ones,
            sign_bits: sign_bits.max(leading).clamp(1, 64),
        }
    }

    pub(in crate::optimize) fn from_masks(zeros: u64, ones: u64) -> Self {
        Self::new(zeros, ones, 1)
    }

    pub(in crate::optimize) fn constant(value: u64) -> Self {
        Self::new(!value, value, 1)
    }

    /// A value whose bits at and above `bits` are zero.
    pub(in crate::optimize) fn below(bits: u32) -> Self {
        Self::from_masks(!low_mask(bits), 0)
    }

    /// The value, when every bit selected by `mask` is known.
    pub(in crate::optimize) fn value(&self, mask: u64) -> Option<u64> {
        ((self.zeros | self.ones) & mask == mask).then_some(self.ones & mask)
    }

    /// Largest unsigned value compatible with the known bits.
    pub(in crate::optimize) fn max(&self) -> u64 {
        !self.zeros
    }

    /// Smallest unsigned value compatible with the known bits.
    pub(in crate::optimize) fn min(&self) -> u64 {
        self.ones
    }

    /// Facts that hold for both values, for a result selected at run time.
    pub(in crate::optimize) fn join(self, other: Self) -> Self {
        Self::new(
            self.zeros & other.zeros,
            self.ones & other.ones,
            self.sign_bits.min(other.sign_bits),
        )
    }

    /// Zero-extension of the low `bits` bits.
    pub(in crate::optimize) fn zero_extended(self, bits: u32) -> Self {
        let mask = low_mask(bits);
        Self::from_masks(self.zeros | !mask, self.ones & mask)
    }

    /// Sign-extension of the low `bits` bits. `bits` is between 1 and 64.
    pub(in crate::optimize) fn sign_extended(self, bits: u32) -> Self {
        let sign_bits = if self.sign_bits > 64 - bits {
            self.sign_bits
        } else {
            65 - bits
        };
        Self::new(
            sign_extend(self.zeros, bits),
            sign_extend(self.ones, bits),
            sign_bits,
        )
    }

    /// Replace the low `bits` bits by those of `low`, as an x86 partial
    /// register write does.
    pub(in crate::optimize) fn with_low(self, low: Self, bits: u32) -> Self {
        let mask = low_mask(bits);
        Self::from_masks(
            (self.zeros & !mask) | (low.zeros & mask),
            (self.ones & !mask) | (low.ones & mask),
        )
    }

    /// Facts about the low `bits` bits only.
    pub(in crate::optimize) fn low_only(self, bits: u32) -> Self {
        let mask = low_mask(bits);
        Self::from_masks(self.zeros & mask, self.ones & mask)
    }

    pub(in crate::optimize) fn not(self) -> Self {
        Self::new(self.ones, self.zeros, self.sign_bits)
    }

    pub(in crate::optimize) fn and(self, other: Self) -> Self {
        Self::new(
            self.zeros | other.zeros,
            self.ones & other.ones,
            self.sign_bits.min(other.sign_bits),
        )
    }

    pub(in crate::optimize) fn or(self, other: Self) -> Self {
        Self::new(
            self.zeros & other.zeros,
            self.ones | other.ones,
            self.sign_bits.min(other.sign_bits),
        )
    }

    pub(in crate::optimize) fn xor(self, other: Self) -> Self {
        Self::new(
            (self.zeros & other.zeros) | (self.ones & other.ones),
            (self.zeros & other.ones) | (self.ones & other.zeros),
            self.sign_bits.min(other.sign_bits),
        )
    }

    /// 64-bit sum with a known carry-in.
    ///
    /// A sum bit is known when both operand bits and the carry into it are
    /// known. The two extreme sums, with every unknown bit 0 and with every
    /// unknown bit 1, bound the carries: a carry that is equal in both is known.
    fn add_with_carry(self, other: Self, carry: bool) -> Self {
        let carry = u64::from(carry);
        let largest = self.max().wrapping_add(other.max()).wrapping_add(carry);
        let smallest = self.min().wrapping_add(other.min()).wrapping_add(carry);
        let carry_zero = !(largest ^ self.zeros ^ other.zeros);
        let carry_one = smallest ^ self.ones ^ other.ones;
        let known =
            (self.zeros | self.ones) & (other.zeros | other.ones) & (carry_zero | carry_one);
        // The sum of two values with k sign bits needs one more bit.
        let sign_bits = self.sign_bits.min(other.sign_bits).saturating_sub(1);
        Self::new(!largest & known, smallest & known, sign_bits)
    }

    pub(in crate::optimize) fn add(self, other: Self) -> Self {
        self.add_with_carry(other, false)
    }

    pub(in crate::optimize) fn sub(self, other: Self) -> Self {
        self.add_with_carry(other.not(), true)
    }

    /// 64-bit product.
    pub(in crate::optimize) fn mul(self, other: Self) -> Self {
        if let (Some(left), Some(right)) = (self.value(u64::MAX), other.value(u64::MAX)) {
            return Self::constant(left.wrapping_mul(right));
        }
        let trailing = self.zeros.trailing_ones() + other.zeros.trailing_ones();
        let leading = self.zeros.leading_ones() + other.zeros.leading_ones();
        // Operands below 2^a and 2^b give a product below 2^(a + b).
        let width = 128 - leading.min(128);
        Self::from_masks(low_mask(trailing) | !low_mask(width), 0)
    }

    pub(in crate::optimize) fn shl(self, count: u32) -> Self {
        if count >= 64 {
            return Self::constant(0);
        }
        Self::new(
            (self.zeros << count) | low_mask(count),
            self.ones << count,
            self.sign_bits.saturating_sub(count),
        )
    }

    pub(in crate::optimize) fn shr(self, count: u32) -> Self {
        if count >= 64 {
            return Self::constant(0);
        }
        let shifted_in = !(u64::MAX >> count);
        Self::from_masks((self.zeros >> count) | shifted_in, self.ones >> count)
    }

    pub(in crate::optimize) fn sar(self, count: u32) -> Self {
        let count = count.min(63);
        Self::new(
            ((self.zeros as i64) >> count) as u64,
            ((self.ones as i64) >> count) as u64,
            self.sign_bits + count,
        )
    }

    /// Rotate the low `bits` bits right. The upper bits of the result are zero.
    pub(in crate::optimize) fn rotate_right(self, count: u32, bits: u32) -> Self {
        let mask = low_mask(bits);
        let rotate = |value: u64| {
            let value = value & mask;
            let count = count % bits;
            if count == 0 {
                value
            } else {
                ((value >> count) | (value << (bits - count))) & mask
            }
        };
        Self::from_masks(rotate(self.zeros) | !mask, rotate(self.ones))
    }

    /// Whether the value equals the zero-extension of its low `bits` bits.
    pub(in crate::optimize) fn is_zero_extended(&self, bits: u32) -> bool {
        self.zeros & !low_mask(bits) == !low_mask(bits)
    }

    /// Whether the value equals the sign-extension of its low `bits` bits.
    pub(in crate::optimize) fn is_sign_extended(&self, bits: u32) -> bool {
        self.sign_bits > 64 - bits.min(64)
    }

    /// Whether the value is known to be nonzero in the low `width` bits.
    pub(in crate::optimize) fn is_nonzero(&self, width: OpWidth) -> bool {
        self.ones & width.mask() != 0
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Every 4-bit value set described by a pair of masks, widened to 64 bits.
    fn domain() -> Vec<KnownBits> {
        let mut result = Vec::new();
        for zeros in 0..16u64 {
            for ones in 0..16u64 {
                if zeros & ones == 0 {
                    result.push(KnownBits::from_masks(zeros | !0xf, ones));
                }
            }
        }
        result
    }

    fn members(known: &KnownBits) -> impl Iterator<Item = u64> + '_ {
        (0..16u64).filter(move |value| contains(known, *value))
    }

    fn contains(known: &KnownBits, value: u64) -> bool {
        let sign_bits = if value >> 63 == 1 {
            value.leading_ones()
        } else {
            value.leading_zeros()
        };
        value & known.zeros == 0 && !value & known.ones == 0 && sign_bits >= known.sign_bits
    }

    #[test]
    fn binary_operations_contain_every_concrete_result() {
        type Case = (
            &'static str,
            fn(KnownBits, KnownBits) -> KnownBits,
            fn(u64, u64) -> u64,
        );
        let cases: [Case; 7] = [
            ("and", KnownBits::and, |a, b| a & b),
            ("or", KnownBits::or, |a, b| a | b),
            ("xor", KnownBits::xor, |a, b| a ^ b),
            ("add", KnownBits::add, u64::wrapping_add),
            ("sub", KnownBits::sub, u64::wrapping_sub),
            ("mul", KnownBits::mul, u64::wrapping_mul),
            ("join", KnownBits::join, |a, _| a),
        ];
        for left in domain() {
            for right in domain() {
                for (name, abstracted, concrete) in &cases {
                    let result = abstracted(left, right);
                    assert_eq!(result.zeros & result.ones, 0, "{name}");
                    for a in members(&left) {
                        for b in members(&right) {
                            let value = concrete(a, b);
                            assert!(contains(&result, value), "{name} {a:#x} {b:#x}");
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn unary_operations_contain_every_concrete_result() {
        for known in domain() {
            for value in members(&known) {
                // Spread the four bits over the sign, middle and low positions.
                for position in [0, 28, 60] {
                    let known = KnownBits::from_masks(
                        known.zeros.rotate_left(position),
                        known.ones << position,
                    );
                    let value = value << position;
                    assert!(contains(&known, value));
                    assert!(contains(&known.not(), !value));
                    for bits in [8, 16, 32, 64] {
                        let mask = low_mask(bits);
                        assert!(contains(&known.zero_extended(bits), value & mask));
                        assert!(contains(
                            &known.sign_extended(bits),
                            sign_extend(value, bits)
                        ));
                        assert!(contains(
                            &KnownBits::UNKNOWN.with_low(known, bits),
                            (0x5a5a_5a5a_5a5a_5a5a & !mask) | (value & mask)
                        ));
                    }
                    for count in [0, 1, 3, 31, 32, 63] {
                        assert!(contains(&known.shl(count), value << count));
                        assert!(contains(&known.shr(count), value >> count));
                        assert!(contains(
                            &known.sar(count),
                            ((value as i64) >> count) as u64
                        ));
                        assert!(contains(
                            &known.rotate_right(count, 64),
                            value.rotate_right(count)
                        ));
                        assert!(contains(
                            &known.rotate_right(count, 32),
                            u64::from((value as u32).rotate_right(count))
                        ));
                    }
                }
            }
        }
    }

    #[test]
    fn sign_bit_counts_follow_extensions() {
        let extended = KnownBits::UNKNOWN.sign_extended(32);
        assert_eq!(extended.sign_bits, 33);
        assert!(extended.is_sign_extended(32));
        assert!(!extended.is_sign_extended(31));
        assert!(extended.and(extended).is_sign_extended(32));
        assert!(!extended.add(extended).is_sign_extended(32));
        assert!(KnownBits::below(31).is_sign_extended(32));
        assert!(!KnownBits::below(32).is_sign_extended(32));
    }
}
