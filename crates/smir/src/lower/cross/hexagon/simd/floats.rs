//! Binary16 and binary32 lanes of a kernel. The host rounds to nearest even
//! and keeps subnormal numbers, which is its state outside of guest code.
//! Status flags of the host are not visible to the guest.
use super::{Kernel, Op, V};

/// Bits of the binary32 numbers 2^n.
pub(in super::super) const fn power_of_two(n: i32) -> u64 {
    ((n + 127) as u64) << 23
}

/// Bits of infinity.
const fn infinity(bits: u8) -> u64 {
    if bits == 16 { 0x7c00 } else { 0x7f80_0000 }
}

impl Kernel {
    pub(in super::super) fn float_add(&mut self, a: V, b: V) -> V {
        self.push(Op::FloatAdd, &[a, b])
    }

    pub(in super::super) fn float_sub(&mut self, a: V, b: V) -> V {
        self.push(Op::FloatSub, &[a, b])
    }

    pub(in super::super) fn float_mul(&mut self, a: V, b: V) -> V {
        self.push(Op::FloatMul, &[a, b])
    }

    /// The rounded sum of two numbers and what the rounding removed. The
    /// second result is a NaN if the first one is not finite.
    fn exact_sum(&mut self, a: V, b: V) -> [V; 2] {
        let sum = self.float_add(a, b);
        let second = self.float_sub(sum, a);
        let first = self.float_sub(sum, second);
        let (first, second) = (self.float_sub(a, first), self.float_sub(b, second));
        [sum, self.float_add(first, second)]
    }

    /// Mask of the binary32 lanes that are neither zero nor a NaN.
    fn is_nonzero(&mut self, a: V) -> V {
        let magnitude = self.magnitude(32, a);
        let nan = self.is_nan(32, magnitude);
        let zero = self.fill(32, 0);
        let positive = self.greater(32, true, magnitude, zero);
        self.clear(positive, nan)
    }

    /// Sum of two numbers, rounded to an odd significand unless it is exact.
    /// A later rounding to fewer bits then yields the correct result of a
    /// single rounding.
    pub(in super::super) fn add_odd(&mut self, a: V, b: V) -> V {
        let [sum, rest] = self.exact_sum(a, b);
        let inexact = self.is_nonzero(rest);
        let one = self.fill(32, 1);
        let even = self.clear(one, sum);
        let even = self.is_nonzero_word(even);
        let inexact = self.and(inexact, even);
        // The next number on the side of the exact sum.
        let direction = self.xor(sum, rest);
        let direction = self.shr(32, true, direction, 31);
        let step = self.or(direction, one);
        let step = self.and(step, inexact);
        self.add(32, sum, step)
    }

    fn is_nonzero_word(&mut self, a: V) -> V {
        let zero = self.fill(32, 0);
        self.greater(32, true, a, zero)
    }

    /// Sum of three numbers with a single rounding. Boldo and Melquiond,
    /// "Emulation of a FMA and correctly rounded sums: proved algorithms using
    /// rounding to odd", IEEE Transactions on Computers 57(4), 2008.
    pub(in super::super) fn add_three(&mut self, a: V, b: V, c: V) -> V {
        let [high, low] = self.exact_sum(b, c);
        let [sum, rest] = self.exact_sum(a, high);
        let rest = self.add_odd(rest, low);
        let result = self.float_add(sum, rest);
        // The sum has the correct sign if it is zero, and is the result if it
        // is not finite.
        let inexact = self.is_nonzero(rest);
        self.select(inexact, result, sum)
    }

    /// Binary32 numbers from signed words.
    pub(in super::super) fn words_to_singles(&mut self, a: V) -> V {
        self.push(Op::FloatFromWords, &[a])
    }

    /// Lanes without the sign bit.
    pub(in super::super) fn magnitude(&mut self, bits: u8, a: V) -> V {
        let magnitude = self.fill(bits, u64::MAX >> (65 - bits));
        self.and(a, magnitude)
    }

    fn is_nan(&mut self, bits: u8, magnitude: V) -> V {
        let infinity = self.fill(bits, infinity(bits));
        self.greater(bits, true, magnitude, infinity)
    }

    /// Replace every NaN by the one of HVX, which has all bits except for
    /// the sign.
    pub(in super::super) fn canonical(&mut self, bits: u8, a: V) -> V {
        let magnitude = self.magnitude(bits, a);
        let nan = self.is_nan(bits, magnitude);
        let quiet = self.fill(bits, u64::MAX >> (65 - bits));
        self.select(nan, quiet, a)
    }

    /// Binary32 numbers from the even or the odd binary16 lanes.
    pub(in super::super) fn singles(&mut self, odd: bool, a: V) -> V {
        let halves = match (self.neon(), odd) {
            (true, false) => self.gather_even(16, a, a),
            (true, true) => self.gather_odd(16, a, a),
            (false, false) => self.even(16, false, a),
            (false, true) => self.odd(16, false, a),
        };
        self.push(Op::FloatWiden, &[halves])
    }

    /// Binary16 numbers from binary32 lanes, those of `even` in even lanes.
    pub(in super::super) fn halves(&mut self, even: V, odd: V) -> V {
        let [even, odd] = [even, odd].map(|a| self.push(Op::FloatNarrow, &[a]));
        if self.neon() {
            return self.zip_low(16, even, odd);
        }
        let odd = self.shl(32, odd, 16);
        self.or(even, odd)
    }

    /// Integers from binary32 numbers, limited to a range of at most 16
    /// bits. A NaN of any sign yields the greatest integer.
    pub(in super::super) fn singles_to_words(&mut self, a: V, low: u64, high: u64) -> V {
        let magnitude = self.magnitude(32, a);
        let nan = self.is_nan(32, magnitude);
        let sign = self.fill(32, 1 << 31);
        let sign = self.and(a, sign);
        let sign = self.clear(sign, nan);
        // Hosts disagree about numbers outside of the range of a word.
        let beyond = self.fill(32, power_of_two(16));
        let limited = self.min(32, true, magnitude, beyond);
        let limited = self.or(limited, sign);
        let words = self.push(Op::FloatToWords, &[limited]);
        self.clamp(32, true, words, low, high)
    }
}
