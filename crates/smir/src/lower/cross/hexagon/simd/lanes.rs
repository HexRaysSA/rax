//! Lane operations of a kernel. Each has the same result on every host. A
//! host without the direct instruction gets an equivalent sequence.
use super::{Kernel, Machine, Node, Op, Scalar, V};

/// Direction of a shift. The flag tells whether a right shift copies the sign.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in super::super) enum Shift {
    Left,
    Right(bool),
}

fn mask(bits: u8) -> u64 {
    u64::MAX >> (64 - bits)
}

impl Kernel {
    pub(super) fn neon(&self) -> bool {
        self.machine == Machine::Neon
    }

    /// Whether the code has the instructions of AVX-512.
    pub(super) fn long(&self) -> bool {
        self.size == 8
    }

    pub(in super::super) fn fill(&mut self, bits: u8, value: u64) -> V {
        let value = value & mask(bits);
        // Equal contents share one register.
        for narrow in [8, 16, 32] {
            let ones = mask(bits) / mask(narrow.min(bits));
            if narrow < bits && value == (value & mask(narrow)) * ones {
                return self.push(Op::Fill(narrow, value & mask(narrow)), &[]);
            }
        }
        self.push(Op::Fill(bits, value), &[])
    }

    pub(in super::super) fn table(&mut self, bytes: [u8; 16]) -> V {
        self.push(Op::Table(bytes), &[])
    }

    /// The low bits of a scalar in every lane.
    pub(in super::super) fn splat(&mut self, bits: u8, scalar: Scalar) -> V {
        match scalar {
            Scalar::Cell(cell) => self.push(Op::Splat(bits, cell), &[]),
            Scalar::Constant(value) => self.fill(bits, value),
        }
    }

    pub(in super::super) fn and(&mut self, a: V, b: V) -> V {
        self.push(Op::And, &[a, b])
    }

    pub(in super::super) fn or(&mut self, a: V, b: V) -> V {
        self.push(Op::Or, &[a, b])
    }

    pub(in super::super) fn xor(&mut self, a: V, b: V) -> V {
        self.push(Op::Xor, &[a, b])
    }

    /// a & !b
    pub(in super::super) fn clear(&mut self, a: V, b: V) -> V {
        self.push(Op::Clear, &[a, b])
    }

    pub(in super::super) fn not(&mut self, a: V) -> V {
        let ones = self.fill(8, 0xff);
        self.xor(a, ones)
    }

    /// Every byte of the mask is 0x00 or 0xff.
    pub(in super::super) fn select(&mut self, mask: V, yes: V, no: V) -> V {
        if self.machine == Machine::Sse {
            // PBLENDVB takes its mask from XMM0 only.
            let (yes, no) = (self.and(mask, yes), self.clear(no, mask));
            return self.or(yes, no);
        }
        self.push(Op::Select, &[mask, yes, no])
    }

    /// Bytes of `yes` where the byte of `control` has the bit, otherwise of
    /// `no`.
    pub(in super::super) fn choose_by_bit(&mut self, control: V, bit: u32, yes: V, no: V) -> V {
        if self.neon() || self.long() || self.machine == Machine::Sse {
            let one = self.fill(8, 1 << bit);
            let mask = self.has_common_bit(8, control, one);
            return self.select(mask, yes, no);
        }
        // VPBLENDVB only looks at the first bit of every byte of the mask.
        let mask = self.shl(16, control, 7 - bit as u8);
        self.push(Op::Select, &[mask, yes, no])
    }

    pub(in super::super) fn add(&mut self, bits: u8, a: V, b: V) -> V {
        if self.neon() {
            for (product, sum) in [(a, b), (b, a)] {
                let Node { op, from } = self.nodes[product as usize];
                if op == Op::Mul(bits) {
                    return self.push(Op::Accumulate(bits), &[from[0], from[1], sum]);
                }
            }
        }
        self.push(Op::Add(bits), &[a, b])
    }

    pub(in super::super) fn sub(&mut self, bits: u8, a: V, b: V) -> V {
        self.push(Op::Sub(bits), &[a, b])
    }

    pub(in super::super) fn negate(&mut self, bits: u8, a: V) -> V {
        let zero = self.fill(bits, 0);
        self.sub(bits, zero, a)
    }

    pub(in super::super) fn add_sat(&mut self, bits: u8, signed: bool, a: V, b: V) -> V {
        if self.neon() || bits < 32 {
            return self.push(Op::AddSat(bits, signed), &[a, b]);
        }
        if signed {
            // Overflow if both operands have the sign that the sum lacks.
            let sum = self.add(32, a, b);
            let (x, y) = (self.xor(a, sum), self.xor(b, sum));
            let overflow = self.and(x, y);
            self.saturate_word(sum, overflow, a)
        } else {
            let room = self.not(b);
            let limited = self.min(32, false, a, room);
            self.add(32, limited, b)
        }
    }

    pub(in super::super) fn sub_sat(&mut self, bits: u8, signed: bool, a: V, b: V) -> V {
        if self.neon() || bits < 32 {
            return self.push(Op::SubSat(bits, signed), &[a, b]);
        }
        if signed {
            let difference = self.sub(32, a, b);
            let (x, y) = (self.xor(a, b), self.xor(a, difference));
            let overflow = self.and(x, y);
            self.saturate_word(difference, overflow, a)
        } else {
            let high = self.max(32, false, a, b);
            self.sub(32, high, b)
        }
    }

    /// Replace words with a set sign bit in `overflow` by the limit on the
    /// side of `sign`.
    fn saturate_word(&mut self, value: V, overflow: V, sign: V) -> V {
        let overflow = self.shr(32, true, overflow, 31);
        let sign = self.shr(32, true, sign, 31);
        let greatest = self.fill(32, 0x7fff_ffff);
        let limit = self.xor(sign, greatest);
        self.select(overflow, limit, value)
    }

    /// Low half of the products.
    pub(in super::super) fn mul(&mut self, bits: u8, a: V, b: V) -> V {
        if bits != 8 || self.neon() {
            return self.push(Op::Mul(bits), &[a, b]);
        }
        let even = self.mul(16, a, b);
        let (x, y) = (self.odd(8, false, a), self.odd(8, false, b));
        let odd = self.mul(16, x, y);
        self.merge(8, even, odd)
    }

    pub(in super::super) fn min(&mut self, bits: u8, signed: bool, a: V, b: V) -> V {
        self.push(Op::Min(bits, signed), &[a, b])
    }

    pub(in super::super) fn max(&mut self, bits: u8, signed: bool, a: V, b: V) -> V {
        self.push(Op::Max(bits, signed), &[a, b])
    }

    pub(in super::super) fn clamp(
        &mut self,
        bits: u8,
        signed: bool,
        a: V,
        low: u64,
        high: u64,
    ) -> V {
        let (low, high) = (self.fill(bits, low), self.fill(bits, high));
        let bounded = self.max(bits, signed, a, low);
        self.min(bits, signed, bounded, high)
    }

    /// Halve every lane. Works for bytes, which AVX2 cannot shift.
    fn halve(&mut self, bits: u8, signed: bool, a: V) -> V {
        self.shr(bits, signed, a, 1)
    }

    /// (a + b + round) >> 1 in full precision.
    pub(in super::super) fn average(
        &mut self,
        bits: u8,
        signed: bool,
        round: bool,
        a: V,
        b: V,
    ) -> V {
        if self.neon() || (!signed && round && bits < 32) {
            return self.push(
                Op::Average {
                    bits,
                    signed,
                    round,
                },
                &[a, b],
            );
        }
        let different = self.xor(a, b);
        let half = self.halve(bits, signed, different);
        if round {
            let either = self.or(a, b);
            self.sub(bits, either, half)
        } else {
            let both = self.and(a, b);
            self.add(bits, both, half)
        }
    }

    /// (a - b) >> 1 in full precision.
    pub(in super::super) fn halving_sub(&mut self, bits: u8, signed: bool, a: V, b: V) -> V {
        if self.neon() {
            return self.push(Op::HalvingSub(bits, signed), &[a, b]);
        }
        let (x, y) = (self.halve(bits, signed, a), self.halve(bits, signed, b));
        let difference = self.sub(bits, x, y);
        let borrow = self.clear(b, a);
        let one = self.fill(bits, 1);
        let borrow = self.and(borrow, one);
        self.sub(bits, difference, borrow)
    }

    /// |a - b| as an unsigned lane.
    pub(in super::super) fn difference(&mut self, bits: u8, signed: bool, a: V, b: V) -> V {
        if self.neon() {
            return self.push(Op::Difference(bits, signed), &[a, b]);
        }
        let (high, low) = (self.max(bits, signed, a, b), self.min(bits, signed, a, b));
        self.sub(bits, high, low)
    }

    pub(in super::super) fn equal(&mut self, bits: u8, a: V, b: V) -> V {
        self.push(Op::Equal(bits), &[a, b])
    }

    pub(in super::super) fn is_zero(&mut self, bits: u8, a: V) -> V {
        let zero = self.fill(bits, 0);
        self.equal(bits, a, zero)
    }

    /// Mask of the lanes with a bit that both operands have.
    pub(in super::super) fn has_common_bit(&mut self, bits: u8, a: V, b: V) -> V {
        if self.neon() || self.long() {
            return self.push(Op::Common(bits), &[a, b]);
        }
        let common = self.and(a, b);
        let clear = self.is_zero(bits, common);
        self.not(clear)
    }

    /// Mask of the lanes with `a > b`.
    pub(in super::super) fn greater(&mut self, bits: u8, signed: bool, a: V, b: V) -> V {
        if signed || self.neon() || self.long() {
            return self.push(Op::Greater(bits, signed), &[a, b]);
        }
        let sign = self.fill(bits, 1 << (bits - 1));
        let (a, b) = (self.xor(a, sign), self.xor(b, sign));
        self.push(Op::Greater(bits, true), &[a, b])
    }

    pub(in super::super) fn abs(&mut self, bits: u8, a: V) -> V {
        self.push(Op::Abs(bits), &[a])
    }

    pub(in super::super) fn shl(&mut self, bits: u8, a: V, count: u8) -> V {
        if count == 0 {
            return a;
        }
        if bits == 8 && !self.neon() {
            let keep = self.fill(8, mask(8) << count);
            let shifted = self.push(Op::ShiftLeft(16, count), &[a]);
            return self.and(shifted, keep);
        }
        self.push(Op::ShiftLeft(bits, count), &[a])
    }

    pub(in super::super) fn shr(&mut self, bits: u8, signed: bool, a: V, count: u8) -> V {
        if count == 0 {
            return a;
        }
        let direct = bits > 8 && !(signed && bits == 64 && !self.long());
        if self.neon() || direct {
            return self.push(Op::ShiftRight(bits, count, signed), &[a]);
        }
        let shifted = if bits == 8 {
            let keep = self.fill(8, mask(8) >> count);
            let shifted = self.push(Op::ShiftRight(16, count, false), &[a]);
            self.and(shifted, keep)
        } else {
            self.push(Op::ShiftRight(64, count, false), &[a])
        };
        if !signed {
            return shifted;
        }
        self.extend_sign(bits, shifted, bits - count)
    }

    /// Copy bit `width - 1` of a lane to all higher bits, which are zero.
    fn extend_sign(&mut self, bits: u8, a: V, width: u8) -> V {
        let sign = self.fill(bits, 1 << (width - 1));
        let flipped = self.xor(a, sign);
        self.sub(bits, flipped, sign)
    }

    /// Shift all lanes by a scalar modulo the lane width.
    pub(in super::super) fn shift(&mut self, shift: Shift, bits: u8, a: V, count: Scalar) -> V {
        let limit = u64::from(bits - 1);
        if let Scalar::Constant(count) = count {
            let count = (count & limit) as u8;
            return match shift {
                Shift::Left => self.shl(bits, a, count),
                Shift::Right(signed) => self.shr(bits, signed, a, count),
            };
        }
        if self.neon() {
            let count = self.splat(8, count);
            // Only the low byte of a lane counts.
            let limit = self.fill(8, limit);
            let count = self.and(count, limit);
            return self.shift_lanes(shift, bits, a, count);
        }
        let count = self.splat(64, count);
        let limit = self.fill(64, limit);
        let count = self.and(count, limit);
        self.shift_by(shift, bits, a, count)
    }

    fn shift_by(&mut self, shift: Shift, bits: u8, a: V, count: V) -> V {
        if bits != 8 {
            return match shift {
                Shift::Left => self.push(Op::LeftBy(bits), &[a, count]),
                Shift::Right(signed) => self.push(Op::RightBy(bits, signed), &[a, count]),
            };
        }
        let even = self.even(8, matches!(shift, Shift::Right(true)), a);
        let odd = self.odd(8, matches!(shift, Shift::Right(true)), a);
        let even = self.shift_by(shift, 16, even, count);
        let odd = self.shift_by(shift, 16, odd, count);
        self.merge(8, even, odd)
    }

    /// Shift every lane by its lane of `counts`, from zero to the lane width.
    pub(in super::super) fn shift_lanes(&mut self, shift: Shift, bits: u8, a: V, counts: V) -> V {
        if self.neon() {
            return match shift {
                Shift::Left => self.push(Op::LeftLanes(bits, false), &[a, counts]),
                Shift::Right(signed) => {
                    let back = self.negate(8, counts);
                    self.push(Op::LeftLanes(bits, signed), &[a, back])
                }
            };
        }
        if self.long() && bits > 8 {
            return match shift {
                Shift::Left => self.push(Op::LeftLanes(bits, false), &[a, counts]),
                Shift::Right(signed) => self.push(Op::RightLanes(bits, signed), &[a, counts]),
            };
        }
        if bits == 16 && shift == Shift::Left {
            let factors = self.powers(counts);
            return self.mul(16, a, factors);
        }
        if bits < 32 {
            // AVX2 only has lanes of 32 and 64 bits, and AVX-512 none of 8.
            let signed = shift == Shift::Right(true);
            let (even, odd) = (self.even(bits, signed, a), self.odd(bits, signed, a));
            let low = self.even(bits, false, counts);
            let high = self.odd(bits, false, counts);
            let even = self.shift_lanes(shift, 2 * bits, even, low);
            let odd = self.shift_lanes(shift, 2 * bits, odd, high);
            return self.merge(bits, even, odd);
        }
        match shift {
            Shift::Left => self.push(Op::LeftLanes(bits, false), &[a, counts]),
            Shift::Right(true) if bits == 64 => {
                // Shift the complement of negative lanes.
                let zero = self.fill(64, 0);
                let sign = self.greater(64, true, zero, a);
                let positive = self.xor(a, sign);
                let shifted = self.push(Op::RightLanes(64, false), &[positive, counts]);
                self.xor(shifted, sign)
            }
            Shift::Right(signed) => self.push(Op::RightLanes(bits, signed), &[a, counts]),
        }
    }

    /// Powers of two in halfwords for counts up to 16.
    fn powers(&mut self, counts: V) -> V {
        let low = self.table(std::array::from_fn(|n| if n < 8 { 1 << n } else { 0 }));
        let high = self.table(std::array::from_fn(
            |n| if n < 8 { 0 } else { 1 << (n - 8) },
        ));
        // Bit 7 of an index yields zero. It is set for the count 16 and in
        // the high byte.
        let bias = self.fill(16, 0x8070);
        let indices = self.add(16, counts, bias);
        let (low, high) = (self.shuffle(low, indices), self.shuffle(high, indices));
        let high = self.shl(16, high, 8);
        self.or(low, high)
    }

    /// Shift signed lanes right by their lanes of `counts`, and set the low
    /// bit of every result that lost set bits. Lanes of 16 bits must be below
    /// 2^13 in magnitude. A count can exceed the lane width.
    pub(super) fn shift_right_odd(&mut self, bits: u8, a: V, counts: V) -> V {
        let (shifted, exact) = if bits == 16 && !self.neon() && !self.long() {
            // The high halves of products with 2^(16 - count) are the results,
            // and the low halves hold what is lost. Two bits of the factor go
            // to the other operand, since the factors are signed.
            let limit = self.fill(16, 14);
            let counts = self.min(16, true, counts, limit);
            let left = self.sub(16, limit, counts);
            let factors = self.powers(left);
            let a = self.shl(16, a, 2);
            let lost = self.mul(16, a, factors);
            let shifted = self.push(Op::HighProducts(true), &[a, factors]);
            (shifted, self.is_zero(16, lost))
        } else {
            let limit = self.fill(bits, u64::from(bits - 1));
            let counts = self.min(bits, true, counts, limit);
            let shifted = self.shift_lanes(Shift::Right(true), bits, a, counts);
            let restored = self.shift_lanes(Shift::Left, bits, shifted, counts);
            (shifted, self.equal(bits, restored, a))
        };
        let one = self.fill(bits, 1);
        let odd = self.clear(one, exact);
        self.or(shifted, odd)
    }

    pub(in super::super) fn zip_low(&mut self, bits: u8, a: V, b: V) -> V {
        self.push(Op::ZipLow(bits), &[a, b])
    }

    pub(in super::super) fn zip_high(&mut self, bits: u8, a: V, b: V) -> V {
        self.push(Op::ZipHigh(bits), &[a, b])
    }

    /// Every even lane in turn with the odd lane behind it. The lanes are at
    /// most half a block.
    pub(in super::super) fn exchange_lanes(&mut self, bits: u16, a: V) -> V {
        if self.neon() || bits >= 32 {
            return self.push(Op::Exchange(bits), &[a]);
        }
        let order = self.table(std::array::from_fn(|n| (n ^ usize::from(bits / 8)) as u8));
        self.shuffle(a, order)
    }

    /// Lanes of one half, extended to twice the width.
    pub(in super::super) fn extend_half(&mut self, bits: u8, signed: bool, high: bool, a: V) -> V {
        if self.neon() {
            return self.push(Op::Extend { bits, signed, high }, &[a]);
        }
        let zero = self.fill(bits, 0);
        let upper = if signed {
            self.greater(bits, true, zero, a)
        } else {
            zero
        };
        if high {
            self.zip_high(bits, a, upper)
        } else {
            self.zip_low(bits, a, upper)
        }
    }

    /// The vector with the low word of a scalar in its first lane.
    pub(in super::super) fn with_first_word(&mut self, a: V, scalar: Scalar) -> V {
        let word = self.splat(32, scalar);
        self.push(Op::FirstWord, &[word, a])
    }

    /// Even lanes of `a`, then those of `b`.
    pub(in super::super) fn gather_even(&mut self, bits: u8, a: V, b: V) -> V {
        if self.neon() || bits == 32 {
            return self.push(Op::Even(bits), &[a, b]);
        }
        let (a, b) = (self.even(bits, false, a), self.even(bits, false, b));
        self.pack_unsigned(bits, a, b)
    }

    /// Odd lanes of `a`, then those of `b`.
    pub(in super::super) fn gather_odd(&mut self, bits: u8, a: V, b: V) -> V {
        if self.neon() || bits == 32 {
            return self.push(Op::Odd(bits), &[a, b]);
        }
        let (a, b) = (self.odd(bits, false, a), self.odd(bits, false, b));
        self.pack_unsigned(bits, a, b)
    }

    /// Even or odd lanes of `a` and then of `b`, for a kernel that needs both
    /// kinds from the same operands.
    pub(in super::super) fn gather(&mut self, bits: u8, odd: bool, a: V, b: V) -> V {
        if self.neon() || bits == 32 {
            let op = if odd { Op::Odd(bits) } else { Op::Even(bits) };
            return self.push(op, &[a, b]);
        }
        // Both kinds come from operands with the even lanes in front.
        let bytes = usize::from(bits / 8);
        let order = self.table(std::array::from_fn(|n| {
            let lane = n / bytes;
            let from = (2 * lane) % (16 / bytes) + 2 * lane / (16 / bytes);
            (from * bytes + n % bytes) as u8
        }));
        let (a, b) = (self.shuffle(a, order), self.shuffle(b, order));
        if odd {
            self.zip_high(64, a, b)
        } else {
            self.zip_low(64, a, b)
        }
    }

    fn pack_unsigned(&mut self, bits: u8, a: V, b: V) -> V {
        self.push(
            Op::PackSat {
                bits,
                signed: false,
            },
            &[a, b],
        )
    }

    /// Saturate signed lanes of twice the width, those of `a` first.
    pub(in super::super) fn pack_sat(&mut self, bits: u8, signed: bool, a: V, b: V) -> V {
        self.push(Op::PackSat { bits, signed }, &[a, b])
    }

    /// Lanes of `even` and `odd` in turn, limited to the range of half the
    /// width. The flags tell whether the lanes and the results are signed.
    pub(in super::super) fn merge_sat(
        &mut self,
        bits: u8,
        [from, to]: [bool; 2],
        even: V,
        odd: V,
    ) -> V {
        if self.neon() && (from || !to) {
            let op = Op::Narrow { bits, from, to };
            let (even, odd) = (self.push(op, &[even]), self.push(op, &[odd]));
            return self.zip_low(bits, even, odd);
        }
        if from {
            let packed = self.pack_sat(bits, to, even, odd);
            let bytes = usize::from(bits / 8);
            let order = self.table(std::array::from_fn(|n| {
                let (lane, byte) = (n / bytes, n % bytes);
                (lane / 2 * bytes + lane % 2 * 8 + byte) as u8
            }));
            return self.shuffle(packed, order);
        }
        let high = mask(if to { bits - 1 } else { bits });
        let high = self.fill(2 * bits, high);
        let [even, odd] = [even, odd].map(|wide| self.min(2 * bits, false, wide, high));
        self.merge(bits, even, odd)
    }

    /// Even lanes, extended to twice the width.
    pub(in super::super) fn even(&mut self, bits: u8, signed: bool, a: V) -> V {
        if signed && bits < 32 {
            let high = self.shl(2 * bits, a, bits);
            return self.shr(2 * bits, true, high, bits);
        }
        let low = self.fill(2 * bits, mask(bits));
        let low = self.and(a, low);
        if signed {
            self.extend_sign(64, low, 32)
        } else {
            low
        }
    }

    /// Odd lanes, extended to twice the width.
    pub(in super::super) fn odd(&mut self, bits: u8, signed: bool, a: V) -> V {
        self.shr(2 * bits, signed, a, bits)
    }

    /// Low halves of the lanes of `even` and `odd` in turn. The lanes have
    /// twice the given width.
    pub(in super::super) fn merge(&mut self, bits: u8, even: V, odd: V) -> V {
        if self.neon() {
            return self.push(Op::EvenPairs(bits), &[even, odd]);
        }
        if bits == 64 {
            return self.zip_low(64, even, odd);
        }
        let odd = self.shl(2 * bits, odd, bits);
        if self.long() {
            let low = self.fill(2 * bits, mask(bits));
            return self.select(low, even, odd);
        }
        if bits == 16 {
            return self.push(Op::BlendOdd, &[even, odd]);
        }
        let even = self.even(bits, false, even);
        self.or(even, odd)
    }

    /// High halves of the lanes of `even` and `odd` in turn.
    pub(in super::super) fn merge_high(&mut self, bits: u8, even: V, odd: V) -> V {
        if self.neon() {
            return self.push(Op::OddPairs(bits), &[even, odd]);
        }
        if bits == 64 {
            return self.zip_high(64, even, odd);
        }
        let even = self.odd(bits, false, even);
        if bits == 16 && !self.long() {
            return self.push(Op::BlendOdd, &[even, odd]);
        }
        let low = self.fill(2 * bits, mask(bits));
        if self.long() {
            return self.select(low, even, odd);
        }
        let odd = self.clear(odd, low);
        self.or(even, odd)
    }

    /// Bytes of a table at indices below 16.
    pub(in super::super) fn shuffle(&mut self, table: V, indices: V) -> V {
        self.push(Op::Shuffle, &[table, indices])
    }

    /// Bytes of a table, or zero for an index of 16 and above.
    pub(in super::super) fn lookup(&mut self, table: V, indices: V) -> V {
        if self.neon() {
            return self.shuffle(table, indices);
        }
        // Set bit 7 of these indices. VPSHUFB ignores bits 4 to 6.
        let bias = self.fill(8, 0x70);
        let indices = self.add_sat(8, false, indices, bias);
        self.shuffle(table, indices)
    }

    /// 16 bytes of `a` and `b` in a row, from the given one on.
    pub(in super::super) fn extract(&mut self, a: V, b: V, first: u8) -> V {
        match first {
            0 => a,
            16 => b,
            _ => self.push(Op::Extract(first), &[a, b]),
        }
    }

    /// Products of the lanes in the low and in the high half.
    fn half_products(&mut self, bits: u8, signed: bool, a: V, b: V) -> [V; 2] {
        [false, true].map(|high| self.push(Op::Products { bits, signed, high }, &[a, b]))
    }

    /// Products of the even or the odd lanes in lanes of twice the width.
    pub(in super::super) fn products(
        &mut self,
        bits: u8,
        odd: bool,
        signed: [bool; 2],
        a: V,
        b: V,
    ) -> V {
        if signed[0] == signed[1] && self.neon() {
            let [low, high] = self.half_products(bits, signed[0], a, b);
            return if odd {
                self.gather_odd(2 * bits, low, high)
            } else {
                self.gather_even(2 * bits, low, high)
            };
        }
        if signed[0] == signed[1] && bits == 16 {
            let low = self.mul(16, a, b);
            let high = self.push(Op::HighProducts(signed[0]), &[a, b]);
            return if odd {
                self.merge_high(16, low, high)
            } else {
                self.merge(16, low, high)
            };
        }
        let (a, b) = if odd {
            (self.odd(bits, signed[0], a), self.odd(bits, signed[1], b))
        } else {
            (self.even(bits, signed[0], a), self.even(bits, signed[1], b))
        };
        self.mul(2 * bits, a, b)
    }

    /// Products of the words in two registers with 64-bit lanes. Their order
    /// depends on the host. `extend_words` and `merge_words` use the same one.
    pub(in super::super) fn word_products(&mut self, signed: bool, a: V, b: V) -> [V; 2] {
        if self.neon() {
            return self.half_products(32, signed, a, b);
        }
        let even = self.push(Op::EvenProducts(signed), &[a, b]);
        let (a, b) = (self.odd(32, false, a), self.odd(32, false, b));
        [even, self.push(Op::EvenProducts(signed), &[a, b])]
    }

    /// Words with their sign in the order of `word_products`.
    pub(in super::super) fn extend_words(&mut self, a: V) -> [V; 2] {
        if self.neon() {
            let sign = self.shr(32, true, a, 31);
            return [self.zip_low(32, a, sign), self.zip_high(32, a, sign)];
        }
        let even = self.even(32, true, a);
        let odd = self.shr(64, false, a, 32);
        [even, self.extend_sign(64, odd, 32)]
    }

    /// Low words of 64-bit lanes in the order of `word_products`.
    pub(in super::super) fn merge_words(&mut self, pair: [V; 2]) -> V {
        if self.neon() {
            self.gather_even(32, pair[0], pair[1])
        } else {
            self.merge(32, pair[0], pair[1])
        }
    }

    /// Words from signed 64-bit lanes in the order of `word_products`,
    /// limited to the range of a word.
    pub(in super::super) fn saturate_words(&mut self, pair: [V; 2]) -> V {
        if self.neon() {
            return self.pack_sat(32, true, pair[0], pair[1]);
        }
        let greatest = self.fill(64, 0x7fff_ffff);
        let least = self.fill(64, 0xffff_ffff_8000_0000);
        let limited = pair.map(|a| {
            let above = self.greater(64, true, a, greatest);
            let bounded = self.select(above, greatest, a);
            let below = self.greater(64, true, least, bounded);
            self.select(below, least, bounded)
        });
        self.merge_words(limited)
    }

    /// Low halves of the signed products of halfwords or words shifted right
    /// by `count`, and low halves of the products.
    pub(super) fn shifted_products(&mut self, bits: u8, count: u8, a: V, b: V) -> [V; 2] {
        if bits == 32 {
            let pair = self.word_products(true, a, b);
            let shifted = pair.map(|product| self.shr(64, false, product, count));
            return [self.merge_words(shifted), self.merge_words(pair)];
        }
        if self.neon() {
            let pair = self.half_products(16, true, a, b);
            let shifted = pair.map(|product| self.shr(32, false, product, count));
            return [shifted, pair].map(|[low, high]| self.gather_even(16, low, high));
        }
        let low = self.mul(16, a, b);
        let high = self.push(Op::HighProducts(true), &[a, b]);
        let below = self.shr(16, false, low, count);
        let above = self.shl(16, high, 16 - count);
        [self.or(above, below), low]
    }

    /// Products of unsigned halfwords, shifted right by 16.
    pub(in super::super) fn high_products(&mut self, a: V, b: V) -> V {
        if !self.neon() {
            return self.push(Op::HighProducts(false), &[a, b]);
        }
        let [low, high] = self.half_products(16, false, a, b);
        self.gather_odd(16, low, high)
    }

    /// Saturated (2 * a * b + round) >> 16 for signed halfwords.
    pub(in super::super) fn doubled_products(&mut self, round: bool, a: V, b: V) -> V {
        if self.neon() {
            return self.push(Op::DoubledProducts { round }, &[a, b]);
        }
        let result = if round {
            self.push(Op::RoundedProducts, &[a, b])
        } else {
            let high = self.push(Op::HighProducts(true), &[a, b]);
            let low = self.mul(16, a, b);
            let (high, low) = (self.shl(16, high, 1), self.shr(16, false, low, 15));
            self.or(high, low)
        };
        // 0x8000 only results from two factors of -0x8000.
        let sign = self.fill(16, 0x8000);
        let overflow = self.equal(16, result, sign);
        self.xor(result, overflow)
    }

    /// Sums of the even and the odd lane in lanes of twice the width.
    pub(in super::super) fn pair_sums(&mut self, bits: u8, signed: bool, a: V) -> V {
        if self.neon() {
            return self.push(Op::PairSums(bits, signed), &[a]);
        }
        if signed && bits == 16 {
            let ones = self.fill(16, 1);
            return self.push(Op::MulAdd, &[a, ones]);
        }
        let (even, odd) = (self.even(bits, signed, a), self.odd(bits, signed, a));
        self.add(2 * bits, even, odd)
    }

    /// Sums of the products of an even and the next odd lane, modulo the
    /// width of the result.
    pub(in super::super) fn dot_products(&mut self, bits: u8, signed: [bool; 2], a: V, b: V) -> V {
        if bits == 16 && signed == [true; 2] && !self.neon() {
            return self.push(Op::MulAdd, &[a, b]);
        }
        let even = self.products(bits, false, signed, a, b);
        let odd = self.products(bits, true, signed, a, b);
        self.add(2 * bits, even, odd)
    }

    /// Sums of the products of four bytes.
    pub(in super::super) fn byte_dot_products(&mut self, signed: [bool; 2], a: V, b: V) -> V {
        let parts = [false, true].map(|odd| {
            if self.neon() {
                // A product has a sign unless both factors are unsigned.
                let products = self.products(8, odd, signed, a, b);
                return self.pair_sums(16, signed != [false; 2], products);
            }
            let (a, b) = if odd {
                (self.odd(8, signed[0], a), self.odd(8, signed[1], b))
            } else {
                (self.even(8, signed[0], a), self.even(8, signed[1], b))
            };
            self.push(Op::MulAdd, &[a, b])
        });
        self.add(32, parts[0], parts[1])
    }

    /// Saturated sum of three signed words.
    pub(in super::super) fn add_three_sat(&mut self, a: V, b: V, c: V) -> V {
        // Terms of the same sign can saturate one after the other. Terms of
        // different signs have an exact sum, which is added at once.
        let different = self.xor(b, c);
        let different = self.shr(32, true, different, 31);
        let sum = self.add(32, b, c);
        let first = self.select(different, sum, b);
        let second = self.clear(c, different);
        let partial = self.add_sat(32, true, a, first);
        self.add_sat(32, true, partial, second)
    }

    /// Number of set bits of every lane.
    pub(in super::super) fn count_ones(&mut self, bits: u8, a: V) -> V {
        let bytes = if self.neon() {
            self.push(Op::CountOnes, &[a])
        } else {
            let table = self.table(std::array::from_fn(|n| n.count_ones() as u8));
            let nibble = self.fill(8, 0x0f);
            let low = self.and(a, nibble);
            let high = self.shr(16, false, a, 4);
            let high = self.and(high, nibble);
            let (low, high) = (self.shuffle(table, low), self.shuffle(table, high));
            self.add(8, low, high)
        };
        let mut sums = bytes;
        for width in [8, 16] {
            if width < bits {
                sums = self.pair_sums(width, false, sums);
            }
        }
        sums
    }

    /// Leading zeros, or the copies of the sign bit that follow it.
    pub(in super::super) fn count_leading(&mut self, bits: u8, signs: bool, a: V) -> V {
        if self.neon() {
            let op = if signs {
                Op::CountSigns(bits)
            } else {
                Op::CountZeros(bits)
            };
            return self.push(op, &[a]);
        }
        if signs {
            let sign = self.shr(bits, true, a, bits - 1);
            let changes = self.xor(a, sign);
            let zeros = self.count_leading(bits, false, changes);
            let one = self.fill(bits, 1);
            return self.sub(bits, zeros, one);
        }
        if bits == 32 && self.long() {
            return self.push(Op::CountZeros(32), &[a]);
        }
        if bits == 32 {
            // The exponent of a binary32 number. Without the bit below the
            // first one, rounding does not reach the next exponent. A set
            // sign bit yields a negative number, and zero has no exponent.
            let half = self.shr(32, false, a, 1);
            let leading = self.clear(a, half);
            let number = self.words_to_singles(leading);
            let exponent = self.shr(32, false, number, 23);
            let greatest = self.fill(32, 158);
            let zeros = self.sub(32, greatest, exponent);
            return self.clamp(32, true, zeros, 0, 32);
        }
        // Zeros of the nibbles, then of the low part of every lane if its
        // high part is zero.
        let table = self.table(std::array::from_fn(|n| (n as u8).leading_zeros() as u8 - 4));
        let nibble = self.fill(8, 0x0f);
        let low = self.and(a, nibble);
        let high = self.shr(16, false, a, 4);
        let high = self.and(high, nibble);
        let (low, high) = (self.shuffle(table, low), self.shuffle(table, high));
        let counts = self.add_low(8, 4, high, low);
        if bits == 8 {
            return counts;
        }
        let (low, high) = (self.even(8, false, counts), self.odd(8, false, counts));
        self.add_low(16, 8, high, low)
    }

    /// `high`, plus `low` where `high` has the greatest count.
    fn add_low(&mut self, bits: u8, greatest: u8, high: V, low: V) -> V {
        let greatest = self.fill(bits, greatest.into());
        let zero = self.equal(bits, high, greatest);
        let low = self.and(low, zero);
        self.add(bits, high, low)
    }
}
