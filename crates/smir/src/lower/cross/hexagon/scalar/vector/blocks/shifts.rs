//! Shifts by a scalar or by the lanes of another vector, and the shifts that
//! interleave two vectors of wide lanes into one of narrow lanes.
use super::*;
use crate::ir::types::{ShiftOp, VShiftVKind};

/// Rounding, saturation and signedness of a narrowing shift.
#[derive(Clone, Copy)]
struct Narrowing {
    /// Width of a result.
    bits: u8,
    signed: bool,
    round: bool,
    /// Zero for no saturation, one for a signed and two for an unsigned range.
    range: u8,
}

impl Narrowing {
    /// Add the last bit that a shift removes. It is set in `last`, which is
    /// zero for a distance of zero.
    fn round(self, k: &mut Kernel, wide: V, shifted: V, last: V) -> V {
        let bits = 2 * self.bits;
        let removed = k.and(wide, last);
        let clear = k.is_zero(bits, removed);
        let one = k.fill(bits, 1);
        let raised = k.add(bits, shifted, one);
        k.add(bits, raised, clear)
    }

    fn saturate(self, k: &mut Kernel, value: V) -> V {
        let bits = 2 * self.bits;
        let (low, high) = match self.range {
            0 => return value,
            1 => (u64::MAX << (self.bits - 1), (1u64 << (self.bits - 1)) - 1),
            _ => (0, (1u64 << self.bits) - 1),
        };
        if self.signed {
            k.clamp(bits, true, value, low, high)
        } else {
            let high = k.fill(bits, high);
            k.min(bits, false, value, high)
        }
    }
}

fn amount(value: &SrcOperand) -> Option<Value> {
    Some(match *value {
        SrcOperand::Reg(source) => source.into(),
        SrcOperand::Imm(value) | SrcOperand::Imm64(value) => (value as u64).into(),
        _ => return None,
    })
}

impl<H: Host> Compiler<'_, H> {
    fn uniform_shift(
        &mut self,
        dst: VReg,
        src: VReg,
        count: &SrcOperand,
        shift: Shift,
        bits: u8,
        acc: bool,
    ) -> Option<()> {
        let inputs = [self.vector(src)?];
        let old = self.previous(dst, acc)?;
        let [count] = self.scalars(Expr::default(), [amount(count)?])?;
        let inputs = [inputs[0], old.unwrap_or(inputs[0])];
        self.vertical(inputs, [(dst, Vector)], |k, [a, old]| {
            let shifted = k.shift(shift, bits, a, count);
            let sum = acc.then(|| k.add(bits, shifted, old));
            Some([sum.unwrap_or(shifted)])
        })
    }

    /// Negative counts shift in the other direction. Their size can reach the
    /// width of a lane.
    fn variable_shift(
        &mut self,
        dst: VReg,
        src: VReg,
        amount: VReg,
        bits: u8,
        kind: VShiftVKind,
    ) -> Option<()> {
        if bits == 8 {
            return None;
        }
        let inputs = [self.vector(src)?, self.vector(amount)?];
        let (forward, reverse) = match kind {
            VShiftVKind::AshiftL => (Shift::Left, Shift::Right(true)),
            VShiftVKind::AshiftR => (Shift::Right(true), Shift::Left),
            VShiftVKind::LshiftR => (Shift::Right(false), Shift::Left),
        };
        self.vertical(inputs, [(dst, Vector)], |k, [a, count]| {
            let unused = bits - (bits.trailing_zeros() as u8 + 1);
            let count = k.shl(bits, count, unused);
            let count = k.shr(bits, true, count, unused);
            let negative = k.shr(bits, true, count, bits - 1);
            let size = k.abs(bits, count);
            let ahead = k.shift_lanes(forward, bits, a, size);
            let back = k.shift_lanes(reverse, bits, a, size);
            Some([k.select(negative, back, ahead)])
        })
    }

    fn rotate(&mut self, dst: VReg, src: VReg, amount: VReg) -> Option<()> {
        let inputs = [self.vector(src)?, self.vector(amount)?];
        self.vertical(inputs, [(dst, Vector)], |k, [a, count]| {
            let limit = k.fill(32, 31);
            let count = k.and(count, limit);
            let width = k.fill(32, 32);
            // A distance of 32 shifts everything out.
            let rest = k.sub(32, width, count);
            let low = k.shift_lanes(Shift::Right(false), 32, a, count);
            let high = k.shift_lanes(Shift::Left, 32, a, rest);
            Some([k.or(low, high)])
        })
    }

    /// Shift words in the high half of 64-bit lanes to the left or right by
    /// their distances from -64 to 63. The prior low word fills the bits that
    /// get free on both sides.
    fn shift_into_blocks(&mut self, dst: [VReg; 2], src: VReg, amount: VReg) -> Option<()> {
        if dst[0] == dst[1] {
            return None;
        }
        let inputs = [
            self.vector(src)?,
            self.vector(amount)?,
            self.vector(dst[0])?,
        ];
        let results = dst.map(|reg| (reg, Vector));
        self.vertical(inputs, results, |k, [a, count, old]| {
            let count = k.shl(32, count, 25);
            let count = k.shr(32, true, count, 25);
            let sign = k.shr(32, true, count, 31);
            let distance = k.abs(32, count);
            let words = k.fill(64, u32::MAX.into());
            let [even, odd] = [false, true].map(|odd| {
                let (value, fill, distance, left) = if odd {
                    let high = k.odd(32, false, old);
                    let sign = k.odd(32, true, sign);
                    let old = k.clear(old, words);
                    let distance = k.odd(32, false, distance);
                    (k.clear(a, words), k.or(old, high), distance, sign)
                } else {
                    let high = k.shl(64, old, 32);
                    let sign = k.even(32, true, sign);
                    let old = k.even(32, false, old);
                    let distance = k.even(32, false, distance);
                    (k.shl(64, a, 32), k.or(old, high), distance, sign)
                };
                let sides = [Shift::Right(true), Shift::Left].map(|shift| {
                    let free = match shift {
                        Shift::Left => Shift::Left,
                        Shift::Right(_) => Shift::Right(false),
                    };
                    let value = k.shift_lanes(shift, 64, value, distance);
                    let free = k.shift_lanes(free, 64, words, distance);
                    let fill = k.and(fill, free);
                    k.or(value, fill)
                });
                k.select(left, sides[1], sides[0])
            });
            Some([k.merge(32, even, odd), k.merge_high(32, even, odd)])
        })
    }

    fn narrow_by_scalar(
        &mut self,
        dst: VReg,
        src: [VReg; 2],
        count: &SrcOperand,
        form: Narrowing,
    ) -> Option<()> {
        let inputs = [self.vector(src[0])?, self.vector(src[1])?];
        let e = Expr::default();
        let bits = u64::from(form.bits);
        let count = match (count, amount(count)?) {
            (SrcOperand::Reg(_), value) => e.bin(And, value, bits - 1),
            (_, Value::Constant(value)) if value == 0 || value == bits => value.into(),
            _ => return None,
        };
        let last = e.bin(Shr, e.bin(Shl, 1, count), 1);
        let last = if let Value::Constant(count) = count {
            ((1u64 << count) >> 1).into()
        } else {
            last
        };
        let [count, last] = self.scalars(e, [count, last])?;
        let round = form.round && last != Scalar::Constant(0);
        self.vertical(inputs, [(dst, Vector)], |k, sources| {
            let [even, odd] = sources.map(|wide| {
                // The count is below the width of the wide lane.
                let shifted = k.shift(Shift::Right(form.signed), 2 * form.bits, wide, count);
                let shifted = if round {
                    let last = k.splat(2 * form.bits, last);
                    form.round(k, wide, shifted, last)
                } else {
                    shifted
                };
                form.saturate(k, shifted)
            });
            Some([k.merge(form.bits, even, odd)])
        })
    }

    fn narrow_by_lanes(
        &mut self,
        dst: VReg,
        src: [VReg; 2],
        amount: VReg,
        form: Narrowing,
    ) -> Option<()> {
        let inputs = [
            self.vector(src[0])?,
            self.vector(src[1])?,
            self.vector(amount)?,
        ];
        let bits = form.bits;
        self.vertical(inputs, [(dst, Vector)], |k, [low, high, counts]| {
            let limit = k.fill(bits, u64::from(bits - 1));
            let counts = k.and(counts, limit);
            let mut half = |wide, odd| {
                let count = if odd {
                    k.odd(bits, false, counts)
                } else {
                    k.even(bits, false, counts)
                };
                let shifted = k.shift_lanes(Shift::Right(form.signed), 2 * bits, wide, count);
                let shifted = if form.round {
                    let one = k.fill(2 * bits, 1);
                    let last = k.shift_lanes(Shift::Left, 2 * bits, one, count);
                    let last = k.shr(2 * bits, false, last, 1);
                    form.round(k, wide, shifted, last)
                } else {
                    shifted
                };
                form.saturate(k, shifted)
            };
            let (even, odd) = (half(low, false), half(high, true));
            Some([k.merge(bits, even, odd)])
        })
    }

    pub(super) fn shift_blocks(&mut self, op: &OpKind) -> Option<()> {
        match *op {
            K::VShift {
                dst,
                src,
                ref amount,
                shift,
                elem,
                lanes,
            }
            | K::VShiftAcc {
                dst,
                src,
                ref amount,
                shift,
                elem,
                lanes,
            } => {
                let shift = match shift {
                    ShiftOp::Lsl => Shift::Left,
                    ShiftOp::Asr => Shift::Right(true),
                    ShiftOp::Lsr => Shift::Right(false),
                    _ => return None,
                };
                let bits = lane_bits(elem, lanes)? as u8;
                let acc = matches!(op, K::VShiftAcc { .. });
                self.uniform_shift(dst, src, amount, shift, bits, acc)
            }
            K::VShiftV {
                dst,
                src,
                amount,
                elem,
                lanes,
                kind,
            } => self.variable_shift(dst, src, amount, lane_bits(elem, lanes)? as u8, kind),
            K::VRotr { dst, src, amount } => self.rotate(dst, src, amount),
            K::VAsrInto {
                dst_lo,
                dst_hi,
                src,
                amount,
            } => self.shift_into_blocks([dst_lo, dst_hi], src, amount),
            K::VNarrowShiftSat {
                dst,
                src_lo,
                src_hi,
                src_elem,
                ref amount,
                arith,
                round,
                sat: sat @ 0..=2,
                set_ovf: false,
            } => {
                let form = Narrowing {
                    bits: element(src_elem)? / 2,
                    signed: arith,
                    round,
                    range: sat,
                };
                if form.bits < 8 {
                    return None;
                }
                self.narrow_by_scalar(dst, [src_lo, src_hi], amount, form)
            }
            K::VNarrowShiftV {
                dst,
                src_lo,
                src_hi,
                amount,
                src_elem,
                arith,
                round,
            } => {
                let form = Narrowing {
                    bits: element(src_elem)? / 2,
                    signed: arith,
                    round,
                    range: 2,
                };
                if form.bits < 8 || arith != (form.bits == 16) {
                    return None;
                }
                self.narrow_by_lanes(dst, [src_lo, src_hi], amount, form)
            }
            _ => None,
        }
    }
}
