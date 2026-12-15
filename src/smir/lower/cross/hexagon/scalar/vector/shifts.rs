//! Ordinary scalar shifts use an unsigned count modulo the element
//! width. Vector controls have an extra sign bit and reverse direction.
use super::*;
use crate::smir::ir::types::{ShiftOp, VShiftVKind};

pub(super) fn scalar_count(e: &Expr, amount: &SrcOperand, width: u32) -> Option<Value> {
    let count: Value = match *amount {
        SrcOperand::Reg(source) => source.into(),
        SrcOperand::Imm(value) | SrcOperand::Imm64(value) => (value as u64).into(),
        _ => return None,
    };
    Some(e.bin(And, count, u64::from(width - 1)))
}

impl<H: Host> Compiler<'_, H> {
    pub(super) fn shift_operation(&mut self, op: &OpKind) -> Option<()> {
        let e = Expr::default();
        let (dst, result) = match *op {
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
                let bits = lane_bits(elem, lanes)?;
                let acc = matches!(op, K::VShiftAcc { .. });
                let kind = match (shift, bits, acc) {
                    (ShiftOp::Lsl, 16 | 32, _) => Shl,
                    (ShiftOp::Asr, 16 | 32, _) => Sar,
                    (ShiftOp::Lsr, 8 | 16 | 32, false) => Shr,
                    _ => return None,
                };
                let input = Chunk(self.vectors.read(src, Vector)?);
                let old = if acc {
                    Some(Chunk(self.vectors.read(dst, Vector)?))
                } else {
                    None
                };
                let n = scalar_count(&e, amount, bits)?;
                let result = pack(&e, bits, |offset| {
                    let x = lane(&e, input, offset, bits, matches!(kind, Sar));
                    let shifted = e.bin(kind, x, n);
                    Some(if let Some(prev) = old {
                        e.bin(Add, shifted, lane(&e, prev, offset, bits, false))
                    } else {
                        shifted
                    })
                })?;
                (dst, result)
            }
            K::VShiftV {
                dst,
                src,
                amount,
                elem,
                lanes,
                kind,
            } => {
                let bits = lane_bits(elem, lanes)?;
                if bits == 8 {
                    return None;
                }
                let input = Chunk(self.vectors.read(src, Vector)?);
                let counts = Chunk(self.vectors.read(amount, Vector)?);
                let (forward, reverse) = match kind {
                    VShiftVKind::AshiftL => (Shl, Sar),
                    VShiftVKind::AshiftR => (Sar, Shl),
                    VShiftVKind::LshiftR => (Shr, Shl),
                };
                let result = pack(&e, bits, |offset| {
                    let x = lane(
                        &e,
                        input,
                        offset,
                        bits,
                        !matches!(kind, VShiftVKind::LshiftR),
                    );
                    let n = lane(&e, counts, offset, bits.ilog2() + 1, true);
                    // The magnitude of a negative count can equal the lane
                    // width. Host operations use all 64 bits, so -32 and
                    // -16 do not wrap back to a zero-distance lane shift.
                    Some(e.select(
                        e.cmp(Condition::Slt, n, 0),
                        e.bin(reverse, x, e.negate(n)),
                        e.bin(forward, x, n),
                    ))
                })?;
                (dst, result)
            }
            K::VAsrInto {
                dst_lo,
                dst_hi,
                src,
                amount,
            } => return self.shift_into([dst_lo, dst_hi], src, amount),
            _ => return None,
        };
        self.result_vector(dst, Vector, e, result)
    }

    fn shift_into(&mut self, dst: [VReg; 2], src: VReg, amount: VReg) -> Option<()> {
        // V69 HVX p.210. Both halves of the overlay mask come from the
        // old *low* destination word, already rotated by the caller.
        let e = Expr::default();
        let old = Chunk(self.vectors.read(dst[0], Vector)?);
        let input = Chunk(self.vectors.read(src, Vector)?);
        let counts = Chunk(self.vectors.read(amount, Vector)?);
        let mut high = 0.into();
        let low = pack(&e, 32, |offset| {
            let lower = lane(&e, old, offset, 32, false);
            let overlay = e.bin(Or, lower, e.bin(Shl, lower, 32));
            let x = e.bin(Shl, lane(&e, input, offset, 32, false), 32);
            let n = lane(&e, counts, offset, 7, true);
            let assemble = |shift, mask_shift, amount| {
                let mask = e.bin(mask_shift, u64::from(u32::MAX), amount);
                e.bin(Or, e.bin(shift, x, amount), e.bin(And, overlay, mask))
            };
            let left = assemble(Shl, Shl, e.negate(n));
            let right = assemble(Sar, Shr, n);
            let shifted = e.select(e.cmp(Condition::Slt, n, 0), left, right);
            // The one count whose magnitude reaches 64 produces zero.
            let value = e.select(e.cmp(Condition::Eq, n, (-64i64) as u64), 0, shifted);
            high = e.bin(
                Or,
                high,
                e.bin(Shl, e.bin(Shr, value, 32), u64::from(offset)),
            );
            Some(value)
        })?;
        self.result_pair(dst, e, [low, high])
    }
}
