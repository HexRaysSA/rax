//! Pack IEEE and QFloat results in 64-bit chunks, retaining both source spans and
//! both old accumulator spans for a widening instruction with aliases.
use super::super::fp::hvx::{binary, dot};
use super::super::fp::qfloat;
use super::*;
use crate::isa::hexagon::fp::qfloat::{QF16, QF32};
use crate::isa::hexagon::fp::{HALF, SINGLE};
use crate::smir::ir::ops::{HvxArithmeticOp, HvxBinary};

impl<H: Host> Compiler<'_, H> {
    pub(super) fn vector_arithmetic(&mut self, op: HvxArithmeticOp<VReg>) -> Option<()> {
        use HvxArithmeticOp::*;
        let e = Expr::default();
        let [a, b] = self.vector_pair(op.inputs())?;
        let (dst, partner) = op.outputs();
        let acc = self.vector_accumulator(dst, op.accumulates())?;
        let at = |v, offset, bits| lane(&e, v, offset, bits, false);
        let old = |v, offset, bits| op.accumulates().then(|| at(v, offset, bits));
        let kind = match op {
            QFloat { op, .. } => op.details().0,
            QFloatWiden { .. } => HvxBinary::Multiply,
            Half { kind, .. } | Single { kind, .. } | Widen { kind, .. } => kind,
            HalfAcc { .. } | WidenAcc { .. } | Dot { .. } => HvxBinary::Multiply,
        };
        let result = match op {
            QFloat { op, .. } => {
                let (_, inputs, format) = op.details();
                let bits = format.bits();
                pack(&e, bits, |i| {
                    Some(qfloat::binary(
                        &e,
                        kind,
                        inputs,
                        format,
                        format,
                        at(a, i, bits),
                        at(b, i, bits),
                    ))
                })?
            }
            QFloatWiden { inputs, .. } => {
                let member = |offset| {
                    pack(&e, 32, |i| {
                        Some(qfloat::binary(
                            &e,
                            kind,
                            inputs,
                            QF16,
                            QF32,
                            at(a, i + offset, 16),
                            at(b, i + offset, 16),
                        ))
                    })
                };
                let pair = [member(0)?, member(16)?];
                return self.result_pair([dst, partner?], e, pair);
            }
            Half { .. } | HalfAcc { .. } => pack(&e, 16, |i| {
                Some(binary(
                    &e,
                    kind,
                    HALF,
                    HALF,
                    at(a, i, 16),
                    at(b, i, 16),
                    old(acc, i, 16),
                ))
            })?,
            Single { .. } => pack(&e, 32, |i| {
                Some(binary(
                    &e,
                    kind,
                    SINGLE,
                    SINGLE,
                    at(a, i, 32),
                    at(b, i, 32),
                    None,
                ))
            })?,
            Widen { .. } | WidenAcc { .. } => {
                let hi = partner?;
                let acc_hi = self.vector_accumulator(hi, op.accumulates())?;
                let member = |offset, previous| {
                    pack(&e, 32, |i| {
                        let pos = i + offset;
                        Some(binary(
                            &e,
                            kind,
                            HALF,
                            SINGLE,
                            at(a, pos, 16),
                            at(b, pos, 16),
                            old(previous, i, 32),
                        ))
                    })
                };
                let pair = [member(0, acc)?, member(16, acc_hi)?];
                return self.result_pair([dst, hi], e, pair);
            }
            Dot { .. } => pack(&e, 32, |i| {
                let halves = |v| [at(v, i, 16), at(v, i + 16, 16)];
                Some(dot(&e, halves(a), halves(b), old(acc, i, 32)))
            })?,
        };
        self.result_vector(dst, Vector, e, result)
    }
}
