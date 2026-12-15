//! Pack IEEE results in 64-bit chunks, retaining both source spans and
//! both old accumulator spans for a widening instruction with aliases.
use super::super::fp::hvx::{binary, dot};
use super::*;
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
            Half { kind, .. } | Single { kind, .. } | Widen { kind, .. } => kind,
            HalfAcc { .. } | WidenAcc { .. } | Dot { .. } => HvxBinary::Multiply,
        };
        let result = match op {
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
