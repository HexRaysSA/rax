//! Inline nearest-even conversions in the 64-bit HVX chunk loop. Both members
//! of a pair are computed from immutable source spans before either is bound.
use super::super::fp::convert::{vector_from_integer, vector_resize, vector_to_integer};
use super::super::fp::qfloat::to_ieee;
use super::*;
use crate::isa::hexagon::fp::{
    HALF, SINGLE,
    qfloat::{QF16, QF32},
};
use crate::smir::ir::ops::HvxConvertOp;

impl<H: Host> Compiler<'_, H> {
    pub(super) fn vector_convert(&mut self, op: HvxConvertOp<VReg>) -> Option<()> {
        let e = Expr::default();
        let (first, second) = op.inputs();
        let a = Chunk(self.vectors.read(first, Vector)?);
        let b = if let Some(reg) = second {
            Some(Chunk(self.vectors.read(reg, Vector)?))
        } else {
            None
        };
        use HvxConvertOp::*;
        let result = match op {
            Qf16ToHalf { .. } => pack(&e, 16, |i| {
                Some(to_ieee(&e, lane(&e, a, i, 16, false), QF16, HALF))
            })?,
            Qf32ToSingle { .. } => pack(&e, 32, |i| {
                Some(to_ieee(&e, lane(&e, a, i, 32, false), QF32, SINGLE))
            })?,
            Qf32ToHalf { .. } => pack(&e, 16, |i| {
                let src = if i & 16 == 0 { a } else { b? };
                Some(to_ieee(&e, lane(&e, src, i & 32, 32, false), QF32, HALF))
            })?,
            BytesToHalf { dst, signed, .. } => {
                let half = |side: u32| {
                    pack(&e, 16, |offset| {
                        // Each input word contributes bytes 0,1 to the low
                        // output and 2,3 to the high output.
                        let pos = (offset & 32) + 16 * side + (offset & 16) / 2;
                        Some(vector_from_integer(
                            &e,
                            lane(&e, a, pos, 8, false),
                            8,
                            signed,
                        ))
                    })
                };
                let pair = [half(0)?, half(1)?];
                return self.result_pair(dst, e, pair);
            }
            HalfToSingle { dst, .. } => {
                let half = |side: u32| {
                    pack(&e, 32, |offset| {
                        Some(vector_resize(
                            &e,
                            lane(&e, a, offset + 16 * side, 16, false),
                            true,
                        ))
                    })
                };
                let pair = [half(0)?, half(1)?];
                return self.result_pair(dst, e, pair);
            }
            IntegersToHalf { signed, .. } => pack(&e, 16, |pos| {
                Some(vector_from_integer(
                    &e,
                    lane(&e, a, pos, 16, false),
                    16,
                    signed,
                ))
            })?,
            HalfToIntegers { signed, .. } => pack(&e, 16, |pos| {
                Some(vector_to_integer(
                    &e,
                    lane(&e, a, pos, 16, false),
                    16,
                    signed,
                ))
            })?,
            SingleToHalf { .. } => pack(&e, 16, |offset| {
                let src = if offset & 16 == 0 { a } else { b? };
                Some(vector_resize(
                    &e,
                    lane(&e, src, offset & 32, 32, false),
                    false,
                ))
            })?,
            HalfToBytes { signed, .. } => pack(&e, 8, |offset| {
                let src = if offset & 16 == 0 { a } else { b? };
                let pos = (offset & 32) + (offset & 8) * 2;
                Some(vector_to_integer(
                    &e,
                    lane(&e, src, pos, 16, false),
                    8,
                    signed,
                ))
            })?,
        };
        self.result_vector(op.outputs().0, Vector, e, result)
    }
}
