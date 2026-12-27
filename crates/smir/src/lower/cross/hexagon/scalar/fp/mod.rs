//! Hexagon scalar floating point is lowered to integer operations on raw
//! bits, with the same binary formats and USR assignments as the CPU. Host FP
//! modes, exception masks and NaN propagation never enter the result. Region
//! code computes some operations in the registers of the host instead, which
//! `host` passes to it.
use super::expression::{Expr, Value};
use super::*;
use crate::ir::ops::{HexDfOp, HexFpOp, HexFpRecipKind};
use Condition::{Eq, Ne, Sge, Sgt, Sle, Slt, Uge, Ugt, Ule, Ult};
use HexFpOp::*;
use rax_model_hexagon::fp::{
    DOUBLE, Format, HALF, SINGLE, USR_FPDBZF, USR_FPINPF, USR_FPINVF, USR_FPOVFF, USR_FPUNFF,
};

mod arithmetic;
mod compare;
pub(super) mod convert;
mod host;
pub(super) mod hvx;
mod product;
pub(super) mod qfloat;
mod reciprocal;
mod round;

#[derive(Clone, Copy)]
struct Outcome {
    bits: Value,
    flags: Value,
}

#[derive(Clone, Copy)]
struct Float {
    format: Format,
    raw: Value,
    abs: Value,
    negative: Value,
}

impl Float {
    fn new(e: &Expr, format: Format, src: Value) -> Self {
        let raw = if format.fraction < 52 {
            e.bin(And, src, format.sign | (format.sign - 1))
        } else {
            src
        };
        let abs = e.bin(And, raw, format.sign - 1);
        let negative = e.cmp(Uge, raw, format.sign);
        Self {
            format,
            raw,
            abs,
            negative,
        }
    }

    fn nan(self, e: &Expr) -> Value {
        e.cmp(Ugt, self.abs, self.format.inf)
    }

    fn signaling(self, e: &Expr) -> Value {
        let quiet = e.bin(And, self.abs, 1u64 << (self.format.fraction - 1));
        e.bin(And, self.nan(e), e.cmp(Eq, quiet, 0))
    }
}

fn flag(e: &Expr, raised: Value, mask: u32) -> Value {
    e.select(raised, u64::from(mask), 0)
}

impl<H: Host> Compiler<'_, H> {
    pub(super) fn floating(&mut self, op: &OpKind) -> Option<()> {
        use product::Accumulate;
        if self.host_floating(op)? {
            return Some(());
        }
        let e = Expr::default();
        let (dst, result) = match *op {
            OpKind::HexFp {
                dst,
                src1,
                src2,
                op,
            } => {
                let a = src1.into();
                let b = src2.into();
                let value = match op {
                    SfCmpEq | SfCmpGe | SfCmpGt | SfCmpUo | SfClass | SfMin | SfMax => {
                        compare::lower(&e, SINGLE, op, a, b)?
                    }
                    DfCmpEq | DfCmpGe | DfCmpGt | DfCmpUo | DfClass | DfMin | DfMax => {
                        compare::lower(&e, DOUBLE, op, a, b)?
                    }
                    SfAdd | SfSub => arithmetic::add(&e, SINGLE, a, b, op == SfSub),
                    DfAdd | DfSub => arithmetic::add(&e, DOUBLE, a, b, op == DfSub),
                    SfMpy => product::single(&e, a, b, Accumulate::None),
                    _ => convert::lower(&e, op, a)?,
                };
                (dst, value)
            }
            OpKind::HexFp3 {
                dst,
                src1,
                src2,
                src3,
                negate_product,
                lib,
            } => {
                let kind = Accumulate::Fused {
                    acc: src3.into(),
                    subtract: negate_product,
                    library: lib,
                };
                (dst, product::single(&e, src1.into(), src2.into(), kind))
            }
            OpKind::HexFpScFma {
                dst,
                src1,
                src2,
                src3,
                scale,
            } => {
                let kind = Accumulate::Scaled {
                    acc: src3.into(),
                    scale: scale.into(),
                };
                (dst, product::single(&e, src1.into(), src2.into(), kind))
            }
            OpKind::HexFpDf {
                dst,
                src1,
                src2,
                src3,
                op,
            } => (
                dst,
                product::double(&e, op, src1.into(), src2.into(), src3.into()),
            ),
            OpKind::HexFpRecip {
                dst,
                pred,
                src1,
                src2,
                kind,
            } => {
                let (out, adjustment) = reciprocal::lower(&e, kind, src1.into(), src2.into());
                match (pred, adjustment) {
                    (
                        Some(
                            p @ (VReg::Virtual(_)
                            | VReg::Arch(ArchReg::Hexagon(HexagonReg::P(0..=3)))),
                        ),
                        Some(value),
                    ) => return e.emit(self, &[(dst, out.bits), (p, value)], out.flags),
                    (None, None) => (dst, out),
                    _ => return None,
                }
            }
            _ => return None,
        };
        e.emit(self, &[(dst, result.bits)], result.flags)
    }
}
