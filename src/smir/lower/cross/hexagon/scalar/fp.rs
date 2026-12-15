//! Hexagon scalar floating point is lowered to integer operations on raw
//! bits. Host FP modes, exception masks and NaN propagation never enter the
//! result. Use the same binary formats and USR assignments as the CPU.
use super::expression::{Expr, Value};
use super::*;
use crate::isa::hexagon::fp::{
    DOUBLE, Format, SINGLE, USR_FPINPF, USR_FPINVF, USR_FPOVFF, USR_FPUNFF,
};
use crate::smir::ir::ops::HexFpOp;
use Condition::{Eq, Ne, Sge, Sgt, Sle, Slt, Uge, Ugt, Ule, Ult};
use HexFpOp::*;

mod compare;
mod convert;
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
        let raw = if format.fraction == 23 {
            e.bin(And, src, u64::from(u32::MAX))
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
    pub(super) fn floating(
        &mut self,
        dst: VReg,
        src1: VReg,
        src2: VReg,
        op: HexFpOp,
    ) -> Option<()> {
        let e = Expr::default();
        let a = src1.into();
        let b = src2.into();
        let result = match op {
            SfCmpEq | SfCmpGe | SfCmpGt | SfCmpUo | SfClass | SfMin | SfMax => {
                compare::lower(&e, SINGLE, op, a, b)?
            }
            DfCmpEq | DfCmpGe | DfCmpGt | DfCmpUo | DfClass | DfMin | DfMax => {
                compare::lower(&e, DOUBLE, op, a, b)?
            }
            _ => convert::lower(&e, op, a)?,
        };
        e.emit(self, &[(dst, result.bits)], result.flags)
    }
}
