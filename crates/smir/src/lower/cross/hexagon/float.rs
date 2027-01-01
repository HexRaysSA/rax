//! Scalar floating point that region code computes in the registers of the
//! host. Its results and flags are those of V68 PRM §§2.2.3 and 4.3.4 unless
//! an operand or the result is special: a NaN, an infinity, a subnormal, an
//! exact zero or a value that raises a flag. The code recognizes these cases,
//! and `evaluate` computes them.
use crate::ir::ops::HexFpOp;
use crate::ir::types::Condition;
use HexFpOp::*;
#[cfg(target_arch = "x86_64")]
use rax_core::extensions::x86_64::{self as extensions, Extensions};
use rax_model_hexagon::fp::{FpStatus, USR_FPINPF};

/// Rounding mode of USR. Zero rounds to the nearest value.
pub(super) const ROUNDING: u32 = 3 << 22;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum FloatOp {
    Scalar(HexFpOp),
    /// Accumulator plus or minus a product, with one rounding. A library
    /// instruction always rounds to the nearest value and raises no flag.
    Fused {
        subtract: bool,
        library: bool,
    },
}
use FloatOp::{Fused, Scalar};

/// What the host computes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Kind {
    Add,
    Subtract,
    Multiply,
    Fused {
        subtract: bool,
    },
    /// One if the condition holds, otherwise zero.
    Compare(Condition),
    Extremum {
        minimum: bool,
    },
    /// Conversion to the other format.
    Resize,
    /// Conversion from an integer of 32 bits, or of 64 bits if it is wide.
    FromInteger {
        signed: bool,
        wide: bool,
    },
    ToInteger {
        signed: bool,
        wide: bool,
        chop: bool,
    },
}

/// Every operation that this module covers. Region code passes the position
/// in this list to `evaluate`.
pub(super) const OPERATIONS: [FloatOp; 45] = [
    Scalar(SfAdd),
    Scalar(SfSub),
    Scalar(SfMpy),
    Scalar(DfAdd),
    Scalar(DfSub),
    Fused {
        subtract: false,
        library: false,
    },
    Fused {
        subtract: true,
        library: false,
    },
    Fused {
        subtract: false,
        library: true,
    },
    Fused {
        subtract: true,
        library: true,
    },
    Scalar(SfCmpEq),
    Scalar(SfCmpGt),
    Scalar(SfCmpGe),
    Scalar(DfCmpEq),
    Scalar(DfCmpGt),
    Scalar(DfCmpGe),
    Scalar(SfMin),
    Scalar(SfMax),
    Scalar(DfMin),
    Scalar(DfMax),
    Scalar(ConvDf2Sf),
    Scalar(ConvSf2Df),
    Scalar(ConvW2Sf),
    Scalar(ConvUw2Sf),
    Scalar(ConvD2Sf),
    Scalar(ConvUd2Sf),
    Scalar(ConvW2Df),
    Scalar(ConvUw2Df),
    Scalar(ConvD2Df),
    Scalar(ConvUd2Df),
    Scalar(ConvSf2W),
    Scalar(ConvSf2WChop),
    Scalar(ConvSf2Uw),
    Scalar(ConvSf2UwChop),
    Scalar(ConvSf2D),
    Scalar(ConvSf2DChop),
    Scalar(ConvSf2Ud),
    Scalar(ConvSf2UdChop),
    Scalar(ConvDf2W),
    Scalar(ConvDf2WChop),
    Scalar(ConvDf2Uw),
    Scalar(ConvDf2UwChop),
    Scalar(ConvDf2D),
    Scalar(ConvDf2DChop),
    Scalar(ConvDf2Ud),
    Scalar(ConvDf2UdChop),
];

impl FloatOp {
    pub(super) fn number(self) -> Option<u32> {
        let index = OPERATIONS.iter().position(|&other| other == self)?;
        Some(index as u32)
    }

    /// Whether the code of this host covers the operation.
    pub(super) fn available(self) -> bool {
        // Two rounded operations do not replace a fused one. The sequence for a host
        // without FMA has instructions of SSE4.2.
        #[cfg(target_arch = "x86_64")]
        if matches!(self, Fused { .. }) {
            let host = extensions::host();
            if !host.contains(Extensions::FMA) && !host.contains(Extensions::SSE42) {
                return false;
            }
        }
        self.number().is_some()
    }

    /// The operation and whether its floating point operands are doubles. For
    /// integer operands, this is the format of the result.
    pub(super) fn shape(self) -> (Kind, bool) {
        let from = |signed, wide| Kind::FromInteger { signed, wide };
        let to = |signed, wide, chop| Kind::ToInteger { signed, wide, chop };
        let op = match self {
            Fused { subtract, .. } => return (Kind::Fused { subtract }, false),
            Scalar(op) => op,
        };
        match op {
            SfAdd => (Kind::Add, false),
            DfAdd => (Kind::Add, true),
            SfSub => (Kind::Subtract, false),
            DfSub => (Kind::Subtract, true),
            SfMpy => (Kind::Multiply, false),
            SfCmpEq => (Kind::Compare(Condition::Eq), false),
            SfCmpGt => (Kind::Compare(Condition::Sgt), false),
            SfCmpGe => (Kind::Compare(Condition::Sge), false),
            DfCmpEq => (Kind::Compare(Condition::Eq), true),
            DfCmpGt => (Kind::Compare(Condition::Sgt), true),
            DfCmpGe => (Kind::Compare(Condition::Sge), true),
            SfMin | SfMax => (
                Kind::Extremum {
                    minimum: op == SfMin,
                },
                false,
            ),
            DfMin | DfMax => (
                Kind::Extremum {
                    minimum: op == DfMin,
                },
                true,
            ),
            ConvSf2Df => (Kind::Resize, false),
            ConvDf2Sf => (Kind::Resize, true),
            ConvW2Sf => (from(true, false), false),
            ConvUw2Sf => (from(false, false), false),
            ConvD2Sf => (from(true, true), false),
            ConvUd2Sf => (from(false, true), false),
            ConvW2Df => (from(true, false), true),
            ConvUw2Df => (from(false, false), true),
            ConvD2Df => (from(true, true), true),
            ConvUd2Df => (from(false, true), true),
            ConvSf2W => (to(true, false, false), false),
            ConvSf2WChop => (to(true, false, true), false),
            ConvSf2Uw => (to(false, false, false), false),
            ConvSf2UwChop => (to(false, false, true), false),
            ConvSf2D => (to(true, true, false), false),
            ConvSf2DChop => (to(true, true, true), false),
            ConvSf2Ud => (to(false, true, false), false),
            ConvSf2UdChop => (to(false, true, true), false),
            ConvDf2W => (to(true, false, false), true),
            ConvDf2WChop => (to(true, false, true), true),
            ConvDf2Uw => (to(false, false, false), true),
            ConvDf2UwChop => (to(false, false, true), true),
            ConvDf2D => (to(true, true, false), true),
            ConvDf2DChop => (to(true, true, true), true),
            ConvDf2Ud => (to(false, true, false), true),
            ConvDf2UdChop => (to(false, true, true), true),
            DfCmpUo | SfCmpUo | SfClass | DfClass => unreachable!("not in OPERATIONS"),
        }
    }

    pub(super) fn operands(self) -> usize {
        match self.shape().0 {
            Kind::Fused { .. } => 3,
            Kind::Resize | Kind::FromInteger { .. } | Kind::ToInteger { .. } => 1,
            _ => 2,
        }
    }

    /// Whether the operands have 64 bits.
    pub(super) fn wide_operands(self) -> bool {
        match self.shape() {
            (Kind::FromInteger { wide, .. }, _) => wide,
            (_, double) => double,
        }
    }

    /// Whether the result has 64 bits.
    pub(super) fn wide(self) -> bool {
        match self.shape() {
            (Kind::Compare(_), _) => false,
            (Kind::Resize, double) => !double,
            (Kind::ToInteger { wide, .. }, _) => wide,
            (_, double) => double,
        }
    }

    /// Whether the result can be inexact. The host rounds to the nearest
    /// value and does not tell whether it did, so its code needs that mode
    /// and a flag that is already set.
    pub(super) fn rounds(self) -> bool {
        match self.shape() {
            (Kind::Compare(_) | Kind::Extremum { .. }, _) => false,
            (Kind::Resize, double) => double,
            (Kind::FromInteger { wide, .. }, double) => wide || !double,
            _ => !self.library(),
        }
    }

    /// Whether the operation can raise a flag.
    pub(super) fn raises(self) -> bool {
        match self.shape().0 {
            Kind::FromInteger { .. } => self.rounds(),
            _ => !self.library(),
        }
    }

    pub(super) fn library(self) -> bool {
        matches!(self, Fused { library: true, .. })
    }
}

/// Bits of USR that `evaluate` and the code of a rounded operation read.
pub(super) const STATUS: u32 = ROUNDING | USR_FPINPF;

/// Compute any case of an operation for region code, which passes three
/// operands and `STATUS` of USR. A narrow result has the new flags in its
/// upper half. A wide one leaves them in the last cell.
fn compute(operands: &mut [u64; 4], number: u32) -> u64 {
    #[cfg(test)]
    EVALUATED.with(|count| count.set(count.get() + 1));
    let [a, b, c, usr] = *operands;
    let op = OPERATIONS[number as usize];
    let mut status = FpStatus::new(usr as u32);
    let result = match op {
        Scalar(op) => status.eval(op, a, b),
        Fused { subtract, library } => status
            .fused(a as u32, b as u32, c as u32, subtract, library)
            .into(),
    };
    let flags = u64::from(status.flags);
    if op.wide() {
        operands[3] = flags;
        return result;
    }
    result | flags << 32
}

#[cfg(test)]
thread_local! {
    /// Number of operations of this thread that needed `evaluate`.
    pub(super) static EVALUATED: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

/// `compute` with the convention of the region code.
#[cfg(target_arch = "x86_64")]
pub(super) extern "sysv64" fn evaluate(operands: &mut [u64; 4], number: u32) -> u64 {
    compute(operands, number)
}

/// `compute` with the convention of the region code.
#[cfg(not(target_arch = "x86_64"))]
pub(super) extern "C" fn evaluate(operands: &mut [u64; 4], number: u32) -> u64 {
    compute(operands, number)
}
