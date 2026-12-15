//! Hexagon scalar and HVX floating-point semantics shared by direct execution
//! and SMIR. Inputs and outputs are raw register bits. V68 PRM §§2.2.3,
//! 4.3.4 specify scalar rounding and sticky IEEE exception flags. Vector
//! instructions use their own rounding rules and leave scalar USR unchanged.

mod arithmetic;
mod compare;
mod convert;
mod hvx_arithmetic;
mod hvx_convert;
pub(crate) mod qfloat;
pub use hvx_arithmetic::{HvxArithmeticOp, HvxBinary};
pub use hvx_convert::HvxConvertOp;
pub use qfloat::{HvxQFloat, HvxQInputs};
mod reciprocal;
pub(crate) use reciprocal::{INVSQRT_LOOKUP, RECIP_LOOKUP};
mod round;

use round::Rounding;
pub(crate) use round::{DOUBLE, Format, HALF, SINGLE};
use std::cmp::Ordering;

pub(crate) const USR_FPINVF: u32 = 1 << 1;
pub(crate) const USR_FPDBZF: u32 = 1 << 2;
pub(crate) const USR_FPOVFF: u32 = 1 << 3;
pub(crate) const USR_FPUNFF: u32 = 1 << 4;
pub(crate) const USR_FPINPF: u32 = 1 << 5;

/// V68 PRM §4.3.4 and Table 8-15. An FP packet samples all five
/// sticky flags at commit, including those set by earlier packets.
pub(crate) const FP_TRAP: u8 = 0xbf;

pub(crate) fn programmed_enables(usr: u32) -> u8 {
    ((usr >> 25) & 0x1f) as u8
}

/// V68 §2.2.3. Only USR[29:25] waits for isync. Keep the old five bits
/// while they differ from the visible register. Repeated writes cannot
/// activate an intermediate value, even across a packet or block boundary.
pub(crate) fn retire_enables(
    active: Option<u8>,
    entry: u32,
    retired: u32,
    isync: bool,
) -> Option<u8> {
    let effective = active.unwrap_or_else(|| programmed_enables(entry));
    (!isync && effective != programmed_enables(retired)).then_some(effective)
}

pub(crate) fn trap_pending(usr: u32, active: Option<u8>) -> bool {
    let flags = ((usr >> 1) & 0x1f) as u8;
    active.unwrap_or_else(|| programmed_enables(usr)) & flags != 0
}

/// IEEE rounding mode at packet entry and exceptions raised by one operation.
/// The caller merges flags into USR as part of packet writeback.
pub(crate) struct FpStatus {
    mode: Rounding,
    pub(crate) flags: u32,
}

/// Single- and double-precision scalar operations on raw bit patterns.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HexFpOp {
    // --- compares -> predicate byte (0x00 / 0xff) ---
    SfCmpEq,
    SfCmpGt,
    SfCmpGe,
    SfCmpUo,
    DfCmpEq,
    DfCmpGt,
    DfCmpGe,
    DfCmpUo,
    // --- classify -> predicate byte (src2 = class-mask immediate bits) ---
    SfClass,
    DfClass,
    // --- min / max (operand bits returned; signed-zero + NaN tie rules) ---
    SfMin,
    SfMax,
    DfMin,
    DfMax,
    // --- arithmetic (USR.FPRND and default NaN) ---
    SfAdd,
    SfSub,
    SfMpy,
    DfAdd,
    DfSub,
    // --- conversions ---
    /// f64 -> f32 narrowing
    ConvDf2Sf,
    /// f32 -> f64 widening
    ConvSf2Df,
    /// signed/unsigned int (W/D) -> f32/f64; encoded by the variant below
    ConvW2Sf,
    ConvUw2Sf,
    ConvD2Sf,
    ConvUd2Sf,
    ConvW2Df,
    ConvUw2Df,
    ConvD2Df,
    ConvUd2Df,
    /// f32 -> signed/unsigned int, USR.FPRND (base) or chop
    ConvSf2W,
    ConvSf2WChop,
    ConvSf2Uw,
    ConvSf2UwChop,
    ConvSf2D,
    ConvSf2DChop,
    ConvSf2Ud,
    ConvSf2UdChop,
    /// f64 -> signed/unsigned int
    ConvDf2W,
    ConvDf2WChop,
    ConvDf2Uw,
    ConvDf2UwChop,
    ConvDf2D,
    ConvDf2DChop,
    ConvDf2Ud,
    ConvDf2UdChop,
}

/// Reciprocal and inverse square root seeds and operand fixups.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HexFpRecipKind {
    /// `Rd,Pe = sfrecipa(Rs,Rt)`: reciprocal seed of Rt (writes Rd + Pe).
    SfRecipa,
    /// `Rd,Pe = sfinvsqrta(Rs)`: inverse-sqrt seed of Rs (writes Rd + Pe).
    SfInvSqrtA,
    /// `Rd = sffixupn(Rs,Rt)`: recip_common's adjusted numerator (Rs).
    SfFixupN,
    /// `Rd = sffixupd(Rs,Rt)`: recip_common's adjusted denominator (Rt).
    SfFixupD,
    /// `Rd = sffixupr(Rs)`: invsqrt_common's adjusted radicand (Rs).
    SfFixupR,
}

/// Double-precision partial-product instructions.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HexDfOp {
    /// `Rxx += dfmpyhh(Rss,Rtt)`: high-32-bit-mantissa multiply + fixed-weight
    /// accumulate of `Rxx`, rounded once under USR.FPRND.
    DfMpyHh,
    /// `Rdd = dfmpyfix(Rss,Rtt)`: conditional exact `2^±52` denormal fixup.
    DfMpyFix,
}

impl FpStatus {
    pub(crate) fn new(usr: u32) -> Self {
        Self {
            mode: Rounding::from_usr(usr),
            flags: 0,
        }
    }

    pub(crate) fn eval(&mut self, op: HexFpOp, left: u64, right: u64) -> u64 {
        use HexFpOp::*;
        let s = u64::from(left as u32);
        let t = u64::from(right as u32);
        let predicate = |value: bool| if value { 0xff } else { 0 };
        match op {
            SfCmpEq => predicate(SINGLE.compare(s, t, self) == Some(Ordering::Equal)),
            SfCmpGt => predicate(SINGLE.compare(s, t, self) == Some(Ordering::Greater)),
            SfCmpGe => predicate(SINGLE.compare(s, t, self).is_some_and(Ordering::is_ge)),
            SfCmpUo => predicate(SINGLE.compare(s, t, self).is_none()),
            DfCmpEq => predicate(DOUBLE.compare(left, right, self) == Some(Ordering::Equal)),
            DfCmpGt => predicate(DOUBLE.compare(left, right, self) == Some(Ordering::Greater)),
            DfCmpGe => predicate(
                DOUBLE
                    .compare(left, right, self)
                    .is_some_and(Ordering::is_ge),
            ),
            DfCmpUo => predicate(DOUBLE.compare(left, right, self).is_none()),
            SfClass => SINGLE.classify(s, t),
            DfClass => DOUBLE.classify(left, right),
            SfMin | SfMax => SINGLE.minmax(s, t, op == SfMin, self),
            DfMin | DfMax => DOUBLE.minmax(left, right, op == DfMin, self),
            SfAdd | SfSub => SINGLE.add(s, t, op == SfSub, self),
            DfAdd | DfSub => DOUBLE.add(left, right, op == DfSub, self),
            SfMpy => u64::from(self.multiply(s as u32, t as u32)),
            ConvSf2Df => SINGLE.convert(s, DOUBLE, self),
            ConvDf2Sf => DOUBLE.convert(left, SINGLE, self),
            ConvW2Sf => SINGLE.from_integer(i128::from(s as i32), self),
            ConvUw2Sf => SINGLE.from_integer(i128::from(s), self),
            ConvD2Sf => SINGLE.from_integer(i128::from(left as i64), self),
            ConvUd2Sf => SINGLE.from_integer(i128::from(left), self),
            ConvSf2W | ConvSf2WChop => SINGLE.to_integer(s, 32, true, op == ConvSf2WChop, self),
            ConvSf2Uw | ConvSf2UwChop => SINGLE.to_integer(s, 32, false, op == ConvSf2UwChop, self),
            ConvSf2D | ConvSf2DChop => SINGLE.to_integer(s, 64, true, op == ConvSf2DChop, self),
            ConvSf2Ud | ConvSf2UdChop => SINGLE.to_integer(s, 64, false, op == ConvSf2UdChop, self),
            ConvW2Df => DOUBLE.from_integer(i128::from(s as i32), self),
            ConvUw2Df => DOUBLE.from_integer(i128::from(s), self),
            ConvD2Df => DOUBLE.from_integer(i128::from(left as i64), self),
            ConvUd2Df => DOUBLE.from_integer(i128::from(left), self),
            ConvDf2W | ConvDf2WChop => DOUBLE.to_integer(left, 32, true, op == ConvDf2WChop, self),
            ConvDf2Uw | ConvDf2UwChop => {
                DOUBLE.to_integer(left, 32, false, op == ConvDf2UwChop, self)
            }
            ConvDf2D | ConvDf2DChop => DOUBLE.to_integer(left, 64, true, op == ConvDf2DChop, self),
            ConvDf2Ud | ConvDf2UdChop => {
                DOUBLE.to_integer(left, 64, false, op == ConvDf2UdChop, self)
            }
        }
    }
}
