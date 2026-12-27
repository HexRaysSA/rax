//! Selection of an inline form for vector register-to-register instructions.

use rax_model_riscv::{Insn, Op};

use super::masm::{Farith, Fcmp, Fsz, Label, Lane, Shift};
use super::vector::{Facts, element_bits, is_legal, maximum_length};
use crate::ir::ops::RvVectorState;

/// Integer comparison that produces mask bits.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Comparison {
    pub lane: Lane,
    pub swap: bool,
    pub invert: bool,
}

/// Mask with the bits up to the first set bit of another mask.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum FirstBit {
    Before,
    Including,
    Only,
}

/// Binary64 result of binary32 operands.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum WideFloat {
    /// Operation; `vs2` already has binary64 elements.
    Binary(Farith, bool),
    /// Negated product, negated addend.
    MulAdd(bool, bool),
    Convert,
}

/// Fixed-point rounding mode, the meaning of `vxrm`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum FixedRounding {
    /// To nearest, ties up.
    NearestUp,
    /// To nearest, ties to even.
    NearestEven,
    /// Drop the bits shifted out.
    Down,
    /// Set the lowest bit when a bit shifted out is set.
    Odd,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Kind {
    /// `vs2 op vs1`, or reversed.
    Binary(Lane, bool),
    /// `±(vs1 * factor) + addend`: negated product, product contains `vd`.
    MulAdd(bool, bool),
    Shift(Shift),
    Merge,
    Move,
    /// Whole registers regardless of `vl`.
    MoveGroup,
    ElementNumbers,
    FloatBinary(Farith, bool),
    /// Negated product, negated addend, product contains `vd`.
    FloatMulAdd(bool, bool, bool),
    FloatRoot,
    FloatSign(bool, bool),
    FloatWiden(WideFloat),
    /// To the format of half the size, rounded to odd or in the mode of `frm`.
    FloatNarrow(bool),
    /// Class of a number as a set with one member.
    FloatClass,
    /// Estimate of the reciprocal, or of the reciprocal of the square root.
    FloatEstimate(bool),
    /// Signed, towards zero.
    FloatToInteger(bool, bool),
    /// Signed.
    IntegerToFloat(bool),
    SlideDown(u32),
    SlideUp(u32),
    /// Towards higher elements by the amount in `rs1`.
    SlideBy(bool),
    /// Towards element 0.
    SlideOne(bool),
    Gather,
    /// The indices are 16 bits wide.
    GatherHalf,
    /// Signed, factor.
    Extend(bool, u32),
    /// Operation, signed, `vs2` already has the wide element size.
    WidenBinary(Lane, bool, bool),
    /// Signed, accumulate.
    WidenMul(bool, bool),
    /// Product of a signed and an unsigned operand: `vs2` is the signed one,
    /// accumulate.
    WidenMulMixed(bool, bool),
    NarrowShift(Shift),
    /// Upper half of the product: signed `vs2`, signed `vs1`.
    MulHigh(bool, bool),
    /// Sum or difference (when set) with the carry or borrow in `v0`.
    WithCarry(bool),
    /// Carry or borrow (when set) out.
    CarryOut(bool),
    /// Difference, signed.
    Average(bool, bool),
    RoundShift(Shift),
    /// Difference, signed.
    Saturate(bool, bool),
    /// Signed.
    Clip(bool),
    FractionalMul,
    /// Add four products of bytes to every word: signed `vs1`, signed `vs2`. The
    /// mask selects products.
    DotBytes(bool, bool),
    Compare(Comparison),
    FloatCompare(Fcmp, bool, bool),
    MaskLogic(Lane, bool, bool),
    Population,
    First,
    FirstBit(FirstBit),
    /// Number of set mask bits below every element.
    PrefixCount,
    Reduce(Lane),
    /// Sum of elements widened to twice their size, signed.
    WidenSum(bool),
    FloatSum,
    /// Sum of binary32 elements in binary64.
    FloatWidenSum,
    FloatExtremum(Farith),
    ToInteger,
    FromInteger,
    ToFloat,
    FromFloat,
}

/// Inline implementation of one instruction for a known `vtype`.
#[derive(Clone, Copy, Debug)]
pub(super) struct Plan {
    pub kind: Kind,
    pub vtype: u8,
    pub masked: bool,
}

/// Whether the instruction has an inline form for some vector types.
pub(super) fn has_inline_form(insn: &Insn) -> bool {
    Kind::new(insn).is_some()
}

fn comparison(lane: Lane, swap: bool, invert: bool) -> Kind {
    Kind::Compare(Comparison { lane, swap, invert })
}

fn is_masked(insn: &Insn) -> bool {
    insn.raw & (1 << 25) == 0
}

pub(super) fn is_float(insn: &Insn) -> bool {
    matches!(funct3(insn), 1 | 5)
}

pub(super) fn funct3(insn: &Insn) -> u32 {
    (insn.raw >> 12) & 7
}

pub(super) fn float_size(bits: u32) -> Fsz {
    match bits {
        64 => Fsz::D,
        32 => Fsz::S,
        _ => Fsz::H,
    }
}

impl Kind {
    fn new(insn: &Insn) -> Option<Self> {
        let immediate = funct3(insn) == 3;
        Some(match insn.op {
            Op::ThVmaqa => Kind::DotBytes(true, true),
            Op::ThVmaqau => Kind::DotBytes(false, false),
            Op::ThVmaqasu => Kind::DotBytes(true, false),
            Op::ThVmaqaus => Kind::DotBytes(false, true),
            _ if insn.raw & 0x7f != 0x57 => return None,
            Op::Vadd => Kind::Binary(Lane::Add, false),
            Op::Vsub => Kind::Binary(Lane::Sub, false),
            Op::Vrsub => Kind::Binary(Lane::Sub, true),
            Op::Vand => Kind::Binary(Lane::And, false),
            Op::Vor => Kind::Binary(Lane::Or, false),
            Op::Vxor => Kind::Binary(Lane::Xor, false),
            Op::Vminu => Kind::Binary(Lane::MinU, false),
            Op::Vmin => Kind::Binary(Lane::MinS, false),
            Op::Vmaxu => Kind::Binary(Lane::MaxU, false),
            Op::Vmax => Kind::Binary(Lane::MaxS, false),
            Op::Vmul => Kind::Binary(Lane::Mul, false),
            Op::Vmacc => Kind::MulAdd(false, false),
            Op::Vnmsac => Kind::MulAdd(true, false),
            Op::Vmadd => Kind::MulAdd(false, true),
            Op::Vnmsub => Kind::MulAdd(true, true),
            Op::Vmulh => Kind::MulHigh(true, true),
            Op::Vmulhu => Kind::MulHigh(false, false),
            Op::Vmulhsu => Kind::MulHigh(true, false),
            Op::Vadc => Kind::WithCarry(false),
            Op::Vsbc => Kind::WithCarry(true),
            Op::Vmadc => Kind::CarryOut(false),
            Op::Vmsbc => Kind::CarryOut(true),
            Op::Vaaddu => Kind::Average(false, false),
            Op::Vaadd => Kind::Average(false, true),
            Op::Vasubu => Kind::Average(true, false),
            Op::Vasub => Kind::Average(true, true),
            Op::Vsaddu => Kind::Saturate(false, false),
            Op::Vsadd => Kind::Saturate(false, true),
            Op::Vssubu => Kind::Saturate(true, false),
            Op::Vssub => Kind::Saturate(true, true),
            Op::Vsmul => Kind::FractionalMul,
            Op::Vssrl => Kind::RoundShift(Shift::Shr),
            Op::Vssra => Kind::RoundShift(Shift::Sar),
            Op::Vnclipu => Kind::Clip(false),
            Op::Vnclip => Kind::Clip(true),
            Op::Vsll => Kind::Shift(Shift::Shl),
            Op::Vsrl => Kind::Shift(Shift::Shr),
            Op::Vsra => Kind::Shift(Shift::Sar),
            // The unmasked encoding of a merge is a move.
            Op::Vmerge | Op::Vfmerge if is_masked(insn) => Kind::Merge,
            Op::Vmerge | Op::Vfmerge => Kind::Move,
            Op::Vmvr => Kind::MoveGroup,
            Op::Vid => Kind::ElementNumbers,
            Op::Viota => Kind::PrefixCount,
            Op::Vfadd => Kind::FloatBinary(Farith::Add, false),
            Op::Vfsub => Kind::FloatBinary(Farith::Sub, false),
            Op::Vfrsub => Kind::FloatBinary(Farith::Sub, true),
            Op::Vfmul => Kind::FloatBinary(Farith::Mul, false),
            Op::Vfdiv => Kind::FloatBinary(Farith::Div, false),
            Op::Vfrdiv => Kind::FloatBinary(Farith::Div, true),
            Op::Vfmin => Kind::FloatBinary(Farith::Min, false),
            Op::Vfmax => Kind::FloatBinary(Farith::Max, false),
            Op::Vfmacc => Kind::FloatMulAdd(false, false, false),
            Op::Vfnmacc => Kind::FloatMulAdd(true, true, false),
            Op::Vfmsac => Kind::FloatMulAdd(false, true, false),
            Op::Vfnmsac => Kind::FloatMulAdd(true, false, false),
            Op::Vfmadd => Kind::FloatMulAdd(false, false, true),
            Op::Vfnmadd => Kind::FloatMulAdd(true, true, true),
            Op::Vfmsub => Kind::FloatMulAdd(false, true, true),
            Op::Vfnmsub => Kind::FloatMulAdd(true, false, true),
            Op::Vfsqrt => Kind::FloatRoot,
            Op::Vfsgnj => Kind::FloatSign(false, false),
            Op::Vfsgnjn => Kind::FloatSign(true, false),
            Op::Vfsgnjx => Kind::FloatSign(false, true),
            Op::Vfwadd => Kind::FloatWiden(WideFloat::Binary(Farith::Add, false)),
            Op::Vfwsub => Kind::FloatWiden(WideFloat::Binary(Farith::Sub, false)),
            Op::Vfwmul => Kind::FloatWiden(WideFloat::Binary(Farith::Mul, false)),
            Op::VfwaddW => Kind::FloatWiden(WideFloat::Binary(Farith::Add, true)),
            Op::VfwsubW => Kind::FloatWiden(WideFloat::Binary(Farith::Sub, true)),
            Op::Vfwmacc => Kind::FloatWiden(WideFloat::MulAdd(false, false)),
            Op::Vfwnmacc => Kind::FloatWiden(WideFloat::MulAdd(true, true)),
            Op::Vfwmsac => Kind::FloatWiden(WideFloat::MulAdd(false, true)),
            Op::Vfwnmsac => Kind::FloatWiden(WideFloat::MulAdd(true, false)),
            Op::VfwcvtFF => Kind::FloatWiden(WideFloat::Convert),
            Op::VfncvtFF => Kind::FloatNarrow(false),
            Op::VfncvtRodFF => Kind::FloatNarrow(true),
            Op::Vfclass => Kind::FloatClass,
            Op::Vfrec7 => Kind::FloatEstimate(false),
            Op::Vfrsqrt7 => Kind::FloatEstimate(true),
            Op::VfcvtXF | Op::VfwcvtXF | Op::VfncvtXF => Kind::FloatToInteger(true, false),
            Op::VfcvtXuF | Op::VfwcvtXuF | Op::VfncvtXuF => Kind::FloatToInteger(false, false),
            Op::VfcvtRtzXF | Op::VfwcvtRtzXF | Op::VfncvtRtzXF => Kind::FloatToInteger(true, true),
            Op::VfcvtRtzXuF | Op::VfwcvtRtzXuF | Op::VfncvtRtzXuF => {
                Kind::FloatToInteger(false, true)
            }
            Op::VfcvtFX | Op::VfwcvtFX | Op::VfncvtFX => Kind::IntegerToFloat(true),
            Op::VfcvtFXu | Op::VfwcvtFXu | Op::VfncvtFXu => Kind::IntegerToFloat(false),
            Op::Vslidedown if immediate => Kind::SlideDown(u32::from(insn.rs1)),
            Op::Vslideup if immediate => Kind::SlideUp(u32::from(insn.rs1)),
            Op::Vslidedown => Kind::SlideBy(false),
            Op::Vslideup => Kind::SlideBy(true),
            Op::Vslide1down | Op::Vfslide1down => Kind::SlideOne(true),
            Op::Vslide1up | Op::Vfslide1up => Kind::SlideOne(false),
            Op::Vrgather => Kind::Gather,
            Op::Vrgatherei16 => Kind::GatherHalf,
            Op::VzextVf2 => Kind::Extend(false, 2),
            Op::VsextVf2 => Kind::Extend(true, 2),
            Op::VzextVf4 => Kind::Extend(false, 4),
            Op::VsextVf4 => Kind::Extend(true, 4),
            Op::VzextVf8 => Kind::Extend(false, 8),
            Op::VsextVf8 => Kind::Extend(true, 8),
            Op::Vwaddu => Kind::WidenBinary(Lane::Add, false, false),
            Op::Vwadd => Kind::WidenBinary(Lane::Add, true, false),
            Op::Vwsubu => Kind::WidenBinary(Lane::Sub, false, false),
            Op::Vwsub => Kind::WidenBinary(Lane::Sub, true, false),
            Op::VwadduW => Kind::WidenBinary(Lane::Add, false, true),
            Op::VwaddW => Kind::WidenBinary(Lane::Add, true, true),
            Op::VwsubuW => Kind::WidenBinary(Lane::Sub, false, true),
            Op::VwsubW => Kind::WidenBinary(Lane::Sub, true, true),
            Op::Vwmulu => Kind::WidenMul(false, false),
            Op::Vwmul => Kind::WidenMul(true, false),
            Op::Vwmaccu => Kind::WidenMul(false, true),
            Op::Vwmacc => Kind::WidenMul(true, true),
            Op::Vwmulsu => Kind::WidenMulMixed(true, false),
            Op::Vwmaccus => Kind::WidenMulMixed(true, true),
            Op::Vwmaccsu => Kind::WidenMulMixed(false, true),
            Op::Vnsrl => Kind::NarrowShift(Shift::Shr),
            Op::Vnsra => Kind::NarrowShift(Shift::Sar),
            Op::Vmseq => comparison(Lane::CmpEq, false, false),
            Op::Vmsne => comparison(Lane::CmpEq, false, true),
            Op::Vmsltu => comparison(Lane::CmpGtU, true, false),
            Op::Vmslt => comparison(Lane::CmpGtS, true, false),
            Op::Vmsleu => comparison(Lane::CmpGtU, false, true),
            Op::Vmsle => comparison(Lane::CmpGtS, false, true),
            Op::Vmsgtu => comparison(Lane::CmpGtU, false, false),
            Op::Vmsgt => comparison(Lane::CmpGtS, false, false),
            Op::Vmfeq => Kind::FloatCompare(Fcmp::Eq, false, false),
            Op::Vmfne => Kind::FloatCompare(Fcmp::Eq, false, true),
            Op::Vmflt => Kind::FloatCompare(Fcmp::Lt, false, false),
            Op::Vmfle => Kind::FloatCompare(Fcmp::Le, false, false),
            Op::Vmfgt => Kind::FloatCompare(Fcmp::Lt, true, false),
            Op::Vmfge => Kind::FloatCompare(Fcmp::Le, true, false),
            Op::Vmand => Kind::MaskLogic(Lane::And, false, false),
            Op::Vmnand => Kind::MaskLogic(Lane::And, false, true),
            Op::Vmandn => Kind::MaskLogic(Lane::AndNot, false, false),
            Op::Vmxor => Kind::MaskLogic(Lane::Xor, false, false),
            Op::Vmor => Kind::MaskLogic(Lane::Or, false, false),
            Op::Vmnor => Kind::MaskLogic(Lane::Or, false, true),
            Op::Vmorn => Kind::MaskLogic(Lane::AndNot, true, true),
            Op::Vmxnor => Kind::MaskLogic(Lane::Xor, false, true),
            Op::Vcpop => Kind::Population,
            Op::Vfirst => Kind::First,
            Op::Vmsbf => Kind::FirstBit(FirstBit::Before),
            Op::Vmsif => Kind::FirstBit(FirstBit::Including),
            Op::Vmsof => Kind::FirstBit(FirstBit::Only),
            Op::Vredsum => Kind::Reduce(Lane::Add),
            Op::Vredand => Kind::Reduce(Lane::And),
            Op::Vredor => Kind::Reduce(Lane::Or),
            Op::Vredxor => Kind::Reduce(Lane::Xor),
            Op::Vredminu => Kind::Reduce(Lane::MinU),
            Op::Vredmin => Kind::Reduce(Lane::MinS),
            Op::Vredmaxu => Kind::Reduce(Lane::MaxU),
            Op::Vredmax => Kind::Reduce(Lane::MaxS),
            Op::Vwredsumu => Kind::WidenSum(false),
            Op::Vwredsum => Kind::WidenSum(true),
            Op::Vfredusum | Op::Vfredosum => Kind::FloatSum,
            Op::Vfwredusum | Op::Vfwredosum => Kind::FloatWidenSum,
            Op::Vfredmin => Kind::FloatExtremum(Farith::Min),
            Op::Vfredmax => Kind::FloatExtremum(Farith::Max),
            Op::VmvXS => Kind::ToInteger,
            Op::VmvSX => Kind::FromInteger,
            Op::VfmvFS => Kind::ToFloat,
            Op::VfmvSF => Kind::FromFloat,
            _ => return None,
        })
    }

    /// Some operands or results of an element need the runtime.
    pub(super) fn is_float_arithmetic(self) -> bool {
        matches!(
            self,
            Self::FloatBinary(..)
                | Self::FloatMulAdd(..)
                | Self::FloatRoot
                | Self::FloatWiden(_)
                | Self::FloatNarrow(_)
                | Self::FloatEstimate(_)
                | Self::FloatToInteger(..)
                | Self::IntegerToFloat(_)
        )
    }

    /// Floating-point arithmetic whose operands and result have the format of
    /// the elements, except for a minimum or maximum.
    pub(super) fn keeps_float_format(self) -> bool {
        match self {
            Self::FloatBinary(op, _) => !matches!(op, Farith::Min | Farith::Max),
            Self::FloatMulAdd(..) | Self::FloatRoot => true,
            _ => false,
        }
    }

    /// A result below the normal range can be inexact.
    pub(super) fn may_underflow(self) -> bool {
        matches!(
            self,
            Self::FloatBinary(Farith::Mul | Farith::Div, _)
                | Self::FloatMulAdd(..)
                | Self::FloatNarrow(_)
        )
    }

    /// The host computes the result in its current rounding mode. Conversions to
    /// integers name their mode when it is known.
    pub(super) fn rounds(self) -> bool {
        match self {
            Self::FloatBinary(Farith::Min | Farith::Max, _) => false,
            // The estimate of a reciprocal can overflow.
            Self::FloatNarrow(true) | Self::FloatEstimate(true) => false,
            Self::FloatSum | Self::FloatWidenSum => true,
            _ => self.is_float_arithmetic(),
        }
    }

    /// The result depends on `vxrm`.
    pub(super) fn uses_fixed_rounding(self) -> bool {
        matches!(
            self,
            Self::Average(..) | Self::RoundShift(_) | Self::Clip(_) | Self::FractionalMul
        )
    }

    /// The result can set `vxsat`.
    pub(super) fn saturates(self) -> bool {
        matches!(
            self,
            Self::Saturate(..) | Self::Clip(_) | Self::FractionalMul
        )
    }

    /// `v0` is an operand instead of a mask.
    pub(super) fn reads_mask_operand(self) -> bool {
        matches!(
            self,
            Self::Merge | Self::WithCarry(_) | Self::CarryOut(_) | Self::DotBytes(..)
        )
    }

    /// Elements of twice the width are a source or the result.
    fn doubles_width(self) -> bool {
        matches!(
            self,
            Self::WidenBinary(..)
                | Self::WidenMul(..)
                | Self::WidenMulMixed(..)
                | Self::NarrowShift(_)
                | Self::Clip(_)
                | Self::FractionalMul
                | Self::WidenSum(_)
                | Self::FloatWiden(_)
                | Self::FloatNarrow(_)
                | Self::FloatWidenSum
        )
    }
}

impl Plan {
    pub fn new(insn: &Insn, xlen: u8, facts: Facts) -> Option<Self> {
        if !facts.vstart_zero {
            return None;
        }
        let vtype = facts.vtype?;
        let kind = Kind::new(insn)?;
        let masked = is_masked(insn);
        let bits = element_bits(vtype);
        if kind.doubles_width() && bits > 32 {
            return None;
        }
        let supported = match kind {
            Kind::FloatToInteger(..) => conversion_widths(insn, bits).0 >= 16,
            Kind::IntegerToFloat(_) => conversion_widths(insn, bits).1 >= 16,
            _ => bits >= 16 || !is_float(insn),
        };
        (supported && is_legal(insn, xlen, vtype)).then_some(Self {
            kind,
            vtype,
            masked,
        })
    }
}

/// Source and result element size of a conversion between floating-point
/// numbers and integers.
pub(super) fn conversion_widths(insn: &Insn, bits: u32) -> (u32, u32) {
    match insn.op {
        Op::VfwcvtXF
        | Op::VfwcvtXuF
        | Op::VfwcvtRtzXF
        | Op::VfwcvtRtzXuF
        | Op::VfwcvtFX
        | Op::VfwcvtFXu => (bits, 2 * bits),
        Op::VfncvtXF
        | Op::VfncvtXuF
        | Op::VfncvtRtzXF
        | Op::VfncvtRtzXuF
        | Op::VfncvtFX
        | Op::VfncvtFXu => (2 * bits, bits),
        _ => (bits, bits),
    }
}

/// One instruction together with the operands every register shares.
#[derive(Clone, Copy)]
pub(super) struct Work<'a> {
    pub plan: Plan,
    pub insn: Insn,
    pub xlen: u8,
    pub state: &'a RvVectorState,
    /// End of the instruction, where paths through the runtime continue.
    pub done: Label,
    /// How a fixed-point result rounds.
    pub rounding: FixedRounding,
}

impl Work<'_> {
    pub fn bits(&self) -> u32 {
        element_bits(self.plan.vtype)
    }

    /// Whether the host computes with binary16 numbers.
    pub fn uses_half(&self) -> bool {
        let bits = self.bits();
        match self.plan.kind {
            Kind::FloatToInteger(..) => conversion_widths(&self.insn, bits).0 == 16,
            Kind::IntegerToFloat(_) => conversion_widths(&self.insn, bits).1 == 16,
            Kind::FloatClass => false,
            _ => is_float(&self.insn) && bits == 16,
        }
    }

    /// Element size of the destination.
    pub fn result_bits(&self) -> u32 {
        match self.plan.kind {
            Kind::WidenBinary(..)
            | Kind::WidenMul(..)
            | Kind::WidenMulMixed(..)
            | Kind::FloatWiden(_) => 2 * self.bits(),
            Kind::FloatToInteger(..) | Kind::IntegerToFloat(_) => {
                conversion_widths(&self.insn, self.bits()).1
            }
            _ => self.bits(),
        }
    }

    /// Most elements of the vector type.
    pub fn most(&self) -> u32 {
        maximum_length(self.plan.vtype)
    }

    /// Registers of the destination group.
    pub fn registers(&self) -> u32 {
        (self.most() * self.result_bits()).div_ceil(128).max(1)
    }

    /// Whether all elements together fill the destination registers.
    pub fn fills_registers(&self) -> bool {
        self.most() * self.result_bits() == self.registers() * 128
    }

    pub fn has_scalar(&self) -> bool {
        match self.plan.kind {
            Kind::DotBytes(..) => self.insn.raw & (1 << 26) != 0,
            _ => funct3(&self.insn) >= 3,
        }
    }

    pub fn has_immediate(&self) -> bool {
        funct3(&self.insn) == 3
    }

    /// `vfirst.m` returns -1 when no bit is set.
    pub fn xlen_mask(&self) -> u64 {
        if self.xlen == 32 {
            u64::from(u32::MAX)
        } else {
            u64::MAX
        }
    }
}
