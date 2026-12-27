//! Scalar floating-point operations.
//!
//! The host computes the result, and its sticky flags are the ones of the guest.
//! A host with [`Masm::EARLY_UNDERFLOW`] reports an underflow for a result that
//! rounding raises to the smallest normal number. The runtime computes such a
//! result again and returns the exact flags. A NaN is replaced by the canonical
//! one on a host without [`Masm::CANONICAL_NANS`]. The module `directed` computes
//! results in a rounding mode that an instruction names.

use rax_model_riscv::Op as RvOp;

use super::analysis::{FCSR, Guest, guest_register};
use super::calls::Argument;
use super::directed::Rounded;
use super::integer::boxed_destination;
use super::masm::{Alu, Cc, Farith, Fcmp, Fsz, Gpr, Label, Masm, Round, Shift, Simd};
use super::values::{float_offset, state_offset};
use super::{Engine, unsupported};
use crate::abi::riscv::helpers::{RISCV_FP_RESULT_INVALID, RiscVFpOpCode};
use crate::abi::riscv::registers::RiscVGuestRegs as Regs;
use crate::ir::ops::OpKind;
use crate::ir::types::{OpWidth, SrcOperand, VReg};
use crate::lower::LowerError;

/// Underflow in `fflags`.
const UNDERFLOW: i64 = 1 << 1;

/// Optional host capabilities that decide which operations are compiled
/// inline.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(in crate::lower::cross::riscv) struct Inline {
    /// Binary32 and binary64 operations. The other fields imply it.
    pub float: bool,
    /// Scalar binary16 arithmetic.
    pub half: bool,
    pub fma: bool,
}

/// Host operation that implements a scalar floating-point instruction.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Plan {
    Arithmetic(Farith, Fsz),
    SquareRoot(Fsz),
    /// Size, negated product and negated addend.
    Fused(Fsz, bool, bool),
    /// Operation, size and whether a NaN makes the result a NaN.
    Extremum(Farith, Fsz, bool),
    /// Comparison, size and whether a quiet NaN raises invalid.
    Compare(Fcmp, Fsz, bool),
    /// Size, inverted sign and combined signs.
    Sign(Fsz, bool, bool),
    /// Size and whether a changed value raises the inexact flag.
    Integral(Fsz, bool),
    /// Destination and source size.
    Convert(Fsz, Fsz),
    /// Signed, 64-bit source and destination size.
    FromInteger(bool, bool, Fsz),
    /// Signed, 64-bit destination and source size.
    ToInteger(bool, bool, Fsz),
    /// Binary64 to an integer modulo 2^32.
    ToWord,
}

impl Plan {
    fn new(op: RvOp) -> Option<Self> {
        use Fsz::{D, H, S};
        Some(match op {
            RvOp::FaddH => Self::Arithmetic(Farith::Add, H),
            RvOp::FaddS => Self::Arithmetic(Farith::Add, S),
            RvOp::FaddD => Self::Arithmetic(Farith::Add, D),
            RvOp::FsubH => Self::Arithmetic(Farith::Sub, H),
            RvOp::FsubS => Self::Arithmetic(Farith::Sub, S),
            RvOp::FsubD => Self::Arithmetic(Farith::Sub, D),
            RvOp::FmulH => Self::Arithmetic(Farith::Mul, H),
            RvOp::FmulS => Self::Arithmetic(Farith::Mul, S),
            RvOp::FmulD => Self::Arithmetic(Farith::Mul, D),
            RvOp::FdivH => Self::Arithmetic(Farith::Div, H),
            RvOp::FdivS => Self::Arithmetic(Farith::Div, S),
            RvOp::FdivD => Self::Arithmetic(Farith::Div, D),
            RvOp::FsqrtH => Self::SquareRoot(H),
            RvOp::FsqrtS => Self::SquareRoot(S),
            RvOp::FsqrtD => Self::SquareRoot(D),
            RvOp::FmaddH => Self::Fused(H, false, false),
            RvOp::FmaddS => Self::Fused(S, false, false),
            RvOp::FmaddD => Self::Fused(D, false, false),
            RvOp::FmsubH => Self::Fused(H, false, true),
            RvOp::FmsubS => Self::Fused(S, false, true),
            RvOp::FmsubD => Self::Fused(D, false, true),
            RvOp::FnmsubH => Self::Fused(H, true, false),
            RvOp::FnmsubS => Self::Fused(S, true, false),
            RvOp::FnmsubD => Self::Fused(D, true, false),
            RvOp::FnmaddH => Self::Fused(H, true, true),
            RvOp::FnmaddS => Self::Fused(S, true, true),
            RvOp::FnmaddD => Self::Fused(D, true, true),
            RvOp::FminH => Self::Extremum(Farith::Min, H, false),
            RvOp::FminS => Self::Extremum(Farith::Min, S, false),
            RvOp::FminD => Self::Extremum(Farith::Min, D, false),
            RvOp::FmaxH => Self::Extremum(Farith::Max, H, false),
            RvOp::FmaxS => Self::Extremum(Farith::Max, S, false),
            RvOp::FmaxD => Self::Extremum(Farith::Max, D, false),
            RvOp::FminmH => Self::Extremum(Farith::Min, H, true),
            RvOp::FminmS => Self::Extremum(Farith::Min, S, true),
            RvOp::FminmD => Self::Extremum(Farith::Min, D, true),
            RvOp::FmaxmH => Self::Extremum(Farith::Max, H, true),
            RvOp::FmaxmS => Self::Extremum(Farith::Max, S, true),
            RvOp::FmaxmD => Self::Extremum(Farith::Max, D, true),
            RvOp::FeqH => Self::Compare(Fcmp::Eq, H, false),
            RvOp::FeqS => Self::Compare(Fcmp::Eq, S, false),
            RvOp::FeqD => Self::Compare(Fcmp::Eq, D, false),
            RvOp::FltH => Self::Compare(Fcmp::Lt, H, true),
            RvOp::FltS => Self::Compare(Fcmp::Lt, S, true),
            RvOp::FltD => Self::Compare(Fcmp::Lt, D, true),
            RvOp::FltqH => Self::Compare(Fcmp::Lt, H, false),
            RvOp::FltqS => Self::Compare(Fcmp::Lt, S, false),
            RvOp::FltqD => Self::Compare(Fcmp::Lt, D, false),
            RvOp::FleH => Self::Compare(Fcmp::Le, H, true),
            RvOp::FleS => Self::Compare(Fcmp::Le, S, true),
            RvOp::FleD => Self::Compare(Fcmp::Le, D, true),
            RvOp::FleqH => Self::Compare(Fcmp::Le, H, false),
            RvOp::FleqS => Self::Compare(Fcmp::Le, S, false),
            RvOp::FleqD => Self::Compare(Fcmp::Le, D, false),
            RvOp::FsgnjH => Self::Sign(H, false, false),
            RvOp::FsgnjS => Self::Sign(S, false, false),
            RvOp::FsgnjD => Self::Sign(D, false, false),
            RvOp::FsgnjnH => Self::Sign(H, true, false),
            RvOp::FsgnjnS => Self::Sign(S, true, false),
            RvOp::FsgnjnD => Self::Sign(D, true, false),
            RvOp::FsgnjxH => Self::Sign(H, false, true),
            RvOp::FsgnjxS => Self::Sign(S, false, true),
            RvOp::FsgnjxD => Self::Sign(D, false, true),
            RvOp::FroundH => Self::Integral(H, false),
            RvOp::FroundS => Self::Integral(S, false),
            RvOp::FroundD => Self::Integral(D, false),
            RvOp::FroundnxH => Self::Integral(H, true),
            RvOp::FroundnxS => Self::Integral(S, true),
            RvOp::FroundnxD => Self::Integral(D, true),
            RvOp::FcvtSD => Self::Convert(S, D),
            RvOp::FcvtDS => Self::Convert(D, S),
            RvOp::FcvtSH => Self::Convert(S, H),
            RvOp::FcvtHS => Self::Convert(H, S),
            RvOp::FcvtDH => Self::Convert(D, H),
            RvOp::FcvtHD => Self::Convert(H, D),
            RvOp::FcvtHW => Self::FromInteger(true, false, H),
            RvOp::FcvtHWu => Self::FromInteger(false, false, H),
            RvOp::FcvtHL => Self::FromInteger(true, true, H),
            RvOp::FcvtHLu => Self::FromInteger(false, true, H),
            RvOp::FcvtSW => Self::FromInteger(true, false, S),
            RvOp::FcvtSWu => Self::FromInteger(false, false, S),
            RvOp::FcvtSL => Self::FromInteger(true, true, S),
            RvOp::FcvtSLu => Self::FromInteger(false, true, S),
            RvOp::FcvtDW => Self::FromInteger(true, false, D),
            RvOp::FcvtDWu => Self::FromInteger(false, false, D),
            RvOp::FcvtDL => Self::FromInteger(true, true, D),
            RvOp::FcvtDLu => Self::FromInteger(false, true, D),
            RvOp::FcvtWH => Self::ToInteger(true, false, H),
            RvOp::FcvtWuH => Self::ToInteger(false, false, H),
            RvOp::FcvtLH => Self::ToInteger(true, true, H),
            RvOp::FcvtLuH => Self::ToInteger(false, true, H),
            RvOp::FcvtWS => Self::ToInteger(true, false, S),
            RvOp::FcvtWuS => Self::ToInteger(false, false, S),
            RvOp::FcvtLS => Self::ToInteger(true, true, S),
            RvOp::FcvtLuS => Self::ToInteger(false, true, S),
            RvOp::FcvtmodWD => Self::ToWord,
            RvOp::FcvtWD => Self::ToInteger(true, false, D),
            RvOp::FcvtWuD => Self::ToInteger(false, false, D),
            RvOp::FcvtLD => Self::ToInteger(true, true, D),
            RvOp::FcvtLuD => Self::ToInteger(false, true, D),
            _ => return None,
        })
    }

    fn source_size(self) -> Option<Fsz> {
        match self {
            Self::Arithmetic(_, size)
            | Self::SquareRoot(size)
            | Self::Fused(size, ..)
            | Self::Extremum(_, size, _)
            | Self::Compare(_, size, _)
            | Self::Sign(size, ..)
            | Self::Integral(size, _)
            | Self::Convert(_, size)
            | Self::ToInteger(_, _, size) => Some(size),
            Self::ToWord => Some(Fsz::D),
            Self::FromInteger(..) => None,
        }
    }

    fn result_size(self) -> Option<Fsz> {
        match self {
            Self::Arithmetic(_, size)
            | Self::SquareRoot(size)
            | Self::Fused(size, ..)
            | Self::Extremum(_, size, _)
            | Self::Sign(size, ..)
            | Self::Integral(size, _)
            | Self::Convert(size, _)
            | Self::FromInteger(_, _, size) => Some(size),
            Self::Compare(..) | Self::ToInteger(..) | Self::ToWord => None,
        }
    }

    fn operands(self) -> usize {
        match self {
            Self::Fused(..) => 3,
            Self::Arithmetic(..) | Self::Extremum(..) | Self::Compare(..) | Self::Sign(..) => 2,
            Self::SquareRoot(_)
            | Self::Integral(..)
            | Self::Convert(..)
            | Self::ToInteger(..)
            | Self::ToWord => 1,
            Self::FromInteger(..) => 0,
        }
    }

    /// The host has an instruction for every rounding mode, so only a dynamic
    /// mode comes from the environment.
    fn names_rounding_mode(self) -> bool {
        matches!(
            self,
            Self::Integral(..) | Self::ToInteger(..) | Self::ToWord
        )
    }

    /// The operation and the sizes of its result and operands if generated code
    /// can compute it in the rounding mode `rm` while the host uses another one.
    fn rounded(self, rm: u8, inline: Inline) -> Option<(Rounded, [Fsz; 2])> {
        let form = match self {
            Self::Arithmetic(Farith::Add, _) => Rounded::Sum,
            Self::Arithmetic(Farith::Sub, _) => Rounded::Difference,
            Self::Arithmetic(Farith::Mul, _) => Rounded::Product,
            Self::Arithmetic(Farith::Div, _) => Rounded::Quotient,
            Self::SquareRoot(_) => Rounded::SquareRoot,
            Self::Fused(_, product, addend) => Rounded::Fused(product, addend),
            Self::Convert(..) => Rounded::Convert,
            _ => return None,
        };
        let sizes = [self.result_size()?, self.source_size()?];
        form.is_supported(sizes, rm, inline.fma)
            .then_some((form, sizes))
    }

    /// The instruction uses its rounding-mode field.
    fn has_rounding_mode(self) -> bool {
        !matches!(
            self,
            Self::Extremum(..) | Self::Compare(..) | Self::Sign(..)
        )
    }

    /// The instruction can raise the inexact flag.
    fn rounds(self) -> bool {
        match self {
            Self::Integral(_, inexact) => inexact,
            Self::Convert(to, from) => to.bits() < from.bits(),
            Self::FromInteger(_, wide, size) => wide || size != Fsz::D,
            other => other.has_rounding_mode(),
        }
    }

    /// The result can be inexact and below the smallest normal number. Sums of
    /// two numbers there are exact.
    fn may_underflow(self) -> bool {
        match self {
            Self::Arithmetic(op, _) => matches!(op, Farith::Mul | Farith::Div),
            Self::Fused(..) => true,
            Self::Convert(..) => self.rounds(),
            _ => false,
        }
    }
}

#[derive(Clone, Copy)]
struct Operation {
    plan: Plan,
    dst: VReg,
    sources: [VReg; 3],
    rm: u8,
    /// The host rounds to nearest, and generated code derives the result in the
    /// mode that the instruction names.
    rounded: Option<(Rounded, [Fsz; 2])>,
    xlen: u8,
}

fn float_index(reg: VReg) -> Option<usize> {
    match guest_register(reg) {
        Some(Guest::Float(n)) => Some(n),
        _ => None,
    }
}

/// Decide whether an operation is compiled inline. Analysis and code
/// generation both use this decision.
fn inline_operation(kind: &OpKind, inline: Inline) -> Option<Operation> {
    let OpKind::RvFp {
        dst,
        fcsr_dst,
        src1,
        src2,
        src3,
        fcsr_src,
        op,
        rm_field,
        xlen,
    } = kind
    else {
        return None;
    };
    if !inline.float {
        return None;
    }
    let plan = Plan::new(*op)?;
    let fcsr = Some(Guest::Int(FCSR));
    if guest_register(*fcsr_dst) != fcsr || guest_register(*fcsr_src) != fcsr {
        return None;
    }
    let sources = [*src1, *src2, *src3];
    if sources[..plan.operands()]
        .iter()
        .any(|&reg| float_index(reg).is_none())
        || (plan.result_size().is_some() && float_index(*dst).is_none())
    {
        return None;
    }
    let half = [plan.source_size(), plan.result_size()].contains(&Some(Fsz::H));
    if (half && !inline.half) || (matches!(plan, Plan::Fused(..)) && !inline.fma) {
        return None;
    }
    let rounded = plan.rounded(*rm_field, inline);
    let any_mode = plan.names_rounding_mode()
        || matches!(plan, Plan::FromInteger(..))
        || !plan.rounds()
        || rounded.is_some();
    let supported_mode = match rm_field {
        _ if !plan.has_rounding_mode() => true,
        0 | 7 => true,
        1..=4 => any_mode,
        _ => false,
    };
    if !supported_mode || !matches!(xlen, 32 | 64) {
        return None;
    }
    Some(Operation {
        plan,
        dst: *dst,
        sources,
        rm: *rm_field,
        rounded,
        xlen: *xlen,
    })
}

impl Operation {
    /// The host operation runs in another rounding mode than the instruction
    /// names, so only exact results are valid. Compilers round to an integral
    /// value with a pair of conversions in one directed mode, whose second
    /// conversion is always exact.
    fn requires_exact(&self) -> bool {
        matches!(self.plan, Plan::FromInteger(..)) && self.plan.rounds() && matches!(self.rm, 1..=4)
    }

    /// The instruction needs the guest's rounding mode or inexact flag in the
    /// host environment.
    fn needs_environment(&self) -> bool {
        let dynamic = self.plan.has_rounding_mode() && self.rm == 7;
        dynamic || (self.plan.rounds() && !self.requires_exact())
    }

    /// The host operation rounds in the mode the environment selects.
    fn uses_host_rounding(&self) -> bool {
        if self.plan.names_rounding_mode() {
            self.rm == 7
        } else {
            self.plan.rounds() && !self.requires_exact()
        }
    }

    /// Direction for the operations that name one.
    fn round(&self) -> Round {
        match self.rm {
            0 => Round::Nearest,
            1 => Round::Zero,
            2 => Round::Down,
            3 => Round::Up,
            4 => Round::Away,
            _ => Round::Current,
        }
    }
}

/// Whether host instructions compute an operation.
pub(super) fn is_inline(kind: &OpKind, inline: Inline) -> bool {
    inline_operation(kind, inline).is_some()
}

/// Whether an operation needs the guest's rounding mode and inexact flag in
/// the host environment.
pub(super) fn needs_environment(kind: &OpKind, inline: Inline) -> bool {
    inline_operation(kind, inline).is_some_and(|operation| operation.needs_environment())
}

/// Whether the result of an operation is compared with the smallest normal
/// number.
pub(super) fn may_underflow(kind: &OpKind, inline: Inline) -> bool {
    inline_operation(kind, inline)
        .is_some_and(|operation| operation.plan.may_underflow() && operation.rounded.is_none())
}

/// Track which floating-point registers hold a NaN-boxed binary32 value.
/// `pinned` are the registers that have a host register.
pub(super) fn step_singles(kind: &OpKind, inline: Inline, pinned: u32, singles: &mut u32) {
    if let Some(operation) = inline_operation(kind, inline) {
        if let Some(n) = float_index(operation.dst) {
            *singles &= !(1 << n);
            if operation.plan.result_size() == Some(Fsz::S) {
                *singles |= 1 << n;
            }
        }
        return;
    }
    match kind {
        OpKind::Or {
            dst, src2, width, ..
        } if boxed_destination(*dst, src2, *width).is_some() => {
            *singles |= float_index(*dst).map_or(0, |n| 1 << n);
        }
        OpKind::Mov {
            dst,
            src: SrcOperand::Reg(src),
            width: OpWidth::W64,
        } if float_index(*dst).is_some() => {
            // A move from the state copies 64 bits that nothing is known about.
            let known = float_index(*src).is_some_and(|n| *singles & pinned & (1 << n) != 0);
            let bit = float_index(*dst).map_or(0, |n| 1 << n);
            *singles = if known {
                *singles | bit
            } else {
                *singles & !bit
            };
        }
        OpKind::RvVector { insn, xlen, .. } => {
            *singles &= !super::vector::float_definitions(*insn, *xlen);
        }
        _ => {
            for reg in kind.dests() {
                *singles &= !float_index(reg).map_or(0, |n| 1 << n);
            }
        }
    }
}

/// Registers whose binary32 value an inline operation reads.
pub(super) fn single_sources(kind: &OpKind, inline: Inline) -> u32 {
    match inline_operation(kind, inline) {
        Some(operation) if operation.plan.source_size() == Some(Fsz::S) => operation.sources
            [..operation.plan.operands()]
            .iter()
            .filter_map(|&reg| float_index(reg))
            .fold(0, |set, n| set | (1 << n)),
        _ => 0,
    }
}

/// Backward step for registers whose next definition-free use reads a
/// binary32 value.
pub(super) fn step_anticipated(kind: &OpKind, inline: Inline, value: &mut u32) {
    if let OpKind::RvVector { insn, xlen, .. } = kind {
        *value &= !super::vector::float_definitions(*insn, *xlen);
    } else {
        for reg in kind.dests() {
            *value &= !float_index(reg).map_or(0, |n| 1 << n);
        }
    }
    *value |= single_sources(kind, inline);
}

impl<'a, M: Masm> Engine<'a, M> {
    pub(super) fn lower_rv_fp(&mut self, kind: &'a OpKind) -> Result<(), LowerError> {
        let Some(mut operation) = inline_operation(kind, self.inline) else {
            return self.lower_fp_call(kind);
        };
        if let Some(mode @ 0..=4) = self.state.rounding.known
            && operation.rm == 7
            && operation.plan.names_rounding_mode()
        {
            operation.rm = mode;
        }
        if operation.uses_host_rounding() {
            self.settle_rounding();
        }
        let done = self.m.new_label();
        let size = operation.plan.source_size().unwrap_or(Fsz::D);
        let sources: Vec<usize> = operation.sources[..operation.plan.operands()]
            .iter()
            .filter_map(|&reg| float_index(reg))
            .collect();
        // Boxing changes registers, so it precedes every branch.
        if size != Fsz::S {
            let used = sources.iter().fold(0, |set, n| set | (1 << n));
            self.box_singles(self.state.unboxed & used);
        }
        self.check_rounding_mode(kind, &operation, done)?;
        let mut unknown = sources.clone();
        unknown.retain(|&n| !self.holds_float(n, size));
        unknown.sort_unstable();
        unknown.dedup();
        if !unknown.is_empty() {
            // An operand that is not NaN-boxed stands for the canonical NaN.
            let (all, unboxed) = (sources.clone(), unknown.clone());
            let slow = self.cold(move |e| {
                let operands = e.unbox_operands(&all, &unboxed, size);
                e.compute_scalar(kind, &operation, operands, done)?;
                e.m.jump(done);
                Ok(())
            });
            for n in unknown {
                self.require_boxed(n, size, slow);
            }
        }
        let mut operands = [M::V0, M::V1, M::V2];
        for (operand, &n) in operands.iter_mut().zip(&sources) {
            *operand = self.float_operand(n, size, *operand);
        }
        self.compute_scalar(kind, &operation, operands, done)?;
        self.m.bind(done);
        self.define_scalar(&operation)
    }

    /// Copy the operands to scratch registers. Of the registers in `unknown`,
    /// the ones that hold no value of `size` count as the canonical NaN.
    fn unbox_operands(&mut self, sources: &[usize], unknown: &[usize], size: Fsz) -> [Simd; 3] {
        let operands = [M::V0, M::V1, M::V2];
        for (operand, &n) in operands.into_iter().zip(sources) {
            self.raw_float(n, M::T0);
            if unknown.contains(&n) {
                self.unbox_value(size);
            }
            self.m.fmov_from_gpr(true, operand, M::T0);
        }
        operands
    }

    /// Replace the raw register value in `T0` by the canonical NaN unless it is
    /// a NaN-boxed number of `size`. Changes `T1`.
    pub(super) fn unbox_value(&mut self, size: Fsz) {
        let boxed = self.m.new_label();
        self.m
            .shift_imm(Shift::Sar, true, M::T1, M::T0, size.bits());
        self.m.cmp_imm(true, M::T1, -1);
        self.m.jump_if(Cc::Eq, boxed);
        self.m.imm(M::T0, size.canonical_nan());
        self.m.bind(boxed);
    }

    /// Compute the result and its flags. A number is then in the register that
    /// [`Self::result_register`] returns, an integer in `T0`. The runtime does
    /// it when the host has no form for the operands, and continues at `done`.
    fn compute_scalar(
        &mut self,
        kind: &'a OpKind,
        operation: &Operation,
        operands: [Simd; 3],
        done: Label,
    ) -> Result<(), LowerError> {
        match operation.plan.result_size() {
            Some(size) => self.compute_float(kind, operation, operands, size, done),
            None => self.compute_integer(kind, operation, operands, done),
        }
    }

    /// Host register for a floating-point result, which can be a scratch
    /// register.
    fn result_register(&self, operation: &Operation) -> Simd {
        let n = float_index(operation.dst).unwrap_or(0);
        self.regions.float_pins[n].unwrap_or(M::V3)
    }

    /// Give the destination the result of [`Self::compute_scalar`].
    fn define_scalar(&mut self, operation: &Operation) -> Result<(), LowerError> {
        if let Some(size) = operation.plan.result_size() {
            let home = self.result_register(operation);
            let n = float_index(operation.dst).unwrap_or(0);
            self.finish_float(n, home, size == Fsz::S);
            if !matches!(operation.plan, Plan::Sign(..)) {
                self.note_fcsr();
            }
            return Ok(());
        }
        let target = self.target(operation.dst, M::T0);
        if target != M::T0 {
            self.m.mov(target, M::T0);
        }
        self.note_fcsr();
        self.define(operation.dst, target)
    }

    /// Send an instruction whose rounding mode the environment does not
    /// provide to the runtime before anything is computed.
    fn check_rounding_mode(
        &mut self,
        kind: &'a OpKind,
        operation: &Operation,
        done: Label,
    ) -> Result<(), LowerError> {
        let plan = operation.plan;
        let Some(fcsr) = self.regions.int_pins[FCSR] else {
            return Ok(());
        };
        let names_mode = operation.rm == 0 || operation.rounded.is_some();
        let nearest = names_mode && plan.rounds() && !plan.names_rounding_mode();
        let dynamic = operation.rm == 7 && plan.has_rounding_mode() && !self.rounding_is_usable(3);
        if (!nearest && !dynamic) || (nearest && self.state.rounding.known == Some(0)) {
            return Ok(());
        }
        let slow = self.cold(move |e| e.finish_fp_call(kind, true, done));
        if nearest {
            self.m.test_imm(fcsr, 0xe0);
            self.m.jump_if(Cc::Ne, slow);
        } else {
            self.require_mode(fcsr, false, slow);
        }
        Ok(())
    }

    /// Whether register `n` is known to hold a NaN-boxed value of `size`.
    pub(super) fn holds_float(&self, n: usize, size: Fsz) -> bool {
        size == Fsz::D || (size == Fsz::S && self.state.singles & (1 << n) != 0)
    }

    /// Branch to `slow` unless register `n` holds a NaN-boxed value of `size`.
    pub(super) fn require_boxed(&mut self, n: usize, size: Fsz, slow: Label) {
        match self.regions.float_pins[n] {
            Some(host) => self.m.fmov_to_gpr(true, M::T0, host),
            None => self.m.load(M::T0, M::STATE, float_offset(n), 8, false),
        }
        self.m
            .shift_imm(Shift::Sar, true, M::T0, M::T0, size.bits());
        self.m.cmp_imm(true, M::T0, -1);
        self.m.jump_if(Cc::Ne, slow);
    }

    /// SIMD register whose lowest lane is the value of register `n`. The
    /// caller has established that the value is NaN-boxed.
    pub(super) fn float_operand(&mut self, n: usize, size: Fsz, scratch: Simd) -> Simd {
        match self.regions.float_pins[n] {
            _ if size == Fsz::D => self.float_raw_simd(n, scratch),
            Some(host) => host,
            None => {
                self.m
                    .fload(scratch, M::STATE, float_offset(n), size.bits() / 8);
                scratch
            }
        }
    }

    /// [`Self::compute_scalar`] for a floating-point result of `size`.
    fn compute_float(
        &mut self,
        kind: &'a OpKind,
        operation: &Operation,
        operands: [Simd; 3],
        size: Fsz,
        done: Label,
    ) -> Result<(), LowerError> {
        let [a, b, c] = operands;
        let plan = operation.plan;
        let home = self.result_register(operation);
        if let Some((form, sizes)) = operation.rounded {
            let slow = self.cold(move |e| e.finish_fp_call(kind, false, done));
            return self.round_in_mode(form, sizes, operation.rm, home, operands, slow);
        }
        let used = &operands[..plan.operands()];
        // The runtime repeats an operation that may be an underflow and needs
        // its operands then. So do the sequences for the NaNs of a fused
        // operation and of an extremum.
        let may_repeat = M::EARLY_UNDERFLOW && plan.may_underflow();
        let replaces_operand = !may_repeat
            && matches!(
                plan,
                Plan::Arithmetic(..) | Plan::SquareRoot(_) | Plan::Convert(..) | Plan::Sign(..)
            );
        let result = if used.contains(&home) && !replaces_operand {
            M::V3
        } else {
            home
        };

        let slow = if may_repeat || operation.requires_exact() {
            self.cold(move |e| e.finish_fp_call(kind, false, done))
        } else {
            done
        };
        match plan {
            Plan::Arithmetic(op, _) => {
                self.m.farith(op, size, result, a, b);
                if may_repeat {
                    let factors = if op == Farith::Div { [a, a] } else { [a, b] };
                    self.check_product(size, result, size, factors, slow);
                }
                self.canonicalize(size, result);
            }
            Plan::SquareRoot(_) => {
                self.m.fsqrt(size, result, a);
                self.canonicalize(size, result);
            }
            Plan::Fused(_, product, addend) => {
                self.m.fma(size, product, addend, result, a, b, c);
                if may_repeat {
                    self.check_product(size, result, size, [a, b], slow);
                }
                self.canonicalize_fused(size, result, a, b);
            }
            // The host returns a NaN for a NaN.
            Plan::Extremum(op, _, true) if M::CANONICAL_NANS => {
                self.m.farith(op, size, result, a, b);
            }
            Plan::Extremum(op, ..) if M::CANONICAL_NANS => {
                let ready = self.m.new_label();
                let signaling = self.cold(move |e| {
                    e.choose_number(size, result, a, b);
                    e.m.jump(ready);
                    Ok(())
                });
                self.m.fextremum(op, size, result, a, b);
                self.m.jump_if_nan(size, result, result, signaling);
                self.m.bind(ready);
            }
            Plan::Extremum(op, _, keeps_nan) => {
                let ready = self.m.new_label();
                let special = self.cold(move |e| {
                    e.load_canonical_nan(size, result);
                    if !keeps_nan {
                        e.choose_number(size, result, a, b);
                    }
                    e.m.jump(ready);
                    Ok(())
                });
                self.m.jump_if_nan(size, a, b, special);
                self.m.farith(op, size, result, a, b);
                self.m.bind(ready);
            }
            Plan::Sign(_, invert, xor) => {
                self.m.fsign(size, invert, xor, result, a, b);
            }
            Plan::Convert(_, from) => {
                self.m.fconvert(size, result, from, a);
                if may_repeat {
                    self.check_product(size, result, from, [a, a], slow);
                }
                self.canonicalize(size, result);
            }
            Plan::Integral(_, inexact) => {
                self.m
                    .round_to_integral(operation.round(), inexact, size, result, a);
                self.canonicalize(size, result);
            }
            Plan::FromInteger(signed, wide, _) => {
                let value = self.value(operation.sources[0], M::T0)?;
                if operation.requires_exact() {
                    self.require_exact_integer(signed, wide, size, value, slow);
                }
                self.m.int_to_float(signed, wide, size, result, value);
            }
            Plan::Compare(..) | Plan::ToInteger(..) | Plan::ToWord => {
                return unsupported("floating-point result of an integer operation");
            }
        }
        if result != home {
            self.m.fmov(home, result);
        }
        if size == Fsz::H {
            // Binary16 values are kept with their NaN box.
            self.m.fmov_to_gpr(false, M::T0, home);
            self.m.alu_imm(Alu::Or, true, M::T0, M::T0, !0xffff);
            self.m.fmov_from_gpr(true, home, M::T0);
        }
        Ok(())
    }

    /// Replace a NaN by the canonical one. Changes `T0`.
    pub(super) fn canonicalize(&mut self, size: Fsz, result: Simd) {
        if M::CANONICAL_NANS {
            return;
        }
        let ready = self.m.new_label();
        let nan = self.cold(move |e| {
            e.load_canonical_nan(size, result);
            e.m.jump(ready);
            Ok(())
        });
        self.m.jump_if_nan_result(size, result, nan);
        self.m.bind(ready);
    }

    /// [`Self::canonicalize`] for a fused operation with the factors `a` and
    /// `b`, which may lack the invalid flag. Changes `V0`.
    fn canonicalize_fused(&mut self, size: Fsz, result: Simd, a: Simd, b: Simd) {
        if M::CANONICAL_NANS {
            return;
        }
        let ready = self.m.new_label();
        let nan = self.cold(move |e| {
            e.m.raise_invalid_product(size, a, b, M::V0);
            e.load_canonical_nan(size, result);
            e.m.jump(ready);
            Ok(())
        });
        self.m.jump_if_nan_result(size, result, nan);
        self.m.bind(ready);
    }

    fn load_canonical_nan(&mut self, size: Fsz, out: Simd) {
        self.m.imm(M::T0, size.canonical_nan());
        self.m.fmov_from_gpr(true, out, M::T0);
    }

    /// Correct the canonical NaN in `result`, the minimum or maximum of `a` and
    /// `b`, if one of them is a number.
    fn choose_number(&mut self, size: Fsz, result: Simd, a: Simd, b: Simd) {
        debug_assert!(result != a && result != b);
        for number in [a, b] {
            let is_nan = self.m.new_label();
            self.m.jump_if_nan(size, number, number, is_nan);
            self.m.fmov(result, number);
            self.m.bind(is_nan);
        }
    }

    /// Record the result in `home`, which may be a scratch register.
    fn finish_float(&mut self, n: usize, home: Simd, single: bool) {
        if self.regions.float_pins[n].is_some() {
            self.note_float(n, single, single);
        } else if single {
            self.m.fstore(home, M::STATE, float_offset(n), 4);
            self.m.imm(M::T0, u64::MAX);
            self.m.store(M::T0, M::STATE, float_offset(n) + 4, 4);
        } else {
            self.m.fstore(home, M::STATE, float_offset(n), 8);
        }
    }

    fn note_fcsr(&mut self) {
        if self.regions.int_pins[FCSR].is_some() {
            self.state.dirty.g |= 1 << FCSR;
        }
    }

    /// Add an underflow of the host with [`Masm::EARLY_UNDERFLOW`] to `fflags`.
    /// A result is exact when a factor of the product, the dividend or the only
    /// operand is zero.
    fn check_product(
        &mut self,
        size: Fsz,
        result: Simd,
        factor_size: Fsz,
        factors: [Simd; 2],
        slow: Label,
    ) {
        let accept = self.m.new_label();
        let special = self.cold(move |e| {
            // Reading the flags takes longer than these comparisons.
            e.accept_zero_factor(factor_size, factors, accept);
            e.accept_known_underflow(accept);
            // The host reports an underflow for a result that rounding has
            // raised to a normal number. Only the runtime can tell whether it
            // is one.
            e.m.fmov_to_gpr(true, M::T0, result);
            e.m.test_imm(M::T0, size.infinity());
            e.m.jump_if(Cc::Ne, slow);
            e.record_underflow();
            e.m.jump(accept);
            Ok(())
        });
        let least = self.regions.least_pin;
        self.m.jump_if_tiny(size, result, least, special);
        self.m.bind(accept);
    }

    /// Continue at `accept` unless the host reports an underflow that `fflags`
    /// does not contain. Every operation that can cause one records it, so the
    /// last one did. Changes `T2`.
    pub(super) fn accept_known_underflow(&mut self, accept: Label) {
        self.m.jump_unless_underflow(accept);
        let fcsr = match self.regions.int_pins[FCSR] {
            Some(host) => host,
            None => {
                self.m.load(M::T2, M::STATE, state_offset(FCSR), 8, false);
                M::T2
            }
        };
        self.m.test_imm(fcsr, UNDERFLOW as u64);
        self.m.jump_if(Cc::Ne, accept);
    }

    /// Add the underflow flag to `fflags`. Changes `T2`.
    pub(super) fn record_underflow(&mut self) {
        match self.regions.int_pins[FCSR] {
            // The operation marks the register as changed.
            Some(host) => self.m.alu_imm(Alu::Or, true, host, host, UNDERFLOW),
            None => {
                let offset = state_offset(FCSR);
                self.m.load(M::T2, M::STATE, offset, 8, false);
                self.m.alu_imm(Alu::Or, true, M::T2, M::T2, UNDERFLOW);
                self.m.store(M::T2, M::STATE, offset, 8);
            }
        }
    }

    /// Branch to `accept` when one of the operands is a zero. Changes `T0`.
    fn accept_zero_factor(&mut self, size: Fsz, factors: [Simd; 2], accept: Label) {
        for factor in factors {
            self.m.fmov_to_gpr(true, M::T0, factor);
            // The shift moves the sign bit out of the register.
            self.m
                .shift_imm(Shift::Shl, true, M::T0, M::T0, 65 - size.bits());
            self.m.cmp_imm(true, M::T0, 0);
            self.m.jump_if(Cc::Eq, accept);
        }
    }

    /// Branch to `slow` unless the magnitude of an integer fits the significand
    /// of `size`.
    fn require_exact_integer(
        &mut self,
        signed: bool,
        wide: bool,
        size: Fsz,
        value: Gpr,
        slow: Label,
    ) {
        let significand = match size {
            Fsz::H => 11,
            Fsz::S => 24,
            Fsz::D => 53,
        };
        if signed {
            // Only the sign remains of a value in range.
            self.m
                .shift_imm(Shift::Sar, wide, M::T1, value, significand);
            self.m.alu_imm(Alu::Add, wide, M::T1, M::T1, 1);
            self.m.cmp_imm(wide, M::T1, 1);
        } else {
            self.m
                .shift_imm(Shift::Shr, wide, M::T1, value, significand);
            self.m.cmp_imm(wide, M::T1, 0);
        }
        self.m.jump_if(Cc::Ugt, slow);
    }

    /// [`Self::compute_scalar`] for an integer result.
    fn compute_integer(
        &mut self,
        kind: &'a OpKind,
        operation: &Operation,
        operands: [Simd; 3],
        done: Label,
    ) -> Result<(), LowerError> {
        let [a, b, _] = operands;
        let round = operation.round();
        match operation.plan {
            Plan::Compare(op, size, signaling) => {
                self.m.fcmp_set(op, signaling, size, M::T0, a, b);
            }
            Plan::ToInteger(signed, wide, size) => {
                let ready = self.m.new_label();
                let special = self.cold(move |e| {
                    e.m.special_float_to_int(round, signed, wide, M::T0, size, a);
                    e.m.jump(ready);
                    Ok(())
                });
                self.m
                    .float_to_int(round, signed, wide, M::T0, size, a, special);
                self.m.bind(ready);
                if !wide && operation.xlen == 64 {
                    // FCVT.WU also sign-extends its 32-bit result.
                    self.m.extend(M::T0, M::T0, 32, true);
                }
            }
            Plan::ToWord => {
                if self.m.has_modular_conversion() {
                    self.m.double_to_word(M::T0, a);
                } else {
                    let slow = self.cold(move |e| e.finish_fp_call(kind, false, done));
                    self.m
                        .float_to_int(round, true, false, M::T0, Fsz::D, a, slow);
                }
                if operation.xlen == 64 {
                    self.m.extend(M::T0, M::T0, 32, true);
                }
            }
            _ => return unsupported("integer result of a floating-point operation"),
        }
        Ok(())
    }

    /// Run an inline operation in the runtime. Leaves an integer result in
    /// `T0` or a floating-point result in the destination's register, then
    /// continues at `done`.
    fn finish_fp_call(
        &mut self,
        kind: &'a OpKind,
        may_trap: bool,
        done: Label,
    ) -> Result<(), LowerError> {
        let OpKind::RvFp { dst, .. } = kind else {
            return unsupported("floating-point callback operands");
        };
        self.emit_fp_call(kind, may_trap)?;
        self.store_flags(M::T1);
        if let Some(n) = float_index(*dst) {
            let home = self.regions.float_pins[n].unwrap_or(M::V3);
            self.m.fmov_from_gpr(true, home, M::T0);
        }
        self.m.jump(done);
        Ok(())
    }

    /// Call the scalar callback: the value is in `T0`, the new `fcsr` in `T1`.
    fn emit_fp_call(&mut self, kind: &'a OpKind, may_trap: bool) -> Result<(), LowerError> {
        let OpKind::RvFp {
            dst: _,
            src1,
            src2,
            src3,
            fcsr_src,
            op,
            rm_field,
            xlen,
            ..
        } = kind
        else {
            return unsupported("floating-point callback operands");
        };
        let Some(code) = RiscVFpOpCode::from_op(*op) else {
            return unsupported(format_args!("scalar-FP helper operation {op:?}"));
        };
        let fcsr = match (guest_register(*fcsr_src), self.regions.int_pins[FCSR]) {
            (Some(Guest::Int(FCSR)), Some(host)) => Argument::Register(host),
            _ => Argument::Value(*fcsr_src),
        };
        self.call(
            Regs::FP_FN_OFFSET,
            &[
                Argument::Immediate(code as u64),
                Argument::Immediate(u64::from(*rm_field)),
                fcsr,
                Argument::Value(*src1),
                Argument::Value(*src2),
                Argument::Value(*src3),
            ],
        )?;
        if may_trap {
            let pc = self.state.pc;
            let trap = self.cold(move |e| e.emit_exit(pc, Regs::EXIT_TRAP));
            self.m.cmp_imm(true, M::T1, RISCV_FP_RESULT_INVALID as i64);
            self.m.jump_if(Cc::Eq, trap);
        }
        if *xlen == 32 && rax_model_riscv::float::fp_writes_int_dst(*op) {
            self.m.mov_w(false, M::T0, M::T0);
        }
        Ok(())
    }

    /// Replace `fcsr` after an operation that only added flags.
    fn store_flags(&mut self, value: Gpr) {
        match self.regions.int_pins[FCSR] {
            Some(host) => {
                self.m.mov(host, value);
                self.state.dirty.g |= 1 << FCSR;
            }
            None => self.m.store(value, M::STATE, state_offset(FCSR), 8),
        }
    }

    fn lower_fp_call(&mut self, kind: &'a OpKind) -> Result<(), LowerError> {
        let OpKind::RvFp {
            dst,
            fcsr_dst,
            op,
            rm_field,
            xlen,
            ..
        } = kind
        else {
            return unsupported("floating-point callback operands");
        };
        if !matches!(xlen, 32 | 64) {
            return unsupported(format_args!("scalar-FP XLEN {xlen}"));
        }
        if *rm_field > 7 {
            return unsupported(format_args!("scalar-FP rounding field {rm_field}"));
        }
        if *xlen == 32 && rax_model_riscv::float::fp_requires_rv64(*op) {
            return unsupported(format_args!("RV64-only operation {op:?} with XLEN 32"));
        }
        self.emit_fp_call(kind, true)?;
        if guest_register(*fcsr_dst) == Some(Guest::Int(FCSR)) {
            self.store_flags(M::T1);
        } else {
            self.define(*fcsr_dst, M::T1)?;
        }
        self.define(*dst, M::T0)
    }
}
