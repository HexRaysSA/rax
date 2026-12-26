//! Scalar floating-point operations.
//!
//! The host computes the result. A NaN may have to be replaced by the canonical
//! one and a result at or below the smallest normal number may be an underflow,
//! so those results are computed again by the runtime, which returns the exact
//! value and flags. The other flags come from the sticky flags of the host if
//! they are exact. Otherwise only the inexact flag does, and infinities need
//! the runtime too.

use rax_model_riscv::Op as RvOp;

use super::analysis::{FCSR, Guest, guest_register};
use super::calls::Argument;
use super::integer::boxed_destination;
use super::masm::{Alu, Cc, Farith, Fcmp, Fsz, Gpr, Label, Masm, Round, Shift, Simd};
use super::values::{float_offset, state_offset};
use super::{Engine, unsupported};
use crate::abi::riscv::helpers::{RISCV_FP_RESULT_INVALID, RiscVFpOpCode};
use crate::abi::riscv::registers::RiscVGuestRegs as Regs;
use crate::ir::ops::OpKind;
use crate::ir::types::{OpWidth, SrcOperand, VReg};
use crate::lower::LowerError;

/// Optional host capabilities that decide which operations are compiled
/// inline.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(in crate::lower::cross::riscv) struct Inline {
    /// Binary32 and binary64 operations. The other fields imply it.
    pub float: bool,
    /// Scalar binary16 arithmetic.
    pub half: bool,
    /// The host converts integers to binary16 directly. Otherwise they are
    /// converted to binary32 first, which must represent them exactly.
    pub half_from_integers: bool,
    pub fma: bool,
}

/// Host operation that implements a scalar floating-point instruction.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Plan {
    Arithmetic(Farith, Fsz),
    SquareRoot(Fsz),
    /// Size, negated product and negated addend.
    Fused(Fsz, bool, bool),
    Extremum(Farith, Fsz),
    Compare(Fcmp, Fsz),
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
            RvOp::FminH => Self::Extremum(Farith::Min, H),
            RvOp::FminS => Self::Extremum(Farith::Min, S),
            RvOp::FminD => Self::Extremum(Farith::Min, D),
            RvOp::FmaxH => Self::Extremum(Farith::Max, H),
            RvOp::FmaxS => Self::Extremum(Farith::Max, S),
            RvOp::FmaxD => Self::Extremum(Farith::Max, D),
            // The forms differ only when an operand is a NaN.
            RvOp::FminmH => Self::Extremum(Farith::Min, H),
            RvOp::FminmS => Self::Extremum(Farith::Min, S),
            RvOp::FminmD => Self::Extremum(Farith::Min, D),
            RvOp::FmaxmH => Self::Extremum(Farith::Max, H),
            RvOp::FmaxmS => Self::Extremum(Farith::Max, S),
            RvOp::FmaxmD => Self::Extremum(Farith::Max, D),
            RvOp::FeqH => Self::Compare(Fcmp::Eq, H),
            RvOp::FeqS => Self::Compare(Fcmp::Eq, S),
            RvOp::FeqD => Self::Compare(Fcmp::Eq, D),
            RvOp::FltH | RvOp::FltqH => Self::Compare(Fcmp::Lt, H),
            RvOp::FltS | RvOp::FltqS => Self::Compare(Fcmp::Lt, S),
            RvOp::FltD | RvOp::FltqD => Self::Compare(Fcmp::Lt, D),
            RvOp::FleH | RvOp::FleqH => Self::Compare(Fcmp::Le, H),
            RvOp::FleS | RvOp::FleqS => Self::Compare(Fcmp::Le, S),
            RvOp::FleD | RvOp::FleqD => Self::Compare(Fcmp::Le, D),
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
            // The results of FCVTMOD differ only for values out of range.
            RvOp::FcvtWD | RvOp::FcvtmodWD => Self::ToInteger(true, false, D),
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
            | Self::Extremum(_, size)
            | Self::Compare(_, size)
            | Self::Sign(size, ..)
            | Self::Integral(size, _)
            | Self::Convert(_, size)
            | Self::ToInteger(_, _, size) => Some(size),
            Self::FromInteger(..) => None,
        }
    }

    fn result_size(self) -> Option<Fsz> {
        match self {
            Self::Arithmetic(_, size)
            | Self::SquareRoot(size)
            | Self::Fused(size, ..)
            | Self::Extremum(_, size)
            | Self::Sign(size, ..)
            | Self::Integral(size, _)
            | Self::Convert(size, _)
            | Self::FromInteger(_, _, size) => Some(size),
            Self::Compare(..) | Self::ToInteger(..) => None,
        }
    }

    fn operands(self) -> usize {
        match self {
            Self::Fused(..) => 3,
            Self::Arithmetic(..) | Self::Extremum(..) | Self::Compare(..) | Self::Sign(..) => 2,
            Self::SquareRoot(_) | Self::Integral(..) | Self::Convert(..) | Self::ToInteger(..) => 1,
            Self::FromInteger(..) => 0,
        }
    }

    /// The host has an instruction for every rounding mode, so only a dynamic
    /// mode comes from the environment.
    fn names_rounding_mode(self) -> bool {
        matches!(self, Self::Integral(..) | Self::ToInteger(..))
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

struct Operation {
    plan: Plan,
    dst: VReg,
    sources: [VReg; 3],
    rm: u8,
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
    let any_mode =
        plan.names_rounding_mode() || matches!(plan, Plan::FromInteger(..)) || !plan.rounds();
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

/// Whether an operation needs the guest's rounding mode and inexact flag in
/// the host environment.
pub(super) fn needs_environment(kind: &OpKind, inline: Inline) -> bool {
    inline_operation(kind, inline).is_some_and(|operation| operation.needs_environment())
}

/// Whether the result of an operation is compared with the smallest normal
/// number.
pub(super) fn may_underflow(kind: &OpKind, inline: Inline) -> bool {
    inline_operation(kind, inline).is_some_and(|operation| operation.plan.may_underflow())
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
        let mut unknown = sources.clone();
        unknown.retain(|&n| !self.holds_float(n, size));
        unknown.sort_unstable();
        unknown.dedup();
        if !unknown.is_empty() {
            // An operand that is not NaN-boxed stands for the canonical NaN.
            let slow = self.cold(move |e| e.finish_fp_call(kind, true, done));
            for n in unknown {
                self.require_boxed(n, size, slow);
            }
        }
        let mut operands = [M::V0, M::V1, M::V2];
        for (operand, &n) in operands.iter_mut().zip(&sources) {
            *operand = self.float_operand(n, size, *operand);
        }
        self.check_rounding_mode(kind, &operation, done)?;
        match operation.plan.result_size() {
            Some(size) => self.lower_float_result(kind, &operation, operands, size, done),
            None => self.lower_integer_result(kind, &operation, operands, done),
        }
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
        let nearest = operation.rm == 0 && plan.rounds() && !plan.names_rounding_mode();
        let dynamic = operation.rm == 7 && plan.has_rounding_mode() && !self.rounding_is_usable();
        if (!nearest && !dynamic) || (nearest && self.state.rounding.known == Some(0)) {
            return Ok(());
        }
        let slow = self.cold(move |e| e.finish_fp_call(kind, true, done));
        if nearest {
            self.m.test_imm(fcsr, 0xe0);
            self.m.jump_if(Cc::Ne, slow);
        } else {
            self.extract_mode(M::T0, fcsr);
            self.m.cmp_imm(false, M::T0, 3);
            self.m.jump_if(Cc::Ugt, slow);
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

    fn lower_float_result(
        &mut self,
        kind: &'a OpKind,
        operation: &Operation,
        operands: [Simd; 3],
        size: Fsz,
        done: Label,
    ) -> Result<(), LowerError> {
        let [a, b, c] = operands;
        let plan = operation.plan;
        let n = float_index(operation.dst).unwrap_or(0);
        let home = self.regions.float_pins[n].unwrap_or(M::V3);
        let used = &operands[..plan.operands()];
        // The runtime still needs the operands when it repeats the operation.
        let result = if used.contains(&home) { M::V3 } else { home };

        let always_exact = match plan {
            Plan::Sign(..) => true,
            // Every integer is within the range of binary32.
            Plan::FromInteger(..) => size != Fsz::H && !operation.requires_exact(),
            _ => false,
        };
        let slow = if always_exact {
            done
        } else {
            self.cold(move |e| e.finish_fp_call(kind, false, done))
        };
        match plan {
            Plan::Arithmetic(op, _) => {
                self.m.farith(op, size, result, a, b);
                match op {
                    Farith::Add | Farith::Sub => self.check_sum(size, result, slow),
                    Farith::Div => self.check_product(size, result, size, [a, a], slow),
                    _ => self.check_product(size, result, size, [a, b], slow),
                }
            }
            Plan::SquareRoot(_) => {
                self.m.fsqrt(size, result, a);
                if M::EXACT_FLAGS {
                    self.m.jump_if_nan(size, result, result, slow);
                } else {
                    self.check_product(size, result, size, [a, a], slow);
                }
            }
            Plan::Fused(_, product, addend) => {
                self.m.fma(size, product, addend, result, a, b, c);
                self.check_product(size, result, size, [a, b], slow);
            }
            Plan::Extremum(op, _) => {
                self.m.jump_if_nan(size, a, b, slow);
                self.m.farith(op, size, result, a, b);
            }
            Plan::Sign(_, invert, xor) => {
                self.m.fsign(size, invert, xor, result, a, b);
            }
            Plan::Convert(_, from) => {
                if plan.rounds() {
                    self.m.fconvert(size, result, from, a);
                    self.check_product(size, result, from, [a, a], slow);
                } else {
                    self.m.jump_if_nan(from, a, a, slow);
                    self.m.fconvert(size, result, from, a);
                }
            }
            Plan::Integral(_, inexact) => {
                self.m.jump_if_nan(size, a, a, slow);
                self.m
                    .round_to_integral(operation.round(), inexact, size, result, a);
            }
            Plan::FromInteger(signed, wide, _) => {
                let value = self.value(operation.sources[0], M::T0)?;
                if operation.requires_exact() {
                    self.require_exact_integer(signed, wide, size, value, slow);
                } else if size == Fsz::H && !self.inline.half_from_integers {
                    self.require_exact_integer(signed, wide, Fsz::S, value, slow);
                }
                self.m.int_to_float(signed, wide, size, result, value);
                if size == Fsz::H && !operation.requires_exact() && !M::EXACT_FLAGS {
                    self.jump_unless_ordinary(size, result, slow);
                }
            }
            Plan::Compare(..) | Plan::ToInteger(..) => {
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
        self.m.bind(done);
        let single = size == Fsz::S;
        self.finish_float(n, home, single);
        self.note_fcsr();
        Ok(())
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

    fn jump_unless_ordinary(&mut self, size: Fsz, value: Simd, target: Label) {
        let least = self.regions.least_pin;
        self.m.jump_unless_ordinary(size, value, least, target);
    }

    /// Sums and differences at or below twice the smallest normal number are
    /// exact, so only the other special results need the runtime.
    pub(super) fn check_sum(&mut self, size: Fsz, result: Simd, slow: Label) {
        if M::EXACT_FLAGS {
            self.m.jump_if_nan(size, result, result, slow);
            return;
        }
        if size == Fsz::H {
            self.jump_unless_ordinary(size, result, slow);
            return;
        }
        let accept = self.m.new_label();
        let special = self.cold(move |e| {
            let wide = size == Fsz::D;
            // Twice the smallest normal number, shifted left once.
            let limit = if wide { 2 << 53 } else { 2 << 24 };
            e.m.fmov_to_gpr(wide, M::T0, result);
            e.m.shift_imm(Shift::Shl, wide, M::T0, M::T0, 1);
            e.m.imm(M::T2, limit);
            e.m.cmp(wide, M::T0, M::T2);
            e.m.jump_if(Cc::Ule, accept);
            e.m.jump(slow);
            Ok(())
        });
        self.jump_unless_ordinary(size, result, special);
        self.m.bind(accept);
    }

    /// A finite result is exact when a factor of the product, the dividend or
    /// the only operand is zero, so only the other special results need the
    /// runtime.
    fn check_product(
        &mut self,
        size: Fsz,
        result: Simd,
        factor_size: Fsz,
        factors: [Simd; 2],
        slow: Label,
    ) {
        let accept = self.m.new_label();
        if M::EXACT_FLAGS {
            let special = self.cold(move |e| {
                e.m.jump_if_nan(size, result, result, slow);
                // Reading the flags takes longer than these comparisons.
                e.accept_zero_factor(factor_size, factors, accept);
                e.m.jump_unless_underflow(accept);
                e.m.jump(slow);
                Ok(())
            });
            self.jump_unless_ordinary(size, result, special);
            self.m.bind(accept);
            return;
        }
        let special = self.cold(move |e| {
            let infinity = match size {
                Fsz::H => 0xf800u64 << 48,
                Fsz::S => 0xff00 << 48,
                Fsz::D => 0xffe0 << 48,
            };
            // The shift moves the sign bit out of the register.
            e.m.fmov_to_gpr(true, M::T0, result);
            e.m.shift_imm(Shift::Shl, true, M::T0, M::T0, 65 - size.bits());
            e.m.imm(M::T1, infinity);
            e.m.cmp(true, M::T0, M::T1);
            e.m.jump_if(Cc::Uge, slow);
            e.accept_zero_factor(factor_size, factors, accept);
            e.m.jump(slow);
            Ok(())
        });
        self.jump_unless_ordinary(size, result, special);
        self.m.bind(accept);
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

    fn lower_integer_result(
        &mut self,
        kind: &'a OpKind,
        operation: &Operation,
        operands: [Simd; 3],
        done: Label,
    ) -> Result<(), LowerError> {
        let [a, b, _] = operands;
        let slow = self.cold(move |e| e.finish_fp_call(kind, false, done));
        let target = self.target(operation.dst, M::T0);
        match operation.plan {
            Plan::Compare(op, size) => {
                self.m.jump_if_nan(size, a, b, slow);
                self.m.fcmp_set(op, size, M::T0, a, b);
            }
            Plan::ToInteger(signed, wide, size) => {
                self.m
                    .float_to_int(operation.round(), signed, wide, M::T0, size, a, slow);
                if !wide && operation.xlen == 64 {
                    // FCVT.WU also sign-extends its 32-bit result.
                    self.m.extend(M::T0, M::T0, 32, true);
                }
            }
            _ => return unsupported("integer result of a floating-point operation"),
        }
        self.m.bind(done);
        if target != M::T0 {
            self.m.mov(target, M::T0);
        }
        self.note_fcsr();
        self.define(operation.dst, target)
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
