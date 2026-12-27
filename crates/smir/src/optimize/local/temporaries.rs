//! Arm operations that pass a value inside one guest instruction.
//!
//! The Arm lifters compute extended operands, long products and written-back
//! bases into virtual registers. The rules here give the operation that reads
//! such a register the operands of the operation that defined it, in forms that
//! the A64 instruction set and both AArch64 lowerers have. The rules for
//! architectural registers do not apply to these operations, because the
//! lowerers match some sequences over virtual registers as a whole.

use crate::ir::flags::FlagUpdate;
use crate::ir::ops::{OpKind, SmirOp};
use crate::ir::types::{ArchReg, ArmReg, ExtendOp, OpWidth, ShiftOp, SrcOperand, VReg};

use super::build::{Rewrite, constant};
use super::facts::{Definition, Scope};
use super::guest::Guest;
use super::operands::{for_each_scalar_source, set_scalar_result};
use super::transfer::{known_result, scalar_result};
use super::{MERGED, updates_flags};

/// Largest left shift of an extended register operand.
const MAX_EXTENDED_SHIFT: u32 = 4;

/// Whether the rules of this module apply to `kind`, in place of the rules for
/// architectural registers.
pub(super) fn passes_temporary(guest: Guest, kind: &OpKind) -> bool {
    if guest != Guest::Arm {
        return false;
    }
    let is_temporary =
        |register: &VReg| matches!(register, VReg::Virtual(_)) && *register != MERGED;
    if let Some((result, _)) = scalar_result(kind) {
        let mut found = is_temporary(&result);
        if for_each_scalar_source(kind, |register| found |= is_temporary(register)) {
            return found;
        }
    }
    kind.dests().iter().any(is_temporary) || kind.source_vregs().iter().any(is_temporary)
}

/// Whether the first of `ops` computes an operand that the AArch64 lowerer
/// makes a part of the instruction that reads it.
///
/// No rule may replace such an operand by a constant, even if its value is
/// known, because the constant needs instructions of its own.
pub(super) fn is_part_of_instruction(ops: &[SmirOp]) -> bool {
    is_select_operand(ops) || is_extended_factor(ops)
}

/// Whether the first of `ops` computes the second operand of `CSINC`, `CSINV`
/// or `CSNEG`.
///
/// The value is known in `CSET` and `CSETM`, which select between the zero
/// register and its increment or complement.
fn is_select_operand(ops: &[SmirOp]) -> bool {
    let [first, rest @ ..] = ops else {
        return false;
    };
    let (OpKind::Add {
        dst: operand @ VReg::Virtual(_),
        src2: SrcOperand::Imm(1),
        flags: FlagUpdate::None,
        ..
    }
    | OpKind::Not {
        dst: operand @ VReg::Virtual(_),
        ..
    }
    | OpKind::Neg {
        dst: operand @ VReg::Virtual(_),
        flags: FlagUpdate::None,
        ..
    }) = &first.kind
    else {
        return false;
    };
    let mut same_instruction = rest.iter().take_while(|op| op.guest_pc == first.guest_pc);
    same_instruction.any(|op| match &op.kind {
        OpKind::Select {
            src_true,
            src_false,
            ..
        } => src_true == operand || src_false == operand,
        _ => false,
    })
}

/// Whether the first of `ops` extends a factor of a long product, such as the
/// one of `SMADDL`, from 32 to 64 bits.
fn is_extended_factor(ops: &[SmirOp]) -> bool {
    let [first, rest @ ..] = ops else {
        return false;
    };
    let (OpKind::ZeroExtend {
        dst: factor @ VReg::Virtual(_),
        from_width: OpWidth::W32,
        to_width: OpWidth::W64,
        ..
    }
    | OpKind::SignExtend {
        dst: factor @ VReg::Virtual(_),
        from_width: OpWidth::W32,
        to_width: OpWidth::W64,
        ..
    }) = &first.kind
    else {
        return false;
    };
    let mut same_instruction = rest.iter().take_while(|op| op.guest_pc == first.guest_pc);
    same_instruction.any(|op| match &op.kind {
        OpKind::MulU {
            dst_hi: None,
            src1,
            src2: SrcOperand::Reg(src2),
            width: OpWidth::W64,
            ..
        }
        | OpKind::MulS {
            dst_hi: None,
            src1,
            src2: SrcOperand::Reg(src2),
            width: OpWidth::W64,
            ..
        }
        | OpKind::MulAdd {
            src1,
            src2,
            width: OpWidth::W64,
            ..
        }
        | OpKind::MulSub {
            src1,
            src2,
            width: OpWidth::W64,
            ..
        } => src1 == factor || src2 == factor,
        _ => false,
    })
}

/// Rewrite an operation that reads or writes a virtual register.
pub(super) fn rewrite_temporary(scope: &Scope<'_>, kind: &OpKind) -> Option<Rewrite> {
    if let Some(rewrite) = known_value(scope, kind) {
        return Some(rewrite);
    }
    match kind {
        OpKind::ZeroExtend {
            dst,
            src,
            from_width: OpWidth::W64,
            to_width: OpWidth::W64,
        }
        | OpKind::SignExtend {
            dst,
            src,
            from_width: OpWidth::W64,
            to_width: OpWidth::W64,
        } => Rewrite::one(
            "full-width-extension",
            OpKind::Mov {
                dst: *dst,
                src: SrcOperand::Reg(*src),
                width: OpWidth::W64,
            },
        ),
        OpKind::Mov {
            dst,
            src: SrcOperand::Reg(src),
            width,
        } => written_back_sum(scope, *dst, *src, *width),
        OpKind::Add {
            src1,
            src2: SrcOperand::Reg(src2),
            width: OpWidth::W64,
            ..
        }
        | OpKind::Sub {
            src1,
            src2: SrcOperand::Reg(src2),
            width: OpWidth::W64,
            ..
        } => sum_of_product(scope, kind, *src1, *src2)
            .or_else(|| sum_with_operand(scope, kind, *src1, *src2)),
        _ => None,
    }
}

/// Replace an operation with a known result by the constant.
fn known_value(scope: &Scope<'_>, kind: &OpKind) -> Option<Rewrite> {
    if matches!(
        kind,
        OpKind::Mov {
            src: SrcOperand::Imm(_) | SrcOperand::Imm64(_),
            ..
        }
    ) {
        return None;
    }
    let (dst, width) = scalar_result(kind)?;
    let value = known_result(kind, scope.facts, scope.guest)?.value(width.mask())?;
    Rewrite::one("known-temporary", constant(dst, value, width))
}

/// Write a sum of an instruction to its destination directly, instead of
/// copying it from the virtual register that also served as an address.
fn written_back_sum(scope: &Scope<'_>, dst: VReg, src: VReg, width: OpWidth) -> Option<Rewrite> {
    let definition = temporary_definition(scope, src, width)?;
    let is_sum = matches!(definition.kind, OpKind::Add { .. } | OpKind::Sub { .. });
    if !is_sum
        || updates_flags(definition.kind)
        || scalar_result(definition.kind) != Some((src, width))
        || !scope.guest.tracks(dst)
        || matches!(dst, VReg::Virtual(_))
    {
        return None;
    }
    let can_repeat = definition
        .kind
        .source_vregs()
        .into_iter()
        .all(|source| scope.reusable(source, definition.index));
    let mut sum = definition.kind.clone();
    (can_repeat && set_scalar_result(&mut sum, dst)).then_some(())?;
    Rewrite::one("written-back-sum", sum)
}

/// `src1 ± (left * right)` as a multiply-accumulate operation.
fn sum_of_product(scope: &Scope<'_>, kind: &OpKind, src1: VReg, src2: VReg) -> Option<Rewrite> {
    if !is_numbered(src1) {
        return None;
    }
    let (dst, width) = scalar_result(kind)?;
    let definition = temporary_definition(scope, src2, width)?;
    let (OpKind::MulU {
        dst_hi: None,
        src1: left,
        src2: SrcOperand::Reg(right),
        width: product_width,
        ..
    }
    | OpKind::MulS {
        dst_hi: None,
        src1: left,
        src2: SrcOperand::Reg(right),
        width: product_width,
        ..
    }) = definition.kind
    else {
        return None;
    };
    if *product_width != width {
        return None;
    }
    let left = scope.reuse(*left, definition)?;
    let right = scope.reuse(*right, definition)?;
    let op = if matches!(kind, OpKind::Sub { .. }) {
        OpKind::MulSub {
            dst,
            acc: src1,
            src1: left,
            src2: right,
            width,
        }
    } else {
        OpKind::MulAdd {
            dst,
            acc: src1,
            src1: left,
            src2: right,
            width,
        }
    };
    Rewrite::one("multiply-accumulate", op)
}

/// `src1 ± src2` with the shift or extension that computed `src2` as part of
/// the operand.
fn sum_with_operand(scope: &Scope<'_>, kind: &OpKind, src1: VReg, src2: VReg) -> Option<Rewrite> {
    let (dst, _) = scalar_result(kind)?;
    if !is_numbered(src1) || !(is_numbered(dst) || matches!(dst, VReg::Virtual(_))) {
        return None;
    }
    let definition = temporary_definition(scope, src2, OpWidth::W64)?;
    let (shifted, amount) = match definition.kind {
        OpKind::Shl {
            src,
            amount,
            width: OpWidth::W64,
            ..
        } => {
            let amount = u32::try_from(amount.as_imm()?).ok()?;
            (scope.reuse(*src, definition)?, amount)
        }
        _ => (src2, 0),
    };
    if amount >= OpWidth::W64.bits() {
        return None;
    }
    let operand = extended_operand(scope, shifted, amount).or_else(|| {
        let reg = numbered_source(scope, shifted).filter(|_| amount != 0)?;
        Some(SrcOperand::Shifted {
            reg,
            shift: ShiftOp::Lsl,
            amount: amount as u8,
        })
    })?;
    let mut sum = kind.clone();
    match &mut sum {
        OpKind::Add { src2, .. } | OpKind::Sub { src2, .. } => *src2 = operand,
        _ => return None,
    }
    Rewrite::one("extended-operand", sum)
}

/// `register << amount` as an extended register operand, when a 32-bit
/// extension computed `register`.
fn extended_operand(scope: &Scope<'_>, register: VReg, amount: u32) -> Option<SrcOperand> {
    if amount > MAX_EXTENDED_SHIFT {
        return None;
    }
    let definition = temporary_definition(scope, register, OpWidth::W64)?;
    let (src, extend) = match definition.kind {
        OpKind::ZeroExtend {
            src,
            from_width: OpWidth::W32,
            to_width: OpWidth::W64,
            ..
        } => (*src, ExtendOp::Uxtw),
        OpKind::SignExtend {
            src,
            from_width: OpWidth::W32,
            to_width: OpWidth::W64,
            ..
        } => (*src, ExtendOp::Sxtw),
        _ => return None,
    };
    let reg = scope.reuse(src, definition)?;
    is_numbered(reg).then_some(SrcOperand::Extended {
        reg,
        extend,
        shift: amount as u8,
    })
}

/// `register`, or the general-purpose register that the instruction copied to
/// it.
fn numbered_source(scope: &Scope<'_>, register: VReg) -> Option<VReg> {
    if is_numbered(register) {
        return Some(register);
    }
    let definition = temporary_definition(scope, register, OpWidth::W64)?;
    let OpKind::Mov {
        src: SrcOperand::Reg(src),
        width: OpWidth::W64,
        ..
    } = definition.kind
    else {
        return None;
    };
    scope
        .reuse(*src, definition)
        .filter(|source| is_numbered(*source))
}

/// The operation of the same guest instruction that defined a virtual register.
fn temporary_definition<'a>(
    scope: &Scope<'a>,
    register: VReg,
    width: OpWidth,
) -> Option<Definition<'a>> {
    if !matches!(register, VReg::Virtual(_)) {
        return None;
    }
    let definition = scope.definition(register, width)?;
    (scope.ops.get(definition.index)?.guest_pc == scope.pc).then_some(definition)
}

/// Whether `register` is a general-purpose register other than SP. The
/// encodings with a shifted register have no form for SP.
fn is_numbered(register: VReg) -> bool {
    matches!(register, VReg::Arch(ArchReg::Arm(ArmReg::X(0..=30))))
}
