//! Multiplication and division by constants.
//!
//! Division is rewritten for powers of two only. A multiplication by the
//! reciprocal needs temporaries, which the Arm lowerers do not admit, and the
//! RISC-V lowerers keep every intermediate value in memory, so that the longer
//! sequence is slower than the host's division there.

use crate::ir::flags::FlagUpdate;
use crate::ir::ops::OpKind;
use crate::ir::types::{OpWidth, ShiftOp, SrcOperand, VReg};

use super::algebra::Target;
use super::build::{
    Binary, Rewrite, Shift, binary, constant, copy, logic_constant, negated, shift,
};
use super::facts::Scope;

/// `source << count` as a second operand.
fn shifted(source: VReg, count: u32) -> SrcOperand {
    SrcOperand::Shifted {
        reg: source,
        shift: ShiftOp::Lsl,
        amount: count as u8,
    }
}

/// Rewrite the low half of `dst = left * right`.
pub(super) fn rewrite_multiply(
    scope: &Scope<'_>,
    target: Target,
    left: VReg,
    right: &SrcOperand,
) -> Option<Rewrite> {
    let Target { dst, width } = target;
    let (src, value) = if let Some(value) = scope.operand_constant(right, width) {
        (left, value)
    } else {
        (right.as_reg()?, scope.constant(left, width)?)
    };
    if let Some(op) = simple_product(scope, target, src, value) {
        return Rewrite::one("multiply-constant", op);
    }
    if !scope.guest.has_shifted_operands() || !matches!(width, OpWidth::W32 | OpWidth::W64) {
        return None;
    }
    let below = value.wrapping_sub(1);
    if below.is_power_of_two() {
        let count = below.trailing_zeros();
        return Rewrite::one(
            "multiply-shift-add",
            binary(Binary::Add, dst, src, shifted(src, count), width),
        );
    }
    let above = value.wrapping_add(1);
    if above.is_power_of_two() && above & width.mask() != 0 && dst != src {
        let count = above.trailing_zeros();
        return Rewrite::sequence(
            "multiply-shift-sub",
            vec![
                shift(Shift::Left, dst, src, count, width),
                binary(Binary::Sub, dst, dst, SrcOperand::Reg(src), width),
            ],
        );
    }
    None
}

/// `dst = src * value` as one operation other than a multiplication.
fn simple_product(scope: &Scope<'_>, target: Target, src: VReg, value: u64) -> Option<OpKind> {
    let Target { dst, width } = target;
    Some(match value {
        0 => constant(dst, 0, width),
        1 => copy(scope, dst, src, width),
        _ if value == width.mask() => negated(dst, src, width),
        _ if value.is_power_of_two() => shift(Shift::Left, dst, src, value.trailing_zeros(), width),
        _ => return None,
    })
}

/// Rewrite `dst = acc + left * right`, or `acc - left * right` when `subtract`
/// is set.
pub(super) fn rewrite_multiply_add(
    scope: &Scope<'_>,
    target: Target,
    acc: VReg,
    left: VReg,
    right: VReg,
    subtract: bool,
) -> Option<Rewrite> {
    let Target { dst, width } = target;
    let factor = scope
        .constant(right, width)
        .map(|value| (left, value))
        .or_else(|| scope.constant(left, width).map(|value| (right, value)));
    let Some((src, value)) = factor else {
        if subtract || scope.constant(acc, width) != Some(0) {
            return None;
        }
        return Rewrite::one(
            "multiply-add-zero",
            OpKind::MulU {
                dst_lo: dst,
                dst_hi: None,
                src1: left,
                src2: SrcOperand::Reg(right),
                width,
                flags: FlagUpdate::None,
            },
        );
    };
    let (operation, inverse) = if subtract {
        (Binary::Sub, Binary::Add)
    } else {
        (Binary::Add, Binary::Sub)
    };
    let op = match value {
        0 => copy(scope, dst, acc, width),
        1 => binary(operation, dst, acc, SrcOperand::Reg(src), width),
        _ if value == width.mask() => binary(inverse, dst, acc, SrcOperand::Reg(src), width),
        _ if value.is_power_of_two() && scope.guest.has_shifted_operands() => {
            let operand = shifted(src, value.trailing_zeros());
            binary(operation, dst, acc, operand, width)
        }
        _ => return None,
    };
    Rewrite::one("multiply-add-constant", op)
}

/// Rewrite a division that writes only one of its results.
///
/// `quot` is written by every division. A division with a remainder is left
/// alone unless both results have a single-operation form.
pub(super) fn rewrite_division(
    scope: &Scope<'_>,
    quotient: Target,
    remainder: Option<VReg>,
    src: VReg,
    divisor: &SrcOperand,
    signed: bool,
) -> Option<Rewrite> {
    let Target { dst: quot, width } = quotient;
    if !scope.guest.has_simple_division() || !matches!(width, OpWidth::W32 | OpWidth::W64) {
        return None;
    }
    let value = scope.operand_constant(divisor, width)?;
    let negative = signed && value >> (width.bits() - 1) == 1;
    let magnitude = if negative {
        value.wrapping_neg() & width.mask()
    } else {
        value
    };
    if !magnitude.is_power_of_two() {
        return None;
    }
    let count = magnitude.trailing_zeros();
    if signed && count != 0 {
        return signed_quotient(scope, quotient, remainder, src, count, negative);
    }
    let mut ops = Vec::with_capacity(2);
    if let Some(remainder) = remainder {
        if quot == src || remainder == quot {
            return None;
        }
        // The quotient comes first so that the remainder may overwrite the
        // dividend.
        let mask = magnitude - 1;
        ops.push(logic_constant(
            scope,
            Binary::And,
            remainder,
            src,
            mask,
            width,
        )?);
    }
    let quotient = match (count, negative) {
        (0, true) => negated(quot, src, width),
        (0, false) => copy(scope, quot, src, width),
        _ => shift(Shift::Right, quot, src, count, width),
    };
    ops.insert(0, quotient);
    Rewrite::sequence("divide-constant", ops)
}

/// Quotient of a signed division by a power of two. The quotient register
/// holds the intermediate values, so it must not be the dividend.
fn signed_quotient(
    scope: &Scope<'_>,
    quotient: Target,
    remainder: Option<VReg>,
    src: VReg,
    count: u32,
    negative: bool,
) -> Option<Rewrite> {
    let Target { dst: quot, width } = quotient;
    if remainder.is_some() || quot == src || !scope.guest.has_shifted_operands() {
        return None;
    }
    // Round towards zero: add 2^count - 1 to a negative dividend.
    let top = width.bits() - 1;
    let mut ops = vec![
        shift(Shift::SignedRight, quot, src, top, width),
        shift(Shift::Right, quot, quot, width.bits() - count, width),
        binary(Binary::Add, quot, quot, SrcOperand::Reg(src), width),
        shift(Shift::SignedRight, quot, quot, count, width),
    ];
    if negative {
        ops.push(negated(quot, quot, width));
    }
    Rewrite::sequence("divide-constant", ops)
}
