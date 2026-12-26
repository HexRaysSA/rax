//! Conditional selection, bit counting and byte order.

use crate::ir::flags::FlagUpdate;
use crate::ir::ops::OpKind;
use crate::ir::types::{OpWidth, SrcOperand, VReg};

use super::algebra::Target;
use super::build::{Binary, Rewrite, as_binary, binary, copy};
use super::facts::Scope;

/// Rewrite `dst = cond != 0 ? src_true : src_false`.
pub(super) fn rewrite_select(
    scope: &Scope<'_>,
    target: Target,
    cond: VReg,
    src_true: VReg,
    src_false: VReg,
) -> Option<Rewrite> {
    let Target { dst, width } = target;
    let known = scope.known(cond);
    if known.is_nonzero(OpWidth::W64) {
        return Rewrite::one("known-condition", copy(scope, dst, src_true, width));
    }
    if known.value(u64::MAX) == Some(0) {
        return Rewrite::one("known-condition", copy(scope, dst, src_false, width));
    }
    if src_true == src_false {
        return Rewrite::one("equal-arms", copy(scope, dst, src_true, width));
    }
    let values = (
        scope.constant(src_true, width),
        scope.constant(src_false, width),
    );
    let is_boolean = known.is_zero_extended(1);
    if is_boolean && values == (Some(1), Some(0)) {
        return Rewrite::one("boolean-select", copy(scope, dst, cond, width));
    }
    if is_boolean && values == (Some(0), Some(1)) {
        let inverted = binary(Binary::Xor, dst, cond, SrcOperand::Imm(1), width);
        return Rewrite::one("boolean-select", inverted);
    }
    // A condition that was computed from another one.
    let definition = scope.definition(cond, OpWidth::W64)?;
    let (source, swap) = match definition.kind {
        OpKind::ZeroExtend { src, .. } if scope.known(cond).zeros == !1 => (*src, false),
        OpKind::Mov {
            src: SrcOperand::Reg(src),
            width: OpWidth::W64,
            ..
        } => (*src, false),
        _ => {
            let (operation, source, value, _) = as_binary(definition.kind)?;
            let value = value.as_imm()?;
            let was_boolean = scope.facts.unchanged_since(source, definition.index)
                && scope.known(source).is_zero_extended(1);
            if !was_boolean || value != 1 {
                return None;
            }
            match operation {
                Binary::Xor => (source, true),
                Binary::And => (source, false),
                _ => return None,
            }
        }
    };
    let cond = scope.reuse(source, definition)?;
    if !scope.known(cond).is_zero_extended(1) {
        return None;
    }
    let (src_true, src_false) = if swap {
        (src_false, src_true)
    } else {
        (src_true, src_false)
    };
    Rewrite::one(
        "select-condition",
        OpKind::Select {
            dst,
            cond,
            src_true,
            src_false,
            width,
        },
    )
}

/// Rewrite a byte or bit reversal, or a count.
pub(super) fn rewrite_unary(scope: &Scope<'_>, op: &OpKind) -> Option<Rewrite> {
    match op {
        OpKind::Bswap { dst, src, width } => {
            let definition = scope.definition(*src, *width)?;
            let OpKind::Bswap {
                src: source,
                width: inner_width,
                ..
            } = definition.kind
            else {
                return None;
            };
            let source = scope.reuse(*source, definition)?;
            (width == inner_width).then(|| Rewrite {
                rule: "double-reversal",
                ops: vec![copy(scope, *dst, source, *width)],
            })
        }
        OpKind::Rbit { dst, src, width } => {
            let definition = scope.definition(*src, *width)?;
            let OpKind::Rbit {
                src: source,
                width: inner_width,
                ..
            } = definition.kind
            else {
                return None;
            };
            let source = scope.reuse(*source, definition)?;
            (width == inner_width).then(|| Rewrite {
                rule: "double-reversal",
                ops: vec![copy(scope, *dst, source, *width)],
            })
        }
        OpKind::Clz { dst, src, width } => {
            let definition = scope.definition(*src, *width)?;
            let OpKind::Rbit {
                src: source,
                width: inner_width,
                ..
            } = definition.kind
            else {
                return None;
            };
            let source = scope.reuse(*source, definition)?;
            (width == inner_width).then(|| Rewrite {
                rule: "trailing-zeros",
                ops: vec![OpKind::Ctz {
                    dst: *dst,
                    src: source,
                    width: *width,
                }],
            })
        }
        OpKind::Inc {
            dst,
            src,
            width,
            flags: FlagUpdate::None,
        } => increment(scope, *dst, *src, *width, 1),
        OpKind::Dec {
            dst,
            src,
            width,
            flags: FlagUpdate::None,
        } => increment(scope, *dst, *src, *width, width.mask()),
        _ => None,
    }
}

/// `dst = src + value` for an increment or decrement of a known sum.
fn increment(
    scope: &Scope<'_>,
    dst: VReg,
    src: VReg,
    width: OpWidth,
    value: u64,
) -> Option<Rewrite> {
    let operand = SrcOperand::Imm(value as i64);
    super::algebra::rewrite_binary(scope, Binary::Add, Target { dst, width }, src, &operand)
}
