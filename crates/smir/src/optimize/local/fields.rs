//! Shifts, extensions and masks, seen as extractions of a bit field.
//!
//! A right shift, an extension, a truncation and a low mask all take the field
//! of `bits` bits at `lsb` of their source and zero- or sign-extend it. Two of
//! them in a row take a field of the first source again. Results that the known
//! bits determine, such as a field that was shifted out, never get here.

use crate::ir::ops::OpKind;
use crate::ir::types::{OpWidth, SrcOperand, VReg};

use super::algebra::Target;
use super::build::{
    Binary, Rewrite, Shift, as_binary, as_shift, binary, copy, extract, logic_constant, negated,
    shift,
};
use super::facts::Scope;
use super::guest::{Guest, signed_at};
use super::known_bits::low_mask;
use super::transfer::known_result;

/// The field of `bits` bits at `lsb`, zero- or sign-extended.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Field {
    pub(super) lsb: u32,
    pub(super) bits: u32,
    pub(super) signed: bool,
}

impl Field {
    /// The field of the original source that equals the field `outer` of the
    /// value that `self` extracts. `None` when there is none, or when the
    /// result is zero.
    fn then(self, outer: Field) -> Option<Field> {
        if outer.lsb + outer.bits <= self.bits {
            return Some(Field {
                lsb: self.lsb + outer.lsb,
                ..outer
            });
        }
        // The outer field reaches into the extension of the inner one.
        if !self.signed {
            return (outer.lsb < self.bits).then(|| Field {
                lsb: self.lsb + outer.lsb,
                bits: self.bits - outer.lsb,
                signed: false,
            });
        }
        // Copies of the sign bit remain copies only under a sign extension, or
        // when the outer field is one of them.
        let lsb = outer.lsb.min(self.bits - 1);
        if !outer.signed && !(outer.bits == 1 && outer.lsb >= self.bits) {
            return None;
        }
        Some(Field {
            lsb: self.lsb + lsb,
            bits: self.bits - lsb,
            signed: outer.signed,
        })
    }
}

/// The field that `kind` extracts, and the source register.
fn field_of(kind: &OpKind, guest: Guest) -> Option<(VReg, Field)> {
    let whole = |src: &VReg, bits, signed| {
        (
            *src,
            Field {
                lsb: 0,
                bits,
                signed,
            },
        )
    };
    Some(match kind {
        OpKind::ZeroExtend {
            src, from_width, ..
        } => whole(src, from_width.bits(), false),
        OpKind::SignExtend {
            src, from_width, ..
        } => whole(src, from_width.bits(), true),
        OpKind::Truncate { src, to_width, .. } => whole(src, to_width.bits(), false),
        OpKind::Mov {
            src: SrcOperand::Reg(src),
            width: OpWidth::W32,
            ..
        } => whole(src, 32, false),
        OpKind::And {
            src1, src2, width, ..
        } => {
            let mask = src2.as_imm()? as u64 & width.mask();
            if mask == 0 || mask & mask.wrapping_add(1) != 0 {
                return None;
            }
            whole(src1, mask.count_ones(), false)
        }
        OpKind::Bfx {
            src,
            lsb,
            width_bits,
            sign_extend,
            ..
        } => (
            *src,
            Field {
                lsb: u32::from(*lsb),
                bits: u32::from(*width_bits),
                signed: *sign_extend,
            },
        ),
        _ => {
            let (operation, src, amount, width) = as_shift(kind)?;
            let count = guest.shift_count(amount.as_imm()? as u64, width)?;
            if operation == Shift::Left || count >= width.bits() {
                return None;
            }
            (
                src,
                Field {
                    lsb: count,
                    bits: width.bits() - count,
                    signed: operation == Shift::SignedRight,
                },
            )
        }
    })
}

/// Rewrite `dst` = `field` of `src`, extended to the target width.
pub(super) fn rewrite_field(
    scope: &Scope<'_>,
    target: Target,
    src: VReg,
    field: Field,
) -> Option<Rewrite> {
    let Target { dst, width } = target;
    if field.bits == 0 || field.lsb + field.bits > 64 {
        return None;
    }
    let known = scope.known(src);
    if field.lsb == 0 && field.bits < width.bits() {
        let extended = if field.signed {
            known.is_sign_extended(field.bits)
        } else {
            low_mask(field.bits) | known.zeros | !width.mask() == u64::MAX
        };
        // A copy would keep the operation that computes a temporary.
        if (!extended || matches!(src, VReg::Virtual(_)))
            && let Some(op) = widened_operation(scope, target, src, field)
        {
            return Rewrite::one("widened-operation", op);
        }
        if extended {
            return Rewrite::one("redundant-extension", copy(scope, dst, src, width));
        }
    }
    // The outer field has to lie inside the result of the inner operation.
    let needed = if field.lsb + field.bits <= 32 {
        OpWidth::W32
    } else {
        OpWidth::W64
    };
    let definition = scope.definition(src, needed)?;
    if let Some((Shift::Left, source, amount, inner_width)) = as_shift(definition.kind) {
        let count = scope
            .guest
            .shift_count(amount.as_imm()? as u64, inner_width)?;
        let source = scope.reuse(source, definition)?;
        let lsb = field.lsb.checked_sub(count)?;
        let op = emit(scope, target, source, Field { lsb, ..field })?;
        return Rewrite::one("shift-pair", op);
    }
    let (source, inner) = field_of(definition.kind, scope.guest)?;
    let field = inner.then(field)?;
    let source = scope.reuse(source, definition)?;
    Rewrite::one("field-of-field", emit(scope, target, source, field)?)
}

/// The 32-bit operation that defined `src`, at 64 bits, in place of its sign
/// extension. This needs known bits that rule out a signed overflow: the wide
/// result then is the sign extension of the narrow one.
///
/// RISC-V instructions such as `ADDIW` on a loaded byte are two operations with
/// this result.
fn widened_operation(scope: &Scope<'_>, target: Target, src: VReg, field: Field) -> Option<OpKind> {
    let narrow = OpWidth::W32;
    if !field.signed || field.bits != narrow.bits() || target.width != OpWidth::W64 {
        return None;
    }
    let Target { dst, width } = target;
    let definition = scope.definition(src, narrow)?;
    let reuse = |register| scope.reuse(register, definition);
    let op = match definition.kind {
        OpKind::Neg {
            src: source,
            width: OpWidth::W32,
            ..
        } => negated(dst, reuse(*source)?, width),
        kind => {
            if let Some((operation, left, right, OpWidth::W32)) = as_binary(kind) {
                let right = match right {
                    SrcOperand::Reg(right) => SrcOperand::Reg(reuse(*right)?),
                    _ => SrcOperand::Imm(signed_at(right.as_imm()? as u64, narrow)),
                };
                binary(operation, dst, reuse(left)?, right, width)
            } else {
                let (Shift::Left, source, amount, OpWidth::W32) = as_shift(kind)? else {
                    return None;
                };
                let count = scope.guest.shift_count(amount.as_imm()? as u64, narrow)?;
                if count >= narrow.bits() {
                    return None;
                }
                shift(Shift::Left, dst, reuse(source)?, count, width)
            }
        }
    };
    known_result(&op, scope.facts, scope.guest)?
        .is_sign_extended(narrow.bits())
        .then_some(op)
}

/// `dst` = `field` of `src`, in the narrowest width that contains the field.
fn emit(scope: &Scope<'_>, target: Target, src: VReg, field: Field) -> Option<OpKind> {
    let Field { lsb, bits, signed } = field;
    let width = if signed || lsb + bits <= 32 {
        target.width
    } else {
        OpWidth::W64
    };
    extract(scope, target.dst, src, lsb, bits, signed, width)
}

/// Rewrite `dst = src <operation> amount`.
pub(super) fn rewrite_shift(
    scope: &Scope<'_>,
    operation: Shift,
    target: Target,
    src: VReg,
    amount: &SrcOperand,
) -> Option<Rewrite> {
    let Target { dst, width } = target;
    let bits = width.bits();
    // Every guest takes the count from the low byte of the operand.
    let count = scope.operand_constant(amount, OpWidth::W8)?;
    let count = scope.guest.shift_count(count, width)?;
    if count == 0 {
        return Rewrite::one("identity", copy(scope, dst, src, width));
    }
    if count >= bits && operation != Shift::SignedRight {
        return None;
    }
    if count >= bits || amount.as_reg().is_some() {
        let count = count.min(bits - 1);
        return Rewrite::one(
            "immediate-operand",
            shift(operation, dst, src, count, width),
        );
    }
    if operation != Shift::Left {
        if !matches!(width, OpWidth::W32 | OpWidth::W64) {
            return None;
        }
        let field = Field {
            lsb: count,
            bits: bits - count,
            signed: operation == Shift::SignedRight,
        };
        return rewrite_field(scope, target, src, field);
    }
    let definition = scope.definition(src, width)?;
    let (inner, source, inner_amount, inner_width) = as_shift(definition.kind)?;
    let inner_count = scope
        .guest
        .shift_count(inner_amount.as_imm()? as u64, inner_width)?;
    let source = scope.reuse(source, definition)?;
    if inner == Shift::Left {
        let total = count + inner_count;
        if total >= bits {
            return None;
        }
        let op = shift(Shift::Left, dst, source, total, width);
        return Rewrite::one("shift-chain", op);
    }
    // Shifting right and back left clears the low bits.
    if inner_count != count || inner_width != width {
        return None;
    }
    let mask = !low_mask(count) & width.mask();
    let op = logic_constant(scope, Binary::And, dst, source, mask, width)?;
    Rewrite::one("clear-low-bits", op)
}

impl Scope<'_> {
    /// A register with the same low `bits` bits as `register`, closer to the
    /// value's origin.
    pub(super) fn low_source(&self, register: VReg, bits: u32) -> Option<VReg> {
        let needed = if bits <= 32 {
            OpWidth::W32
        } else {
            OpWidth::W64
        };
        let definition = self.definition(register, needed)?;
        let source = if let Some((operation, source, value, _)) = as_binary(definition.kind) {
            let value = value.as_imm()? as u64 & low_mask(bits);
            let unchanged = match operation {
                Binary::And => value == low_mask(bits),
                Binary::Add | Binary::Sub | Binary::Or | Binary::Xor | Binary::AndNot => value == 0,
            };
            unchanged.then_some(source)?
        } else {
            let (source, field) = field_of(definition.kind, self.guest)?;
            (field.lsb == 0 && field.bits >= bits).then_some(source)?
        };
        if source == register {
            return None;
        }
        self.reuse(source, definition)
    }
}
