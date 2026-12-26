//! Identities of addition, subtraction and the logical operations.
//!
//! Results that the known bits determine, such as a conjunction with zero,
//! never get here.

use crate::ir::ops::OpKind;
use crate::ir::types::{OpWidth, SrcOperand, VReg};

use super::build::{
    Binary, Rewrite, Shift, add_constant, as_binary, as_shift, binary, constant, copy, extract,
    logic_constant, negated, shift,
};
use super::facts::{Definition, Scope};
use super::fields::{self, Field};
use super::known_bits::low_mask;
use super::rotate;

/// Destination and width of the operation that a rule rewrites.
#[derive(Clone, Copy)]
pub(super) struct Target {
    pub(super) dst: VReg,
    pub(super) width: OpWidth,
}

/// The definition of an operand as a two-operand operation.
struct BinaryDefinition<'a> {
    definition: Definition<'a>,
    operation: Binary,
    left: VReg,
    right: &'a SrcOperand,
}

impl<'a> Scope<'a> {
    fn binary_definition(&self, register: VReg, width: OpWidth) -> Option<BinaryDefinition<'a>> {
        let definition = self.definition(register, width)?;
        let (operation, left, right, _) = as_binary(definition.kind)?;
        Some(BinaryDefinition {
            definition,
            operation,
            left,
            right,
        })
    }

    /// `(x, constant)` of a definition `x <operation> constant`.
    fn constant_definition(
        &self,
        operation: Binary,
        register: VReg,
        width: OpWidth,
    ) -> Option<(VReg, u64)> {
        let found = self.binary_definition(register, width)?;
        if found.operation != operation {
            return None;
        }
        let value = found.right.as_imm()? as u64 & width.mask();
        Some((self.reuse(found.left, found.definition)?, value))
    }

    /// `x` of a definition `x + constant` or `x - constant`, and the addend.
    fn sum_definition(&self, register: VReg, width: OpWidth) -> Option<(VReg, u64)> {
        let mask = width.mask();
        if let Some((source, value)) = self.constant_definition(Binary::Add, register, width) {
            return Some((source, value));
        }
        if let Some((source, value)) = self.constant_definition(Binary::Sub, register, width) {
            return Some((source, value.wrapping_neg() & mask));
        }
        let definition = self.definition(register, width)?;
        match definition.kind {
            OpKind::Inc { src, .. } => Some((self.reuse(*src, definition)?, 1)),
            OpKind::Dec { src, .. } => Some((self.reuse(*src, definition)?, mask)),
            _ => None,
        }
    }

    /// `x` of a definition `!x`.
    fn not_definition(&self, register: VReg, width: OpWidth) -> Option<VReg> {
        let definition = self.definition(register, width)?;
        let source = match definition.kind {
            OpKind::Not { src, .. } => *src,
            OpKind::Xor { src1, src2, .. }
                if src2.as_imm()? as u64 & width.mask() == width.mask() =>
            {
                *src1
            }
            _ => return None,
        };
        self.reuse(source, definition)
    }

    /// `x` of a definition `-x`.
    fn neg_definition(&self, register: VReg, width: OpWidth) -> Option<VReg> {
        let definition = self.definition(register, width)?;
        let source = match definition.kind {
            OpKind::Neg { src, .. } => *src,
            OpKind::Sub {
                src1,
                src2: SrcOperand::Reg(source),
                ..
            } if self.constant_operand_of(definition, *src1, width) == Some(0) => *source,
            _ => return None,
        };
        self.reuse(source, definition)
    }

    /// Both operands of a definition `x <operation> y` of plain registers, each
    /// `None` when its register changed since.
    fn operands_of(
        &self,
        operation: Binary,
        register: VReg,
        width: OpWidth,
    ) -> Option<(Option<VReg>, Option<VReg>)> {
        let found = self.binary_definition(register, width)?;
        let right = found.right.as_reg()?;
        (found.operation == operation).then(|| {
            (
                self.reuse(found.left, found.definition),
                self.reuse(right, found.definition),
            )
        })
    }
}

fn register_operand(
    rule: &'static str,
    operation: Binary,
    target: Target,
    left: VReg,
    right: VReg,
) -> Option<Rewrite> {
    Rewrite::one(
        rule,
        binary(
            operation,
            target.dst,
            left,
            SrcOperand::Reg(right),
            target.width,
        ),
    )
}

/// Rewrite `dst = left <operation> right`.
pub(super) fn rewrite_binary(
    scope: &Scope<'_>,
    operation: Binary,
    target: Target,
    left: VReg,
    right: &SrcOperand,
) -> Option<Rewrite> {
    let width = target.width;
    if let Some(value) = scope.operand_constant(right, width) {
        return with_constant(scope, operation, target, left, value).or_else(|| {
            // A register operand that holds a cheap constant becomes an
            // immediate, so that the constant's definition can die.
            right.as_reg()?;
            immediate_operand(scope, operation, target, left, value)
        });
    }
    if let Some(value) = scope.constant(left, width) {
        if let Some(rewrite) = constant_on_the_left(scope, operation, target, value, right) {
            return Some(rewrite);
        }
    }
    let right = right.as_reg()?;
    if left == right {
        return match operation {
            Binary::Sub | Binary::Xor | Binary::AndNot => {
                Rewrite::one("same-operands", constant(target.dst, 0, width))
            }
            Binary::And | Binary::Or => {
                Rewrite::one("same-operands", copy(scope, target.dst, left, width))
            }
            Binary::Add => None,
        };
    }
    match operation {
        Binary::Add => add_registers(scope, target, left, right),
        Binary::Sub => sub_registers(scope, target, left, right),
        Binary::And => and_registers(scope, target, left, right),
        Binary::Or => or_registers(scope, target, left, right),
        Binary::Xor => xor_registers(scope, target, left, right),
        Binary::AndNot => and_not_registers(scope, target, left, right),
    }
}

fn immediate_operand(
    scope: &Scope<'_>,
    operation: Binary,
    target: Target,
    left: VReg,
    value: u64,
) -> Option<Rewrite> {
    let Target { dst, width } = target;
    let mask = width.mask();
    let op = match operation {
        Binary::Add => add_constant(scope, dst, left, value, width)?,
        Binary::Sub => add_constant(scope, dst, left, value.wrapping_neg() & mask, width)?,
        Binary::And | Binary::Or | Binary::Xor => {
            logic_constant(scope, operation, dst, left, value, width)?
        }
        Binary::AndNot => logic_constant(scope, Binary::And, dst, left, !value & mask, width)?,
    };
    Rewrite::one("immediate-operand", op)
}

/// `dst = constant <operation> right`.
fn constant_on_the_left(
    scope: &Scope<'_>,
    operation: Binary,
    target: Target,
    value: u64,
    right: &SrcOperand,
) -> Option<Rewrite> {
    let Target { dst, width } = target;
    let all_ones = width.mask();
    let right = right.as_reg();
    match operation {
        Binary::Add | Binary::And | Binary::Or | Binary::Xor => {
            let right = right?;
            with_constant(scope, operation, target, right, value)
                .or_else(|| immediate_operand(scope, operation, target, right, value))
        }
        Binary::Sub if value == 0 => Rewrite::one("zero-minus", negated(dst, right?, width)),
        Binary::Sub if value == all_ones => Rewrite::one(
            "ones-minus",
            OpKind::Not {
                dst,
                src: right?,
                width,
            },
        ),
        Binary::AndNot if value == all_ones => Rewrite::one(
            "ones-and-not",
            OpKind::Not {
                dst,
                src: right?,
                width,
            },
        ),
        _ => None,
    }
}

/// `dst = left <operation> value`.
fn with_constant(
    scope: &Scope<'_>,
    operation: Binary,
    target: Target,
    left: VReg,
    value: u64,
) -> Option<Rewrite> {
    let Target { dst, width } = target;
    let mask = width.mask();
    match operation {
        Binary::Add => add_value(scope, target, left, value),
        Binary::Sub => add_value(scope, target, left, value.wrapping_neg() & mask),
        Binary::And => and_value(scope, target, left, value),
        Binary::AndNot => and_value(scope, target, left, !value & mask),
        Binary::Or => {
            if value & !scope.known(left).ones == 0 {
                return Rewrite::one("identity", copy(scope, dst, left, width));
            }
            let (source, inner) = scope.constant_definition(Binary::Or, left, width)?;
            let op = logic_constant(scope, Binary::Or, dst, source, value | inner, width)?;
            Rewrite::one("or-chain", op)
        }
        Binary::Xor => {
            if value == 0 {
                return Rewrite::one("identity", copy(scope, dst, left, width));
            }
            if value == mask
                && let Some(source) = scope.not_definition(left, width)
            {
                return Rewrite::one("double-not", copy(scope, dst, source, width));
            }
            let (source, inner) = scope.constant_definition(Binary::Xor, left, width)?;
            let op = logic_constant(scope, Binary::Xor, dst, source, value ^ inner, width)?;
            Rewrite::one("xor-chain", op)
        }
    }
}

/// `dst = left + value`.
fn add_value(scope: &Scope<'_>, target: Target, left: VReg, value: u64) -> Option<Rewrite> {
    let Target { dst, width } = target;
    let mask = width.mask();
    if value == 0 {
        return Rewrite::one("identity", copy(scope, dst, left, width));
    }
    if let Some((source, inner)) = scope.sum_definition(left, width) {
        let sum = value.wrapping_add(inner) & mask;
        if let Some(op) = add_constant(scope, dst, source, sum, width) {
            return Rewrite::one("add-chain", op);
        }
    }
    if value == 1
        && let Some(source) = scope.not_definition(left, width)
    {
        return Rewrite::one("not-plus-one", negated(dst, source, width));
    }
    if value == mask
        && let Some(source) = scope.neg_definition(left, width)
    {
        return Rewrite::one(
            "neg-minus-one",
            OpKind::Not {
                dst,
                src: source,
                width,
            },
        );
    }
    None
}

/// `dst = left & value`.
fn and_value(scope: &Scope<'_>, target: Target, left: VReg, value: u64) -> Option<Rewrite> {
    let Target { dst, width } = target;
    let mask = width.mask();
    // Bits that the mask clears are zero already.
    if !value & mask & !scope.known(left).zeros == 0 {
        return Rewrite::one("redundant-mask", copy(scope, dst, left, width));
    }
    if value == low_mask(32) && width == OpWidth::W64 {
        return Rewrite::one(
            "mask-to-extend",
            extract(scope, dst, left, 0, 32, false, width)?,
        );
    }
    let definition = scope.definition(left, width)?;
    if let Some((operation, source, inner, _)) = as_binary(definition.kind)
        && let Some(inner) = inner.as_imm()
    {
        let inner = inner as u64 & mask;
        let combined = match operation {
            Binary::And => value & inner,
            Binary::AndNot => value & !inner,
            // The mask discards the bits that the inner operation changed.
            Binary::Or | Binary::Xor if value & inner == 0 => value,
            _ => return None,
        };
        let source = scope.reuse(source, definition)?;
        let op = logic_constant(scope, Binary::And, dst, source, combined, width)?;
        return Rewrite::one("and-chain", op);
    }
    if value & value.wrapping_add(1) != 0 || !matches!(width, OpWidth::W32 | OpWidth::W64) {
        return None;
    }
    let field = Field {
        lsb: 0,
        bits: value.count_ones(),
        signed: false,
    };
    fields::rewrite_field(scope, target, left, field)
}

fn add_registers(scope: &Scope<'_>, target: Target, left: VReg, right: VReg) -> Option<Rewrite> {
    let Target { dst, width } = target;
    for (sum, other) in [(left, right), (right, left)] {
        // (x - other) + other
        if let Some((Some(source), Some(subtrahend))) = scope.operands_of(Binary::Sub, sum, width)
            && subtrahend == other
        {
            return Rewrite::one("add-of-sub", copy(scope, dst, source, width));
        }
        if let Some(negated) = scope.neg_definition(sum, width) {
            return register_operand("add-of-neg", Binary::Sub, target, other, negated);
        }
    }
    combine_disjoint(scope, Binary::Add, target, left, right)
}

fn sub_registers(scope: &Scope<'_>, target: Target, left: VReg, right: VReg) -> Option<Rewrite> {
    let Target { dst, width } = target;
    // (x + right) - right
    if let Some((first, second)) = scope.operands_of(Binary::Add, left, width) {
        for (addend, source) in [(first, second), (second, first)] {
            if addend == Some(right)
                && let Some(source) = source
            {
                return Rewrite::one("sub-of-add", copy(scope, dst, source, width));
            }
        }
    }
    // left - (left - x)
    if let Some((Some(minuend), Some(source))) = scope.operands_of(Binary::Sub, right, width)
        && minuend == left
    {
        return Rewrite::one("sub-of-sub", copy(scope, dst, source, width));
    }
    // left - (left + x)
    if let Some((first, second)) = scope.operands_of(Binary::Add, right, width) {
        for (addend, source) in [(first, second), (second, first)] {
            if addend == Some(left)
                && let Some(source) = source
            {
                return Rewrite::one("sub-of-sum", negated(dst, source, width));
            }
        }
    }
    let negated = scope.neg_definition(right, width)?;
    register_operand("sub-of-neg", Binary::Add, target, left, negated)
}

fn and_registers(scope: &Scope<'_>, target: Target, left: VReg, right: VReg) -> Option<Rewrite> {
    let Target { dst, width } = target;
    for (composite, other) in [(left, right), (right, left)] {
        if let Some(rewrite) = absorb(scope, target, Binary::And, composite, other) {
            return Some(rewrite);
        }
        if let Some(inverted) = scope.not_definition(composite, width) {
            if inverted == other {
                return Rewrite::one("complement", constant(dst, 0, width));
            }
            return register_operand("and-of-not", Binary::AndNot, target, other, inverted);
        }
    }
    None
}

/// `x & (x | y)`, `x | (x & y)`, and a repeated operand.
fn absorb(
    scope: &Scope<'_>,
    target: Target,
    operation: Binary,
    composite: VReg,
    other: VReg,
) -> Option<Rewrite> {
    let found = scope.binary_definition(composite, target.width)?;
    let right = found.right.as_reg()?;
    let shares_operand = [found.left, right].into_iter().any(|operand| {
        operand == other && scope.facts.unchanged_since(operand, found.definition.index)
    });
    if !shares_operand {
        return None;
    }
    let absorbing = match operation {
        Binary::And => Binary::Or,
        _ => Binary::And,
    };
    let source = if found.operation == operation {
        composite
    } else if found.operation == absorbing {
        other
    } else {
        return None;
    };
    Rewrite::one("absorption", copy(scope, target.dst, source, target.width))
}

fn or_registers(scope: &Scope<'_>, target: Target, left: VReg, right: VReg) -> Option<Rewrite> {
    let Target { dst, width } = target;
    for (composite, other) in [(left, right), (right, left)] {
        if let Some(rewrite) = absorb(scope, target, Binary::Or, composite, other) {
            return Some(rewrite);
        }
        if scope.not_definition(composite, width) == Some(other) {
            return Rewrite::one("complement", constant(dst, width.mask(), width));
        }
    }
    combine_disjoint(scope, Binary::Or, target, left, right)
}

fn xor_registers(scope: &Scope<'_>, target: Target, left: VReg, right: VReg) -> Option<Rewrite> {
    let Target { dst, width } = target;
    for (composite, other) in [(left, right), (right, left)] {
        if let Some((first, second)) = scope.operands_of(Binary::Xor, composite, width) {
            for (repeated, source) in [(first, second), (second, first)] {
                if repeated == Some(other)
                    && let Some(source) = source
                {
                    return Rewrite::one("xor-twice", copy(scope, dst, source, width));
                }
            }
        }
        if scope.not_definition(composite, width) == Some(other) {
            return Rewrite::one("complement", constant(dst, width.mask(), width));
        }
    }
    combine_disjoint(scope, Binary::Xor, target, left, right)
}

fn and_not_registers(
    scope: &Scope<'_>,
    target: Target,
    left: VReg,
    right: VReg,
) -> Option<Rewrite> {
    let Target { dst, width } = target;
    let inverted = scope.not_definition(right, width)?;
    if inverted == left {
        return Rewrite::one("same-operands", copy(scope, dst, left, width));
    }
    register_operand("and-not-of-not", Binary::And, target, left, inverted)
}

/// Rewrites for operands without a common one bit, for which addition,
/// disjunction and exclusive disjunction agree.
fn combine_disjoint(
    scope: &Scope<'_>,
    operation: Binary,
    target: Target,
    left: VReg,
    right: VReg,
) -> Option<Rewrite> {
    let Target { dst, width } = target;
    if let Some(source) = complementary_parts(scope, left, right, width) {
        return Rewrite::one("complementary-masks", copy(scope, dst, source, width));
    }
    if let Some(rewrite) = rotate::rewrite_parts(scope, operation, target, left, right) {
        return Some(rewrite);
    }
    if !matches!(width, OpWidth::W32 | OpWidth::W64) || !scope.guest.has_bitfields() {
        return None;
    }
    insert_field(scope, target, left, right).or_else(|| insert_field(scope, target, right, left))
}

/// `x` for `(x & m) | (x & !m)`.
fn complementary_parts(scope: &Scope<'_>, left: VReg, right: VReg, width: OpWidth) -> Option<VReg> {
    let first = scope.binary_definition(left, width)?;
    let second = scope.binary_definition(right, width)?;
    let complementary = match (first.right, second.right) {
        (SrcOperand::Reg(a), SrcOperand::Reg(b)) => {
            a == b
                && scope.facts.unchanged_since(*a, first.definition.index)
                && scope.facts.unchanged_since(*b, second.definition.index)
                && matches!(
                    (first.operation, second.operation),
                    (Binary::And, Binary::AndNot) | (Binary::AndNot, Binary::And)
                )
        }
        (a, b) => {
            let (a, b) = (a.as_imm()? as u64, b.as_imm()? as u64);
            first.operation == Binary::And
                && second.operation == Binary::And
                && (a ^ b) & width.mask() == width.mask()
        }
    };
    if !complementary || first.left != second.left {
        return None;
    }
    let source = scope.reuse(first.left, first.definition)?;
    scope.reuse(source, second.definition)
}

/// Bit-field insertion: `(background & !field) | (source << lsb)`, where the
/// second operand is zero outside the field.
fn insert_field(
    scope: &Scope<'_>,
    target: Target,
    background: VReg,
    inserted: VReg,
) -> Option<Rewrite> {
    let Target { dst, width } = target;
    let (dst_in, kept) = scope.constant_definition(Binary::And, background, width)?;
    let field = !kept & width.mask();
    if field == 0 || kept == 0 {
        return None;
    }
    let lsb = field.trailing_zeros();
    let bits = field.count_ones();
    if field != low_mask(bits) << lsb || !scope.known(inserted).zeros & width.mask() & !field != 0 {
        return None;
    }
    let src = if lsb == 0 {
        inserted
    } else {
        let definition = scope.definition(inserted, width)?;
        let (operation, source, amount, inner_width) = as_shift(definition.kind)?;
        if operation != Shift::Left
            || scope
                .guest
                .shift_count(amount.as_imm()? as u64, inner_width)?
                != lsb
        {
            return None;
        }
        scope.reuse(source, definition)?
    };
    Rewrite::one(
        "insert-field",
        OpKind::Bfi {
            dst,
            dst_in,
            src,
            lsb: lsb as u8,
            width_bits: bits as u8,
            op_width: width,
        },
    )
}

/// Rewrite `dst = !src`.
pub(super) fn rewrite_not(scope: &Scope<'_>, target: Target, src: VReg) -> Option<Rewrite> {
    let Target { dst, width } = target;
    let mask = width.mask();
    if let Some(source) = scope.not_definition(src, width) {
        return Rewrite::one("double-not", copy(scope, dst, source, width));
    }
    if let Some(source) = scope.neg_definition(src, width) {
        let op = add_constant(scope, dst, source, mask, width)?;
        return Rewrite::one("not-of-neg", op);
    }
    let found = scope.binary_definition(src, width)?;
    if let Some(value) = found.right.as_imm() {
        let value = value as u64 & mask;
        let source = scope.reuse(found.left, found.definition)?;
        return match found.operation {
            // !(x - 1) = -x
            Binary::Add if value == mask => {
                Rewrite::one("not-of-decrement", negated(dst, source, width))
            }
            Binary::Sub if value == 1 => {
                Rewrite::one("not-of-decrement", negated(dst, source, width))
            }
            Binary::Xor => {
                let op = logic_constant(scope, Binary::Xor, dst, source, !value & mask, width)?;
                Rewrite::one("not-of-xor", op)
            }
            _ => None,
        };
    }
    de_morgan(scope, target, &found)
}

/// `!(!a & !b)`, `!(!a | !b)` and `!(!a & !b)` written with an and-not, which
/// need no inversion.
fn de_morgan(scope: &Scope<'_>, target: Target, found: &BinaryDefinition<'_>) -> Option<Rewrite> {
    let width = target.width;
    let right = found.right.as_reg()?;
    // The source of an inversion that `found` read, when it still exists.
    let inverted = |register: VReg| {
        let definition = scope.definition_before(found.definition.index, register, width)?;
        match definition.kind {
            OpKind::Not { src, .. } => scope.reuse(*src, definition),
            _ => None,
        }
    };
    let (operation, first, second) = match found.operation {
        Binary::And => (Binary::Or, inverted(found.left)?, inverted(right)?),
        Binary::Or => (Binary::And, inverted(found.left)?, inverted(right)?),
        Binary::AndNot => (
            Binary::Or,
            inverted(found.left)?,
            scope.reuse(right, found.definition)?,
        ),
        _ => return None,
    };
    register_operand("de-morgan", operation, target, first, second)
}

/// Rewrite `dst = -src`.
pub(super) fn rewrite_neg(scope: &Scope<'_>, target: Target, src: VReg) -> Option<Rewrite> {
    let Target { dst, width } = target;
    if let Some(source) = scope.neg_definition(src, width) {
        return Rewrite::one("double-neg", copy(scope, dst, source, width));
    }
    if let Some(source) = scope.not_definition(src, width) {
        let op = add_constant(scope, dst, source, 1, width)?;
        return Rewrite::one("neg-of-not", op);
    }
    if let Some((Some(minuend), Some(subtrahend))) = scope.operands_of(Binary::Sub, src, width) {
        return register_operand("neg-of-sub", Binary::Sub, target, subtrahend, minuend);
    }
    // The sign bit as 0 or 1 and as 0 or -1 differ only in the shift.
    let definition = scope.definition(src, width)?;
    let (operation, source, amount, inner_width) = as_shift(definition.kind)?;
    let count = scope
        .guest
        .shift_count(amount.as_imm()? as u64, inner_width)?;
    if inner_width != width || count != width.bits() - 1 {
        return None;
    }
    let operation = match operation {
        Shift::Right => Shift::SignedRight,
        Shift::SignedRight => Shift::Right,
        Shift::Left => return None,
    };
    let source = scope.reuse(source, definition)?;
    Rewrite::one("neg-of-sign", shift(operation, dst, source, count, width))
}
