//! Recognition of rotates and byte swaps that are written with shifts, masks
//! and disjunctions.

use crate::ir::flags::FlagUpdate;
use crate::ir::ops::OpKind;
use crate::ir::types::{OpWidth, SrcOperand, VReg};

use super::algebra::Target;
use super::build::{Binary, Rewrite, Shift, as_binary, as_shift, copy};
use super::facts::{Definition, Scope};
use super::guest::Guest;

/// Rewrite `left <operation> right`, where `operation` is an addition, a
/// disjunction or an exclusive disjunction, into a rotate or a byte swap.
pub(super) fn rewrite_parts(
    scope: &Scope<'_>,
    operation: Binary,
    target: Target,
    left: VReg,
    right: VReg,
) -> Option<Rewrite> {
    if !matches!(target.width, OpWidth::W32 | OpWidth::W64) {
        return None;
    }
    byte_permutation(scope, target, left, right)
        .or_else(|| rotate(scope, operation, target, left, right))
        .or_else(|| rotate(scope, operation, target, right, left))
}

fn rotate_right(target: Target, src: VReg, amount: SrcOperand) -> OpKind {
    OpKind::Ror {
        dst: target.dst,
        src,
        amount,
        width: target.width,
        flags: FlagUpdate::None,
    }
}

/// `(x << a) | (x >> b)` with `a + b` equal to the width.
fn rotate(
    scope: &Scope<'_>,
    operation: Binary,
    target: Target,
    high: VReg,
    low: VReg,
) -> Option<Rewrite> {
    let width = target.width;
    let high = scope.definition(high, width)?;
    let low = scope.definition(low, width)?;
    let (Shift::Left, source, left_count, left_width) = as_shift(high.kind)? else {
        return None;
    };
    let (Shift::Right, low_source, right_count, right_width) = as_shift(low.kind)? else {
        return None;
    };
    if source != low_source || left_width != width || right_width != width {
        return None;
    }
    let source = scope.reuse(source, high)?;
    scope.reuse(source, low)?;

    if let (Some(left), Some(right)) = (left_count.as_imm(), right_count.as_imm()) {
        let left = scope.guest.shift_count(left as u64, width)?;
        let right = scope.guest.shift_count(right as u64, width)?;
        if left == 0 || right == 0 || left + right != width.bits() {
            return None;
        }
        let amount = SrcOperand::Imm(i64::from(right));
        return Rewrite::one("rotate", rotate_right(target, source, amount));
    }

    // With a zero count both parts are the source itself. Only a disjunction
    // returns it in this case.
    if operation != Binary::Or {
        return None;
    }
    let left = Count::of(scope, high.index, left_count.as_reg()?, width)?;
    let right = Count::of(scope, low.index, right_count.as_reg()?, width)?;
    if left.base != right.base
        || left.negated == right.negated
        || !scope.guest.accepts_count(left.base)
    {
        return None;
    }
    // The rotate reads the count that the right shift reads without negation.
    if left.negated {
        let amount = SrcOperand::Reg(right.base);
        return Rewrite::one("variable-rotate", rotate_right(target, source, amount));
    }
    Rewrite::one(
        "variable-rotate",
        OpKind::Rol {
            dst: target.dst,
            src: source,
            amount: SrcOperand::Reg(left.base),
            width,
            flags: FlagUpdate::None,
        },
    )
}

/// A shift count that is congruent to `base` or `-base` modulo the width.
struct Count {
    base: VReg,
    negated: bool,
}

impl Count {
    /// The count in `register` that the shift at `reader` read.
    fn of(scope: &Scope<'_>, reader: usize, register: VReg, width: OpWidth) -> Option<Self> {
        /// Operations between the count register and its base.
        const MAX_STEPS: usize = 4;
        let modulus = u64::from(width.bits());
        let masks_count = width == OpWidth::W64 || matches!(scope.guest, Guest::X86 | Guest::Ebpf);
        // Without the guest's mask, a count of the width or more shifts out
        // every bit.
        if !masks_count
            && !(scope.facts.unchanged_since(register, reader)
                && scope.known(register).max() < modulus)
        {
            return None;
        }
        let mut count = Count {
            base: register,
            negated: false,
        };
        let mut reader = reader;
        for _ in 0..MAX_STEPS {
            let Some(definition) = scope.definition_before(reader, count.base, OpWidth::W32) else {
                break;
            };
            let next = match definition.kind {
                OpKind::Neg { src, .. } => {
                    count.negated = !count.negated;
                    *src
                }
                OpKind::Sub {
                    src1,
                    src2: SrcOperand::Reg(source),
                    ..
                } if scope.constant_operand_of(definition, *src1, OpWidth::W32)? % modulus == 0 => {
                    count.negated = !count.negated;
                    *source
                }
                OpKind::And { src1, src2, .. }
                    if src2.as_imm()? as u64 & (modulus - 1) == modulus - 1 =>
                {
                    *src1
                }
                OpKind::Mov {
                    src: SrcOperand::Reg(source),
                    ..
                } => *source,
                _ => break,
            };
            count.base = next;
            reader = definition.index;
        }
        scope.reusable(count.base, reader).then_some(count)
    }
}

/// One byte of a value that is assembled from a register.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Byte {
    Zero,
    Source(VReg, u8),
}

struct ByteWalk<'a, 'b> {
    scope: &'b Scope<'a>,
    /// Definitions that the walk may still visit.
    budget: usize,
    /// Earliest operation that read a source register.
    first_reader: usize,
    /// Results of the definitions already visited, by index.
    visited: Vec<(usize, [Byte; 8])>,
}

impl ByteWalk<'_, '_> {
    fn source(&mut self, register: VReg, reader: usize) -> [Byte; 8] {
        self.first_reader = self.first_reader.min(reader);
        std::array::from_fn(|position| Byte::Source(register, position as u8))
    }

    /// Bytes of `register` as the operation at `reader` read it.
    fn bytes(&mut self, register: VReg, reader: usize) -> Option<[Byte; 8]> {
        let Some(definition) = self.scope.definition_before(reader, register, OpWidth::W32) else {
            return Some(self.source(register, reader));
        };
        let index = definition.index;
        if let Some((_, bytes)) = self.visited.iter().find(|(visited, _)| *visited == index) {
            return Some(*bytes);
        }
        self.budget = self.budget.checked_sub(1)?;
        let Some(bytes) = self.definition_bytes(definition) else {
            return Some(self.source(register, reader));
        };
        self.visited.push((index, bytes));
        Some(bytes)
    }

    fn definition_bytes(&mut self, definition: Definition<'_>) -> Option<[Byte; 8]> {
        let index = definition.index;
        if let Some((operation, left, right, width)) = as_binary(definition.kind) {
            let bytes = match (operation, right) {
                (Binary::Or | Binary::Xor | Binary::Add, SrcOperand::Reg(right)) => {
                    let left = self.bytes(left, index)?;
                    let right = self.bytes(*right, index)?;
                    merge(left, right)?
                }
                (Binary::And, right) => {
                    let mask = right.as_imm()? as u64;
                    let mut bytes = self.bytes(left, index)?;
                    for (position, byte) in bytes.iter_mut().enumerate() {
                        match (mask >> (position * 8)) & 0xff {
                            0 => *byte = Byte::Zero,
                            0xff => {}
                            _ => return None,
                        }
                    }
                    bytes
                }
                _ => return None,
            };
            return Some(truncate(bytes, width));
        }
        if let Some((operation, source, amount, width)) = as_shift(definition.kind) {
            let count = self
                .scope
                .guest
                .shift_count(amount.as_imm()? as u64, width)?;
            if count % 8 != 0 || operation == Shift::SignedRight {
                return None;
            }
            let distance = (count / 8) as usize;
            let bytes = truncate(self.bytes(source, index)?, width);
            let moved = std::array::from_fn(|position| {
                let from = match operation {
                    Shift::Left => position.checked_sub(distance),
                    _ => position.checked_add(distance),
                };
                from.and_then(|from| bytes.get(from))
                    .copied()
                    .unwrap_or(Byte::Zero)
            });
            return Some(truncate(moved, width));
        }
        match definition.kind {
            OpKind::Rol {
                src, amount, width, ..
            }
            | OpKind::Ror {
                src, amount, width, ..
            } => {
                let count = (width.bits() / 8) as usize;
                let amount = amount.as_imm()? as usize % (count * 8);
                if amount % 8 != 0 {
                    return None;
                }
                let right = if matches!(definition.kind, OpKind::Ror { .. }) {
                    amount / 8
                } else {
                    count - amount / 8
                };
                let bytes = self.bytes(*src, index)?;
                let rotated = std::array::from_fn(|position| bytes[(position + right) % count]);
                Some(truncate(rotated, *width))
            }
            OpKind::Mov {
                src: SrcOperand::Reg(source),
                width,
                ..
            } => Some(truncate(self.bytes(*source, index)?, *width)),
            OpKind::ZeroExtend {
                src, from_width, ..
            } => Some(truncate(self.bytes(*src, index)?, *from_width)),
            OpKind::Truncate { src, to_width, .. } => {
                Some(truncate(self.bytes(*src, index)?, *to_width))
            }
            OpKind::Bswap { src, width, .. } => {
                let bytes = truncate(self.bytes(*src, index)?, *width);
                let count = (width.bits() / 8) as usize;
                Some(std::array::from_fn(|position| {
                    if position < count {
                        bytes[count - 1 - position]
                    } else {
                        Byte::Zero
                    }
                }))
            }
            _ => None,
        }
    }
}

fn truncate(mut bytes: [Byte; 8], width: OpWidth) -> [Byte; 8] {
    for byte in bytes.iter_mut().skip((width.bits() / 8) as usize) {
        *byte = Byte::Zero;
    }
    bytes
}

fn merge(left: [Byte; 8], right: [Byte; 8]) -> Option<[Byte; 8]> {
    let mut merged = left;
    for (byte, other) in merged.iter_mut().zip(right) {
        match (*byte, other) {
            (_, Byte::Zero) => {}
            (Byte::Zero, other) => *byte = other,
            _ => return None,
        }
    }
    Some(merged)
}

/// A value assembled from all bytes of one register, in order or reversed.
fn byte_permutation(scope: &Scope<'_>, target: Target, left: VReg, right: VReg) -> Option<Rewrite> {
    /// Definitions of a 64-bit swap: 8 shifts, 6 masks and 6 disjunctions,
    /// and each of the 8 reads of the source.
    const MAX_DEFINITIONS: usize = 32;
    let reader = scope.ops.len();
    // Both operands have to be composed values. This keeps the walk away from
    // ordinary sums and disjunctions of two registers.
    let composed = |register| {
        scope
            .definition(register, OpWidth::W32)
            .is_some_and(|definition| {
                as_shift(definition.kind).is_some_and(|(_, _, amount, _)| {
                    amount.as_imm().is_some_and(|amount| amount % 8 == 0)
                }) || matches!(
                    as_binary(definition.kind),
                    Some((Binary::Or | Binary::Xor | Binary::Add | Binary::And, ..))
                ) || matches!(
                    definition.kind,
                    OpKind::ZeroExtend { .. } | OpKind::Bswap { .. }
                )
            })
    };
    if !composed(left) || !composed(right) {
        return None;
    }
    let mut walk = ByteWalk {
        scope,
        budget: MAX_DEFINITIONS,
        first_reader: reader,
        visited: Vec::new(),
    };
    let left = walk.bytes(left, reader)?;
    let right = walk.bytes(right, reader)?;
    let bytes = truncate(merge(left, right)?, target.width);
    let Byte::Source(source, first) = bytes[0] else {
        return None;
    };
    let count = (target.width.bits() / 8) as usize;
    let matches_order = |position_of: fn(usize, usize) -> usize| {
        bytes[..count]
            .iter()
            .enumerate()
            .all(|(index, byte)| *byte == Byte::Source(source, position_of(index, count) as u8))
    };
    if !scope.reusable(source, walk.first_reader) {
        return None;
    }
    if first == 0 && matches_order(|index, _| index) {
        return Rewrite::one(
            "reassembled-bytes",
            copy(scope, target.dst, source, target.width),
        );
    }
    matches_order(|index, count| count - 1 - index).then(|| Rewrite {
        rule: "byte-swap",
        ops: vec![OpKind::Bswap {
            dst: target.dst,
            src: source,
            width: target.width,
        }],
    })
}

/// Rewrite a rotate by a constant.
pub(super) fn rewrite_rotate(
    scope: &Scope<'_>,
    target: Target,
    src: VReg,
    amount: &SrcOperand,
    right: bool,
) -> Option<Rewrite> {
    let bits = u64::from(target.width.bits());
    let count = scope.operand_constant(amount, OpWidth::W64)? % bits;
    if count == 0 {
        return Rewrite::one("identity", copy(scope, target.dst, src, target.width));
    }
    let definition = scope.definition(src, target.width);
    let inner = definition.and_then(|definition| {
        let (source, amount, width, inner_right) = match definition.kind {
            OpKind::Rol {
                src, amount, width, ..
            } => (*src, amount, *width, false),
            OpKind::Ror {
                src, amount, width, ..
            } => (*src, amount, *width, true),
            _ => return None,
        };
        let inner = amount.as_imm()? as u64 % bits;
        if width != target.width {
            return None;
        }
        let combined = if inner_right == right {
            (count + inner) % bits
        } else {
            (count + bits - inner) % bits
        };
        Some((scope.reuse(source, definition)?, combined))
    });
    let (rule, src, count) = match inner {
        Some((source, 0)) => {
            return Rewrite::one(
                "rotate-chain",
                copy(scope, target.dst, source, target.width),
            );
        }
        Some((source, combined)) => ("rotate-chain", source, combined),
        None => {
            amount.as_reg()?;
            ("immediate-operand", src, count)
        }
    };
    let amount = SrcOperand::Imm(count as i64);
    let op = if right {
        rotate_right(target, src, amount)
    } else {
        OpKind::Rol {
            dst: target.dst,
            src,
            amount,
            width: target.width,
            flags: FlagUpdate::None,
        }
    };
    Rewrite::one(rule, op)
}
