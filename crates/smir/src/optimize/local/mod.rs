//! Algebraic simplification of scalar operations within a block.
//!
//! [`simplify_scalars`] walks each block front to back. It rewrites an
//! operation from the definitions and known bits of its operands into one that
//! computes the same result with less work or from older registers, so that
//! dead-code elimination can remove the intermediate operations.
//!
//! Every rewritten operation keeps its place, its guest PC and its
//! destinations, so the registers have their original values at each point
//! where the interpreter can take over. Two exceptions exist, and both follow
//! the liveness rule of dead-code elimination: a definition that the current
//! operation overwrites, that nothing else reads and that no exit observes is
//! merged into the current operation, and a copy of a register onto itself is
//! dropped.
//!
//! The rules live next to the operations they rewrite: `algebra` for sums and
//! logical operations, `fields` for shifts, extensions and masks, `rotate` for
//! rotates and byte swaps, `multiply` for products and divisions, `select` for
//! selections, reversals and counts, and `temporaries` for Arm operations over
//! virtual registers. `known_bits` and `transfer` hold the value analysis,
//! `facts` the block-local register facts, and `guest` what each guest's
//! lowerers accept.
//!
//! `absorb` is a pass of its own, which merges definitions into their only
//! reader once the rules are done.

mod absorb;
mod algebra;
mod build;
pub(super) mod facts;
mod fields;
pub(super) mod guest;
pub(super) mod known_bits;
mod multiply;
pub(super) mod operands;
mod rotate;
mod select;
mod temporaries;
pub(super) mod transfer;

pub(super) use absorb::absorb_definitions;

use crate::ir::ops::{OpKind, SmirOp};
use crate::ir::types::{Condition, GuestAddr, OpId, OpWidth, SrcOperand, VReg, VirtualId};
use crate::ir::{FunctionAttrs, SmirBlock, SmirFunction};

use self::algebra::Target;
use self::build::{Rewrite, Shift, as_binary, as_shift, constant, copy, shift};
use self::facts::{Facts, Scope};
use self::fields::{Field, rewrite_field};
use self::guest::{Guest, has_plain_operands};
use self::operands::{set_scalar_result, visit_scalar_sources};
use self::temporaries::{is_part_of_instruction, passes_temporary, rewrite_temporary};
use self::transfer::{known_result, scalar_result};
use super::liveness::op_exit_observes_state;
use super::registry::BlockContext;

/// Stands for the result of a definition while a rule set tries to merge the
/// definition into the operation that overwrites it. No operation keeps it.
const MERGED: VReg = VReg::Virtual(VirtualId(u32::MAX));

/// Rewrites of one operation per pass. A longer chain continues in the next
/// round of the pipeline.
const MAX_REWRITES: usize = 6;

/// Simplify the scalar operations of `func`. Returns the number of rewritten
/// operations.
pub fn simplify_scalars(func: &mut SmirFunction) -> usize {
    simplify_scalars_with(func, &mut |_| {})
}

/// [`simplify_scalars`] with a callback that receives the name of each rule
/// that fired.
pub fn simplify_scalars_with(
    func: &mut SmirFunction,
    observe: &mut dyn FnMut(&'static str),
) -> usize {
    let mut pass = Simplifier {
        guest: Guest::of(func),
        attrs: func.attrs,
        observe,
        changes: 0,
    };
    let mut facts = Facts::default();
    for block in &mut func.blocks {
        pass.block(block, &mut facts);
    }
    pass.changes
}

/// [`simplify_scalars`] for one block of a function with the attributes of
/// `context`. A function without an architectural register is left alone,
/// because it does not show which guest's lowerers will read it.
pub(super) fn simplify_scalars_in(
    block: &mut SmirBlock,
    context: &BlockContext<'_>,
    facts: &mut Facts,
) -> usize {
    let guest = context.guest;
    if guest == Guest::Unknown {
        return 0;
    }
    let mut pass = Simplifier {
        guest,
        attrs: *context.attrs,
        observe: &mut |_| {},
        changes: 0,
    };
    pass.block(block, facts);
    pass.changes
}

struct Simplifier<'a> {
    guest: Guest,
    attrs: FunctionAttrs,
    observe: &'a mut dyn FnMut(&'static str),
    changes: usize,
}

/// The accepted form of an operation, and the rules that led to it.
#[derive(Default)]
struct Outcome {
    ops: Vec<OpKind>,
    rules: Vec<&'static str>,
}

impl Simplifier<'_> {
    fn block(&mut self, block: &mut SmirBlock, facts: &mut Facts) {
        facts.clear();
        let mut dropped = Vec::new();
        let mut index = 0;
        while index < block.ops.len() {
            let added = self.operation(block, index, facts, &mut dropped);
            for op in &block.ops[index..=index + added] {
                let exits = op_exit_observes_state(&op.kind, &self.attrs);
                facts.record(op, self.guest, exits);
            }
            index += added + 1;
        }
        if !dropped.is_empty() {
            dropped.sort_unstable();
            let mut position = 0;
            block.ops.retain(|_| {
                position += 1;
                dropped.binary_search(&(position - 1)).is_err()
            });
        }
    }

    /// Rewrite the operation at `index`. Returns the number of operations that
    /// were inserted after it.
    fn operation(
        &mut self,
        block: &mut SmirBlock,
        index: usize,
        facts: &mut Facts,
        dropped: &mut Vec<usize>,
    ) -> usize {
        let op = &block.ops[index];
        if !self.is_candidate(op)
            || self.guest == Guest::Arm && is_part_of_instruction(&block.ops[index..])
        {
            return 0;
        }
        let mut outcome = self.fixpoint(&block.ops[..index], facts, op.guest_pc, &op.kind);
        if outcome.ops.len() <= 1
            && let Some((merged, definition)) = self.merge_definition(block, index, facts, &outcome)
        {
            block.ops[definition].kind = OpKind::Nop;
            block.ops[definition].x86_hint = None;
            dropped.push(definition);
            outcome = merged;
        }
        if outcome.rules.is_empty() {
            return 0;
        }
        self.changes += 1;
        for rule in &outcome.rules {
            (self.observe)(rule);
        }
        if let [kind] = outcome.ops.as_slice()
            && is_self_copy(kind)
        {
            block.ops[index].kind = OpKind::Nop;
            block.ops[index].x86_hint = None;
            dropped.push(index);
            return 0;
        }
        let guest_pc = block.ops[index].guest_pc;
        let added = outcome.ops.len() - 1;
        let mut replacements = outcome.ops.into_iter();
        if let Some(kind) = replacements.next() {
            block.ops[index].kind = kind;
            block.ops[index].x86_hint = None;
        }
        if added != 0 {
            let next_id = block.ops.iter().map(|op| op.id.0).max().unwrap_or(0);
            let inserted = replacements.enumerate().map(|(offset, kind)| {
                let id = OpId(next_id.wrapping_add(offset as u16 + 1));
                SmirOp::new(id, guest_pc, kind)
            });
            let position = index + 1;
            block.ops.splice(position..position, inserted);
        }
        added
    }

    /// Whether the rules may rewrite `op`: a scalar operation that leaves the
    /// flags alone, in a shape that the guest's lowerers do not match as part
    /// of a longer sequence.
    fn is_candidate(&self, op: &SmirOp) -> bool {
        has_plain_operands(op) && !updates_flags(&op.kind) && self.guest.admits(&op.kind)
    }

    /// Apply rules to `kind` until none matches. The result is empty when no
    /// accepted form was found.
    fn fixpoint(&self, before: &[SmirOp], facts: &Facts, pc: GuestAddr, kind: &OpKind) -> Outcome {
        let scope = Scope {
            ops: before,
            facts,
            guest: self.guest,
            pc,
        };
        let mut accepted = Outcome::default();
        let mut rewritten: Option<OpKind> = None;
        let mut rules = Vec::new();
        for _ in 0..MAX_REWRITES {
            let current = rewritten.as_ref().unwrap_or(kind);
            let Some(rewrite) = rewrite(&scope, current) else {
                break;
            };
            rules.push(rewrite.rule);
            let accept = passes_temporary(self.guest, current)
                || rewrite
                    .ops
                    .iter()
                    .all(|kind| self.guest.accepts_result(kind));
            if let [next] = rewrite.ops.as_slice() {
                rewritten = Some(next.clone());
            } else if accept {
                accepted = Outcome {
                    ops: rewrite.ops,
                    rules,
                };
                break;
            } else {
                break;
            }
            if accept {
                accepted = Outcome {
                    ops: rewrite.ops,
                    rules: rules.clone(),
                };
            }
        }
        accepted
    }

    /// Try to merge the operation that defined an operand of the operation at
    /// `index` into it, when that operation overwrites the same register. Its
    /// own source is then the value the register had before.
    ///
    /// Returns the merged form and the index of the definition to drop.
    fn merge_definition(
        &self,
        block: &mut SmirBlock,
        index: usize,
        facts: &mut Facts,
        outcome: &Outcome,
    ) -> Option<(Outcome, usize)> {
        let guest_pc = block.ops[index].guest_pc;
        let current = outcome.ops.first().unwrap_or(&block.ops[index].kind);
        let (dst, width) = scalar_result(current)?;
        if !matches!(width, OpWidth::W32 | OpWidth::W64) || !self.guest.tracks(dst) {
            return None;
        }
        let definition = facts.definition_index(dst)?;
        let op = &block.ops[definition];
        if !facts::updates_in_place(op, dst)
            || !self.is_candidate(op)
            || passes_temporary(self.guest, current)
            || passes_temporary(self.guest, &op.kind)
            || !matches!(
                scalar_result(&op.kind),
                Some((_, OpWidth::W32 | OpWidth::W64))
            )
            || !facts.is_private_since(dst, definition)
        {
            return None;
        }
        let mut merged = current.clone();
        let mut reads = 0;
        visit_scalar_sources(&mut merged, |register| {
            if *register == dst {
                *register = MERGED;
                reads += 1;
            }
        });
        if reads == 0 {
            return None;
        }
        let original = op.kind.clone();
        if !set_scalar_result(&mut block.ops[definition].kind, MERGED) {
            return None;
        }
        let result = facts.withdraw_result(definition, MERGED);
        let attempt = self.fixpoint(&block.ops[..index], facts, guest_pc, &merged);
        let succeeded = result.is_some()
            && !attempt.ops.is_empty()
            && attempt
                .ops
                .iter()
                .all(|kind| !operands::reads_register(kind, MERGED));
        if succeeded {
            facts.forget(MERGED);
            let mut rules = outcome.rules.clone();
            rules.push("merge-definition");
            rules.extend(attempt.rules);
            let ops = attempt.ops;
            return Some((Outcome { ops, rules }, definition));
        }
        block.ops[definition].kind = original;
        match result {
            Some(result) => facts.restore_result(result, MERGED),
            None => facts.forget(MERGED),
        }
        None
    }
}

/// `dst = dst`, which has no effect.
fn is_self_copy(kind: &OpKind) -> bool {
    matches!(
        kind,
        OpKind::Mov {
            dst,
            src: SrcOperand::Reg(src),
            width: OpWidth::W64,
        } if dst == src
    )
}

fn updates_flags(kind: &OpKind) -> bool {
    match kind {
        OpKind::Add { flags, .. }
        | OpKind::Sub { flags, .. }
        | OpKind::Neg { flags, .. }
        | OpKind::Inc { flags, .. }
        | OpKind::Dec { flags, .. }
        | OpKind::And { flags, .. }
        | OpKind::Or { flags, .. }
        | OpKind::Xor { flags, .. }
        | OpKind::AndNot { flags, .. }
        | OpKind::Shl { flags, .. }
        | OpKind::Shr { flags, .. }
        | OpKind::Sar { flags, .. }
        | OpKind::Rol { flags, .. }
        | OpKind::Ror { flags, .. }
        | OpKind::MulU { flags, .. }
        | OpKind::MulS { flags, .. }
        | OpKind::DivU { flags, .. }
        | OpKind::DivS { flags, .. } => flags.updates_any(),
        _ => false,
    }
}

/// Whether materializing `value` is as cheap as an arithmetic operation.
pub(super) fn is_cheap_constant(guest: Guest, value: u64, width: OpWidth) -> bool {
    if guest == Guest::X86 {
        return true;
    }
    // One halfword in a field of zeros or ones takes one move instruction.
    let is_single_halfword = |value: u64| {
        (0..4)
            .filter(|index| (value >> (index * 16)) as u16 != 0)
            .count()
            <= 1
    };
    is_single_halfword(value)
        || is_single_halfword(!value & width.mask())
        || guest::is_bitmask_immediate(value, width)
}

/// Apply the first matching rule to `kind`.
fn rewrite(scope: &Scope<'_>, kind: &OpKind) -> Option<Rewrite> {
    if passes_temporary(scope.guest, kind) {
        return rewrite_temporary(scope, kind);
    }
    if let Some((dst, width)) = scalar_result(kind)
        && !matches!(
            kind,
            OpKind::Mov {
                src: SrcOperand::Imm(_) | SrcOperand::Imm64(_),
                ..
            }
        )
        && let Some(value) =
            known_result(kind, scope.facts, scope.guest).and_then(|known| known.value(width.mask()))
        && is_cheap_constant(scope.guest, value, width)
    {
        return Rewrite::one("constant", constant(dst, value, width));
    }
    let result = if let Some((operation, src1, src2, width)) = as_binary(kind) {
        let (dst, _) = scalar_result(kind)?;
        algebra::rewrite_binary(scope, operation, Target { dst, width }, src1, src2)
    } else if let Some((operation, src, amount, width)) = as_shift(kind) {
        let (dst, _) = scalar_result(kind)?;
        fields::rewrite_shift(scope, operation, Target { dst, width }, src, amount)
    } else {
        rewrite_other(scope, kind)
    };
    result.or_else(|| narrow_operands(scope, kind))
}

fn rewrite_other(scope: &Scope<'_>, kind: &OpKind) -> Option<Rewrite> {
    match kind {
        OpKind::Not { dst, src, width } => {
            let (dst, width) = (*dst, *width);
            algebra::rewrite_not(scope, Target { dst, width }, *src)
        }
        OpKind::Neg {
            dst, src, width, ..
        } => {
            let (dst, width) = (*dst, *width);
            algebra::rewrite_neg(scope, Target { dst, width }, *src)
        }
        OpKind::ZeroExtend {
            dst,
            src,
            from_width,
            to_width,
        } => extension(scope, *dst, *src, from_width.bits(), false, *to_width),
        OpKind::SignExtend {
            dst,
            src,
            from_width,
            to_width,
        } => extension(scope, *dst, *src, from_width.bits(), true, *to_width),
        OpKind::Truncate {
            dst, src, to_width, ..
        } => extension(scope, *dst, *src, to_width.bits(), false, OpWidth::W64),
        OpKind::Mov {
            dst,
            src: SrcOperand::Reg(src),
            width: OpWidth::W32,
        } if scope.known(*src).is_zero_extended(32) => {
            Rewrite::one("widen-copy", copy(scope, *dst, *src, OpWidth::W32))
        }
        OpKind::Bfx {
            dst,
            src,
            lsb,
            width_bits,
            sign_extend,
            op_width,
        } => {
            let target = Target {
                dst: *dst,
                width: *op_width,
            };
            let field = Field {
                lsb: u32::from(*lsb),
                bits: u32::from(*width_bits),
                signed: *sign_extend,
            };
            if !matches!(op_width, OpWidth::W32 | OpWidth::W64) || field.bits == 0 {
                return None;
            }
            if field.lsb != 0 && field.lsb + field.bits == op_width.bits() {
                let operation = if field.signed {
                    Shift::SignedRight
                } else {
                    Shift::Right
                };
                let op = shift(operation, *dst, *src, field.lsb, *op_width);
                return Rewrite::one("field-to-shift", op);
            }
            rewrite_field(scope, target, *src, field)
        }
        OpKind::MulU {
            dst_lo,
            dst_hi: None,
            src1,
            src2,
            width,
            ..
        }
        | OpKind::MulS {
            dst_lo,
            dst_hi: None,
            src1,
            src2,
            width,
            ..
        } if *width != OpWidth::W8 => {
            let target = Target {
                dst: *dst_lo,
                width: *width,
            };
            multiply::rewrite_multiply(scope, target, *src1, src2)
        }
        OpKind::MulAdd {
            dst,
            acc,
            src1,
            src2,
            width,
        } => {
            let (dst, width) = (*dst, *width);
            let target = Target { dst, width };
            multiply::rewrite_multiply_add(scope, target, *acc, *src1, *src2, false)
        }
        OpKind::MulSub {
            dst,
            acc,
            src1,
            src2,
            width,
        } => {
            let (dst, width) = (*dst, *width);
            let target = Target { dst, width };
            multiply::rewrite_multiply_add(scope, target, *acc, *src1, *src2, true)
        }
        OpKind::DivU {
            quot,
            rem,
            src1,
            src2,
            width,
            ..
        } => {
            let (dst, width) = (*quot, *width);
            multiply::rewrite_division(scope, Target { dst, width }, *rem, *src1, src2, false)
        }
        OpKind::DivS {
            quot,
            rem,
            src1,
            src2,
            width,
            ..
        } => {
            let (dst, width) = (*quot, *width);
            multiply::rewrite_division(scope, Target { dst, width }, *rem, *src1, src2, true)
        }
        OpKind::Rol {
            dst,
            src,
            amount,
            width,
            ..
        } => {
            let (dst, width) = (*dst, *width);
            rotate::rewrite_rotate(scope, Target { dst, width }, *src, amount, false)
        }
        OpKind::Ror {
            dst,
            src,
            amount,
            width,
            ..
        } => {
            let (dst, width) = (*dst, *width);
            rotate::rewrite_rotate(scope, Target { dst, width }, *src, amount, true)
        }
        OpKind::Select {
            dst,
            cond,
            src_true,
            src_false,
            width,
        } => {
            let (dst, width) = (*dst, *width);
            select::rewrite_select(scope, Target { dst, width }, *cond, *src_true, *src_false)
        }
        OpKind::CMove {
            dst,
            src,
            cond: Condition::Always,
            width,
        } => Rewrite::one("unconditional-move", copy(scope, *dst, *src, *width)),
        _ => select::rewrite_unary(scope, kind),
    }
}

fn extension(
    scope: &Scope<'_>,
    dst: VReg,
    src: VReg,
    bits: u32,
    signed: bool,
    width: OpWidth,
) -> Option<Rewrite> {
    if !matches!(width, OpWidth::W32 | OpWidth::W64) || bits > width.bits() {
        return None;
    }
    let field = Field {
        lsb: 0,
        bits,
        signed,
    };
    rewrite_field(scope, Target { dst, width }, src, field)
}

/// Bits that determine the result of `kind` in each register operand, when they
/// are the same for all of them. `None` when the upper bits matter too.
fn demanded_bits(scope: &Scope<'_>, kind: &OpKind) -> Option<u32> {
    let bits = match kind {
        OpKind::ZeroExtend { from_width, .. } | OpKind::SignExtend { from_width, .. } => {
            from_width.bits()
        }
        OpKind::Truncate { to_width, .. } => to_width.bits(),
        OpKind::Bfx {
            lsb, width_bits, ..
        } => u32::from(*lsb) + u32::from(*width_bits),
        OpKind::And { src2, width, .. } if src2.is_imm() => {
            let mask = src2.as_imm()? as u64 & width.mask();
            u64::BITS - mask.leading_zeros()
        }
        OpKind::Shl { amount, width, .. } if amount.is_imm() => {
            let count = scope.guest.shift_count(amount.as_imm()? as u64, *width)?;
            width.bits().checked_sub(count)?
        }
        // The condition is compared with zero at its full width.
        OpKind::Select { .. } => return None,
        OpKind::DivU { .. } | OpKind::DivS { .. } => return None,
        _ => {
            let (_, width) = scalar_result(kind)?;
            width.bits()
        }
    };
    (1..=32).contains(&bits).then_some(bits)
}

/// Read each operand from the register that its low bits came from.
fn narrow_operands(scope: &Scope<'_>, kind: &OpKind) -> Option<Rewrite> {
    let bits = demanded_bits(scope, kind)?;
    let mut narrowed = kind.clone();
    let mut changed = false;
    visit_scalar_sources(&mut narrowed, |register| {
        if let Some(source) = scope.low_source(*register, bits) {
            *register = source;
            changed = true;
        }
    });
    changed.then(|| Rewrite {
        rule: "narrow-operand",
        ops: vec![narrowed],
    })
}
