//! Conditions of guests without status flags.
//!
//! Their lifters emit a comparison and one or more readers for each
//! instruction that depends on a condition. A truth value that one instruction
//! computes and the next one compares with zero comes from an older
//! comparison. The rules repeat that comparison in front of the reader, so that
//! the reader no longer waits for the truth value, and dead-code elimination
//! can remove the older pair when nothing else reads it.

use crate::ir::ops::{OpKind, SmirOp};
use crate::ir::types::{Condition, OpWidth, SrcOperand, VReg};
use crate::ir::{FunctionAttrs, SmirBlock, SmirFunction};
use crate::optimize::liveness::op_exit_observes_state;
use crate::optimize::local::facts::{Facts, Scope};
use crate::optimize::local::guest::{Guest, has_plain_operands};
use crate::optimize::local::transfer::scalar_result;

use super::{next_id, replace, zero_test};

/// Let the conditions of `function` read the comparison that their operand came
/// from. Returns the number of changes.
///
/// Only functions that never pass flags from one guest instruction to another
/// qualify. The flags after an instruction are then unused, whatever the
/// comparison in it was.
pub(in crate::optimize) fn forward_conditions(function: &mut SmirFunction) -> usize {
    let guest = Guest::of(function);
    if guest.has_status_flags() || !function.blocks.iter().all(keeps_flags_in_instructions) {
        return 0;
    }
    let attrs = function.attrs;
    function
        .blocks
        .iter_mut()
        .map(|block| forward_in(block, guest, &attrs))
        .sum()
}

/// Whether every operation of `block` that reads flags finds them written by
/// its own guest instruction.
fn keeps_flags_in_instructions(block: &SmirBlock) -> bool {
    let mut writer = None;
    block.ops.iter().all(|op| {
        let is_local = op.kind.flags_read().is_empty() || writer == Some(op.guest_pc);
        if !op.kind.flags_written().is_empty() {
            writer = Some(op.guest_pc);
        }
        is_local
    })
}

/// Whether a rule may change the operation at `index`, judged without the
/// register facts: the last scalar operation that wrote the tested register has
/// a form that a rule looks through.
fn is_candidate(ops: &[SmirOp], index: usize) -> bool {
    let kind = &ops[index].kind;
    let register = match kind {
        OpKind::Cmp { .. } => {
            let is_read = ops[readers(ops, index)]
                .iter()
                .any(|op| !op.kind.flags_read().is_empty());
            if !is_read {
                return true;
            }
            zero_test(kind).map(|(register, ..)| register)
        }
        OpKind::Xor {
            dst, src1, src2, ..
        } if dst == src1 && src2.as_imm() == Some(1) => Some(*dst),
        _ => None,
    };
    let Some(register) = register else {
        return false;
    };
    let definition = ops[..index]
        .iter()
        .rev()
        .find(|op| scalar_result(&op.kind).is_some_and(|(dst, _)| dst == register));
    definition.is_some_and(|op| {
        matches!(
            op.kind,
            OpKind::SetCC { .. }
                | OpKind::TestCondition { .. }
                | OpKind::Sub { .. }
                | OpKind::Xor { .. }
                | OpKind::Add { .. }
        )
    })
}

fn forward_in(block: &mut SmirBlock, guest: Guest, attrs: &FunctionAttrs) -> usize {
    // The facts cost far more than this look at the block, and few blocks have
    // anything to change.
    if !(0..block.ops.len()).any(|index| is_candidate(&block.ops, index)) {
        return 0;
    }
    let mut facts = Facts::default();
    // The comparison whose flags each operation finds.
    let mut comparisons: Vec<Option<usize>> = Vec::with_capacity(block.ops.len());
    let mut comparison = None;
    let mut changes = 0;
    let mut index = 0;
    while index < block.ops.len() {
        let change = Rule {
            ops: &block.ops,
            index,
            comparisons: &comparisons,
            scope: Scope {
                ops: &block.ops[..index],
                facts: &facts,
                guest,
                pc: block.ops[index].guest_pc,
            },
        }
        .find();
        changes += usize::from(change.is_some());
        match change {
            Some(Change::Remove) => replace(&mut block.ops, index, OpKind::Nop),
            Some(Change::Compare {
                comparison,
                condition,
            }) => {
                let readers = readers(&block.ops, index);
                replace(&mut block.ops, index, comparison);
                if let Some(condition) = condition {
                    for op in &mut block.ops[readers] {
                        redirect(&mut op.kind, condition);
                    }
                }
            }
            Some(Change::Invert { comparison, set }) => {
                let id = next_id(block);
                let guest_pc = block.ops[index].guest_pc;
                replace(&mut block.ops, index, comparison);
                block.ops.insert(index + 1, SmirOp::new(id, guest_pc, set));
            }
            None => {}
        }
        let op = &block.ops[index];
        comparisons.push(comparison);
        if !op.kind.flags_written().is_empty() {
            comparison = matches!(op.kind, OpKind::Cmp { .. }).then_some(index);
        }
        facts.record(op, guest, op_exit_observes_state(&op.kind, attrs));
        index += 1;
    }
    changes
}

enum Change {
    /// Nothing reads the flags.
    Remove,
    /// Replace the comparison. `condition` is what the readers test when they
    /// tested the old comparison for a value other than zero.
    Compare {
        comparison: OpKind,
        condition: Option<Condition>,
    },
    /// Replace the negation of a truth value by a comparison and `set`.
    Invert { comparison: OpKind, set: OpKind },
}

/// Operations after the comparison at `index` that can read its flags.
fn readers(ops: &[SmirOp], index: usize) -> std::ops::Range<usize> {
    let end = ops[index + 1..]
        .iter()
        .position(|op| !op.kind.flags_written().is_empty())
        .map_or(ops.len(), |offset| index + 1 + offset);
    index + 1..end
}

/// Condition that `kind` turns into a truth value.
fn tested_condition(kind: &OpKind) -> Option<Condition> {
    match kind {
        OpKind::SetCC { cond, .. } | OpKind::TestCondition { cond, .. } => Some(*cond),
        _ => None,
    }
}

/// Test `condition` where `kind` tested for a value other than zero, and its
/// opposite where `kind` tested for zero.
fn redirect(kind: &mut OpKind, condition: Condition) {
    if let OpKind::SetCC { cond, .. } | OpKind::TestCondition { cond, .. } = kind {
        *cond = if *cond == Condition::Ne {
            condition
        } else {
            condition.invert()
        };
    }
}

/// One operation and what came before it.
struct Rule<'a> {
    ops: &'a [SmirOp],
    index: usize,
    comparisons: &'a [Option<usize>],
    scope: Scope<'a>,
}

impl Rule<'_> {
    fn find(&self) -> Option<Change> {
        let op = &self.ops[self.index];
        if !has_plain_operands(op) {
            return None;
        }
        if let OpKind::Cmp { .. } = op.kind {
            let mut conditions = Vec::new();
            for op in &self.ops[readers(self.ops, self.index)] {
                match tested_condition(&op.kind) {
                    Some(condition) => conditions.push(condition),
                    None if op.kind.flags_read().is_empty() => {}
                    None => return None,
                }
            }
            if conditions.is_empty() {
                return Some(Change::Remove);
            }
            let tests_zero = conditions
                .iter()
                .all(|condition| matches!(condition, Condition::Eq | Condition::Ne));
            let (register, width, _) = zero_test(&op.kind)?;
            return tests_zero.then(|| self.compare(register, width)).flatten();
        }
        self.invert()
    }

    /// The comparison that decided the truth value in `register`, with the
    /// condition that made it true and the position of the truth value.
    fn source(&self, register: VReg) -> Option<(OpKind, Condition, usize)> {
        if !self.scope.known(register).is_zero_extended(1) {
            return None;
        }
        let definition = self.scope.definition(register, OpWidth::W8)?;
        let condition = tested_condition(definition.kind)
            .filter(|condition| *condition != Condition::Always)?;
        let comparison = self.comparisons[definition.index]?;
        let kind = &self.ops[comparison].kind;
        let OpKind::Cmp { src1, src2, .. } = kind else {
            return None;
        };
        let is_unchanged = |register: VReg| self.scope.reusable(register, comparison);
        let operand = match src2 {
            SrcOperand::Reg(register) => is_unchanged(*register),
            SrcOperand::Imm(_) | SrcOperand::Imm64(_) => true,
            SrcOperand::Shifted { .. } | SrcOperand::Extended { .. } => false,
        };
        (operand && is_unchanged(*src1) && has_plain_operands(&self.ops[comparison]))
            .then(|| (kind.clone(), condition, definition.index))
    }

    /// Replace a comparison of `register` with zero for equality.
    fn compare(&self, register: VReg, width: OpWidth) -> Option<Change> {
        if let Some((comparison, condition, _)) = self.source(register) {
            return Some(Change::Compare {
                comparison,
                condition: Some(condition),
            });
        }
        // A difference is zero when its operands are equal.
        let definition = self.scope.definition(register, width)?;
        let (src1, src2, defined_width) = match definition.kind {
            OpKind::Sub {
                src1, src2, width, ..
            }
            | OpKind::Xor {
                src1, src2, width, ..
            } => (*src1, src2.clone(), *width),
            OpKind::Add {
                src1, src2, width, ..
            } => {
                let opposite = src2.as_imm()?.checked_neg()?;
                (*src1, SrcOperand::Imm(opposite), *width)
            }
            _ => return None,
        };
        let is_cheap = match &src2 {
            SrcOperand::Reg(register) => self.scope.reuse(*register, definition).is_some(),
            SrcOperand::Imm(value) => self.scope.guest.is_cheap_addend(*value),
            _ => false,
        };
        if defined_width != width
            || !is_cheap
            || matches!(src1, VReg::Imm(_))
            || !self.scope.reusable(src1, definition.index)
        {
            return None;
        }
        Some(Change::Compare {
            comparison: OpKind::Cmp { src1, src2, width },
            condition: None,
        })
    }

    /// Replace the negation of a truth value that nothing else reads.
    fn invert(&self) -> Option<Change> {
        let OpKind::Xor {
            dst, src1, width, ..
        } = &self.ops[self.index].kind
        else {
            return None;
        };
        let (dst, width) = (*dst, *width);
        let is_negation = matches!(
            &self.ops[self.index].kind,
            OpKind::Xor { src2, .. } if src2.as_imm() == Some(1)
        );
        if !is_negation || dst != *src1 || !matches!(width, OpWidth::W32 | OpWidth::W64) {
            return None;
        }
        let (comparison, condition, set) = self.source(dst)?;
        if !self.scope.facts.is_private_since(dst, set) {
            return None;
        }
        Some(Change::Invert {
            comparison,
            set: OpKind::SetCC {
                dst,
                cond: condition.invert(),
                width,
            },
        })
    }
}
