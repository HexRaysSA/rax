//! Removal of flag updates and operations whose results nothing observes.
//!
//! [`eliminate_dead`] is the pass of the pipeline. It walks a block backward
//! with exact live sets, so it also removes a write to an architectural
//! register that a later write in the same block replaces before a read or an
//! exit. The block functions at the end of the module take a live-out set from
//! the caller.

use std::collections::HashSet;
use std::hash::BuildHasher;

use crate::hash::FastHashSet;
use crate::ir::flags::{FlagSet, FlagUpdate};
use crate::ir::ops::OpKind;
use crate::ir::types::VReg;
use crate::ir::{FunctionAttrs, SmirBlock, Terminator};

use super::analysis::effects::{BlockEffects, Effects, flags_read_by};
use super::analysis::registers::{
    self, RegisterTable, contains, holds_plain_value, insert, remove,
};
use super::liveness::{op_exit_observes_state, terminator_reg_uses};

/// Whether `kind` only defines status flags and may go when they are dead.
///
/// These operations have no `FlagUpdate` field to suppress. An instruction
/// with a memory operand has its access in a separate load, so removing the
/// flag-only consumer keeps the access and its fault.
fn only_defines_flags(kind: &OpKind) -> bool {
    matches!(
        kind,
        OpKind::Cmp { .. }
            | OpKind::Cmn { .. }
            | OpKind::Test { .. }
            | OpKind::Bt { .. }
            | OpKind::SetCF { .. }
            | OpKind::CmcCF
    )
}

fn is_general_register(register: VReg) -> bool {
    matches!(register, VReg::Arch(_)) && holds_plain_value(register)
}

/// Removals of one run of [`eliminate_dead`].
#[derive(Clone, Copy, Default)]
pub(super) struct DeadCode {
    pub(super) flags: usize,
    pub(super) ops: usize,
}

impl DeadCode {
    pub(super) fn total(self) -> usize {
        self.flags + self.ops
    }
}

/// Remove the flag updates and operations of `block` that nothing observes.
///
/// `effects` describes the block in the numbers of `table`. `live` holds the
/// registers that are live after the block, including the uses of the
/// terminator; it serves as the working set. `flags` holds the live flags.
/// `architectural` holds every architectural register of the table: an exit
/// inside the block observes all of them.
///
/// `replayed` tells that the function has the bytes of its x86 instructions.
/// The native replay of an instruction recognizes the exact sequence of its
/// operations, which may define a temporary twice. Only a general-purpose
/// register then counts as replaced by a later write.
pub(super) fn eliminate_dead(
    block: &mut SmirBlock,
    effects: BlockEffects<'_>,
    table: &RegisterTable,
    live: &mut [u64],
    mut flags: FlagSet,
    architectural: &[u64],
    replayed: bool,
) -> DeadCode {
    let mut removed = DeadCode::default();
    let mut dead = Vec::new();
    for (index, effect) in effects.ops().iter().enumerate().rev() {
        let kind = &mut block.ops[index].kind;
        let mut read = effect.flags_read;
        let mut must_write = effect.flags_must_write;
        let flags_live = !flags.intersection(effect.flags_written).is_empty();

        if only_defines_flags(kind) {
            if !flags_live {
                dead.push(index);
                removed.flags += 1;
                continue;
            }
        } else {
            let observed = effect.required
                || flags_live
                || effects
                    .destinations(effect)
                    .iter()
                    .any(|&destination| contains(live, destination));
            if !observed {
                dead.push(index);
                removed.ops += 1;
                continue;
            }
            if let Some(update) = kind.flags_written_mut() {
                let written = update.as_set();
                if !written.is_empty() && flags.intersection(written).is_empty() {
                    *update = FlagUpdate::None;
                    removed.flags += 1;
                    read = flags_read_by(kind);
                    must_write = FlagSet::EMPTY;
                }
            }
        }

        flags = flags.difference(must_write).union(read);
        for &destination in effects.destinations(effect) {
            let ends_life = !replayed || is_general_register(table.register(destination));
            if effect.reads_destinations {
                insert(live, destination);
            } else if effect.defines_fully && ends_life {
                remove(live, destination);
            }
        }
        for &source in effects.sources(effect) {
            insert(live, source);
            for name in table.other_names(source) {
                insert(live, name);
            }
        }
        // A read of the flags also observes a write through a register name.
        if !read.is_empty() {
            for &name in table.flag_names() {
                insert(live, name);
            }
        }
        if effect.exit_observes {
            flags = FlagSet::ALL_X86;
            for (word, all) in live.iter_mut().zip(architectural) {
                *word |= all;
            }
        }
    }

    if !dead.is_empty() {
        // `dead` holds descending positions.
        let mut index = 0;
        block.ops.retain(|_| {
            let remove = dead.last() == Some(&index);
            if remove {
                dead.pop();
            }
            index += 1;
            !remove
        });
    }
    removed
}

/// Eliminate dead flag updates.
///
/// This is the most impactful optimization for x86 - removes flag updates that
/// are never read. Uses backward analysis to find live flags.
///
/// Returns the number of flag updates eliminated.
pub fn dead_flag_elimination(block: &mut SmirBlock) -> usize {
    // Bare per-block use: approximate live-out from the terminator only (a
    // CondBranch needs the status flags; any other terminator is assumed to
    // leave no flag live). This is the legacy block-local contract; JIT regions
    // must go through `optimize_function`, which supplies a frontier-aware
    // live-out.
    let live_out = if matches!(block.terminator, Terminator::CondBranch { .. }) {
        FlagSet::NZCV
    } else {
        FlagSet::EMPTY
    };
    dead_flag_elimination_with(block, live_out)
}

/// Eliminate dead flag updates given the flags live on block exit.
///
/// A flag-writing op has its `FlagUpdate` cleared to `None` when none of the
/// flags it writes are live after it — either because a later op in this block
/// overwrites them before any read, or because they are not in `live_out`. An
/// op that only defines flags becomes a no-operation.
/// Returns the number of flag updates eliminated.
pub fn dead_flag_elimination_with(block: &mut SmirBlock, live_out: FlagSet) -> usize {
    let attrs = FunctionAttrs::default();
    let mut live = live_out;
    let mut eliminated = 0;
    for op in block.ops.iter_mut().rev() {
        if only_defines_flags(&op.kind) {
            if live.intersection(op.kind.flags_written()).is_empty() {
                op.kind = OpKind::Nop;
                eliminated += 1;
                continue;
            }
        } else if let Some(flags) = op.kind.flags_written_mut() {
            let written = flags.as_set();
            if !written.is_empty() && live.intersection(written).is_empty() {
                *flags = FlagUpdate::None;
                eliminated += 1;
            }
        }
        live = live
            .difference(op.kind.flags_must_write())
            .union(flags_read_by(&op.kind));
        // A conditional deoptimization observes the complete status image at
        // this exact boundary. A later definition on the enabled continuation
        // must not make any earlier flag definition dead on the exit edge.
        if op_exit_observes_state(&op.kind, &attrs) {
            live = live.union(FlagSet::ALL_X86);
        }
    }
    eliminated
}

/// Eliminate dead code.
///
/// Removes operations whose results are never used and have no side effects.
///
/// Returns the number of operations eliminated.
pub fn dead_code_elimination(block: &mut SmirBlock) -> usize {
    // Bare per-block use: seed only from the terminator (legacy contract). JIT
    // regions must go through `optimize_function`, which supplies a
    // frontier-aware register live-out.
    dead_code_elimination_with(block, &FastHashSet::default())
}

/// Eliminate dead operations given the registers live on block exit.
///
/// An op is kept when any of its destinations is still used downstream (live),
/// or it has memory/side-effects, or it still writes a flag (after
/// [`dead_flag_elimination_with`] has cleared the dead ones). x86
/// partial-register writes are treated as read-modify-write so they keep the
/// prior definition live. Returns the number of operations removed.
pub fn dead_code_elimination_with<S: BuildHasher>(
    block: &mut SmirBlock,
    live_out: &HashSet<VReg, S>,
) -> usize {
    let mut table = RegisterTable::default();
    let mut effects = Effects::default();
    effects.reset(1, block.ops.len());
    effects.collect(0, block, &FunctionAttrs::default(), &mut table);
    let effects = effects.block(0);
    let used = terminator_reg_uses(&block.terminator);
    let numbers: Vec<u32> = live_out
        .iter()
        .chain(&used)
        .filter_map(|&register| table.intern(register))
        .collect();
    let mut live = vec![0; registers::set_words(table.len())];
    for number in numbers {
        insert(&mut live, number);
    }

    let before = block.ops.len();
    let mut keep = vec![true; before];
    for (index, effect) in effects.ops().iter().enumerate().rev() {
        let observed = effect.required
            || !effect.flags_written.is_empty()
            || effects
                .destinations(effect)
                .iter()
                .any(|&destination| contains(&live, destination));
        keep[index] = observed;
        if observed {
            for &source in effects.sources(effect) {
                insert(&mut live, source);
            }
            if effect.reads_destinations {
                for &destination in effects.destinations(effect) {
                    insert(&mut live, destination);
                }
            }
        }
    }
    let mut kept = keep.into_iter();
    block.ops.retain(|_| kept.next().unwrap_or(true));
    before - block.ops.len()
}
