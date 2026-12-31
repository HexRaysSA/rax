//! Which loops of the regions of AArch64 guests get a second copy, and what both
//! hosts have to know about the blocks of the copies.

use std::collections::HashMap;

use crate::abi::aarch64::A64FallbackBlock;
use crate::ir::ops::OpKind;
use crate::ir::types::{BlockId, SrcOperand, VReg};
use crate::ir::{SmirBlock, Terminator};
use crate::lower::aarch64::A64LinkedRegion;
use crate::optimize::page_loops::{PageLoops, Role};

/// The maps of a lowerer that name the blocks of a region.
#[derive(Default)]
pub(in crate::lower) struct BlockMaps {
    pub instruction_counts: HashMap<BlockId, u64>,
    pub exit_edges: HashMap<(BlockId, BlockId), u64>,
    pub branch_types: HashMap<BlockId, u8>,
    pub fallback_blocks: HashMap<BlockId, A64FallbackBlock>,
}

impl BlockMaps {
    /// The same for the function with copies.
    pub fn for_copies(&self, pages: &PageLoops) -> Self {
        let mut instruction_counts = self.instruction_counts.clone();
        pages.copy_values(&mut instruction_counts);
        let mut branch_types = self.branch_types.clone();
        pages.copy_values(&mut branch_types);
        let mut fallback_blocks = self.fallback_blocks.clone();
        for callout in fallback_blocks.values_mut() {
            callout.next_target = pages.entry_of(callout.next_target);
            if let Some((_, target)) = &mut callout.alt_target {
                *target = pages.entry_of(*target);
            }
        }
        Self {
            instruction_counts,
            exit_edges: pages.map_edges(&self.exit_edges),
            branch_types,
            fallback_blocks,
        }
    }

    /// Whether `block`, which has operations, can be a part of a loop with two
    /// copies.
    pub fn can_copy(&self, block: &SmirBlock, region: &A64LinkedRegion) -> bool {
        !region.returning_exits.contains(&block.id)
            && !region.request_checks.contains(&block.id)
            && self.instruction_counts.contains_key(&block.id)
            && matches!(
                block.terminator,
                Terminator::Branch { .. } | Terminator::CondBranch { .. }
            )
            && !jumps_back_by_register(block)
            && !calls_back(block, region)
    }

    /// Whether every edge at the end of an iteration looks at the budget, so that
    /// it can count the iteration. These are the maps for the copies.
    pub fn count_iterations(&self, pages: &PageLoops) -> bool {
        pages.func.blocks.iter().all(|block| {
            pages.role(block.id).is_some()
                || successors(&block.terminator).all(|next| {
                    !matches!(pages.role(next), Some(Role::Step(_) | Role::Wait(_)))
                        || self.exit_edges.contains_key(&(block.id, next))
                })
        })
    }
}

/// Bytes of an access that has an inline form.
pub(in crate::lower) fn inline_bytes(kind: &OpKind) -> Option<u32> {
    let (bytes, elements, is_inline) = match kind {
        OpKind::Load { width, .. } | OpKind::Store { width, .. } => {
            (width.bytes(), 1, matches!(width.bytes(), 1 | 2 | 4 | 8))
        }
        OpKind::LoadPair { width, .. } | OpKind::StorePair { width, .. } => {
            (width.bytes(), 2, matches!(width.bytes(), 4 | 8 | 16))
        }
        OpKind::VLoad { width, .. } | OpKind::VStore { width, .. } => {
            (width.bytes(), 1, matches!(width.bytes(), 8 | 16))
        }
        OpKind::ArmHostAccess(access) => (access.bytes()?, 1, access.is_ordinary()),
        _ => return None,
    };
    is_inline.then_some(elements * bytes)
}

/// Whether `block` ends with a jump to an address in a register that was behind
/// the block before. A loop with such a jump, like the one of an interpreter that
/// runs the same operation again, rarely has many iterations.
fn jumps_back_by_register(block: &SmirBlock) -> bool {
    let Terminator::CondBranch {
        cond: cond @ VReg::Virtual(_),
        false_target,
        ..
    } = block.terminator
    else {
        return false;
    };
    let compared = match block.ops.last().map(|op| &op.kind) {
        Some(&OpKind::Xor {
            dst,
            src2: SrcOperand::Imm64(_),
            ..
        }) => dst == cond,
        _ => false,
    };
    compared && false_target.0 <= block.id.0
}

/// Whether `block` calls a function in front of it that returns to several places
/// in the region. If this closes a loop, the function calls itself.
fn calls_back(block: &SmirBlock, region: &A64LinkedRegion) -> bool {
    region.calls.contains_key(&block.id)
        && successors(&block.terminator).any(|next| next.0 <= block.id.0)
}

/// The successors of a block that can end an iteration.
fn successors(terminator: &Terminator) -> impl Iterator<Item = BlockId> {
    let [first, second] = match *terminator {
        Terminator::Branch { target } => [Some(target), None],
        Terminator::CondBranch {
            true_target,
            false_target,
            ..
        } => [Some(true_target), Some(false_target)],
        _ => [None, None],
    };
    first.into_iter().chain(second)
}
