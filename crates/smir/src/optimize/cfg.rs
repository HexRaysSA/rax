//! CFG simplification passes (branch folding and single-predecessor block merging).

use std::collections::HashMap;

use crate::hash::{FastHashMap, FastHashSet};

use crate::ir::ops::OpKind;
use crate::ir::types::BlockId;
use crate::ir::{SmirBlock, SmirFunction, Terminator};

use super::analysis::graph::Graph;

/// Fold degenerate conditional branches and drop unreachable blocks.
///
/// - A `CondBranch` whose two targets are identical becomes an unconditional
///   `Branch` (the condition no longer matters), except after an eBPF jump,
///   which checks its target only when it is taken.
/// - Blocks not reachable from the entry are removed. They arise when a branch
///   becomes unconditional or blocks are merged.
///
/// Runs in O(B + E) time. Returns the number of transformations applied.
pub fn branch_folding(func: &mut SmirFunction) -> usize {
    fold_equal_targets(func) + remove_unreachable(func)
}

/// Make conditional branches with two equal targets unconditional.
pub(super) fn fold_equal_targets(func: &mut SmirFunction) -> usize {
    let mut changes = 0;
    for block in &mut func.blocks {
        if let Terminator::CondBranch {
            true_target,
            false_target,
            ..
        } = block.terminator
            && true_target == false_target
            && !checks_taken_target(block)
        {
            block.set_terminator(Terminator::Branch {
                target: true_target,
            });
            changes += 1;
        }
    }
    changes
}

/// Whether the taken edge of the branch that ends `block` can trap although
/// the other edge leads to the same block: an eBPF jump checks its target at
/// the jump, and the next instruction is checked when it is fetched.
pub(super) fn checks_taken_target(block: &SmirBlock) -> bool {
    block
        .ops
        .iter()
        .rev()
        .any(|op| matches!(op.kind, OpKind::EbpfInstruction { .. }))
}

/// Drop the blocks that no path from the entry reaches.
fn remove_unreachable(func: &mut SmirFunction) -> usize {
    let mut reachable: FastHashSet<BlockId> = FastHashSet::default();
    let mut stack = vec![func.entry];
    // Syscalls are host frontiers with an eBPF guest continuation. Keep that
    // continuation even though Trap has no generic CFG successor.
    let ebpf = func
        .blocks
        .iter()
        .flat_map(|b| &b.ops)
        .any(|op| matches!(op.kind, OpKind::EbpfInstruction { .. }));
    if ebpf {
        for block in &func.blocks {
            if matches!(
                block.terminator,
                Terminator::Trap {
                    kind: crate::ir::TrapKind::SystemCall
                }
            ) && let Some(last) = block.ops.last()
            {
                let continuation = last.guest_pc.wrapping_add(8);
                stack.extend(
                    func.blocks
                        .iter()
                        .filter(|b| b.guest_pc == continuation)
                        .map(|b| b.id),
                );
            }
        }
    }
    let id_to_idx: FastHashMap<BlockId, usize> = func
        .blocks
        .iter()
        .enumerate()
        .map(|(idx, b)| (b.id, idx))
        .collect();
    while let Some(id) = stack.pop() {
        if !reachable.insert(id) {
            continue;
        }
        if let Some(&idx) = id_to_idx.get(&id) {
            for s in func.blocks[idx].terminator.successors() {
                if !reachable.contains(&s) {
                    stack.push(s);
                }
            }
        }
    }
    let before = func.blocks.len();
    func.blocks.retain(|b| reachable.contains(&b.id));
    before - func.blocks.len()
}

/// Blocks whose terminator may leave native code on a backward edge.
///
/// [`FunctionAttrs::yield_backward_edges`](crate::ir::FunctionAttrs) defines
/// such edges by guest addresses. A merged block has the address of its first
/// part but the terminator of its last one, and removed operations take their
/// addresses along, so the edges are found once, before any pass runs.
#[derive(Default)]
pub(super) struct YieldingBlocks(FastHashSet<BlockId>);

impl YieldingBlocks {
    /// The blocks of `func`, whose edges are `graph`.
    pub(super) fn of(func: &SmirFunction, graph: &Graph) -> Self {
        if !func.attrs.yield_backward_edges {
            return Self::default();
        }
        let yields = |&(index, block): &(usize, &SmirBlock)| {
            let end = block.ops.last().map_or(block.guest_pc, |op| op.guest_pc);
            graph.successors(index).iter().any(|&target| {
                let target = target as usize;
                target == index || func.blocks[target].guest_pc < end
            })
        };
        let blocks = func.blocks.iter().enumerate().filter(yields);
        Self(blocks.map(|(_, block)| block.id).collect())
    }

    /// Add blocks after which control can leave for other reasons.
    pub(super) fn extend(&mut self, blocks: impl IntoIterator<Item = BlockId>) {
        self.0.extend(blocks);
    }

    /// Record in `graph` that control can leave the function after the blocks.
    pub(super) fn add_exits(&self, graph: &mut Graph) {
        for &block in &self.0 {
            graph.add_exit(block);
        }
    }

    fn contains(&self, block: BlockId) -> bool {
        self.0.contains(&block)
    }
}

/// Merge adjacent blocks with unconditional jumps.
///
/// When a block ends with an unconditional branch to a block with only one
/// predecessor, merge them together. Runs in O(B + P) time where B is the
/// block count and P is the provenance map size.
///
/// Returns the number of blocks merged.
pub fn block_merging(func: &mut SmirFunction) -> usize {
    let mut yielding = YieldingBlocks::of(func, &Graph::new(func));
    merge_blocks(func, &mut yielding, &|_| false)
}

/// [`block_merging`] that keeps the edges in `yielding` between blocks, and
/// that merges no block with one that is `separate`.
pub(super) fn merge_blocks(
    func: &mut SmirFunction,
    yielding: &mut YieldingBlocks,
    separate: &dyn Fn(BlockId) -> bool,
) -> usize {
    if func.attrs.x86_instruction_retirement || func.blocks.len() < 2 {
        return 0;
    }

    let interpreter_frontiers: FastHashSet<BlockId> = if func.attrs.preserve_interpreter_frontiers {
        func.blocks
            .iter()
            .filter(|block| {
                block.ops.is_empty()
                    && matches!(
                        &block.terminator,
                        Terminator::Return { values } if values.is_empty()
                    )
            })
            .map(|block| block.id)
            .collect()
    } else {
        FastHashSet::default()
    };

    let num_blocks = func.blocks.len();
    let id_to_idx: FastHashMap<BlockId, usize> = func
        .blocks
        .iter()
        .enumerate()
        .map(|(idx, b)| (b.id, idx))
        .collect();

    let mut pred_count: Vec<usize> = vec![0; num_blocks];
    for block in &func.blocks {
        for succ in block.terminator.successors() {
            if let Some(&idx) = id_to_idx.get(&succ) {
                pred_count[idx] += 1;
            }
        }
    }

    // Group instruction provenance by owning block once so chain merges move
    // provenance in O(1) amortized instead of scanning the whole map per merge.
    let mut prov_by_block: FastHashMap<
        BlockId,
        FastHashMap<u64, Option<crate::ir::X86InstructionBytes>>,
    > = FastHashMap::default();
    if !func.x86_instruction_bytes.is_empty() {
        for (&(block_id, guest_pc), &insn) in &func.x86_instruction_bytes {
            prov_by_block
                .entry(block_id)
                .or_default()
                .insert(guest_pc, Some(insn));
        }
    }

    let mut dead = vec![false; num_blocks];
    let mut merged_count = 0usize;

    for from_idx in 0..num_blocks {
        if dead[from_idx] {
            continue;
        }
        let from_id = func.blocks[from_idx].id;
        loop {
            let Terminator::Branch { target } = func.blocks[from_idx].terminator else {
                break;
            };
            let Some(&to_idx) = id_to_idx.get(&target) else {
                break;
            };
            // The entry block has an implicit external predecessor (the caller)
            // and is never a single-predecessor merge target.
            if dead[to_idx]
                || pred_count[to_idx] != 1
                || to_idx == from_idx
                || target == func.entry
                || interpreter_frontiers.contains(&target)
                || yielding.contains(from_id)
                || separate(from_id)
                || separate(target)
            {
                break;
            }
            // The merged block ends with the terminator of `to`.
            if yielding.0.remove(&target) {
                yielding.0.insert(from_id);
            }

            let mut extent = func.blocks[from_idx].guest_extent().ok();
            if let (Some(first), Ok(second)) = (&mut extent, func.blocks[to_idx].guest_extent()) {
                first.append(second);
                func.blocks[from_idx].extent = extent;
            }
            let to_ops = std::mem::take(&mut func.blocks[to_idx].ops);
            let to_term =
                std::mem::replace(&mut func.blocks[to_idx].terminator, Terminator::Unreachable);
            dead[to_idx] = true;

            // Instruction provenance follows operations across a merge. A
            // duplicate `(destination block, guest PC)` is ambiguous and is
            // poisoned fail-closed instead of allowing either instruction to
            // claim the combined semantic group.
            if let Some(moved) = prov_by_block.remove(&target) {
                let dst_map = prov_by_block.entry(from_id).or_default();
                for (guest_pc, insn) in moved {
                    match dst_map.entry(guest_pc) {
                        std::collections::hash_map::Entry::Vacant(slot) => {
                            slot.insert(insn);
                        }
                        std::collections::hash_map::Entry::Occupied(mut slot) => {
                            slot.insert(None);
                        }
                    }
                }
            }

            func.blocks[from_idx].ops.extend(to_ops);
            func.blocks[from_idx].terminator = to_term;
            merged_count += 1;
        }
    }

    if merged_count > 0 {
        if !func.x86_instruction_bytes.is_empty() {
            let mut rebuilt = HashMap::with_capacity(func.x86_instruction_bytes.len());
            for (idx, block) in func.blocks.iter().enumerate() {
                if dead[idx] {
                    continue;
                }
                if let Some(entries) = prov_by_block.remove(&block.id) {
                    for (guest_pc, insn) in entries {
                        if let Some(insn) = insn {
                            rebuilt.insert((block.id, guest_pc), insn);
                        }
                    }
                }
            }
            func.x86_instruction_bytes = rebuilt;
        }

        let mut keep_idx = 0usize;
        func.blocks.retain(|_| {
            let keep = !dead[keep_idx];
            keep_idx += 1;
            keep
        });
    }

    merged_count
}
