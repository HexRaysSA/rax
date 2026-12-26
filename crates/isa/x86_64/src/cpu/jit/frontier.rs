//! Frontiers of a candidate region: the blocks and edges that return to the
//! interpreter, and the PCs that native callouts may report.

use super::control_transfer::jit_call_target_supported;
use crate::cpu::X86_64Vcpu;
use rax_smir::ir::types::BlockId;
use rax_smir::ir::{SmirBlock, SmirFunction, Terminator};
use rax_smir::lift::x86_64::X86LiftMode;
use rax_smir_x86_64::lower::{
    x86_far_call_terminal_shape_valid, x86_far_jump_terminal_shape_valid,
    x86_far_return_terminal_shape_valid, x86_fast_system_transfer_terminal_shape_valid,
    x86_near_indirect_branch_mem_terminal_shape_valid,
    x86_near_indirect_branch_terminal_shape_valid, x86_near_return_terminal_shape_valid,
    x86_staged_indirect_branch_terminal_shape_valid,
};
use std::collections::{HashMap, HashSet};

/// Compile options that decide which terminators stay native.
#[derive(Clone, Copy)]
pub(super) struct FrontierPolicy {
    /// CALL terminators run as interpreter callouts inside the region.
    pub(super) lift_through_calls: bool,
    pub(super) yield_backward_edges: bool,
    pub(super) native_near_ret: bool,
    pub(super) lift_mode: X86LiftMode,
}

/// Frontier exits, backward exit edges and callout boundaries of a candidate.
#[derive(Clone)]
pub(super) struct RegionCfg {
    pub(super) exits: HashMap<BlockId, u64>,
    pub(super) lifted: HashSet<BlockId>,
    pub(super) edge_exits: HashMap<(BlockId, BlockId), u64>,
    pub(super) yielded_backward_exit_pcs: Vec<u64>,
    pub(super) callout_boundaries: Vec<(u64, u64)>,
    pub(super) has_native_terminal: bool,
}

impl RegionCfg {
    /// Whether native execution of the candidate can end.
    pub(super) fn has_way_out(&self) -> bool {
        !self.exits.is_empty() || !self.edge_exits.is_empty() || self.has_native_terminal
    }
}

/// CALL instruction and return address of every block that ends with a call.
/// A block without exactly one instruction in front of its continuation has no
/// entry; its call cannot be reported by a callout and ends the region.
fn call_sites(candidate: &SmirFunction) -> HashMap<BlockId, (u64, u64)> {
    let block_pcs: HashMap<_, _> = candidate
        .blocks
        .iter()
        .map(|block| (block.id, block.guest_pc))
        .collect();
    let returns: HashMap<_, _> = candidate
        .blocks
        .iter()
        .filter_map(|block| match &block.terminator {
            Terminator::Call { continuation, .. } => {
                Some((block.id, *block_pcs.get(continuation)?))
            }
            _ => None,
        })
        .collect();
    let mut sites = HashMap::new();
    let mut ambiguous = HashSet::new();
    if returns.is_empty() {
        return sites;
    }
    for (&(block, pc), insn) in &candidate.x86_instruction_bytes {
        if let Some(&return_pc) = returns.get(&block)
            && pc.checked_add(insn.as_slice().len() as u64) == Some(return_pc)
            && sites.insert(block, (pc, return_pc)).is_some()
        {
            ambiguous.insert(block);
        }
    }
    sites.retain(|block, _| !ambiguous.contains(block));
    sites
}

impl X86_64Vcpu {
    /// Compute frontier exits, backward exit edges, and callout boundaries of
    /// a candidate function, for the optimized graph as well as for the
    /// original graph that carries interpreter callouts. The blocks in
    /// `refused` end the region in addition to its own frontiers.
    pub(super) fn jit_region_cfg(
        &self,
        candidate: &SmirFunction,
        policy: FrontierPolicy,
        refused: &HashMap<BlockId, u64>,
    ) -> RegionCfg {
        let cm = policy.lift_through_calls;
        let call_sites = if cm {
            call_sites(candidate)
        } else {
            HashMap::new()
        };
        let FrontierPolicy {
            native_near_ret,
            lift_mode,
            ..
        } = policy;
        // Whether native code computes the guest address at which `block` leaves
        // the region.
        let ends_natively = |block: &SmirBlock| {
            let sources = &candidate.x86_instruction_bytes;
            match block.terminator {
                Terminator::Return { .. } => {
                    native_near_ret
                        && x86_near_return_terminal_shape_valid(block, sources, lift_mode).is_some()
                }
                Terminator::IndirectBranch { .. } => {
                    x86_far_jump_terminal_shape_valid(block)
                        || x86_far_call_terminal_shape_valid(block)
                        || x86_far_return_terminal_shape_valid(block)
                        || x86_fast_system_transfer_terminal_shape_valid(block)
                        || x86_near_indirect_branch_terminal_shape_valid(block, sources, lift_mode)
                        || x86_staged_indirect_branch_terminal_shape_valid(
                            block, sources, lift_mode,
                        )
                }
                Terminator::IndirectBranchMem { .. } => {
                    self.jit_mem
                        && x86_near_indirect_branch_mem_terminal_shape_valid(
                            block, sources, lift_mode,
                        )
                }
                _ => false,
            }
        };
        let mut exits: HashMap<_, u64> = refused.clone();
        let lifted: HashSet<_> = candidate.blocks.iter().map(|b| b.id).collect();
        for b in &candidate.blocks {
            let frontier = match &b.terminator {
                Terminator::Trap { .. } | Terminator::TailCall { .. } => true,
                Terminator::Return { .. }
                | Terminator::IndirectBranch { .. }
                | Terminator::IndirectBranchMem { .. } => !ends_natively(b),
                Terminator::Switch {
                    targets, default, ..
                } => {
                    !(lifted.contains(default)
                        && targets.iter().all(|target| lifted.contains(target)))
                }
                Terminator::Call {
                    target,
                    continuation,
                    ..
                } => {
                    let target_ok = call_sites.contains_key(&b.id)
                        && jit_call_target_supported(target, self.jit_mem, self.sregs.cs.l);
                    !(cm && target_ok && lifted.contains(continuation))
                }
                _ => false,
            };
            if frontier {
                exits.insert(b.id, b.guest_pc);
            }
        }
        let edge_exits = if policy.yield_backward_edges {
            Self::jit_backward_native_exit_edges(candidate, &exits)
        } else {
            HashMap::new()
        };
        let mut yielded_backward_exit_pcs: Vec<u64> = edge_exits.values().copied().collect();
        yielded_backward_exit_pcs.sort_unstable();
        yielded_backward_exit_pcs.dedup();
        let mut callout_boundaries: Vec<(u64, u64)> = call_sites
            .iter()
            .filter(|(block, _)| !exits.contains_key(block))
            .map(|(_, &site)| site)
            .collect();
        callout_boundaries.sort_unstable();
        let has_native_terminal = candidate
            .blocks
            .iter()
            .any(|block| !exits.contains_key(&block.id) && ends_natively(block));
        RegionCfg {
            exits,
            lifted,
            edge_exits,
            yielded_backward_exit_pcs,
            callout_boundaries,
            has_native_terminal,
        }
    }

    pub(super) fn jit_backward_native_exit_edges(
        func: &SmirFunction,
        exits: &HashMap<BlockId, u64>,
    ) -> HashMap<(BlockId, BlockId), u64> {
        let guest_pcs: HashMap<_, _> = func.blocks.iter().map(|b| (b.id, b.guest_pc)).collect();
        let mut edge_exits = HashMap::new();

        for block in &func.blocks {
            if exits.contains_key(&block.id) {
                continue;
            }

            // O2 may merge a forward setup block with a later loop body while
            // retaining the setup block's original `guest_pc`. The terminator
            // is then located after that entry address; classifying against the
            // stale block start misses edges that are backward from the actual
            // branch (and lets a yielded native slice run extra iterations).
            // The final semantic op carries the terminator boundary PC emitted
            // by the lifter and follows the terminator across block merging.
            let terminator_pc = block
                .ops
                .last()
                .map(|op| op.guest_pc)
                .unwrap_or(block.guest_pc);
            let mut add_backward_edge = |target| {
                if exits.contains_key(&target) {
                    return;
                }
                if let Some(&target_pc) = guest_pcs.get(&target) {
                    // A distinct fallthrough block may start at the same guest
                    // PC as the source block's final condition-materialization
                    // op. Equality is backward only for a genuine self-loop.
                    if target_pc < terminator_pc || target == block.id {
                        edge_exits.insert((block.id, target), target_pc);
                    }
                }
            };

            match &block.terminator {
                Terminator::Branch { target } => add_backward_edge(*target),
                Terminator::CondBranch {
                    true_target,
                    false_target,
                    ..
                } => {
                    add_backward_edge(*true_target);
                    add_backward_edge(*false_target);
                }
                Terminator::Switch {
                    targets, default, ..
                } => {
                    for &target in targets {
                        add_backward_edge(target);
                    }
                    add_backward_edge(*default);
                }
                _ => {}
            }
        }

        edge_exits
    }
}
