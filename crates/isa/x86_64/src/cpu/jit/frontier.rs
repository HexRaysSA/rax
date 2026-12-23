//! Frontiers of a candidate region: the blocks and edges that return to the
//! interpreter, and the PCs that native callouts may report.

#[cfg(target_arch = "x86_64")]
use super::control_transfer::jit_call_target_supported;
use crate::cpu::X86_64Vcpu;
use rax_smir::ir::types::BlockId;
use rax_smir::ir::{SmirFunction, Terminator};
#[cfg(target_arch = "x86_64")]
use rax_smir::lift::x86_64::X86LiftMode;
#[cfg(target_arch = "x86_64")]
use rax_smir_x86_64::lower::{
    x86_far_call_terminal_shape_valid, x86_far_jump_terminal_shape_valid,
    x86_far_return_terminal_shape_valid, x86_fast_system_transfer_terminal_shape_valid,
    x86_near_indirect_branch_mem_terminal_shape_valid,
    x86_near_indirect_branch_terminal_shape_valid, x86_near_return_terminal_shape_valid,
};
use std::collections::{HashMap, HashSet};

/// Compile options that decide which terminators stay native.
#[derive(Clone, Copy)]
pub(super) struct FrontierPolicy {
    /// CALL terminators run as interpreter callouts inside the region.
    pub(super) lift_through_calls: bool,
    pub(super) yield_backward_edges: bool,
    #[cfg(target_arch = "x86_64")]
    pub(super) native_near_ret: bool,
    #[cfg(target_arch = "x86_64")]
    pub(super) lift_mode: X86LiftMode,
}

/// Frontier exits, backward exit edges and callout boundaries of a candidate.
pub(super) struct RegionCfg {
    pub(super) exits: HashMap<BlockId, u64>,
    pub(super) lifted: HashSet<BlockId>,
    pub(super) edge_exits: HashMap<(BlockId, BlockId), u64>,
    #[cfg(target_arch = "x86_64")]
    pub(super) yielded_backward_exit_pcs: Vec<u64>,
    #[cfg(target_arch = "x86_64")]
    pub(super) callout_boundaries: Vec<(u64, u64)>,
    #[cfg(target_arch = "x86_64")]
    pub(super) metadata_complete: bool,
    pub(super) has_native_terminal: bool,
}

impl X86_64Vcpu {
    /// Compute frontier exits, backward exit edges, and callout
    /// boundaries for a candidate function (used for both the O2 fast
    /// path and the unoptimized per-instruction fallback path).
    pub(super) fn jit_region_cfg(
        &self,
        candidate: &SmirFunction,
        policy: FrontierPolicy,
    ) -> RegionCfg {
        let cm = policy.lift_through_calls;
        #[cfg(target_arch = "x86_64")]
        let FrontierPolicy {
            native_near_ret,
            lift_mode,
            ..
        } = policy;
        let mut exits: HashMap<_, u64> = HashMap::new();
        let lifted: HashSet<_> = candidate.blocks.iter().map(|b| b.id).collect();
        for b in &candidate.blocks {
            let frontier = match &b.terminator {
                Terminator::Trap { .. } | Terminator::TailCall { .. } => true,
                Terminator::Return { .. } => {
                    #[cfg(target_arch = "x86_64")]
                    {
                        !(native_near_ret
                            && x86_near_return_terminal_shape_valid(
                                b,
                                &candidate.x86_instruction_bytes,
                                lift_mode,
                            )
                            .is_some())
                    }
                    #[cfg(target_arch = "aarch64")]
                    {
                        true
                    }
                }
                Terminator::IndirectBranchMem { .. } => {
                    #[cfg(target_arch = "x86_64")]
                    {
                        !(self.jit_mem
                            && x86_near_indirect_branch_mem_terminal_shape_valid(
                                b,
                                &candidate.x86_instruction_bytes,
                                lift_mode,
                            ))
                    }
                    #[cfg(target_arch = "aarch64")]
                    {
                        true
                    }
                }
                Terminator::Switch {
                    targets, default, ..
                } => {
                    #[cfg(target_arch = "x86_64")]
                    {
                        !(lifted.contains(default)
                            && targets.iter().all(|target| lifted.contains(target)))
                    }
                    #[cfg(target_arch = "aarch64")]
                    {
                        true
                    }
                }
                Terminator::IndirectBranch { .. } => {
                    #[cfg(target_arch = "x86_64")]
                    {
                        !(x86_far_jump_terminal_shape_valid(b)
                            || x86_far_call_terminal_shape_valid(b)
                            || x86_far_return_terminal_shape_valid(b)
                            || x86_fast_system_transfer_terminal_shape_valid(b)
                            || x86_near_indirect_branch_terminal_shape_valid(
                                b,
                                &candidate.x86_instruction_bytes,
                                lift_mode,
                            ))
                    }
                    #[cfg(target_arch = "aarch64")]
                    {
                        true
                    }
                }
                Terminator::Call {
                    target,
                    continuation,
                    ..
                } => {
                    #[cfg(target_arch = "x86_64")]
                    let target_ok =
                        jit_call_target_supported(target, self.jit_mem, self.sregs.cs.l);
                    #[cfg(target_arch = "aarch64")]
                    let target_ok = false;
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
        #[cfg(target_arch = "x86_64")]
        let mut yielded_backward_exit_pcs: Vec<u64> = edge_exits.values().copied().collect();
        #[cfg(target_arch = "x86_64")]
        {
            yielded_backward_exit_pcs.sort_unstable();
            yielded_backward_exit_pcs.dedup();
        }
        #[cfg(target_arch = "x86_64")]
        let mut callout_boundaries = Vec::new();
        #[cfg(target_arch = "x86_64")]
        let mut metadata_complete = true;
        #[cfg(target_arch = "x86_64")]
        if cm
            && candidate
                .blocks
                .iter()
                .any(|b| matches!(b.terminator, Terminator::Call { .. }))
        {
            let block_pcs: HashMap<_, _> = candidate
                .blocks
                .iter()
                .map(|block| (block.id, block.guest_pc))
                .collect();
            let mut sites = HashMap::new();
            for block in &candidate.blocks {
                let Terminator::Call {
                    target,
                    continuation,
                    ..
                } = &block.terminator
                else {
                    continue;
                };
                if !jit_call_target_supported(target, self.jit_mem, self.sregs.cs.l)
                    || !lifted.contains(continuation)
                {
                    continue;
                }
                let Some(&return_pc) = block_pcs.get(continuation) else {
                    metadata_complete = false;
                    break;
                };
                sites.insert(block.id, (return_pc, None));
            }
            for (&(block, pc), insn) in &candidate.x86_instruction_bytes {
                if let Some((ret, site)) = sites.get_mut(&block)
                    && pc.checked_add(insn.as_slice().len() as u64) == Some(*ret)
                    && site.replace(pc).is_some()
                {
                    metadata_complete = false;
                    break;
                }
            }
            for (return_pc, call_pc) in sites.into_values() {
                let Some(pc) = call_pc else {
                    metadata_complete = false;
                    break;
                };
                callout_boundaries.push((pc, return_pc));
            }
            callout_boundaries.sort_unstable();
        }
        #[cfg(target_arch = "x86_64")]
        let has_native_terminal = candidate
            .blocks
            .iter()
            .filter(|block| !exits.contains_key(&block.id))
            .any(|block| {
                x86_far_jump_terminal_shape_valid(block)
                    || x86_far_call_terminal_shape_valid(block)
                    || x86_far_return_terminal_shape_valid(block)
                    || x86_fast_system_transfer_terminal_shape_valid(block)
                    || (native_near_ret
                        && x86_near_return_terminal_shape_valid(
                            block,
                            &candidate.x86_instruction_bytes,
                            lift_mode,
                        )
                        .is_some())
                    || x86_near_indirect_branch_terminal_shape_valid(
                        block,
                        &candidate.x86_instruction_bytes,
                        lift_mode,
                    )
                    || (self.jit_mem
                        && x86_near_indirect_branch_mem_terminal_shape_valid(
                            block,
                            &candidate.x86_instruction_bytes,
                            lift_mode,
                        ))
            });
        #[cfg(target_arch = "aarch64")]
        let has_native_terminal = false;
        RegionCfg {
            exits,
            lifted,
            edge_exits,
            #[cfg(target_arch = "x86_64")]
            yielded_backward_exit_pcs,
            #[cfg(target_arch = "x86_64")]
            callout_boundaries,
            #[cfg(target_arch = "x86_64")]
            metadata_complete,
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
