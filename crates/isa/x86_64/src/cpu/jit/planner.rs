//! Per-instruction plan for a region that cannot run natively as a whole.
//!
//! Every retirement block is checked on its own. A block that fails a gate of
//! the usual lowerers runs natively through a stack frame (a staged block) or,
//! for an EVEX instruction in code that does not use AVX-512, as VEX
//! instructions (a split block). Without such a form it becomes an interpreter
//! callout ([`rax_jit_exec_fallback_insn`]); a block that cannot be called out
//! ends the region. One instruction therefore never costs its neighbours their
//! native code.
//!
//! [`rax_jit_exec_fallback_insn`]: super::fallback::rax_jit_exec_fallback_insn

use super::admission::{REFUSED_TRANSFER, UNDEFINED_ENCODING};
use super::diagnostics::jit_bail_log;
use super::frontier::RegionCfg;
use super::state::jit_mxcsr_masks_all_exceptions;
use crate::cpu::X86_64Vcpu;
use rax_smir::ir::ops::{OpKind, SmirOp};
use rax_smir::ir::types::{BlockId, VReg, VirtualId};
use rax_smir::ir::{SmirBlock, SmirFunction, Terminator};
use rax_smir_x86_64::admission::x86_native_unmasked_mxcsr_supported;
use rax_smir_x86_64::lower::{X86_64Lowerer, X86FallbackBlock, X86HostScalarCaps};
use std::collections::{HashMap, HashSet};

/// Whether `op` needs the memory helpers when its block is staged.
pub(super) fn staged_memory_access(op: &SmirOp) -> bool {
    X86_64Lowerer::staged_op_accesses_memory(&op.kind)
}

/// Whether the usual lowerer calls a helper for every access of `block`, while a
/// staged block uses the host address of the inline TLB. This holds for an
/// atomic read-modify-write, and for a bit string, whose address the block
/// computes.
fn gains_by_staging(block: &SmirBlock) -> bool {
    block.ops.iter().any(|op| match &op.kind {
        OpKind::AtomicRmw { .. } => true,
        OpKind::Load { addr, .. } => addr
            .regs()
            .iter()
            .any(|register| matches!(register, VReg::Virtual(_))),
        _ => false,
    })
}

/// Blocks outside `exits` that [gain by staging](gains_by_staging) and have a
/// staged form. `func` has only blocks with a form of the usual lowerers.
pub(super) fn blocks_to_stage(
    func: &SmirFunction,
    exits: &HashMap<BlockId, u64>,
) -> HashSet<BlockId> {
    let candidates: Vec<_> = func
        .blocks
        .iter()
        .filter(|block| !exits.contains_key(&block.id) && gains_by_staging(block))
        .collect();
    if candidates.is_empty() {
        return HashSet::new();
    }
    let Some(shapes) = Shapes::new(func) else {
        return HashSet::new();
    };
    candidates
        .into_iter()
        .filter(|block| shapes.staged(func, block).is_ok())
        .map(|block| block.id)
        .collect()
}

/// System operations whose lowerers and helpers assume `CS.L=1`: the operand
/// and descriptor formats of 64-bit mode, or semantics that exist only there.
/// Outside 64-bit mode their retirement blocks run through
/// [`rax_jit_exec_fallback_insn`]. That is also the shorter way for selector
/// loads, whose native form ends the region.
///
/// [`rax_jit_exec_fallback_insn`]: super::fallback::rax_jit_exec_fallback_insn
pub(super) fn is_x86_mode32_long_mode_only_system_op(kind: &OpKind) -> bool {
    matches!(
        kind,
        OpKind::AtomicCmpXadd { .. }
            | OpKind::X86FsGsBase { .. }
            | OpKind::X86SwapGs { .. }
            | OpKind::X86DescriptorTableLoad(..)
            | OpKind::X86Invpcid(..)
            | OpKind::X86SystemSelectorLoad(..)
            | OpKind::X86FarJump(..)
            | OpKind::X86FarCall(..)
            | OpKind::X86FarReturn(..)
            | OpKind::X86FastSystemTransfer(..)
    )
}

/// Plan for the blocks that a region's own frontiers do not already exclude.
pub(super) struct RegionPlan {
    /// Blocks that native code runs through a stack frame.
    pub(super) staged: HashSet<BlockId>,
    /// Blocks whose EVEX instruction runs as VEX instructions.
    pub(super) split: HashSet<BlockId>,
    /// Blocks that run one instruction through the interpreter.
    pub(super) callouts: HashMap<BlockId, X86FallbackBlock>,
    /// Blocks at which the region ends, with their guest PCs. Blocks that the
    /// remaining native code cannot reach are among them.
    pub(super) exits: HashMap<BlockId, u64>,
    /// Failed gate of every block that the usual lowerers refuse, by guest PC,
    /// and the form that it has instead.
    pub(super) refusals: Vec<(u64, String)>,
}

/// Whether a plan may leave native code for a block.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum PlanScope {
    /// Every reachable block must have a native form.
    Native,
    /// Blocks without a native form become callouts or end the region.
    Interpreter,
}

/// Facts about the graph that the shape of a callout depends on.
struct Shapes {
    /// Single source instruction of every block as `(pc, next_pc)`.
    sources: HashMap<BlockId, (u64, u64)>,
    /// Guest PC of every block without phi nodes.
    targets: HashMap<BlockId, u64>,
    /// Virtual registers that more than one block references.
    shared_virtuals: HashSet<VirtualId>,
}

impl Shapes {
    /// `None` when a block carries more than one source instruction.
    fn new(func: &SmirFunction) -> Option<Self> {
        let mut sources = HashMap::new();
        for (&(block, pc), insn) in &func.x86_instruction_bytes {
            let next = pc.checked_add(insn.guest_len() as u64)?;
            if next == pc || sources.insert(block, (pc, next)).is_some() {
                return None;
            }
        }
        let mut users: HashMap<VirtualId, BlockId> = HashMap::new();
        let mut shared_virtuals = HashSet::new();
        for block in &func.blocks {
            let mut visit = |register: VReg| {
                if let VReg::Virtual(id) = register
                    && *users.entry(id).or_insert(block.id) != block.id
                {
                    shared_virtuals.insert(id);
                }
            };
            for op in &block.ops {
                op.kind.dests().into_iter().for_each(&mut visit);
                op.kind.source_vregs().into_iter().for_each(&mut visit);
            }
            match &block.terminator {
                Terminator::CondBranch { cond, .. } => visit(*cond),
                Terminator::Switch { index, .. } => visit(*index),
                Terminator::IndirectBranch { target, .. } => visit(*target),
                _ => {}
            }
        }
        Some(Self {
            sources,
            targets: func
                .blocks
                .iter()
                .filter(|block| block.phis.is_empty())
                .map(|block| (block.id, block.guest_pc))
                .collect(),
            shared_virtuals,
        })
    }

    /// Whether `block` exchanges virtual registers with other blocks.
    fn shares_virtuals(&self, block: &SmirBlock) -> bool {
        let shared = |register: &VReg| matches!(register, VReg::Virtual(id) if self.shared_virtuals.contains(id));
        block.ops.iter().any(|op| {
            op.kind.dests().iter().any(shared) || op.kind.source_vregs().iter().any(shared)
        })
    }

    /// Whether `block` exchanges values with other blocks only through the
    /// architectural state.
    fn is_isolated(&self, block: &SmirBlock) -> bool {
        !self.shares_virtuals(block)
            && block
                .terminator
                .successors()
                .iter()
                .all(|successor| self.targets.contains_key(successor))
    }

    /// Check that `block` can run natively through a stack frame.
    fn staged(&self, func: &SmirFunction, block: &SmirBlock) -> Result<(), String> {
        if !self.is_isolated(block) {
            return Err("staged block: values cross block boundaries".to_string());
        }
        X86_64Lowerer::check_staged_block(func, block, X86HostScalarCaps::detect_host())
            .map_err(|error| error.to_string())
    }

    /// Descriptor for running `block` through the interpreter.
    ///
    /// The interpreter executes the raw instruction at the block's PC, so the
    /// block must be exactly that instruction, must not exchange virtual
    /// registers with other blocks, and must have direct successors. A
    /// conditional trap (`BOUND`, `INTO`) has only its fallthrough: the helper
    /// leaves the region when the trap is taken.
    fn callout(
        &self,
        block: &SmirBlock,
        exits: &HashMap<BlockId, u64>,
    ) -> Option<X86FallbackBlock> {
        let &(pc, fallthrough) = self.sources.get(&block.id)?;
        if pc != block.guest_pc
            || !block.phis.is_empty()
            || block
                .ops
                .iter()
                .any(|op| op.guest_pc != pc || matches!(op.kind, OpKind::X86ThreeDNow { .. }))
        {
            return None;
        }
        if self.shares_virtuals(block) {
            return None;
        }
        let target = |id: BlockId| self.targets.get(&id).map(|&pc| (pc, id));
        let ((next_pc, next_target), alt_target) = match block.terminator {
            Terminator::Branch { target: next } => (target(next)?, None),
            Terminator::CondBranch {
                true_target,
                false_target,
                ..
            } => {
                let next = target(false_target)?;
                if exits.get(&true_target) == Some(&pc) && next.0 == fallthrough {
                    (next, None)
                } else {
                    (next, Some(target(true_target)?))
                }
            }
            _ => return None,
        };
        Some(X86FallbackBlock {
            guest_pc: pc,
            next_pc,
            next_target,
            alt_target,
            decoded: 0,
        })
    }
}

impl X86_64Vcpu {
    /// Assign every block that native code can reach to one of the native
    /// lowerers, to an interpreter callout or to the end of the region.
    /// `lowering_failures` holds blocks that passed the gates but that the
    /// lowerer refused.
    ///
    /// `split` holds blocks that [run faster as split blocks]
    /// (Self::jit_preferred_splits).
    ///
    /// Returns `None` when no reachable block with operations stays native: the
    /// interpreter then runs the code faster than a region that consists of
    /// callouts. In [`PlanScope::Native`] one block without a native form is
    /// enough for `None`.
    pub(super) fn jit_plan_region(
        &self,
        func: &SmirFunction,
        cfg: &RegionCfg,
        lowering_failures: &HashSet<BlockId>,
        split: &HashSet<BlockId>,
        scope: PlanScope,
    ) -> Option<RegionPlan> {
        let shapes = Shapes::new(func)?;
        let blocks: HashMap<_, _> = func.blocks.iter().map(|block| (block.id, block)).collect();
        let mut plan = RegionPlan {
            staged: HashSet::new(),
            split: HashSet::new(),
            callouts: HashMap::new(),
            exits: HashMap::new(),
            refusals: Vec::new(),
        };
        let refused_transfers = self.jit_refused_transfers(func);
        let mut native_blocks = 0usize;
        let mut reached = HashSet::from([func.entry]);
        let mut pending = vec![func.entry];
        while let Some(id) = pending.pop() {
            if cfg.exits.contains_key(&id) {
                continue;
            }
            let block = *blocks.get(&id)?;
            // The interpreter alone delivers the fault of such a block.
            let faults = if refused_transfers.contains(&id) {
                Some(REFUSED_TRANSFER)
            } else {
                func.x86_instruction_bytes
                    .get(&(id, block.guest_pc))
                    .filter(|insn| self.jit_refuses(insn))
                    .map(|_| UNDEFINED_ENCODING)
            };
            if faults.is_none() && split.contains(&id) {
                plan.split.insert(id);
                native_blocks += 1;
                for successor in block.terminator.successors() {
                    if blocks.contains_key(&successor) && reached.insert(successor) {
                        pending.push(successor);
                    }
                }
                continue;
            }
            let refusal = if let Some(gate) = faults {
                Some(gate.to_string())
            } else if lowering_failures.contains(&id) {
                Some("lowering".to_string())
            } else {
                self.jit_block_refusal(func, block)
            };
            let staged = refusal.as_ref().map(|_| {
                if let Some(gate) = faults {
                    Err(format!("staged block: {gate}"))
                } else if self.jit_mem || !block.ops.iter().any(staged_memory_access) {
                    shapes.staged(func, block)
                } else {
                    Err("memory accesses are disabled".to_string())
                }
            });
            let successors = if let (Some(refusal), Some(Err(staged))) = (&refusal, &staged) {
                if scope == PlanScope::Native {
                    return None;
                }
                let split = if let Some(gate) = faults {
                    Err(format!("split block: {gate}"))
                } else if lowering_failures.contains(&id) || !shapes.is_isolated(block) {
                    Err("not isolated".to_string())
                } else {
                    self.jit_check_split(func, block)
                };
                let Err(split) = split else {
                    plan.split.insert(id);
                    plan.refusals
                        .push((block.guest_pc, format!("{refusal}; split block")));
                    native_blocks += 1;
                    for successor in block.terminator.successors() {
                        if blocks.contains_key(&successor) && reached.insert(successor) {
                            pending.push(successor);
                        }
                    }
                    continue;
                };
                plan.refusals
                    .push((block.guest_pc, format!("{refusal}; {staged}; {split}")));
                let callout = shapes.callout(block, &cfg.exits).filter(|_| self.jit_mem);
                let Some(callout) = callout else {
                    plan.exits.insert(id, block.guest_pc);
                    continue;
                };
                let mut successors = vec![callout.next_target];
                successors.extend(callout.alt_target.map(|(_, target)| target));
                plan.callouts.insert(id, callout);
                successors
            } else {
                if let Some(refusal) = refusal {
                    plan.staged.insert(id);
                    plan.refusals
                        .push((block.guest_pc, format!("{refusal}; staged block")));
                } else if gains_by_staging(block) && shapes.staged(func, block).is_ok() {
                    plan.staged.insert(id);
                }
                native_blocks += usize::from(!block.ops.is_empty());
                block.terminator.successors()
            };
            for successor in successors {
                if blocks.contains_key(&successor) && reached.insert(successor) {
                    pending.push(successor);
                }
            }
        }
        for block in &func.blocks {
            if !reached.contains(&block.id) {
                plan.exits.insert(block.id, block.guest_pc);
            }
        }
        (native_blocks != 0).then_some(plan)
    }

    /// Blocks outside `exits` for which the usual lowerer calls the software
    /// bridge, and that run without a call as split blocks. `func` is an
    /// unoptimized graph.
    pub(super) fn jit_preferred_splits(
        &self,
        func: &SmirFunction,
        exits: &HashMap<BlockId, u64>,
    ) -> HashSet<BlockId> {
        if !X86_64Lowerer::host_splits_evex() {
            return HashSet::new();
        }
        let candidates: Vec<_> = func
            .blocks
            .iter()
            .filter(|block| !exits.contains_key(&block.id))
            .filter(|block| X86_64Lowerer::gains_by_splitting(func, block))
            .collect();
        if candidates.is_empty() {
            return HashSet::new();
        }
        let Some(shapes) = Shapes::new(func) else {
            return HashSet::new();
        };
        candidates
            .into_iter()
            .filter(|block| shapes.is_isolated(block))
            .filter(|block| self.jit_check_split(func, block).is_ok())
            .map(|block| block.id)
            .collect()
    }

    /// Check that `block` of the unoptimized `func` runs as a split block. The
    /// error names the reason why not.
    fn jit_check_split(&self, func: &SmirFunction, block: &SmirBlock) -> Result<(), String> {
        if !X86_64Lowerer::host_splits_evex() {
            return Err("host does not split".to_string());
        }
        let masked = jit_mxcsr_masks_all_exceptions(self.mxcsr);
        // The region takes MXCSR back from a host that changes its masks.
        if !masked && !x86_native_unmasked_mxcsr_supported() {
            return Err("unmasked-mxcsr".to_string());
        }
        let accesses_memory = X86_64Lowerer::check_split_block(func, block, masked)
            .map_err(|error| error.to_string())?;
        if accesses_memory && !self.jit_mem {
            return Err("memory accesses are disabled".to_string());
        }
        Ok(())
    }

    /// Name of the first gate that `block` fails when it is compiled alone.
    fn jit_block_refusal(&self, func: &SmirFunction, block: &SmirBlock) -> Option<String> {
        let mut single = SmirFunction::new(func.id, block.id, block.guest_pc);
        single.attrs = func.attrs;
        single.blocks.push(block.clone());
        let key = (block.id, block.guest_pc);
        if let Some(&insn) = func.x86_instruction_bytes.get(&key) {
            single.x86_instruction_bytes.insert(key, insn);
        }
        let exits = HashMap::new();
        let gate = self
            .jit_evaluate_native(&single, &exits, self.jit_mem)
            .err()?;
        if !cfg!(test) && !jit_bail_log() {
            return Some(gate.to_string());
        }
        // Diagnostics name the operations as well.
        let operations: Vec<_> = block
            .ops
            .iter()
            .map(|op| {
                let text = format!("{:?}", op.kind);
                let end = text.find(|c: char| !c.is_alphanumeric());
                text[..end.unwrap_or(text.len())].to_string()
            })
            .collect();
        let reason = if gate == "clobber-gate" {
            rax_smir_x86_64::admission::classify_rejection(&single, &exits, self.jit_mem)
        } else {
            String::new()
        };
        Some(format!("{gate}:{reason} [{}]", operations.join(" ")))
    }
}
