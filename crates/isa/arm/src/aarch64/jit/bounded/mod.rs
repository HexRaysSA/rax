//! Native instruction-sized regions for the software scheduler's budget-1 entry.
//!
//! No branch remains inside a region: both edges return through dispatcher exit
//! stubs. Entry checks precede native execution; register publication and exact
//! retirement follow success. Optimization sees only this instruction.

use super::words::{is_ordered_access, is_unprivileged_access, is_unprivileged_pair};
use super::*;
use crate::aarch64::execute::tags::is_tag_checked;
use rax_model_arm::aarch64::pauth_instruction::PauthInstruction;
use rax_smir::ir::ops::{OpKind, SmirOp};
use rax_smir::ir::types::{BlockId, FunctionId, SourceArch};
use rax_smir::ir::{SmirBlock, SmirFunction, Terminator};
use rax_smir::lift::arm::aarch64::Aarch64Lifter;
use rax_smir::lift::{ControlFlow, LiftContext, SmirLifter};
use rax_smir::lower::SmirLowerer;
#[cfg(target_arch = "aarch64")]
use rax_smir::lower::aarch64::Aarch64Lowerer;
use rax_smir::lower::aarch64::uses_aarch64_fp_trampoline;
#[cfg(target_arch = "x86_64")]
use rax_smir::lower::cross::arm::aarch64::x86_64::Aarch64X86_64Lowerer;
use rax_smir::optimize::{OptLevel, optimize_function};
#[cfg(target_arch = "aarch64")]
use rax_smir::runtime::admission::is_aarch64_native_clobber_safe_excluding;
#[cfg(target_arch = "x86_64")]
use rax_smir::runtime::admission::is_aarch64_x86_64_native_safe_excluding;
use rax_smir::runtime::executable_memory::ExecutableMemory;
use std::collections::HashMap;

/// Cached one-instruction regions and refusals per CPU before all are dropped.
const A64_JIT_BOUNDED_CACHE_CAP: usize = 16_384;

pub(super) struct InstructionGraph {
    pub(super) function: SmirFunction,
    pub(super) exits: HashMap<BlockId, u64>,
    pub(super) fp_access: rax_model_arm::common::fp_access::FpAccessRequirements,
    pub(super) fp_features: ArmFeatures,
}

#[cfg(test)]
mod fault_tests;

impl AArch64Cpu {
    /// Cold or ineligible instructions retain the precise interpreter frontier.
    /// Each attempted hot PC has an independent bounded-mode cache key. A self
    /// branch returns after one retirement rather than spinning inside native code.
    pub(in super::super) fn jit_step_bounded(&mut self) -> bool {
        if self.native_code_is_off()
            || self.aarch32.is_some()
            || self.fp_traps_enabled()
            || self.instruction_debug_armed()
        {
            return false;
        }
        use std::sync::OnceLock;
        static OFF: OnceLock<bool> = OnceLock::new();
        if *OFF.get_or_init(|| std::env::var_os("RAX_NO_JIT").is_some()) {
            return false;
        }
        // Existing EL0/system PAuth caches contain exactly one checked
        // instruction. Ordinary legacy regions must never enter a system step.
        let mut mode = self.jit_mode_tag();
        if let Some(Some(region)) = self.jit.cache.get(&(self.pc, mode))
            && region.pauth_instruction.is_some()
            && region.fp_access.permitted(self.fp_access_controls())
            && self.config.features.contains(region.fp_features)
        {
            return self.jit_run_bounded(&region.clone());
        }
        mode.bounded = true;
        let key = (self.pc, mode);
        if let Some(region) = self.jit.cache.get(&key).cloned() {
            return region.is_some_and(|region| self.jit_run_bounded(&region));
        }
        let hot = self.jit.hot.entry(self.pc).or_insert(0);
        *hot = hot.saturating_add(1);
        if *hot < A64_JIT_HOT_THRESHOLD {
            return false;
        }
        self.jit.hot.remove(&self.pc);
        self.clear_bounded_fetch_metadata();
        let fetch = self.read_instruction_word_with_pa(self.pc).ok();
        let region = fetch
            .and_then(|(raw, pa)| self.jit_compile_bounded_word(raw, pa))
            .map(std::sync::Arc::new);
        // Multi-block regions have their own limit and stay.
        if self.jit.cache.len() >= A64_JIT_BOUNDED_CACHE_CAP {
            self.jit.cache.clear();
            self.jit.hot.clear();
        }
        self.jit.cache.insert(key, region.clone());
        let Some(region) = region else {
            return false;
        };
        for &(_, page) in &region.source_pages {
            self.jit_register_code_page(page);
        }
        self.jit_run_bounded_inner(&region, fetch)
    }

    #[cfg(test)]
    fn jit_compile_bounded(&mut self) -> Option<JitRegion> {
        let (raw, pa) = self.read_instruction_word_with_pa(self.pc).ok()?;
        self.jit_compile_bounded_word(raw, pa)
    }

    fn jit_compile_bounded_word(&mut self, raw: u32, pa: u64) -> Option<JitRegion> {
        if PauthInstruction::decode(raw).is_some() {
            return self.jit_compile_pauth_instruction(raw);
        }
        let InstructionGraph {
            function,
            exits,
            fp_access,
            fp_features,
        } = self.lift_native_instruction(self.pc, raw)?;
        let allow_memory = self.execution.mem && !self.sp_alignment_enabled();
        let uses_memory = function
            .blocks
            .iter()
            .flat_map(|block| &block.ops)
            .any(|op| op.kind.reads_memory() || op.kind.writes_memory());
        #[cfg(target_arch = "aarch64")]
        let (entry_offset, code) = {
            if !is_aarch64_native_clobber_safe_excluding(&function, &exits, allow_memory) {
                return None;
            }
            let mut lowerer = Aarch64Lowerer::new();
            lowerer.set_native_exits(exits);
            lowerer.set_mem_helpers(allow_memory);
            let lowered = lowerer.lower_function(&function).ok()?;
            if !lowered.relocations.is_empty() {
                return None;
            }
            (lowered.entry_offset, lowerer.finalize().ok()?)
        };
        #[cfg(target_arch = "x86_64")]
        let (entry_offset, code) = {
            if !is_aarch64_x86_64_native_safe_excluding(&function, &exits, allow_memory) {
                return None;
            }
            let mut lowerer = Aarch64X86_64Lowerer::new();
            lowerer.set_native_exits(exits);
            lowerer.set_atomic_helpers(allow_memory);
            let lowered = lowerer.lower_function(&function).ok()?;
            if !lowered.relocations.is_empty() {
                return None;
            }
            (lowered.entry_offset, lowerer.finalize().ok()?)
        };
        let page = self.pc & !0xfff;
        Some(JitRegion {
            exec: ExecutableMemory::new(&code).ok()?,
            entry_offset,
            uses_fp: uses_aarch64_fp_trampoline(&function),
            fp_access,
            fp_features,
            uses_memory,
            source_pages: vec![(page, pa & !0xfff)],
            pauth_instruction: None,
            bounded_instruction: Some(raw),
        })
    }

    pub(super) fn lift_native_instruction(&self, pc: u64, raw: u32) -> Option<InstructionGraph> {
        if is_unprivileged_access(raw, self.current_el) || is_unprivileged_pair(raw) {
            return None;
        }
        // The operations of the lifter do not follow FIZ, AH and NEP, nor FZ16 on a host
        // that does not have it.
        if self.follows_alternate_controls(raw)
            || self.follows_half_controls(raw)
            || self.moves_alternate_controls(raw)
        {
            return None;
        }
        let mut context = LiftContext::new(SourceArch::Aarch64);
        context.aarch64_features = Some(self.config.features);
        let mut lifter = Aarch64Lifter::strict();
        lifter.set_alternate_fp(self.has_alternate_fp());
        let lifted = lifter
            .lift_insn(pc, &raw.to_le_bytes(), &mut context)
            .ok()?;
        let mut block = SmirBlock::new(BlockId(0), pc);
        block.ops = lifted.ops;
        let mut exits = HashMap::new();
        let mut exit = |pc| {
            let id = BlockId(exits.len() as u32 + 1);
            exits.insert(id, pc);
            id
        };
        block.terminator = match lifted.control_flow {
            ControlFlow::NextInsn | ControlFlow::Fallthrough => Terminator::Branch {
                target: exit(pc.wrapping_add(4)),
            },
            ControlFlow::Branch { target } | ControlFlow::DirectBranch(target) => {
                Terminator::Branch {
                    target: exit(target),
                }
            }
            ControlFlow::CondBranch {
                cond,
                target,
                fallthrough,
            } => {
                let value = context.alloc_vreg();
                let index = block.ops.len().checked_sub(1)?;
                block.ops.insert(
                    index,
                    SmirOp::new(
                        context.next_op_id(),
                        pc,
                        OpKind::TestCondition { dst: value, cond },
                    ),
                );
                Terminator::CondBranch {
                    cond: value,
                    true_target: exit(target),
                    false_target: exit(fallthrough),
                }
            }
            ControlFlow::CondBranchReg {
                cond,
                taken,
                not_taken,
            } => Terminator::CondBranch {
                cond,
                true_target: exit(taken),
                false_target: exit(not_taken),
            },
            // Calls, returns, system operations and indirect transfers retain
            // their existing interpreter semantics and architectural exits.
            _ => return None,
        };
        let mut function = SmirFunction::new(FunctionId(0), block.id, pc);
        function.attrs.preserve_interpreter_frontiers = true;
        // The interpreter repeats an instruction whose access was refused.
        function.attrs.precise_memory_exits = true;
        function.add_block(block);
        for (&id, &pc) in &exits {
            let mut frontier = SmirBlock::new(id, pc);
            frontier.terminator = Terminator::Return { values: vec![] };
            function.add_block(frontier);
        }
        let (fp_access, fp_features) =
            self.native_requirements(&function, pc, &raw.to_le_bytes())?;
        // The CPU owns entry and successful retirement for this one source
        // word. Remove framing only after its original feature requirements
        // have been captured, so O2 can fuse ordinary address calculations.
        for block in &mut function.blocks {
            if !exits.contains_key(&block.id) {
                rax_smir::ir::validate_aarch64_instructions(block).ok()?;
            }
            block.ops.retain(|op| {
                !matches!(
                    op.kind,
                    OpKind::ArmInstructionBegin { .. } | OpKind::ArmInstructionCommit { .. }
                )
            });
        }
        if std::env::var_os("RAX_JIT_NO_OPT").is_none() {
            optimize_function(&mut function, OptLevel::O2);
        }
        Some(InstructionGraph {
            function,
            exits,
            fp_access,
            fp_features,
        })
    }

    fn jit_run_bounded(&mut self, region: &JitRegion) -> bool {
        self.jit_run_bounded_inner(region, None)
    }

    pub(super) fn clear_bounded_fetch_metadata(&self) {
        self.tbi_tag.store(0, std::sync::atomic::Ordering::Relaxed);
        self.last_fault_level
            .store(0, std::sync::atomic::Ordering::Relaxed);
    }

    fn jit_run_bounded_inner(&mut self, region: &JitRegion, fetch: Option<(u32, u64)>) -> bool {
        if self.fp_traps_enabled() {
            return false;
        }
        if let Some(raw) = region.pauth_instruction {
            let pc = self.pc;
            self.jit.bounded_active = true;
            // LDRAA and LDRAB access memory.
            self.skips_tag_checks = !is_tag_checked(raw);
            let ran = self.jit_run_pauth_instruction(region, raw);
            self.skips_tag_checks = false;
            self.jit.bounded_active = false;
            if ran {
                self.last_instruction_size = 4;
                self.note_bounded_pc(pc);
            }
            return ran;
        }
        let Some(raw) = region.bounded_instruction else {
            return false;
        };
        if self.execution.native_fault.is_some()
            || self.breakpoints.contains(&self.pc)
            || !region.fp_access.permitted(self.fp_access_controls())
            || !self.config.features.contains(region.fp_features)
            || (region.uses_memory && self.sp_alignment_enabled())
        {
            return false;
        }
        let actual = fetch.or_else(|| {
            self.clear_bounded_fetch_metadata();
            self.read_instruction_word_with_pa(self.pc).ok()
        });
        let Some((_, pa)) = actual.filter(|(word, _)| *word == raw) else {
            for &(_, page) in &region.source_pages {
                self.jit_invalidate_code_page(page);
            }
            return false;
        };
        if self.check_instruction_entry(raw).is_err() || self.forbids_while_streaming(raw) {
            return false;
        }
        if region.source_pages.as_slice() != [(self.pc & !0xfff, pa & !0xfff)] {
            return false;
        }
        let pc = self.pc;
        let include_fp = region.uses_fp || region.uses_memory;
        let mut registers = self.jit_marshal_with_fp(include_fp);
        registers.ctx = self as *mut AArch64Cpu as u64;
        self.jit.bounded_active = true;
        self.jit.bounded_ordered = is_ordered_access(raw);
        // The callbacks deliver the faults of this instruction.
        self.skips_tag_checks = !is_tag_checked(raw);
        // SAFETY: The cached entry and FP mode come from the same lowering.
        // The CPU and marshalled helper state stay live until return.
        unsafe {
            #[cfg(target_arch = "aarch64")]
            if region.uses_fp {
                region
                    .exec
                    .run_aarch64_identity_fp(region.entry_offset, &mut registers);
            } else {
                region
                    .exec
                    .run_aarch64_identity(region.entry_offset, &mut registers);
            }
            #[cfg(target_arch = "x86_64")]
            region.exec.run_aarch64(region.entry_offset, &mut registers);
        }
        self.jit.bounded_active = false;
        self.jit.bounded_ordered = false;
        self.skips_tag_checks = false;
        self.jit.bounded_runs = self.jit.bounded_runs.wrapping_add(1);
        self.last_instruction_size = 4;
        if let Some(mut error) = self.execution.native_fault.take() {
            if let ArmError::MemoryError(info) = &mut error {
                self.retag_fault_address(info);
            }
            self.execution.native_fault = Some(error);
            // Helpers changed only memory and fault metadata. The CPU still
            // holds its original registers: discard partially completed loads
            // and writeback without replaying a completed store/device access.
        } else {
            self.jit_publish_with_fp(&registers, include_fp);
            self.btype = 0;
            self.insn_count = self.insn_count.wrapping_add(1);
            self.cycle_count = self.cycle_count.wrapping_add(1);
        }
        self.note_bounded_pc(pc);
        true
    }

    pub(super) fn note_bounded_pc(&mut self, pc: u64) {
        self.pc_ring[self.pc_ring_idx] = pc;
        self.pc_ring_idx = (self.pc_ring_idx + 1) % self.pc_ring.len();
    }

    #[cfg(any(test, feature = "test-instrumentation"))]
    pub fn bounded_native_runs(&self) -> u64 {
        self.jit.bounded_runs
    }
}
