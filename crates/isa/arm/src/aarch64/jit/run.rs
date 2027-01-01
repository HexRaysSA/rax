//! Unified multi-block AArch64 guest JIT execution engine:
//! - Pooled `Box<Aarch64GuestRegs>` (all helper pointers initialized once)
//! - Fast region chaining across `BL`/`BLR`/`BR`/`RET`/loops without
//!   re-marshalling: native code returns here at most 128 times per burst. Most
//!   regions branch to each other without returning, see `link`
//! - Cross-host (`x86_64` & `aarch64`), cross-OS (Linux/macOS/Windows) user-mode
//!   entry (`run_user_jit_burst`) with an exact instruction budget. The
//!   system-mode entry and the choice of region heads are in `entry`.

use std::sync::atomic::Ordering;
use std::sync::{Arc, OnceLock};

use super::callout::{rax_a64_access_callout, rax_a64_exec_fallback_insn};
use super::compile::MultiBlockRegion;
use super::exceptions::Refusal;
use super::fallback::{
    rax_a64_clear_excl, rax_a64_exclusive_pair, rax_a64_load_excl, rax_a64_pair_load,
    rax_a64_pair_store, rax_a64_pass_on_monitor, rax_a64_store_excl,
};
use super::helper::rax_a64_instruction_helper;
use super::interpreted::InterpretCause;
use super::memory::{
    rax_a64_atomic_rmw, rax_a64_cas, rax_a64_cas_pair, rax_a64_mem_load, rax_a64_mem_store,
};
use super::scattered::CHANGES_PER_REPORT;
use super::stats::JitActivity;
use super::vector_memory::{
    rax_a64_vec_load, rax_a64_vec_pair_load, rax_a64_vec_pair_store, rax_a64_vec_store,
};
use super::*;
use crate::aarch64::execute::math::mask_fpsr;
use crate::aarch64::{NUM_GPRS, NUM_SIMD_REGS};
use rax_smir::abi::aarch64::Aarch64GuestRegs;

/// Maximum entries from here into cached regions inside one marshalled burst.
const A64_JIT_MAX_CHAIN_HOPS: u32 = 128;
/// Maximum internal loop-backedge budget per region entry.
const A64_JIT_MAX_LOOP_BUDGET: u64 = 4096;

impl MultiBlockRegion {
    /// Run native code from the region on. `vectors` tells whether `registers`
    /// holds V0-V31, FPCR and FPSR, which a region with `uses_fp` requires.
    fn enter(&self, registers: &mut Aarch64GuestRegs, vectors: bool) {
        debug_assert!(vectors || !self.uses_fp);
        registers.vectors_live = u64::from(vectors);
        // SAFETY: Compilation records the entry and FP mode with the mapping.
        // Both burst paths keep the CPU and its helper state live until return.
        unsafe {
            #[cfg(target_arch = "x86_64")]
            self.exec.run_aarch64(self.entry_offset, registers);

            #[cfg(target_arch = "aarch64")]
            if vectors {
                self.exec
                    .run_aarch64_identity_fp(self.entry_offset, registers);
            } else {
                self.exec.run_aarch64_identity(self.entry_offset, registers);
            }
        }
    }
}

/// Outcome of one multi-block native burst.
pub struct JitBurstResult {
    /// Guest instructions that have executed. All of them have retired except
    /// those whose exception the burst has delivered.
    pub attempts: u64,
    /// Optional non-`Continue` exit or error produced by an inline fallback block.
    pub fallback_exit: Option<Result<CpuExit, ArmError>>,
    /// Native code stopped before the instruction at the PC because it cannot
    /// run it now: the access faults, or its address is not plain RAM.
    pub gave_up: bool,
}

/// Process-global kill switch `RAX_NO_JIT` (cached once).
pub(crate) fn a64_jit_globally_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| std::env::var_os("RAX_NO_JIT").is_none())
}

impl AArch64Cpu {
    /// Synchronize local JIT fast-TLB and native code caches against any peer
    /// PE's `TLBI *IS` or `IC *IS` broadcast epoch since the previous check.
    #[inline]
    pub(crate) fn sync_cluster_coherency(&mut self) {
        let Some((tlbi, ic_fast)) = self
            .cluster_coherency
            .as_ref()
            .map(|c| (c.tlbi_epoch(), c.ic_epoch()))
        else {
            return;
        };
        if tlbi != self.seen_tlbi_epoch {
            self.apply_tlbi_of_peers();
        }
        if ic_fast != self.seen_ic_epoch {
            let (ic, ic_page) = self
                .cluster_coherency
                .as_ref()
                .map(|c| c.ic_epoch_and_page())
                .unwrap_or((ic_fast, u64::MAX));
            let seen = std::mem::replace(&mut self.seen_ic_epoch, ic);
            self.jit_apply_remote_maintenance(seen, ic, ic_page);
        }
    }

    /// Return true unless `RAX_NO_JIT` is set in the environment.
    pub fn jit_burst_globally_enabled() -> bool {
        a64_jit_globally_enabled()
    }

    /// Allocate one reusable `Box<Aarch64GuestRegs>` with all constant runtime
    /// callback pointers initialized once.
    #[cold]
    fn new_pooled_guest_regs() -> Box<Aarch64GuestRegs> {
        let mut gr = Box::new(Aarch64GuestRegs::default());
        gr.load_fn = rax_a64_mem_load as usize as u64;
        gr.store_fn = rax_a64_mem_store as usize as u64;
        gr.vec_load_fn = rax_a64_vec_load as usize as u64;
        gr.vec_store_fn = rax_a64_vec_store as usize as u64;
        gr.atomic_rmw_fn = rax_a64_atomic_rmw as usize as u64;
        gr.cas_fn = rax_a64_cas as usize as u64;
        gr.cas_pair_fn = rax_a64_cas_pair as usize as u64;
        gr.fp_op_fn = rax_smir_interpreter::runtime::aarch64_x86_fp_helper as usize as u64;
        gr.simd_op_fn = rax_smir_interpreter::runtime::aarch64_x86_simd_helper as usize as u64;
        gr.insn_fallback_fn = rax_a64_exec_fallback_insn as usize as u64;
        gr.pair_load_fn = rax_a64_pair_load as usize as u64;
        gr.pair_store_fn = rax_a64_pair_store as usize as u64;
        gr.vec_pair_load_fn = rax_a64_vec_pair_load as usize as u64;
        gr.vec_pair_store_fn = rax_a64_vec_pair_store as usize as u64;
        gr.load_excl_fn = rax_a64_load_excl as usize as u64;
        gr.store_excl_fn = rax_a64_store_excl as usize as u64;
        gr.exclusive_pair_fn = rax_a64_exclusive_pair as usize as u64;
        gr.clear_excl_fn = rax_a64_clear_excl as usize as u64;
        gr.pass_on_monitor_fn = rax_a64_pass_on_monitor as usize as u64;
        gr.access_callout_fn = rax_a64_access_callout as usize as u64;
        gr.instruction_helper_fn = rax_a64_instruction_helper as usize as u64;
        gr.page_changes_left = CHANGES_PER_REPORT;
        gr
    }

    /// Whether the code of `region` still maps to the frames it was read from.
    /// Costs one comparison while no translation has changed. With
    /// `verify_bytes`, as when a user-mode slice starts, a changed translation
    /// also compares the instructions, because other threads and shared mappings
    /// write code without telling this CPU. So can an embedder between two steps.
    fn validate_multi_region_pages(&self, region: &MultiBlockRegion, verify_bytes: bool) -> bool {
        let generation = self.jit.mapping_generation(region.entry_pc);
        if region.validated_generation.load(Ordering::Relaxed) == generation {
            return true;
        }
        let verify_bytes = verify_bytes || self.jit.has_unreported_stores;
        if !self.jit_source_is_current(&region.source, verify_bytes) {
            return false;
        }
        region
            .validated_generation
            .store(generation, Ordering::Relaxed);
        true
    }

    /// Whether `region`, which is for the current mode, may run with the stack
    /// pointer `sp`. A misaligned SP goes to the interpreter if the region
    /// accesses memory through it, so that the access takes its SP alignment
    /// fault.
    #[inline]
    pub(super) fn jit_stack_allows(&self, region: &MultiBlockRegion, sp: u64) -> bool {
        !region.needs_aligned_sp || sp & 15 == 0
    }

    /// Look up a cached multi-block region for `(pc, current_mode)`.
    pub(crate) fn jit_lookup_multi(
        &mut self,
        pc: u64,
        mode: JitModeTag,
        verify_bytes: bool,
    ) -> Option<Arc<MultiBlockRegion>> {
        let region = self.jit.multi_cache.get(&(pc, mode))?.clone();
        if let Some((low, high)) = self.pc_bounds
            && !region.source.is_within(low, high)
        {
            // The next region here respects the bounds.
            self.jit.multi_cache.remove(&(pc, mode));
            return None;
        }
        if !region.fp_access.permitted(self.fp_access_controls())
            || !self.jit_stack_allows(&region, self.current_sp())
        {
            return None;
        }
        if !self.validate_multi_region_pages(&region, verify_bytes) {
            self.jit.multi_cache.remove(&(pc, mode));
            self.jit_forget_translation(mode, &region.code);
            return None;
        }
        Some(region)
    }

    /// Directly try to compile & execute one multi-block region at `self.pc`
    /// (for tests and immediate hot promotion). Returns exact retired count.
    pub fn jit_try_multi_block(&mut self, budget: u64) -> u64 {
        if budget == 0 || !a64_jit_globally_enabled() || self.native_code_is_off() {
            return 0;
        }
        let _caches = self.jit_open_caches();
        self.jit_drain_smc();
        let mode = self.jit_mode_tag();
        let pc = self.pc;
        let region = self
            .jit_lookup_multi(pc, mode, false)
            .or_else(|| self.jit_promote_head(mode));
        let Some(region) = region else {
            return 0;
        };
        if budget < region.max_slice_insns || !self.jit_stack_allows(&region, self.current_sp()) {
            return 0;
        }
        self.jit_run_fast_chain(region, budget, false).attempts
    }

    /// Execute one single native pass of `region` (used by `verify.rs`).
    pub(super) fn jit_run_single_region_native(
        &mut self,
        region: &Arc<MultiBlockRegion>,
        loop_budget: u64,
        retirement_budget: u64,
        user_mode: bool,
        allow_fast_tlb: bool,
    ) -> JitBurstResult {
        let mut gr = self
            .jit
            .guest_regs_pool
            .take()
            .unwrap_or_else(Self::new_pooled_guest_regs);
        self.marshal_into_pooled(&mut gr, region.uses_fp);
        gr.ctx = (self as *mut AArch64Cpu) as u64;
        gr.loop_budget = loop_budget.max(1);
        gr.exit_request_ptr = self.kick.bits_ptr() as u64;
        gr.allow_retirement(
            retirement_budget,
            region.max_slice_insns,
            self.kick.is_pending(),
        );
        gr.jump_table_ptr = self.jit.links.no_links();
        gr.exit_flags = 0;
        gr.exit_reason = 0;
        gr.typed_link = 0;
        self.jit.multi_block_active = true;
        self.jit.multi_block_user_mode = user_mode;
        self.jit.native_fp = region.uses_fp;
        self.jit.fallback_exit = None;
        self.jit_arm_fast_tlb(&mut gr, allow_fast_tlb);
        // The interpreter repeats this run with the monitor of the memory system.
        gr.exclusive_monitor_ptr = 0;
        self.jit_select_pauth_results(&mut gr);
        self.jit_close_levels();
        self.jit_provide_mode_links(false);
        let branch_type = std::mem::take(&mut self.btype);

        region.enter(&mut gr, region.uses_fp);
        self.jit_remove_branch_tag(&region, &mut gr);

        self.jit.multi_block_active = false;
        let fallback_exit = self.jit.fallback_exit.take();
        let mut retired = gr.retired_count;
        let gave_up = gr.exit_reason == Aarch64GuestRegs::EXIT_REASON_FAULT;
        if gave_up {
            retired = retired.saturating_add(region.block_prefix_insns(gr.pc));
        }

        self.jit_publish_with_fp(&gr, region.uses_fp);
        self.insn_count = self.insn_count.wrapping_add(retired);
        self.cycle_count = self.cycle_count.wrapping_add(retired);
        if retired > 0 {
            self.jit.bounded_runs = self.jit.bounded_runs.wrapping_add(1);
            // The target of a branch inside the region may not have executed.
            if gr.typed_link >> 2 == retired {
                self.btype = (gr.typed_link & 0b11) as u8;
            }
        } else {
            self.btype = branch_type;
        }
        self.jit.guest_regs_pool = Some(gr);

        JitBurstResult {
            attempts: retired,
            fallback_exit,
            gave_up,
        }
    }

    /// Marshal live architectural registers into a pooled `Aarch64GuestRegs`.
    #[inline]
    fn marshal_into_pooled(&self, gr: &mut Aarch64GuestRegs, include_fp: bool) {
        gr.x[..NUM_GPRS].copy_from_slice(&self.x);
        gr.sp = self.current_sp();
        gr.pc = self.pc;
        gr.nzcv = ((self.nzcv as u64) & 0xF) << 28;
        if include_fp {
            gr.fpcr = self.native_fpcr();
            gr.fpsr = mask_fpsr(self.fpsr) as u64;
            for i in 0..NUM_SIMD_REGS {
                gr.v[2 * i] = self.v[i] as u64;
                gr.v[2 * i + 1] = (self.v[i] >> 64) as u64;
            }
        }
    }

    /// Remove an ignored top byte from the PC after `region`, as a branch to a
    /// register does. Native code stores the register itself. Other exits stay
    /// within reach of the region, whose address has no such byte.
    #[inline]
    fn jit_remove_branch_tag(&self, region: &MultiBlockRegion, gr: &mut Aarch64GuestRegs) {
        if (gr.pc ^ region.entry_pc) >> 55 != 0 {
            gr.pc = self.pauth_controls().branch_address(gr.pc);
        }
    }

    /// Provide what native code needs besides the registers and what depends on
    /// the exception level: the TLBs, the exclusive monitor and the results of
    /// pointer authentication.
    pub(super) fn jit_provide_for_level(&mut self, gr: &mut Aarch64GuestRegs) {
        self.jit_arm_fast_tlb(gr, true);
        self.jit_provide_monitor(gr);
        self.jit_select_pauth_results(gr);
    }

    /// Whether a burst may go on at `pc`: it is within the bounds, and
    /// PSTATE.BTYPE permits the branch to it.
    fn jit_burst_may_reach(&self, pc: u64) -> bool {
        self.pc_bounds
            .is_none_or(|(low, high)| low <= pc && pc < high)
            && self.jit_branch_may_land(pc)
    }

    /// [`Self::jit_run_burst`] up to the first instruction that native code
    /// refuses.
    pub(super) fn jit_run_fast_chain(
        &mut self,
        initial: Arc<MultiBlockRegion>,
        max_insns: u64,
        user_mode: bool,
    ) -> JitBurstResult {
        let mode = self.jit_mode_tag();
        self.jit_run_burst(initial, mode, max_insns, user_mode, Refusal::EndsBurst)
    }

    /// Fast region chaining executor: runs up to `A64_JIT_MAX_CHAIN_HOPS`
    /// consecutive cached multi-block regions in one marshalled burst without
    /// re-marshalling `Aarch64GuestRegs` between `BL`/`BLR`/`BR`/`RET`/branches.
    /// `mode` is that of the CPU, for which `initial` has been found.
    pub(super) fn jit_run_burst(
        &mut self,
        initial: Arc<MultiBlockRegion>,
        mut mode: JitModeTag,
        max_insns: u64,
        user_mode: bool,
        refusal: Refusal,
    ) -> JitBurstResult {
        if !user_mode {
            self.jit_poll_interrupts();
        }
        if self.jit_verifies_run() {
            return self.jit_run_region_verified(&initial, user_mode);
        }

        let burst_started = self.jit_timer();
        let fallbacks_before = self.jit.stats.as_ref().map(|s| s.fallback_instructions);
        let mut gr = self
            .jit
            .guest_regs_pool
            .take()
            .unwrap_or_else(Self::new_pooled_guest_regs);
        let mut fp_marshalled = initial.uses_fp;
        self.marshal_into_pooled(&mut gr, fp_marshalled);
        gr.ctx = (self as *mut AArch64Cpu) as u64;

        self.jit.multi_block_active = true;
        self.jit.multi_block_user_mode = user_mode;
        self.jit.fallback_exit = None;

        self.jit_provide_for_level(&mut gr);
        self.jit.links.start_burst();

        let mut region = initial;
        // Native code compares the budget as a signed number.
        let mut remaining = max_insns.min(i64::MAX as u64);
        let mut attempts = 0u64;
        let mut hops = 0u32;
        let mut gave_up = false;
        let mut has_changed_level = false;
        let mut levels_are_prepared = false;

        loop {
            if remaining < region.max_slice_insns {
                break;
            }
            if region.uses_fp && !fp_marshalled {
                levels_are_prepared = false;
                gr.fpcr = self.native_fpcr();
                gr.fpsr = mask_fpsr(self.fpsr) as u64;
                for i in 0..NUM_SIMD_REGS {
                    gr.v[2 * i] = self.v[i] as u64;
                    gr.v[2 * i + 1] = (self.v[i] >> 64) as u64;
                }
                fp_marshalled = true;
            }
            self.jit.native_fp = fp_marshalled;
            if !levels_are_prepared {
                self.jit_open_levels();
                levels_are_prepared = true;
            }
            let loop_budget =
                (remaining / region.max_slice_insns).clamp(1, A64_JIT_MAX_LOOP_BUDGET);
            gr.loop_budget = loop_budget;
            gr.exit_request_ptr = self.kick.bits_ptr() as u64;
            gr.allow_retirement(remaining, region.max_slice_insns, self.kick.is_pending());
            // Regions without FP or SIMD instructions preserve that state, so
            // they may branch to those with some once it is there.
            gr.jump_table_ptr = self.jit_link_region(&region, fp_marshalled, mode);
            gr.exit_flags = 0;
            gr.exit_reason = 0;
            gr.typed_link = 0;
            // A region starts where the branch type permits it. Native code sets
            // a new one when it leaves by `BR` or `BLR`.
            let branch_type = std::mem::take(&mut self.btype);
            let level_changes = self.jit_level_changes();

            let entered = self.jit_timer();
            region.enter(&mut gr, fp_marshalled);
            self.jit.lose_host_monitor();
            if gr.exit_flags & Aarch64GuestRegs::EXIT_MONITOR_LOST != 0 {
                self.set_event();
            }
            self.jit_charge(JitActivity::Native, entered);
            self.jit_remove_branch_tag(&region, &mut gr);
            self.jit_count(|stats| stats.count_return(gr.pc, gr.exit_reason));
            let level_changes = self.jit_level_changes() - level_changes;
            if level_changes != 0 || self.is_streaming() != mode.streaming {
                has_changed_level |= level_changes != 0;
                self.pc = gr.pc;
                mode = self.jit_mode_tag();
                self.jit_count(|stats| stats.level_changes += level_changes);
            }

            let mut retired = gr.retired_count;
            if gr.exit_reason == Aarch64GuestRegs::EXIT_REASON_FAULT {
                retired = retired.saturating_add(region.block_prefix_insns(gr.pc));
            }
            // An instruction that has not executed still sees the type of the
            // branch to it.
            if retired == 0 {
                self.btype = branch_type;
            } else if gr.typed_link >> 2 == retired {
                self.btype = (gr.typed_link & 0b11) as u8;
            }
            self.insn_count = self.insn_count.wrapping_add(retired);
            self.cycle_count = self.cycle_count.wrapping_add(retired);
            attempts = attempts.saturating_add(retired);
            remaining = remaining.saturating_sub(retired);
            hops += 1;
            if let Some(clock) = &mut self.jit.burst_clock {
                clock.attempts = attempts;
            }
            self.jit_look_at_page_changes(&mut gr);

            let is_refused = gr.exit_reason == Aarch64GuestRegs::EXIT_REASON_FAULT;
            let has_faulted = matches!(self.jit.fallback_exit, Some(Err(_)));
            gave_up = is_refused;
            let needs_interpreter = match refusal {
                Refusal::EndsBurst => false,
                Refusal::IsExecuted => is_refused || has_faulted,
                Refusal::IsExecutedExceptFaults => is_refused,
            };

            // Stop chaining on fault, fallback bail/exit, SMC, budget exhaustion,
            // zero forward progress, or hop limit.
            if self.jit.stale_code.is_pending()
                || self.kick.is_pending()
                || hops >= A64_JIT_MAX_CHAIN_HOPS
                || remaining == 0
                || !needs_interpreter
                    && (self.jit.fallback_exit.is_some()
                        || retired == 0
                        || matches!(
                            gr.exit_reason,
                            Aarch64GuestRegs::EXIT_REASON_FAULT
                                | Aarch64GuestRegs::EXIT_REASON_FALLBACK_BAIL
                                | Aarch64GuestRegs::EXIT_REASON_BUDGET
                        ))
            {
                break;
            }

            let mut found = None;
            let interpreted = if needs_interpreter {
                gave_up = false;
                let finished = self.jit_finish_refused(&mut gr, fp_marshalled, refusal);
                if finished.is_none() {
                    break;
                }
                finished
            } else if !self.jit_burst_may_reach(gr.pc) {
                break;
            } else {
                found = self.jit.multi_cache.get(&(gr.pc, mode)).cloned();
                let changed = if found.is_none() {
                    self.jit_change_level(&mut gr)
                } else {
                    None
                };
                has_changed_level |= changed.is_some() && !user_mode;
                changed
            };
            if let Some(continues) = interpreted {
                attempts += 1;
                remaining -= 1;
                if let Some(clock) = &mut self.jit.burst_clock {
                    clock.attempts = attempts;
                }
                if !continues {
                    break;
                }
                mode = self.jit_mode_tag();
                self.jit_provide_for_level(&mut gr);
                levels_are_prepared = false;
                if !self.jit_burst_may_reach(gr.pc) {
                    break;
                }
                found = self.jit.multi_cache.get(&(gr.pc, mode)).cloned();
            }
            let Some(next) = found else {
                break;
            };
            if let Some((low, high)) = self.pc_bounds
                && !next.source.is_within(low, high)
            {
                break;
            }
            if remaining < next.max_slice_insns
                || !self.jit_stack_allows(&next, gr.sp)
                || !mode.permits(next.fp_access)
                || !self.validate_multi_region_pages(&next, user_mode)
            {
                break;
            }
            region = next;
        }

        self.jit.multi_block_active = false;
        self.jit_end_levels(has_changed_level);
        let fallback_exit = self.jit.fallback_exit.take();
        self.jit_publish_with_fp(&gr, fp_marshalled);
        if attempts > 0 {
            self.jit.bounded_runs = self.jit.bounded_runs.wrapping_add(1);
        }
        self.jit.guest_regs_pool = Some(gr);
        self.jit_charge(JitActivity::Burst, burst_started);
        self.jit_count(|stats| {
            let fallbacks = stats.fallback_instructions - fallbacks_before.unwrap_or(0);
            stats.native_instructions += attempts.saturating_sub(fallbacks);
            stats.bursts += 1;
            stats.hops += u64::from(hops);
        });

        JitBurstResult {
            attempts,
            fallback_exit,
            gave_up,
        }
    }

    /// User-mode multi-instruction JIT burst entry called from `A64UserCpu::run_inner()`.
    ///
    /// Returns `Some((retired, optional_fallback_exit))` if the JIT executed >= 1
    /// instruction or produced a fallback exit/fault; returns `None` to let the
    /// caller step 1 instruction directly.
    pub fn run_user_jit_burst(
        &mut self,
        budget: u64,
        sampled_jump: bool,
    ) -> Option<(u64, Option<Result<CpuExit, ArmError>>)> {
        if !a64_jit_globally_enabled() {
            return None;
        }
        if budget <= 1 || !self.jit_state_allows_entry() {
            self.jit_count_cause(if budget <= 1 {
                InterpretCause::Budget
            } else {
                InterpretCause::State
            });
            return None;
        }
        self.jit_drain_smc();
        let pc = self.pc;
        let mode = self.jit_mode_tag();
        let region = self.jit_lookup_multi(pc, mode, true).or_else(|| {
            if sampled_jump {
                self.jit_sample_multi_target(pc);
                self.jit_lookup_multi(pc, mode, true)
            } else {
                None
            }
        });
        let Some(region) = region.filter(|region| budget >= region.max_slice_insns) else {
            self.jit_count_refusal(mode, budget);
            return None;
        };
        let res = self.with_direct_stores(|cpu| cpu.jit_run_fast_chain(region, budget, true));
        if res.gave_up {
            let pc = self.pc;
            self.jit_count(|stats| stats.given_up = Some(pc));
        }
        if res.attempts == 0 && res.fallback_exit.is_none() {
            self.jit_count_refusal(mode, budget);
            return None;
        }
        // Without `Refusal::IsExecuted`, every attempt has retired.
        Some((res.attempts, res.fallback_exit))
    }
}
