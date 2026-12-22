//! Unified multi-block AArch64 guest JIT execution engine:
//! - Pooled `Box<Aarch64GuestRegs>` (all helper pointers initialized once)
//! - Fast region chaining (up to 128 consecutive cached regions per burst
//!   across `BL`/`BLR`/`BR`/`RET`/loops without re-marshalling)
//! - Hotness sampling (backward edges & non-sequential forward targets) with
//!   ineligible-head SMC-aware memoization
//! - Cross-host (`x86_64` & `aarch64`), cross-OS (Linux/macOS/Windows) system
//!   mode (`step_system_jit_burst`) and user mode (`run_user_jit_burst`) entry
//!   points with exact instruction-budget and system-timer deadline clamping.

use std::sync::atomic::Ordering;
use std::sync::{Arc, OnceLock};

use super::compile::{A64_JIT_INELIGIBLE_CAP, A64_JIT_MULTI_CACHE_CAP, MultiBlockRegion};
use super::fallback::{
    rax_a64_clear_excl, rax_a64_exec_fallback_insn, rax_a64_load_excl, rax_a64_pair_load,
    rax_a64_pair_store, rax_a64_store_excl,
};
use super::memory::{
    rax_a64_atomic_rmw, rax_a64_cas, rax_a64_cas_pair, rax_a64_mem_load, rax_a64_mem_store,
};
use super::vector_memory::{
    rax_a64_vec_load, rax_a64_vec_pair_load, rax_a64_vec_pair_store, rax_a64_vec_store,
};
use super::verify::jit_verify_enabled;
use super::*;
use crate::aarch64::execute::math::{mask_fpcr, mask_fpsr};
use crate::aarch64::system::SystemPreparation;
use crate::aarch64::{NUM_GPRS, NUM_SIMD_REGS};
use rax_smir::abi::aarch64::Aarch64GuestRegs;

/// Maximum consecutive cached regions chained inside one marshalled burst.
const A64_JIT_MAX_CHAIN_HOPS: u32 = 128;
/// Maximum internal loop-backedge budget per region entry.
const A64_JIT_MAX_LOOP_BUDGET: u64 = 4096;
/// Promotion threshold for non-sequential forward jump/call targets.
const A64_JIT_FORWARD_HOT_THRESHOLD: u32 = 16;

impl MultiBlockRegion {
    fn enter(&self, registers: &mut Aarch64GuestRegs) {
        // SAFETY: Compilation records the entry and FP mode with the mapping.
        // Both burst paths keep the CPU and its helper state live until return.
        unsafe {
            #[cfg(target_arch = "x86_64")]
            self.exec.run_aarch64(self.entry_offset, registers);

            #[cfg(target_arch = "aarch64")]
            if self.uses_fp {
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
    /// Exact number of guest instructions retired natively (plus fallback steps).
    pub retired: u64,
    /// Optional non-`Continue` exit or error produced by an inline fallback block.
    pub fallback_exit: Option<Result<CpuExit, ArmError>>,
}

/// Process-global kill switch `RAX_NO_JIT` (cached once).
pub(crate) fn a64_jit_globally_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| std::env::var_os("RAX_NO_JIT").is_none())
}

fn a64_hot_threshold() -> u32 {
    static THRESHOLD: OnceLock<u32> = OnceLock::new();
    *THRESHOLD.get_or_init(|| {
        std::env::var("RAX_A64_JIT_HOT_THRESHOLD")
            .or_else(|_| std::env::var("RAX_A64_JIT_SLICE_HOT_THRESHOLD"))
            .ok()
            .and_then(|v| v.parse::<u32>().ok())
            .filter(|&v| v != 0)
            .unwrap_or(A64_JIT_HOT_THRESHOLD)
    })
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
            self.seen_tlbi_epoch = tlbi;
            self.invalidate_jit_fast_tlb();
        }
        if ic_fast != self.seen_ic_epoch {
            let (ic, ic_page) = self
                .cluster_coherency
                .as_ref()
                .map(|c| c.ic_epoch_and_page())
                .unwrap_or((ic_fast, u64::MAX));
            let delta = ic.wrapping_sub(self.seen_ic_epoch);
            self.seen_ic_epoch = ic;
            // If exactly one targeted `IC IVAU` arrived for a page that holds
            // no compiled regions on this PE, skip flushing our kernel JIT cache.
            let skip_flush = delta == 1
                && ic_page != u64::MAX
                && !self.jit.code_pages.contains(&ic_page)
                && !self
                    .jit
                    .code_pages
                    .contains(&(self.effective_data_address(ic_page, self.current_el) & !0xFFF));
            if !skip_flush {
                self.jit.smc_dirty = true;
                self.jit.multi_cache.clear();
                self.jit.multi_hot.clear();
                self.jit.ineligible.clear();
                self.invalidate_jit_fast_tlb();
            }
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
        gr.clear_excl_fn = rax_a64_clear_excl as usize as u64;
        gr
    }

    /// Check whether `region`'s source pages still map to the same executable
    /// physical frames. Uses an O(1) `mmu_gen` fast path when no translation
    /// invalidation occurred since the last check. When `verify_bytes` is true
    /// (user-mode slice re-entry), also compares `region.source_bytes` against
    /// live host RAM so out-of-band / shared-memory code writes without a local
    /// `code_epoch` bump are detected immediately.
    fn validate_multi_region_pages(&self, region: &MultiBlockRegion, verify_bytes: bool) -> bool {
        let cur_gen = self.jit.mmu_gen;
        if cur_gen != 0 && region.validated_mmu_gen.load(Ordering::Relaxed) == cur_gen {
            return true;
        }
        for &(va, pa) in &region.source_pages {
            if self.translate_address(va, false, true).ok() != Some(pa) {
                return false;
            }
        }
        if verify_bytes && !region.source_bytes.is_empty() {
            let mut offset = 0usize;
            let total = region.source_bytes.len();
            while offset < total {
                let cur = region.entry_pc.wrapping_add(offset as u64);
                let va_page = cur & !0xfff;
                let page_off = (cur & 0xfff) as usize;
                let chunk_len = (4096 - page_off).min(total - offset);
                let Ok(pa_page) = self.translate_address(va_page, false, true) else {
                    return false;
                };
                let Some(host_ptr) = self.memory.jit_ram_page_host_ptr(pa_page & !0xfff, false)
                else {
                    return false;
                };
                // SAFETY: `jit_ram_page_host_ptr` guarantees a valid 4 KiB host RAM
                // page slice, and `page_off + chunk_len <= 4096`.
                let live = unsafe { std::slice::from_raw_parts(host_ptr.add(page_off), chunk_len) };
                if live != &region.source_bytes[offset..offset + chunk_len] {
                    return false;
                }
                offset += chunk_len;
            }
        }
        if cur_gen != 0 {
            region.validated_mmu_gen.store(cur_gen, Ordering::Relaxed);
        }
        true
    }

    /// Look up a cached multi-block region for `(pc, current_mode)`.
    pub(crate) fn jit_lookup_multi(
        &mut self,
        pc: u64,
        mode: JitModeTag,
        verify_bytes: bool,
    ) -> Option<Arc<MultiBlockRegion>> {
        let region = self.jit.multi_cache.get(&(pc, mode))?.clone();
        if let Some((lo, hi)) = self.pc_bounds {
            let end = region
                .entry_pc
                .saturating_add(region.source_bytes.len() as u64);
            if region.entry_pc < lo || end > hi {
                return None;
            }
        }
        if !region.fp_access.permitted(self.fp_access_controls())
            || !self.config.features.contains(region.fp_features)
            || (region.uses_memory && self.sp_alignment_enabled())
        {
            return None;
        }
        if !self.validate_multi_region_pages(&region, verify_bytes) {
            self.jit.multi_cache.remove(&(pc, mode));
            self.jit.translations.remove(&(pc, mode.policy_bits()));
            return None;
        }
        Some(region)
    }

    /// Sample a non-sequential branch or loop backedge and promote hot heads to
    /// the multi-block native cache.
    pub fn jit_sample_multi_target(&mut self, pc_before: u64) {
        if !a64_jit_globally_enabled()
            || self.execution.disabled
            || self.aarch32.is_some()
            || self.il
            || self.fp_traps_enabled()
            || self.instruction_debug_armed()
        {
            return;
        }
        let head = self.pc;
        let threshold = if head <= pc_before {
            a64_hot_threshold()
        } else if head > pc_before.saturating_add(4) {
            A64_JIT_FORWARD_HOT_THRESHOLD
        } else {
            return;
        };
        let mode = self.jit_mode_tag();
        if self.jit.multi_cache.contains_key(&(head, mode)) {
            return;
        }
        if let Some(&snap) = self.jit.ineligible.get(&(head, mode))
            && self.jit_code_snapshot(head) == snap
        {
            return;
        }
        let count = {
            if self.jit.multi_hot.len() >= A64_JIT_INELIGIBLE_CAP
                && !self.jit.multi_hot.contains_key(&head)
            {
                self.jit.multi_hot.clear();
            }
            let c = self.jit.multi_hot.entry(head).or_insert(0);
            *c = c.saturating_add(1);
            *c
        };
        if count < threshold {
            return;
        }
        self.jit.multi_hot.remove(&head);
        self.jit_promote_head(head, mode);
    }

    /// Compile and cache (or memoize-ineligible) the multi-block region at `head`.
    fn jit_promote_head(&mut self, head: u64, mode: JitModeTag) -> Option<Arc<MultiBlockRegion>> {
        if let Some(region) = self.jit_compile_multi_block() {
            if self.jit.multi_cache.len() >= A64_JIT_MULTI_CACHE_CAP {
                self.jit.multi_cache.clear();
            }
            self.jit
                .multi_cache
                .insert((head, mode), Arc::clone(&region));
            self.jit.ineligible.remove(&(head, mode));
            Some(region)
        } else {
            if self.jit.ineligible.len() >= A64_JIT_INELIGIBLE_CAP {
                self.jit.ineligible.clear();
            }
            let snap = self.jit_code_snapshot(head);
            self.jit.ineligible.insert((head, mode), snap);
            None
        }
    }

    /// Directly try to compile & execute one multi-block region at `self.pc`
    /// (for tests and immediate hot promotion). Returns exact retired count.
    pub fn jit_try_multi_block(&mut self, budget: u64) -> u64 {
        if budget == 0 || !a64_jit_globally_enabled() || self.execution.disabled {
            return 0;
        }
        self.jit_drain_smc();
        let mode = self.jit_mode_tag();
        let pc = self.pc;
        let region = self
            .jit_lookup_multi(pc, mode, false)
            .or_else(|| self.jit_promote_head(pc, mode));
        let Some(region) = region else {
            return 0;
        };
        if budget < region.max_slice_insns {
            return 0;
        }
        self.jit_run_fast_chain(region, budget, false).retired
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
        gr.retired_count = 0;
        gr.retirement_budget = retirement_budget;
        gr.exit_flags = 0;
        gr.exit_reason = 0;
        self.jit.multi_block_active = true;
        self.jit.multi_block_user_mode = user_mode;
        self.jit.fallback_exit = None;
        if allow_fast_tlb && self.jit_fast_tlb_allowed() {
            gr.read_tlb_ptr = self.jit.fast_tlb.read_ptr();
            // In SMP clusters, route stores through `rax_a64_mem_store` so
            // every write clears remote exclusive reservations and tracks SMC.
            gr.write_tlb_ptr = if self.is_smp() {
                0
            } else {
                self.jit.fast_tlb.write_ptr()
            };
        } else {
            gr.read_tlb_ptr = 0;
            gr.write_tlb_ptr = 0;
        }

        region.enter(&mut gr);

        self.jit.multi_block_active = false;
        let fallback_exit = self.jit.fallback_exit.take();
        let mut retired = gr.retired_count;
        if gr.exit_reason == Aarch64GuestRegs::EXIT_REASON_FAULT {
            retired = retired.saturating_add(region.block_prefix_insns(gr.pc));
        }

        self.jit_publish_with_fp(&gr, region.uses_fp);
        self.insn_count = self.insn_count.wrapping_add(retired);
        self.cycle_count = self.cycle_count.wrapping_add(retired);
        if retired > 0 {
            self.jit.bounded_runs = self.jit.bounded_runs.wrapping_add(1);
        }
        self.jit.guest_regs_pool = Some(gr);

        JitBurstResult {
            retired,
            fallback_exit,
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
            gr.fpcr = mask_fpcr(self.fpcr) as u64;
            gr.fpsr = mask_fpsr(self.fpsr) as u64;
            for i in 0..NUM_SIMD_REGS {
                gr.v[2 * i] = self.v[i] as u64;
                gr.v[2 * i + 1] = (self.v[i] >> 64) as u64;
            }
        }
    }

    /// Fast region chaining executor: runs up to `A64_JIT_MAX_CHAIN_HOPS`
    /// consecutive cached multi-block regions in one marshalled burst without
    /// re-marshalling `Aarch64GuestRegs` between `BL`/`BLR`/`BR`/`RET`/branches.
    pub(super) fn jit_run_fast_chain(
        &mut self,
        initial: Arc<MultiBlockRegion>,
        max_insns: u64,
        user_mode: bool,
    ) -> JitBurstResult {
        if jit_verify_enabled() {
            return self.jit_run_region_verified(&initial, user_mode);
        }

        let mut gr = self
            .jit
            .guest_regs_pool
            .take()
            .unwrap_or_else(Self::new_pooled_guest_regs);
        let mut fp_marshalled = initial.uses_fp;
        self.marshal_into_pooled(&mut gr, fp_marshalled);
        gr.ctx = (self as *mut AArch64Cpu) as u64;

        let mode = self.jit_mode_tag();
        let sp_align = self.sp_alignment_enabled();
        let fp_ctrls = self.fp_access_controls();

        self.jit.multi_block_active = true;
        self.jit.multi_block_user_mode = user_mode;
        self.jit.fallback_exit = None;

        let tlb_ok = self.jit_fast_tlb_allowed();
        if tlb_ok {
            gr.read_tlb_ptr = self.jit.fast_tlb.read_ptr();
            // In SMP clusters, route stores through `rax_a64_mem_store` so
            // every write clears remote exclusive reservations and tracks SMC.
            gr.write_tlb_ptr = if self.is_smp() {
                0
            } else {
                self.jit.fast_tlb.write_ptr()
            };
        } else {
            gr.read_tlb_ptr = 0;
            gr.write_tlb_ptr = 0;
        }

        let mut region = initial;
        let mut remaining = max_insns;
        let mut total_retired = 0u64;
        let mut hops = 0u32;

        loop {
            if remaining < region.max_slice_insns {
                break;
            }
            if region.uses_fp && !fp_marshalled {
                gr.fpcr = mask_fpcr(self.fpcr) as u64;
                gr.fpsr = mask_fpsr(self.fpsr) as u64;
                for i in 0..NUM_SIMD_REGS {
                    gr.v[2 * i] = self.v[i] as u64;
                    gr.v[2 * i + 1] = (self.v[i] >> 64) as u64;
                }
                fp_marshalled = true;
            }
            let loop_budget =
                (remaining / region.max_slice_insns).clamp(1, A64_JIT_MAX_LOOP_BUDGET);
            gr.loop_budget = loop_budget;
            gr.exit_request_ptr = self.kick.bits_ptr() as u64;
            gr.retired_count = 0;
            gr.retirement_budget = remaining;
            gr.exit_flags = 0;
            gr.exit_reason = 0;

            region.enter(&mut gr);

            let mut retired = gr.retired_count;
            if gr.exit_reason == Aarch64GuestRegs::EXIT_REASON_FAULT {
                retired = retired.saturating_add(region.block_prefix_insns(gr.pc));
            }
            self.insn_count = self.insn_count.wrapping_add(retired);
            self.cycle_count = self.cycle_count.wrapping_add(retired);
            total_retired = total_retired.saturating_add(retired);
            remaining = remaining.saturating_sub(retired);
            hops += 1;

            // Stop chaining on fault, fallback bail/exit, SMC, budget exhaustion,
            // zero forward progress, or hop limit.
            if self.jit.smc_dirty
                || self.jit.fallback_exit.is_some()
                || self.kick.is_pending()
                || retired == 0
                || hops >= A64_JIT_MAX_CHAIN_HOPS
                || remaining == 0
                || matches!(
                    gr.exit_reason,
                    Aarch64GuestRegs::EXIT_REASON_FAULT
                        | Aarch64GuestRegs::EXIT_REASON_FALLBACK_BAIL
                        | Aarch64GuestRegs::EXIT_REASON_BUDGET
                )
            {
                break;
            }

            // Re-arm fast TLB pointer if still allowed (e.g. a fallback couldn't
            // have invalidated MMU because mode_tag would have exited with bail).
            let next_pc = gr.pc;
            if let Some((lo, hi)) = self.pc_bounds
                && (next_pc < lo || next_pc >= hi)
            {
                break;
            }
            let Some(next) = self.jit.multi_cache.get(&(next_pc, mode)).cloned() else {
                break;
            };
            if let Some((lo, hi)) = self.pc_bounds {
                let end = next.entry_pc.saturating_add(next.source_bytes.len() as u64);
                if next.entry_pc < lo || end > hi {
                    break;
                }
            }
            if remaining < next.max_slice_insns
                || (next.uses_memory && sp_align)
                || !next.fp_access.permitted(fp_ctrls)
                || !self.config.features.contains(next.fp_features)
                || !self.validate_multi_region_pages(&next, user_mode)
            {
                break;
            }
            region = next;
        }

        self.jit.multi_block_active = false;
        let fallback_exit = self.jit.fallback_exit.take();
        self.jit_publish_with_fp(&gr, fp_marshalled);
        if total_retired > 0 {
            self.jit.bounded_runs = self.jit.bounded_runs.wrapping_add(1);
        }
        self.jit.guest_regs_pool = Some(gr);

        JitBurstResult {
            retired: total_retired,
            fallback_exit,
        }
    }

    /// Maximum instructions before the next enabled local physical/virtual
    /// timer deadline fires (for exact deterministic system timer clamping).
    fn next_timer_budget_insns(&self) -> u64 {
        if self.system_counter.is_some() {
            return 4096;
        }
        let cntpct = self.sysregs.cntpct_el0;
        let cntvoff = self.sysregs.cntvoff_el2;
        let mut min_ticks = u64::MAX;
        if (self.sysregs.cntp_ctl_el0 & 0x3) == 0x1 {
            let delta = self.sysregs.cntp_cval_el0.saturating_sub(cntpct);
            min_ticks = min_ticks.min(delta);
        }
        if (self.sysregs.cntv_ctl_el0 & 0x3) == 0x1 {
            let phys = self.sysregs.cntv_cval_el0.wrapping_add(cntvoff);
            let delta = phys.saturating_sub(cntpct);
            min_ticks = min_ticks.min(delta);
        }
        if min_ticks == u64::MAX {
            return 4096;
        }
        ((min_ticks.saturating_add(Self::TIMER_TICKS_PER_INSN - 1)) / Self::TIMER_TICKS_PER_INSN)
            .max(1)
    }

    /// System-mode multi-instruction JIT burst entry called from `Aarch64Vcpu::run()`.
    ///
    /// Preserves exact IRQ, timer, WFI/WFE, HLT, and SMC semantics. Returns
    /// `(step_result, attempts_retired)` where `attempts_retired >= 1`.
    pub fn step_system_jit_burst(
        &mut self,
        budget: u64,
        sampled_jump: bool,
    ) -> (Result<CpuExit, ArmError>, u64) {
        if budget == 0 {
            return (Ok(CpuExit::Continue), 0);
        }
        self.sync_cluster_coherency();
        let preparation = match self.prepare_system_instruction() {
            Ok(p) => p,
            Err(e) => return (Err(e), 1),
        };
        if !matches!(preparation, SystemPreparation::Ready) {
            return (self.finish_system_preparation(preparation, false, false), 1);
        }

        if a64_jit_globally_enabled()
            && !self.execution.disabled
            && self.aarch32.is_none()
            && !self.il
            && !(self.btype != 0 && self.config.features.contains(ArmFeatures::BTI))
            && !self.fp_traps_enabled()
            && !self.instruction_debug_armed()
            && budget > 1
        {
            let timer_cap = self.next_timer_budget_insns();
            let burst_budget = budget.min(timer_cap);
            let pc = self.pc;
            let mode = self.jit_mode_tag();
            let region = self.jit_lookup_multi(pc, mode, false).or_else(|| {
                if sampled_jump {
                    self.jit_sample_multi_target(pc);
                    self.jit_lookup_multi(pc, mode, false)
                } else {
                    None
                }
            });
            if let Some(region) = region
                && burst_budget >= region.max_slice_insns
            {
                let res = self.jit_run_fast_chain(region, burst_budget, false);
                if res.retired > 0 {
                    // `prepare_system_instruction()` already ticked 1 instruction.
                    if res.retired > 1
                        && let Err(e) =
                            self.tick_system((res.retired - 1) * Self::TIMER_TICKS_PER_INSN)
                    {
                        return (Err(e), res.retired);
                    }
                    let exit = match res.fallback_exit {
                        Some(Ok(CpuExit::Undefined(insn))) => {
                            self.deliver_fault(ArmError::UndefinedInstruction(insn))
                        }
                        Some(Ok(other)) => Ok(other),
                        Some(Err(err)) => self.deliver_fault(err),
                        None => Ok(CpuExit::Continue),
                    };
                    return (exit, res.retired);
                }
                if let Some(fb_res) = res.fallback_exit {
                    let exit = match fb_res {
                        Ok(other) => Ok(other),
                        Err(err) => self.deliver_fault(err),
                    };
                    return (exit, 1);
                }
            }
        }

        // Fall back to 1 instruction (no double-tick since `prepare_system_instruction`
        // already ran above).
        let pc_before = self.pc;
        let step = self.finish_system_preparation(SystemPreparation::Ready, false, false);
        if matches!(step, Ok(CpuExit::Continue)) {
            self.jit_sample_multi_target(pc_before);
        }
        (step, 1)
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
        if budget <= 1
            || !a64_jit_globally_enabled()
            || self.execution.disabled
            || self.aarch32.is_some()
            || self.il
            || (self.btype != 0 && self.config.features.contains(ArmFeatures::BTI))
            || self.fp_traps_enabled()
            || self.instruction_debug_armed()
        {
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
        })?;
        if budget < region.max_slice_insns {
            return None;
        }
        let res = self.jit_run_fast_chain(region, budget, true);
        if res.retired == 0 && res.fallback_exit.is_none() {
            return None;
        }
        Some((res.retired, res.fallback_exit))
    }
}
