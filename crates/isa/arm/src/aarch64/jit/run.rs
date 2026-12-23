//! Unified multi-block AArch64 guest JIT execution engine:
//! - Pooled `Box<Aarch64GuestRegs>` (all helper pointers initialized once)
//! - Fast region chaining (up to 128 consecutive cached regions per burst
//!   across `BL`/`BLR`/`BR`/`RET`/loops without re-marshalling)
//! - Cross-host (`x86_64` & `aarch64`), cross-OS (Linux/macOS/Windows) user-mode
//!   entry (`run_user_jit_burst`) with an exact instruction budget. The
//!   system-mode entry and the choice of region heads are in `entry`.

use std::sync::atomic::Ordering;
use std::sync::{Arc, OnceLock};

use super::compile::MultiBlockRegion;
use super::fallback::{
    rax_a64_clear_excl, rax_a64_exec_fallback_insn, rax_a64_load_excl, rax_a64_pair_load,
    rax_a64_pair_store, rax_a64_store_excl,
};
use super::memory::{
    rax_a64_atomic_rmw, rax_a64_cas, rax_a64_cas_pair, rax_a64_mem_load, rax_a64_mem_store,
};
use super::stats::JitActivity;
use super::vector_memory::{
    rax_a64_vec_load, rax_a64_vec_pair_load, rax_a64_vec_pair_store, rax_a64_vec_store,
};
use super::verify::jit_verify_enabled;
use super::*;
use crate::aarch64::execute::math::{mask_fpcr, mask_fpsr};
use crate::aarch64::{NUM_GPRS, NUM_SIMD_REGS};
use rax_smir::abi::aarch64::Aarch64GuestRegs;

/// Maximum consecutive cached regions chained inside one marshalled burst.
const A64_JIT_MAX_CHAIN_HOPS: u32 = 128;
/// Maximum internal loop-backedge budget per region entry.
const A64_JIT_MAX_LOOP_BUDGET: u64 = 4096;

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
            self.seen_tlbi_epoch = tlbi;
            self.invalidate_jit_fast_tlb();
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
        gr.clear_excl_fn = rax_a64_clear_excl as usize as u64;
        gr
    }

    /// Check whether `region`'s source pages still map to the same executable
    /// physical frames. Uses an O(1) fast path when no translation invalidation
    /// occurred since the last check. When `verify_bytes` is true
    /// (user-mode slice re-entry), also compares `region.source_bytes` against
    /// live host RAM so out-of-band / shared-memory code writes without a local
    /// `code_epoch` bump are detected immediately.
    fn validate_multi_region_pages(&self, region: &MultiBlockRegion, verify_bytes: bool) -> bool {
        let generation = self.jit.mapping_generation(region.entry_pc);
        if region.validated_generation.load(Ordering::Relaxed) == generation {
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
        region
            .validated_generation
            .store(generation, Ordering::Relaxed);
        true
    }

    /// Whether `region` may run with the stack pointer `sp`. A misaligned SP
    /// goes to the interpreter if the region accesses memory through it, so that
    /// the access takes its SP alignment fault.
    #[inline]
    pub(super) fn jit_stack_allows(&self, region: &MultiBlockRegion, sp: u64) -> bool {
        !region.uses_sp_memory || sp & 15 == 0 || !self.sp_alignment_enabled()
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
            || !self.jit_stack_allows(&region, self.current_sp())
        {
            return None;
        }
        if !self.validate_multi_region_pages(&region, verify_bytes) {
            self.jit.multi_cache.remove(&(pc, mode));
            if let Some(old) = self.jit.translations.remove(&(pc, mode.policy_bits())) {
                self.jit.translation_bytes -= old.bytes;
            }
            return None;
        }
        Some(region)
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
            .or_else(|| self.jit_promote_head(mode));
        let Some(region) = region else {
            return 0;
        };
        if budget < region.max_slice_insns || !self.jit_stack_allows(&region, self.current_sp()) {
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
        self.jit_arm_fast_tlb(&mut gr, allow_fast_tlb);

        region.enter(&mut gr);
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
            self.btype = 0;
            self.jit.bounded_runs = self.jit.bounded_runs.wrapping_add(1);
        }
        self.jit.guest_regs_pool = Some(gr);

        JitBurstResult {
            retired,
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
            gr.fpcr = mask_fpcr(self.fpcr) as u64;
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

        let mode = self.jit_mode_tag();
        let fp_ctrls = self.fp_access_controls();

        self.jit.multi_block_active = true;
        self.jit.multi_block_user_mode = user_mode;
        self.jit.fallback_exit = None;

        self.jit_arm_fast_tlb(&mut gr, true);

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

            let entered = self.jit_timer();
            region.enter(&mut gr);
            self.jit_charge(JitActivity::Native, entered);
            self.jit_remove_branch_tag(&region, &mut gr);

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
            if self.jit.stale_code.is_pending()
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
                || !self.jit_stack_allows(&next, gr.sp)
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
        let gave_up = gr.exit_reason == Aarch64GuestRegs::EXIT_REASON_FAULT;
        self.jit_publish_with_fp(&gr, fp_marshalled);
        if total_retired > 0 {
            self.btype = 0;
            self.jit.bounded_runs = self.jit.bounded_runs.wrapping_add(1);
        }
        self.jit.guest_regs_pool = Some(gr);
        self.jit_charge(JitActivity::Burst, burst_started);
        self.jit_count(|stats| {
            let fallbacks = stats.fallback_instructions - fallbacks_before.unwrap_or(0);
            stats.native_instructions += total_retired.saturating_sub(fallbacks);
            stats.bursts += 1;
            stats.hops += u64::from(hops);
        });

        JitBurstResult {
            retired: total_retired,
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
        if budget <= 1 || !a64_jit_globally_enabled() || !self.jit_state_allows_entry() {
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
