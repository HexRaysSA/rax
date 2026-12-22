//! Region lookup, cache keys, self-modifying-code invalidation and the
//! per-CPU native tier switches.

use super::{JitModeTag, JitRegion};
use crate::aarch64::cpu::AArch64Cpu;

impl AArch64Cpu {
    /// Enable/disable JIT of memory-touching regions (Load/Store via helpers).
    /// Off by default (register-only regions); memory ops otherwise bail.
    pub fn set_jit_mem(&mut self, on: bool) {
        self.execution.mem = on;
    }

    /// Enable/disable the JIT tier for this CPU instance (default enabled).
    /// Disabling forces pure interpretation — used to obtain a differential
    /// oracle without touching the process-global `RAX_NO_JIT`.
    pub fn set_jit_enabled(&mut self, on: bool) {
        self.execution.disabled = !on;
    }

    /// Fast-path lookup: a runnable compiled region at `pc` in the current mode.
    pub(crate) fn jit_lookup(&self, pc: u64) -> Option<std::sync::Arc<JitRegion>> {
        if self.execution.disabled || self.aarch32.is_some() {
            return None;
        }
        let mt = self.jit_mode_tag();
        match self.jit.cache.get(&(pc, mt)) {
            Some(Some(r))
                if r.fp_access.permitted(self.fp_access_controls())
                    && self.config.features.contains(r.fp_features) =>
            {
                Some(r.clone())
            }
            _ => None,
        }
    }

    /// Cache-key discriminator: TTBR0 frame, EL, MMU enable, FPEN, SP policy
    /// and effective data/system FP permission. Denied cold-cache memos cannot
    /// suppress promotion after CPTR or host-control permissions are enabled.
    pub(crate) fn jit_mode_tag(&self) -> JitModeTag {
        let fp = self.fp_access_controls();
        let translation_and_controls = (self.sysregs.el1.ttbr0 & !0xFFF)
            | (self.current_el as u64)
            | (((self.sysregs.el1.sctlr & 1) as u64) << 2)
            | (((self.sysregs.el1.cpacr >> 20) & 0x3) << 3)
            | ((self.sp_alignment_enabled() as u64) << 5)
            | (u64::from(
                fp.fault(rax_model_arm::common::fp_access::FpAccessClass::Data)
                    .is_some(),
            ) << 6)
            | (u64::from(
                fp.fault(rax_model_arm::common::fp_access::FpAccessClass::System)
                    .is_some(),
            ) << 7)
            | (u64::from(
                fp.fault(rax_model_arm::common::fp_access::FpAccessClass::Sve)
                    .is_some(),
            ) << 8);
        JitModeTag {
            translation_and_controls,
            features: self.fp_profile_key(),
            bounded: false,
            memory_enabled: self.execution.mem,
        }
    }

    /// Note a guest write at `va` (called from the memory-store path). If it
    /// lands in a page covered by a cached region, flag the cache stale so the
    /// next `step_system` drains it (self-modifying-code correctness). The
    /// fast `is_empty()` guard keeps the common no-JIT-code-pages case cheap.
    pub(crate) fn jit_note_write(&mut self, va: u64) {
        if !self.jit.code_pages.is_empty() {
            let eff_page = self.effective_data_address(va, self.current_el) & !0xFFF;
            if self.jit.code_pages.contains(&(va & !0xFFF))
                || self.jit.code_pages.contains(&eff_page)
            {
                self.jit.smc_dirty = true;
            }
        }
    }

    /// Drain a pending SMC invalidation: evict every cached region (and hot
    /// counters + code-page set). Whole-cache eviction is coarse but correct and
    /// SMC is rare; heads re-promote from the modified bytes. Called at the top
    /// of `step_system`, never mid-region.
    pub(crate) fn jit_drain_smc(&mut self) {
        if self.jit.smc_dirty {
            self.jit.cache.clear();
            self.jit.hot.clear();
            self.jit.multi_cache.clear();
            self.jit.multi_hot.clear();
            self.jit.ineligible.clear();
            self.jit.code_pages.clear();
            self.jit.fast_tlb.invalidate_all();
            self.jit.mmu_gen = self.jit.mmu_gen.wrapping_add(1).max(1);
            self.jit.smc_dirty = false;
            #[cfg(all(target_os = "linux", target_arch = "x86_64", feature = "smir-jit"))]
            {
                self.jit.slices = Default::default();
            }
        }
    }
}
