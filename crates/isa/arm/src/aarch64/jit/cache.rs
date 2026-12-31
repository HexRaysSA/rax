//! Region lookup, cache keys and the per-CPU native tier switches.

use super::{JitModeTag, JitRegion};
use crate::aarch64::cpu::AArch64Cpu;
use crate::aarch64::execute::math::{FPCR_ALTERNATE, mask_fpcr};
use rax_model_arm::common::features::ArmFeatures;
use rax_model_arm::common::fp_access::FpAccessClass;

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
        self.invalidate_cached_translations();
    }

    /// Fast-path lookup: a runnable compiled region at `pc` in the current mode.
    pub(crate) fn jit_lookup(&self, pc: u64) -> Option<std::sync::Arc<JitRegion>> {
        if self.native_code_is_off() || self.aarch32.is_some() {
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

    /// Cache-key discriminator: TTBR0 frame, EL, MMU enable, FPEN, SP policy,
    /// streaming mode and effective permission for each class of FP, SVE and SME
    /// access. Denied cold-cache memos cannot suppress promotion after CPTR or
    /// host-control permissions are enabled.
    pub(crate) fn jit_mode_tag(&self) -> JitModeTag {
        let fp = self.fp_access_controls();
        // The lower half of the address space is a process, so its table and
        // ASID tell apart the programs that share an address. The kernel in the
        // upper half stays the same when TTBR0 changes. The mapping of every
        // region is checked after any translation change, with either key.
        let table = if self.pc & (1 << 55) == 0 {
            self.sysregs.el1.ttbr0 & !0xFFF
        } else {
            0
        };
        let translation_and_controls = table
            | (self.current_el as u64)
            | (((self.sysregs.el1.sctlr & 1) as u64) << 2)
            | (((self.sysregs.el1.cpacr >> 20) & 0x3) << 3)
            | ((self.sp_alignment_enabled() as u64) << 5)
            | (u64::from(fp.fault(FpAccessClass::Data).is_some()) << 6)
            | (u64::from(fp.fault(FpAccessClass::System).is_some()) << 7)
            | (u64::from(fp.fault(FpAccessClass::Sve).is_some()) << 8)
            | (u64::from(self.sp_sel) * JitModeTag::OWN_STACK)
            // A process can start its second thread at any time.
            | (u64::from(self.jit_has_peers()) << 10)
            | (u64::from(
                self.config.features.contains(ArmFeatures::SME)
                    && fp.fault(FpAccessClass::Sme).is_some(),
            ) << 11);
        JitModeTag {
            translation_and_controls,
            features: self.fp_profile_key(),
            // An AArch64 host computes with the FPCR of the guest, but some
            // instructions need other code for FIZ, AH and NEP. If the host lacks
            // these, their code depends on the other controls too.
            fpcr: if cfg!(target_arch = "x86_64") || self.hidden_controls() != 0 {
                mask_fpcr(self.fpcr)
            } else {
                self.fpcr & FPCR_ALTERNATE
            },
            bounded: false,
            memory_enabled: self.execution.mem,
            wide_vectors: self.sve_vl != 128,
            streaming: fp.streaming,
        }
    }
}
