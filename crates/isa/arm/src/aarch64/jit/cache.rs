//! Region lookup, cache keys and the per-CPU native tier switches.

use std::sync::OnceLock;

use super::{JitModeTag, JitRegion};
use crate::aarch64::cpu::AArch64Cpu;
use rax_model_arm::common::features::ArmFeatures;
use rax_model_arm::common::fp_access::FpAccessClass;

impl AArch64Cpu {
    /// Enable/disable JIT of memory-touching regions (Load/Store via helpers).
    /// Off by default (register-only regions); memory ops otherwise bail.
    pub fn set_jit_mem(&mut self, on: bool) {
        self.execution.mem = on;
    }

    /// Whether regions of several blocks access memory. They do on every CPU unless
    /// `RAX_JIT_NO_MEM` is set.
    pub(super) fn jit_regions_access_memory(&self) -> bool {
        static BY_DEFAULT: OnceLock<bool> = OnceLock::new();
        let by_default = || std::env::var_os("RAX_JIT_NO_MEM").is_none();
        self.execution.mem || *BY_DEFAULT.get_or_init(by_default)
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
        let faults = |class, bit| u64::from(fp.fault(class).is_some()) * bit;
        let sme_faults = if self.config.features.contains(ArmFeatures::SME) {
            faults(FpAccessClass::Sme, JitModeTag::SME_FAULTS)
        } else {
            0
        };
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
            | faults(FpAccessClass::Data, JitModeTag::DATA_FAULTS)
            | faults(FpAccessClass::System, JitModeTag::SYSTEM_FAULTS)
            | faults(FpAccessClass::Sve, JitModeTag::SVE_FAULTS)
            | sme_faults
            | (u64::from(self.sp_sel) * JitModeTag::OWN_STACK)
            // A process can start its second thread at any time.
            | (u64::from(self.jit_has_peers()) << 10);
        JitModeTag {
            translation_and_controls,
            features: self.fp_profile_key(),
            fpcr: self.compiled_fpcr(),
            bounded: false,
            memory_enabled: self.execution.mem,
            wide_vectors: self.sve_vl != 128,
            streaming: fp.streaming,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::aarch64::cpu::AArch64Config;
    use rax_model_arm::common::fp_access::FpAccessRequirements;
    use rax_model_arm::common::memory::FlatMemory;

    #[test]
    fn a_mode_permits_what_the_controls_permit() {
        let config = AArch64Config {
            features: ArmFeatures::SVE | ArmFeatures::SME,
            ..AArch64Config::default()
        };
        let mut cpu = AArch64Cpu::new(config, Box::new(FlatMemory::new(0, 0x1000)));
        let mut refusals = [0; 4];
        // CPACR_EL1 has FPEN in bits 21:20, SMEN in bits 25:24 and ZEN in bits 17:16.
        for case in 0..1_u64 << 7 {
            let (fpen, smen, zen) = (case & 3, case >> 2 & 3, case >> 4 & 3);
            cpu.sysregs.el1.cpacr = fpen << 20 | smen << 24 | zen << 16;
            cpu.current_el = (case >> 6) as u8;
            let (mode, controls) = (cpu.jit_mode_tag(), cpu.fp_access_controls());
            for classes in 0..16_u32 {
                let uses = FpAccessRequirements {
                    data: classes & 1 != 0,
                    system: classes & 2 != 0,
                    sve: classes & 4 != 0,
                    sme: classes & 8 != 0,
                };
                let is_permitted = uses.permitted(controls);
                assert_eq!(mode.permits(uses), is_permitted, "{case:#x} {uses:?}");
                if classes.count_ones() == 1 && !is_permitted {
                    refusals[classes.trailing_zeros() as usize] += 1;
                }
            }
        }
        assert!(refusals.iter().all(|&count| count > 0), "{refusals:?}");
    }
}
