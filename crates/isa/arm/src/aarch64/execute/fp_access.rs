//! Guest FP permission checks and native requirements before optimization.
use crate::aarch64::cpu::AArch64Cpu;
use rax_model_arm::common::cpu::ArmError;
use rax_model_arm::common::features::ArmFeatures;
use rax_model_arm::common::fp_access::{FpAccessClass, FpAccessControls};
use rax_model_arm::common::sysreg::Aarch64SysRegEncoding;

pub(in crate::aarch64) fn is_fpexc32_instruction(word: u32) -> bool {
    word & 0xffdf_ffe0 == 0xd51c_5300
}

impl AArch64Cpu {
    pub(in crate::aarch64) fn check_aarch32_fpexc_instruction(
        &self,
        insn: u32,
    ) -> Result<(), ArmError> {
        if !is_fpexc32_instruction(insn) {
            return Ok(());
        }
        if self.current_el < 2 {
            return Err(ArmError::InvalidExceptionLevel(self.current_el));
        }
        // DDI0487B.a D7.2.32: the alias exists only when EL1 supports
        // AArch32. Check implementation before the FP access controls.
        if (self.sysregs.id_aa64pfr0_el1 >> 4) & 15 != 2 {
            return Err(ArmError::UndefinedInstruction(insn));
        }
        self.check_fp_access(FpAccessClass::System)
    }

    pub(in crate::aarch64) fn fp_access_controls(&self) -> FpAccessControls {
        let controls = self.pauth_controls();
        let el2_enabled = controls.el2_enabled();
        let have_el3 = controls.implemented_els & 8 != 0;
        // The trap registers of an absent exception level have no effect. Most
        // CPUs have neither level, and every native dispatch comes here.
        let cptr = |present: bool, op1| {
            let encoding = Aarch64SysRegEncoding::new(3, op1, 1, 1, 2).encode();
            let value = present.then(|| self.sysregs.impl_defined.get(&encoding));
            value.flatten().copied().unwrap_or(0)
        };
        FpAccessControls {
            current_el: self.current_el,
            el2_enabled,
            have_el3,
            vhe: controls.vhe,
            hcr: controls.hcr_el2,
            cpacr: self.sysregs.el1.cpacr,
            cptr_el2: cptr(el2_enabled, 4),
            cptr_el3: cptr(have_el3, 6),
        }
    }

    pub(in crate::aarch64) fn check_fp_access(&self, class: FpAccessClass) -> Result<(), ArmError> {
        match self.fp_access_controls().fault(class) {
            None => Ok(()),
            Some(fault) => Err(ArmError::ArchitecturalException {
                ec: fault.ec,
                iss: 0,
                // Preserve the existing direct local-EL1 fault representation.
                target_el: (fault.target_el != 1).then_some(fault.target_el),
            }),
        }
    }
    pub(super) fn check_sve_access(&self, instruction: u32) -> Result<(), ArmError> {
        if self.config.features.contains(ArmFeatures::SVE) {
            return self.check_fp_access(FpAccessClass::Sve);
        }
        self.check_streaming_sve_access(instruction)
    }

    pub(super) fn check_streaming_sve_access(&self, instruction: u32) -> Result<(), ArmError> {
        if !self.config.features.contains(ArmFeatures::SME) {
            return Err(ArmError::UndefinedInstruction(instruction));
        }
        // SME-only execution first checks SMEN/FPEN and higher controls. The
        // current CPU state does not represent streaming mode, so permission
        // cannot silently make an SME-only SVE instruction executable.
        self.check_fp_access(FpAccessClass::Sme)?;
        let controls = self.fp_access_controls();
        let target =
            if self.current_el == 0 && controls.el2_enabled && controls.hcr & (1 << 27) != 0 {
                2
            } else {
                self.current_el.max(1)
            };
        Err(ArmError::ArchitecturalException {
            ec: 0x1d,
            iss: 2, // SMEExceptionType_NotStreaming, Arm XML 2025-12.
            target_el: (target != 1).then_some(target),
        })
    }
}
