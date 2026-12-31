//! Guest FP permission checks and native requirements before optimization.
use super::{simd, sve};
use crate::aarch64::cpu::AArch64Cpu;
use rax_model_arm::aarch64::control::hcr;
use rax_model_arm::common::cpu::ArmError;
use rax_model_arm::common::features::ArmFeatures;
use rax_model_arm::common::fp_access::{FpAccessClass, FpAccessControls};
use rax_model_arm::common::sysreg::Aarch64SysRegEncoding;

/// Why the mode of the CPU does not permit an instruction, with the values of
/// ISS.SMTC for `SMEExceptionType` (Arm XML 2025-12).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::aarch64) enum SmeException {
    /// The instruction is illegal in streaming mode.
    Streaming = 1,
    /// The instruction needs streaming mode.
    NotStreaming = 2,
    /// PSTATE.ZA is 0.
    InactiveZa = 3,
}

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
            streaming: self.is_streaming(),
        }
    }

    /// PSTATE.SM
    pub(in crate::aarch64) fn is_streaming(&self) -> bool {
        self.svcr & 1 != 0 && self.config.features.contains(ArmFeatures::SME)
    }

    /// Whether the vector instruction `instruction` is illegal because the CPU is in
    /// streaming mode.
    pub(in crate::aarch64) fn forbids_while_streaming(&self, instruction: u32) -> bool {
        self.is_streaming()
            && if instruction >> 25 & 15 == 0b0010 {
                sve::streaming::is_illegal_in_streaming_mode(instruction, self.config.features)
            } else {
                simd::streaming::is_illegal_in_streaming_mode(instruction)
            }
    }

    /// The check of the mode that follows the one of the access to the vector
    /// registers in `AArch64_CheckFPAdvSIMDEnabled` and `CheckNonStreamingSVEEnabled`.
    /// `instruction` is allocated.
    pub(super) fn check_vector_mode(&self, instruction: u32) -> Result<(), ArmError> {
        if self.forbids_while_streaming(instruction) {
            return Err(self.sme_access_trap(SmeException::Streaming));
        }
        Ok(())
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

    /// `CheckSVEEnabled`, or `CheckNonStreamingSVEEnabled` for the instructions
    /// that call it.
    pub(super) fn check_sve_access(&self, instruction: u32) -> Result<(), ArmError> {
        let has_sve = self.config.features.contains(ArmFeatures::SVE);
        if !has_sve && !self.is_streaming() {
            return self.check_streaming_sve_access(instruction);
        }
        self.check_fp_access(FpAccessClass::Sve)?;
        self.check_vector_mode(instruction)
    }

    /// `CheckStreamingSVEEnabled`
    pub(super) fn check_streaming_sve_access(&self, instruction: u32) -> Result<(), ArmError> {
        if !self.config.features.contains(ArmFeatures::SME) {
            return Err(ArmError::UndefinedInstruction(instruction));
        }
        self.check_fp_access(FpAccessClass::Sme)?;
        if self.is_streaming() {
            Ok(())
        } else {
            Err(self.sme_access_trap(SmeException::NotStreaming))
        }
    }

    /// `SMEAccessTrap` for an instruction that the current mode does not permit.
    pub(super) fn sme_access_trap(&self, exception: SmeException) -> ArmError {
        let controls = self.fp_access_controls();
        let traps_general_exceptions = controls.el2_enabled && controls.hcr & hcr::TGE != 0;
        let target = if self.current_el == 0 && traps_general_exceptions {
            2
        } else {
            self.current_el.max(1)
        };
        ArmError::ArchitecturalException {
            ec: 0x1d,
            iss: exception as u32,
            target_el: (target != 1).then_some(target),
        }
    }
}
