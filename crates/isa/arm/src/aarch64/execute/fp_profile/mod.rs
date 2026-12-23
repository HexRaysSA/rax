//! Selected FP/SIMD capabilities, decode admission and legacy profile migration.

use crate::aarch64::cpu::AArch64Cpu;
use crate::aarch64::sysregs::SystemRegisters;
use rax_model_arm::common::cpu::{ArmError, ArmVersion};
use rax_model_arm::common::features::ArmFeatures;
use rax_model_arm::common::sysreg::Aarch64SysRegEncoding;
use rax_state::arm::aarch64::Aarch64SystemRegisters;

mod admission;
mod allocation;
mod fp16;
mod optional;

const HALF_FIELDS: u64 = (15 << 16) | (15 << 20);
const FHM_FIELD: u64 = 15 << 48;

const SELECTABLE_FEATURES: ArmFeatures = ArmFeatures::from_bits_retain(
    optional::FEATURES.bits() | ArmFeatures::FP16.bits() | ArmFeatures::FHM.bits(),
);

fn has_fhm(features: ArmFeatures) -> bool {
    features.contains(ArmFeatures::FP16 | ArmFeatures::FHM)
}

fn fields(features: ArmFeatures) -> (u64, u64) {
    let half = u64::from(features.contains(ArmFeatures::FP16));
    (
        (half << 16) | (half << 20),
        u64::from(has_fhm(features)) << 48,
    )
}

fn update_half_ids(sysregs: &mut SystemRegisters, features: ArmFeatures) {
    let (half, fhm) = fields(features);
    sysregs.id_aa64pfr0_el1 = (sysregs.id_aa64pfr0_el1 & !HALF_FIELDS) | half;
    sysregs.id_aa64isar0_el1 = (sysregs.id_aa64isar0_el1 & !FHM_FIELD) | fhm;
}

fn update_ids(sysregs: &mut SystemRegisters, features: ArmFeatures) {
    update_half_ids(sysregs, features);
    optional::update_ids(sysregs, features);
}

fn migrate_legacy(sysregs: &mut SystemRegisters, features: &mut ArmFeatures) {
    // Old records had no FHM flag. Its independently reported field carries
    // optional support, subject to the architectural FP16 dependency.
    features.set(
        ArmFeatures::FHM,
        features.contains(ArmFeatures::FP16) && (sysregs.id_aa64isar0_el1 >> 48) & 15 == 1,
    );
    update_half_ids(sysregs, *features);
}

/// Recognize the two AdvSIMD FHM encoding classes. Some(false) is a reserved
/// size in that class; it must be rejected before FP access-control traps.
pub(super) fn fhm_encoding(insn: u32) -> Option<bool> {
    let vector = insn & 0x1f20_0400 == 0x0e20_0400;
    let u = (insn >> 29) & 1;
    let opcode = (insn >> 11) & 31;
    if vector && ((u == 0 && opcode == 29) || (u == 1 && opcode == 25)) {
        return Some(insn & ((1 << 31) | (1 << 22)) == 0);
    }
    let indexed = insn & 0x1fc0_3400 == 0x0f80_0000 && (insn >> 15) & 1 == u;
    indexed.then_some(insn & (1 << 31) == 0)
}

/// FP/SIMD feature dependencies before IR optimization. SVE alternatives need
/// the selected profile and are handled by sve_instruction_selection instead.
/// None denotes an encoding that this path must never promote.
pub(in crate::aarch64) fn instruction_features(insn: u32) -> Option<ArmFeatures> {
    match (insn >> 25) & 15 {
        2 => return None,
        // Scalar FP and Advanced SIMD data processing.
        7 | 15 => {}
        // Every other class is available on every CPU. Each interpreted
        // instruction comes here.
        _ => return Some(ArmFeatures::empty()),
    }
    if !allocation::allocated(insn) || admission::reserved(insn) {
        return None;
    }
    let mut features = optional::instruction_features(insn)?;
    match fhm_encoding(insn) {
        Some(false) => return None,
        Some(true) => features |= ArmFeatures::FP16 | ArmFeatures::FHM,
        None => {}
    }
    if fp16::required(insn) {
        features |= ArmFeatures::FP16;
    }
    Some(features)
}

impl AArch64Cpu {
    /// Route the read-only AArch32 FP capability aliases through HCR_EL2.TID3.
    /// This profile selects TID3 trapping even when ID_ISAR6_EL1 reads zero.
    pub(in crate::aarch64) fn check_aarch32_fp_id_instruction(
        &self,
        insn: u32,
        encoding: Aarch64SysRegEncoding,
        read: bool,
        rt: u8,
    ) -> Result<(), ArmError> {
        if !encoding.is_aarch32_fp_id() {
            return Ok(());
        }
        if !read {
            return Err(ArmError::UndefinedInstruction(insn));
        }
        let controls = self.pauth_controls();
        let host = controls.vhe && controls.hcr_el2 & (1 << 34) != 0;
        if self.current_el == 1
            && controls.el2_enabled()
            && self.sysregs.hcr_el2 & (1 << 18) != 0
            && !(host && controls.hcr_el2 & (1 << 27) != 0)
        {
            return Err(ArmError::ArchitecturalException {
                ec: 0x18,
                iss: (u32::from(encoding.op0) << 20)
                    | (u32::from(encoding.op2) << 17)
                    | (u32::from(encoding.op1) << 14)
                    | (u32::from(encoding.crn) << 10)
                    | (u32::from(rt) << 5)
                    | (u32::from(encoding.crm) << 1)
                    | 1,
                target_el: Some(2),
            });
        }
        Ok(())
    }

    /// Raw selected flags; effective FHM support also requires FP16.
    pub fn selected_fp_features(&self) -> ArmFeatures {
        self.config.features & SELECTABLE_FEATURES
    }

    /// A host policy change retains all architectural and pending private
    /// execution state. Only the selected flags, IDs and derived cache change.
    pub fn select_fp_features(&mut self, features: ArmFeatures) -> Result<(), ArmError> {
        if features.bits() & !SELECTABLE_FEATURES.bits() != 0 {
            return Err(ArmError::Configuration(
                "unsupported FP/SIMD selection bits".into(),
            ));
        }
        let retained = self.config.features.bits() & !SELECTABLE_FEATURES.bits();
        self.config.features = ArmFeatures::from_bits_retain(retained | features.bits());
        self.update_fp_id_registers();
        self.clear_jit_cache();
        Ok(())
    }

    pub(in crate::aarch64) fn update_fp_id_registers(&mut self) {
        update_ids(&mut self.sysregs, self.config.features);
    }

    pub(in crate::aarch64) fn check_fp_instruction(&self, insn: u32) -> Result<(), ArmError> {
        if (insn >> 25) & 15 == 2 {
            // Preserve the direct CPU's Undefined exit for reserved SVE
            // words. Feature absence still rejects before any access check.
            if self
                .config
                .features
                .intersects(ArmFeatures::SVE | ArmFeatures::SME)
                && super::sve::admission::reserved(insn)
            {
                return Ok(());
            }
            return self.sve_instruction_selection(insn).map(|_| ());
        }
        match instruction_features(insn) {
            Some(features)
                if self.fp_instruction_version_supported(insn)
                    && self.config.features.contains(features) =>
            {
                Ok(())
            }
            _ => Err(ArmError::UndefinedInstruction(insn)),
        }
    }

    pub(in crate::aarch64) fn fp_instruction_version_supported(&self, insn: u32) -> bool {
        !allocation::indexed_fp8_fma(insn) || self.config.version >= ArmVersion::V9_4A
    }

    #[cfg(all(
        feature = "smir-jit",
        any(target_arch = "aarch64", target_arch = "x86_64")
    ))]
    pub(in crate::aarch64) fn fp_profile_key(&self) -> u64 {
        (self.selected_fp_features() | (self.config.features & super::sve::admission::FEATURES))
            .bits()
    }

    pub(in crate::aarch64) fn validate_optional_fp_levels(
        system: &SystemRegisters,
    ) -> Result<(), ArmError> {
        if !optional::supported_levels(system) {
            return Err(ArmError::Configuration(
                "unsupported optional FP/SIMD ID level".into(),
            ));
        }
        Ok(())
    }

    pub fn validate_fp_profile(&self) -> Result<(), ArmError> {
        let (half, fhm) = fields(self.config.features);
        if self.sysregs.id_aa64pfr0_el1 & HALF_FIELDS != half
            || self.sysregs.id_aa64isar0_el1 & FHM_FIELD != fhm
        {
            return Err(ArmError::Configuration(
                "FP16/FHM IDs disagree with the selected profile".into(),
            ));
        }
        if !optional::coherent(&self.sysregs, self.config.features) {
            return Err(ArmError::Configuration(
                "optional FP/SIMD IDs disagree with the selected profile".into(),
            ));
        }
        Ok(())
    }

    pub fn migrate_legacy_fp_profile(&mut self) {
        migrate_legacy(&mut self.sysregs, &mut self.config.features);
        self.clear_jit_cache();
    }

    pub fn migrate_legacy_optional_fp_profile(&mut self) -> Result<(), ArmError> {
        optional::migrate_ids(&self.sysregs, &mut self.config.features)?;
        self.clear_jit_cache();
        Ok(())
    }

    /// Upgrade the FP capability fields in a legacy public register-only
    /// checkpoint. Current private records validate their original projections
    /// before performing this migration; callers must not apply it to them.
    pub fn migrate_legacy_fp_state(system: &mut Aarch64SystemRegisters) {
        if let Some(execution) = &mut system.execution {
            let mut features = ArmFeatures::from_bits_retain(execution.features);
            migrate_legacy(&mut execution.sysregs, &mut features);
            execution.features = features.bits();
        }
    }
}

#[cfg(test)]
mod half_tests;
#[cfg(test)]
mod optional_tests;
#[cfg(test)]
mod tests;

#[cfg(test)]
mod allocation_tests;
