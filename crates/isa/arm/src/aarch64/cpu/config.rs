//! Architecture version, features and debug capacities of an [`AArch64Cpu`].
//!
//! [`AArch64Cpu`]: super::AArch64Cpu

use rax_devices_arm::gic::GicConfig;
use rax_model_arm::common::cpu::ArmVersion;
use rax_model_arm::common::features::ArmFeatures;
use rax_state::arm::aarch64::pauth::PauthConfig;

/// AArch64 CPU configuration.
#[derive(Clone, Debug)]
pub struct AArch64Config {
    /// Architecture version.
    pub version: ArmVersion,
    /// Enabled features.
    pub features: ArmFeatures,
    /// Pointer-authentication algorithm and failure profile.
    pub pauth: PauthConfig,
    /// Initial exception level (0 through 3).
    pub initial_el: u8,
    /// GIC configuration.
    pub gic_config: Option<GicConfig>,
    /// Number of breakpoint registers, normalized to 2..=16 on construction.
    pub num_breakpoints: u8,
    /// Number of watchpoint registers, normalized to 2..=16 on construction.
    pub num_watchpoints: u8,
}

impl Default for AArch64Config {
    fn default() -> Self {
        Self {
            version: ArmVersion::V8_0A,
            features: ArmFeatures::armv8_0_base(),
            pauth: PauthConfig::default(),
            initial_el: 1,
            gic_config: Some(GicConfig::default()),
            num_breakpoints: 6,
            num_watchpoints: 4,
        }
    }
}

impl AArch64Config {
    /// Create configuration for ARMv8.0-A.
    pub fn v8_0() -> Self {
        Self {
            version: ArmVersion::V8_0A,
            features: ArmFeatures::armv8_0_base(),
            ..Default::default()
        }
    }

    /// Create configuration for ARMv8.1-A.
    pub fn v8_1() -> Self {
        Self {
            version: ArmVersion::V8_1A,
            features: ArmFeatures::armv8_1_base(),
            ..Default::default()
        }
    }

    /// Create configuration for ARMv8.2-A.
    pub fn v8_2() -> Self {
        Self {
            version: ArmVersion::V8_2A,
            features: ArmFeatures::armv8_2_base(),
            ..Default::default()
        }
    }

    /// Create configuration for ARMv9.0-A.
    pub fn v9_0() -> Self {
        Self {
            version: ArmVersion::V9_0A,
            features: ArmFeatures::armv9_0_base(),
            ..Default::default()
        }
    }
}
