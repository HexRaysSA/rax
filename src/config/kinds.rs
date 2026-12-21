//! Machine selectors and the native memory ordering policy.

pub use crate::smir::lower::aarch64::tso::TsoPolicy;
pub use rax_config::kinds::*;
use serde::{Deserialize, Serialize};

#[derive(Clone, Copy, Debug, Deserialize, Serialize, PartialEq, Eq, clap::ValueEnum)]
#[serde(rename_all = "snake_case")]
pub enum HexagonBoardKind {
    Baremetal,
    Comet,
    Monitor,
}

/// 32-bit ARM full-system board selector.
#[derive(Clone, Copy, Debug, Deserialize, Serialize, PartialEq, Eq, Hash, clap::ValueEnum)]
#[serde(rename_all = "snake_case")]
pub enum Arm32BoardKind {
    /// Samsung S3C6410 (ARM1176JZF-S / ARMv6K-v7A generic testbed)
    S3c64xx,
    /// Apple S5L8900 (ARM1176JZF-S)
    S5l8900,
    /// ARM RealView Versatile/PB926EJ-S (`MACH_TYPE = 387`, ARM926EJ-S)
    VersatilePb,
    /// ARM Integrator/CP with CM926EJ-S core module (`MACH_TYPE = 275`, ARM926EJ-S)
    IntegratorCp,
}
