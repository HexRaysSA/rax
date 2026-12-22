//! Arm reference platforms, SoCs and shared boot protocols.

pub mod arm926;
pub mod gt_b2710;
pub mod integrator_cp;
mod reset;
pub mod s3c64xx;
pub mod s5l8900;
pub mod versatile_pb;
pub mod virt;

// Keep the module names used before the boards were grouped by family.
pub use super::common::atags;
pub use integrator_cp as integratorcp;
pub use versatile_pb as versatilepb;
pub use virt::*;
