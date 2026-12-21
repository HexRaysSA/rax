//! Arm reference platforms, SoCs and shared boot protocols.

pub mod arm926;
pub mod atags;
pub mod gt_b2710;
pub mod integratorcp;
pub mod s3c64xx;
pub mod s5l8900;
pub mod versatilepb;
pub mod virt;

pub use virt::*;
