//! Arm interrupt controllers and Samsung S3C64xx platform devices.

pub mod gic;
pub mod s3c64xx;

// Retain the original GIC imports for existing consumers.
pub use gic::*;
