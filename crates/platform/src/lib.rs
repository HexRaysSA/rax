//! Address maps and firmware descriptions shared by execution backends and
//! machines.
//!
//! These modules describe a platform to its guest. They construct no devices
//! and execute no CPU, so both a native backend and a machine can use them.

pub mod arm_virt;
pub mod fdt;
pub mod pc;
