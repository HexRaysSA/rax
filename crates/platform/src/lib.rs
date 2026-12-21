//! Firmware descriptions shared by execution backends and machines.
//!
//! These modules describe a platform to its guest. They construct no devices
//! and execute no CPU, so both a native backend and a machine can publish them.

pub mod fdt;
pub mod pc;
