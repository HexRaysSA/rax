//! Controller admission and RAM/reservation publication at one checkpoint boundary.

pub mod capture;
mod publication;
pub mod resources;
#[cfg(feature = "compression")]
pub mod stream;

pub use publication::{CheckpointBindings, CheckpointPublication, CpuPublication};
