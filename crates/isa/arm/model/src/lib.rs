//! Arm guest profiles, shared memory contracts and instruction decoding.

pub mod aarch32;
pub mod common;
pub mod decoder;

pub use common::isa::ExecutionState;
