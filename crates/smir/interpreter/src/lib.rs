//! Execution state shared by SMIR interpretation and native dispatch.

pub mod context;
pub mod interpret;
#[cfg(feature = "jit")]
pub mod runtime;
