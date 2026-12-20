//! Shared intermediate representation for lifting and executing guest instructions.

pub mod abi;
pub mod hash;
pub mod ir;
pub mod lift;
pub mod lower;
pub mod optimize;
#[cfg(feature = "jit")]
pub mod runtime;
