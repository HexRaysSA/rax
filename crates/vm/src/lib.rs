//! Virtual machine configuration, boards, runtime coordination, debugging and
//! checkpoints.

pub mod backend;
pub mod config;
pub mod debug;
pub mod host;
pub mod machine;
pub mod memory;
pub mod runtime;
pub mod snapshot;
pub mod tso;
pub mod vcpu;

/// Compatibility paths for users of this crate. `rax-core` defines the modules.
pub use rax_core::{codec, error, sync, timing};
pub use runtime::Vmm;
