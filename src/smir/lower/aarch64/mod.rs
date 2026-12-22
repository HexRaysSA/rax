//! AArch64 host lowering, thread policy and CPU-backed execution tests.

/// Memory ordering strategy and its selection for the calling host thread.
pub mod tso {
    pub use rax_config::kinds::TsoPolicy;
    pub use rax_smir::lower::aarch64::tso::*;
    pub use rax_vm::tso::{
        host_supports_lrcpc, resolve_tso_strategy, try_enable_thread_hardware_tso,
    };
}
pub use rax_smir::lower::aarch64::*;
pub use tso::TsoPolicy;

#[cfg(all(test, feature = "all-guests"))]
mod fixtures;
#[cfg(all(test, feature = "all-guests"))]
use fixtures::*;
#[cfg(all(test, feature = "all-guests"))]
mod tests;
