//! AArch64 host lowering and thread policy.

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
