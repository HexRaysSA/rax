//! Differential verification of native regions against direct execution.
//!
//! `replay` runs a region natively, restores the entry state and compares the
//! result with the interpreter. `access_log` holds the bounded memory trace that
//! both executions record and the undo log of the native run.

mod access_log;
#[cfg(all(feature = "smir-jit", target_arch = "x86_64"))]
mod descriptor_state;
#[cfg(all(feature = "smir-jit", target_arch = "x86_64"))]
mod replay;
#[cfg(all(test, feature = "smir-jit", target_arch = "x86_64"))]
mod tests;
#[cfg(any(test, all(feature = "smir-jit", target_arch = "x86_64")))]
mod vsib_stop;

#[cfg(all(feature = "smir-jit", target_arch = "x86_64"))]
pub(crate) use access_log::StoredPlace;
#[cfg(all(feature = "smir-jit", target_arch = "x86_64"))]
pub(super) use access_log::{JIT_VERIFY_MEM_LOG_LIMIT, JIT_VERIFY_MEM_TRACE_LIMIT};
#[cfg(any(test, all(feature = "smir-jit", target_arch = "x86_64")))]
pub(crate) use vsib_stop::JitVerifyVsibStop;
