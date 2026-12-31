//! JIT callbacks and tables that reuse interpreter semantics.

#[cfg(feature = "jit")]
mod pauth;
#[cfg(feature = "jit")]
mod x86_64;
mod x86_estimates;
#[cfg(all(feature = "jit", target_arch = "aarch64"))]
mod x86_guest;

#[cfg(feature = "jit")]
pub use pauth::Aarch64PauthRuntime;
#[cfg(feature = "jit")]
pub use x86_64::{aarch64_x86_fp_helper, aarch64_x86_simd_helper};
pub use x86_estimates::X86_ESTIMATE_TABLE;
#[cfg(all(feature = "jit", target_arch = "aarch64"))]
pub use x86_guest::x86_aarch64_op_helper;
