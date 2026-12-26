//! AArch64 JIT callbacks that reuse interpreter semantics.

mod pauth;
mod x86_64;
#[cfg(target_arch = "aarch64")]
mod x86_guest;

pub use pauth::Aarch64PauthRuntime;
pub use x86_64::{aarch64_x86_fp_helper, aarch64_x86_simd_helper};
#[cfg(target_arch = "aarch64")]
pub use x86_guest::{X86_AARCH64_ESTIMATE_TABLE, x86_aarch64_op_helper};
