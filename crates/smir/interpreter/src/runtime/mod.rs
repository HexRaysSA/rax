//! AArch64 JIT callbacks that reuse interpreter semantics.

mod pauth;
mod x86_64;

pub use pauth::Aarch64PauthRuntime;
pub use x86_64::{aarch64_x86_fp_helper, aarch64_x86_simd_helper};
