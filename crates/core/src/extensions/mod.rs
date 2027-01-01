//! Instruction set extensions of the host that native code can use.
//!
//! Lowerers, stubs and admission checks ask this module and not the detection
//! macros of the standard library. `RAX_JIT_HOST_BASELINE` in the environment, or a
//! test, can then take extensions away from all of them at once, so that a new
//! processor runs the code for an old one.
//!
//! Functions of RAX itself, such as the hash functions, detect their host on their
//! own: they are no native code of a guest.

use std::sync::OnceLock;

pub mod aarch64;
pub mod x86_64;

/// What `RAX_JIT_HOST_BASELINE` leaves to native code.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Baseline {
    /// The value `sse4.2`: an x86-64 processor without AVX and the extensions that
    /// came with it or later. The same as [`Self::Minimum`] on other hosts.
    Sse42,
    /// The value `nehalem`: the same without AES-NI and PCLMULQDQ, which is the first
    /// processor with SSE4.2. Code for x86 guests keeps both.
    Nehalem,
    /// The value `apple-m1`: an AArch64 processor of Armv8.4 without the extensions of
    /// Armv8.6 and Armv8.7. The same as [`Self::Minimum`] on other hosts.
    AppleM1,
    /// Any other value: only what every processor of the architecture has.
    Minimum,
}

/// The value of `RAX_JIT_HOST_BASELINE`, or `None` if native code can use every
/// extension of the host.
pub fn baseline() -> Option<Baseline> {
    // Processes set the variable before they start, and each region asks for it.
    static BASELINE: OnceLock<Option<Baseline>> = OnceLock::new();
    *BASELINE.get_or_init(|| {
        let value = std::env::var_os("RAX_JIT_HOST_BASELINE")?;
        Some(match value.to_str() {
            Some("sse4.2") => Baseline::Sse42,
            Some("nehalem") => Baseline::Nehalem,
            Some("apple-m1") => Baseline::AppleM1,
            _ => Baseline::Minimum,
        })
    })
}
