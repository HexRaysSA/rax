//! Instruction-set extensions of the host.
//!
//! Lowering and admission ask [`host_feature_detected!`] for every extension
//! that native code needs. A test can examine the code for another processor
//! with [`with_host_level`]. Such code is executable only if this host has the
//! extensions of that processor.
//!
//! [`host_feature_detected!`]: crate::host_feature_detected

use std::cell::Cell;

/// Extensions of a generation of processors.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HostLevel {
    /// Westmere: SSE4.2, AES and PCLMULQDQ, without AVX.
    Sse42,
    /// Haswell: AVX2, FMA, F16C, BMI1, BMI2 and LZCNT.
    Avx2,
    /// Sapphire Rapids: AVX-512 with FP16, VBMI2, BITALG, BF16, VAES and GFNI.
    Avx512,
}

impl HostLevel {
    fn has(self, feature: &str) -> bool {
        match feature {
            "sse3" | "ssse3" | "sse4.1" | "sse4.2" | "popcnt" | "aes" | "pclmulqdq" => true,
            "avx" | "avx2" | "fma" | "f16c" | "bmi1" | "bmi2" | "lzcnt" | "rdrand" => {
                self != Self::Sse42
            }
            "adx" | "avxvnni" | "gfni" | "rdseed" | "sha" | "vaes" | "vpclmulqdq" => {
                self == Self::Avx512
            }
            // Only two processor generations have it.
            "avx512vp2intersect" => false,
            _ => self == Self::Avx512 && feature.starts_with("avx512"),
        }
    }
}

thread_local! {
    static LEVEL: Cell<Option<HostLevel>> = const { Cell::new(None) };
}

/// Run `body` with the extensions of `level` instead of those of this host.
/// This affects the calling thread. The code that `body` generates may only be
/// executed if this host has all extensions of `level`.
#[doc(hidden)]
pub fn with_host_level<R>(level: HostLevel, body: impl FnOnce() -> R) -> R {
    struct Restore(Option<HostLevel>);
    impl Drop for Restore {
        fn drop(&mut self) {
            LEVEL.set(self.0);
        }
    }
    let _restore = Restore(LEVEL.replace(Some(level)));
    body()
}

/// Whether [`with_host_level`] replaces the extensions of this host.
#[cfg(any(test, target_arch = "x86_64"))]
pub(crate) fn has_forced_level() -> bool {
    LEVEL.get().is_some()
}

/// `detected`, or the answer of the level that [`with_host_level`] selects.
#[cfg(any(test, target_arch = "x86_64"))]
pub(crate) fn resolve(feature: &str, detected: bool) -> bool {
    LEVEL.get().map_or(detected, |level| level.has(feature))
}

/// Whether native code can use a host extension. The names are those of
/// `std::is_x86_feature_detected!`.
#[cfg(target_arch = "x86_64")]
macro_rules! host_feature_detected {
    ($feature:tt) => {
        $crate::host::resolve($feature, std::is_x86_feature_detected!($feature))
    };
}
#[cfg(target_arch = "x86_64")]
pub(crate) use host_feature_detected;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_level_replaces_the_host_until_the_body_ends() {
        assert!(!has_forced_level());
        with_host_level(HostLevel::Avx512, || {
            assert!(resolve("avx512fp16", false));
            assert!(!resolve("sha512", true));
            with_host_level(HostLevel::Sse42, || {
                assert!(resolve("sse4.2", false));
                assert!(!resolve("avx", true));
            });
            assert!(resolve("avx", false));
        });
        assert!(!has_forced_level());
        assert!(resolve("avx", true));
        assert!(!resolve("avx", false));
    }
}
