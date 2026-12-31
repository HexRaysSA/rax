//! Instruction-set extensions of the host.
//!
//! Lowering and admission ask [`host_feature_detected!`] for every extension
//! that native code needs. [`WithoutAvx512`] selects the code for a processor
//! with AVX2 on one that also has AVX-512. A test can examine the code for
//! another processor with [`with_host_level`]. Such code is executable only if
//! this host has the extensions of that processor.
//!
//! AVX, AVX2, FMA and F16C count as absent on a host that lacks one of them, and
//! so do the later extensions with VEX or EVEX instructions. Native code thus
//! never mixes sequences of SSE instructions with YMM registers. A process with
//! `RAX_JIT_HOST_BASELINE` in its environment uses the code for such a host.
//!
//! [`host_feature_detected!`]: crate::host_feature_detected

use std::cell::Cell;
use std::marker::PhantomData;

/// Extensions of a generation of processors.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HostLevel {
    /// Westmere: SSE4.2, AES and PCLMULQDQ, without AVX.
    Sse42,
    /// Piledriver: AVX, FMA, F16C, BMI1 and LZCNT, without AVX2 and BMI2.
    Avx,
    /// Haswell: AVX2, FMA, F16C, BMI1, BMI2 and LZCNT.
    Avx2,
    /// Sapphire Rapids: AVX-512 with FP16, VBMI2, BITALG, BF16, VAES and GFNI.
    Avx512,
}

impl HostLevel {
    fn has(self, feature: &str) -> bool {
        match feature {
            "sse3" | "ssse3" | "sse4.1" | "sse4.2" | "popcnt" | "aes" | "pclmulqdq" => true,
            "avx" | "fma" | "f16c" | "bmi1" | "lzcnt" => self != Self::Sse42,
            "avx2" | "bmi2" | "rdrand" => !matches!(self, Self::Sse42 | Self::Avx),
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
    /// Whether a [`WithoutAvx512`] exists.
    static AVOIDS_AVX512: Cell<bool> = const { Cell::new(false) };
}

/// While this exists, admission and lowering in its thread do not use AVX-512
/// or AVX10, although the host may have them.
#[must_use]
pub struct WithoutAvx512 {
    outer: bool,
    // The value has to end in its thread.
    _thread: PhantomData<*const ()>,
}

impl WithoutAvx512 {
    pub fn enter() -> Self {
        Self {
            outer: AVOIDS_AVX512.replace(true),
            _thread: PhantomData,
        }
    }
}

impl Drop for WithoutAvx512 {
    fn drop(&mut self) {
        AVOIDS_AVX512.set(self.outer);
    }
}

/// Whether native code can use AVX-512: this host has it, and there is no
/// [`WithoutAvx512`].
pub fn has_avx512() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        host_feature_detected!("avx512f")
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        false
    }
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

/// Extensions of which a part counts as none.
#[cfg(any(test, target_arch = "x86_64"))]
const AVX2_LEVEL: [&str; 4] = ["avx", "avx2", "fma", "f16c"];

/// Whether `RAX_JIT_HOST_BASELINE` limits native code of this process to
/// [`HostLevel::Sse42`].
#[cfg(target_arch = "x86_64")]
fn is_limited() -> bool {
    static LIMITED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *LIMITED.get_or_init(|| std::env::var_os("RAX_JIT_HOST_BASELINE").is_some())
}

/// Whether native code can use VEX and EVEX instructions.
#[cfg(any(test, target_arch = "x86_64"))]
fn has_avx2_level() -> bool {
    match LEVEL.get() {
        Some(level) => AVX2_LEVEL.iter().all(|feature| level.has(feature)),
        #[cfg(target_arch = "x86_64")]
        None => {
            std::is_x86_feature_detected!("avx2")
                && std::is_x86_feature_detected!("avx")
                && std::is_x86_feature_detected!("fma")
                && std::is_x86_feature_detected!("f16c")
                && !is_limited()
        }
        #[cfg(not(target_arch = "x86_64"))]
        None => true,
    }
}

/// Whether the instructions of an extension of vector registers have a VEX or
/// EVEX prefix. Those of GFNI also have a legacy form.
#[cfg(any(test, target_arch = "x86_64"))]
#[inline]
fn needs_avx2_level(feature: &str) -> bool {
    feature.starts_with("avx")
        || matches!(
            feature,
            "fma" | "f16c" | "vaes" | "vpclmulqdq" | "sha512" | "sm3" | "sm4"
        )
}

/// Whether this host, which has `feature`, lets native code use it.
#[cfg(any(test, target_arch = "x86_64"))]
#[inline]
fn permits(feature: &str) -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        !is_limited() || HostLevel::Sse42.has(feature)
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        let _ = feature;
        true
    }
}

/// Whether an extension that needs AVX may be looked up in the CPU
/// identification of this host.
#[cfg(any(test, target_arch = "x86_64"))]
pub(crate) fn can_probe_avx() -> bool {
    !has_forced_level() && has_avx2_level()
}

/// Whether an extension that needs AVX-512 may be looked up in the CPU
/// identification of this host.
#[cfg(any(test, target_arch = "x86_64"))]
pub(crate) fn can_probe_avx512() -> bool {
    can_probe_avx() && !AVOIDS_AVX512.get()
}

/// `detected`, or the answer of the level that [`with_host_level`] selects.
/// AVX-512 is absent while a [`WithoutAvx512`] exists, and every extension that
/// needs AVX on a host with only a part of [`AVX2_LEVEL`].
#[cfg(any(test, target_arch = "x86_64"))]
#[inline]
pub(crate) fn resolve(feature: &str, detected: bool) -> bool {
    let is_present = match LEVEL.get() {
        Some(level) => level.has(feature),
        None => detected && permits(feature),
    };
    is_present
        && !(feature.starts_with("avx512") && AVOIDS_AVX512.get())
        && (!needs_avx2_level(feature) || has_avx2_level())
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
        assert!(resolve("sse3", true));
        assert!(!resolve("avx", false));
    }

    #[test]
    fn a_part_of_the_vex_extensions_counts_as_none() {
        assert!(HostLevel::Avx.has("avx") && !HostLevel::Avx.has("avx2"));
        with_host_level(HostLevel::Avx, || {
            for feature in AVX2_LEVEL {
                assert!(!resolve(feature, true), "{feature}");
            }
            assert!(resolve("bmi1", false));
            assert!(resolve("sse4.2", false));
        });
        with_host_level(HostLevel::Avx2, || {
            for feature in AVX2_LEVEL {
                assert!(resolve(feature, false), "{feature}");
            }
            assert!(!resolve("vaes", true));
        });
        for feature in ["avxvnni", "avx512f", "vaes", "sm3", "avx"] {
            assert!(needs_avx2_level(feature), "{feature}");
        }
        for feature in ["gfni", "sha", "aes", "bmi2", "sse4.2"] {
            assert!(!needs_avx2_level(feature), "{feature}");
        }
    }

    #[test]
    fn avx512_is_absent_until_the_last_guard_ends() {
        if !has_avx2_level() {
            return;
        }
        assert!(can_probe_avx512());
        let outer = WithoutAvx512::enter();
        drop(WithoutAvx512::enter());
        assert!(!has_avx512());
        assert!(!can_probe_avx512());
        assert!(!resolve("avx512f", true));
        assert!(resolve("avx2", true));
        with_host_level(HostLevel::Avx512, || {
            assert!(!resolve("avx512bw", false));
            assert!(resolve("gfni", false));
        });
        drop(outer);
        assert!(resolve("avx512f", true));
        assert!(can_probe_avx512());
    }
}
