//! Host SIMD dispatch for packed x86 operations.
//!
//! The first call caches host features. Each operation selects a compatible
//! x86 or Arm implementation and falls back to scalar code when necessary.
//! Only the dispatchers and scalar implementations are public.

use std::sync::OnceLock;

mod compare;
mod floating_point;
mod integer;
mod logic;
mod min_max;
mod multiply;
mod shifts;
mod shuffle;

#[cfg(test)]
mod tests;

pub use compare::*;
pub use floating_point::*;
pub use integer::*;
pub use logic::*;
pub use min_max::*;
pub use multiply::*;
pub use shifts::*;
pub use shuffle::*;

/// One 128-bit XMM register.
pub type Xmm = [u64; 2];

/// One 256-bit YMM register, low half first.
pub type Ymm = [Xmm; 2];

/// Cached host SIMD capabilities (detected on first use)
#[derive(Clone, Copy, Debug)]
pub struct SimdCapabilities {
    // x86_64 features
    pub sse2: bool,
    pub sse3: bool,
    pub ssse3: bool,
    pub sse4_1: bool,
    pub sse4_2: bool,
    pub avx: bool,
    pub avx2: bool,
    pub fma: bool,
    pub avx512f: bool,
    pub avx512bw: bool,
    pub avx512vl: bool,
    // aarch64 features
    pub neon: bool,
}

/// Global cached capabilities
static HOST_CAPS: OnceLock<SimdCapabilities> = OnceLock::new();

impl SimdCapabilities {
    /// Detect host CPU capabilities (cached after first call)
    #[inline]
    pub fn get() -> &'static SimdCapabilities {
        HOST_CAPS.get_or_init(Self::detect)
    }

    fn detect() -> SimdCapabilities {
        #[cfg(target_arch = "x86_64")]
        {
            SimdCapabilities {
                sse2: std::arch::is_x86_feature_detected!("sse2"),
                sse3: std::arch::is_x86_feature_detected!("sse3"),
                ssse3: std::arch::is_x86_feature_detected!("ssse3"),
                sse4_1: std::arch::is_x86_feature_detected!("sse4.1"),
                sse4_2: std::arch::is_x86_feature_detected!("sse4.2"),
                avx: std::arch::is_x86_feature_detected!("avx"),
                avx2: std::arch::is_x86_feature_detected!("avx2"),
                fma: std::arch::is_x86_feature_detected!("fma"),
                avx512f: std::arch::is_x86_feature_detected!("avx512f"),
                avx512bw: std::arch::is_x86_feature_detected!("avx512bw"),
                avx512vl: std::arch::is_x86_feature_detected!("avx512vl"),
                neon: false,
            }
        }
        #[cfg(target_arch = "aarch64")]
        {
            SimdCapabilities {
                sse2: false,
                sse3: false,
                ssse3: false,
                sse4_1: false,
                sse4_2: false,
                avx: false,
                avx2: false,
                fma: false,
                avx512f: false,
                avx512bw: false,
                avx512vl: false,
                neon: std::arch::is_aarch64_feature_detected!("neon"),
            }
        }
        #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
        {
            SimdCapabilities {
                sse2: false,
                sse3: false,
                ssse3: false,
                sse4_1: false,
                sse4_2: false,
                avx: false,
                avx2: false,
                fma: false,
                avx512f: false,
                avx512bw: false,
                avx512vl: false,
                neon: false,
            }
        }
    }
}
