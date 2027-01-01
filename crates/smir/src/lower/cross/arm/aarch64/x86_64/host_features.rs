//! x86-64 host extensions that `Aarch64X86_64Lowerer` may emit.

use rax_core::extensions::x86_64::{Extensions, host};

/// Instruction set extensions of the host that executes the lowered code.
///
/// The baseline is SSE2. Every other extension is optional, whatever the
/// compiler flags of this build are.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct HostFeatures {
    /// SSSE3, SSE4.1 and SSE4.2, which every host with one of the wider
    /// extensions below also has.
    pub sse42: bool,
    pub popcnt: bool,
    pub lzcnt: bool,
    pub bmi1: bool,
    pub bmi2: bool,
    /// AVX with operating system support for the YMM state.
    pub avx: bool,
    pub avx2: bool,
    pub fma: bool,
    pub f16c: bool,
    pub aes: bool,
    pub pclmulqdq: bool,
    pub sha: bool,
    /// `LAHF` and `SAHF` in 64-bit mode.
    pub lahf: bool,
    pub cmpxchg16b: bool,
}

impl HostFeatures {
    /// Only what every x86-64 processor has.
    pub fn baseline() -> Self {
        Self::of(Extensions::NONE)
    }

    /// Every extension that the lowerer can use.
    pub fn all() -> Self {
        Self::of(Extensions::ALL)
    }

    /// Whether there is code for fused operations. Without FMA, it has several
    /// instructions of SSE4.2 for one, see [`crate::lower::x86_64::older_hosts`].
    pub(super) fn has_fused_operations(&self) -> bool {
        self.fma || self.sse42
    }

    /// Whether there is code for conversions from and to halves, with F16C or with
    /// several instructions of SSE4.2.
    pub(super) fn converts_halves(&self) -> bool {
        self.f16c || self.sse42
    }

    /// The extensions of the processor that runs this build. A build for another
    /// architecture cannot execute the code, so it reports the baseline. With
    /// `RAX_JIT_HOST_BASELINE` or in a test, there are fewer.
    pub fn detect() -> Self {
        Self::of(host())
    }

    fn of(host: Extensions) -> Self {
        let sse42 = Extensions::SSSE3 | Extensions::SSE41 | Extensions::SSE42;
        Self {
            sse42: host.contains(sse42),
            popcnt: host.contains(Extensions::POPCNT),
            lzcnt: host.contains(Extensions::LZCNT),
            bmi1: host.contains(Extensions::BMI1),
            bmi2: host.contains(Extensions::BMI2),
            avx: host.contains(Extensions::AVX),
            avx2: host.contains(Extensions::AVX2),
            fma: host.contains(Extensions::FMA),
            f16c: host.contains(Extensions::F16C),
            aes: host.contains(Extensions::AES),
            pclmulqdq: host.contains(Extensions::PCLMULQDQ),
            sha: host.contains(Extensions::SHA),
            lahf: host.contains(Extensions::LAHF),
            cmpxchg16b: host.contains(Extensions::CX16),
        }
    }
}
