//! x86-64 host extensions that `Aarch64X86_64Lowerer` may emit.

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
    pub const fn baseline() -> Self {
        Self {
            sse42: false,
            popcnt: false,
            lzcnt: false,
            bmi1: false,
            bmi2: false,
            avx: false,
            avx2: false,
            fma: false,
            f16c: false,
            aes: false,
            pclmulqdq: false,
            sha: false,
            lahf: false,
            cmpxchg16b: false,
        }
    }

    /// Every extension that the lowerer can use.
    pub const fn all() -> Self {
        Self {
            sse42: true,
            popcnt: true,
            lzcnt: true,
            bmi1: true,
            bmi2: true,
            avx: true,
            avx2: true,
            fma: true,
            f16c: true,
            aes: true,
            pclmulqdq: true,
            sha: true,
            lahf: true,
            cmpxchg16b: true,
        }
    }

    /// `self` without the extensions that came with AVX or after it.
    fn without_avx(self) -> Self {
        Self {
            lzcnt: false,
            bmi1: false,
            bmi2: false,
            avx: false,
            avx2: false,
            fma: false,
            f16c: false,
            sha: false,
            ..self
        }
    }

    /// The extensions of the processor that runs this build. A build for another
    /// architecture cannot execute the code, so it reports the baseline, as does
    /// every host while `RAX_JIT_HOST_BASELINE` is set. The value `sse4.2` of the
    /// variable keeps the extensions older than AVX.
    pub fn detect() -> Self {
        #[cfg(target_arch = "x86_64")]
        {
            // CPUID traps in a virtual machine, so ask only once.
            static DETECTED: std::sync::OnceLock<HostFeatures> = std::sync::OnceLock::new();
            *DETECTED.get_or_init(|| match std::env::var_os("RAX_JIT_HOST_BASELINE") {
                None => Self::query(),
                Some(kept) if kept == "sse4.2" => Self::query().without_avx(),
                Some(_) => Self::baseline(),
            })
        }
        #[cfg(not(target_arch = "x86_64"))]
        Self::baseline()
    }

    #[cfg(target_arch = "x86_64")]
    fn query() -> Self {
        use std::arch::is_x86_feature_detected as has;
        // CPUID.80000001H:ECX[0] is LAHF_LM. The feature macro does not report
        // it.
        let extended = std::arch::x86_64::__cpuid(0x8000_0000).eax;
        let lahf = extended >= 0x8000_0001 && std::arch::x86_64::__cpuid(0x8000_0001).ecx & 1 != 0;
        Self {
            sse42: has!("ssse3") && has!("sse4.1") && has!("sse4.2"),
            popcnt: has!("popcnt"),
            lzcnt: has!("lzcnt"),
            bmi1: has!("bmi1"),
            bmi2: has!("bmi2"),
            avx: has!("avx"),
            avx2: has!("avx2"),
            fma: has!("fma"),
            f16c: has!("f16c"),
            aes: has!("aes"),
            pclmulqdq: has!("pclmulqdq"),
            sha: has!("sha"),
            lahf,
            cmpxchg16b: has!("cmpxchg16b"),
        }
    }
}
