//! Optional extensions of x86-64 hosts.
//!
//! SSE2 is the base of all native code. Processors without AVX are not only old: Atom
//! up to Tremont and many Pentium and Celeron processors have SSE4.2, and Rosetta has
//! no AVX before macOS 15. The extensions that came with AVX or later are missing on
//! all of them, or are there one at a time, such as SHA on Goldmont.
//!
//! AVX-512 and the extensions of vectors that only instructions of x86 guests need are
//! not in here. `rax_smir_x86_64::host` detects them.

use std::cell::Cell;
use std::ops::{BitOr, BitOrAssign};

use super::Baseline;

/// A set of optional extensions.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Extensions(u32);

impl Extensions {
    /// The base instructions, with SSE2.
    pub const NONE: Self = Self(0);
    pub const SSSE3: Self = Self(1 << 0);
    pub const SSE41: Self = Self(1 << 1);
    pub const SSE42: Self = Self(1 << 2);
    pub const POPCNT: Self = Self(1 << 3);
    /// `AESENC` and the other instructions of AES-NI.
    pub const AES: Self = Self(1 << 4);
    pub const PCLMULQDQ: Self = Self(1 << 5);
    /// `CMPXCHG16B`.
    pub const CX16: Self = Self(1 << 6);
    /// `LAHF` and `SAHF` in 64-bit mode.
    pub const LAHF: Self = Self(1 << 7);
    /// AVX, for which the operating system also saves the YMM registers.
    pub const AVX: Self = Self(1 << 8);
    pub const AVX2: Self = Self(1 << 9);
    pub const FMA: Self = Self(1 << 10);
    pub const F16C: Self = Self(1 << 11);
    pub const LZCNT: Self = Self(1 << 12);
    pub const BMI1: Self = Self(1 << 13);
    pub const BMI2: Self = Self(1 << 14);
    pub const MOVBE: Self = Self(1 << 15);
    pub const SHA: Self = Self(1 << 16);

    /// Every extension.
    pub const ALL: Self = Self(!0);

    /// What a processor with SSE4.2 and without AVX has: Westmere.
    pub const OLDER_THAN_AVX: Self = Self(Self::AVX.0 - 1);

    /// What such a processor lacks.
    pub const NEWER_THAN_WESTMERE: Self = Self::ALL.without(Self::OLDER_THAN_AVX);

    /// What the first processor with SSE4.2 lacks.
    pub const NEWER_THAN_NEHALEM: Self = Self::NEWER_THAN_WESTMERE
        .with(Self::AES)
        .with(Self::PCLMULQDQ);

    pub const fn contains(self, other: Self) -> bool {
        self.0 & other.0 == other.0
    }

    pub const fn is_empty(self) -> bool {
        self.0 == 0
    }

    /// `self` with `other`, also in a constant.
    pub const fn with(self, other: Self) -> Self {
        Self(self.0 | other.0)
    }

    /// `self` without `other`.
    pub const fn without(self, other: Self) -> Self {
        Self(self.0 & !other.0)
    }
}

impl BitOr for Extensions {
    type Output = Self;

    fn bitor(self, other: Self) -> Self {
        self.with(other)
    }
}

impl BitOrAssign for Extensions {
    fn bitor_assign(&mut self, other: Self) {
        *self = *self | other;
    }
}

thread_local! {
    /// What [`without`] takes away from this thread.
    static HIDDEN: Cell<Extensions> = const { Cell::new(Extensions::NONE) };
}

/// The extensions that native code must not use although the host may have them.
pub fn hidden() -> Extensions {
    let by_environment = match super::baseline() {
        None => Extensions::NONE,
        Some(Baseline::Sse42) => Extensions::NEWER_THAN_WESTMERE,
        Some(Baseline::Nehalem) => Extensions::NEWER_THAN_NEHALEM,
        Some(Baseline::AppleM1 | Baseline::Minimum) => Extensions::ALL,
    };
    by_environment | HIDDEN.get()
}

/// The extensions that native code can use on this host. There are none on hosts of
/// another architecture.
pub fn host() -> Extensions {
    detected().without(hidden())
}

/// Call `run` on this thread, whose lowerers then have a host without `extensions`.
#[doc(hidden)]
pub fn without<T>(extensions: Extensions, run: impl FnOnce() -> T) -> T {
    struct Restore(Extensions);
    impl Drop for Restore {
        fn drop(&mut self) {
            HIDDEN.set(self.0);
        }
    }
    let _restore = Restore(HIDDEN.replace(HIDDEN.get() | extensions));
    run()
}

#[cfg(not(target_arch = "x86_64"))]
fn detected() -> Extensions {
    Extensions::NONE
}

#[cfg(target_arch = "x86_64")]
fn detected() -> Extensions {
    use std::arch::is_x86_feature_detected as has;
    use std::sync::OnceLock;

    // CPUID traps in a virtual machine, so ask only once.
    static DETECTED: OnceLock<Extensions> = OnceLock::new();
    *DETECTED.get_or_init(|| {
        [
            (has!("ssse3"), Extensions::SSSE3),
            (has!("sse4.1"), Extensions::SSE41),
            (has!("sse4.2"), Extensions::SSE42),
            (has!("popcnt"), Extensions::POPCNT),
            (has!("aes"), Extensions::AES),
            (has!("pclmulqdq"), Extensions::PCLMULQDQ),
            (has!("cmpxchg16b"), Extensions::CX16),
            (has_lahf(), Extensions::LAHF),
            (has!("avx"), Extensions::AVX),
            (has!("avx2"), Extensions::AVX2),
            (has!("fma"), Extensions::FMA),
            (has!("f16c"), Extensions::F16C),
            (has!("lzcnt"), Extensions::LZCNT),
            (has!("bmi1"), Extensions::BMI1),
            (has!("bmi2"), Extensions::BMI2),
            (has!("movbe"), Extensions::MOVBE),
            (has!("sha"), Extensions::SHA),
        ]
        .into_iter()
        .filter(|(present, _)| *present)
        .fold(Extensions::NONE, |all, (_, extension)| all | extension)
    })
}

/// Whether CPUID.80000001H:ECX[0] is set, which the detection macro does not report.
#[cfg(target_arch = "x86_64")]
fn has_lahf() -> bool {
    use std::arch::x86_64::__cpuid;

    let last_leaf = __cpuid(0x8000_0000).eax;
    last_leaf >= 0x8000_0001 && __cpuid(0x8000_0001).ecx & 1 != 0
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_test_hides_extensions_from_its_thread() {
        let before = host();
        let inner = without(Extensions::AVX | Extensions::SHA, || {
            let outer = host();
            let nested = without(Extensions::AES, host);
            assert_eq!(nested, outer.without(Extensions::AES));
            assert_eq!(std::thread::spawn(host).join().unwrap(), before);
            outer
        });
        assert_eq!(inner, before.without(Extensions::AVX | Extensions::SHA));
        assert_eq!(host(), before);
    }

    #[test]
    fn processors_without_avx_have_only_the_older_extensions() {
        let older = [
            Extensions::SSSE3,
            Extensions::SSE41,
            Extensions::SSE42,
            Extensions::POPCNT,
            Extensions::AES,
            Extensions::PCLMULQDQ,
            Extensions::CX16,
            Extensions::LAHF,
        ];
        let all = older
            .into_iter()
            .fold(Extensions::NONE, |all, extension| all | extension);
        assert_eq!(all, Extensions::OLDER_THAN_AVX);
        assert!(Extensions::NEWER_THAN_WESTMERE.contains(Extensions::AVX | Extensions::SHA));
        let first = all.without(Extensions::NEWER_THAN_NEHALEM);
        assert_eq!(first, all.without(Extensions::AES | Extensions::PCLMULQDQ));
    }
}
