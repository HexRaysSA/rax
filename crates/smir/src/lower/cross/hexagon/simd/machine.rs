//! Instruction set and block size of the emitted vector code.
#[cfg(target_arch = "x86_64")]
use std::sync::OnceLock;

#[cfg(target_arch = "x86_64")]
use rax_core::extensions::x86_64::{self as extensions, Extensions};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in super::super) enum Machine {
    Neon,
    /// SSE4.2 in blocks of 128 bits, for a host without AVX2 or F16C.
    Sse,
    /// AVX2 with the conversions of F16C, in blocks of 128 bits only.
    Avx,
    /// The same with blocks of 256 bits.
    Avx2,
    /// AVX-512 F, BW, CD, DQ and VL for blocks of 512 bits. Shorter blocks have
    /// the code of `Avx2`.
    Avx512,
}

/// What this host can execute, and the best choice for it.
#[cfg(target_arch = "x86_64")]
fn host() -> Option<[Machine; 2]> {
    static HOST: OnceLock<[Machine; 2]> = OnceLock::new();
    if !extensions::host().contains(Extensions::AVX2 | Extensions::F16C) {
        let suitable = extensions::host().contains(Extensions::SSE42);
        return suitable.then_some([Machine::Sse; 2]);
    }
    Some(*HOST.get_or_init(|| {
        use std::arch::is_x86_feature_detected as has;
        let long = has!("avx512f")
            && has!("avx512bw")
            && has!("avx512cd")
            && has!("avx512dq")
            && has!("avx512vl");
        let greatest = if long { Machine::Avx512 } else { Machine::Avx2 };
        // Rosetta keeps the high halves of YMM registers in memory. Blocks of
        // 128 bits take between 40% and 80% of the time there.
        let best = if translated() { Machine::Avx } else { greatest };
        [greatest, best]
    }))
}

/// Whether Rosetta translates this program, on macOS or in a Linux guest.
#[cfg(target_arch = "x86_64")]
fn translated() -> bool {
    use std::arch::x86_64::__cpuid;
    if __cpuid(0x8000_0000).eax < 0x8000_0002 {
        return false;
    }
    let name = __cpuid(0x8000_0002);
    let words = [name.eax, name.ebx, name.ecx];
    words.map(u32::to_le_bytes).as_flattened() == b"VirtualApple"
}

impl Machine {
    /// The instruction set for this host, or None without a suitable one. A
    /// caller can ask for blocks of other sizes, given in bits, as far as the
    /// host has them.
    pub(in super::super) fn select(blocks: Option<u16>) -> Option<Self> {
        #[cfg(target_arch = "aarch64")]
        {
            let _ = blocks;
            Some(Self::Neon)
        }
        #[cfg(target_arch = "x86_64")]
        {
            let [greatest, best] = host()?;
            let wanted = match blocks {
                None => best,
                Some(_) if greatest == Self::Sse => Self::Sse,
                Some(..256) => Self::Avx,
                Some(256..512) => Self::Avx2,
                Some(512..) => Self::Avx512,
            };
            Some(if wanted.longest() > greatest.longest() {
                greatest
            } else {
                wanted
            })
        }
        #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
        {
            let _ = blocks;
            None
        }
    }

    /// The better choice for code that mostly converts to binary16. Rosetta calls
    /// a function for each of these instructions, which takes as long for four
    /// numbers as for eight.
    pub(in super::super) fn for_halves(self) -> Self {
        if self == Self::Avx { Self::Avx2 } else { self }
    }

    /// Frame cells of the longest block.
    pub(super) fn longest(self) -> usize {
        match self {
            Self::Neon | Self::Sse | Self::Avx => 2,
            Self::Avx2 => 4,
            Self::Avx512 => 8,
        }
    }
}
