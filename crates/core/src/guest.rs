//! Guest settings shared by decoders, execution engines and machine configuration.

use serde::{Deserialize, Serialize};

/// Host threading policy for multi-vCPU VMM execution (`--threading-mode`).
#[derive(Clone, Copy, Debug, Default, Deserialize, Serialize, PartialEq, Eq)]
#[cfg_attr(feature = "cli", derive(clap::ValueEnum))]
#[serde(rename_all = "snake_case")]
pub enum ThreadingMode {
    /// One host thread per vCPU when the machine has several vCPUs, the wall
    /// clock and no `--snapshot-at` or `--snapshot-interval`. Round-robin turns
    /// otherwise.
    #[default]
    Auto,
    /// The same as `auto`, except that retired clock modes reject this value.
    Parallel,
    /// Round-robin turns on a single thread for software vCPUs. The vCPUs of a
    /// KVM guest still run at the same time.
    Deterministic,
}

/// Ordering of plain x86 guest accesses on AArch64 hosts (`--tso-policy`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Deserialize, Serialize)]
#[cfg_attr(feature = "cli", derive(clap::ValueEnum))]
#[serde(rename_all = "snake_case")]
pub enum TsoPolicy {
    /// Total store order while several host threads run CPUs of the guest, in
    /// hardware if the host offers it. No additional cost otherwise.
    #[default]
    Auto,
    /// Total store order in software, also with a single CPU.
    Strict,
    /// The order of the host, which is unsafe for guests whose threads
    /// communicate without locked instructions or fences.
    Relaxed,
}

#[derive(Clone, Copy, Debug, Deserialize, Serialize, PartialEq, Eq)]
#[cfg_attr(feature = "cli", derive(clap::ValueEnum))]
#[serde(rename_all = "snake_case")]
pub enum Endianness {
    Little,
    Big,
}

impl Default for Endianness {
    fn default() -> Self {
        Endianness::Little
    }
}

#[derive(Clone, Copy, Debug, Deserialize, Serialize, PartialEq, Eq)]
#[cfg_attr(feature = "cli", derive(clap::ValueEnum))]
#[serde(rename_all = "snake_case")]
pub enum HexagonIsa {
    V4,
    V5,
    V55,
    V60,
    V62,
    V65,
    V66,
    V67,
    V68,
    V69,
}

impl Default for HexagonIsa {
    fn default() -> Self {
        HexagonIsa::V68
    }
}

#[derive(Clone, Copy, Debug, Deserialize, Serialize, PartialEq, Eq)]
#[cfg_attr(feature = "cli", derive(clap::ValueEnum))]
#[serde(rename_all = "snake_case")]
pub enum ArchKind {
    X86_64,
    Hexagon,
    /// ARM 64-bit (AArch64/ARMv8-A 64-bit mode)
    Aarch64,
    /// ARM 32-bit ARMv7-A (Cortex-A series)
    Armv7a,
    /// ARM 32-bit ARMv8-A (AArch32 mode). Not implemented: no backend creates this CPU.
    Armv8a32,
    /// ARM Cortex-M (Thumb-2). Machines use a Cortex-M4 (ARMv7E-M) without an FPU.
    CortexM,
    /// ARM Cortex-R (real-time processors). Not implemented: no backend creates this CPU.
    CortexR,
    /// RISC-V 64-bit (RV64GCV with bit-manipulation and scalar crypto extensions).
    Riscv64,
    /// ARM 32-bit ARMv5TEJ / ARM926EJ-S (Versatile/PB & Integrator/CP).
    /// Note: Appended at index 8 to preserve existing bincode checkpoint discriminants 0..=7.
    Armv5tej,
}

impl Default for ArchKind {
    fn default() -> Self {
        ArchKind::X86_64
    }
}

/// ARM 32-bit (AArch32) architecture version.
/// Covers ARMv4 through ARMv8-A in AArch32 mode (including Intel XScale & Wireless MMX).
///
/// Note: Variants `V6..=V8A32` retain declaration indices `0..=6` to preserve
/// binary compatibility with existing bincode-serialized v8 checkpoints; pre-v6
/// and XScale variants are appended at indices `7..=14`.
#[derive(Clone, Copy, Debug, Deserialize, Serialize, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "cli", derive(clap::ValueEnum))]
#[serde(rename_all = "snake_case")]
pub enum Aarch32Isa {
    /// ARMv6: ARM1136, ARM1176, ARM11MPCore
    /// Features: SIMD in GPRs, exclusive access, TrustZone (v6Z)
    V6,
    /// ARMv6T2: Thumb-2 technology
    /// Features: 32-bit Thumb, IT blocks, bit field ops
    V6T2,
    /// ARMv6K: Kernel extensions
    /// Features: CLREX, memory barriers, multiprocessing
    V6K,
    /// ARMv7-A: Cortex-A5, A7, A8, A9, A15, A17
    /// Features: VFP, NEON, virtualization extensions (optional)
    V7A,
    /// ARMv7-A with virtualization: Cortex-A15, A17
    /// Features: HYP mode, stage-2 translation
    V7AVirt,
    /// ARMv7-A with LPAE: Large Physical Address Extension
    /// Features: 40-bit physical addresses, long descriptors
    V7ALpae,
    /// ARMv8-A AArch32: Cortex-A32 (32-bit only), Cortex-A35 in AArch32 state
    /// Features: Crypto extensions, CRC32, all v8 mandatory
    V8A32,
    /// ARMv4: StrongARM SA-110, SA-1100, SA-1110 (32-bit ARM only, no Thumb, no BX)
    V4,
    /// ARMv4T: ARM7TDMI, ARM9TDMI, ARM920T, ARM922T, TI925T (Thumb-1 + BX-only interworking)
    V4T,
    /// ARMv5T: ARM1020T (adds BLX, CLZ, BKPT, *2 coproc, load-PC interworking)
    V5T,
    /// ARMv5TE: ARM946E-S, ARM966E-S (adds LDRD/STRD, PLD, MCRR/MRRC, EDSP, CPSR.Q)
    V5TE,
    /// ARMv5TEJ: ARM926EJ-S, ARM1026EJ-S (adds Jazelle DBX BXJ/CPSR.J/CP14)
    V5TEJ,
    /// Intel XScale (PXA255 / IXP4xx: ARMv5TE + CP0 40-bit acc0 DSP + CP15 CPAR)
    Xscale,
    /// Intel Wireless MMX (PXA270: XScale + CP0/CP1 64-bit wR0..wR15 SIMD v1)
    Iwmmxt,
    /// Intel/Marvell Wireless MMX 2 (PXA3xx / Armada: iwMMXt v2 SIMD extensions)
    Iwmmxt2,
}

impl Default for Aarch32Isa {
    fn default() -> Self {
        Aarch32Isa::V7A
    }
}

impl Aarch32Isa {
    /// Default AArch32 ISA when none was explicitly selected for `arch`.
    pub const fn default_for_arch(arch: ArchKind) -> Self {
        match arch {
            ArchKind::Armv5tej => Aarch32Isa::V5TEJ,
            _ => Aarch32Isa::V7A,
        }
    }

    /// Monotonic architectural generation rank for comparisons across non-sequential
    /// bincode enum discriminants.
    pub const fn arch_rank(&self) -> u8 {
        match self {
            Aarch32Isa::V4 => 0,
            Aarch32Isa::V4T => 1,
            Aarch32Isa::V5T => 2,
            Aarch32Isa::V5TE => 3,
            Aarch32Isa::Xscale => 4,
            Aarch32Isa::Iwmmxt => 5,
            Aarch32Isa::Iwmmxt2 => 6,
            Aarch32Isa::V5TEJ => 7,
            Aarch32Isa::V6 => 8,
            Aarch32Isa::V6K => 9,
            Aarch32Isa::V6T2 => 10,
            Aarch32Isa::V7A => 11,
            Aarch32Isa::V7AVirt => 12,
            Aarch32Isa::V7ALpae => 13,
            Aarch32Isa::V8A32 => 14,
        }
    }

    /// Returns true if this selector belongs to the pre-ARMv6 family (`V4..=Iwmmxt2`).
    pub const fn is_pre_v6(&self) -> bool {
        matches!(
            self,
            Aarch32Isa::V4
                | Aarch32Isa::V4T
                | Aarch32Isa::V5T
                | Aarch32Isa::V5TE
                | Aarch32Isa::V5TEJ
                | Aarch32Isa::Xscale
                | Aarch32Isa::Iwmmxt
                | Aarch32Isa::Iwmmxt2
        )
    }

    /// Returns true if 16-bit Thumb-1 execution is supported (`ARMv4T+`).
    pub const fn has_thumb1(&self) -> bool {
        !matches!(self, Aarch32Isa::V4)
    }

    /// Returns true if this version supports 32-bit Thumb-2 (`ARMv6T2`, `ARMv7+`).
    pub const fn has_thumb2(&self) -> bool {
        matches!(
            self,
            Aarch32Isa::V6T2
                | Aarch32Isa::V7A
                | Aarch32Isa::V7AVirt
                | Aarch32Isa::V7ALpae
                | Aarch32Isa::V8A32
        )
    }

    /// Returns true if `BX Rm` is supported (`ARMv4T+`).
    pub const fn has_bx(&self) -> bool {
        !matches!(self, Aarch32Isa::V4)
    }

    /// Returns true if `BLX` is supported (`ARMv5T+`).
    pub const fn has_blx(&self) -> bool {
        !matches!(self, Aarch32Isa::V4 | Aarch32Isa::V4T)
    }

    /// Canonical lowercase identifier used in JSON oracle records and CLI output.
    pub const fn as_str(&self) -> &'static str {
        match self {
            Aarch32Isa::V4 => "v4",
            Aarch32Isa::V4T => "v4t",
            Aarch32Isa::V5T => "v5t",
            Aarch32Isa::V5TE => "v5te",
            Aarch32Isa::V5TEJ => "v5tej",
            Aarch32Isa::Xscale => "xscale",
            Aarch32Isa::Iwmmxt => "iwmmxt",
            Aarch32Isa::Iwmmxt2 => "iwmmxt2",
            Aarch32Isa::V6 => "v6",
            Aarch32Isa::V6K => "v6k",
            Aarch32Isa::V6T2 => "v6t2",
            Aarch32Isa::V7A => "v7-a",
            Aarch32Isa::V7AVirt => "v7-a-virt",
            Aarch32Isa::V7ALpae => "v7-a-lpae",
            Aarch32Isa::V8A32 => "v8-a32",
        }
    }

    /// Parse an ISA or CPU core alias (`v4`, `sa1100`, `v4t`, `arm7tdmi`, `ti925t`,
    /// `v5t`, `v5te`, `arm946e-s`, `v5tej`, `arm926ej-s`, `xscale`, `iwmmxt`, `iwmmxt2`,
    /// `v6`, `v6k`, `v6t2`, `v7-a`, `v8-a32`). The alias `arm922t` selects `v5t`,
    /// although that core implements ARMv4T; use `v4t` for its real profile.
    pub fn parse_name(raw: &str) -> Option<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "v4" | "armv4" | "sa1100" | "sa-1100" | "strongarm" => Some(Aarch32Isa::V4),
            "v4t" | "armv4t" | "arm7tdmi" | "arm920t" | "ti925t" => Some(Aarch32Isa::V4T),
            "v5t" | "armv5t" | "arm922t" | "arm1020t" => Some(Aarch32Isa::V5T),
            "v5te" | "armv5te" | "arm946" | "arm946e-s" | "arm946es" => Some(Aarch32Isa::V5TE),
            "v5tej" | "armv5tej" | "arm926" | "arm926ej-s" | "arm926ejs" => Some(Aarch32Isa::V5TEJ),
            "xscale" | "pxa255" | "ixp4xx" => Some(Aarch32Isa::Xscale),
            "iwmmxt" | "wmmx" | "pxa270" => Some(Aarch32Isa::Iwmmxt),
            "iwmmxt2" | "wmmx2" | "pxa3xx" => Some(Aarch32Isa::Iwmmxt2),
            "v6" | "armv6" | "arm1136" => Some(Aarch32Isa::V6),
            "v6k" | "armv6k" | "armv6kz" | "arm1176" => Some(Aarch32Isa::V6K),
            "v6t2" | "armv6t2" | "arm1156" => Some(Aarch32Isa::V6T2),
            "v7" | "v7a" | "v7-a" | "armv7" | "armv7a" | "armv7-a" => Some(Aarch32Isa::V7A),
            "v7a-virt" | "v7-a-virt" => Some(Aarch32Isa::V7AVirt),
            "v7a-lpae" | "v7-a-lpae" => Some(Aarch32Isa::V7ALpae),
            "v8" | "v8a32" | "v8-a32" | "armv8" | "armv8-a32" | "armv8-compat" => {
                Some(Aarch32Isa::V8A32)
            }
            _ => None,
        }
    }

    /// Returns true if ARMv5TE Enhanced DSP instructions & `CPSR.Q` are supported.
    pub const fn has_edsp(&self) -> bool {
        !matches!(self, Aarch32Isa::V4 | Aarch32Isa::V4T | Aarch32Isa::V5T)
    }

    /// Returns true if Jazelle DBX (`BXJ`, `CPSR.J`, CP14 `opc1=7`) is supported.
    pub const fn has_jazelle(&self) -> bool {
        matches!(
            self,
            Aarch32Isa::V5TEJ
                | Aarch32Isa::V6
                | Aarch32Isa::V6T2
                | Aarch32Isa::V6K
                | Aarch32Isa::V7A
                | Aarch32Isa::V7AVirt
                | Aarch32Isa::V7ALpae
                | Aarch32Isa::V8A32
        )
    }

    /// Returns true if Intel XScale CP0 `acc0` and CP15 `CPAR` are supported.
    pub const fn has_xscale(&self) -> bool {
        matches!(
            self,
            Aarch32Isa::Xscale | Aarch32Isa::Iwmmxt | Aarch32Isa::Iwmmxt2
        )
    }

    /// Returns true if Wireless MMX (`iwMMXt` v1 or v2) is supported.
    pub const fn has_iwmmxt(&self) -> bool {
        matches!(self, Aarch32Isa::Iwmmxt | Aarch32Isa::Iwmmxt2)
    }

    /// Returns true if Wireless MMX 2 (`iwMMXt2`) is supported.
    pub const fn has_iwmmxt2(&self) -> bool {
        matches!(self, Aarch32Isa::Iwmmxt2)
    }

    /// Returns true if this version supports NEON
    pub fn has_neon(&self) -> bool {
        matches!(
            self,
            Aarch32Isa::V7A | Aarch32Isa::V7AVirt | Aarch32Isa::V7ALpae | Aarch32Isa::V8A32
        )
    }

    /// Returns true if this version supports virtualization
    pub fn has_virtualization(&self) -> bool {
        matches!(
            self,
            Aarch32Isa::V7AVirt | Aarch32Isa::V7ALpae | Aarch32Isa::V8A32
        )
    }

    /// Returns true if this version supports 40-bit physical addresses
    pub fn has_lpae(&self) -> bool {
        matches!(self, Aarch32Isa::V7ALpae | Aarch32Isa::V8A32)
    }
}
