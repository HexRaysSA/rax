//! AArch32 / pre-ARMv6 32-bit ARM core capability matrix and processor profiles.
//!
//! Covers the complete 32-bit ARM architecture family from ARMv4 (StrongARM
//! SA-1100/SA-1110) and ARMv4T (ARM7TDMI / TI925T) through ARMv5T, ARMv5TE,
//! ARMv5TEJ (ARM926EJ-S with optional VFP9-S and TCMs), Intel XScale /
//! Wireless MMX (`iwMMXt` / `iwMMXt2`), ARMv6/v6T2/v6K, ARMv7-A, and ARMv8-A
//! AArch32.

use bitflags::bitflags;

use rax_core::guest::Aarch32Isa;

bitflags! {
    /// Fine-grained 32-bit ARM architectural & coprocessor capabilities.
    #[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Default)]
    pub struct Aarch32Extensions: u64 {
        /// 16-bit Thumb-1 instruction set (`ARMv4T+`).
        const THUMB1         = 1 << 0;
        /// 32-bit Thumb-2 instruction set & `IT` blocks (`ARMv6T2`, `ARMv7+`).
        const THUMB2         = 1 << 1;
        /// `BX Rm` branch-and-exchange (`ARMv4T+`).
        const BX             = 1 << 2;
        /// `BLX` immediate and register (`ARMv5T+`).
        const BLX            = 1 << 3;
        /// `CLZ` count leading zeros (`ARMv5T+`).
        const CLZ            = 1 << 4;
        /// `BKPT` software breakpoint (`ARMv5T+`).
        const BKPT           = 1 << 5;
        /// Alternative `cond=0b1111` coprocessor instructions `CDP2`/`LDC2`/`STC2`/`MCR2`/`MRC2` (`ARMv5T+`).
        const COPROC_V5      = 1 << 6;
        /// Dual-register coprocessor transfers `MCRR`/`MRRC` (`ARMv5TE+`, `MCRR2`/`MRRC2` on `ARMv6+`).
        const MCRR_MRRC      = 1 << 7;
        /// Doubleword memory loads/stores `LDRD`/`STRD` (`ARMv5TE+`).
        const LDRD_STRD      = 1 << 8;
        /// Cache preload hint `PLD` (`ARMv5TE+`).
        const PLD            = 1 << 9;
        /// Enhanced DSP instructions (`QADD*`, `SMLAxy`, `SMLAWy`, `SMULWy`, `SMLALxy`, `SMULxy`) & `CPSR.Q` (`ARMv5TE+`).
        const EDSP           = 1 << 10;
        /// Jazelle DBX extension (`BXJ`, `CPSR.J`, CP14 `JIDR`/`JOSCR`/`JMCR`) (`ARMv5TEJ+`).
        const JAZELLE        = 1 << 11;
        /// Intel XScale 40-bit DSP accumulator `acc0` on CP0 (`MAR`, `MRA`, `MIA`, `MIAPH`, `MIAxy`) & CP15 `CPAR`.
        const XSCALE_ACC0    = 1 << 12;
        /// Intel Wireless MMX (`iwMMXt` v1) 64-bit SIMD on CP0/CP1 (`wR0..wR15`, `wCID..wCGR3`).
        const IWMMXT         = 1 << 13;
        /// Intel/Marvell Wireless MMX 2 (`iwMMXt2`) additional SIMD operations (`WABS*`, `WQMIABB*`, etc.).
        const IWMMXT2        = 1 << 14;
        /// VFPv2 floating-point coprocessor (e.g. `VFP9-S` on ARM926EJ-S or `VFP11` on ARM11).
        const VFP_V2         = 1 << 15;
        /// VFPv3 floating-point extension (`ARMv7-A+`).
        const VFP_V3         = 1 << 16;
        /// VFPv4 fused multiply-add floating-point extension.
        const VFP_V4         = 1 << 17;
        /// 32 double-precision VFP registers (`D0..D31`; clear for D16 cores like `VFP9-S`).
        const VFP_D32        = 1 << 18;
        /// Advanced SIMD / NEON (`ARMv7-A+`).
        const NEON           = 1 << 19;
        /// ARMv6 GPR media/SIMD, `REV*`, `SXTH`/`UXTH`, `PKH*`, `SSAT`/`USAT`, `SEL`, `CPS`, `SETEND`, `SRS`, `RFE`, `CPSR.GE`.
        const V6_MEDIA       = 1 << 20;
        /// Word exclusive synchronization `LDREX`/`STREX` (`ARMv6+`).
        const EXCLUSIVES_W   = 1 << 21;
        /// Byte/halfword/doubleword exclusives `LDREXB/H/D`/`STREXB/H/D` & `CLREX` (`ARMv6K+`).
        const EXCLUSIVES_K   = 1 << 22;
        /// Dedicated `DMB`/`DSB`/`ISB` barrier instructions (`ARMv7+`; ARMv5/v6 use CP15 `c7`).
        const DMB_DSB_ISB    = 1 << 23;
        /// `MOVW`/`MOVT` 16-bit immediate moves and `BFC`/`BFI`/`SBFX`/`UBFX`/`RBIT`/`MLS` (`ARMv6T2+`).
        const V6T2_OPS       = 1 << 24;
        /// Hardware integer division `SDIV`/`UDIV` (`ARMv7VE` / `ARMv8-A`).
        const IDIV           = 1 << 25;
        /// Security Extensions / TrustZone (`SMC`, Monitor mode, `VBAR`, `SCR`) (`ARMv6K`/`ARMv7-A+`).
        const SECURITY       = 1 << 26;
        /// Virtualization Extensions (`HVC`, `ERET`, Hyp mode) (`ARMv7VE+`).
        const VIRTUALIZATION = 1 << 27;
        /// Large Physical Address Extension (`LPAE`, 64-bit `TTBR0/1`).
        const LPAE           = 1 << 28;
        /// ARMv8-A AArch32 additions (`SEVL`, `HLT`, `CRC32*`, `LDA*`/`STL*`, `VRINT*`, `VSEL*`, `VMAXNM`/`VMINNM`).
        const ARMV8_A32      = 1 << 29;
        /// Tightly Coupled Memory CP15 `c9, c1, 0/1` region registers & `TCMTR` (ARM926EJ-S).
        const TCM            = 1 << 30;
        /// Fast Context Switch Extension (`CP15 c13, c0, 0` `FCSEIDR`).
        const FCSE           = 1 << 31;
        /// Hardware Jazelle Direct Bytecode Execution (`CPSR.J = 1` + CP14 `opc1 = 7` `JIDR`/`JOSCR`/`JMCR`).
        const JAZELLE_DBX    = 1 << 32;
    }
}

/// Unaligned memory access semantics for 32-bit ARM cores.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum UnalignedModel {
    /// ARMv4 / ARMv4T / ARMv5T / ARMv5TE / ARMv5TEJ / XScale:
    /// - When `SCTLR.A == 1`: unaligned word (`& 3 != 0`), halfword (`& 1 != 0`),
    ///   and doubleword `LDRD`/`STRD` (`& 7 != 0`) accesses raise Data Abort
    ///   (`DFSR = 0x1` Alignment Fault) before base writeback.
    /// - When `SCTLR.A == 0`: `LDR` and `SWP` read `addr & !3` and rotate right
    ///   by `(addr & 3) * 8` bits; `STR`, `LDM`, and `STM` align to `addr & !3`;
    ///   `LDRH` reads `addr & !1` and rotates right by `(addr & 1) * 8` bits.
    PreV6RotateAndAlign,
    /// ARMv6 (`SCTLR.U == 0` legacy rotation vs `SCTLR.U == 1` unaligned support).
    V6Configurable,
    /// ARMv6T2 / ARMv7-A / ARMv8-A (`SCTLR.U` fixed 1; normal unaligned `LDR`/`STR`/`LDRH`/`STRH`,
    /// alignment fault when `SCTLR.A == 1` or on `LDM`/`STM`/`LDRD`/`STRD`).
    V7Unaligned,
}

/// Virtual Memory System Architecture revision for 32-bit ARM cores.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Aarch32MmuModel {
    /// VMSAv4 / VMSAv5 (ARM920T, StrongARM, ARM926EJ-S, XScale):
    /// FCSE, single `TTBR0`, L1 Coarse/Section/Fine tables, L2 Large/Small
    /// 4-subpage `AP0..AP3`, 1 KiB Tiny pages, `(SCTLR.S, SCTLR.R)` protection, no `XN`.
    VmsaV4V5,
    /// VMSAv6 / VMSAv7 short-descriptor (`TTBR0`/`TTBR1`/`TTBCR`, `AP[2:0]`, `XN`, supersections).
    VmsaV6V7Short,
    /// VMSAv7 / VMSAv8 short-descriptor + LPAE long-descriptor support.
    VmsaV7Lpae,
}

/// Complete architectural capability profile for a 32-bit ARM core.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Aarch32CoreProfile {
    /// Coarse configuration selector corresponding to this profile.
    pub isa: Aarch32Isa,
    /// Fine-grained architectural and coprocessor capabilities.
    pub extensions: Aarch32Extensions,
    /// CP15 Main ID Register (`MIDR`, `c0, c0, 0`).
    pub midr: u32,
    /// CP15 Cache Type Register (`CTR`, `c0, c0, 1`).
    pub ctr: u32,
    /// Unaligned load/store model.
    pub unaligned: UnalignedModel,
    /// MMU translation table architecture.
    pub mmu: Aarch32MmuModel,
    /// Offset added to instruction address when `STR pc` or `STM {..., pc}` reads `R15` in ARM state
    /// (ARM DDI 0100I §A4.1.102 defines `+8` or `+12` as IMPLEMENTATION DEFINED; defaults to `8`
    /// matching ARM9/QEMU reference cores, configurable to `12` via [`Self::with_pc_offset_12`]).
    pub str_pc_offset: u32,
    /// Offset added to instruction address when ARM data-processing uses a register-specified shift
    /// (`Rm, <shift> Rs`) and reads `Rn == 15` or `Rm == 15` (defaults to `8`, configurable to `12`
    /// via [`Self::with_pc_offset_12`]).
    pub reg_shift_pc_offset: u32,
}

impl Default for Aarch32CoreProfile {
    fn default() -> Self {
        Self::cortex_a9_v7a()
    }
}

impl Aarch32CoreProfile {
    /// Construct the canonical core profile for an [`Aarch32Isa`] selector.
    pub const fn for_isa(isa: Aarch32Isa) -> Self {
        match isa {
            Aarch32Isa::V4 => Self::armv4_sa1100(),
            Aarch32Isa::V4T => Self::armv4t_ti925t(),
            Aarch32Isa::V5T => Self::armv5t_arm922t(),
            Aarch32Isa::V5TE => Self::armv5te_arm946es(),
            Aarch32Isa::V5TEJ => Self::arm926ejs(false),
            Aarch32Isa::Xscale => Self::xscale_pxa255(),
            Aarch32Isa::Iwmmxt => Self::xscale_pxa270_iwmmxt(),
            Aarch32Isa::Iwmmxt2 => Self::marvell_iwmmxt2(),
            Aarch32Isa::V6 => Self::arm1136_v6(),
            Aarch32Isa::V6T2 => Self::arm1156_v6t2(),
            Aarch32Isa::V6K => Self::arm1176_v6k(),
            Aarch32Isa::V7A => Self::cortex_a9_v7a(),
            Aarch32Isa::V7AVirt => Self::cortex_a15_v7a_virt(),
            Aarch32Isa::V7ALpae => Self::cortex_a15_v7a_lpae(),
            Aarch32Isa::V8A32 => Self::cortex_a32_v8a32(),
        }
    }

    /// StrongARM SA-1100 / SA-1110 (`ARMv4`, 32-bit ARM only, no Thumb, no `BX`).
    pub const fn armv4_sa1100() -> Self {
        Self {
            isa: Aarch32Isa::V4,
            extensions: Aarch32Extensions::FCSE,
            midr: 0x4401_A11B, // DEC/Intel StrongARM SA-1110 rev B
            ctr: 0x0D17_2172,
            unaligned: UnalignedModel::PreV6RotateAndAlign,
            mmu: Aarch32MmuModel::VmsaV4V5,
            str_pc_offset: 8,
            reg_shift_pc_offset: 8,
        }
    }

    /// ARM7TDMI / ARM920T / TI925T (`ARMv4T`: Thumb-1 + `BX`-only interworking).
    pub const fn armv4t_ti925t() -> Self {
        Self {
            isa: Aarch32Isa::V4T,
            extensions: Aarch32Extensions::from_bits_retain(
                Aarch32Extensions::THUMB1.bits()
                    | Aarch32Extensions::BX.bits()
                    | Aarch32Extensions::FCSE.bits(),
            ),
            midr: 0x5402_9252, // TI925T (ARM9TDMI core)
            ctr: 0x0D0F_20F2,
            unaligned: UnalignedModel::PreV6RotateAndAlign,
            mmu: Aarch32MmuModel::VmsaV4V5,
            str_pc_offset: 8,
            reg_shift_pc_offset: 8,
        }
    }

    /// ARM922T (`ARMv5T`: adds `BLX`, `CLZ`, `BKPT`, `*2` coproc, load-PC interworking).
    pub const fn armv5t_arm922t() -> Self {
        Self {
            isa: Aarch32Isa::V5T,
            extensions: Aarch32Extensions::from_bits_retain(
                Aarch32Extensions::THUMB1.bits()
                    | Aarch32Extensions::BX.bits()
                    | Aarch32Extensions::BLX.bits()
                    | Aarch32Extensions::CLZ.bits()
                    | Aarch32Extensions::BKPT.bits()
                    | Aarch32Extensions::COPROC_V5.bits()
                    | Aarch32Extensions::FCSE.bits(),
            ),
            midr: 0x4102_9220,
            ctr: 0x0D0F_20F2,
            unaligned: UnalignedModel::PreV6RotateAndAlign,
            mmu: Aarch32MmuModel::VmsaV4V5,
            str_pc_offset: 8,
            reg_shift_pc_offset: 8,
        }
    }

    /// ARM946E-S (`ARMv5TE`: adds `LDRD`/`STRD`, `PLD`, `MCRR`/`MRRC`, Enhanced DSP, `CPSR.Q`).
    pub const fn armv5te_arm946es() -> Self {
        Self {
            isa: Aarch32Isa::V5TE,
            extensions: Aarch32Extensions::from_bits_retain(
                Self::armv5t_arm922t().extensions.bits()
                    | Aarch32Extensions::MCRR_MRRC.bits()
                    | Aarch32Extensions::LDRD_STRD.bits()
                    | Aarch32Extensions::PLD.bits()
                    | Aarch32Extensions::EDSP.bits(),
            ),
            midr: 0x4104_9461,
            ctr: 0x0F0D_20D2,
            unaligned: UnalignedModel::PreV6RotateAndAlign,
            mmu: Aarch32MmuModel::VmsaV4V5,
            str_pc_offset: 8,
            reg_shift_pc_offset: 8,
        }
    }

    /// ARM926EJ-S (`ARMv5TEJ`: `MIDR = 0x4106_9265`, Jazelle DBX, DTCM/ITCM, VMSAv5 MMU,
    /// optional `VFP9-S` VFPv2 coprocessor).
    pub const fn arm926ejs(vfp9_s: bool) -> Self {
        let vfp_bits = if vfp9_s {
            Aarch32Extensions::VFP_V2.bits()
        } else {
            0
        };
        Self {
            isa: Aarch32Isa::V5TEJ,
            extensions: Aarch32Extensions::from_bits_retain(
                Self::armv5te_arm946es().extensions.bits()
                    | Aarch32Extensions::JAZELLE.bits()
                    | Aarch32Extensions::JAZELLE_DBX.bits()
                    | Aarch32Extensions::TCM.bits()
                    | vfp_bits,
            ),
            midr: 0x4106_9265,
            ctr: 0x1D11_2152,
            unaligned: UnalignedModel::PreV6RotateAndAlign,
            mmu: Aarch32MmuModel::VmsaV4V5,
            str_pc_offset: 8,
            reg_shift_pc_offset: 8,
        }
    }

    /// Intel XScale PXA255 (`ARMv5TE` + CP0 40-bit `acc0` + CP15 `CPAR`).
    pub const fn xscale_pxa255() -> Self {
        Self {
            isa: Aarch32Isa::Xscale,
            extensions: Aarch32Extensions::from_bits_retain(
                Self::armv5te_arm946es().extensions.bits() | Aarch32Extensions::XSCALE_ACC0.bits(),
            ),
            midr: 0x6905_2D06,
            ctr: 0x0B17_A172,
            unaligned: UnalignedModel::PreV6RotateAndAlign,
            mmu: Aarch32MmuModel::VmsaV4V5,
            str_pc_offset: 8,
            reg_shift_pc_offset: 8,
        }
    }

    /// Intel XScale PXA270 (`ARMv5TE` + `acc0` + Wireless MMX `iwMMXt` v1).
    pub const fn xscale_pxa270_iwmmxt() -> Self {
        Self {
            isa: Aarch32Isa::Iwmmxt,
            extensions: Aarch32Extensions::from_bits_retain(
                Self::xscale_pxa255().extensions.bits() | Aarch32Extensions::IWMMXT.bits(),
            ),
            midr: 0x6905_4117,
            ctr: 0x0B17_A172,
            unaligned: UnalignedModel::PreV6RotateAndAlign,
            mmu: Aarch32MmuModel::VmsaV4V5,
            str_pc_offset: 8,
            reg_shift_pc_offset: 8,
        }
    }

    /// Intel PXA3xx / Marvell XScale with Wireless MMX 2 (`iwMMXt2`).
    pub const fn marvell_iwmmxt2() -> Self {
        Self {
            isa: Aarch32Isa::Iwmmxt2,
            extensions: Aarch32Extensions::from_bits_retain(
                Self::xscale_pxa270_iwmmxt().extensions.bits() | Aarch32Extensions::IWMMXT2.bits(),
            ),
            midr: 0x5615_8400,
            ctr: 0x0B17_A172,
            unaligned: UnalignedModel::PreV6RotateAndAlign,
            mmu: Aarch32MmuModel::VmsaV4V5,
            str_pc_offset: 8,
            reg_shift_pc_offset: 8,
        }
    }

    /// ARM1136JF-S (`ARMv6` base with VFP11 VFPv2).
    pub const fn arm1136_v6() -> Self {
        Self {
            isa: Aarch32Isa::V6,
            extensions: Aarch32Extensions::from_bits_retain(
                Self::armv5te_arm946es().extensions.bits()
                    | Aarch32Extensions::JAZELLE.bits()
                    | Aarch32Extensions::VFP_V2.bits()
                    | Aarch32Extensions::V6_MEDIA.bits()
                    | Aarch32Extensions::EXCLUSIVES_W.bits(),
            ),
            midr: 0x4117_B363,
            ctr: 0x1D15_2152,
            unaligned: UnalignedModel::V6Configurable,
            mmu: Aarch32MmuModel::VmsaV6V7Short,
            str_pc_offset: 8,
            reg_shift_pc_offset: 8,
        }
    }

    /// ARM1156T2F-S (`ARMv6T2`: adds Thumb-2, `MOVW`/`MOVT`, bitfield ops, VFPv2).
    pub const fn arm1156_v6t2() -> Self {
        Self {
            isa: Aarch32Isa::V6T2,
            extensions: Aarch32Extensions::from_bits_retain(
                Self::arm1136_v6().extensions.bits()
                    | Aarch32Extensions::THUMB2.bits()
                    | Aarch32Extensions::V6T2_OPS.bits(),
            ),
            midr: 0x410FB564,
            ctr: 0x1D15_2152,
            unaligned: UnalignedModel::V7Unaligned,
            mmu: Aarch32MmuModel::VmsaV6V7Short,
            str_pc_offset: 8,
            reg_shift_pc_offset: 8,
        }
    }

    /// ARM1176JZF-S (`ARMv6K` + `ARMv6Z` Security Extensions + VFP11 VFPv2, no Thumb-2).
    pub const fn arm1176_v6k() -> Self {
        Self {
            isa: Aarch32Isa::V6K,
            extensions: Aarch32Extensions::from_bits_retain(
                Self::arm1136_v6().extensions.bits()
                    | Aarch32Extensions::EXCLUSIVES_K.bits()
                    | Aarch32Extensions::SECURITY.bits(),
            ),
            midr: 0x410F_B767,
            ctr: 0x1D15_2152,
            unaligned: UnalignedModel::V7Unaligned,
            mmu: Aarch32MmuModel::VmsaV6V7Short,
            str_pc_offset: 8,
            reg_shift_pc_offset: 8,
        }
    }

    /// Cortex-A9 (`ARMv7-A` with Thumb-2, VFPv3-D32, NEON, Security Extensions).
    pub const fn cortex_a9_v7a() -> Self {
        Self {
            isa: Aarch32Isa::V7A,
            extensions: Aarch32Extensions::from_bits_retain(
                Self::arm1176_v6k().extensions.bits()
                    | Aarch32Extensions::THUMB2.bits()
                    | Aarch32Extensions::V6T2_OPS.bits()
                    | Aarch32Extensions::DMB_DSB_ISB.bits()
                    | Aarch32Extensions::VFP_V3.bits()
                    | Aarch32Extensions::VFP_D32.bits()
                    | Aarch32Extensions::NEON.bits()
                    | Aarch32Extensions::IDIV.bits(),
            ),
            midr: 0x410F_C090,
            ctr: 0x8333_8003,
            unaligned: UnalignedModel::V7Unaligned,
            mmu: Aarch32MmuModel::VmsaV6V7Short,
            str_pc_offset: 8,
            reg_shift_pc_offset: 8,
        }
    }

    /// Cortex-A15 (`ARMv7VE`: adds Virtualization Extensions, `SDIV`/`UDIV`, VFPv4).
    pub const fn cortex_a15_v7a_virt() -> Self {
        Self {
            isa: Aarch32Isa::V7AVirt,
            extensions: Aarch32Extensions::from_bits_retain(
                Self::cortex_a9_v7a().extensions.bits()
                    | Aarch32Extensions::VFP_V4.bits()
                    | Aarch32Extensions::VIRTUALIZATION.bits(),
            ),
            midr: 0x412F_C0F1,
            ctr: 0x8444_C004,
            unaligned: UnalignedModel::V7Unaligned,
            mmu: Aarch32MmuModel::VmsaV6V7Short,
            str_pc_offset: 8,
            reg_shift_pc_offset: 8,
        }
    }

    /// Cortex-A15 with LPAE enabled (`ARMv7VE` + `LPAE`).
    pub const fn cortex_a15_v7a_lpae() -> Self {
        Self {
            isa: Aarch32Isa::V7ALpae,
            extensions: Aarch32Extensions::from_bits_retain(
                Self::cortex_a15_v7a_virt().extensions.bits() | Aarch32Extensions::LPAE.bits(),
            ),
            mmu: Aarch32MmuModel::VmsaV7Lpae,
            ..Self::cortex_a15_v7a_virt()
        }
    }

    /// Cortex-A32 (`ARMv8-A` AArch32 execution state).
    pub const fn cortex_a32_v8a32() -> Self {
        Self {
            isa: Aarch32Isa::V8A32,
            extensions: Aarch32Extensions::from_bits_retain(
                Self::cortex_a15_v7a_lpae().extensions.bits() | Aarch32Extensions::ARMV8_A32.bits(),
            ),
            midr: 0x410F_D011,
            ctr: 0x8444_8004,
            unaligned: UnalignedModel::V7Unaligned,
            mmu: Aarch32MmuModel::VmsaV7Lpae,
            str_pc_offset: 8,
            reg_shift_pc_offset: 8,
        }
    }

    /// Select the strict 3-stage pipeline `PC + 12` read offset for `STR pc`, `STM {..., pc}`,
    /// and register-shifted data-processing operands (`ARM DDI 0100I` §A4.1.102 / §A5.1.11).
    pub const fn with_pc_offset_12(mut self) -> Self {
        self.str_pc_offset = 12;
        self.reg_shift_pc_offset = 12;
        self
    }

    /// Returns `true` if this profile belongs to the pre-ARMv6 family (`V4..=Iwmmxt2`).
    #[inline]
    pub const fn is_pre_v6(&self) -> bool {
        self.isa.is_pre_v6()
    }

    /// Returns `true` if 16-bit Thumb execution is supported (`ARMv4T+`).
    #[inline]
    pub const fn has_thumb1(&self) -> bool {
        self.extensions.contains(Aarch32Extensions::THUMB1)
    }

    /// Returns `true` if 32-bit Thumb-2 execution is supported (`ARMv6T2`, `ARMv7+`).
    #[inline]
    pub const fn has_thumb2(&self) -> bool {
        self.extensions.contains(Aarch32Extensions::THUMB2)
    }

    /// Returns `true` if `BX Rm` is supported (`ARMv4T+`).
    #[inline]
    pub const fn has_bx(&self) -> bool {
        self.extensions.contains(Aarch32Extensions::BX)
    }

    /// Returns `true` if `BLX` (immediate & register) is supported (`ARMv5T+`).
    #[inline]
    pub const fn has_blx(&self) -> bool {
        self.extensions.contains(Aarch32Extensions::BLX)
    }

    /// Returns `true` if `CLZ` is supported (`ARMv5T+`).
    #[inline]
    pub const fn has_clz(&self) -> bool {
        self.extensions.contains(Aarch32Extensions::CLZ)
    }

    /// Returns `true` if `BKPT` is supported (`ARMv5T+`).
    #[inline]
    pub const fn has_bkpt(&self) -> bool {
        self.extensions.contains(Aarch32Extensions::BKPT)
    }

    /// Returns `true` if `cond=0b1111` `*2` coprocessor instructions (`CDP2`, `LDC2`, `STC2`,
    /// `MCR2`, `MRC2`) are supported (`ARMv5T+`).
    #[inline]
    pub const fn has_coproc_v5(&self) -> bool {
        self.extensions.contains(Aarch32Extensions::COPROC_V5)
    }

    /// Returns `true` if `MCRR`/`MRRC` dual-register coprocessor transfers are supported (`ARMv5TE+`).
    #[inline]
    pub const fn has_mcrr_mrrc(&self) -> bool {
        self.extensions.contains(Aarch32Extensions::MCRR_MRRC)
    }

    /// Returns `true` if `LDRD`/`STRD` are supported (`ARMv5TE+`).
    #[inline]
    pub const fn has_ldrd_strd(&self) -> bool {
        self.extensions.contains(Aarch32Extensions::LDRD_STRD)
    }

    /// Returns `true` if `PLD` is supported (`ARMv5TE+`).
    #[inline]
    pub const fn has_pld(&self) -> bool {
        self.extensions.contains(Aarch32Extensions::PLD)
    }

    /// Returns `true` if Enhanced DSP (`QADD*`, `SMLAxy`, `CPSR.Q`) is supported (`ARMv5TE+`).
    #[inline]
    pub const fn has_edsp(&self) -> bool {
        self.extensions.contains(Aarch32Extensions::EDSP)
    }

    /// Returns `true` if `BXJ` instruction admission is supported (`ARMv5TEJ+`).
    #[inline]
    pub const fn has_jazelle(&self) -> bool {
        self.extensions.contains(Aarch32Extensions::JAZELLE)
    }

    /// Returns `true` if hardware Jazelle DBX (`CPSR.J = 1` & CP14 `opc1=7` `JIDR`/`JOSCR`/`JMCR`) is present.
    #[inline]
    pub const fn has_jazelle_dbx(&self) -> bool {
        self.extensions.contains(Aarch32Extensions::JAZELLE_DBX)
    }

    /// Returns `true` if Intel XScale 40-bit `acc0` DSP (`MAR`, `MRA`, `MIA*`) and CP15 `CPAR` are present.
    #[inline]
    pub const fn has_xscale_acc0(&self) -> bool {
        self.extensions.contains(Aarch32Extensions::XSCALE_ACC0)
    }

    /// Returns `true` if Wireless MMX (`iwMMXt` v1 or v2) 64-bit SIMD is present.
    #[inline]
    pub const fn has_iwmmxt(&self) -> bool {
        self.extensions.contains(Aarch32Extensions::IWMMXT)
    }

    /// Returns `true` if Wireless MMX 2 (`iwMMXt2`) extensions are present.
    #[inline]
    pub const fn has_iwmmxt2(&self) -> bool {
        self.extensions.contains(Aarch32Extensions::IWMMXT2)
    }

    /// Returns `true` if any VFP floating-point coprocessor is present.
    #[inline]
    pub const fn has_vfp(&self) -> bool {
        self.extensions
            .intersects(Aarch32Extensions::from_bits_retain(
                Aarch32Extensions::VFP_V2.bits()
                    | Aarch32Extensions::VFP_V3.bits()
                    | Aarch32Extensions::VFP_V4.bits(),
            ))
    }

    /// Returns `true` if ARMv6 GPR media/SIMD instructions (`SXTH`, `REV`, `SSAT`, `SADD16`, `CPS`, `SETEND`, etc.) are supported.
    #[inline]
    pub const fn has_v6_media(&self) -> bool {
        self.extensions.contains(Aarch32Extensions::V6_MEDIA)
    }

    /// Returns `true` if word exclusives (`LDREX`/`STREX`) are supported (`ARMv6+`).
    #[inline]
    pub const fn has_exclusives_word(&self) -> bool {
        self.extensions.contains(Aarch32Extensions::EXCLUSIVES_W)
    }

    /// Returns `true` if byte/halfword/doubleword exclusives & `CLREX` are supported (`ARMv6K+`).
    #[inline]
    pub const fn has_exclusives_k(&self) -> bool {
        self.extensions.contains(Aarch32Extensions::EXCLUSIVES_K)
    }

    /// Returns `true` if dedicated `DMB`/`DSB`/`ISB` instructions are supported (`ARMv7+`).
    #[inline]
    pub const fn has_dmb_dsb_isb(&self) -> bool {
        self.extensions.contains(Aarch32Extensions::DMB_DSB_ISB)
    }

    /// Returns `true` if `MOVW`/`MOVT` and bitfield/T2 integer instructions are supported (`ARMv6T2+`, `ARMv7+`).
    #[inline]
    pub const fn has_v6t2_ops(&self) -> bool {
        self.extensions.contains(Aarch32Extensions::V6T2_OPS)
    }

    /// Returns `true` if `SDIV`/`UDIV` are supported.
    #[inline]
    pub const fn has_idiv(&self) -> bool {
        self.extensions.contains(Aarch32Extensions::IDIV)
    }

    /// Returns `true` if DTCM/ITCM CP15 `c9, c1, 0/1` registers exist.
    #[inline]
    pub const fn has_tcm(&self) -> bool {
        self.extensions.contains(Aarch32Extensions::TCM)
    }

    /// Returns `true` if `LDR pc`, `LDM {..., pc}`, and `POP {..., pc}` (without `^`)
    /// perform ARM/Thumb interworking (`CPSR.T = target[0]`).
    ///
    /// - `ARMv4` / `ARMv4T`: `false` (`LDR pc` / `LDM {pc}` / `POP {pc}` never change `CPSR.T`).
    /// - `ARMv5T..=Iwmmxt2`: `!sctlr_l4` (interworks unless `CP15 c1 L4` bit 15 is `1`).
    /// - `ARMv6+`: `true` (`L4` bit is deprecated/SBZ in ARMv6+ except ARM11 backwards-compat;
    ///   when `sctlr_l4` is set on `V6`/`V6K` it also disables load-PC interworking).
    #[inline]
    pub const fn load_pc_interworks(&self, sctlr_l4: bool) -> bool {
        if !self.has_blx() {
            return false;
        }
        if matches!(
            self.isa,
            Aarch32Isa::V5T
                | Aarch32Isa::V5TE
                | Aarch32Isa::V5TEJ
                | Aarch32Isa::Xscale
                | Aarch32Isa::Iwmmxt
                | Aarch32Isa::Iwmmxt2
                | Aarch32Isa::V6
                | Aarch32Isa::V6K
        ) {
            return !sctlr_l4;
        }
        true
    }

    /// Returns `true` if non-flag-setting ALU writes to `R15` in ARM state
    /// (`MOV pc, Rm`, `ADD pc, pc, Rm`, etc.) perform interworking (`ARMv7+` only).
    #[inline]
    pub const fn alu_pc_interworks(&self) -> bool {
        matches!(
            self.isa,
            Aarch32Isa::V7A | Aarch32Isa::V7AVirt | Aarch32Isa::V7ALpae | Aarch32Isa::V8A32
        )
    }

    /// Returns the architectural User-mode `MSR CPSR_<fields>` writable bitmask.
    pub const fn psr_user_writable_mask(&self) -> u32 {
        let mut mask = 0xF000_0000; // N, Z, C, V
        if self.has_edsp() {
            mask |= 1 << 27; // Q
        }
        if self.has_v6_media() {
            mask |= 0x000F_0000; // GE[3:0]
        }
        mask
    }

    /// Returns the architectural privileged `MSR` / `SPSR` valid bitmask for this core.
    ///
    /// Note: `MSR CPSR` in software is additionally forbidden from setting `T` or `J` directly
    /// (ARM DDI 0100I §A4.1.38), whereas `SPSR` writes and exception returns (`MOVS`/`LDM ^`)
    /// restore all implemented bits in this mask.
    pub const fn psr_implemented_mask(&self) -> u32 {
        let mut mask = self.psr_user_writable_mask() | (1 << 7) | (1 << 6) | 0x1F; // I, F, M[4:0]
        if self.has_thumb1() {
            mask |= 1 << 5; // T
        }
        if self.has_jazelle_dbx() {
            mask |= 1 << 24; // J
        }
        if self.has_v6_media() {
            mask |= (1 << 9) | (1 << 8); // E, A
        }
        if self.has_thumb2() {
            mask |= 0x0600_FC00; // IT[1:0] in [26:25], IT[7:2] in [15:10]
        }
        if self.extensions.contains(Aarch32Extensions::ARMV8_A32) {
            mask |= (1 << 22) | (1 << 21) | (1 << 20); // PAN, SS, IL
        }
        mask
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn armv4_and_armv4t_profiles_match_architectural_boundaries() {
        let v4 = Aarch32CoreProfile::for_isa(Aarch32Isa::V4);
        assert!(v4.is_pre_v6());
        assert!(!v4.has_thumb1());
        assert!(!v4.has_thumb2());
        assert!(!v4.has_bx());
        assert!(!v4.has_blx());
        assert!(!v4.has_clz());
        assert!(!v4.has_edsp());
        assert!(!v4.has_jazelle());
        assert!(!v4.load_pc_interworks(false));
        assert!(!v4.alu_pc_interworks());
        assert_eq!(v4.str_pc_offset, 8);
        assert_eq!(v4.with_pc_offset_12().str_pc_offset, 12);
        assert_eq!(v4.with_pc_offset_12().reg_shift_pc_offset, 12);
        assert_eq!(v4.psr_user_writable_mask(), 0xF000_0000);
        assert_eq!(v4.psr_implemented_mask() & (1 << 5), 0);

        let v4t = Aarch32CoreProfile::for_isa(Aarch32Isa::V4T);
        assert!(v4t.has_thumb1());
        assert!(!v4t.has_thumb2());
        assert!(v4t.has_bx());
        assert!(!v4t.has_blx());
        assert!(!v4t.load_pc_interworks(false));
        assert!(!v4t.alu_pc_interworks());
        assert_ne!(v4t.psr_implemented_mask() & (1 << 5), 0);
    }

    #[test]
    fn armv5_and_arm926ejs_profiles_enforce_l4_edsp_jazelle_and_tcm() {
        let v5t = Aarch32CoreProfile::for_isa(Aarch32Isa::V5T);
        assert!(v5t.has_blx());
        assert!(v5t.has_clz());
        assert!(v5t.has_bkpt());
        assert!(v5t.has_coproc_v5());
        assert!(!v5t.has_edsp());
        assert!(!v5t.has_ldrd_strd());
        assert!(v5t.load_pc_interworks(false));
        assert!(!v5t.load_pc_interworks(true));

        let v5te = Aarch32CoreProfile::for_isa(Aarch32Isa::V5TE);
        assert!(v5te.has_edsp());
        assert!(v5te.has_ldrd_strd());
        assert!(v5te.has_pld());
        assert!(v5te.has_mcrr_mrrc());
        assert!(!v5te.has_jazelle());
        assert_eq!(v5te.psr_user_writable_mask(), 0xF800_0000);

        let arm926 = Aarch32CoreProfile::arm926ejs(false);
        assert_eq!(arm926.midr, 0x4106_9265);
        assert_eq!(arm926.ctr, 0x1D11_2152);
        assert!(arm926.has_jazelle());
        assert!(arm926.has_tcm());
        assert!(!arm926.has_vfp());
        assert!(arm926.load_pc_interworks(false));
        assert!(!arm926.load_pc_interworks(true));
        assert!(!arm926.alu_pc_interworks());
        assert_eq!(arm926.unaligned, UnalignedModel::PreV6RotateAndAlign);
        assert_eq!(arm926.mmu, Aarch32MmuModel::VmsaV4V5);
        assert_ne!(arm926.psr_implemented_mask() & (1 << 24), 0);

        let arm926_vfp = Aarch32CoreProfile::arm926ejs(true);
        assert!(arm926_vfp.has_vfp());
    }

    #[test]
    fn xscale_and_iwmmxt_profiles_layer_cleanly_over_armv5te() {
        let pxa255 = Aarch32CoreProfile::for_isa(Aarch32Isa::Xscale);
        assert!(pxa255.has_edsp());
        assert!(pxa255.has_xscale_acc0());
        assert!(!pxa255.has_iwmmxt());
        assert!(!pxa255.has_jazelle());

        let pxa270 = Aarch32CoreProfile::for_isa(Aarch32Isa::Iwmmxt);
        assert!(pxa270.has_xscale_acc0());
        assert!(pxa270.has_iwmmxt());
        assert!(!pxa270.has_iwmmxt2());

        let iw2 = Aarch32CoreProfile::for_isa(Aarch32Isa::Iwmmxt2);
        assert!(iw2.has_xscale_acc0());
        assert!(iw2.has_iwmmxt());
        assert!(iw2.has_iwmmxt2());
    }

    #[test]
    fn v6_and_v7_profiles_preserve_thumb2_and_alu_interworking_split() {
        let v6k = Aarch32CoreProfile::for_isa(Aarch32Isa::V6K);
        assert!(!v6k.is_pre_v6());
        assert!(v6k.has_thumb1());
        assert!(!v6k.has_thumb2());
        assert!(v6k.has_exclusives_word());
        assert!(v6k.has_exclusives_k());
        assert!(!v6k.alu_pc_interworks());

        let v6t2 = Aarch32CoreProfile::for_isa(Aarch32Isa::V6T2);
        assert!(v6t2.has_thumb2());
        assert!(v6t2.has_v6t2_ops());

        let v7a = Aarch32CoreProfile::for_isa(Aarch32Isa::V7A);
        assert!(v7a.has_thumb2());
        assert!(v7a.alu_pc_interworks());
        assert_eq!(v7a.str_pc_offset, 8);
    }
}
