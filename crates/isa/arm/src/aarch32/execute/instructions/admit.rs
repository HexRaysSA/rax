//! Fail-closed pre-ARMv6 (`ARMv4`, `ARMv4T`, `ARMv5T`, `ARMv5TE`, `ARMv5TEJ`,
//! `XScale`, `iwMMXt`/`iwMMXt2`) instruction admission gate (`ARM DDI 0100I`).

use crate::aarch32::cpu::ArmMemory;
use crate::aarch32::execute::instructions::Executor;
use crate::aarch32::profile::Aarch32CoreProfile;
use rax_model_arm::ExecutionState;
use rax_model_arm::decoder::{DecodedInsn, Mnemonic};

impl<'a, M: ArmMemory> Executor<'a, M> {
    /// Check encodings that fault independently of the condition field on pre-v6 cores
    /// (`BKPT` with `cond != AL`, Thumb execution on ARMv4, 32-bit Thumb-2 on Thumb-1,
    /// and `cond == 0b1111` unconditional extension space).
    pub(super) fn admit_pre_v6_unconditional(
        &self,
        insn: &DecodedInsn,
        profile: Aarch32CoreProfile,
    ) -> bool {
        if insn.state.is_thumb() {
            if !profile.has_thumb1() || insn.size != 2 || insn.state == ExecutionState::Thumb2 {
                return false;
            }
            // In Thumb-1 (ARM DDI 0100I §A6.2.5), 0xBF00..=0xBFFF (ARMv6T2/v7 IT & hints)
            // and 0xB65x/0xB66x/0xB67x (ARMv6 SETEND/CPS) are UNDEFINED.
            if (insn.raw & 0xFF00) == 0xBF00 {
                return false;
            }
            return true;
        }

        // A32 BKPT only exists with cond == 0b1110 (AL) on ARMv5+ (ARM DDI 0100I §A4.1.7).
        if insn.mnemonic == Mnemonic::BKPT && profile.has_bkpt() && (insn.raw >> 28) != 0xE {
            return false;
        }

        // A32 cond == 0b1111 extension space (ARM DDI 0100I §A3.2.1):
        // - ARMv4 / ARMv4T: completely UNDEFINED.
        // - ARMv5T: BLX #imm (0xFA/0xFB), LDC2/STC2 (0xFC/0xFD excluding MCRR2/MRRC2),
        //   CDP2/MCR2/MRC2 (0xFE).
        // - ARMv5TE+: adds PLD (0xF550_Fxxx / 0xF750_Fxx0).
        if (insn.raw >> 28) == 0xF {
            let raw = insn.raw;
            if (raw & 0xFE00_0000) == 0xFA00_0000 {
                return profile.has_blx() && insn.mnemonic == Mnemonic::BLX;
            }
            let is_armv5te_pld =
                (raw & 0xFF70_F000) == 0xF550_F000 || (raw & 0xFF70_F010) == 0xF750_F000;
            if is_armv5te_pld {
                return profile.has_pld();
            }
            if (raw & 0xFE00_0000) == 0xFC00_0000 {
                // Reject MCRR2 / MRRC2 (0xFC4x / 0xFC5x), which were added in ARMv6.
                if (raw & 0x0FE0_0000) == 0x0C40_0000 {
                    return false;
                }
                // Unallocated P=0, U=0, W=0 space when N=0 (ARM DDI 0100I §A3.15).
                if (raw & 0x0FB0_0000) == 0x0C00_0000 {
                    return false;
                }
                return profile.has_coproc_v5() && self.admit_pre_v6_coproc_num(raw, profile);
            }
            if (raw & 0xFF00_0000) == 0xFE00_0000 {
                return profile.has_coproc_v5() && self.admit_pre_v6_coproc_num(raw, profile);
            }
            return false;
        }

        true
    }

    /// Check coprocessor number availability on pre-v6 cores (`CP10`/`CP11` require VFP;
    /// `CP0`/`CP1` require Intel XScale / Wireless MMX).
    #[inline]
    fn admit_pre_v6_coproc_num(&self, raw: u32, profile: Aarch32CoreProfile) -> bool {
        let cp = (raw >> 8) & 0xF;
        if (cp == 10 || cp == 11) && !profile.has_vfp() {
            return false;
        }
        if (cp == 0 || cp == 1) && !profile.has_xscale_acc0() {
            return false;
        }
        true
    }

    /// Check predicate-gated instruction admission on pre-v6 cores (`ARM DDI 0100I`).
    ///
    /// Called after `condition_matches(insn)` so conditional instructions whose predicate
    /// fails execute as architectural NOPs per `ARM DDI 0100I` §A3.2.1.
    pub(super) fn admit_pre_v6(&self, insn: &DecodedInsn, profile: Aarch32CoreProfile) -> bool {
        let raw = insn.raw;

        // Reject all VFP/CP10/CP11 instructions when the pre-v6 core has no VFP coprocessor
        // (e.g. StrongARM, ARM7TDMI, ARM946E-S, soft-float ARM926EJ-S, XScale/iwMMXt).
        if !insn.state.is_thumb() && (raw >> 25) & 0b110 == 0b110 && (raw >> 24) & 0b111 != 0b111 {
            // op1 = 110 (coproc ldst / 2-reg) or 1110 (coproc dp / MCR / MRC)
            if !self.admit_pre_v6_coproc_num(raw, profile) {
                return false;
            }
        }

        match insn.mnemonic {
            Mnemonic::UNKNOWN | Mnemonic::UNDEFINED | Mnemonic::UDF => false,

            // ARMv4T+ BX
            Mnemonic::BX => profile.has_bx(),

            // ARMv5T+ additions
            Mnemonic::BLX => {
                if !profile.has_blx() {
                    return false;
                }
                // A32 BLX Rm with Rm == 15 is UNPREDICTABLE; T16 BLX Rm with Rm == 15 is UNPREDICTABLE.
                true
            }
            Mnemonic::T16_BLX_SUFFIX => profile.has_blx(),
            Mnemonic::T16_BL_PREFIX | Mnemonic::T16_BL_SUFFIX => profile.has_thumb1(),
            Mnemonic::CLZ => {
                if !profile.has_clz() || insn.state.is_thumb() {
                    return false;
                }
                let rd = (raw >> 12) & 0xF;
                let rm = raw & 0xF;
                rd != 15 && rm != 15
            }
            Mnemonic::BKPT => profile.has_bkpt(),
            Mnemonic::CDP2 | Mnemonic::MCR2 | Mnemonic::MRC2 => profile.has_coproc_v5(),

            // ARMv5TE+ additions
            Mnemonic::LDP | Mnemonic::STP => {
                if !profile.has_ldrd_strd() || insn.state.is_thumb() {
                    return false;
                }
                // ARM DDI 0100I §A3.14.2: Rd must be even and != R14 (Rd odd is UNDEFINED).
                let rt = (raw >> 12) & 0xF;
                (rt & 1) == 0 && rt != 14
            }
            Mnemonic::MCRR | Mnemonic::MRRC => {
                // No pre-v6 profile implements the CP15 generic timer pair registers.
                profile.has_mcrr_mrrc()
                    && (raw >> 28) != 0xF
                    && !insn.state.is_thumb()
                    && ((raw >> 8) & 15) != 15
            }
            Mnemonic::A32_SAT_ADDSUB => {
                if !profile.has_edsp() || insn.state.is_thumb() {
                    return false;
                }
                let rd = (raw >> 12) & 0xF;
                let rn = (raw >> 16) & 0xF;
                let rm = raw & 0xF;
                rd != 15 && rn != 15 && rm != 15
            }
            Mnemonic::A32_HMUL => {
                if !profile.has_edsp() || insn.state.is_thumb() {
                    return false;
                }
                let rd = (raw >> 16) & 0xF;
                let ra = (raw >> 12) & 0xF;
                let rm = (raw >> 8) & 0xF;
                let rn = raw & 0xF;
                if rd == 15 || rm == 15 || rn == 15 {
                    return false;
                }
                let op = (raw >> 21) & 0x3;
                match op {
                    // SMLAxy: Ra != 15
                    0b00 => ra != 15,
                    // SMLAWy (bit 5 == 0): Ra != 15; SMULWy (bit 5 == 1): Ra SBZ
                    0b01 => ((raw >> 5) & 1 != 0) || ra != 15,
                    // SMLALxy: RdHi (rd) != 15, RdLo (ra) != 15, RdHi != RdLo
                    0b10 => ra != 15 && rd != ra,
                    // SMULxy
                    _ => true,
                }
            }

            // ARMv5TEJ+ Jazelle
            Mnemonic::BXJ => profile.has_jazelle() && !insn.state.is_thumb() && (raw & 0xF) != 15,

            // SWP / SWPB: Rd, Rn, Rm != R15 on ARMv4/v5
            Mnemonic::SWP => {
                !insn.state.is_thumb() && {
                    let rn = (raw >> 16) & 0xF;
                    let rd = (raw >> 12) & 0xF;
                    let rm = raw & 0xF;
                    rn != 15 && rd != 15 && rm != 15
                }
            }

            // All ARMv6 / ARMv6K / ARMv6T2 / ARMv7 / ARMv8 integer, synchronization,
            // barrier, media, bitfield, Thumb-2, and security/virtualization additions
            // are UNDEFINED on every pre-v6 core:
            Mnemonic::UMAAL
            | Mnemonic::MLS
            | Mnemonic::SDIV
            | Mnemonic::UDIV
            | Mnemonic::MOVZ
            | Mnemonic::MOVK
            | Mnemonic::ORN
            | Mnemonic::ORNS
            | Mnemonic::RBIT
            | Mnemonic::REV
            | Mnemonic::REV16
            | Mnemonic::REV32
            | Mnemonic::REV64
            | Mnemonic::REVSH
            | Mnemonic::SXTB
            | Mnemonic::SXTH
            | Mnemonic::UXTB
            | Mnemonic::UXTH
            | Mnemonic::A32_SEL
            | Mnemonic::BFI
            | Mnemonic::BFC
            | Mnemonic::SBFX
            | Mnemonic::UBFX
            | Mnemonic::SSAT
            | Mnemonic::USAT
            | Mnemonic::A32_PARALLEL
            | Mnemonic::A32_PKH
            | Mnemonic::A32_EXTEND
            | Mnemonic::A32_SAT16
            | Mnemonic::A32_DUAL
            | Mnemonic::A32_SMLALD
            | Mnemonic::A32_SMMUL
            | Mnemonic::A32_USAD
            | Mnemonic::LDXR
            | Mnemonic::STXR
            | Mnemonic::LDXRB
            | Mnemonic::STXRB
            | Mnemonic::LDXRH
            | Mnemonic::STXRH
            | Mnemonic::LDXP
            | Mnemonic::STXP
            | Mnemonic::LDAXR
            | Mnemonic::STLXR
            | Mnemonic::LDAXRB
            | Mnemonic::STLXRB
            | Mnemonic::LDAXRH
            | Mnemonic::STLXRH
            | Mnemonic::LDAXP
            | Mnemonic::STLXP
            | Mnemonic::LDAR
            | Mnemonic::LDARB
            | Mnemonic::LDARH
            | Mnemonic::STLR
            | Mnemonic::STLRB
            | Mnemonic::STLRH
            | Mnemonic::CLREX
            | Mnemonic::CPS
            | Mnemonic::SETEND
            | Mnemonic::SRS
            | Mnemonic::RFE
            | Mnemonic::HVC
            | Mnemonic::SMC
            | Mnemonic::ERET
            | Mnemonic::DMB
            | Mnemonic::DSB
            | Mnemonic::ISB
            | Mnemonic::SB
            | Mnemonic::IT
            | Mnemonic::CBZ
            | Mnemonic::CBNZ
            | Mnemonic::TBB
            | Mnemonic::TBH
            | Mnemonic::CRC32B
            | Mnemonic::CRC32H
            | Mnemonic::CRC32W
            | Mnemonic::CRC32CB
            | Mnemonic::CRC32CH
            | Mnemonic::CRC32CW
            | Mnemonic::HLT => false,

            _ => {
                // Reject any VFP/NEON mnemonic if VFP is absent on this pre-v6 profile.
                if !profile.has_vfp() && insn.mnemonic.as_str().starts_with('v') {
                    return false;
                }
                true
            }
        }
    }
}
