//! Version-gated AArch32 (A32) SMIR admission and ARMv5TE non-`Q` halfword
//! multiply lifting (`SMUL<x><y>`, `SMULW<y>`, `SMLAL<x><y>`).
//!
//! Enforces fail-closed per-ISA admission (`ARMv4`, `ARMv4T`, `ARMv5T`, `ARMv5TE`,
//! `ARMv5TEJ`, `XScale`, `iwMMXt`, `iwMMXt2`, `ARMv6`, `ARMv6K`, `ARMv6T2`, `ARMv7-A`,
//! `ARMv8-A32`) before an A32 instruction can enter SMIR interpretation, optimization,
//! or native JIT lowering (`ARM DDI 0100I`).

use crate::ir::flags::FlagUpdate;
use crate::ir::ops::{OpKind, SmirOp};
use crate::ir::types::{GuestAddr, OpWidth, SrcOperand, VReg};
use crate::lift::{ControlFlow, LiftContext, LiftError};
use rax_core::guest::Aarch32Isa;
use rax_model_arm::aarch32::profile::Aarch32CoreProfile;
use rax_model_arm::decoder::{DecodedInsn, Mnemonic};

use super::Aarch32Lifter;

impl Aarch32Lifter {
    /// Create a version-gated A32 SMIR lifter for a specific [`Aarch32Isa`].
    pub fn with_isa(isa: Aarch32Isa) -> Self {
        let mut lifter = Self::new();
        lifter.configured_isa = Some(isa);
        lifter
    }

    /// Return the explicitly configured 32-bit ARM ISA revision, if any.
    pub fn configured_isa(&self) -> Option<Aarch32Isa> {
        self.configured_isa
    }

    /// Fail-closed architectural admission check for an A32 instruction under `isa`.
    pub(super) fn admit_isa_insn(
        &self,
        insn: &DecodedInsn,
        pc: GuestAddr,
        isa: Aarch32Isa,
    ) -> Result<(), LiftError> {
        let raw = insn.raw;
        let reject = |reason: &str| {
            Err(LiftError::Unsupported {
                addr: pc,
                mnemonic: format!("A32 {:?} ({reason}) not admitted on {isa:?}", insn.mnemonic),
            })
        };

        if isa.is_pre_v6() {
            let profile = Aarch32CoreProfile::for_isa(isa);

            // 1. A32 `cond == 0b1111` unconditional extension space (`ARM DDI 0100I` §A3.2.1):
            //    - ARMv4 / ARMv4T: completely UNDEFINED.
            //    - ARMv5T+: `BLX #imm` (`0xFA/0xFB`).
            //    - ARMv5TE+: `PLD` (`0xF550_Fxxx` / `0xF750_Fxx0`, lifted as `OpKind::Nop`).
            //    - `CDP2`/`LDC2`/`STC2`/`MCR2`/`MRC2` are coprocessor ops not modeled in SMIR.
            if (raw >> 28) == 0xF {
                if (raw & 0xFE00_0000) == 0xFA00_0000 {
                    if profile.has_blx() && insn.mnemonic == Mnemonic::BLX {
                        return Ok(());
                    }
                    return reject("BLX immediate requires ARMv5T+");
                }
                let is_armv5te_pld =
                    (raw & 0xFF70_F000) == 0xF550_F000 || (raw & 0xFF70_F010) == 0xF750_F000;
                if is_armv5te_pld && profile.has_pld() {
                    return Ok(());
                }
                return reject("cond=0xF extension space");
            }

            // 2. Reject any coprocessor encoding (`CP0..CP15`) fail-closed in SMIR so CP15,
            //    CP14 Jazelle, VFP9-S, XScale `acc0`, and `iwMMXt` always execute on `Executor`.
            if (raw >> 25) & 0b110 == 0b110 && (raw >> 24) & 0b111 != 0b111 {
                return reject("coprocessor instruction");
            }

            // 3. Per-mnemonic pre-v6 capability and `CPSR.Q` / Jazelle / atomic exclusion gates:
            return match insn.mnemonic {
                Mnemonic::UNKNOWN | Mnemonic::UNDEFINED | Mnemonic::UDF => {
                    reject("undefined encoding")
                }
                Mnemonic::BX if !profile.has_bx() => reject("BX requires ARMv4T+"),
                Mnemonic::BX => Ok(()),
                Mnemonic::BLX if !profile.has_blx() => reject("BLX requires ARMv5T+"),
                Mnemonic::BLX => Ok(()),
                // On pre-v6 cores, `BXJ` is either UNDEFINED (`V4..V5TE`) or enters hardware
                // Jazelle DBX when `JMCR.JE == 1` (`V5TEJ`/ARM926EJ-S); never alias to `BX`!
                Mnemonic::BXJ => reject("BXJ requires runtime Jazelle/undefined dispatch"),
                Mnemonic::CLZ => {
                    let rd = (raw >> 12) & 0xF;
                    let rm = raw & 0xF;
                    if !profile.has_clz() || rd == 15 || rm == 15 {
                        reject("CLZ requires ARMv5T+ and non-PC registers")
                    } else {
                        Ok(())
                    }
                }
                Mnemonic::LDP | Mnemonic::STP => {
                    let rt = (raw >> 12) & 0xF;
                    if !profile.has_ldrd_strd() || (rt & 1) != 0 || rt == 14 {
                        reject("LDRD/STRD requires ARMv5TE+ even R0..R12 pair")
                    } else {
                        Ok(())
                    }
                }
                Mnemonic::A32_HMUL => {
                    if !profile.has_edsp() {
                        return reject("EDSP halfword multiply requires ARMv5TE+");
                    }
                    let rd = (raw >> 16) & 0xF;
                    let ra = (raw >> 12) & 0xF;
                    let rm = (raw >> 8) & 0xF;
                    let rn = raw & 0xF;
                    if rd == 15 || rm == 15 || rn == 15 {
                        return reject("EDSP halfword multiply forbids PC");
                    }
                    match (raw >> 21) & 0x3 {
                        // `SMLA<x><y>` sets sticky `CPSR.Q` on signed overflow -> fail-closed!
                        0b00 => reject("SMLAxy sets sticky CPSR.Q"),
                        // `SMLAW<y>` (bit 5 == 0) sets sticky `CPSR.Q`; `SMULW<y>` (bit 5 == 1) does not!
                        0b01 if (raw >> 5) & 1 == 0 => reject("SMLAWy sets sticky CPSR.Q"),
                        0b01 => Ok(()),
                        // `SMLAL<x><y>` does not affect `CPSR.Q` or `NZCV`; requires `RdHi != RdLo` and `Ra != 15`.
                        0b10 if ra == 15 || rd == ra => {
                            reject("SMLALxy forbids PC and RdHi == RdLo")
                        }
                        0b10 => Ok(()),
                        // `SMUL<x><y>` does not affect `CPSR.Q` or `NZCV`.
                        _ => Ok(()),
                    }
                }
                Mnemonic::A32_SAT_ADDSUB => reject("QADD/QSUB/QDADD/QDSUB sets sticky CPSR.Q"),
                Mnemonic::SWP
                | Mnemonic::BKPT
                | Mnemonic::SVC
                | Mnemonic::MCR
                | Mnemonic::MRC
                | Mnemonic::MCR2
                | Mnemonic::MRC2
                | Mnemonic::MCRR
                | Mnemonic::MRRC
                | Mnemonic::CDP
                | Mnemonic::CDP2
                | Mnemonic::LDC
                | Mnemonic::STC => reject("system/coprocessor/SWP instruction"),

                // Reject all ARMv6 / ARMv6K / ARMv6T2 / ARMv7 / ARMv8 scalar, bitfield,
                // media, synchronization, barrier, divide, and hint additions:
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
                | Mnemonic::WFI
                | Mnemonic::WFE
                | Mnemonic::YIELD
                | Mnemonic::SEV
                | Mnemonic::CRC32B
                | Mnemonic::CRC32H
                | Mnemonic::CRC32W
                | Mnemonic::CRC32CB
                | Mnemonic::CRC32CH
                | Mnemonic::CRC32CW
                | Mnemonic::HLT => reject("post-ARMv5 instruction"),

                _ => {
                    if insn.mnemonic.as_str().starts_with('v') {
                        return reject("VFP/SIMD instruction");
                    }
                    Ok(())
                }
            };
        }

        // Post-v5 version gates (`V6`, `V6K`, `V6T2`, `V7A`, `V8A32`):
        match isa {
            Aarch32Isa::V6 | Aarch32Isa::V6K => match insn.mnemonic {
                Mnemonic::MOVZ
                | Mnemonic::MOVK
                | Mnemonic::MLS
                | Mnemonic::RBIT
                | Mnemonic::BFI
                | Mnemonic::BFC
                | Mnemonic::SBFX
                | Mnemonic::UBFX
                | Mnemonic::SDIV
                | Mnemonic::UDIV
                | Mnemonic::DMB
                | Mnemonic::DSB
                | Mnemonic::ISB => reject("requires ARMv6T2/ARMv7+"),
                _ => Ok(()),
            },
            Aarch32Isa::V6T2 => match insn.mnemonic {
                Mnemonic::SDIV | Mnemonic::UDIV | Mnemonic::DMB | Mnemonic::DSB | Mnemonic::ISB => {
                    reject("requires ARMv7+")
                }
                _ => Ok(()),
            },
            Aarch32Isa::V8A32 if insn.mnemonic == Mnemonic::SWP => {
                reject("SWP removed in ARMv8-A32")
            }
            _ => Ok(()),
        }
    }

    fn extract_signed_half(
        reg_num: u8,
        top: bool,
        pc: GuestAddr,
        ctx: &mut LiftContext,
        ops: &mut Vec<SmirOp>,
    ) -> VReg {
        let dst = ctx.alloc_vreg();
        let src = Self::reg(reg_num);
        if top {
            Self::push(
                ops,
                pc,
                OpKind::Sar {
                    dst,
                    src,
                    amount: SrcOperand::Imm(16),
                    width: OpWidth::W32,
                    flags: FlagUpdate::None,
                },
            );
        } else {
            Self::push(
                ops,
                pc,
                OpKind::SignExtend {
                    dst,
                    src,
                    from_width: OpWidth::W16,
                    to_width: OpWidth::W32,
                },
            );
        }
        dst
    }

    /// Lift non-`Q`-setting ARMv5TE DSP halfword multiplies (`SMUL<x><y>`, `SMULW<y>`,
    /// `SMLAL<x><y>`) into canonical SMIR without modifying `CPSR.NZCV` or `CPSR.Q`.
    pub(super) fn lift_armv5te_hmul(
        &self,
        insn: &DecodedInsn,
        pc: GuestAddr,
        ctx: &mut LiftContext,
        ops: &mut Vec<SmirOp>,
    ) -> Result<ControlFlow, LiftError> {
        let raw = insn.raw;
        let rd = ((raw >> 16) & 0xF) as u8;
        let ra = ((raw >> 12) & 0xF) as u8;
        let rm = ((raw >> 8) & 0xF) as u8;
        let rn = (raw & 0xF) as u8;
        if rd >= 15 || rm >= 15 || rn >= 15 {
            return Err(LiftError::Unsupported {
                addr: pc,
                mnemonic: "A32 halfword multiply uses PC".to_string(),
            });
        }

        let n_top = (raw >> 5) & 1 != 0;
        let m_top = (raw >> 6) & 1 != 0;

        match (raw >> 21) & 0x3 {
            // `SMULW<y>`: `Rd = ((sext32(Rn) * sext16(Rm.y)) >> 16)[31:0]` (when bit 5 == 1)
            0b01 if n_top => {
                let rm_h = Self::extract_signed_half(rm, m_top, pc, ctx, ops);
                let prod_lo = ctx.alloc_vreg();
                let prod_hi = ctx.alloc_vreg();
                Self::push(
                    ops,
                    pc,
                    OpKind::MulS {
                        dst_lo: prod_lo,
                        dst_hi: Some(prod_hi),
                        src1: Self::reg(rn),
                        src2: SrcOperand::Reg(rm_h),
                        width: OpWidth::W32,
                        flags: FlagUpdate::None,
                    },
                );
                let lo_sh = ctx.alloc_vreg();
                let hi_sh = ctx.alloc_vreg();
                Self::push(
                    ops,
                    pc,
                    OpKind::Shr {
                        dst: lo_sh,
                        src: prod_lo,
                        amount: SrcOperand::Imm(16),
                        width: OpWidth::W32,
                        flags: FlagUpdate::None,
                    },
                );
                Self::push(
                    ops,
                    pc,
                    OpKind::Shl {
                        dst: hi_sh,
                        src: prod_hi,
                        amount: SrcOperand::Imm(16),
                        width: OpWidth::W32,
                        flags: FlagUpdate::None,
                    },
                );
                Self::push(
                    ops,
                    pc,
                    OpKind::Or {
                        dst: Self::reg(rd),
                        src1: lo_sh,
                        src2: SrcOperand::Reg(hi_sh),
                        width: OpWidth::W32,
                        flags: FlagUpdate::None,
                    },
                );
                Ok(ControlFlow::Fallthrough)
            }
            // `SMLAL<x><y>`: `RdHi:RdLo += sext16(Rn.x) * sext16(Rm.y)` (`RdHi = rd`, `RdLo = ra`)
            0b10 => {
                if ra >= 15 || rd == ra {
                    return Err(LiftError::Unsupported {
                        addr: pc,
                        mnemonic: "A32 SMLALxy uses PC or aliased RdHi/RdLo".to_string(),
                    });
                }
                let rn_h = Self::extract_signed_half(rn, n_top, pc, ctx, ops);
                let rm_h = Self::extract_signed_half(rm, m_top, pc, ctx, ops);
                let prod32 = ctx.alloc_vreg();
                Self::push(
                    ops,
                    pc,
                    OpKind::MulS {
                        dst_lo: prod32,
                        dst_hi: None,
                        src1: rn_h,
                        src2: SrcOperand::Reg(rm_h),
                        width: OpWidth::W32,
                        flags: FlagUpdate::None,
                    },
                );
                // Note: max product is (-32768)*(-32768) = +0x4000_0000 <= i32::MAX, so `prod32`
                // represents the exact signed product in 32-bit two's complement!
                let prod64 = ctx.alloc_vreg();
                let lo64 = ctx.alloc_vreg();
                let hi64 = ctx.alloc_vreg();
                let hi_sh = ctx.alloc_vreg();
                let acc64 = ctx.alloc_vreg();
                let sum64 = ctx.alloc_vreg();
                let sum_hi = ctx.alloc_vreg();
                Self::push(
                    ops,
                    pc,
                    OpKind::SignExtend {
                        dst: prod64,
                        src: prod32,
                        from_width: OpWidth::W32,
                        to_width: OpWidth::W64,
                    },
                );
                Self::push(
                    ops,
                    pc,
                    OpKind::ZeroExtend {
                        dst: lo64,
                        src: Self::reg(ra),
                        from_width: OpWidth::W32,
                        to_width: OpWidth::W64,
                    },
                );
                Self::push(
                    ops,
                    pc,
                    OpKind::ZeroExtend {
                        dst: hi64,
                        src: Self::reg(rd),
                        from_width: OpWidth::W32,
                        to_width: OpWidth::W64,
                    },
                );
                Self::push(
                    ops,
                    pc,
                    OpKind::Shl {
                        dst: hi_sh,
                        src: hi64,
                        amount: SrcOperand::Imm(32),
                        width: OpWidth::W64,
                        flags: FlagUpdate::None,
                    },
                );
                Self::push(
                    ops,
                    pc,
                    OpKind::Or {
                        dst: acc64,
                        src1: lo64,
                        src2: SrcOperand::Reg(hi_sh),
                        width: OpWidth::W64,
                        flags: FlagUpdate::None,
                    },
                );
                Self::push(
                    ops,
                    pc,
                    OpKind::Add {
                        dst: sum64,
                        src1: acc64,
                        src2: SrcOperand::Reg(prod64),
                        width: OpWidth::W64,
                        flags: FlagUpdate::None,
                    },
                );
                Self::push(
                    ops,
                    pc,
                    OpKind::Mov {
                        dst: Self::reg(ra),
                        src: SrcOperand::Reg(sum64),
                        width: OpWidth::W32,
                    },
                );
                Self::push(
                    ops,
                    pc,
                    OpKind::Shr {
                        dst: sum_hi,
                        src: sum64,
                        amount: SrcOperand::Imm(32),
                        width: OpWidth::W64,
                        flags: FlagUpdate::None,
                    },
                );
                Self::push(
                    ops,
                    pc,
                    OpKind::Mov {
                        dst: Self::reg(rd),
                        src: SrcOperand::Reg(sum_hi),
                        width: OpWidth::W32,
                    },
                );
                Ok(ControlFlow::Fallthrough)
            }
            // `SMUL<x><y>`: `Rd = sext16(Rn.x) * sext16(Rm.y)`
            0b11 => {
                let rn_h = Self::extract_signed_half(rn, n_top, pc, ctx, ops);
                let rm_h = Self::extract_signed_half(rm, m_top, pc, ctx, ops);
                Self::push(
                    ops,
                    pc,
                    OpKind::MulS {
                        dst_lo: Self::reg(rd),
                        dst_hi: None,
                        src1: rn_h,
                        src2: SrcOperand::Reg(rm_h),
                        width: OpWidth::W32,
                        flags: FlagUpdate::None,
                    },
                );
                Ok(ControlFlow::Fallthrough)
            }
            _ => Err(LiftError::Unsupported {
                addr: pc,
                mnemonic: "A32 SMLAxy/SMLAWy sets sticky CPSR.Q".to_string(),
            }),
        }
    }
}
