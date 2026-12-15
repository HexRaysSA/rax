//! Version-gated Thumb-1 (`ARMv4T`, `ARMv5T`, `ARMv5TE`, `ARMv5TEJ`, `XScale`,
//! `iwMMXt`, `iwMMXt2`, `ARMv6`, `ARMv6K`) SMIR admission and split 2-byte
//! `BL` / `BLX` prefix & suffix lifting (`ARM DDI 0100I` §A7.1.16–17).

use crate::config::Aarch32Isa;
use crate::isa::arm::ExecutionState;
use crate::isa::arm::aarch32::profile::Aarch32CoreProfile;
use crate::isa::arm::decoder::{DecodedInsn, Mnemonic, Operand, ThumbDecoder};
use crate::smir::ir::CallTarget;
use crate::smir::ir::flags::FlagUpdate;
use crate::smir::ir::ops::{OpKind, SmirOp};
use crate::smir::ir::types::{GuestAddr, OpWidth, SrcOperand};
use crate::smir::lift::{ControlFlow, LiftContext, LiftError};

use super::ThumbLifter;

impl ThumbLifter {
    /// Create a version-gated Thumb SMIR lifter for a specific [`Aarch32Isa`].
    pub fn with_isa(isa: Aarch32Isa) -> Self {
        let mut lifter = Self::new();
        lifter.configured_isa = Some(isa);
        lifter
    }

    /// Return the explicitly configured 32-bit ARM ISA revision, if any.
    pub fn configured_isa(&self) -> Option<Aarch32Isa> {
        self.configured_isa
    }

    /// Returns `true` when `isa` supports only 16-bit Thumb-1 instructions
    /// (i.e. pre-Thumb-2: `V4T..=Iwmmxt2`, `V6`, `V6K`).
    #[inline]
    pub(super) fn is_thumb1_only_isa(isa: Aarch32Isa) -> bool {
        isa.is_pre_v6() || matches!(isa, Aarch32Isa::V6 | Aarch32Isa::V6K)
    }

    /// Decode one Thumb instruction honoring `self.configured_isa`.
    ///
    /// On pre-Thumb-2 ISAs (`ARMv4T..=ARMv6K`), strictly consumes **2 bytes**
    /// (never reading a second halfword across a page boundary) and decodes
    /// `0xF000..=0xFFFF` / `0xE800..=0xEFFE` as independent 2-byte Thumb-1
    /// `BL`/`BLX` prefix and suffix instructions; on `ARMv4` (`!has_thumb1()`),
    /// rejects Thumb execution outright.
    pub(super) fn decode_for_configured_isa(
        &self,
        bytes: &[u8],
        addr: GuestAddr,
    ) -> Result<DecodedInsn, LiftError> {
        let Some(isa) = self.configured_isa else {
            return Self::decode(bytes, addr);
        };
        if isa == Aarch32Isa::V4 {
            return Err(LiftError::Unsupported {
                addr,
                mnemonic: "Thumb execution is not supported on ARMv4".to_string(),
            });
        }
        if Self::is_thumb1_only_isa(isa) {
            if bytes.len() < 2 {
                return Err(LiftError::Incomplete {
                    addr,
                    have: bytes.len(),
                    need: 2,
                });
            }
            let hw1 = u16::from_le_bytes([bytes[0], bytes[1]]);
            return ThumbDecoder::decode_thumb1_16bit(hw1, isa).map_err(|_| {
                LiftError::InvalidEncoding {
                    addr,
                    bytes: bytes[..2].to_vec(),
                }
            });
        }
        Self::decode(bytes, addr)
    }

    /// Fail-closed architectural admission check for a Thumb instruction under `isa`.
    pub(super) fn admit_isa_insn(
        &self,
        insn: &DecodedInsn,
        pc: GuestAddr,
        isa: Aarch32Isa,
    ) -> Result<(), LiftError> {
        let reject = |reason: &str| {
            Err(LiftError::Unsupported {
                addr: pc,
                mnemonic: format!(
                    "Thumb {:?} ({reason}) not admitted on {isa:?}",
                    insn.mnemonic
                ),
            })
        };

        if isa == Aarch32Isa::V4 {
            return reject("ARMv4 has no Thumb state");
        }

        if Self::is_thumb1_only_isa(isa) {
            if insn.size != 2 || insn.state == ExecutionState::Thumb2 {
                return reject("32-bit Thumb-2 encoding requires ARMv6T2+");
            }
            if (insn.raw & 0xFF00) == 0xBF00 {
                return reject("0xBFxx IT/hint block requires ARMv6T2+");
            }
        }

        if isa.is_pre_v6() {
            let profile = Aarch32CoreProfile::for_isa(isa);
            // Reject ARMv6 `SETEND` / `CPS` (`0xB65x` / `0xB66x` / `0xB67x`).
            if (insn.raw & 0xFF80) == 0xB600 {
                return reject("CPS/SETEND requires ARMv6+");
            }
            return match insn.mnemonic {
                Mnemonic::UNKNOWN | Mnemonic::UNDEFINED | Mnemonic::UDF => {
                    reject("undefined encoding")
                }
                Mnemonic::BLX | Mnemonic::T16_BLX_SUFFIX if !profile.has_blx() => {
                    reject("Thumb BLX requires ARMv5T+")
                }
                Mnemonic::T16_BLX_SUFFIX if (insn.raw & 1) != 0 => {
                    reject("Thumb BLX suffix bit 0 must be 0")
                }
                Mnemonic::BXJ => reject("Thumb BXJ not admitted"),
                Mnemonic::BKPT | Mnemonic::SVC => reject("Thumb trap/syscall handled by runtime"),
                // ARMv6 16-bit byte/halfword extend & byte-reverse instructions
                // (`0xB2xx` / `0xBAxx`) and ARMv6T2+ `CBZ`/`CBNZ`/`IT`/`MOVW`/`MOVT`/bitfields/div:
                Mnemonic::SXTB
                | Mnemonic::SXTH
                | Mnemonic::UXTB
                | Mnemonic::UXTH
                | Mnemonic::REV
                | Mnemonic::REV16
                | Mnemonic::REV32
                | Mnemonic::REV64
                | Mnemonic::REVSH
                | Mnemonic::CBZ
                | Mnemonic::CBNZ
                | Mnemonic::IT
                | Mnemonic::TBB
                | Mnemonic::TBH
                | Mnemonic::MOVZ
                | Mnemonic::MOVK
                | Mnemonic::RBIT
                | Mnemonic::BFI
                | Mnemonic::BFC
                | Mnemonic::SBFX
                | Mnemonic::UBFX
                | Mnemonic::MLS
                | Mnemonic::SDIV
                | Mnemonic::UDIV
                | Mnemonic::LDP
                | Mnemonic::STP
                | Mnemonic::DMB
                | Mnemonic::DSB
                | Mnemonic::ISB
                | Mnemonic::WFI
                | Mnemonic::WFE
                | Mnemonic::YIELD
                | Mnemonic::SEV => reject("post-ARMv5 Thumb instruction"),
                _ => Ok(()),
            };
        }

        if matches!(isa, Aarch32Isa::V6 | Aarch32Isa::V6K) {
            return match insn.mnemonic {
                Mnemonic::CBZ
                | Mnemonic::CBNZ
                | Mnemonic::IT
                | Mnemonic::TBB
                | Mnemonic::TBH
                | Mnemonic::MOVZ
                | Mnemonic::MOVK
                | Mnemonic::RBIT
                | Mnemonic::BFI
                | Mnemonic::BFC
                | Mnemonic::SBFX
                | Mnemonic::UBFX
                | Mnemonic::MLS
                | Mnemonic::SDIV
                | Mnemonic::UDIV
                | Mnemonic::LDP
                | Mnemonic::STP => reject("requires ARMv6T2+"),
                _ => Ok(()),
            };
        }

        if isa == Aarch32Isa::V6T2 && matches!(insn.mnemonic, Mnemonic::SDIV | Mnemonic::UDIV) {
            return reject("SDIV/UDIV requires ARMv7+");
        }

        Ok(())
    }

    /// Lift Thumb-1 2-byte split `BL`/`BLX` instructions:
    /// - `T16_BL_PREFIX` (`0xF000..=0xF7FF`): `LR = (PC + 4) + (SignExtend(imm11) << 12)`
    /// - `T16_BL_SUFFIX` (`0xF800..=0xFFFF`): `target = ((LR + (imm11 << 1)) & !1) | 1; LR = (PC + 2) | 1`
    /// - `T16_BLX_SUFFIX` (`0xE800..=0xEFFE` even): `target = (LR + (imm11 << 1)) & !3; LR = (PC + 2) | 1`
    pub(super) fn lift_thumb1_split_bl(
        &self,
        insn: &DecodedInsn,
        pc: GuestAddr,
        ctx: &mut LiftContext,
        ops: &mut Vec<SmirOp>,
    ) -> Result<Option<ControlFlow>, LiftError> {
        let pc32 = Self::pc32(pc)?;
        match insn.mnemonic {
            Mnemonic::T16_BL_PREFIX => {
                let Some(Operand::Imm(imm)) = insn.operands.first() else {
                    return Err(LiftError::Internal(
                        "invalid Thumb-1 BL prefix operands".to_string(),
                    ));
                };
                let offset_hi = imm.value as i32 as u32;
                let lr_val = pc32.wrapping_add(4).wrapping_add(offset_hi);
                Self::push(
                    ops,
                    pc,
                    OpKind::Mov {
                        dst: Self::reg(14),
                        src: SrcOperand::Imm(i64::from(lr_val)),
                        width: OpWidth::W32,
                    },
                );
                Ok(Some(ControlFlow::Fallthrough))
            }
            Mnemonic::T16_BL_SUFFIX => {
                let Some(Operand::Imm(imm)) = insn.operands.first() else {
                    return Err(LiftError::Internal(
                        "invalid Thumb-1 BL suffix operands".to_string(),
                    ));
                };
                let offset_lo = imm.value as u32;
                let sum_vreg = ctx.alloc_vreg();
                let aligned_vreg = ctx.alloc_vreg();
                let thumb_target_vreg = ctx.alloc_vreg();
                Self::push(
                    ops,
                    pc,
                    OpKind::Add {
                        dst: sum_vreg,
                        src1: Self::reg(14),
                        src2: SrcOperand::Imm(i64::from(offset_lo)),
                        width: OpWidth::W32,
                        flags: FlagUpdate::None,
                    },
                );
                Self::push(
                    ops,
                    pc,
                    OpKind::And {
                        dst: aligned_vreg,
                        src1: sum_vreg,
                        src2: SrcOperand::Imm(!1i64),
                        width: OpWidth::W32,
                        flags: FlagUpdate::None,
                    },
                );
                // Force bit 0 = 1 so interworking call target explicitly preserves Thumb state (`CPSR.T = 1`).
                Self::push(
                    ops,
                    pc,
                    OpKind::Or {
                        dst: thumb_target_vreg,
                        src1: aligned_vreg,
                        src2: SrcOperand::Imm(1),
                        width: OpWidth::W32,
                        flags: FlagUpdate::None,
                    },
                );
                Self::push(
                    ops,
                    pc,
                    OpKind::Mov {
                        dst: Self::reg(14),
                        src: SrcOperand::Imm(i64::from(pc32.wrapping_add(2) | 1)),
                        width: OpWidth::W32,
                    },
                );
                Ok(Some(ControlFlow::Call {
                    target: CallTarget::IndirectInterworking(thumb_target_vreg),
                }))
            }
            Mnemonic::T16_BLX_SUFFIX => {
                let Some(Operand::Imm(imm)) = insn.operands.first() else {
                    return Err(LiftError::Internal(
                        "invalid Thumb-1 BLX suffix operands".to_string(),
                    ));
                };
                let offset_lo = imm.value as u32;
                let sum_vreg = ctx.alloc_vreg();
                let arm_target_vreg = ctx.alloc_vreg();
                Self::push(
                    ops,
                    pc,
                    OpKind::Add {
                        dst: sum_vreg,
                        src1: Self::reg(14),
                        src2: SrcOperand::Imm(i64::from(offset_lo)),
                        width: OpWidth::W32,
                        flags: FlagUpdate::None,
                    },
                );
                // Word-align (`& !3`, bit 0 = 0) so interworking call switches to ARM state (`CPSR.T = 0`).
                Self::push(
                    ops,
                    pc,
                    OpKind::And {
                        dst: arm_target_vreg,
                        src1: sum_vreg,
                        src2: SrcOperand::Imm(!3i64),
                        width: OpWidth::W32,
                        flags: FlagUpdate::None,
                    },
                );
                Self::push(
                    ops,
                    pc,
                    OpKind::Mov {
                        dst: Self::reg(14),
                        src: SrcOperand::Imm(i64::from(pc32.wrapping_add(2) | 1)),
                        width: OpWidth::W32,
                    },
                );
                Ok(Some(ControlFlow::Call {
                    target: CallTarget::IndirectInterworking(arm_target_vreg),
                }))
            }
            _ => Ok(None),
        }
    }
}
