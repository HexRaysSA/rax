//! ARM64, AArch32 (A32), and Thumb (T16/T32) static decode, fail-closed per-ISA
//! admission (`ARMv4`..`ARMv8-A32`), and SMIR lifting for `rax-isa-oracle`.

use rax_core::guest::Aarch32Isa;
use rax_model_arm::ExecutionState;
use rax_model_arm::aarch32::profile::Aarch32CoreProfile;
use rax_model_arm::decoder::{DecodedInsn, Decoder as ArmDecoder, Mnemonic, ThumbDecoder};
use rax_smir::ir::types::SourceArch;
use rax_smir::lift::arm::aarch32::Aarch32Lifter;
use rax_smir::lift::arm::thumb::ThumbLifter;
use rax_smir::lift::{LiftContext, LiftError, LiftResult, SmirLifter};
use serde_json::{Value, json};

use super::arm_control_flow::arm_control_flow;
use super::{
    ArmState, OracleOptions, hex_u32, hex_u64, input_json, lift_smir, side_effects_not_run,
};

pub(super) fn decode_arm(bytes: &[u8], opts: &OracleOptions) -> Result<Value, String> {
    let state = opts.arm_state.execution_state();
    let decoder = ArmDecoder::new(state);
    let insn = match (opts.arm_state, opts.arm_isa) {
        (ArmState::Thumb, Some(isa)) if isa == Aarch32Isa::V4 => {
            return Err("Thumb execution is not supported on ARMv4".to_string());
        }
        (ArmState::Thumb, Some(isa)) if !isa.has_thumb2() => {
            if bytes.len() < 2 {
                return Err("Thumb-1 decode requires at least 2 bytes".to_string());
            }
            let hw = u16::from_le_bytes([bytes[0], bytes[1]]);
            ThumbDecoder::decode_thumb1_16bit(hw, isa).map_err(|e| e.to_string())?
        }
        (ArmState::Aarch32, Some(isa)) if isa.is_pre_v6() => decoder
            .decode_for_isa(bytes, isa)
            .map_err(|e| e.to_string())?,
        _ => decoder.decode(bytes).map_err(|e| e.to_string())?,
    };

    if let Some(isa) = opts.arm_isa
        && opts.arm_state != ArmState::Aarch64
    {
        admit_oracle_arm32_decode(&insn, opts.arm_state, isa)?;
    }

    let control_flow = arm_control_flow(&insn, opts.pc);
    let smir_arch = match opts.arm_state {
        ArmState::Aarch64 => SourceArch::Aarch64,
        ArmState::Aarch32 => SourceArch::Aarch32,
        ArmState::Thumb => SourceArch::Thumb,
    };
    let smir = if opts.include_smir {
        lift_smir(smir_arch, bytes, opts)
    } else {
        json!({
            "available": false,
            "reason": "disabled",
        })
    };

    let mut out = json!({
        "isa": "arm",
        "arm_state": format!("{:?}", opts.arm_state).to_lowercase(),
        "pc": hex_u64(opts.pc),
        "input": input_json(bytes),
        "decoded_ops": [{
            "offset": 0,
            "size": insn.size,
            "raw": hex_u32(insn.raw),
            "mnemonic": insn.mnemonic.to_string(),
            "condition": insn.cond.map(|cond| format!("{:?}", cond)),
            "sets_flags": insn.sets_flags,
            "operands": insn.operands.iter().map(|op| format!("{op:?}")).collect::<Vec<_>>(),
            "debug": format!("{insn:?}"),
        }],
        "packet_flags": null,
        "control_flow": control_flow,
        "smir": smir,
        "side_effects": side_effects_not_run(),
    });
    if let Some(isa) = opts.arm_isa
        && let Some(obj) = out.as_object_mut()
    {
        obj.insert("arm_isa".to_string(), json!(isa.as_str()));
    }
    Ok(out)
}

pub(super) fn lift_arm32(
    source: SourceArch,
    bytes: &[u8],
    opts: &OracleOptions,
    ctx: &mut LiftContext,
) -> Result<LiftResult, LiftError> {
    match source {
        SourceArch::Aarch32 => {
            let mut lifter = match opts.arm_isa {
                Some(isa) => Aarch32Lifter::with_isa(isa),
                None => Aarch32Lifter::new(),
            };
            lifter.lift_insn(opts.pc, bytes, ctx)
        }
        SourceArch::Thumb => {
            let mut lifter = match opts.arm_isa {
                Some(isa) => ThumbLifter::with_isa(isa),
                None => ThumbLifter::new(),
            };
            lifter.lift_insn(opts.pc, bytes, ctx)
        }
        _ => Err(LiftError::Internal(format!(
            "unexpected non-AArch32 source {source:?}"
        ))),
    }
}

/// Fail-closed static instruction admission check for 32-bit ARM (`A32` and `Thumb`)
/// under an explicit [`Aarch32Isa`] revision (`ARMv4`..`ARMv8-A32`).
pub(super) fn admit_oracle_arm32_decode(
    insn: &DecodedInsn,
    state: ArmState,
    isa: Aarch32Isa,
) -> Result<(), String> {
    let raw = insn.raw;
    let err = |msg: &str| {
        Err(format!(
            "{:?} ({raw:#x}) is not defined on {}: {msg}",
            insn.mnemonic,
            isa.as_str()
        ))
    };

    if state == ArmState::Thumb {
        if !isa.has_thumb1() {
            return err("ARMv4 has no Thumb execution state");
        }
        if !isa.has_thumb2() {
            if insn.size != 2 || insn.state == ExecutionState::Thumb2 {
                return err("32-bit Thumb-2 requires ARMv6T2+");
            }
            if (raw & 0xFF00) == 0xBF00 {
                return err("0xBFxx IT/hint block requires ARMv6T2+");
            }
        }
        if isa.is_pre_v6() {
            let profile = Aarch32CoreProfile::for_isa(isa);
            if (raw & 0xFF80) == 0xB600 {
                return err("CPS/SETEND requires ARMv6+");
            }
            match insn.mnemonic {
                Mnemonic::UNKNOWN | Mnemonic::UNDEFINED | Mnemonic::UDF => {
                    return err("undefined Thumb-1 encoding");
                }
                Mnemonic::BKPT if !profile.has_bkpt() => return err("BKPT requires ARMv5T+"),
                Mnemonic::BLX | Mnemonic::T16_BLX_SUFFIX if !profile.has_blx() => {
                    return err("Thumb BLX requires ARMv5T+");
                }
                Mnemonic::T16_BLX_SUFFIX if (raw & 1) != 0 => {
                    return err("odd Thumb BLX suffix is undefined");
                }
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
                | Mnemonic::UDIV => return err("requires ARMv6/ARMv6T2/ARMv7+"),
                _ => return Ok(()),
            }
        }
        if matches!(isa, Aarch32Isa::V6 | Aarch32Isa::V6K)
            && matches!(
                insn.mnemonic,
                Mnemonic::CBZ
                    | Mnemonic::CBNZ
                    | Mnemonic::IT
                    | Mnemonic::MOVZ
                    | Mnemonic::MOVK
                    | Mnemonic::BFI
                    | Mnemonic::BFC
                    | Mnemonic::SBFX
                    | Mnemonic::UBFX
                    | Mnemonic::MLS
                    | Mnemonic::SDIV
                    | Mnemonic::UDIV
            )
        {
            return err("requires ARMv6T2/ARMv7+");
        }
        if isa == Aarch32Isa::V6T2 && matches!(insn.mnemonic, Mnemonic::SDIV | Mnemonic::UDIV) {
            return err("SDIV/UDIV requires ARMv7+");
        }
        return Ok(());
    }

    // A32 (`ArmState::Aarch32`) admission:
    if isa.is_pre_v6() {
        let profile = if isa == Aarch32Isa::V5TEJ {
            // ARM926EJ-S supports optional VFP9-S alongside Jazelle DBX & TCM.
            Aarch32CoreProfile::arm926ejs(true)
        } else {
            Aarch32CoreProfile::for_isa(isa)
        };

        if insn.mnemonic == Mnemonic::BKPT && (raw >> 28) != 0xE {
            return err("pre-v6 BKPT requires cond == AL");
        }
        if (raw >> 28) == 0xF {
            if (raw & 0xFE00_0000) == 0xFA00_0000 {
                return if profile.has_blx() && insn.mnemonic == Mnemonic::BLX {
                    Ok(())
                } else {
                    err("BLX immediate requires ARMv5T+")
                };
            }
            let is_pld = (raw & 0xFF70_F000) == 0xF550_F000 || (raw & 0xFF70_F010) == 0xF750_F000;
            if is_pld {
                return if profile.has_pld() {
                    Ok(())
                } else {
                    err("PLD requires ARMv5TE+")
                };
            }
            if (raw & 0xFE00_0000) == 0xFC00_0000 {
                if (raw & 0x0FE0_0000) == 0x0C40_0000 || (raw & 0x0FB0_0000) == 0x0C00_0000 {
                    return err("MCRR2/MRRC2 or unallocated LDC2/STC2 requires ARMv6+");
                }
                return if profile.has_coproc_v5() && admit_coproc(raw, profile) {
                    Ok(())
                } else {
                    err("LDC2/STC2 coprocessor not available on this pre-v6 profile")
                };
            }
            if (raw & 0xFF00_0000) == 0xFE00_0000 {
                return if profile.has_coproc_v5() && admit_coproc(raw, profile) {
                    Ok(())
                } else {
                    err("CDP2/MCR2/MRC2 coprocessor not available on this pre-v6 profile")
                };
            }
            return err("cond=0xF extension encoding requires ARMv6+");
        }

        if (raw >> 25) & 0b110 == 0b110
            && (raw >> 24) & 0b111 != 0b111
            && !admit_coproc(raw, profile)
        {
            return err("coprocessor number is not present on this pre-v6 core");
        }

        return match insn.mnemonic {
            Mnemonic::UNKNOWN | Mnemonic::UNDEFINED | Mnemonic::UDF => err("undefined encoding"),
            Mnemonic::BX if !profile.has_bx() => err("BX requires ARMv4T+"),
            Mnemonic::BLX if !profile.has_blx() => err("BLX requires ARMv5T+"),
            Mnemonic::CLZ if !profile.has_clz() => err("CLZ requires ARMv5T+"),
            Mnemonic::BKPT if !profile.has_bkpt() => err("BKPT requires ARMv5T+"),
            Mnemonic::LDP | Mnemonic::STP if !profile.has_ldrd_strd() => {
                err("LDRD/STRD requires ARMv5TE+")
            }
            Mnemonic::MCRR | Mnemonic::MRRC if ((raw >> 8) & 15) == 15 => {
                err("pre-v6 cores have no CP15 pair registers")
            }
            Mnemonic::MCRR | Mnemonic::MRRC if !profile.has_mcrr_mrrc() => {
                err("MCRR/MRRC requires ARMv5TE+")
            }
            Mnemonic::A32_HMUL | Mnemonic::A32_SAT_ADDSUB if !profile.has_edsp() => {
                err("EDSP requires ARMv5TE+")
            }
            Mnemonic::BXJ if !profile.has_jazelle() => err("BXJ requires ARMv5TEJ+"),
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
            | Mnemonic::CRC32B
            | Mnemonic::CRC32H
            | Mnemonic::CRC32W
            | Mnemonic::CRC32CB
            | Mnemonic::CRC32CH
            | Mnemonic::CRC32CW
            | Mnemonic::HLT => err("requires ARMv6/ARMv6T2/ARMv7/ARMv8+"),
            _ => {
                if !profile.has_vfp() && insn.mnemonic.as_str().starts_with('v') {
                    return err("VFP/SIMD not present on this pre-v6 core");
                }
                Ok(())
            }
        };
    }

    match isa {
        Aarch32Isa::V6 | Aarch32Isa::V6K
            if matches!(
                insn.mnemonic,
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
                    | Mnemonic::ISB
            ) =>
        {
            err("requires ARMv6T2/ARMv7+")
        }
        Aarch32Isa::V6T2
            if matches!(
                insn.mnemonic,
                Mnemonic::SDIV | Mnemonic::UDIV | Mnemonic::DMB | Mnemonic::DSB | Mnemonic::ISB
            ) =>
        {
            err("requires ARMv7+")
        }
        Aarch32Isa::V8A32 if insn.mnemonic == Mnemonic::SWP => err("SWP removed in ARMv8-A32"),
        _ => Ok(()),
    }
}

fn admit_coproc(raw: u32, profile: Aarch32CoreProfile) -> bool {
    let cp = (raw >> 8) & 0xF;
    if (cp == 10 || cp == 11) && !profile.has_vfp() {
        return false;
    }
    if (cp == 0 || cp == 1) && !profile.has_xscale_acc0() {
        return false;
    }
    if cp == 14 && !profile.has_jazelle() {
        return false;
    }
    true
}
