//! Pre-ARMv6 (`ARMv4`, `ARMv4T`, `ARMv5T`, `ARMv5TE`, `ARMv5TEJ`, `XScale`, `iwMMXt2`,
//! `ARMv6`, `ARMv6T2`) version-gated SMIR admission, split Thumb-1 `BL`/`BLX`, and
//! ARMv5TE halfword-multiply (`SMULxy`, `SMULWy`, `SMLALxy`) `O0`/`O1`/`O2` interpreter
//! vs direct `Executor` equivalence tests.

use crate::config::Aarch32Isa;
use crate::isa::arm::ExecutionState;
use crate::isa::arm::aarch32::cpu::{Armv7Cpu, FlatMemory as ArmFlatMemory, Psr};
use crate::isa::arm::aarch32::instructions::{ExecResult, Executor};
use crate::isa::arm::decoder::Decoder;
use crate::smir::interpret::{BlockResult, SmirInterpreter};
use crate::smir::ir::context::{ArchRegState, SmirContext};
use crate::smir::ir::memory::FlatMemory as SmirFlatMemory;
use crate::smir::ir::types::{FunctionId, SourceArch};
use crate::smir::ir::{CallTarget, FunctionBuilder, Terminator};
use crate::smir::lift::aarch32::Aarch32Lifter;
use crate::smir::lift::thumb::ThumbLifter;
use crate::smir::lift::{ControlFlow, LiftContext, LiftError, SmirLifter};
use crate::smir::optimize::{OptLevel, optimize_function};

fn lift_a32_for(isa: Aarch32Isa, raw: u32) -> Result<crate::smir::lift::LiftResult, LiftError> {
    let mut lifter = Aarch32Lifter::with_isa(isa);
    let mut ctx = LiftContext::new(SourceArch::Aarch32);
    lifter.lift_insn(0x1000, &raw.to_le_bytes(), &mut ctx)
}

fn lift_thumb_for(
    isa: Aarch32Isa,
    bytes: &[u8],
) -> Result<crate::smir::lift::LiftResult, LiftError> {
    let mut lifter = ThumbLifter::with_isa(isa);
    let mut ctx = LiftContext::new(SourceArch::Thumb);
    lifter.lift_insn(0x1000, bytes, &mut ctx)
}

#[test]
fn version_gated_a32_lifter_enforces_exact_isa_boundaries_fail_closed() {
    let bx_r3 = 0xE12F_FF13u32; // bx r3 (ARMv4T+)
    let blx_r3 = 0xE12F_FF33u32; // blx r3 (ARMv5T+)
    let blx_imm = 0xFA00_0010u32; // blx #0x48 (ARMv5T+)
    let clz_r0_r1 = 0xE16F_0F11u32; // clz r0, r1 (ARMv5T+)
    let pld_r1 = 0xF551_F000u32; // pld [r1] (ARMv5TE+)
    let ldrd_r2 = 0xE1C1_20D0u32; // ldrd r2, r3, [r1] (ARMv5TE+)
    let smulbb = 0xE160_0281u32; // smulbb r0, r1, r2 (ARMv5TE+)
    let smulwt = 0xE120_02E1u32; // smulwt r0, r1, r2 (ARMv5TE+)
    let smlalbt = 0xE141_03C2u32; // smlalbt r0, r1, r2, r3 (ARMv5TE+)

    // Always-rejected on all pre-v6 ISAs (sets CPSR.Q, enters Jazelle, coproc, atomic, or post-v5):
    let smlabb = 0xE100_3281u32; // smlabb r0, r1, r2, r3 (sets CPSR.Q)
    let smlawb = 0xE120_3281u32; // smlawb r0, r1, r2, r3 (sets CPSR.Q)
    let qadd = 0xE102_0051u32; // qadd r0, r1, r2 (sets CPSR.Q)
    let bxj_r3 = 0xE12F_FF23u32; // bxj r3 (runtime Jazelle/undef)
    let swp_r0 = 0xE102_0091u32; // swp r0, r1, [r2]
    let mrc_midr = 0xEE10_0F10u32; // mrc p15, 0, r0, c0, c0, 0
    let movw = 0xE301_0234u32; // movw r0, #0x1234 (ARMv6T2+)
    let movt = 0xE345_0678u32; // movt r0, #0x5678 (ARMv6T2+)
    let rev = 0xE6BF_0F31u32; // rev r0, r1 (ARMv6+)
    let ubfx = 0xE7E3_0151u32; // ubfx r0, r1, #2, #4 (ARMv6T2+)
    let udiv = 0xE730_F211u32; // udiv r0, r1, r2 (ARMv7+)

    // 1. ARMv4 (`SA-1100`): rejects BX, BLX, CLZ, PLD, LDRD, SMUL*; admits ADD/SUB/MUL.
    assert!(lift_a32_for(Aarch32Isa::V4, 0xE081_0002).is_ok());
    for rejected in [
        bx_r3, blx_r3, blx_imm, clz_r0_r1, pld_r1, ldrd_r2, smulbb, smulwt, smlalbt,
    ] {
        assert!(
            matches!(
                lift_a32_for(Aarch32Isa::V4, rejected),
                Err(LiftError::Unsupported { .. })
            ),
            "ARMv4 must reject {rejected:#010x}"
        );
    }

    // 2. ARMv4T (`ARM7TDMI`): admits BX; rejects BLX, CLZ, PLD, LDRD, SMUL*.
    assert!(lift_a32_for(Aarch32Isa::V4T, bx_r3).is_ok());
    for rejected in [
        blx_r3, blx_imm, clz_r0_r1, pld_r1, ldrd_r2, smulbb, smulwt, smlalbt,
    ] {
        assert!(
            matches!(
                lift_a32_for(Aarch32Isa::V4T, rejected),
                Err(LiftError::Unsupported { .. })
            ),
            "ARMv4T must reject {rejected:#010x}"
        );
    }

    // 3. ARMv5T (`ARM922T`): admits BX, BLX, CLZ; rejects PLD, LDRD, SMUL*.
    for admitted in [bx_r3, blx_r3, blx_imm, clz_r0_r1] {
        assert!(
            lift_a32_for(Aarch32Isa::V5T, admitted).is_ok(),
            "ARMv5T must admit {admitted:#010x}"
        );
    }
    for rejected in [pld_r1, ldrd_r2, smulbb, smulwt, smlalbt] {
        assert!(
            matches!(
                lift_a32_for(Aarch32Isa::V5T, rejected),
                Err(LiftError::Unsupported { .. })
            ),
            "ARMv5T must reject {rejected:#010x}"
        );
    }

    // 4. ARMv5TE / ARMv5TEJ / XScale / iwMMXt2: admits BX, BLX, CLZ, PLD, LDRD, SMULxy/SMULWy/SMLALxy;
    //    rejects CPSR.Q ops, BXJ, SWP, MCR/MRC, and all ARMv6/v6T2/v7 additions!
    for isa in [
        Aarch32Isa::V5TE,
        Aarch32Isa::V5TEJ,
        Aarch32Isa::Xscale,
        Aarch32Isa::Iwmmxt2,
    ] {
        for admitted in [
            bx_r3, blx_r3, blx_imm, clz_r0_r1, pld_r1, ldrd_r2, smulbb, smulwt, smlalbt,
        ] {
            assert!(
                lift_a32_for(isa, admitted).is_ok(),
                "{isa:?} must admit {admitted:#010x}"
            );
        }
        for rejected in [
            smlabb, smlawb, qadd, bxj_r3, swp_r0, mrc_midr, movw, movt, rev, ubfx, udiv,
        ] {
            assert!(
                matches!(
                    lift_a32_for(isa, rejected),
                    Err(LiftError::Unsupported { .. })
                ),
                "{isa:?} must reject {rejected:#010x}"
            );
        }
    }

    // 5. ARMv6 admits REV, rejects MOVW/MOVT/UBFX/UDIV; ARMv6T2 admits MOVW/UBFX, rejects UDIV.
    assert!(lift_a32_for(Aarch32Isa::V6, rev).is_ok());
    for rejected in [movw, movt, ubfx, udiv] {
        assert!(matches!(
            lift_a32_for(Aarch32Isa::V6, rejected),
            Err(LiftError::Unsupported { .. })
        ));
    }
    assert!(lift_a32_for(Aarch32Isa::V6T2, movw).is_ok());
    assert!(lift_a32_for(Aarch32Isa::V6T2, ubfx).is_ok());
    assert!(matches!(
        lift_a32_for(Aarch32Isa::V6T2, udiv),
        Err(LiftError::Unsupported { .. })
    ));
}

#[test]
fn version_gated_thumb_lifter_handles_split_bl_blx_and_rejects_post_v5() {
    let add_r0_1 = 0x3001u16.to_le_bytes(); // adds r0, #1
    let bl_prefix = 0xF7FFu16.to_le_bytes(); // T16_BL_PREFIX (-4096)
    let bl_suffix = 0xFFE0u16.to_le_bytes(); // T16_BL_SUFFIX
    let blx_suffix = 0xEFE0u16.to_le_bytes(); // T16_BLX_SUFFIX (even, ARMv5T+)
    let blx_odd = 0xEFE1u16.to_le_bytes(); // UNDEFINED odd BLX suffix
    let blx_r3 = 0x4798u16.to_le_bytes(); // blx r3 (ARMv5T+)
    let sxth = 0xB200u16.to_le_bytes(); // sxth r0, r0 (ARMv6+)
    let rev = 0xBA00u16.to_le_bytes(); // rev r0, r0 (ARMv6+)
    let cbz = 0xB108u16.to_le_bytes(); // cbz r0, +6 (ARMv6T2+)
    let it_eq = 0xBF08u16.to_le_bytes(); // it eq (ARMv6T2+)
    let nop_bf00 = 0xBF00u16.to_le_bytes(); // Thumb-2 NOP hint (UNDEFINED on Thumb-1!)

    // 1. ARMv4 rejects ALL Thumb instructions outright.
    assert!(matches!(
        lift_thumb_for(Aarch32Isa::V4, &add_r0_1),
        Err(LiftError::Unsupported { .. })
    ));

    // 2. ARMv4T admits 2-byte `T16_BL_PREFIX` (even at a 2-byte slice boundary!) and `T16_BL_SUFFIX`,
    //    but rejects `BLX r3`, `T16_BLX_SUFFIX`, `SXTH`, `REV`, `CBZ`, `IT`, `0xBF00`.
    let p4 = lift_thumb_for(Aarch32Isa::V4T, &bl_prefix).expect("V4T BL prefix");
    assert_eq!(p4.bytes_consumed, 2);
    assert!(matches!(p4.control_flow, ControlFlow::Fallthrough));
    let s4 = lift_thumb_for(Aarch32Isa::V4T, &bl_suffix).expect("V4T BL suffix");
    assert_eq!(s4.bytes_consumed, 2);
    assert!(matches!(
        s4.control_flow,
        ControlFlow::Call {
            target: CallTarget::IndirectInterworking(_)
        }
    ));

    for rejected in [
        &blx_r3[..],
        &blx_suffix[..],
        &sxth[..],
        &rev[..],
        &cbz[..],
        &it_eq[..],
        &nop_bf00[..],
    ] {
        assert!(
            matches!(
                lift_thumb_for(Aarch32Isa::V4T, rejected),
                Err(LiftError::Unsupported { .. })
            ),
            "ARMv4T Thumb must reject {rejected:02x?}"
        );
    }

    // 3. ARMv5TEJ admits `BLX r3` and even `T16_BLX_SUFFIX`, rejects odd `0xEFE1` and ARMv6+/Thumb-2.
    let sx5 = lift_thumb_for(Aarch32Isa::V5TEJ, &blx_suffix).expect("V5TEJ BLX suffix");
    assert_eq!(sx5.bytes_consumed, 2);
    assert!(lift_thumb_for(Aarch32Isa::V5TEJ, &blx_r3).is_ok());
    assert!(lift_thumb_for(Aarch32Isa::V5TEJ, &blx_odd).is_err());
    for rejected in [&sxth[..], &rev[..], &cbz[..], &it_eq[..], &nop_bf00[..]] {
        assert!(matches!(
            lift_thumb_for(Aarch32Isa::V5TEJ, rejected),
            Err(LiftError::Unsupported { .. })
        ));
    }
}

#[test]
fn armv5te_hmul_and_thumb1_split_bl_match_direct_executor_across_o0_o1_o2() {
    // 1. ARMv5TE non-Q DSP multiplies (`SMULBB`, `SMULBT`, `SMULTB`, `SMULTT`,
    //    `SMULWB`, `SMULWT`, `SMLALBB`, `SMLALTT`) with adversarial signed boundaries
    //    including `(-32768) * (-32768) = +0x4000_0000` and 64-bit accumulator carry,
    //    verifying `CPSR.NZCV` preservation at O0, O1, and O2!
    let program: [u32; 8] = [
        0xE160_0281, // smulbb  r0, r1, r2
        0xE163_02A1, // smultb  r3, r1, r2
        0xE164_02C1, // smulbt  r4, r1, r2
        0xE165_02E1, // smultt  r5, r1, r2
        0xE126_02A1, // smulwb  r6, r1, r2
        0xE127_02E1, // smulwt  r7, r1, r2
        0xE149_8281, // smlalbb r8, r9, r1, r2 (RdLo=r8, RdHi=r9)
        0xE14B_A2E1, // smlaltt r10, r11, r1, r2 (RdLo=r10, RdHi=r11)
    ];

    for (r1, r2, acc_lo, acc_hi, cpsr_nzcv) in [
        (
            0x8000_8000u32,
            0x8000_8000u32,
            0xFFFF_FFF0u32,
            0x0000_0001u32,
            0xA000_0000u32,
        ),
        (
            0x7FFF_8001u32,
            0xFFFE_7FFFu32,
            0x0000_0010u32,
            0xFFFF_FFFFu32,
            0x5000_0000u32,
        ),
        (
            0xFEDC_BA98u32,
            0x7654_3210u32,
            0xDEAD_BEEFu32,
            0x0123_4567u32,
            0xF000_0000u32,
        ),
    ] {
        // Direct Executor oracle:
        let mut cpu = Armv7Cpu::new();
        cpu.configure_isa(Aarch32Isa::V5TEJ);
        cpu.regs[1] = r1;
        cpu.regs[2] = r2;
        cpu.regs[8] = acc_lo;
        cpu.regs[9] = acc_hi;
        cpu.regs[10] = acc_lo;
        cpu.regs[11] = acc_hi;
        cpu.regs[15] = 0x1000;
        cpu.cpsr = Psr::from_u32(cpsr_nzcv | 0x10);
        let mut mem = ArmFlatMemory::new(0x4000, 0);
        let dec = Decoder::new(ExecutionState::Aarch32);
        {
            let mut exec = Executor::new(&mut cpu, &mut mem);
            for &raw in &program {
                let insn = dec
                    .decode_for_isa(&raw.to_le_bytes(), Aarch32Isa::V5TEJ)
                    .unwrap();
                assert!(matches!(exec.execute(&insn), ExecResult::Continue));
            }
        }

        // Lift once and execute through SmirInterpreter at O0, O1, and O2:
        let mut lifter = Aarch32Lifter::with_isa(Aarch32Isa::V5TEJ);
        let mut lctx = LiftContext::new(SourceArch::Aarch32);
        let mut builder = FunctionBuilder::new(FunctionId(0), 0x1000);
        for (idx, &raw) in program.iter().enumerate() {
            let pc = 0x1000 + (idx as u64) * 4;
            let lifted = lifter.lift_insn(pc, &raw.to_le_bytes(), &mut lctx).unwrap();
            for op in lifted.ops {
                builder.push_op(pc, op.kind);
            }
        }
        builder.set_terminator(Terminator::Return { values: Vec::new() });
        let base_fn = builder.finish();

        for level in [OptLevel::O0, OptLevel::O1, OptLevel::O2] {
            let mut func = base_fn.clone();
            optimize_function(&mut func, level);

            let mut sctx = SmirContext::new_aarch64();
            if let ArchRegState::Aarch64(a64) = &mut sctx.arch_regs {
                a64.x[1] = u64::from(r1);
                a64.x[2] = u64::from(r2);
                a64.x[8] = u64::from(acc_lo);
                a64.x[9] = u64::from(acc_hi);
                a64.x[10] = u64::from(acc_lo);
                a64.x[11] = u64::from(acc_hi);
                a64.nzcv = cpsr_nzcv;
            }
            let mut smem = SmirFlatMemory::new(0x4000);
            let mut interp = SmirInterpreter::new();
            assert!(matches!(
                interp.execute_block(&mut sctx, &mut smem, &func.blocks[0]),
                BlockResult::Exit(_)
            ));

            let ArchRegState::Aarch64(out) = &sctx.arch_regs else {
                unreachable!()
            };
            for r in [0usize, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11] {
                assert_eq!(
                    out.x[r] as u32, cpu.regs[r],
                    "r{r} mismatch at {level:?} for r1={r1:#x}, r2={r2:#x}"
                );
            }
            assert_eq!(
                out.nzcv & 0xF000_0000,
                cpu.cpsr.to_u32() & 0xF000_0000,
                "NZCV must remain preserved at {level:?}"
            );
        }
    }

    // 2. Thumb-1 split `T16_BL_PREFIX` (`0x2002`, misaligned wrt 4!) + `T16_BL_SUFFIX` / `T16_BLX_SUFFIX`
    //    parity between Direct `Executor` and `SmirInterpreter` across O0, O1, O2:
    for (isa, suffix_hw, is_blx) in [Aarch32Isa::V5TEJ, Aarch32Isa::V6, Aarch32Isa::V6K]
        .into_iter()
        .flat_map(|isa| [(isa, 0xF822u16, false), (isa, 0xE822u16, true)])
    {
        let prefix_hw: u16 = 0xF001; // +0x1000
        let pc_prefix: u32 = 0x2002;
        let pc_suffix: u32 = 0x2004;

        // Direct Executor:
        let mut cpu = Armv7Cpu::new();
        cpu.configure_isa(isa);
        cpu.cpsr.t = true;
        cpu.regs[15] = pc_prefix;
        let mut mem = ArmFlatMemory::new(0x8000, 0);
        let dec = Decoder::new(ExecutionState::Thumb);
        let target_direct = {
            let mut exec = Executor::new(&mut cpu, &mut mem);
            let i1 = dec.decode_for_isa(&prefix_hw.to_le_bytes(), isa).unwrap();
            assert!(matches!(exec.execute(&i1), ExecResult::Continue));
            exec.cpu.regs[15] = pc_suffix;
            let i2 = dec.decode_for_isa(&suffix_hw.to_le_bytes(), isa).unwrap();
            match exec.execute(&i2) {
                ExecResult::Branch(t) => t,
                other => panic!("expected Branch, got {other:?}"),
            }
        };
        assert_eq!(cpu.cpsr.t, !is_blx);
        assert_eq!(target_direct, if is_blx { 0x3048 } else { 0x304a });
        assert_eq!(cpu.regs[14], 0x2007);

        // Lift prefix + suffix into one SMIR block with TailCall and execute at O0, O1, O2:
        let mut lifter = ThumbLifter::with_isa(isa);
        let mut lctx = LiftContext::new(SourceArch::Thumb);
        let r1 = lifter
            .lift_insn(u64::from(pc_prefix), &prefix_hw.to_le_bytes(), &mut lctx)
            .unwrap();
        let r2 = lifter
            .lift_insn(u64::from(pc_suffix), &suffix_hw.to_le_bytes(), &mut lctx)
            .unwrap();
        let ControlFlow::Call { target } = r2.control_flow else {
            panic!("expected Call target");
        };

        let mut builder = FunctionBuilder::new(FunctionId(0), u64::from(pc_prefix));
        for op in r1.ops {
            builder.push_op(u64::from(pc_prefix), op.kind);
        }
        for op in r2.ops {
            builder.push_op(u64::from(pc_suffix), op.kind);
        }
        builder.set_terminator(Terminator::TailCall {
            target,
            args: Vec::new(),
        });
        let base_fn = builder.finish();

        for level in [OptLevel::O0, OptLevel::O1, OptLevel::O2] {
            let mut func = base_fn.clone();
            optimize_function(&mut func, level);

            let mut sctx = SmirContext::new_aarch64();
            let mut smem = SmirFlatMemory::new(0x8000);
            let mut interp = SmirInterpreter::new();
            let res = interp.execute_block(&mut sctx, &mut smem, &func.blocks[0]);
            let BlockResult::Continue(smir_target) = res else {
                panic!("expected Continue(target), got {res:?}");
            };
            let ArchRegState::Aarch64(out) = &sctx.arch_regs else {
                unreachable!()
            };
            assert_eq!(
                smir_target as u32, target_direct,
                "target mismatch at {level:?}"
            );
            assert_eq!(out.x[14] as u32, cpu.regs[14], "LR mismatch at {level:?}");
        }
    }
}
