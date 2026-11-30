//! Native x86-64 execution & encoding tests for Track 2B Tier-1 SIMD lowering:
//! `VMin`, `VFma`, `VUnary` (`Abs`, `Neg`, `FSqrt`, `FRecipEstimate`, `FRsqrtEstimate`,
//! `FAbs`, `FNeg`), and `VShift` (`Lsl`, `Lsr`, `Asr` across `I16`/`I32`/`I64`).

use super::*;
use crate::smir::ir::types::{
    ArchReg, FunctionId, ShiftOp, SrcOperand, VReg, VecElementType, VecUnaryOp, X86Reg,
};
use crate::smir::ir::{FunctionBuilder, Terminator};

fn xmm(n: u8) -> VReg {
    VReg::Arch(ArchReg::X86(X86Reg::Xmm(n)))
}

fn ymm(n: u8) -> VReg {
    VReg::Arch(ArchReg::X86(X86Reg::Ymm(n)))
}

fn zmm(n: u8) -> VReg {
    VReg::Arch(ArchReg::X86(X86Reg::Zmm(n)))
}

#[test]
fn evex_only_vector_ops_emit_llvm_mc_verified_bytes() {
    // VPMINSQ zmm1, zmm2, zmm3: 62 F2 ED 48 39 CB
    let code = lower_single_op(OpKind::VMin {
        dst: zmm(1),
        src1: zmm(2),
        src2: zmm(3),
        elem: VecElementType::I64,
        lanes: 8,
        signed: true,
    });
    assert!(
        code.windows(6)
            .any(|w| w == [0x62, 0xF2, 0xED, 0x48, 0x39, 0xCB]),
        "missing VPMINSQ encoding in {code:02X?}"
    );

    // VPMINUQ zmm1, zmm2, zmm3: 62 F2 ED 48 3B CB
    let code = lower_single_op(OpKind::VMin {
        dst: zmm(1),
        src1: zmm(2),
        src2: zmm(3),
        elem: VecElementType::I64,
        lanes: 8,
        signed: false,
    });
    assert!(
        code.windows(6)
            .any(|w| w == [0x62, 0xF2, 0xED, 0x48, 0x3B, 0xCB]),
        "missing VPMINUQ encoding in {code:02X?}"
    );

    // VPABSQ zmm1, zmm2: 62 F2 FD 48 1F CA
    let code = lower_single_op(OpKind::VUnary {
        dst: zmm(1),
        src: zmm(2),
        elem: VecElementType::I64,
        lanes: 8,
        op: VecUnaryOp::Abs,
    });
    assert!(
        code.windows(6)
            .any(|w| w == [0x62, 0xF2, 0xFD, 0x48, 0x1F, 0xCA]),
        "missing VPABSQ encoding in {code:02X?}"
    );

    // VPSRAQ zmm1, zmm2, 5: 62 F1 F5 48 72 E2 05
    let code = lower_single_op(OpKind::VShift {
        dst: zmm(1),
        src: zmm(2),
        amount: SrcOperand::Imm(5),
        shift: ShiftOp::Asr,
        elem: VecElementType::I64,
        lanes: 8,
    });
    assert!(
        code.windows(7)
            .any(|w| w == [0x62, 0xF1, 0xF5, 0x48, 0x72, 0xE2, 0x05]),
        "missing VPSRAQ encoding in {code:02X?}"
    );

    // VFMADD231PD zmm1, zmm2, zmm3: 62 F2 ED 48 B8 CB
    let code = lower_single_op(OpKind::VFma {
        dst: zmm(1),
        src1: zmm(2),
        src2: zmm(3),
        acc: zmm(1),
        elem: VecElementType::F64,
        lanes: 8,
        negate_product: false,
        negate_acc: false,
    });
    assert!(
        code.windows(6)
            .any(|w| w == [0x62, 0xF2, 0xED, 0x48, 0xB8, 0xCB]),
        "missing VFMADD231PD encoding in {code:02X?}"
    );
}

#[cfg(all(feature = "smir-jit", target_arch = "x86_64"))]
mod native_exec {
    use super::*;
    use crate::smir::interpret::SmirInterpreter;
    use crate::smir::ir::context::{ArchRegState, SmirContext};
    use crate::smir::ir::memory::FlatMemory;
    use crate::smir::lower::runtime::{ExecMem, GuestRegs, X86_VECTOR_STATE_YMM16};

    fn run_vec_op_and_compare(
        kind: OpKind,
        init_vecs: &[(usize, [u64; 4])],
        dst_idx: usize,
        check_words: usize,
    ) -> GuestRegs {
        let mut b = FunctionBuilder::new(FunctionId(0), 0x1000);
        b.push_op(0x1000, kind);
        b.set_terminator(Terminator::Return { values: Vec::new() });
        let func = b.finish();

        // 1. Run canonical SMIR interpreter
        let mut ctx = SmirContext::new_x86_64();
        let mut mem = FlatMemory::new(64);
        if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
            for &(idx, words) in init_vecs {
                x86.xmm[idx][0..4].copy_from_slice(&words);
            }
        }
        SmirInterpreter::new()
            .execute_op(&mut ctx, &mut mem, &func.blocks[0].ops[0])
            .expect("interpreter execute_op");
        assert!(
            ctx.exit_reason.is_none(),
            "interpreter unexpectedly exited: {:?}",
            ctx.exit_reason
        );
        let expected = match &ctx.arch_regs {
            ArchRegState::X86_64(x86) => [
                x86.xmm[dst_idx][0],
                x86.xmm[dst_idx][1],
                x86.xmm[dst_idx][2],
                x86.xmm[dst_idx][3],
            ],
            _ => unreachable!(),
        };

        // 2. Lower & execute natively on x86-64
        let mut lowerer = X86_64Lowerer::new();
        let res = lowerer.lower_function(&func).expect("lower vector op");
        assert!(res.relocations.is_empty());
        let code = lowerer.finalize().expect("finalize");
        let exec = ExecMem::new(&code).expect("alloc exec");

        let mut regs = GuestRegs::default();
        regs.rflags = 0x246; // sentinel ZF|PF|IF-bit pattern to verify RFLAGS preservation
        regs.vector_active = X86_VECTOR_STATE_YMM16;
        for &(idx, words) in init_vecs {
            regs.zmm[idx][0..4].copy_from_slice(&words);
        }
        // Populate an unrelated sentinel vector register (xmm7) to prove no scratch clobber.
        regs.zmm[7][0..4].copy_from_slice(&[
            0xDEAD_BEEF_CAFE_BABE,
            0x1122_3344_5566_7788,
            0x99AA_BBCC_DDEE_FF00,
            0x0123_4567_89AB_CDEF,
        ]);

        // SAFETY: `exec` holds freshly lowered self-contained x86-64 machine code
        // whose entry offset is `res.entry_offset` and operates exclusively on `regs`.
        unsafe {
            exec.run(res.entry_offset, &mut regs);
        }

        assert_eq!(
            regs.rflags & 0xCD5,
            0x246 & 0xCD5,
            "RFLAGS must be preserved"
        );
        assert_eq!(
            &regs.zmm[7][0..4],
            &[
                0xDEAD_BEEF_CAFE_BABE,
                0x1122_3344_5566_7788,
                0x99AA_BBCC_DDEE_FF00,
                0x0123_4567_89AB_CDEF,
            ],
            "unrelated vector register clobbered"
        );
        // Compare active destination words (2 words = 128-bit, 4 words = 256-bit).
        assert_eq!(
            &regs.zmm[dst_idx][..check_words],
            &expected[..check_words],
            "JIT vs interpreter mismatch"
        );
        regs
    }

    fn f32x8(vals: [f32; 8]) -> [u64; 4] {
        let mut out = [0u64; 4];
        for i in 0..4 {
            let lo = u64::from(vals[i * 2].to_bits());
            let hi = u64::from(vals[i * 2 + 1].to_bits());
            out[i] = lo | (hi << 32);
        }
        out
    }

    fn f64x4(vals: [f64; 4]) -> [u64; 4] {
        [
            vals[0].to_bits(),
            vals[1].to_bits(),
            vals[2].to_bits(),
            vals[3].to_bits(),
        ]
    }

    #[test]
    fn native_vmin_matches_interpreter_for_int_and_fp_widths_and_aliases() {
        let a_int = [
            0x7F80_01FE_8000_0001u64,
            0xFFFF_0000_7FFF_8000u64,
            0x1234_5678_9ABC_DEF0u64,
            0x8000_0000_7FFF_FFFFu64,
        ];
        let b_int = [
            0x807F_FE01_0001_8000u64,
            0x0001_FFFF_8000_7FFFu64,
            0xFEDC_BA98_7654_3210u64,
            0x7FFF_FFFF_8000_0000u64,
        ];

        for &(elem, lanes128, lanes256) in &[
            (VecElementType::I8, 16u8, 32u8),
            (VecElementType::I16, 8u8, 16u8),
            (VecElementType::I32, 4u8, 8u8),
        ] {
            for signed in [true, false] {
                // V128 distinct dst
                run_vec_op_and_compare(
                    OpKind::VMin {
                        dst: xmm(0),
                        src1: xmm(1),
                        src2: xmm(2),
                        elem,
                        lanes: lanes128,
                        signed,
                    },
                    &[(1, a_int), (2, b_int)],
                    0,
                    2,
                );
                // V128 aliased dst == src2
                run_vec_op_and_compare(
                    OpKind::VMin {
                        dst: xmm(2),
                        src1: xmm(1),
                        src2: xmm(2),
                        elem,
                        lanes: lanes128,
                        signed,
                    },
                    &[(1, a_int), (2, b_int)],
                    2,
                    2,
                );
                // V256
                run_vec_op_and_compare(
                    OpKind::VMin {
                        dst: ymm(0),
                        src1: ymm(1),
                        src2: ymm(2),
                        elem,
                        lanes: lanes256,
                        signed,
                    },
                    &[(1, a_int), (2, b_int)],
                    0,
                    4,
                );
            }
        }

        // F32 & F64 V128 and V256 (including dst == src2 alias)
        let fa = f32x8([-10.5, 3.25, 0.5, -0.25, 100.0, -200.0, 1.0, 2.0]);
        let fb = f32x8([2.0, -4.5, 0.25, 0.25, -50.0, -300.0, 1.5, -2.0]);
        run_vec_op_and_compare(
            OpKind::VMin {
                dst: xmm(2),
                src1: xmm(1),
                src2: xmm(2),
                elem: VecElementType::F32,
                lanes: 4,
                signed: true,
            },
            &[(1, fa), (2, fb)],
            2,
            2,
        );
        run_vec_op_and_compare(
            OpKind::VMin {
                dst: ymm(0),
                src1: ymm(1),
                src2: ymm(2),
                elem: VecElementType::F32,
                lanes: 8,
                signed: true,
            },
            &[(1, fa), (2, fb)],
            0,
            4,
        );

        let da = f64x4([-1.5, 4.25, 1e100, -1e-100]);
        let db = f64x4([2.5, -8.5, 1e50, -1e-50]);
        run_vec_op_and_compare(
            OpKind::VMin {
                dst: ymm(0),
                src1: ymm(1),
                src2: ymm(2),
                elem: VecElementType::F64,
                lanes: 4,
                signed: true,
            },
            &[(1, da), (2, db)],
            0,
            4,
        );
    }

    #[test]
    fn native_vfma_matches_interpreter_across_all_signs_and_aliases() {
        // Choose inputs where fused multiply-add differs from unfused mul+add:
        // (1.0 + 2^-23) * (1.0 - 2^-23) - 1.0 = -2^-46 (exact with FMA, 0.0 if rounded twice).
        let a32 = f32x8([
            1.0 + f32::EPSILON,
            -2.5,
            3.25,
            0.5,
            7.0,
            -0.125,
            1.0 + f32::EPSILON,
            4.5,
        ]);
        let b32 = f32x8([
            1.0 - f32::EPSILON,
            4.0,
            -1.5,
            6.0,
            -0.5,
            8.0,
            1.0 - f32::EPSILON,
            -2.0,
        ]);
        let c32 = f32x8([1.0, 0.75, -2.25, 1.25, 3.5, -1.0, -1.0, 0.5]);

        for negate_product in [false, true] {
            for negate_acc in [false, true] {
                // Test all 4 aliasing shapes: dst==acc, dst==src1, dst==src2, all distinct
                for (dst_idx, src1_idx, src2_idx, acc_idx) in [
                    (3usize, 1usize, 2usize, 3usize), // dst == acc (231)
                    (1, 1, 2, 3),                     // dst == src1 (213)
                    (2, 1, 2, 3),                     // dst == src2 (213)
                    (0, 1, 2, 3),                     // all distinct (mov + 231)
                ] {
                    run_vec_op_and_compare(
                        OpKind::VFma {
                            dst: ymm(dst_idx as u8),
                            src1: ymm(src1_idx as u8),
                            src2: ymm(src2_idx as u8),
                            acc: ymm(acc_idx as u8),
                            elem: VecElementType::F32,
                            lanes: 8,
                            negate_product,
                            negate_acc,
                        },
                        &[(1, a32), (2, b32), (3, c32)],
                        dst_idx,
                        4,
                    );
                }
            }
        }

        // F64 V256 fused rounding check
        let a64 = f64x4([1.0 + f64::EPSILON, -3.5, 2.25, -0.5]);
        let b64 = f64x4([1.0 - f64::EPSILON, 2.0, -4.0, 6.0]);
        let c64 = f64x4([1.0, 0.25, -1.5, 2.5]);
        for (negate_product, negate_acc) in
            [(false, false), (false, true), (true, false), (true, true)]
        {
            run_vec_op_and_compare(
                OpKind::VFma {
                    dst: ymm(0),
                    src1: ymm(1),
                    src2: ymm(2),
                    acc: ymm(3),
                    elem: VecElementType::F64,
                    lanes: 4,
                    negate_product,
                    negate_acc,
                },
                &[(1, a64), (2, b64), (3, c64)],
                0,
                4,
            );
        }
    }

    #[test]
    fn native_vunary_abs_neg_fsqrt_fabs_fneg_and_estimates_preserve_flags_and_regs() {
        // Unhinted Abs (I8/I16/I32) and Neg (I8/I16/I32/I64), both distinct & in-place (dst==src).
        let int_src = [
            0x807F_FF01_8000_0001u64,
            0x8000_0000_FFFF_FFFFu64,
            0x0000_0000_8000_0000u64,
            0xFFFF_FFFE_0000_0005u64,
        ];
        for &(elem, lanes128, lanes256) in &[
            (VecElementType::I8, 16u8, 32u8),
            (VecElementType::I16, 8u8, 16u8),
            (VecElementType::I32, 4u8, 8u8),
        ] {
            for op in [VecUnaryOp::Abs, VecUnaryOp::Neg] {
                // V128 distinct & aliased
                run_vec_op_and_compare(
                    OpKind::VUnary {
                        dst: xmm(0),
                        src: xmm(1),
                        elem,
                        lanes: lanes128,
                        op,
                    },
                    &[(1, int_src)],
                    0,
                    2,
                );
                run_vec_op_and_compare(
                    OpKind::VUnary {
                        dst: xmm(1),
                        src: xmm(1),
                        elem,
                        lanes: lanes128,
                        op,
                    },
                    &[(1, int_src)],
                    1,
                    2,
                );
                // V256 aliased (exercises scratch push/pop on YMM for Neg!)
                run_vec_op_and_compare(
                    OpKind::VUnary {
                        dst: ymm(1),
                        src: ymm(1),
                        elem,
                        lanes: lanes256,
                        op,
                    },
                    &[(1, int_src)],
                    1,
                    4,
                );
            }
        }
        // I64 Neg V128 & V256 aliased
        run_vec_op_and_compare(
            OpKind::VUnary {
                dst: xmm(1),
                src: xmm(1),
                elem: VecElementType::I64,
                lanes: 2,
                op: VecUnaryOp::Neg,
            },
            &[(1, int_src)],
            1,
            2,
        );
        run_vec_op_and_compare(
            OpKind::VUnary {
                dst: ymm(1),
                src: ymm(1),
                elem: VecElementType::I64,
                lanes: 4,
                op: VecUnaryOp::Neg,
            },
            &[(1, int_src)],
            1,
            4,
        );

        // FSqrt, FAbs, FNeg on F32 and F64 (V128 & V256, distinct & aliased)
        let f32_pos = f32x8([0.0, 1.0, 4.0, 9.0, 16.0, 2.25, 100.0, 0.25]);
        let f32_mix = f32x8([
            -0.0,
            0.0,
            -3.5,
            7.25,
            f32::NEG_INFINITY,
            f32::INFINITY,
            f32::from_bits(0xFFC0_0001),
            -0.125,
        ]);
        let f64_pos = f64x4([0.0, 2.25, 64.0, 0.0625]);
        let f64_mix = f64x4([-0.0, 0.0, -42.5, f64::NEG_INFINITY]);

        run_vec_op_and_compare(
            OpKind::VUnary {
                dst: xmm(0),
                src: xmm(1),
                elem: VecElementType::F32,
                lanes: 4,
                op: VecUnaryOp::FSqrt,
            },
            &[(1, f32_pos)],
            0,
            2,
        );
        run_vec_op_and_compare(
            OpKind::VUnary {
                dst: ymm(0),
                src: ymm(1),
                elem: VecElementType::F32,
                lanes: 8,
                op: VecUnaryOp::FSqrt,
            },
            &[(1, f32_pos)],
            0,
            4,
        );
        run_vec_op_and_compare(
            OpKind::VUnary {
                dst: ymm(0),
                src: ymm(1),
                elem: VecElementType::F64,
                lanes: 4,
                op: VecUnaryOp::FSqrt,
            },
            &[(1, f64_pos)],
            0,
            4,
        );

        for op in [VecUnaryOp::FAbs, VecUnaryOp::FNeg] {
            for (dst_r, src_r) in [(0usize, 1usize), (1, 1), (0, 0)] {
                run_vec_op_and_compare(
                    OpKind::VUnary {
                        dst: xmm(dst_r as u8),
                        src: xmm(src_r as u8),
                        elem: VecElementType::F32,
                        lanes: 4,
                        op,
                    },
                    &[(src_r, f32_mix)],
                    dst_r,
                    2,
                );
                run_vec_op_and_compare(
                    OpKind::VUnary {
                        dst: ymm(dst_r as u8),
                        src: ymm(src_r as u8),
                        elem: VecElementType::F32,
                        lanes: 8,
                        op,
                    },
                    &[(src_r, f32_mix)],
                    dst_r,
                    4,
                );
                run_vec_op_and_compare(
                    OpKind::VUnary {
                        dst: xmm(dst_r as u8),
                        src: xmm(src_r as u8),
                        elem: VecElementType::F64,
                        lanes: 2,
                        op,
                    },
                    &[(src_r, f64_mix)],
                    dst_r,
                    2,
                );
                run_vec_op_and_compare(
                    OpKind::VUnary {
                        dst: ymm(dst_r as u8),
                        src: ymm(src_r as u8),
                        elem: VecElementType::F64,
                        lanes: 4,
                        op,
                    },
                    &[(src_r, f64_mix)],
                    dst_r,
                    4,
                );
            }
        }

        // FRecipEstimate & FRsqrtEstimate (within Intel SDM 1.5 * 2^-12 relative error bound)
        let est_in = [1.0f32, 2.0, 4.0, 9.0, 0.25, 16.0, 3.0, 7.0];
        for op in [VecUnaryOp::FRecipEstimate, VecUnaryOp::FRsqrtEstimate] {
            let mut b = FunctionBuilder::new(FunctionId(0), 0x1000);
            b.push_op(
                0x1000,
                OpKind::VUnary {
                    dst: ymm(0),
                    src: ymm(1),
                    elem: VecElementType::F32,
                    lanes: 8,
                    op,
                },
            );
            b.set_terminator(Terminator::Return { values: Vec::new() });
            let func = b.finish();
            let mut lowerer = X86_64Lowerer::new();
            let res = lowerer.lower_function(&func).expect("lower estimate");
            let code = lowerer.finalize().expect("finalize");
            let exec = ExecMem::new(&code).expect("alloc exec");

            let mut regs = GuestRegs::default();
            regs.rflags = 0x2;
            regs.vector_active = X86_VECTOR_STATE_YMM16;
            regs.zmm[1][0..4].copy_from_slice(&f32x8(est_in));
            // SAFETY: `exec` contains lowered machine code targeting `regs`.
            unsafe {
                exec.run(res.entry_offset, &mut regs);
            }
            let max_rel_err = 1.5f64 * 2.0f64.powi(-12);
            for (lane, &x) in est_in.iter().enumerate() {
                let word = regs.zmm[0][lane / 2];
                let got = f32::from_bits(((word >> ((lane % 2) * 32)) & 0xFFFF_FFFF) as u32) as f64;
                let exact = if op == VecUnaryOp::FRecipEstimate {
                    1.0 / f64::from(x)
                } else {
                    1.0 / f64::from(x).sqrt()
                };
                let rel_err = (got - exact).abs() / exact.abs();
                assert!(
                    rel_err <= max_rel_err,
                    "{op:?} lane {lane} x={x}: got={got} exact={exact} rel_err={rel_err}"
                );
            }
        }
    }

    #[test]
    fn native_vshift_matches_interpreter_across_i16_i32_i64_and_modulo_amounts() {
        let src = [
            0x8001_7FFF_F00D_1234u64,
            0xDEAD_BEEF_CAFE_BABEu64,
            0x8000_0001_7FFF_FFFEu64,
            0xF123_4567_89AB_CDEFu64,
        ];

        for &(elem, lanes128, lanes256, shifts) in &[
            (
                VecElementType::I16,
                8u8,
                16u8,
                &[ShiftOp::Lsl, ShiftOp::Lsr, ShiftOp::Asr][..],
            ),
            (
                VecElementType::I32,
                4u8,
                8u8,
                &[ShiftOp::Lsl, ShiftOp::Lsr, ShiftOp::Asr][..],
            ),
            (
                VecElementType::I64,
                2u8,
                4u8,
                &[ShiftOp::Lsl, ShiftOp::Lsr][..],
            ),
        ] {
            for &shift in shifts {
                for &amt in &[0i64, 1, 5, 15, 37] {
                    run_vec_op_and_compare(
                        OpKind::VShift {
                            dst: xmm(0),
                            src: xmm(1),
                            amount: SrcOperand::Imm(amt),
                            shift,
                            elem,
                            lanes: lanes128,
                        },
                        &[(1, src)],
                        0,
                        2,
                    );
                    run_vec_op_and_compare(
                        OpKind::VShift {
                            dst: ymm(1),
                            src: ymm(1),
                            amount: SrcOperand::Imm(amt),
                            shift,
                            elem,
                            lanes: lanes256,
                        },
                        &[(1, src)],
                        1,
                        4,
                    );
                }
            }
        }
    }
}
