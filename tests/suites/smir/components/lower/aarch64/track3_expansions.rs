//! Regression and coverage tests for Track 3 AArch64 host lowering & runtime fixes.

use super::*;
use crate::smir::ir::types::{FunctionId, LocalId, VirtualId};
use crate::smir::ir::{FunctionBuilder, LocalSlot, PhiNode};

fn run_aarch64_code_with_mem16(
    code: &[u8],
    regs: &[(u8, u64)],
    nzcv: u8,
    mem_addr: u64,
    init_lo: u64,
    init_hi: u64,
) -> ([u64; 31], u8, u64, u64) {
    let mut image = vec![0u8; 0x10000];
    image[..code.len()].copy_from_slice(code);
    image[code.len()..code.len() + 4].copy_from_slice(&0xd420_0000u32.to_le_bytes());
    let off = mem_addr as usize;
    image[off..off + 8].copy_from_slice(&init_lo.to_le_bytes());
    image[off + 8..off + 16].copy_from_slice(&init_hi.to_le_bytes());

    let memory = FlatMemory::with_data(0, image);
    let mut cpu = AArch64Cpu::new(AArch64Config::default(), Box::new(memory));
    cpu.set_pc(0);
    cpu.set_current_sp(0x8000);
    cpu.set_x(30, code.len() as u64);
    cpu.set_nzcv(
        (nzcv & 0b1000) != 0,
        (nzcv & 0b0100) != 0,
        (nzcv & 0b0010) != 0,
        (nzcv & 0b0001) != 0,
    );
    for &(reg, value) in regs {
        cpu.set_x(reg, value);
    }

    let max_steps = code.len() / 4 + 4096;
    let mut saw_break = false;
    for _ in 0..max_steps {
        match cpu.step().unwrap() {
            CpuExit::Continue => {}
            CpuExit::Breakpoint(_) => {
                saw_break = true;
                break;
            }
            other => panic!("unexpected AArch64 CPU exit: {other:?}"),
        }
    }
    assert!(saw_break, "lowered code did not return to BRK sentinel");

    let mut out = [0u64; 31];
    for reg in 0..31 {
        out[reg] = cpu.get_x(reg as u8);
    }
    let out_nzcv = ((cpu.get_n() as u8) << 3)
        | ((cpu.get_z() as u8) << 2)
        | ((cpu.get_c() as u8) << 1)
        | (cpu.get_v() as u8);
    let lo_bytes: [u8; 8] = cpu.read_memory(mem_addr, 8).unwrap().try_into().unwrap();
    let hi_bytes: [u8; 8] = cpu
        .read_memory(mem_addr + 8, 8)
        .unwrap()
        .try_into()
        .unwrap();
    (
        out,
        out_nzcv,
        u64::from_le_bytes(lo_bytes),
        u64::from_le_bytes(hi_bytes),
    )
}

#[test]
fn vreduce_fp_f32x2_and_f64x2_lower_to_valid_pairwise_and_execute() {
    for (elem, lanes, op, expected_word, in_lo, in_hi, want_bits) in [
        (
            VecElementType::F32,
            2,
            VecReduceOp::FMax,
            0x7e30_f820u32, // fmaxp s0, v1.2s
            (f32::to_bits(-3.5) as u64) | ((f32::to_bits(7.25) as u64) << 32),
            0u64,
            f32::to_bits(7.25) as u64,
        ),
        (
            VecElementType::F32,
            2,
            VecReduceOp::FMin,
            0x7eb0_f820u32, // fminp s0, v1.2s
            (f32::to_bits(-3.5) as u64) | ((f32::to_bits(7.25) as u64) << 32),
            0u64,
            f32::to_bits(-3.5) as u64,
        ),
        (
            VecElementType::F64,
            2,
            VecReduceOp::FMax,
            0x7e70_f820u32, // fmaxp d0, v1.2d
            f64::to_bits(-12.5),
            f64::to_bits(42.25),
            f64::to_bits(42.25),
        ),
        (
            VecElementType::F64,
            2,
            VecReduceOp::FMinNm,
            0x7ef0_c820u32, // fminnmp d0, v1.2d
            f64::to_bits(f64::NAN),
            f64::to_bits(-9.5),
            f64::to_bits(-9.5),
        ),
    ] {
        let code = lower_single_op(OpKind::VReduce {
            dst: v(0),
            src: v(1),
            elem,
            lanes,
            op,
        });
        assert_eq!(code_words(&code)[0], expected_word);
        let (_, simd, _, _) =
            run_aarch64_code_with_regs_simd_and_fpcr(&code, &[], &[(1, in_lo, in_hi)], 0);
        assert_eq!(simd[0].0, want_bits, "mismatch for {op:?} {elem:?}x{lanes}");
    }
}

#[test]
fn lse_disabled_falls_back_to_llsc_for_atomic_rmw_ldclr_cas_and_caspair() {
    let ops_and_expected: &[(AtomicOp, MemWidth, u64, u64, u64)] = &[
        (AtomicOp::Add, MemWidth::B8, 10, 5, 15),
        (AtomicOp::Xor, MemWidth::B4, 0xF0F0, 0x0FF0, 0xFF00),
        (AtomicOp::Or, MemWidth::B2, 0x0102, 0x00F0, 0x01F2),
        (AtomicOp::Swap, MemWidth::B1, 0x42, 0xAB, 0xAB),
        (AtomicOp::Max, MemWidth::B1, 0xFE, 0x01, 0x01), // -2 vs +1 => +1
        (AtomicOp::Min, MemWidth::B1, 0xFE, 0x01, 0xFE), // -2 vs +1 => -2
        (AtomicOp::Umax, MemWidth::B1, 0xFE, 0x01, 0xFE),
        (AtomicOp::Umin, MemWidth::B1, 0xFE, 0x01, 0x01),
    ];

    for &(op, width, init, operand, expected_mem) in ops_and_expected {
        let mut lowerer = Aarch64Lowerer::new();
        lowerer.set_lse_available_for_test(false);
        let func = func_with_ops(vec![OpKind::AtomicRmw {
            dst: x(0),
            addr: Address::Direct(x(1)),
            src: x(2),
            op,
            width,
            order: MemoryOrder::AcqRel,
        }]);
        lowerer.lower_function(&func).expect("LL/SC fallback");
        let code = lowerer.finalize().unwrap();
        let canary_nzcv = 0b1010;
        let (regs, out_nzcv, _, mem_out) = run_aarch64_code_with_memory(
            &code,
            &[(1, 0x4000), (2, operand)],
            canary_nzcv,
            0x4000,
            init,
            width,
        );
        let mask = if width == MemWidth::B8 {
            u64::MAX
        } else {
            (1u64 << (width.bytes() * 8)) - 1
        };
        assert_eq!(out_nzcv, canary_nzcv, "NZCV clobbered for {op:?} {width:?}");
        assert_eq!(
            regs[0] & mask,
            init & mask,
            "old value for {op:?} {width:?}"
        );
        assert_eq!(
            mem_out & mask,
            expected_mem & mask,
            "new mem for {op:?} {width:?}"
        );
    }

    // CAS without LSE (both match and mismatch, preserving NZCV).
    let mut lowerer = Aarch64Lowerer::new();
    lowerer.set_lse_available_for_test(false);
    let cas_func = func_with_ops(vec![OpKind::Cas {
        dst: x(0),
        success: x(4),
        addr: Address::Direct(x(1)),
        expected: x(2),
        new_val: x(3),
        width: MemWidth::B4,
        order: MemoryOrder::AcqRel,
    }]);
    lowerer.lower_function(&cas_func).unwrap();
    let cas_code = lowerer.finalize().unwrap();
    let (regs, out_nzcv, _, mem_out) = run_aarch64_code_with_memory(
        &cas_code,
        &[(1, 0x4000), (2, 0x1122_3344), (3, 0x5566_7788)],
        0b0101,
        0x4000,
        0x1122_3344,
        MemWidth::B4,
    );
    assert_eq!(out_nzcv, 0b0101);
    assert_eq!(regs[0], 0x1122_3344);
    assert_eq!(regs[4], 1);
    assert_eq!(mem_out, 0x5566_7788);

    let (regs_fail, out_nzcv_fail, _, mem_fail) = run_aarch64_code_with_memory(
        &cas_code,
        &[(1, 0x4000), (2, 0x9999_9999), (3, 0x5566_7788)],
        0b0101,
        0x4000,
        0x1122_3344,
        MemWidth::B4,
    );
    assert_eq!(out_nzcv_fail, 0b0101);
    assert_eq!(regs_fail[0], 0x1122_3344);
    assert_eq!(regs_fail[4], 0);
    assert_eq!(mem_fail, 0x1122_3344);

    // CasPair both with LSE CASP and without LSE (LDXP/STXP).
    for lse in [false, true] {
        let mut l = Aarch64Lowerer::new();
        l.set_lse_available_for_test(lse);
        let func = func_with_ops(vec![OpKind::CasPair {
            dst_lo: x(0),
            dst_hi: x(1),
            success: VReg::Virtual(VirtualId(0)),
            addr: Address::Direct(x(4)),
            expected_lo: x(0),
            expected_hi: x(1),
            new_lo: x(2),
            new_hi: x(3),
            order: MemoryOrder::AcqRel,
            failure_order: MemoryOrder::Acquire,
        }]);
        l.lower_function(&func).unwrap();
        let code = l.finalize().unwrap();
        if lse {
            assert_eq!(code_words(&code)[0], 0x4860_fc82); // caspal x0, x1, x2, x3, [x4]
        }
        let (regs, out_nzcv, mem_lo, mem_hi) = run_aarch64_code_with_mem16(
            &code,
            &[
                (0, 0x0102_0304_0506_0708),
                (1, 0x1112_1314_1516_1718),
                (2, 0xAAAA_BBBB_CCCC_DDDD),
                (3, 0xEEEE_FFFF_0000_1111),
                (4, 0x4000),
            ],
            0b1100,
            0x4000,
            0x0102_0304_0506_0708,
            0x1112_1314_1516_1718,
        );
        assert_eq!(out_nzcv, 0b1100);
        assert_eq!(regs[0], 0x0102_0304_0506_0708);
        assert_eq!(regs[1], 0x1112_1314_1516_1718);
        assert_eq!(mem_lo, 0xAAAA_BBBB_CCCC_DDDD);
        assert_eq!(mem_hi, 0xEEEE_FFFF_0000_1111);
    }
}

#[test]
fn optional_host_feature_guards_reject_dotprod_i8mm_bf16_independently() {
    let sdot = OpKind::VDotProduct {
        dst: v(0),
        acc: v(0),
        src1: v(1),
        src2: v(2),
        mask: None,
        src_elem: VecElementType::I8,
        acc_elem: VecElementType::I32,
        width: VecWidth::V128,
        src1_unsigned: false,
        saturate: false,
        zeroing: false,
    };
    let usdot = OpKind::VDotProduct {
        dst: v(0),
        acc: v(0),
        src1: v(1),
        src2: v(2),
        mask: None,
        src_elem: VecElementType::I8,
        acc_elem: VecElementType::I32,
        width: VecWidth::V128,
        src1_unsigned: true,
        saturate: false,
        zeroing: false,
    };
    let bfdot = OpKind::VDotProductBF16 {
        dst: v(0),
        acc: v(0),
        src1: v(1),
        src2: v(2),
        mask: None,
        width: VecWidth::V128,
        zeroing: false,
    };

    let mut no_i8mm = Aarch64Lowerer::new();
    no_i8mm.set_dotprod_available_for_test(true);
    no_i8mm.set_i8mm_available_for_test(false);
    assert!(
        no_i8mm
            .lower_function(&func_with_ops(vec![sdot.clone()]))
            .is_ok()
    );
    assert!(matches!(
        no_i8mm.lower_function(&func_with_ops(vec![usdot])),
        Err(LowerError::UnsupportedOp { .. })
    ));

    let mut no_dotprod = Aarch64Lowerer::new();
    no_dotprod.set_dotprod_available_for_test(false);
    assert!(matches!(
        no_dotprod.lower_function(&func_with_ops(vec![sdot])),
        Err(LowerError::UnsupportedOp { .. })
    ));

    let mut no_bf16 = Aarch64Lowerer::new();
    no_bf16.set_bf16_available_for_test(false);
    assert!(matches!(
        no_bf16.lower_function(&func_with_ops(vec![bfdot])),
        Err(LowerError::UnsupportedOp { .. })
    ));
}

#[test]
fn new_advsimd_ops_vandnot_vaddsubsat_vinterleave_vshuffle_vbyteshuffle_vhorizontal_execute() {
    // VAndNot: (!src1) & src2
    let code = lower_single_op(OpKind::VAndNot {
        dst: v(0),
        src1: v(1),
        src2: v(2),
        width: VecWidth::V128,
    });
    let (_, simd, _, _) = run_aarch64_code_with_regs_simd_and_fpcr(
        &code,
        &[],
        &[(1, 0x0F0F_0F0F, 0xFFFF_0000), (2, 0xFFFF_FFFF, 0x1234_5678)],
        0,
    );
    assert_eq!(simd[0], (0xF0F0_F0F0, 0x0000_5678));

    // VAddSubSat: signed I8 saturation
    let code = lower_single_op(OpKind::VAddSubSat {
        dst: v(0),
        src1: v(1),
        src2: v(2),
        elem: VecElementType::I8,
        lanes: 16,
        subtract: false,
        signed: true,
    });
    let (_, simd, _, _) =
        run_aarch64_code_with_regs_simd_and_fpcr(&code, &[], &[(1, 0x7F80, 0), (2, 0x0180, 0)], 0);
    assert_eq!(simd[0].0 & 0xFFFF, 0x7F80);

    // VInterleave low (ZIP1 .4S)
    let code = lower_single_op(OpKind::VInterleave {
        dst: v(0),
        src1: v(1),
        src2: v(2),
        elem: VecElementType::I32,
        lanes: 4,
        block_lanes: 4,
        high: false,
    });
    let (_, simd, _, _) = run_aarch64_code_with_regs_simd_and_fpcr(
        &code,
        &[],
        &[
            (1, 0x0000_0002_0000_0001, 0x0000_0004_0000_0003),
            (2, 0x0000_0020_0000_0010, 0x0000_0040_0000_0030),
        ],
        0,
    );
    assert_eq!(simd[0], (0x0000_0010_0000_0001, 0x0000_0020_0000_0002));

    // VByteShuffle (PSHUFB: bit 7 zeros, bits 3:0 select byte)
    let code = lower_single_op(OpKind::VByteShuffle {
        dst: v(0),
        src: v(1),
        control: v(2),
        lanes: 16,
        block_lanes: 16,
    });
    let (_, simd, _, _) = run_aarch64_code_with_regs_simd_and_fpcr(
        &code,
        &[],
        &[
            (1, 0x0706_0504_0302_0100, 0x0F0E_0D0C_0B0A_0908),
            (2, 0x80_0F_12_00, 0),
        ],
        0,
    );
    assert_eq!(simd[0].0 & 0xFFFF_FFFF, 0x000F_0200);

    // VShuffle 8B with src2=None zeros indices 8..15 as well as >=16
    let code = lower_single_op(OpKind::VShuffle {
        dst: v(0),
        src1: v(1),
        src2: None,
        indices: v(2),
        elem: VecElementType::I8,
        lanes: 8,
    });
    let (_, simd, _, _) = run_aarch64_code_with_regs_simd_and_fpcr(
        &code,
        &[],
        &[
            (1, 0x7766_5544_3322_1100, 0xFFEE_DDCC_BBAA_9988),
            (2, 0x0000_0000_0809_0701, 0),
        ],
        0,
    );
    assert_eq!(simd[0], (0x0000_0000_0000_7711, 0));

    // VHorizontalBin saturating subtract I16x8
    let code = lower_single_op(OpKind::VHorizontalBin {
        dst: v(0),
        src1: v(1),
        src2: v(2),
        elem: VecElementType::I16,
        lanes: 8,
        block_lanes: 8,
        subtract: true,
        saturating: true,
    });
    let (_, simd, _, _) = run_aarch64_code_with_regs_simd_and_fpcr(
        &code,
        &[],
        &[(1, 0x7FFF_8000, 0), (2, 0x0001_0005, 0)],
        0,
    );
    assert_eq!(simd[0].0 & 0xFFFF, 0x8000);
    assert_eq!(simd[0].1 & 0xFFFF, 0x0004);
}

#[test]
fn scalar_fp16_vfp16_sqrt_and_clmul64_lower_and_gate_properly() {
    // Baseline ARMv8.0-A FConvert F32 -> F16 works even when FEAT_FP16 is absent.
    let mut no_fp16 = Aarch64Lowerer::new();
    no_fp16.set_fp16_available_for_test(false);
    let fcvt_func = func_with_ops(vec![OpKind::FConvert {
        dst: v(0),
        src: v(1),
        from: FpPrecision::F32,
        to: FpPrecision::F16,
    }]);
    no_fp16.lower_function(&fcvt_func).expect("baseline FCVT");
    assert_eq!(code_words(&no_fp16.finalize().unwrap())[0], 0x1e23_c020);

    // Scalar F16 arithmetic requires FEAT_FP16.
    let fadd_h = func_with_ops(vec![OpKind::FAdd {
        dst: v(0),
        src1: v(1),
        src2: v(2),
        precision: FpPrecision::F16,
    }]);
    assert!(matches!(
        no_fp16.lower_function(&fadd_h),
        Err(LowerError::UnsupportedOp { .. })
    ));

    let mut with_fp16 = Aarch64Lowerer::new();
    with_fp16.set_fp16_available_for_test(true);
    with_fp16.lower_function(&fadd_h).unwrap();
    assert_eq!(code_words(&with_fp16.finalize().unwrap())[0], 0x1ee2_2820);

    // VFP16Arith Sqrt
    let sqrt_h = func_with_ops(vec![OpKind::VFP16Arith {
        dst: v(0),
        src1: v(1),
        src2: v(1),
        mask: None,
        op: Avx10FP16Op::Sqrt,
        round: FpRoundMode::Dynamic,
        width: VecWidth::V128,
        lanes: 8,
        zeroing: false,
    }]);
    with_fp16.lower_function(&sqrt_h).unwrap();
    let sqrt_code = with_fp16.finalize().unwrap();
    assert_eq!(code_words(&sqrt_code)[0], 0x6ef9_f820); // fsqrt v0.8h, v1.8h

    // ClMul (64, 1) without PMULL (baseline GPR loop) and with PMULL (encoding check).
    let clmul64_func = func_with_ops(vec![OpKind::ClMul {
        dst: x(0),
        dst_hi: Some(x(1)),
        src1: SrcOperand::Reg(x(2)),
        src2: SrcOperand::Reg(x(3)),
        elem_bits: 64,
        lanes: 1,
        acc: false,
    }]);
    let mut no_pmull = Aarch64Lowerer::new();
    no_pmull.set_pmull_available_for_test(false);
    no_pmull.lower_function(&clmul64_func).unwrap();
    let code_gpr = no_pmull.finalize().unwrap();
    let (regs, _, _, _) = run_aarch64_code_with_regs_simd_and_fpcr(
        &code_gpr,
        &[(2, 0x8000_0000_0000_0005), (3, 0x8000_0000_0000_0003)],
        &[],
        0,
    );
    assert_eq!(regs[0], 0x0000_0000_0000_000F);
    assert_eq!(regs[1], 0x4000_0000_0000_0003);

    let mut with_pmull = Aarch64Lowerer::new();
    with_pmull.set_pmull_available_for_test(true);
    with_pmull.lower_function(&clmul64_func).unwrap();
    let pmull_words = code_words(&with_pmull.finalize().unwrap());
    assert!(pmull_words.contains(&0x0eff_e3de)); // pmull v30.1q, v30.1d, v31.1d
}

#[test]
fn lower_function_rejects_locals_and_phis_and_switch_supports_native_exit_edges() {
    let mut with_local = FunctionBuilder::new(FunctionId(0), 0x1000);
    with_local.push_op(0x1000, OpKind::Nop);
    with_local.set_terminator(Terminator::Return { values: Vec::new() });
    let mut f = with_local.finish();
    f.locals.push(LocalSlot {
        id: LocalId(0),
        size: 8,
        align: 8,
    });
    assert!(matches!(
        Aarch64Lowerer::new().lower_function(&f),
        Err(LowerError::UnsupportedOp { .. })
    ));

    f.locals.clear();
    f.blocks[0].phis.push(PhiNode {
        dst: VReg::Virtual(VirtualId(0)),
        sources: vec![(BlockId(0), x(0))],
    });
    assert!(matches!(
        Aarch64Lowerer::new().lower_function(&f),
        Err(LowerError::UnsupportedOp { .. })
    ));

    // Switch with native_exit_edges on case 0 and default.
    let mut sw = FunctionBuilder::new(FunctionId(0), 0x1000);
    let entry = BlockId(0);
    let b0 = sw.create_block(0x2000);
    let bdef = sw.create_block(0x3000);
    sw.set_terminator(Terminator::Switch {
        index: x(0),
        targets: vec![b0],
        default: bdef,
    });
    sw.switch_to_block(b0);
    sw.set_terminator(Terminator::Return { values: Vec::new() });
    sw.switch_to_block(bdef);
    sw.set_terminator(Terminator::Return { values: Vec::new() });
    let sw_func = sw.finish();

    let mut lowerer = Aarch64Lowerer::new();
    lowerer.set_native_exit_edges(HashMap::from([
        ((entry, b0), 0x2000),
        ((entry, bdef), 0x3000),
    ]));
    lowerer.lower_function(&sw_func).expect("switch exit edges");
    let words = code_words(&lowerer.finalize().unwrap());
    assert!(words.contains(&0xf900_8389));
}
