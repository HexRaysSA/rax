//! AVX10 permute and AVX10.2 extension encoding tests.

use super::*;

#[test]
fn lower_vpermute_emits_llvm_mc_verified_encodings_and_rejects_bad_aliases() {
    let lowerer = Avx10Lowerer::new();
    let zmm = |n| VReg::Arch(ArchReg::X86(X86Reg::Zmm(n)));
    let ymm = |n| VReg::Arch(ArchReg::X86(X86Reg::Ymm(n)));
    let xmm = |n| VReg::Arch(ArchReg::X86(X86Reg::Xmm(n)));

    // Single-table permutes: vvvv = indices (zmm2), rm = table1 (zmm3), dst = zmm1
    for (op, expected) in [
        // vpermb zmm1, zmm2, zmm3
        (
            OpKind::VPermute {
                dst: zmm(1),
                src1: zmm(3),
                src2: None,
                indices: zmm(2),
                elem: VecElementType::I8,
                width: VecWidth::V512,
                overwrite_table: false,
            },
            &[0x62, 0xF2, 0x6D, 0x48, 0x8D, 0xCB][..],
        ),
        // vpermw zmm1, zmm2, zmm3
        (
            OpKind::VPermute {
                dst: zmm(1),
                src1: zmm(3),
                src2: None,
                indices: zmm(2),
                elem: VecElementType::I16,
                width: VecWidth::V512,
                overwrite_table: false,
            },
            &[0x62, 0xF2, 0xED, 0x48, 0x8D, 0xCB][..],
        ),
        // vpermd ymm1, ymm2, ymm3
        (
            OpKind::VPermute {
                dst: ymm(1),
                src1: ymm(3),
                src2: None,
                indices: ymm(2),
                elem: VecElementType::I32,
                width: VecWidth::V256,
                overwrite_table: false,
            },
            &[0x62, 0xF2, 0x6D, 0x28, 0x36, 0xCB][..],
        ),
        // vpermq zmm1, zmm2, zmm3
        (
            OpKind::VPermute {
                dst: zmm(1),
                src1: zmm(3),
                src2: None,
                indices: zmm(2),
                elem: VecElementType::I64,
                width: VecWidth::V512,
                overwrite_table: false,
            },
            &[0x62, 0xF2, 0xED, 0x48, 0x36, 0xCB][..],
        ),
        // vpermi2b zmm1, zmm2, zmm3 (dst == indices == zmm1, table1 == zmm2, table2 == zmm3)
        (
            OpKind::VPermute {
                dst: zmm(1),
                src1: zmm(2),
                src2: Some(zmm(3)),
                indices: zmm(1),
                elem: VecElementType::I8,
                width: VecWidth::V512,
                overwrite_table: false,
            },
            &[0x62, 0xF2, 0x6D, 0x48, 0x75, 0xCB][..],
        ),
        // vpermi2w zmm1, zmm2, zmm3
        (
            OpKind::VPermute {
                dst: zmm(1),
                src1: zmm(2),
                src2: Some(zmm(3)),
                indices: zmm(1),
                elem: VecElementType::I16,
                width: VecWidth::V512,
                overwrite_table: false,
            },
            &[0x62, 0xF2, 0xED, 0x48, 0x75, 0xCB][..],
        ),
        // vpermi2d zmm1, zmm2, zmm3
        (
            OpKind::VPermute {
                dst: zmm(1),
                src1: zmm(2),
                src2: Some(zmm(3)),
                indices: zmm(1),
                elem: VecElementType::I32,
                width: VecWidth::V512,
                overwrite_table: false,
            },
            &[0x62, 0xF2, 0x6D, 0x48, 0x76, 0xCB][..],
        ),
        // vpermt2b zmm1, zmm2, zmm3 (dst == table1 == zmm1, indices == zmm2, table2 == zmm3)
        (
            OpKind::VPermute {
                dst: zmm(1),
                src1: zmm(1),
                src2: Some(zmm(3)),
                indices: zmm(2),
                elem: VecElementType::I8,
                width: VecWidth::V512,
                overwrite_table: true,
            },
            &[0x62, 0xF2, 0x6D, 0x48, 0x7D, 0xCB][..],
        ),
        // vpermt2q zmm1, zmm2, zmm3
        (
            OpKind::VPermute {
                dst: zmm(1),
                src1: zmm(1),
                src2: Some(zmm(3)),
                indices: zmm(2),
                elem: VecElementType::I64,
                width: VecWidth::V512,
                overwrite_table: true,
            },
            &[0x62, 0xF2, 0xED, 0x48, 0x7E, 0xCB][..],
        ),
    ] {
        let mut code = CodeBuffer::new();
        lowerer
            .try_lower(&op, &mut code)
            .expect("VPermute recognized")
            .expect("VPermute lowers");
        assert_eq!(code.as_slice(), expected, "{op:?}");
    }

    // Malformed shapes: non-aliased VPERMI2/VPERMT2 and V128 VPERMD/VPERMQ.
    for invalid in [
        OpKind::VPermute {
            dst: zmm(1),
            src1: zmm(2),
            src2: Some(zmm(3)),
            indices: zmm(4), // must equal dst for VPERMI2
            elem: VecElementType::I8,
            width: VecWidth::V512,
            overwrite_table: false,
        },
        OpKind::VPermute {
            dst: zmm(1),
            src1: zmm(4), // must equal dst for VPERMT2
            src2: Some(zmm(3)),
            indices: zmm(2),
            elem: VecElementType::I8,
            width: VecWidth::V512,
            overwrite_table: true,
        },
        OpKind::VPermute {
            dst: xmm(1),
            src1: xmm(3),
            src2: None,
            indices: xmm(2),
            elem: VecElementType::I32,
            width: VecWidth::V128,
            overwrite_table: false,
        },
    ] {
        let mut code = CodeBuffer::new();
        assert!(lowerer.try_lower(&invalid, &mut code).unwrap().is_err());
        assert!(code.as_slice().is_empty());
    }
}

#[test]
fn lower_vminmax_vdotproduct_ext_vcvtbf16_vsqrtph_and_sm4_evex512_match_llvm_mc() {
    let lowerer = Avx10Lowerer::new();
    let zmm = |n| VReg::Arch(ArchReg::X86(X86Reg::Zmm(n)));
    let k = |n| VReg::Arch(ArchReg::X86(X86Reg::K(n)));

    for (op, expected) in [
        // vminmaxph zmm1, zmm2, zmm3, 5
        (
            OpKind::VMinMax {
                dst: zmm(1),
                src1: zmm(2),
                src2: zmm(3),
                mask: None,
                elem: VecElementType::F16,
                width: VecWidth::V512,
                imm: 5,
                zeroing: false,
                scalar: false,
                suppress_exceptions: false,
            },
            &[0x62, 0xF3, 0x6C, 0x48, 0x52, 0xCB, 0x05][..],
        ),
        // vminmaxps zmm1, zmm2, zmm3, 5
        (
            OpKind::VMinMax {
                dst: zmm(1),
                src1: zmm(2),
                src2: zmm(3),
                mask: None,
                elem: VecElementType::F32,
                width: VecWidth::V512,
                imm: 5,
                zeroing: false,
                scalar: false,
                suppress_exceptions: false,
            },
            &[0x62, 0xF3, 0x6D, 0x48, 0x52, 0xCB, 0x05][..],
        ),
        // vminmaxpd zmm1, zmm2, zmm3, 5
        (
            OpKind::VMinMax {
                dst: zmm(1),
                src1: zmm(2),
                src2: zmm(3),
                mask: None,
                elem: VecElementType::F64,
                width: VecWidth::V512,
                imm: 5,
                zeroing: false,
                scalar: false,
                suppress_exceptions: false,
            },
            &[0x62, 0xF3, 0xED, 0x48, 0x52, 0xCB, 0x05][..],
        ),
        // llvm-mc -mattr=+avx10.2: vminmaxps zmm1{k2}{z}, zmm3, zmm17, 1
        (
            OpKind::VMinMax {
                dst: zmm(1),
                src1: zmm(3),
                src2: zmm(17),
                mask: Some(k(2)),
                elem: VecElementType::F32,
                width: VecWidth::V512,
                imm: 1,
                zeroing: true,
                scalar: false,
                suppress_exceptions: false,
            },
            &[0x62, 0xB3, 0x65, 0xCA, 0x52, 0xC9, 0x01][..],
        ),
        // llvm-mc -mattr=+avx10.2: vminmaxps zmm1, zmm3, zmm17, {sae}, 5
        (
            OpKind::VMinMax {
                dst: zmm(1),
                src1: zmm(3),
                src2: zmm(17),
                mask: None,
                elem: VecElementType::F32,
                width: VecWidth::V512,
                imm: 5,
                zeroing: false,
                scalar: false,
                suppress_exceptions: true,
            },
            &[0x62, 0xB3, 0x65, 0x18, 0x52, 0xC9, 0x05][..],
        ),
        // llvm-mc -mattr=+avx10.2: vminmaxss xmm1{k1}{z}, xmm2, xmm3, {sae}, 0
        (
            OpKind::VMinMax {
                dst: VReg::Arch(ArchReg::X86(X86Reg::Xmm(1))),
                src1: VReg::Arch(ArchReg::X86(X86Reg::Xmm(2))),
                src2: VReg::Arch(ArchReg::X86(X86Reg::Xmm(3))),
                mask: Some(k(1)),
                elem: VecElementType::F32,
                width: VecWidth::V128,
                imm: 0,
                zeroing: true,
                scalar: true,
                suppress_exceptions: true,
            },
            &[0x62, 0xF3, 0x6D, 0x99, 0x53, 0xCB, 0x00][..],
        ),
        // vpdpbssd / vpdpbssds / vpdpbsud / vpdpbusd / vpdpbuud (+ masked EVEX)
        (
            OpKind::VDotProductExt {
                dst: zmm(1),
                acc: zmm(1),
                src1: zmm(2),
                src2: zmm(3),
                mask: None,
                src_elem: VecElementType::I8,
                acc_elem: VecElementType::I32,
                width: VecWidth::V512,
                src1_signed: true,
                src2_signed: true,
                saturate: false,
                zeroing: false,
            },
            &[0x62, 0xF2, 0x6F, 0x48, 0x50, 0xCB][..],
        ),
        // llvm-mc -mattr=+avx10.2: vpdpbssd zmm1{k2}{z}, zmm3, zmm17
        (
            OpKind::VDotProductExt {
                dst: zmm(1),
                acc: zmm(1),
                src1: zmm(3),
                src2: zmm(17),
                mask: Some(k(2)),
                src_elem: VecElementType::I8,
                acc_elem: VecElementType::I32,
                width: VecWidth::V512,
                src1_signed: true,
                src2_signed: true,
                saturate: false,
                zeroing: true,
            },
            &[0x62, 0xB2, 0x67, 0xCA, 0x50, 0xC9][..],
        ),
        (
            OpKind::VDotProductExt {
                dst: zmm(1),
                acc: zmm(1),
                src1: zmm(2),
                src2: zmm(3),
                mask: None,
                src_elem: VecElementType::I8,
                acc_elem: VecElementType::I32,
                width: VecWidth::V512,
                src1_signed: true,
                src2_signed: true,
                saturate: true,
                zeroing: false,
            },
            &[0x62, 0xF2, 0x6F, 0x48, 0x51, 0xCB][..],
        ),
        (
            OpKind::VDotProductExt {
                dst: zmm(1),
                acc: zmm(1),
                src1: zmm(2),
                src2: zmm(3),
                mask: None,
                src_elem: VecElementType::I8,
                acc_elem: VecElementType::I32,
                width: VecWidth::V512,
                src1_signed: true,
                src2_signed: false,
                saturate: false,
                zeroing: false,
            },
            &[0x62, 0xF2, 0x6E, 0x48, 0x50, 0xCB][..],
        ),
        (
            OpKind::VDotProductExt {
                dst: zmm(1),
                acc: zmm(1),
                src1: zmm(2),
                src2: zmm(3),
                mask: None,
                src_elem: VecElementType::I8,
                acc_elem: VecElementType::I32,
                width: VecWidth::V512,
                src1_signed: false,
                src2_signed: true,
                saturate: false,
                zeroing: false,
            },
            &[0x62, 0xF2, 0x6D, 0x48, 0x50, 0xCB][..],
        ),
        (
            OpKind::VDotProductExt {
                dst: zmm(1),
                acc: zmm(1),
                src1: zmm(2),
                src2: zmm(3),
                mask: None,
                src_elem: VecElementType::I8,
                acc_elem: VecElementType::I32,
                width: VecWidth::V512,
                src1_signed: false,
                src2_signed: false,
                saturate: false,
                zeroing: false,
            },
            &[0x62, 0xF2, 0x6C, 0x48, 0x50, 0xCB][..],
        ),
        // llvm-mc -mattr=+avx512fp16: vaddph zmm1{k1}{z}, zmm2, zmm3, {rn-sae}
        (
            OpKind::VFP16Arith {
                dst: zmm(1),
                src1: zmm(2),
                src2: zmm(3),
                mask: Some(k(1)),
                op: Avx10FP16Op::Add,
                round: FpRoundMode::RoundNearest,
                width: VecWidth::V512,
                lanes: 32,
                zeroing: true,
            },
            &[0x62, 0xF5, 0x6C, 0x99, 0x58, 0xCB][..],
        ),
        // llvm-mc -mattr=+avx512fp16: vsqrtph zmm1{k2}, zmm3, {rd-sae}
        (
            OpKind::VFP16Arith {
                dst: zmm(1),
                src1: zmm(3),
                src2: zmm(3),
                mask: Some(k(2)),
                op: Avx10FP16Op::Sqrt,
                round: FpRoundMode::RoundDown,
                width: VecWidth::V512,
                lanes: 32,
                zeroing: false,
            },
            &[0x62, 0xF5, 0x7C, 0x3A, 0x51, 0xCB][..],
        ),
        // VCvtBF16ToFP32 zmm1, ymm2 -> vpmovzxwd zmm1, ymm2 + vpslld zmm1, zmm1, 16
        (
            OpKind::VCvtBF16ToFP32 {
                dst: zmm(1),
                src: zmm(2),
                width: VecWidth::V512,
            },
            &[
                0x62, 0xF2, 0x7D, 0x48, 0x33, 0xCA, 0x62, 0xF1, 0x75, 0x48, 0x72, 0xF1, 0x10,
            ][..],
        ),
        // vsqrtph zmm1, zmm2
        (
            OpKind::VFP16Arith {
                dst: zmm(1),
                src1: zmm(2),
                src2: zmm(2),
                mask: None,
                op: Avx10FP16Op::Sqrt,
                round: FpRoundMode::Dynamic,
                width: VecWidth::V512,
                lanes: 32,
                zeroing: false,
            },
            &[0x62, 0xF5, 0x7C, 0x48, 0x51, 0xCA][..],
        ),
        // vsqrtph zmm1{k3}{z}, zmm2
        (
            OpKind::VFP16Arith {
                dst: zmm(1),
                src1: zmm(2),
                src2: zmm(2),
                mask: Some(k(3)),
                op: Avx10FP16Op::Sqrt,
                round: FpRoundMode::Dynamic,
                width: VecWidth::V512,
                lanes: 32,
                zeroing: true,
            },
            &[0x62, 0xF5, 0x7C, 0xCB, 0x51, 0xCA][..],
        ),
        // vsm4key4 zmm1, zmm2, zmm3 (EVEX V512)
        (
            OpKind::X86Sm4 {
                dst: zmm(1),
                src1: zmm(2),
                src2: zmm(3),
                width: VecWidth::V512,
                key_schedule: true,
            },
            &[0x62, 0xF2, 0x6E, 0x48, 0xDA, 0xCB][..],
        ),
        // vsm4rnds4 zmm1, zmm2, zmm3 (EVEX V512)
        (
            OpKind::X86Sm4 {
                dst: zmm(1),
                src1: zmm(2),
                src2: zmm(3),
                width: VecWidth::V512,
                key_schedule: false,
            },
            &[0x62, 0xF2, 0x6F, 0x48, 0xDA, 0xCB][..],
        ),
    ] {
        let mut code = CodeBuffer::new();
        lowerer
            .try_lower(&op, &mut code)
            .expect("op recognized")
            .expect("op lowers");
        assert_eq!(code.as_slice(), expected, "{op:?}");
    }
}

#[test]
fn interpret_vmin_vcvtbf16tofp32_and_vminmax_cover_edge_cases() {
    use rax_smir::ir::memory::FlatMemory;
    use rax_smir::ir::ops::SmirOp;
    use rax_smir::ir::types::OpId;
    use rax_smir_interpreter::context::SmirContext;
    use rax_smir_interpreter::interpret::SmirInterpreter;

    let interp = SmirInterpreter::new();
    let mut mem = FlatMemory::new(64);
    let mut ctx = SmirContext::new_x86_64();

    let z0 = VReg::Arch(ArchReg::X86(X86Reg::Zmm(0)));
    let z1 = VReg::Arch(ArchReg::X86(X86Reg::Zmm(1)));
    let z2 = VReg::Arch(ArchReg::X86(X86Reg::Zmm(2)));

    // 1. VMin signed & unsigned I8, plus F32 NaN propagation and -0.0 vs +0.0.
    let mut a = [0u64; 16];
    let mut b = [0u64; 16];
    a[0] = u64::from_le_bytes([0x80, 0x7F, 0xFE, 0x05, 0, 0, 0, 0]); // -128, 127, -2, 5
    b[0] = u64::from_le_bytes([0x01, 0x80, 0xFF, 0x02, 0, 0, 0, 0]); //    1,-128, -1, 2
    SmirInterpreter::write_vec(&mut ctx, z1, a);
    SmirInterpreter::write_vec(&mut ctx, z2, b);
    interp
        .execute_op(
            &mut ctx,
            &mut mem,
            &SmirOp::new(
                OpId(0),
                0x1000,
                OpKind::VMin {
                    dst: z0,
                    src1: z1,
                    src2: z2,
                    elem: VecElementType::I8,
                    lanes: 16,
                    signed: true,
                },
            ),
        )
        .unwrap();
    let out_s = SmirInterpreter::read_vec(&ctx, z0)[0].to_le_bytes();
    assert_eq!(&out_s[..4], &[0x80, 0x80, 0xFE, 0x02]);

    interp
        .execute_op(
            &mut ctx,
            &mut mem,
            &SmirOp::new(
                OpId(1),
                0x1004,
                OpKind::VMin {
                    dst: z0,
                    src1: z1,
                    src2: z2,
                    elem: VecElementType::I8,
                    lanes: 16,
                    signed: false,
                },
            ),
        )
        .unwrap();
    let out_u = SmirInterpreter::read_vec(&ctx, z0)[0].to_le_bytes();
    assert_eq!(&out_u[..4], &[0x01, 0x7F, 0xFE, 0x02]);

    // F32 VMin: [-0.0, +3.0, qNaN, -5.0] vs [+0.0, -1.0, 2.0, 1.0]
    let qnan = 0x7FC0_1234u32;
    let mut fa = [0u64; 16];
    let mut fb = [0u64; 16];
    for (i, v) in [
        (-0.0f32).to_bits(),
        3.0f32.to_bits(),
        qnan,
        (-5.0f32).to_bits(),
    ]
    .into_iter()
    .enumerate()
    {
        SmirInterpreter::set_lane(&mut fa, i as u8, 32, u64::from(v));
    }
    for (i, v) in [
        0.0f32.to_bits(),
        (-1.0f32).to_bits(),
        2.0f32.to_bits(),
        1.0f32.to_bits(),
    ]
    .into_iter()
    .enumerate()
    {
        SmirInterpreter::set_lane(&mut fb, i as u8, 32, u64::from(v));
    }
    SmirInterpreter::write_vec(&mut ctx, z1, fa);
    SmirInterpreter::write_vec(&mut ctx, z2, fb);
    interp
        .execute_op(
            &mut ctx,
            &mut mem,
            &SmirOp::new(
                OpId(2),
                0x1008,
                OpKind::VMin {
                    dst: z0,
                    src1: z1,
                    src2: z2,
                    elem: VecElementType::F32,
                    lanes: 4,
                    signed: true,
                },
            ),
        )
        .unwrap();
    let out_f = SmirInterpreter::read_vec(&ctx, z0);
    assert_eq!(
        SmirInterpreter::get_lane(&out_f, 0, 32) as u32,
        (-0.0f32).to_bits()
    );
    assert_eq!(
        SmirInterpreter::get_lane(&out_f, 1, 32) as u32,
        (-1.0f32).to_bits()
    );
    assert_eq!(SmirInterpreter::get_lane(&out_f, 2, 32) as u32, qnan);
    assert_eq!(
        SmirInterpreter::get_lane(&out_f, 3, 32) as u32,
        (-5.0f32).to_bits()
    );

    // 2. VCvtBF16ToFP32: exact << 16 across 4 lanes
    let mut bf = [0u64; 16];
    for (i, v) in [0x3F80u16, 0xBF00, 0x0001, 0x7FC1].into_iter().enumerate() {
        SmirInterpreter::set_lane(&mut bf, i as u8, 16, u64::from(v));
    }
    SmirInterpreter::write_vec(&mut ctx, z1, bf);
    interp
        .execute_op(
            &mut ctx,
            &mut mem,
            &SmirOp::new(
                OpId(3),
                0x100C,
                OpKind::VCvtBF16ToFP32 {
                    dst: z0,
                    src: z1,
                    width: VecWidth::V128,
                },
            ),
        )
        .unwrap();
    let out_bf = SmirInterpreter::read_vec(&ctx, z0);
    assert_eq!(
        SmirInterpreter::get_lane(&out_bf, 0, 32) as u32,
        0x3F80_0000
    );
    assert_eq!(
        SmirInterpreter::get_lane(&out_bf, 1, 32) as u32,
        0xBF00_0000
    );
    assert_eq!(
        SmirInterpreter::get_lane(&out_bf, 2, 32) as u32,
        0x0001_0000
    );
    assert_eq!(
        SmirInterpreter::get_lane(&out_bf, 3, 32) as u32,
        0x7FC1_0000
    );

    // 3. VMinMax F32: MINABS (op=2), MAXABS with forced negative sign (op=3, sign=3 -> imm=0x0F),
    //    and non-propagate NaN (imm=0x10).
    let mut ma = [0u64; 16];
    let mut mb = [0u64; 16];
    for (i, v) in [
        (-4.0f32).to_bits(),
        2.0f32.to_bits(),
        qnan,
        (-3.0f32).to_bits(),
    ]
    .into_iter()
    .enumerate()
    {
        SmirInterpreter::set_lane(&mut ma, i as u8, 32, u64::from(v));
    }
    for (i, v) in [
        2.0f32.to_bits(),
        (-5.0f32).to_bits(),
        7.0f32.to_bits(),
        3.0f32.to_bits(),
    ]
    .into_iter()
    .enumerate()
    {
        SmirInterpreter::set_lane(&mut mb, i as u8, 32, u64::from(v));
    }
    SmirInterpreter::write_vec(&mut ctx, z1, ma);
    SmirInterpreter::write_vec(&mut ctx, z2, mb);

    // MINABS with the sign of the first source (imm = 0x02), propagate NaN
    interp
        .execute_op(
            &mut ctx,
            &mut mem,
            &SmirOp::new(
                OpId(4),
                0x1010,
                OpKind::VMinMax {
                    dst: z0,
                    src1: z1,
                    src2: z2,
                    mask: None,
                    elem: VecElementType::F32,
                    width: VecWidth::V128,
                    imm: 0x02,
                    zeroing: false,
                    scalar: false,
                    suppress_exceptions: false,
                },
            ),
        )
        .unwrap();
    let out_minabs = SmirInterpreter::read_vec(&ctx, z0);
    assert_eq!(
        SmirInterpreter::get_lane(&out_minabs, 0, 32) as u32,
        (-2.0f32).to_bits()
    );
    assert_eq!(
        SmirInterpreter::get_lane(&out_minabs, 1, 32) as u32,
        2.0f32.to_bits()
    );
    assert_eq!(SmirInterpreter::get_lane(&out_minabs, 2, 32) as u32, qnan);
    assert_eq!(
        SmirInterpreter::get_lane(&out_minabs, 3, 32) as u32,
        (-3.0f32).to_bits()
    );

    // MAXABS + force negative sign (imm = 0x0F = op 3 | sign 3<<2) + non-propagate NaN (0x10) -> 0x1F
    interp
        .execute_op(
            &mut ctx,
            &mut mem,
            &SmirOp::new(
                OpId(5),
                0x1014,
                OpKind::VMinMax {
                    dst: z0,
                    src1: z1,
                    src2: z2,
                    mask: None,
                    elem: VecElementType::F32,
                    width: VecWidth::V128,
                    imm: 0x1F,
                    zeroing: false,
                    scalar: false,
                    suppress_exceptions: false,
                },
            ),
        )
        .unwrap();
    let out_maxabs = SmirInterpreter::read_vec(&ctx, z0);
    assert_eq!(
        SmirInterpreter::get_lane(&out_maxabs, 0, 32) as u32,
        (-4.0f32).to_bits()
    );
    assert_eq!(
        SmirInterpreter::get_lane(&out_maxabs, 1, 32) as u32,
        (-5.0f32).to_bits()
    );
    assert_eq!(
        SmirInterpreter::get_lane(&out_maxabs, 2, 32) as u32,
        (-7.0f32).to_bits()
    );
    assert_eq!(
        SmirInterpreter::get_lane(&out_maxabs, 3, 32) as u32,
        (-3.0f32).to_bits()
    );
}
