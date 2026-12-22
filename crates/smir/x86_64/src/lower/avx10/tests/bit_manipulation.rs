//! AVX10 shared count shift, bit manipulation and VMPSADBW tests.

use super::*;

#[test]
fn x86_packed_shared_count_lowering_covers_all_opcodes_and_rejects_malformed_shapes() {
    let lowerer = Avx10Lowerer::new();
    let xmm1 = VReg::Arch(ArchReg::X86(X86Reg::Xmm(1)));
    let xmm2 = VReg::Arch(ArchReg::X86(X86Reg::Xmm(2)));
    let xmm3 = VReg::Arch(ArchReg::X86(X86Reg::Xmm(3)));
    for (elem, shift, expected) in [
        (
            VecElementType::I16,
            ShiftOp::Lsr,
            &[0xC5, 0xE9, 0xD1, 0xCB][..],
        ),
        (
            VecElementType::I16,
            ShiftOp::Asr,
            &[0xC5, 0xE9, 0xE1, 0xCB][..],
        ),
        (
            VecElementType::I16,
            ShiftOp::Lsl,
            &[0xC5, 0xE9, 0xF1, 0xCB][..],
        ),
        (
            VecElementType::I32,
            ShiftOp::Lsr,
            &[0xC5, 0xE9, 0xD2, 0xCB][..],
        ),
        (
            VecElementType::I32,
            ShiftOp::Asr,
            &[0xC5, 0xE9, 0xE2, 0xCB][..],
        ),
        (
            VecElementType::I32,
            ShiftOp::Lsl,
            &[0xC5, 0xE9, 0xF2, 0xCB][..],
        ),
        (
            VecElementType::I64,
            ShiftOp::Lsr,
            &[0xC5, 0xE9, 0xD3, 0xCB][..],
        ),
        (
            VecElementType::I64,
            ShiftOp::Asr,
            &[0x62, 0xF1, 0xED, 0x08, 0xE2, 0xCB][..],
        ),
        (
            VecElementType::I64,
            ShiftOp::Lsl,
            &[0xC5, 0xE9, 0xF3, 0xCB][..],
        ),
    ] {
        let op = OpKind::X86PackedShift {
            dst: xmm1,
            src: xmm2,
            count: xmm3,
            width: VecWidth::V128,
            elem,
            shift,
        };
        let mut code = CodeBuffer::new();
        lowerer.try_lower(&op, &mut code).unwrap().unwrap();
        assert_eq!(code.as_slice(), expected, "{op:?}");
    }

    for (op, expected) in [
        (
            OpKind::X86PackedShift {
                dst: VReg::Arch(ArchReg::X86(X86Reg::Ymm(4))),
                src: VReg::Arch(ArchReg::X86(X86Reg::Ymm(5))),
                count: VReg::Arch(ArchReg::X86(X86Reg::Xmm(6))),
                width: VecWidth::V256,
                elem: VecElementType::I32,
                shift: ShiftOp::Asr,
            },
            &[0xC5, 0xD5, 0xE2, 0xE6][..],
        ),
        (
            OpKind::X86PackedShift {
                dst: VReg::Arch(ArchReg::X86(X86Reg::Zmm(17))),
                src: VReg::Arch(ArchReg::X86(X86Reg::Zmm(18))),
                count: VReg::Arch(ArchReg::X86(X86Reg::Xmm(19))),
                width: VecWidth::V512,
                elem: VecElementType::I64,
                shift: ShiftOp::Lsl,
            },
            &[0x62, 0xA1, 0xED, 0x40, 0xF3, 0xCB][..],
        ),
        (
            OpKind::X86PackedShift {
                dst: VReg::Arch(ArchReg::X86(X86Reg::Xmm(16))),
                src: VReg::Arch(ArchReg::X86(X86Reg::Xmm(17))),
                count: VReg::Arch(ArchReg::X86(X86Reg::Xmm(18))),
                width: VecWidth::V128,
                elem: VecElementType::I64,
                shift: ShiftOp::Asr,
            },
            &[0x62, 0xA1, 0xF5, 0x00, 0xE2, 0xC2][..],
        ),
    ] {
        let mut code = CodeBuffer::new();
        lowerer.try_lower(&op, &mut code).unwrap().unwrap();
        assert_eq!(code.as_slice(), expected, "{op:?}");
    }

    for invalid in [
        OpKind::X86PackedShift {
            dst: xmm1,
            src: xmm2,
            count: xmm3,
            width: VecWidth::V64,
            elem: VecElementType::I16,
            shift: ShiftOp::Lsr,
        },
        OpKind::X86PackedShift {
            dst: VReg::Arch(ArchReg::X86(X86Reg::Ymm(1))),
            src: xmm2,
            count: xmm3,
            width: VecWidth::V128,
            elem: VecElementType::I32,
            shift: ShiftOp::Lsl,
        },
        OpKind::X86PackedShift {
            dst: xmm1,
            src: xmm2,
            count: VReg::Arch(ArchReg::X86(X86Reg::Ymm(3))),
            width: VecWidth::V128,
            elem: VecElementType::I32,
            shift: ShiftOp::Asr,
        },
        OpKind::X86PackedShift {
            dst: xmm1,
            src: xmm2,
            count: VReg::Virtual(VirtualId(9)),
            width: VecWidth::V128,
            elem: VecElementType::I64,
            shift: ShiftOp::Lsr,
        },
        OpKind::X86PackedShift {
            dst: xmm1,
            src: xmm2,
            count: xmm3,
            width: VecWidth::V128,
            elem: VecElementType::F32,
            shift: ShiftOp::Lsl,
        },
    ] {
        let mut code = CodeBuffer::new();
        let result = lowerer.try_lower(&invalid, &mut code).unwrap();
        assert!(result.is_err(), "accepted malformed {invalid:?}");
        assert_eq!(code.len(), 0);
    }
}

#[test]
fn lowers_x86_evex_bitmanip_ir_to_canonical_encodings() {
    let lowerer = Avx10Lowerer::new();
    let zmm1 = VReg::Arch(ArchReg::X86(X86Reg::Zmm(1)));
    let zmm2 = VReg::Arch(ArchReg::X86(X86Reg::Zmm(2)));
    let zmm3 = VReg::Arch(ArchReg::X86(X86Reg::Zmm(3)));
    let zmm16 = VReg::Arch(ArchReg::X86(X86Reg::Zmm(16)));
    let zmm17 = VReg::Arch(ArchReg::X86(X86Reg::Zmm(17)));
    let zmm18 = VReg::Arch(ArchReg::X86(X86Reg::Zmm(18)));
    let ymm4 = VReg::Arch(ArchReg::X86(X86Reg::Ymm(4)));
    let ymm5 = VReg::Arch(ArchReg::X86(X86Reg::Ymm(5)));
    let ymm6 = VReg::Arch(ArchReg::X86(X86Reg::Ymm(6)));
    let xmm7 = VReg::Arch(ArchReg::X86(X86Reg::Xmm(7)));
    let xmm8 = VReg::Arch(ArchReg::X86(X86Reg::Xmm(8)));
    let xmm9 = VReg::Arch(ArchReg::X86(X86Reg::Xmm(9)));
    let k2 = VReg::Arch(ArchReg::X86(X86Reg::K(2)));
    let k3 = VReg::Arch(ArchReg::X86(X86Reg::K(3)));
    let k4 = VReg::Arch(ArchReg::X86(X86Reg::K(4)));
    let k5 = VReg::Arch(ArchReg::X86(X86Reg::K(5)));
    let k7 = VReg::Arch(ArchReg::X86(X86Reg::K(7)));
    let cases = [
        (
            OpKind::VFP16Arith {
                dst: zmm1,
                src1: zmm2,
                src2: zmm3,
                mask: Some(k4),
                op: Avx10FP16Op::Add,
                round: FpRoundMode::Dynamic,
                width: VecWidth::V512,
                lanes: 32,
                zeroing: true,
            },
            &[0x62, 0xF5, 0x6C, 0xCC, 0x58, 0xCB][..],
        ),
        (
            OpKind::VFP16Arith {
                dst: VReg::Arch(ArchReg::X86(X86Reg::Ymm(16))),
                src1: VReg::Arch(ArchReg::X86(X86Reg::Ymm(17))),
                src2: VReg::Arch(ArchReg::X86(X86Reg::Ymm(18))),
                mask: Some(k7),
                op: Avx10FP16Op::Mul,
                round: FpRoundMode::Dynamic,
                width: VecWidth::V256,
                lanes: 16,
                zeroing: false,
            },
            &[0x62, 0xA5, 0x74, 0x27, 0x59, 0xC2][..],
        ),
        (
            OpKind::VFP16Arith {
                dst: xmm7,
                src1: xmm8,
                src2: xmm9,
                mask: Some(k3),
                op: Avx10FP16Op::Sub,
                round: FpRoundMode::Dynamic,
                width: VecWidth::V128,
                lanes: 8,
                zeroing: true,
            },
            &[0x62, 0xD5, 0x3C, 0x8B, 0x5C, 0xF9][..],
        ),
        (
            OpKind::VFP16Arith {
                dst: VReg::Arch(ArchReg::X86(X86Reg::Zmm(4))),
                src1: VReg::Arch(ArchReg::X86(X86Reg::Zmm(5))),
                src2: VReg::Arch(ArchReg::X86(X86Reg::Zmm(6))),
                mask: None,
                op: Avx10FP16Op::Div,
                round: FpRoundMode::Dynamic,
                width: VecWidth::V512,
                lanes: 32,
                zeroing: false,
            },
            &[0x62, 0xF5, 0x54, 0x48, 0x5E, 0xE6][..],
        ),
        (
            OpKind::VFP16Arith {
                dst: xmm7,
                src1: xmm8,
                src2: xmm9,
                mask: Some(k3),
                op: Avx10FP16Op::Min,
                round: FpRoundMode::Dynamic,
                width: VecWidth::V128,
                lanes: 8,
                zeroing: true,
            },
            &[0x62, 0xD5, 0x3C, 0x8B, 0x5D, 0xF9][..],
        ),
        (
            OpKind::VFP16Arith {
                dst: VReg::Arch(ArchReg::X86(X86Reg::Ymm(16))),
                src1: VReg::Arch(ArchReg::X86(X86Reg::Ymm(17))),
                src2: VReg::Arch(ArchReg::X86(X86Reg::Ymm(18))),
                mask: Some(k7),
                op: Avx10FP16Op::Max,
                round: FpRoundMode::Dynamic,
                width: VecWidth::V256,
                lanes: 16,
                zeroing: false,
            },
            &[0x62, 0xA5, 0x74, 0x27, 0x5F, 0xC2][..],
        ),
        (
            OpKind::VCvtFP32ToBF16 {
                dst: VReg::Arch(ArchReg::X86(X86Reg::Ymm(1))),
                src1: zmm2,
                src2: None,
                mask: Some(k4),
                width: VecWidth::V512,
                zeroing: true,
            },
            &[0x62, 0xF2, 0x7E, 0xCC, 0x72, 0xCA][..],
        ),
        (
            OpKind::VCvtFP32ToBF16 {
                dst: zmm1,
                src1: zmm2,
                src2: Some(zmm3),
                mask: Some(k5),
                width: VecWidth::V512,
                zeroing: false,
            },
            &[0x62, 0xF2, 0x6F, 0x4D, 0x72, 0xCB][..],
        ),
        (
            OpKind::VCvtFP32ToBF16 {
                dst: VReg::Arch(ArchReg::X86(X86Reg::Xmm(6))),
                src1: ymm4,
                src2: None,
                mask: Some(k2),
                width: VecWidth::V256,
                zeroing: false,
            },
            &[0x62, 0xF2, 0x7E, 0x2A, 0x72, 0xF4][..],
        ),
        (
            OpKind::VCvtFP32ToBF16 {
                dst: xmm7,
                src1: xmm8,
                src2: Some(xmm9),
                mask: Some(k3),
                width: VecWidth::V128,
                zeroing: true,
            },
            &[0x62, 0xD2, 0x3F, 0x8B, 0x72, 0xF9][..],
        ),
        (
            OpKind::VConflict {
                dst: zmm1,
                src: zmm2,
                mask: Some(k4),
                elem: VecElementType::I32,
                width: VecWidth::V512,
                zeroing: true,
            },
            &[0x62, 0xF2, 0x7D, 0xCC, 0xC4, 0xCA][..],
        ),
        (
            OpKind::VConflict {
                dst: zmm17,
                src: zmm18,
                mask: Some(k7),
                elem: VecElementType::I64,
                width: VecWidth::V512,
                zeroing: false,
            },
            &[0x62, 0xA2, 0xFD, 0x4F, 0xC4, 0xCA][..],
        ),
        (
            OpKind::VConflict {
                dst: ymm4,
                src: ymm6,
                mask: Some(k2),
                elem: VecElementType::I32,
                width: VecWidth::V256,
                zeroing: false,
            },
            &[0x62, 0xF2, 0x7D, 0x2A, 0xC4, 0xE6][..],
        ),
        (
            OpKind::VConflict {
                dst: xmm7,
                src: xmm9,
                mask: Some(k3),
                elem: VecElementType::I64,
                width: VecWidth::V128,
                zeroing: true,
            },
            &[0x62, 0xD2, 0xFD, 0x8B, 0xC4, 0xF9][..],
        ),
        (
            OpKind::VLeadingZeros {
                dst: zmm1,
                src: zmm2,
                mask: Some(k4),
                elem: VecElementType::I32,
                width: VecWidth::V512,
                zeroing: true,
            },
            &[0x62, 0xF2, 0x7D, 0xCC, 0x44, 0xCA][..],
        ),
        (
            OpKind::VLeadingZeros {
                dst: zmm17,
                src: zmm18,
                mask: Some(k7),
                elem: VecElementType::I64,
                width: VecWidth::V512,
                zeroing: false,
            },
            &[0x62, 0xA2, 0xFD, 0x4F, 0x44, 0xCA][..],
        ),
        (
            OpKind::VLeadingZeros {
                dst: ymm4,
                src: ymm6,
                mask: Some(k2),
                elem: VecElementType::I32,
                width: VecWidth::V256,
                zeroing: false,
            },
            &[0x62, 0xF2, 0x7D, 0x2A, 0x44, 0xE6][..],
        ),
        (
            OpKind::VLeadingZeros {
                dst: xmm7,
                src: xmm9,
                mask: Some(k3),
                elem: VecElementType::I64,
                width: VecWidth::V128,
                zeroing: true,
            },
            &[0x62, 0xD2, 0xFD, 0x8B, 0x44, 0xF9][..],
        ),
        (
            OpKind::X86PermuteBytesWords {
                dst: zmm1,
                table1: zmm3,
                table2: None,
                indices: zmm2,
                mask: Some(k4),
                elem: VecElementType::I8,
                width: VecWidth::V512,
                overwrite_table: false,
                zeroing: true,
            },
            &[0x62, 0xF2, 0x6D, 0xCC, 0x8D, 0xCB][..],
        ),
        (
            OpKind::X86PermuteBytesWords {
                dst: zmm16,
                table1: zmm18,
                table2: None,
                indices: zmm17,
                mask: Some(k7),
                elem: VecElementType::I16,
                width: VecWidth::V512,
                overwrite_table: false,
                zeroing: false,
            },
            &[0x62, 0xA2, 0xF5, 0x47, 0x8D, 0xC2][..],
        ),
        (
            OpKind::X86PermuteBytesWords {
                dst: zmm1,
                table1: zmm2,
                table2: Some(zmm3),
                indices: zmm1,
                mask: Some(k4),
                elem: VecElementType::I8,
                width: VecWidth::V512,
                overwrite_table: false,
                zeroing: true,
            },
            &[0x62, 0xF2, 0x6D, 0xCC, 0x75, 0xCB][..],
        ),
        (
            OpKind::X86PermuteBytesWords {
                dst: ymm4,
                table1: ymm5,
                table2: Some(ymm6),
                indices: ymm4,
                mask: Some(k2),
                elem: VecElementType::I16,
                width: VecWidth::V256,
                overwrite_table: false,
                zeroing: false,
            },
            &[0x62, 0xF2, 0xD5, 0x2A, 0x75, 0xE6][..],
        ),
        (
            OpKind::X86PermuteBytesWords {
                dst: zmm1,
                table1: zmm1,
                table2: Some(zmm3),
                indices: zmm2,
                mask: Some(k4),
                elem: VecElementType::I8,
                width: VecWidth::V512,
                overwrite_table: true,
                zeroing: true,
            },
            &[0x62, 0xF2, 0x6D, 0xCC, 0x7D, 0xCB][..],
        ),
        (
            OpKind::X86PermuteBytesWords {
                dst: xmm7,
                table1: xmm7,
                table2: Some(xmm9),
                indices: xmm8,
                mask: Some(k3),
                elem: VecElementType::I16,
                width: VecWidth::V128,
                overwrite_table: true,
                zeroing: false,
            },
            &[0x62, 0xD2, 0xBD, 0x0B, 0x7D, 0xF9][..],
        ),
        (
            OpKind::VCompress {
                dst: zmm1,
                src: zmm2,
                mask: Some(k4),
                elem: VecElementType::I32,
                width: VecWidth::V512,
                zeroing: true,
            },
            &[0x62, 0xF2, 0x7D, 0xCC, 0x8B, 0xD1][..],
        ),
        (
            OpKind::VCompress {
                dst: zmm17,
                src: zmm18,
                mask: Some(k7),
                elem: VecElementType::I64,
                width: VecWidth::V512,
                zeroing: false,
            },
            &[0x62, 0xA2, 0xFD, 0x4F, 0x8B, 0xD1][..],
        ),
        (
            OpKind::VCompress {
                dst: ymm4,
                src: ymm6,
                mask: Some(k2),
                elem: VecElementType::F32,
                width: VecWidth::V256,
                zeroing: false,
            },
            &[0x62, 0xF2, 0x7D, 0x2A, 0x8A, 0xF4][..],
        ),
        (
            OpKind::VCompress {
                dst: xmm7,
                src: xmm9,
                mask: Some(k3),
                elem: VecElementType::F64,
                width: VecWidth::V128,
                zeroing: true,
            },
            &[0x62, 0x72, 0xFD, 0x8B, 0x8A, 0xCF][..],
        ),
        (
            OpKind::VExpand {
                dst: zmm1,
                src: zmm2,
                mask: Some(k4),
                elem: VecElementType::I32,
                width: VecWidth::V512,
                zeroing: true,
            },
            &[0x62, 0xF2, 0x7D, 0xCC, 0x89, 0xCA][..],
        ),
        (
            OpKind::VExpand {
                dst: zmm17,
                src: zmm18,
                mask: Some(k7),
                elem: VecElementType::I64,
                width: VecWidth::V512,
                zeroing: false,
            },
            &[0x62, 0xA2, 0xFD, 0x4F, 0x89, 0xCA][..],
        ),
        (
            OpKind::VExpand {
                dst: ymm4,
                src: ymm6,
                mask: Some(k2),
                elem: VecElementType::F32,
                width: VecWidth::V256,
                zeroing: false,
            },
            &[0x62, 0xF2, 0x7D, 0x2A, 0x88, 0xE6][..],
        ),
        (
            OpKind::VExpand {
                dst: xmm7,
                src: xmm9,
                mask: Some(k3),
                elem: VecElementType::F64,
                width: VecWidth::V128,
                zeroing: true,
            },
            &[0x62, 0xD2, 0xFD, 0x8B, 0x88, 0xF9][..],
        ),
        (
            OpKind::VCompress {
                dst: zmm1,
                src: zmm2,
                mask: Some(k4),
                elem: VecElementType::I8,
                width: VecWidth::V512,
                zeroing: true,
            },
            &[0x62, 0xF2, 0x7D, 0xCC, 0x63, 0xD1][..],
        ),
        (
            OpKind::VCompress {
                dst: zmm17,
                src: zmm18,
                mask: Some(k7),
                elem: VecElementType::I16,
                width: VecWidth::V512,
                zeroing: false,
            },
            &[0x62, 0xA2, 0xFD, 0x4F, 0x63, 0xD1][..],
        ),
        (
            OpKind::VExpand {
                dst: ymm4,
                src: ymm6,
                mask: Some(k2),
                elem: VecElementType::I8,
                width: VecWidth::V256,
                zeroing: false,
            },
            &[0x62, 0xF2, 0x7D, 0x2A, 0x62, 0xE6][..],
        ),
        (
            OpKind::VExpand {
                dst: xmm7,
                src: xmm9,
                mask: Some(k3),
                elem: VecElementType::I16,
                width: VecWidth::V128,
                zeroing: true,
            },
            &[0x62, 0xD2, 0xFD, 0x8B, 0x62, 0xF9][..],
        ),
        (
            OpKind::VDotProductBF16 {
                dst: zmm1,
                acc: zmm1,
                src1: zmm2,
                src2: zmm3,
                mask: Some(k4),
                width: VecWidth::V512,
                zeroing: true,
            },
            &[0x62, 0xF2, 0x6E, 0xCC, 0x52, 0xCB][..],
        ),
        (
            OpKind::VDotProductBF16 {
                dst: zmm16,
                acc: zmm16,
                src1: zmm17,
                src2: zmm18,
                mask: Some(k7),
                width: VecWidth::V256,
                zeroing: false,
            },
            &[0x62, 0xA2, 0x76, 0x27, 0x52, 0xC2][..],
        ),
        (
            OpKind::VDotProductBF16 {
                dst: xmm7,
                acc: xmm7,
                src1: xmm8,
                src2: xmm9,
                mask: Some(k3),
                width: VecWidth::V128,
                zeroing: true,
            },
            &[0x62, 0xD2, 0x3E, 0x8B, 0x52, 0xF9][..],
        ),
        (
            OpKind::VMultiplyAdd52 {
                dst: zmm1,
                acc: zmm1,
                src1: zmm2,
                src2: zmm3,
                mask: Some(k4),
                width: VecWidth::V512,
                high: false,
                zeroing: true,
            },
            &[0x62, 0xF2, 0xED, 0xCC, 0xB4, 0xCB][..],
        ),
        (
            OpKind::VMultiplyAdd52 {
                dst: zmm16,
                acc: zmm16,
                src1: zmm17,
                src2: zmm18,
                mask: Some(k7),
                width: VecWidth::V512,
                high: true,
                zeroing: false,
            },
            &[0x62, 0xA2, 0xF5, 0x47, 0xB5, 0xC2][..],
        ),
        (
            OpKind::VMultiplyAdd52 {
                dst: ymm4,
                acc: ymm4,
                src1: ymm5,
                src2: ymm6,
                mask: Some(k2),
                width: VecWidth::V256,
                high: false,
                zeroing: false,
            },
            &[0x62, 0xF2, 0xD5, 0x2A, 0xB4, 0xE6][..],
        ),
        (
            OpKind::VMultiplyAdd52 {
                dst: xmm7,
                acc: xmm7,
                src1: xmm8,
                src2: xmm9,
                mask: Some(k3),
                width: VecWidth::V128,
                high: true,
                zeroing: true,
            },
            &[0x62, 0xD2, 0xBD, 0x8B, 0xB5, 0xF9][..],
        ),
        (
            OpKind::VDotProduct {
                dst: zmm1,
                acc: zmm1,
                src1: zmm2,
                src2: zmm3,
                mask: Some(k4),
                src_elem: VecElementType::I8,
                acc_elem: VecElementType::I32,
                width: VecWidth::V512,
                src1_unsigned: true,
                saturate: false,
                zeroing: true,
            },
            &[0x62, 0xF2, 0x6D, 0xCC, 0x50, 0xCB][..],
        ),
        (
            OpKind::VDotProduct {
                dst: ymm4,
                acc: ymm4,
                src1: ymm5,
                src2: ymm6,
                mask: Some(k2),
                src_elem: VecElementType::I8,
                acc_elem: VecElementType::I32,
                width: VecWidth::V256,
                src1_unsigned: true,
                saturate: true,
                zeroing: false,
            },
            &[0x62, 0xF2, 0x55, 0x2A, 0x51, 0xE6][..],
        ),
        (
            OpKind::VDotProduct {
                dst: xmm7,
                acc: xmm7,
                src1: xmm8,
                src2: xmm9,
                mask: Some(k3),
                src_elem: VecElementType::I16,
                acc_elem: VecElementType::I32,
                width: VecWidth::V128,
                src1_unsigned: false,
                saturate: false,
                zeroing: true,
            },
            &[0x62, 0xD2, 0x3D, 0x8B, 0x52, 0xF9][..],
        ),
        (
            OpKind::VDotProduct {
                dst: zmm16,
                acc: zmm16,
                src1: zmm17,
                src2: zmm18,
                mask: Some(k7),
                src_elem: VecElementType::I16,
                acc_elem: VecElementType::I32,
                width: VecWidth::V512,
                src1_unsigned: false,
                saturate: true,
                zeroing: false,
            },
            &[0x62, 0xA2, 0x75, 0x47, 0x53, 0xC2][..],
        ),
        (
            OpKind::VShuffleBitQM {
                dst: k5,
                src: zmm3,
                indices: zmm2,
                mask: None,
                width: VecWidth::V512,
            },
            &[0x62, 0xF2, 0x65, 0x48, 0x8F, 0xEA][..],
        ),
        (
            OpKind::VShuffleBitQM {
                dst: k5,
                src: zmm3,
                indices: zmm2,
                mask: Some(VReg::Arch(ArchReg::X86(X86Reg::K(1)))),
                width: VecWidth::V512,
            },
            &[0x62, 0xF2, 0x65, 0x49, 0x8F, 0xEA][..],
        ),
        (
            OpKind::VPopcnt {
                dst: zmm1,
                src: zmm2,
                mask: Some(k4),
                elem: VecElementType::I8,
                width: VecWidth::V512,
                zeroing: true,
            },
            &[0x62, 0xF2, 0x7D, 0xCC, 0x54, 0xCA][..],
        ),
        (
            OpKind::VPopcnt {
                dst: zmm17,
                src: zmm18,
                mask: Some(k7),
                elem: VecElementType::I64,
                width: VecWidth::V512,
                zeroing: false,
            },
            &[0x62, 0xA2, 0xFD, 0x4F, 0x55, 0xCA][..],
        ),
        (
            OpKind::X86PackedShiftVariable {
                dst: zmm1,
                src: zmm2,
                count: zmm3,
                mask: None,
                width: VecWidth::V512,
                elem: VecElementType::I32,
                shift: ShiftOp::Lsl,
                zeroing: false,
            },
            &[0x62, 0xF2, 0x6D, 0x48, 0x47, 0xCB][..],
        ),
        (
            OpKind::X86PackedShiftVariable {
                dst: zmm1,
                src: zmm2,
                count: zmm3,
                mask: Some(k4),
                width: VecWidth::V512,
                elem: VecElementType::I32,
                shift: ShiftOp::Lsl,
                zeroing: true,
            },
            &[0x62, 0xF2, 0x6D, 0xCC, 0x47, 0xCB][..],
        ),
        (
            OpKind::X86PackedRotate {
                dst: zmm1,
                src: zmm2,
                count: Some(zmm3),
                mask: None,
                amount: 0,
                width: VecWidth::V512,
                elem: VecElementType::I32,
                left: true,
                zeroing: false,
            },
            &[0x62, 0xF2, 0x6D, 0x48, 0x15, 0xCB][..],
        ),
        (
            OpKind::X86PackedRotate {
                dst: zmm1,
                src: zmm2,
                count: Some(zmm3),
                mask: Some(k4),
                amount: 0,
                width: VecWidth::V512,
                elem: VecElementType::I32,
                left: true,
                zeroing: true,
            },
            &[0x62, 0xF2, 0x6D, 0xCC, 0x15, 0xCB][..],
        ),
        (
            OpKind::X86PackedRotate {
                dst: zmm17,
                src: zmm18,
                count: None,
                mask: None,
                amount: 7,
                width: VecWidth::V512,
                elem: VecElementType::I32,
                left: true,
                zeroing: false,
            },
            &[0x62, 0xB1, 0x75, 0x40, 0x72, 0xCA, 0x07][..],
        ),
        (
            OpKind::X86PackedRotate {
                dst: zmm1,
                src: zmm2,
                count: None,
                mask: Some(k4),
                amount: 7,
                width: VecWidth::V512,
                elem: VecElementType::I32,
                left: true,
                zeroing: true,
            },
            &[0x62, 0xF1, 0x75, 0xCC, 0x72, 0xCA, 0x07][..],
        ),
        (
            OpKind::X86PackedRotate {
                dst: zmm17,
                src: zmm18,
                count: None,
                mask: None,
                amount: 63,
                width: VecWidth::V512,
                elem: VecElementType::I64,
                left: false,
                zeroing: false,
            },
            &[0x62, 0xB1, 0xF5, 0x40, 0x72, 0xC2, 0x3F][..],
        ),
        (
            OpKind::X86TernaryLogic {
                dst: zmm1,
                src1: zmm1,
                src2: zmm2,
                src3: zmm3,
                mask: None,
                imm: 0x96,
                width: VecWidth::V512,
                elem: VecElementType::I32,
                zeroing: false,
            },
            &[0x62, 0xF3, 0x6D, 0x48, 0x25, 0xCB, 0x96][..],
        ),
        (
            OpKind::X86TernaryLogic {
                dst: zmm1,
                src1: zmm1,
                src2: zmm2,
                src3: zmm3,
                mask: Some(k4),
                imm: 0x96,
                width: VecWidth::V512,
                elem: VecElementType::I32,
                zeroing: true,
            },
            &[0x62, 0xF3, 0x6D, 0xCC, 0x25, 0xCB, 0x96][..],
        ),
        (
            OpKind::X86TernaryLogic {
                dst: zmm16,
                src1: zmm16,
                src2: zmm17,
                src3: zmm18,
                mask: Some(k7),
                imm: 0xE4,
                width: VecWidth::V256,
                elem: VecElementType::I64,
                zeroing: false,
            },
            &[0x62, 0xA3, 0xF5, 0x27, 0x25, 0xC2, 0xE4][..],
        ),
        (
            OpKind::X86PackedFunnelShift {
                dst: zmm1,
                src: zmm2,
                fill: zmm3,
                count: None,
                mask: None,
                amount: 7,
                width: VecWidth::V512,
                elem: VecElementType::I32,
                left: true,
                zeroing: false,
            },
            &[0x62, 0xF3, 0x6D, 0x48, 0x71, 0xCB, 0x07][..],
        ),
        (
            OpKind::X86PackedFunnelShift {
                dst: zmm1,
                src: zmm2,
                fill: zmm3,
                count: None,
                mask: Some(k4),
                amount: 7,
                width: VecWidth::V512,
                elem: VecElementType::I32,
                left: true,
                zeroing: true,
            },
            &[0x62, 0xF3, 0x6D, 0xCC, 0x71, 0xCB, 0x07][..],
        ),
        (
            OpKind::X86PackedFunnelShift {
                dst: zmm1,
                src: zmm1,
                fill: zmm2,
                count: Some(zmm3),
                mask: None,
                amount: 0,
                width: VecWidth::V512,
                elem: VecElementType::I32,
                left: true,
                zeroing: false,
            },
            &[0x62, 0xF2, 0x6D, 0x48, 0x71, 0xCB][..],
        ),
        (
            OpKind::X86PackedFunnelShift {
                dst: zmm1,
                src: zmm1,
                fill: zmm2,
                count: Some(zmm3),
                mask: Some(k4),
                amount: 0,
                width: VecWidth::V512,
                elem: VecElementType::I32,
                left: true,
                zeroing: true,
            },
            &[0x62, 0xF2, 0x6D, 0xCC, 0x71, 0xCB][..],
        ),
        (
            OpKind::X86MultiShiftQB {
                dst: zmm1,
                control: zmm2,
                source: zmm3,
                mask: None,
                width: VecWidth::V512,
                zeroing: false,
            },
            &[0x62, 0xF2, 0xED, 0x48, 0x83, 0xCB][..],
        ),
        (
            OpKind::X86MultiShiftQB {
                dst: zmm1,
                control: zmm2,
                source: zmm3,
                mask: Some(k4),
                width: VecWidth::V512,
                zeroing: true,
            },
            &[0x62, 0xF2, 0xED, 0xCC, 0x83, 0xCB][..],
        ),
    ];
    for (op, expected) in cases {
        let mut code = CodeBuffer::new();
        lowerer
            .try_lower(&op, &mut code)
            .expect("recognized EVEX bit-manipulation op")
            .expect("lower EVEX bit-manipulation op");
        assert_eq!(code.as_slice(), expected, "{op:?}");
    }
}

#[test]
fn lower_avx10_2_vmpsadbw_emits_f3_w0_masks_and_rejects_malformed_shapes() {
    let lowerer = Avx10Lowerer::new();
    let xmm = |n| VReg::Arch(ArchReg::X86(X86Reg::Xmm(n)));
    let ymm = |n| VReg::Arch(ArchReg::X86(X86Reg::Ymm(n)));
    let zmm = |n| VReg::Arch(ArchReg::X86(X86Reg::Zmm(n)));
    let k = |n| VReg::Arch(ArchReg::X86(X86Reg::K(n)));
    let op = |dst, src1, src2, mask, width, imm, zeroing| OpKind::VMpsadbw {
        dst,
        src1,
        src2,
        mask,
        width,
        imm,
        zeroing,
    };

    for (kind, expected) in [
        (
            op(
                zmm(16),
                zmm(17),
                zmm(18),
                Some(k(3)),
                VecWidth::V512,
                0x3F,
                true,
            ),
            &[0x62, 0xA3, 0x76, 0xC3, 0x42, 0xC2, 0x3F][..],
        ),
        (
            op(
                xmm(9),
                xmm(10),
                xmm(11),
                Some(k(2)),
                VecWidth::V128,
                0xE7,
                false,
            ),
            &[0x62, 0x53, 0x2E, 0x0A, 0x42, 0xCB, 0xE7][..],
        ),
        (
            op(ymm(4), ymm(5), ymm(6), None, VecWidth::V256, 0x38, false),
            &[0x62, 0xF3, 0x56, 0x28, 0x42, 0xE6, 0x38][..],
        ),
    ] {
        let mut code = CodeBuffer::new();
        lowerer
            .try_lower(&kind, &mut code)
            .expect("VMPSADBW must be recognized")
            .unwrap();
        assert_eq!(code.as_slice(), expected, "{kind:?}");
    }

    for malformed in [
        op(xmm(1), xmm(2), xmm(3), None, VecWidth::V64, 0, false),
        op(xmm(1), xmm(2), xmm(3), None, VecWidth::V128, 0, true),
        op(ymm(1), ymm(2), ymm(3), None, VecWidth::V128, 0, false),
        op(xmm(32), xmm(2), xmm(3), None, VecWidth::V128, 0, false),
        op(xmm(1), xmm(2), xmm(3), Some(k(0)), VecWidth::V128, 0, false),
        op(
            xmm(1),
            xmm(2),
            xmm(3),
            Some(VReg::Arch(ArchReg::X86(X86Reg::Rax))),
            VecWidth::V128,
            0,
            false,
        ),
    ] {
        let mut code = CodeBuffer::new();
        assert!(matches!(
            lowerer.try_lower(&malformed, &mut code).unwrap(),
            Err(LowerError::InvalidRegister(_) | LowerError::UnsupportedOperation(_))
        ));
        assert!(code.as_slice().is_empty());
    }
}
