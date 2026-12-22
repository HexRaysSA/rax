//! AVX10 integer, narrowing and cryptographic lowering tests.

use super::*;

#[test]
fn test_evex_encode_vpdpbusd() {
    let mut code = CodeBuffer::new();

    // VPDPBUSD zmm1, zmm2, zmm3 should be: 62 F2 6D 48 50 CB
    {
        let mut enc = EvexEncoder::new(&mut code);
        enc.emit_evex(
            2,     // map 0F38
            1,     // pp = 66
            false, // W = 0
            VecWidth::V512,
            1, // zmm1
            2, // zmm2
            3, // zmm3
            0,
            false,
        );
        enc.emit_opcode(0x50);
        enc.emit_modrm_rr(1, 3);
    }

    let bytes = code.as_slice();
    assert_eq!(bytes.len(), 6);
    assert_eq!(bytes[0], 0x62); // EVEX prefix
    assert_eq!(bytes[4], 0x50); // opcode
    assert_eq!(bytes[5], 0xCB); // ModR/M: 11 001 011
}

#[test]
fn test_lower_vdotproduct() {
    let lowerer = Avx10Lowerer::new();
    let mut code = CodeBuffer::new();

    let op = OpKind::VDotProduct {
        dst: VReg::Arch(ArchReg::X86(X86Reg::Zmm(1))),
        acc: VReg::Arch(ArchReg::X86(X86Reg::Zmm(1))),
        src1: VReg::Arch(ArchReg::X86(X86Reg::Zmm(2))),
        src2: VReg::Arch(ArchReg::X86(X86Reg::Zmm(3))),
        mask: None,
        src_elem: VecElementType::I8,
        acc_elem: VecElementType::I32,
        width: VecWidth::V512,
        src1_unsigned: true,
        saturate: false,
        zeroing: false,
    };

    let result = lowerer.try_lower(&op, &mut code);
    assert!(result.is_some());
    assert!(result.unwrap().is_ok());
    assert!(code.len() > 0);
}

#[test]
fn vdotproduct_lowering_rejects_non_vnni_accumulator_shapes() {
    let lowerer = Avx10Lowerer::new();
    for (acc, acc_elem) in [
        (
            VReg::Arch(ArchReg::X86(X86Reg::Zmm(4))),
            VecElementType::I32,
        ),
        (
            VReg::Arch(ArchReg::X86(X86Reg::Zmm(1))),
            VecElementType::I16,
        ),
    ] {
        let mut code = CodeBuffer::new();
        let op = OpKind::VDotProduct {
            dst: VReg::Arch(ArchReg::X86(X86Reg::Zmm(1))),
            acc,
            src1: VReg::Arch(ArchReg::X86(X86Reg::Zmm(2))),
            src2: VReg::Arch(ArchReg::X86(X86Reg::Zmm(3))),
            mask: None,
            src_elem: VecElementType::I8,
            acc_elem,
            width: VecWidth::V512,
            src1_unsigned: true,
            saturate: true,
            zeroing: false,
        };
        let result = lowerer.try_lower(&op, &mut code).unwrap();
        assert!(matches!(result, Err(LowerError::UnsupportedOperation(_))));
        assert_eq!(code.len(), 0);
    }

    let mut code = CodeBuffer::new();
    let invalid_signedness = OpKind::VDotProduct {
        dst: VReg::Arch(ArchReg::X86(X86Reg::Zmm(1))),
        acc: VReg::Arch(ArchReg::X86(X86Reg::Zmm(1))),
        src1: VReg::Arch(ArchReg::X86(X86Reg::Zmm(2))),
        src2: VReg::Arch(ArchReg::X86(X86Reg::Zmm(3))),
        mask: None,
        src_elem: VecElementType::I16,
        acc_elem: VecElementType::I32,
        width: VecWidth::V512,
        src1_unsigned: true,
        saturate: false,
        zeroing: false,
    };
    let result = lowerer.try_lower(&invalid_signedness, &mut code).unwrap();
    assert!(matches!(result, Err(LowerError::UnsupportedOperation(_))));
    assert_eq!(code.len(), 0);

    for invalid_mask_shape in [
        OpKind::VDotProduct {
            dst: VReg::Arch(ArchReg::X86(X86Reg::Zmm(1))),
            acc: VReg::Arch(ArchReg::X86(X86Reg::Zmm(1))),
            src1: VReg::Arch(ArchReg::X86(X86Reg::Zmm(2))),
            src2: VReg::Arch(ArchReg::X86(X86Reg::Zmm(3))),
            mask: None,
            src_elem: VecElementType::I8,
            acc_elem: VecElementType::I32,
            width: VecWidth::V512,
            src1_unsigned: true,
            saturate: false,
            zeroing: true,
        },
        OpKind::VDotProduct {
            dst: VReg::Arch(ArchReg::X86(X86Reg::Zmm(1))),
            acc: VReg::Arch(ArchReg::X86(X86Reg::Zmm(1))),
            src1: VReg::Arch(ArchReg::X86(X86Reg::Zmm(2))),
            src2: VReg::Arch(ArchReg::X86(X86Reg::Zmm(3))),
            mask: Some(VReg::Arch(ArchReg::X86(X86Reg::K(0)))),
            src_elem: VecElementType::I8,
            acc_elem: VecElementType::I32,
            width: VecWidth::V512,
            src1_unsigned: true,
            saturate: false,
            zeroing: false,
        },
        OpKind::VDotProduct {
            dst: VReg::Arch(ArchReg::X86(X86Reg::Zmm(1))),
            acc: VReg::Arch(ArchReg::X86(X86Reg::Zmm(1))),
            src1: VReg::Arch(ArchReg::X86(X86Reg::Zmm(2))),
            src2: VReg::Arch(ArchReg::X86(X86Reg::Zmm(3))),
            mask: None,
            src_elem: VecElementType::I8,
            acc_elem: VecElementType::I32,
            width: VecWidth::V64,
            src1_unsigned: true,
            saturate: false,
            zeroing: false,
        },
    ] {
        let mut code = CodeBuffer::new();
        let result = lowerer.try_lower(&invalid_mask_shape, &mut code).unwrap();
        assert!(result.is_err(), "accepted malformed {invalid_mask_shape:?}");
        assert_eq!(code.len(), 0);
    }
}

#[test]
fn destructive_avx_accumulators_must_alias_destinations() {
    let lowerer = Avx10Lowerer::new();
    let zmm1 = VReg::Arch(ArchReg::X86(X86Reg::Zmm(1)));
    let zmm2 = VReg::Arch(ArchReg::X86(X86Reg::Zmm(2)));
    let zmm3 = VReg::Arch(ArchReg::X86(X86Reg::Zmm(3)));
    let zmm4 = VReg::Arch(ArchReg::X86(X86Reg::Zmm(4)));
    for op in [
        OpKind::VMultiplyAdd52 {
            dst: zmm1,
            acc: zmm4,
            src1: zmm2,
            src2: zmm3,
            mask: None,
            width: VecWidth::V512,
            high: false,
            zeroing: false,
        },
        OpKind::VDotProductBF16 {
            dst: zmm1,
            acc: zmm4,
            src1: zmm2,
            src2: zmm3,
            mask: None,
            width: VecWidth::V512,
            zeroing: false,
        },
        OpKind::VDotProductExt {
            dst: zmm1,
            acc: zmm4,
            src1: zmm2,
            src2: zmm3,
            mask: None,
            src_elem: VecElementType::I8,
            acc_elem: VecElementType::I32,
            width: VecWidth::V512,
            src1_signed: true,
            src2_signed: true,
            saturate: false,
            zeroing: false,
        },
    ] {
        let mut code = CodeBuffer::new();
        let error = lowerer
            .try_lower(&op, &mut code)
            .expect("recognized destructive AVX op")
            .expect_err("non-aliased accumulator must be rejected");
        assert!(matches!(error, LowerError::UnsupportedOperation(_)));
        assert_eq!(code.len(), 0, "rejection emitted partial code for {op:?}");
    }
}

#[test]
fn vpmadd52_lowering_rejects_malformed_mask_and_width_shapes() {
    let lowerer = Avx10Lowerer::new();
    let zmm1 = VReg::Arch(ArchReg::X86(X86Reg::Zmm(1)));
    let zmm2 = VReg::Arch(ArchReg::X86(X86Reg::Zmm(2)));
    let zmm3 = VReg::Arch(ArchReg::X86(X86Reg::Zmm(3)));
    for invalid in [
        OpKind::VMultiplyAdd52 {
            dst: zmm1,
            acc: zmm1,
            src1: zmm2,
            src2: zmm3,
            mask: None,
            width: VecWidth::V512,
            high: false,
            zeroing: true,
        },
        OpKind::VMultiplyAdd52 {
            dst: zmm1,
            acc: zmm1,
            src1: zmm2,
            src2: zmm3,
            mask: Some(VReg::Arch(ArchReg::X86(X86Reg::K(0)))),
            width: VecWidth::V512,
            high: false,
            zeroing: false,
        },
        OpKind::VMultiplyAdd52 {
            dst: zmm1,
            acc: zmm1,
            src1: zmm2,
            src2: zmm3,
            mask: None,
            width: VecWidth::V64,
            high: true,
            zeroing: false,
        },
    ] {
        let mut code = CodeBuffer::new();
        let result = lowerer.try_lower(&invalid, &mut code).unwrap();
        assert!(result.is_err(), "accepted malformed {invalid:?}");
        assert_eq!(code.len(), 0, "rejection emitted partial code");
    }
}

#[test]
fn vdpbf16ps_lowering_rejects_malformed_mask_and_width_shapes() {
    let lowerer = Avx10Lowerer::new();
    let zmm1 = VReg::Arch(ArchReg::X86(X86Reg::Zmm(1)));
    let zmm2 = VReg::Arch(ArchReg::X86(X86Reg::Zmm(2)));
    let zmm3 = VReg::Arch(ArchReg::X86(X86Reg::Zmm(3)));
    for (mask, width, zeroing) in [
        (None, VecWidth::V512, true),
        (
            Some(VReg::Arch(ArchReg::X86(X86Reg::K(0)))),
            VecWidth::V512,
            false,
        ),
        (None, VecWidth::V64, false),
    ] {
        let invalid = OpKind::VDotProductBF16 {
            dst: zmm1,
            acc: zmm1,
            src1: zmm2,
            src2: zmm3,
            mask,
            width,
            zeroing,
        };
        let mut code = CodeBuffer::new();
        let result = lowerer.try_lower(&invalid, &mut code).unwrap();
        assert!(result.is_err(), "accepted malformed {invalid:?}");
        assert_eq!(code.len(), 0);
    }
}

#[test]
fn vcvtfp32tobf16_lowering_rejects_malformed_mask_and_width_shapes() {
    let lowerer = Avx10Lowerer::new();
    let zmm1 = VReg::Arch(ArchReg::X86(X86Reg::Zmm(1)));
    let zmm2 = VReg::Arch(ArchReg::X86(X86Reg::Zmm(2)));
    for (mask, width, zeroing) in [
        (None, VecWidth::V512, true),
        (
            Some(VReg::Arch(ArchReg::X86(X86Reg::K(0)))),
            VecWidth::V512,
            false,
        ),
        (None, VecWidth::V64, false),
    ] {
        let invalid = OpKind::VCvtFP32ToBF16 {
            dst: zmm1,
            src1: zmm2,
            src2: None,
            mask,
            width,
            zeroing,
        };
        let mut code = CodeBuffer::new();
        let result = lowerer.try_lower(&invalid, &mut code).unwrap();
        assert!(result.is_err(), "accepted malformed {invalid:?}");
        assert_eq!(code.len(), 0);
    }
}

#[test]
fn vfp16_lowering_rejects_malformed_mask_width_and_operation_shapes() {
    let lowerer = Avx10Lowerer::new();
    let zmm1 = VReg::Arch(ArchReg::X86(X86Reg::Zmm(1)));
    let zmm2 = VReg::Arch(ArchReg::X86(X86Reg::Zmm(2)));
    let zmm3 = VReg::Arch(ArchReg::X86(X86Reg::Zmm(3)));
    for (mask, op, width, zeroing) in [
        (None, Avx10FP16Op::Add, VecWidth::V512, true),
        (
            Some(VReg::Arch(ArchReg::X86(X86Reg::K(0)))),
            Avx10FP16Op::Mul,
            VecWidth::V512,
            false,
        ),
        (None, Avx10FP16Op::Div, VecWidth::V64, false),
        (None, Avx10FP16Op::Sqrt, VecWidth::V512, false),
    ] {
        let invalid = OpKind::VFP16Arith {
            dst: zmm1,
            src1: zmm2,
            src2: zmm3,
            mask,
            op,
            round: FpRoundMode::Dynamic,
            width,
            lanes: width.lanes(VecElementType::F16) as u8,
            zeroing,
        };
        let mut code = CodeBuffer::new();
        let result = lowerer.try_lower(&invalid, &mut code).unwrap();
        assert!(result.is_err(), "accepted malformed {invalid:?}");
        assert_eq!(code.len(), 0);
    }

    let scalar = OpKind::VFP16Arith {
        dst: VReg::Arch(ArchReg::X86(X86Reg::Xmm(1))),
        src1: VReg::Arch(ArchReg::X86(X86Reg::Xmm(2))),
        src2: VReg::Arch(ArchReg::X86(X86Reg::Xmm(3))),
        mask: None,
        op: Avx10FP16Op::Div,
        round: FpRoundMode::Dynamic,
        width: VecWidth::V128,
        lanes: 1,
        zeroing: false,
    };
    let mut code = CodeBuffer::new();
    assert!(lowerer.try_lower(&scalar, &mut code).unwrap().is_err());
    assert_eq!(code.len(), 0);
}

#[test]
fn vpconflict_lowering_rejects_malformed_shapes() {
    let lowerer = Avx10Lowerer::new();
    let zmm1 = VReg::Arch(ArchReg::X86(X86Reg::Zmm(1)));
    let zmm2 = VReg::Arch(ArchReg::X86(X86Reg::Zmm(2)));
    for (mask, elem, width, zeroing) in [
        (None, VecElementType::I32, VecWidth::V512, true),
        (
            Some(VReg::Arch(ArchReg::X86(X86Reg::K(0)))),
            VecElementType::I32,
            VecWidth::V512,
            false,
        ),
        (None, VecElementType::I16, VecWidth::V512, false),
        (None, VecElementType::I64, VecWidth::V64, false),
    ] {
        let invalid = OpKind::VConflict {
            dst: zmm1,
            src: zmm2,
            mask,
            elem,
            width,
            zeroing,
        };
        let mut code = CodeBuffer::new();
        let result = lowerer.try_lower(&invalid, &mut code).unwrap();
        assert!(result.is_err(), "accepted malformed {invalid:?}");
        assert_eq!(code.len(), 0);
    }
}

#[test]
fn vplzcnt_lowering_rejects_malformed_shapes() {
    let lowerer = Avx10Lowerer::new();
    let zmm1 = VReg::Arch(ArchReg::X86(X86Reg::Zmm(1)));
    let zmm2 = VReg::Arch(ArchReg::X86(X86Reg::Zmm(2)));
    for (mask, elem, width, zeroing) in [
        (None, VecElementType::I32, VecWidth::V512, true),
        (
            Some(VReg::Arch(ArchReg::X86(X86Reg::K(0)))),
            VecElementType::I32,
            VecWidth::V512,
            false,
        ),
        (None, VecElementType::I16, VecWidth::V512, false),
        (None, VecElementType::I64, VecWidth::V64, false),
    ] {
        let invalid = OpKind::VLeadingZeros {
            dst: zmm1,
            src: zmm2,
            mask,
            elem,
            width,
            zeroing,
        };
        let mut code = CodeBuffer::new();
        let result = lowerer.try_lower(&invalid, &mut code).unwrap();
        assert!(result.is_err(), "accepted malformed {invalid:?}");
        assert_eq!(code.len(), 0);
    }

    let invalid_register = OpKind::VLeadingZeros {
        dst: VReg::Arch(ArchReg::X86(X86Reg::Zmm(32))),
        src: zmm2,
        mask: None,
        elem: VecElementType::I32,
        width: VecWidth::V512,
        zeroing: false,
    };
    let mut code = CodeBuffer::new();
    let result = lowerer.try_lower(&invalid_register, &mut code).unwrap();
    assert!(result.is_err(), "accepted malformed {invalid_register:?}");
    assert_eq!(code.len(), 0);
}

#[test]
fn x86_permute_bytes_words_lowering_rejects_malformed_shapes() {
    let lowerer = Avx10Lowerer::new();
    let zmm1 = VReg::Arch(ArchReg::X86(X86Reg::Zmm(1)));
    let zmm2 = VReg::Arch(ArchReg::X86(X86Reg::Zmm(2)));
    let zmm3 = VReg::Arch(ArchReg::X86(X86Reg::Zmm(3)));
    for invalid in [
        OpKind::X86PermuteBytesWords {
            dst: zmm1,
            table1: zmm2,
            table2: None,
            indices: zmm3,
            mask: None,
            elem: VecElementType::I8,
            width: VecWidth::V512,
            overwrite_table: false,
            zeroing: true,
        },
        OpKind::X86PermuteBytesWords {
            dst: zmm1,
            table1: zmm2,
            table2: None,
            indices: zmm3,
            mask: Some(VReg::Arch(ArchReg::X86(X86Reg::K(0)))),
            elem: VecElementType::I8,
            width: VecWidth::V512,
            overwrite_table: false,
            zeroing: false,
        },
        OpKind::X86PermuteBytesWords {
            dst: zmm1,
            table1: zmm2,
            table2: None,
            indices: zmm3,
            mask: None,
            elem: VecElementType::I32,
            width: VecWidth::V512,
            overwrite_table: false,
            zeroing: false,
        },
        OpKind::X86PermuteBytesWords {
            dst: zmm1,
            table1: zmm2,
            table2: None,
            indices: zmm3,
            mask: None,
            elem: VecElementType::I8,
            width: VecWidth::V64,
            overwrite_table: false,
            zeroing: false,
        },
        OpKind::X86PermuteBytesWords {
            dst: zmm1,
            table1: zmm2,
            table2: Some(zmm3),
            indices: zmm2,
            mask: None,
            elem: VecElementType::I8,
            width: VecWidth::V512,
            overwrite_table: false,
            zeroing: false,
        },
        OpKind::X86PermuteBytesWords {
            dst: zmm1,
            table1: zmm2,
            table2: Some(zmm3),
            indices: zmm3,
            mask: None,
            elem: VecElementType::I8,
            width: VecWidth::V512,
            overwrite_table: true,
            zeroing: false,
        },
    ] {
        let mut code = CodeBuffer::new();
        let result = lowerer.try_lower(&invalid, &mut code).unwrap();
        assert!(result.is_err(), "accepted malformed {invalid:?}");
        assert_eq!(code.len(), 0);
    }
}

#[test]
fn compress_expand_lowering_rejects_malformed_shapes() {
    let lowerer = Avx10Lowerer::new();
    let zmm1 = VReg::Arch(ArchReg::X86(X86Reg::Zmm(1)));
    let zmm2 = VReg::Arch(ArchReg::X86(X86Reg::Zmm(2)));
    for invalid in [
        OpKind::VCompress {
            dst: zmm1,
            src: zmm2,
            mask: None,
            elem: VecElementType::I32,
            width: VecWidth::V512,
            zeroing: true,
        },
        OpKind::VExpand {
            dst: zmm1,
            src: zmm2,
            mask: Some(VReg::Arch(ArchReg::X86(X86Reg::K(0)))),
            elem: VecElementType::I64,
            width: VecWidth::V512,
            zeroing: false,
        },
        OpKind::VCompress {
            dst: zmm1,
            src: zmm2,
            mask: None,
            elem: VecElementType::F16,
            width: VecWidth::V512,
            zeroing: false,
        },
        OpKind::VExpand {
            dst: zmm1,
            src: zmm2,
            mask: None,
            elem: VecElementType::F32,
            width: VecWidth::V64,
            zeroing: false,
        },
    ] {
        let mut code = CodeBuffer::new();
        let result = lowerer.try_lower(&invalid, &mut code).unwrap();
        assert!(result.is_err(), "accepted malformed {invalid:?}");
        assert_eq!(code.len(), 0);
    }
}

#[test]
fn x86_integer_narrow_lowering_covers_all_modes_ratios_and_rejects_malformed_shapes() {
    let lowerer = Avx10Lowerer::new();
    let zmm2 = VReg::Arch(ArchReg::X86(X86Reg::Zmm(2)));
    let k4 = VReg::Arch(ArchReg::X86(X86Reg::K(4)));
    for (mode, high) in [
        (X86NarrowMode::UnsignedSaturate, 0x10u8),
        (X86NarrowMode::SignedSaturate, 0x20),
        (X86NarrowMode::Truncate, 0x30),
    ] {
        for (low, src_elem, dst_elem, wide_dst) in [
            (0u8, VecElementType::I16, VecElementType::I8, true),
            (1, VecElementType::I32, VecElementType::I8, false),
            (2, VecElementType::I64, VecElementType::I8, false),
            (3, VecElementType::I32, VecElementType::I16, true),
            (4, VecElementType::I64, VecElementType::I16, false),
            (5, VecElementType::I64, VecElementType::I32, true),
        ] {
            let dst = VReg::Arch(ArchReg::X86(if wide_dst {
                X86Reg::Ymm(1)
            } else {
                X86Reg::Xmm(1)
            }));
            let op = OpKind::X86NarrowInt {
                dst,
                src: zmm2,
                mask: Some(k4),
                src_elem,
                dst_elem,
                width: VecWidth::V512,
                mode,
                zeroing: true,
            };
            let mut code = CodeBuffer::new();
            lowerer.try_lower(&op, &mut code).unwrap().unwrap();
            assert_eq!(code.as_slice(), &[0x62, 0xF2, 0x7E, 0xCC, high | low, 0xD1]);
        }
    }

    let xmm1 = VReg::Arch(ArchReg::X86(X86Reg::Xmm(1)));
    for invalid in [
        OpKind::X86NarrowInt {
            dst: xmm1,
            src: zmm2,
            mask: None,
            src_elem: VecElementType::I32,
            dst_elem: VecElementType::I8,
            width: VecWidth::V512,
            mode: X86NarrowMode::Truncate,
            zeroing: true,
        },
        OpKind::X86NarrowInt {
            dst: xmm1,
            src: zmm2,
            mask: Some(VReg::Arch(ArchReg::X86(X86Reg::K(0)))),
            src_elem: VecElementType::I32,
            dst_elem: VecElementType::I8,
            width: VecWidth::V512,
            mode: X86NarrowMode::Truncate,
            zeroing: false,
        },
        OpKind::X86NarrowInt {
            dst: xmm1,
            src: zmm2,
            mask: None,
            src_elem: VecElementType::I16,
            dst_elem: VecElementType::I32,
            width: VecWidth::V512,
            mode: X86NarrowMode::Truncate,
            zeroing: false,
        },
        OpKind::X86NarrowInt {
            dst: xmm1,
            src: zmm2,
            mask: None,
            src_elem: VecElementType::I64,
            dst_elem: VecElementType::I32,
            width: VecWidth::V64,
            mode: X86NarrowMode::Truncate,
            zeroing: false,
        },
        OpKind::X86NarrowInt {
            dst: xmm1,
            src: zmm2,
            mask: None,
            src_elem: VecElementType::I16,
            dst_elem: VecElementType::I8,
            width: VecWidth::V512,
            mode: X86NarrowMode::Truncate,
            zeroing: false,
        },
    ] {
        let mut code = CodeBuffer::new();
        let result = lowerer.try_lower(&invalid, &mut code).unwrap();
        assert!(result.is_err(), "accepted malformed {invalid:?}");
        assert_eq!(code.len(), 0);
    }
}

#[test]
fn x86_aes_lowering_covers_round_unary_keygen_vex_evex_and_malformed_shapes() {
    let lowerer = Avx10Lowerer::new();
    let xmm = |n| VReg::Arch(ArchReg::X86(X86Reg::Xmm(n)));
    let ymm = |n| VReg::Arch(ArchReg::X86(X86Reg::Ymm(n)));
    let zmm = |n| VReg::Arch(ArchReg::X86(X86Reg::Zmm(n)));
    for (op, expected) in [
        (
            OpKind::X86Aes {
                dst: zmm(16),
                src1: zmm(17),
                src2: Some(zmm(18)),
                width: VecWidth::V512,
                op: X86AesOp::Enc,
                imm: 0,
            },
            &[0x62, 0xA2, 0x75, 0x40, 0xDC, 0xC2][..],
        ),
        (
            OpKind::X86Aes {
                dst: zmm(1),
                src1: zmm(2),
                src2: Some(zmm(3)),
                width: VecWidth::V512,
                op: X86AesOp::EncLast,
                imm: 0,
            },
            &[0x62, 0xF2, 0x6D, 0x48, 0xDD, 0xCB][..],
        ),
        (
            OpKind::X86Aes {
                dst: ymm(4),
                src1: ymm(5),
                src2: Some(ymm(6)),
                width: VecWidth::V256,
                op: X86AesOp::Dec,
                imm: 0,
            },
            &[0xC4, 0xE2, 0x55, 0xDE, 0xE6][..],
        ),
        (
            OpKind::X86Aes {
                dst: xmm(7),
                src1: xmm(8),
                src2: Some(xmm(9)),
                width: VecWidth::V128,
                op: X86AesOp::DecLast,
                imm: 0,
            },
            &[0xC4, 0xC2, 0x39, 0xDF, 0xF9][..],
        ),
        (
            OpKind::X86Aes {
                dst: xmm(16),
                src1: xmm(17),
                src2: Some(xmm(18)),
                width: VecWidth::V128,
                op: X86AesOp::Enc,
                imm: 0,
            },
            &[0x62, 0xA2, 0x75, 0x00, 0xDC, 0xC2][..],
        ),
        (
            OpKind::X86Aes {
                dst: xmm(9),
                src1: xmm(8),
                src2: None,
                width: VecWidth::V128,
                op: X86AesOp::InvMixColumns,
                imm: 0,
            },
            &[0xC4, 0x42, 0x79, 0xDB, 0xC8][..],
        ),
        (
            OpKind::X86Aes {
                dst: xmm(11),
                src1: xmm(10),
                src2: None,
                width: VecWidth::V128,
                op: X86AesOp::KeygenAssist,
                imm: 0x5A,
            },
            &[0xC4, 0x43, 0x79, 0xDF, 0xDA, 0x5A][..],
        ),
    ] {
        let mut code = CodeBuffer::new();
        lowerer.try_lower(&op, &mut code).unwrap().unwrap();
        assert_eq!(code.as_slice(), expected, "{op:?}");
    }

    for invalid in [
        OpKind::X86Aes {
            dst: zmm(1),
            src1: zmm(2),
            src2: None,
            width: VecWidth::V512,
            op: X86AesOp::Enc,
            imm: 0,
        },
        OpKind::X86Aes {
            dst: zmm(1),
            src1: zmm(2),
            src2: Some(zmm(3)),
            width: VecWidth::V512,
            op: X86AesOp::Dec,
            imm: 1,
        },
        OpKind::X86Aes {
            dst: xmm(1),
            src1: xmm(2),
            src2: Some(xmm(3)),
            width: VecWidth::V128,
            op: X86AesOp::InvMixColumns,
            imm: 0,
        },
        OpKind::X86Aes {
            dst: xmm(16),
            src1: xmm(2),
            src2: None,
            width: VecWidth::V128,
            op: X86AesOp::KeygenAssist,
            imm: 0,
        },
        OpKind::X86Aes {
            dst: ymm(1),
            src1: ymm(2),
            src2: None,
            width: VecWidth::V256,
            op: X86AesOp::InvMixColumns,
            imm: 0,
        },
        OpKind::X86Aes {
            dst: xmm(1),
            src1: xmm(2),
            src2: Some(xmm(3)),
            width: VecWidth::V64,
            op: X86AesOp::EncLast,
            imm: 0,
        },
    ] {
        let mut code = CodeBuffer::new();
        let result = lowerer.try_lower(&invalid, &mut code).unwrap();
        assert!(result.is_err(), "accepted malformed {invalid:?}");
        assert_eq!(code.len(), 0);
    }
}

#[test]
fn x86_sha512_lowering_covers_all_mixed_width_forms_and_rejects_malformed_shapes() {
    let lowerer = Avx10Lowerer::new();
    let xmm = |n| VReg::Arch(ArchReg::X86(X86Reg::Xmm(n)));
    let ymm = |n| VReg::Arch(ArchReg::X86(X86Reg::Ymm(n)));
    for (op, expected) in [
        (
            OpKind::X86Sha512Msg1 {
                dst: ymm(9),
                src: xmm(10),
            },
            &[0xC4, 0x42, 0x7F, 0xCC, 0xCA][..],
        ),
        (
            OpKind::X86Sha512Msg2 {
                dst: ymm(3),
                src: ymm(4),
            },
            &[0xC4, 0xE2, 0x7F, 0xCD, 0xDC][..],
        ),
        (
            OpKind::X86Sha512Rounds2 {
                dst: ymm(9),
                state: ymm(11),
                wk: xmm(10),
            },
            &[0xC4, 0x42, 0x27, 0xCB, 0xCA][..],
        ),
    ] {
        let mut code = CodeBuffer::new();
        lowerer.try_lower(&op, &mut code).unwrap().unwrap();
        assert_eq!(code.as_slice(), expected, "{op:?}");
    }

    for invalid in [
        OpKind::X86Sha512Msg1 {
            dst: xmm(1),
            src: xmm(2),
        },
        OpKind::X86Sha512Msg1 {
            dst: ymm(1),
            src: ymm(2),
        },
        OpKind::X86Sha512Msg2 {
            dst: ymm(1),
            src: xmm(2),
        },
        OpKind::X86Sha512Rounds2 {
            dst: ymm(1),
            state: xmm(2),
            wk: xmm(3),
        },
        OpKind::X86Sha512Rounds2 {
            dst: ymm(1),
            state: ymm(2),
            wk: ymm(3),
        },
        OpKind::X86Sha512Msg2 {
            dst: ymm(16),
            src: ymm(2),
        },
    ] {
        let mut code = CodeBuffer::new();
        let result = lowerer.try_lower(&invalid, &mut code).unwrap();
        assert!(result.is_err(), "accepted malformed {invalid:?}");
        assert_eq!(code.len(), 0);
    }
}

#[test]
fn x86_sm3_lowering_covers_message_round_forms_and_rejects_malformed_registers() {
    let lowerer = Avx10Lowerer::new();
    let xmm = |n| VReg::Arch(ArchReg::X86(X86Reg::Xmm(n)));
    for (op, expected) in [
        (
            OpKind::X86Sm3Msg1 {
                dst: xmm(9),
                src1: xmm(11),
                src2: xmm(10),
            },
            &[0xC4, 0x42, 0x20, 0xDA, 0xCA][..],
        ),
        (
            OpKind::X86Sm3Msg2 {
                dst: xmm(9),
                src1: xmm(11),
                src2: xmm(10),
            },
            &[0xC4, 0x42, 0x21, 0xDA, 0xCA][..],
        ),
        (
            OpKind::X86Sm3Rounds2 {
                dst: xmm(9),
                state: xmm(11),
                words: xmm(10),
                imm: 0x3E,
            },
            &[0xC4, 0x43, 0x21, 0xDE, 0xCA, 0x3E][..],
        ),
    ] {
        let mut code = CodeBuffer::new();
        lowerer.try_lower(&op, &mut code).unwrap().unwrap();
        assert_eq!(code.as_slice(), expected, "{op:?}");
    }

    for invalid in [
        OpKind::X86Sm3Msg1 {
            dst: VReg::Arch(ArchReg::X86(X86Reg::Ymm(1))),
            src1: xmm(2),
            src2: xmm(3),
        },
        OpKind::X86Sm3Msg2 {
            dst: xmm(1),
            src1: VReg::Virtual(VirtualId(7)),
            src2: xmm(3),
        },
        OpKind::X86Sm3Rounds2 {
            dst: xmm(1),
            state: xmm(2),
            words: xmm(16),
            imm: 0xFF,
        },
    ] {
        let mut code = CodeBuffer::new();
        let result = lowerer.try_lower(&invalid, &mut code).unwrap();
        assert!(result.is_err(), "accepted malformed {invalid:?}");
        assert_eq!(code.len(), 0);
    }
}

#[test]
fn x86_sm4_lowering_covers_operations_widths_and_rejects_malformed_shapes() {
    let lowerer = Avx10Lowerer::new();
    let xmm = |n| VReg::Arch(ArchReg::X86(X86Reg::Xmm(n)));
    let ymm = |n| VReg::Arch(ArchReg::X86(X86Reg::Ymm(n)));
    for (op, expected) in [
        (
            OpKind::X86Sm4 {
                dst: xmm(1),
                src1: xmm(2),
                src2: xmm(3),
                width: VecWidth::V128,
                key_schedule: true,
            },
            &[0xC4, 0xE2, 0x6A, 0xDA, 0xCB][..],
        ),
        (
            OpKind::X86Sm4 {
                dst: ymm(4),
                src1: ymm(5),
                src2: ymm(6),
                width: VecWidth::V256,
                key_schedule: true,
            },
            &[0xC4, 0xE2, 0x56, 0xDA, 0xE6][..],
        ),
        (
            OpKind::X86Sm4 {
                dst: xmm(7),
                src1: xmm(8),
                src2: xmm(9),
                width: VecWidth::V128,
                key_schedule: false,
            },
            &[0xC4, 0xC2, 0x3B, 0xDA, 0xF9][..],
        ),
        (
            OpKind::X86Sm4 {
                dst: ymm(10),
                src1: ymm(11),
                src2: ymm(12),
                width: VecWidth::V256,
                key_schedule: false,
            },
            &[0xC4, 0x42, 0x27, 0xDA, 0xD4][..],
        ),
    ] {
        let mut code = CodeBuffer::new();
        lowerer.try_lower(&op, &mut code).unwrap().unwrap();
        assert_eq!(code.as_slice(), expected, "{op:?}");
    }
    for invalid in [
        OpKind::X86Sm4 {
            dst: xmm(1),
            src1: ymm(2),
            src2: xmm(3),
            width: VecWidth::V128,
            key_schedule: false,
        },
        OpKind::X86Sm4 {
            dst: ymm(1),
            src1: ymm(2),
            src2: ymm(3),
            width: VecWidth::V512,
            key_schedule: true,
        },
        OpKind::X86Sm4 {
            dst: xmm(16),
            src1: xmm(2),
            src2: xmm(3),
            width: VecWidth::V128,
            key_schedule: true,
        },
    ] {
        let mut code = CodeBuffer::new();
        let result = lowerer.try_lower(&invalid, &mut code).unwrap();
        assert!(result.is_err(), "accepted malformed {invalid:?}");
        assert_eq!(code.len(), 0);
    }
}

#[test]
fn x86_packed_shift_imm_lowering_covers_all_groups_and_rejects_malformed_shapes() {
    let lowerer = Avx10Lowerer::new();
    let xmm1 = VReg::Arch(ArchReg::X86(X86Reg::Xmm(1)));
    let xmm2 = VReg::Arch(ArchReg::X86(X86Reg::Xmm(2)));
    for (elem, shift, amount, byte_lane, expected) in [
        (
            VecElementType::I16,
            ShiftOp::Lsr,
            1,
            false,
            &[0xC5, 0xF1, 0x71, 0xD2, 0x01][..],
        ),
        (
            VecElementType::I16,
            ShiftOp::Asr,
            2,
            false,
            &[0xC5, 0xF1, 0x71, 0xE2, 0x02][..],
        ),
        (
            VecElementType::I16,
            ShiftOp::Lsl,
            3,
            false,
            &[0xC5, 0xF1, 0x71, 0xF2, 0x03][..],
        ),
        (
            VecElementType::I32,
            ShiftOp::Lsr,
            4,
            false,
            &[0xC5, 0xF1, 0x72, 0xD2, 0x04][..],
        ),
        (
            VecElementType::I32,
            ShiftOp::Asr,
            5,
            false,
            &[0xC5, 0xF1, 0x72, 0xE2, 0x05][..],
        ),
        (
            VecElementType::I32,
            ShiftOp::Lsl,
            6,
            false,
            &[0xC5, 0xF1, 0x72, 0xF2, 0x06][..],
        ),
        (
            VecElementType::I64,
            ShiftOp::Lsr,
            7,
            false,
            &[0xC5, 0xF1, 0x73, 0xD2, 0x07][..],
        ),
        (
            VecElementType::I64,
            ShiftOp::Asr,
            8,
            false,
            &[0x62, 0xF1, 0xF5, 0x08, 0x72, 0xE2, 0x08][..],
        ),
        (
            VecElementType::I64,
            ShiftOp::Lsl,
            9,
            false,
            &[0xC5, 0xF1, 0x73, 0xF2, 0x09][..],
        ),
        (
            VecElementType::I8,
            ShiftOp::Lsr,
            10,
            true,
            &[0xC5, 0xF1, 0x73, 0xDA, 0x0A][..],
        ),
        (
            VecElementType::I8,
            ShiftOp::Lsl,
            11,
            true,
            &[0xC5, 0xF1, 0x73, 0xFA, 0x0B][..],
        ),
    ] {
        let op = OpKind::X86PackedShiftImm {
            dst: xmm1,
            src: xmm2,
            width: VecWidth::V128,
            elem,
            shift,
            amount,
            byte_lane,
        };
        let mut code = CodeBuffer::new();
        lowerer.try_lower(&op, &mut code).unwrap().unwrap();
        assert_eq!(code.as_slice(), expected, "{op:?}");
    }
    let high = OpKind::X86PackedShiftImm {
        dst: VReg::Arch(ArchReg::X86(X86Reg::Zmm(17))),
        src: VReg::Arch(ArchReg::X86(X86Reg::Zmm(18))),
        width: VecWidth::V512,
        elem: VecElementType::I32,
        shift: ShiftOp::Lsl,
        amount: 5,
        byte_lane: false,
    };
    let mut code = CodeBuffer::new();
    lowerer.try_lower(&high, &mut code).unwrap().unwrap();
    assert_eq!(code.as_slice(), &[0x62, 0xB1, 0x75, 0x40, 0x72, 0xF2, 0x05]);

    for invalid in [
        OpKind::X86PackedShiftImm {
            dst: xmm1,
            src: xmm2,
            width: VecWidth::V64,
            elem: VecElementType::I16,
            shift: ShiftOp::Lsr,
            amount: 1,
            byte_lane: false,
        },
        OpKind::X86PackedShiftImm {
            dst: xmm1,
            src: xmm2,
            width: VecWidth::V128,
            elem: VecElementType::F32,
            shift: ShiftOp::Lsl,
            amount: 1,
            byte_lane: false,
        },
        OpKind::X86PackedShiftImm {
            dst: xmm1,
            src: xmm2,
            width: VecWidth::V128,
            elem: VecElementType::I16,
            shift: ShiftOp::Asr,
            amount: 1,
            byte_lane: true,
        },
        OpKind::X86PackedShiftImm {
            dst: xmm1,
            src: VReg::Virtual(VirtualId(9)),
            width: VecWidth::V128,
            elem: VecElementType::I32,
            shift: ShiftOp::Lsr,
            amount: 1,
            byte_lane: false,
        },
    ] {
        let mut code = CodeBuffer::new();
        let result = lowerer.try_lower(&invalid, &mut code).unwrap();
        assert!(result.is_err(), "accepted malformed {invalid:?}");
        assert_eq!(code.len(), 0);
    }
}
