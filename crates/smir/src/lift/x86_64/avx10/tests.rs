use super::*;

#[test]
fn test_evex_decode() {
    // VPDPBUSD zmm1, zmm2, zmm3: 62 F2 6D 48 50 CB
    let bytes = [0x62, 0xF2, 0x6D, 0x48, 0x50, 0xCB];
    let evex = EvexPrefix::decode(&bytes).unwrap();

    assert_eq!(evex.map, 2); // 0F38
    assert_eq!(evex.pp, 1); // 66
    assert!(!evex.w);
    assert_eq!(evex.ll, 2); // 512-bit
    assert_eq!(evex.vec_width(), VecWidth::V512);
}

#[test]
fn test_evex_decode_ymm() {
    // VPDPBUSD ymm1, ymm2, ymm3: 62 F2 6D 28 50 CB
    let bytes = [0x62, 0xF2, 0x6D, 0x28, 0x50, 0xCB];
    let evex = EvexPrefix::decode(&bytes).unwrap();

    assert_eq!(evex.ll, 1); // 256-bit
    assert_eq!(evex.vec_width(), VecWidth::V256);
}

#[test]
fn test_lift_vpdpbusd() {
    let lifter = Avx10Lifter::new();
    let mut ctx = LiftContext::new(SourceArch::X86_64);

    // VPDPBUSD zmm1, zmm2, zmm3
    let bytes = [0x62, 0xF2, 0x6D, 0x48, 0x50, 0xCB];
    let result = lifter.try_lift(&bytes, 0x1000, &mut ctx);

    assert!(result.is_some());
    let lift_result = result.unwrap().unwrap();
    assert_eq!(lift_result.bytes_consumed, 6);
    assert_eq!(lift_result.ops.len(), 1);

    match &lift_result.ops[0].kind {
        OpKind::VDotProduct {
            src_elem,
            acc_elem,
            saturate,
            ..
        } => {
            assert_eq!(*src_elem, VecElementType::I8);
            assert_eq!(*acc_elem, VecElementType::I32);
            assert!(!saturate);
        }
        _ => panic!("Expected VDotProduct"),
    }
}

#[test]
fn lift_avx10_2_vmpsadbw_uses_f3_w0_masks_exact_widths_and_rejects_reserved_forms() {
    let lifter = Avx10Lifter::new();
    let mut ctx = LiftContext::new(SourceArch::X86_64);
    let bytes = [0x62, 0xA3, 0x76, 0xC3, 0x42, 0xC2, 0x3F];
    let result = lifter
        .try_lift(&bytes, 0x1000, &mut ctx)
        .expect("AVX10.2 opcode must dispatch")
        .unwrap();
    assert_eq!(result.bytes_consumed, bytes.len());
    assert!(matches!(
        result.ops.as_slice(),
        [SmirOp {
            kind: OpKind::VMpsadbw {
                dst: VReg::Arch(ArchReg::X86(X86Reg::Zmm(16))),
                src1: VReg::Arch(ArchReg::X86(X86Reg::Zmm(17))),
                src2: VReg::Arch(ArchReg::X86(X86Reg::Zmm(18))),
                mask: Some(VReg::Arch(ArchReg::X86(X86Reg::K(3)))),
                width: VecWidth::V512,
                imm: 0x3F,
                zeroing: true,
            },
            x86_hint: Some(X86OpHint::EvexOp {
                map: X86VecMap::Map0F3A,
                pp: X86SsePrefix::Rep,
                opcode: 0x42,
                width: VecWidth::V512,
                w: false,
            }),
            ..
        }]
    ));

    // The standalone decoder intentionally rejects memory until its
    // simplified ModR/M representation can retain a decoded address.
    assert!(matches!(
        lifter
            .try_lift(
                &[0x62, 0xF3, 0x66, 0x4A, 0x42, 0x48, 0x02, 0xE7],
                0x1000,
                &mut ctx,
            )
            .unwrap(),
        Err(LiftError::Unsupported { .. })
    ));

    // Wrong mandatory prefix and W=1 do not dispatch; reserved L'L=3,
    // EVEX.b and {z} without a mask dispatch then fail validation.
    for bytes in [
        &[0x62, 0xF3, 0x65, 0x08, 0x42, 0xCA, 0x07][..],
        &[0x62, 0xF3, 0xE6, 0x08, 0x42, 0xCA, 0x07][..],
    ] {
        assert!(lifter.try_lift(bytes, 0x1000, &mut ctx).is_none());
    }
    for bytes in [
        &[0x62, 0xF3, 0x66, 0x68, 0x42, 0xCA, 0x07][..],
        &[0x62, 0xF3, 0x66, 0x58, 0x42, 0xCA, 0x07][..],
        &[0x62, 0xF3, 0x66, 0x88, 0x42, 0xCA, 0x07][..],
    ] {
        assert!(matches!(
            lifter.try_lift(bytes, 0x1000, &mut ctx).unwrap(),
            Err(LiftError::InvalidEncoding { .. })
        ));
    }
}

#[test]
fn standalone_saturating_conversion_uses_map5_66_and_rejects_unmodeled_memory() {
    let lifter = Avx10Lifter::new();
    let mut ctx = LiftContext::new(SourceArch::X86_64);
    let bytes = [0x62, 0xA5, 0xFD, 0xCB, 0x6C, 0xCA];
    let result = lifter
        .try_lift(&bytes, 0x1000, &mut ctx)
        .expect("MAP5 saturating conversion must dispatch")
        .unwrap();
    assert_eq!(result.bytes_consumed, bytes.len());
    assert!(matches!(
        result.ops.as_slice(),
        [SmirOp {
            kind: OpKind::VCvtFpToIntSat {
                dst: VReg::Arch(ArchReg::X86(X86Reg::Zmm(17))),
                src: VReg::Arch(ArchReg::X86(X86Reg::Zmm(18))),
                mask: Some(VReg::Arch(ArchReg::X86(X86Reg::K(3)))),
                fp_elem: X86SatFpFormat::F64,
                int_elem: VecElementType::I64,
                width: VecWidth::V512,
                signed: false,
                truncate: true,
                round: FpRoundMode::RoundTowardZero,
                zeroing: true,
                suppress_exceptions: false,
            },
            ..
        }]
    ));

    for (bytes, fp_format, int_elem, width, signed) in [
        (
            &[0x62, 0xF5, 0xFC, 0x08, 0x6D, 0xCA][..],
            X86SatFpFormat::F64,
            VecElementType::I32,
            VecWidth::V64,
            true,
        ),
        (
            &[0x62, 0xF5, 0x7C, 0x48, 0x6C, 0xCA][..],
            X86SatFpFormat::F32,
            VecElementType::I32,
            VecWidth::V512,
            false,
        ),
        (
            &[0x62, 0xF5, 0x7D, 0x28, 0x6D, 0xCA][..],
            X86SatFpFormat::F32,
            VecElementType::I64,
            VecWidth::V256,
            true,
        ),
    ] {
        let result = lifter
            .try_lift(bytes, 0x1000, &mut ctx)
            .expect("packed saturation conversion must dispatch")
            .unwrap();
        assert!(matches!(
            result.ops.as_slice(),
            [SmirOp {
                kind: OpKind::VCvtFpToIntSat {
                    fp_elem: actual_fp,
                    int_elem: actual_int,
                    width: actual_width,
                    signed: actual_signed,
                    truncate: true,
                    ..
                },
                ..
            }] if *actual_fp == fp_format
                && *actual_int == int_elem
                && *actual_width == width
                && *actual_signed == signed
        ));
    }

    for (bytes, fp_format, truncate, round) in [
        (
            &[0x62, 0xF5, 0x7C, 0x08, 0x68, 0xCA][..],
            X86SatFpFormat::F16,
            true,
            FpRoundMode::RoundTowardZero,
        ),
        (
            &[0x62, 0xF5, 0x7F, 0x28, 0x6B, 0xCA][..],
            X86SatFpFormat::BF16,
            false,
            FpRoundMode::RoundNearest,
        ),
    ] {
        let result = lifter
            .try_lift(bytes, 0x1000, &mut ctx)
            .expect("word-source saturation conversion must dispatch")
            .unwrap();
        assert!(matches!(
            result.ops.as_slice(),
            [SmirOp {
                kind: OpKind::VCvtFpToIntSat {
                    fp_elem: actual_format,
                    int_elem: VecElementType::I8,
                    truncate: actual_truncate,
                    round: actual_round,
                    suppress_exceptions: false,
                    ..
                },
                ..
            }] if *actual_format == fp_format
                && *actual_truncate == truncate
                && *actual_round == round
        ));
    }

    assert!(matches!(
        lifter
            .try_lift(&[0x62, 0xF5, 0x7F, 0x18, 0x68, 0xCA], 0x1000, &mut ctx)
            .unwrap(),
        Err(LiftError::InvalidEncoding { .. })
    ));

    // The pre-AVX10.2 draft placement in MAP2 is not an alias.
    assert!(
        lifter
            .try_lift(&[0x62, 0xF2, 0x7D, 0x48, 0x68, 0xCA], 0x1000, &mut ctx,)
            .is_none()
    );
    assert!(matches!(
        lifter
            .try_lift(&[0x62, 0xF5, 0x7D, 0x58, 0x68, 0x08], 0x1000, &mut ctx,)
            .unwrap(),
        Err(LiftError::Unsupported { .. })
    ));

    let sae = lifter
        .try_lift(&[0x62, 0xF5, 0x7D, 0x18, 0x68, 0xCA], 0x1000, &mut ctx)
        .unwrap()
        .unwrap();
    assert!(matches!(
        sae.ops.as_slice(),
        [SmirOp {
            kind: OpKind::VCvtFpToIntSat {
                width: VecWidth::V512,
                suppress_exceptions: true,
                ..
            },
            ..
        }]
    ));

    let rounded = lifter
        .try_lift(&[0x62, 0xF5, 0x7D, 0x08, 0x69, 0xCA], 0x1000, &mut ctx)
        .unwrap()
        .unwrap();
    assert!(matches!(
        rounded.ops.as_slice(),
        [SmirOp {
            kind: OpKind::VCvtFpToIntSat {
                truncate: false,
                round: FpRoundMode::Dynamic,
                suppress_exceptions: false,
                ..
            },
            ..
        }]
    ));

    let er = lifter
        .try_lift(&[0x62, 0xF5, 0x7D, 0x78, 0x6B, 0xCA], 0x1000, &mut ctx)
        .unwrap()
        .unwrap();
    assert!(matches!(
        er.ops.as_slice(),
        [SmirOp {
            kind: OpKind::VCvtFpToIntSat {
                signed: false,
                truncate: false,
                round: FpRoundMode::RoundTowardZero,
                width: VecWidth::V512,
                suppress_exceptions: true,
                ..
            },
            ..
        }]
    ));
}
