use super::*;

#[test]
fn lift_vpmadd52_covers_vex_evex_high_low_masks_broadcasts_and_invalids() {
    for (bytes, width, high) in [
        (&[0xC4, 0xE2, 0xE9, 0xB4, 0xCB][..], VecWidth::V128, false),
        (&[0xC4, 0xE2, 0xD5, 0xB5, 0xE6][..], VecWidth::V256, true),
        (
            &[0x62, 0xA2, 0xED, 0xC2, 0xB4, 0xCB][..],
            VecWidth::V512,
            false,
        ),
    ] {
        let lifted = lift_single(bytes).unwrap();
        assert!(lifted.ops.iter().any(|op| matches!(
            op.kind,
            OpKind::VMultiplyAdd52 {
                width: actual_width,
                high: actual_high,
                ..
            } if actual_width == width && actual_high == high
        )));
    }
    let direct_masked = lift_single(&[0x62, 0xF2, 0xED, 0xCC, 0xB4, 0xCB]).unwrap();
    assert_eq!(
        direct_masked.ops.len(),
        1,
        "register-only masked IFMA must not expand through virtual mask operations"
    );
    assert!(matches!(
        direct_masked.ops[0].kind,
        OpKind::VMultiplyAdd52 {
            dst: VReg::Arch(ArchReg::X86(X86Reg::Zmm(1))),
            acc: VReg::Arch(ArchReg::X86(X86Reg::Zmm(1))),
            src1: VReg::Arch(ArchReg::X86(X86Reg::Zmm(2))),
            src2: VReg::Arch(ArchReg::X86(X86Reg::Zmm(3))),
            mask: Some(VReg::Arch(ArchReg::X86(X86Reg::K(4)))),
            width: VecWidth::V512,
            high: false,
            zeroing: true,
        }
    ));
    let broadcast = lift_single(&[0x62, 0xE2, 0xD5, 0x33, 0xB5, 0x20]).unwrap();
    assert_eq!(
        broadcast
            .ops
            .iter()
            .filter(|op| matches!(
                op.kind,
                OpKind::PredLoad {
                    width: MemWidth::B8,
                    ..
                }
            ))
            .count(),
        1,
        "masked m64bcst must perform exactly one conditional 8-byte access"
    );
    assert!(broadcast.ops.iter().any(|op| matches!(
        op.kind,
        OpKind::VBroadcast {
            elem: VecElementType::I64,
            lanes: 4,
            ..
        }
    )));
    for bytes in [
        &[0xC4, 0xE2, 0x69, 0xB4, 0xCB][..],
        &[0x62, 0xA2, 0xE4, 0xC2, 0xB4, 0xCB][..],
        &[0x62, 0xA2, 0xED, 0xC0, 0xB4, 0xCB][..],
        &[0x62, 0xA2, 0xED, 0xD2, 0xB4, 0xCB][..],
    ] {
        assert!(matches!(
            lift_single(bytes),
            Err(LiftError::InvalidEncoding { .. } | LiftError::Unsupported { .. })
        ));
    }
}

#[test]
fn lift_vnni_dot_covers_vex_evex_variants_masks_broadcasts_and_invalids() {
    for (bytes, src_elem, unsigned, saturate, width) in [
        (
            &[0xC4, 0xE2, 0x69, 0x50, 0xCB][..],
            VecElementType::I8,
            true,
            false,
            VecWidth::V128,
        ),
        (
            &[0xC4, 0xE2, 0x55, 0x51, 0xE6][..],
            VecElementType::I8,
            true,
            true,
            VecWidth::V256,
        ),
        (
            &[0x62, 0xA2, 0x6D, 0xC2, 0x52, 0xCB][..],
            VecElementType::I16,
            false,
            false,
            VecWidth::V512,
        ),
        (
            &[0x62, 0xE2, 0x55, 0x33, 0x53, 0x20][..],
            VecElementType::I16,
            false,
            true,
            VecWidth::V256,
        ),
    ] {
        let lifted = lift_single(bytes).unwrap();
        assert!(lifted.ops.iter().any(|op| matches!(
            op.kind,
            OpKind::VDotProduct {
                src_elem: actual_elem,
                src1_unsigned: actual_unsigned,
                saturate: actual_saturate,
                width: actual_width,
                acc_elem: VecElementType::I32,
                ..
            } if actual_elem == src_elem
                && actual_unsigned == unsigned
                && actual_saturate == saturate
                && actual_width == width
        )));
    }

    let direct_masked = lift_single(&[0x62, 0xF2, 0x6D, 0xCC, 0x50, 0xCB]).unwrap();
    assert_eq!(
        direct_masked.ops.len(),
        1,
        "register-only masked VNNI must not expand through virtual mask operations"
    );
    assert!(matches!(
        direct_masked.ops[0].kind,
        OpKind::VDotProduct {
            dst: VReg::Arch(ArchReg::X86(X86Reg::Zmm(1))),
            acc: VReg::Arch(ArchReg::X86(X86Reg::Zmm(1))),
            src1: VReg::Arch(ArchReg::X86(X86Reg::Zmm(2))),
            src2: VReg::Arch(ArchReg::X86(X86Reg::Zmm(3))),
            mask: Some(VReg::Arch(ArchReg::X86(X86Reg::K(4)))),
            src_elem: VecElementType::I8,
            acc_elem: VecElementType::I32,
            width: VecWidth::V512,
            src1_unsigned: true,
            saturate: false,
            zeroing: true,
        }
    ));
    let broadcast = lift_single(&[0x62, 0xE2, 0x55, 0x33, 0x53, 0x20]).unwrap();
    assert_eq!(
        broadcast
            .ops
            .iter()
            .filter(|op| matches!(
                op.kind,
                OpKind::PredLoad {
                    width: MemWidth::B4,
                    ..
                }
            ))
            .count(),
        8
    );
    for bytes in [
        &[0xC4, 0xE2, 0xE9, 0x50, 0xCB][..],
        &[0x62, 0xA2, 0x6C, 0xC2, 0x52, 0xCB][..],
        &[0x62, 0xA2, 0x6D, 0xC0, 0x52, 0xCB][..],
        &[0x62, 0xA2, 0x6D, 0xD2, 0x52, 0xCB][..],
    ] {
        assert!(matches!(
            lift_single(bytes),
            Err(LiftError::InvalidEncoding { .. } | LiftError::Unsupported { .. })
        ));
    }
}

#[test]
fn lift_pmullw_covers_legacy_vex_evex_masks_alignment_and_invalids() {
    for (bytes, lanes, dst, src1, src2) in [
        (
            &[0x66, 0x0F, 0xD5, 0xD1][..],
            8u8,
            X86Reg::Xmm(2),
            X86Reg::Xmm(2),
            X86Reg::Xmm(1),
        ),
        (
            &[0xC5, 0xF1, 0xD5, 0xC2][..],
            8,
            X86Reg::Xmm(0),
            X86Reg::Xmm(1),
            X86Reg::Xmm(2),
        ),
        (
            &[0xC4, 0x41, 0x35, 0xD5, 0xC2][..],
            16,
            X86Reg::Ymm(8),
            X86Reg::Ymm(9),
            X86Reg::Ymm(10),
        ),
        (
            &[0x62, 0xA1, 0x75, 0x01, 0xD5, 0xC2][..],
            8,
            X86Reg::Xmm(16),
            X86Reg::Xmm(17),
            X86Reg::Xmm(18),
        ),
        (
            &[0x62, 0xA1, 0x75, 0xA2, 0xD5, 0xC2][..],
            16,
            X86Reg::Ymm(16),
            X86Reg::Ymm(17),
            X86Reg::Ymm(18),
        ),
        (
            &[0x62, 0xA1, 0x75, 0x40, 0xD5, 0xC2][..],
            32,
            X86Reg::Zmm(16),
            X86Reg::Zmm(17),
            X86Reg::Zmm(18),
        ),
    ] {
        let result = lift_single(bytes).unwrap();
        assert_eq!(result.bytes_consumed, bytes.len());
        assert!(result.ops.iter().any(|op| matches!(
            op.kind,
            OpKind::VMul {
                src1: VReg::Arch(ArchReg::X86(actual_src1)),
                src2: VReg::Arch(ArchReg::X86(actual_src2)),
                elem: VecElementType::I16,
                lanes: actual_lanes,
                ..
            } if actual_src1 == src1 && actual_src2 == src2 && actual_lanes == lanes
        )));
        assert!(
            result.ops.iter().any(|op| matches!(
                op.kind,
                OpKind::VMul {
                    dst: VReg::Arch(ArchReg::X86(actual_dst)),
                    ..
                } if actual_dst == dst
            )) || result.ops.iter().any(|op| matches!(
                op.kind,
                OpKind::VMov {
                    dst: VReg::Arch(ArchReg::X86(actual_dst)),
                    ..
                } if actual_dst == dst
            )) || result.ops.iter().any(|op| matches!(
                op.kind,
                OpKind::VInsertLane {
                    dst: VReg::Arch(ArchReg::X86(actual_dst)),
                    ..
                } if actual_dst == dst
            ))
        );
    }

    let legacy_memory = lift_single(&[0x66, 0x0F, 0xD5, 0x00]).unwrap();
    assert!(
        legacy_memory
            .ops
            .iter()
            .any(|op| matches!(op.kind, OpKind::X86CheckAlignment { alignment: 16, .. }))
    );
    let masked_memory = lift_single(&[0x62, 0xF1, 0x75, 0xC9, 0xD5, 0x40, 0x01]).unwrap();
    assert_eq!(
        masked_memory
            .ops
            .iter()
            .filter(|op| matches!(
                op.kind,
                OpKind::PredLoad {
                    width: MemWidth::B2,
                    ..
                }
            ))
            .count(),
        32,
    );
    assert!(masked_memory.ops.iter().any(|op| matches!(
        op.kind,
        OpKind::Lea {
            addr: Address::BaseOffset { offset: 64, .. },
            ..
        }
    )));
    assert!(lift_single(&[0xC4, 0xE1, 0xF1, 0xD5, 0xC2]).is_ok());

    let mmx = lift_single(&[0x0F, 0xD5, 0xC1]).unwrap();
    assert!(matches!(
        mmx.ops.as_slice(),
        [
            SmirOp {
                kind: OpKind::VMul {
                    dst: VReg::Arch(ArchReg::X86(X86Reg::Mm(0))),
                    src1: VReg::Arch(ArchReg::X86(X86Reg::Mm(0))),
                    src2: VReg::Arch(ArchReg::X86(X86Reg::Mm(1))),
                    elem: VecElementType::I16,
                    lanes: 4,
                },
                x86_hint: Some(X86OpHint::SseOp {
                    prefix: X86SsePrefix::None,
                    opcode: 0xD5,
                }),
                ..
            },
            SmirOp {
                kind: OpKind::X86X87Control {
                    kind: X86X87ControlKind::EnterMmx,
                    ..
                },
                ..
            }
        ]
    ));
    let mmx_memory = lift_single(&[0x0F, 0xD5, 0x40, 0x01]).unwrap();
    assert!(mmx_memory.ops.iter().any(|op| matches!(
        (&op.kind, op.x86_hint),
        (
            OpKind::VLoad {
                width: VecWidth::V64,
                ..
            },
            Some(X86OpHint::VecAlign(X86VecAlign::Unaligned))
        )
    )));
    assert!(
        !mmx_memory
            .ops
            .iter()
            .any(|op| matches!(op.kind, OpKind::X86CheckAlignment { .. }))
    );
    for bytes in [
        &[0xF3, 0x66, 0x0F, 0xD5, 0xC1][..],
        &[0xC5, 0xF0, 0xD5, 0xC2][..],
        &[0x62, 0xA1, 0x75, 0xC0, 0xD5, 0xC2][..],
        &[0x62, 0xA1, 0x75, 0x50, 0xD5, 0xC2][..],
        &[0x62, 0xF1, 0x75, 0x59, 0xD5, 0x00][..],
        &[0x62, 0xA1, 0x74, 0x40, 0xD5, 0xC2][..],
    ] {
        assert!(
            matches!(
                lift_single(bytes),
                Err(LiftError::InvalidEncoding { .. } | LiftError::Unsupported { .. })
            ),
            "invalid PMULLW accepted: {bytes:02X?}",
        );
    }
}

#[test]
fn lift_avx512_four_fma_covers_groups_masks_tuple_fault_suppression_and_invalids() {
    let packed = lift_single(&[0x62, 0xC2, 0x5F, 0xC2, 0xAA, 0x48, 0x02]).unwrap();
    assert_eq!(packed.bytes_consumed, 7);
    assert_eq!(
        packed
            .ops
            .iter()
            .filter(|op| matches!(
                op.kind,
                OpKind::PredVLoad {
                    width: VecWidth::V128,
                    ..
                }
            ))
            .count(),
        1,
        "masked Tuple1_4X must perform one all-or-none 16-byte read"
    );
    assert!(matches!(
        packed.ops.last().map(|op| &op.kind),
        Some(OpKind::X86FourFma {
            dst: VReg::Arch(ArchReg::X86(X86Reg::Zmm(17))),
            src0: VReg::Arch(ArchReg::X86(X86Reg::Zmm(20))),
            src1: VReg::Arch(ArchReg::X86(X86Reg::Zmm(21))),
            src2: VReg::Arch(ArchReg::X86(X86Reg::Zmm(22))),
            src3: VReg::Arch(ArchReg::X86(X86Reg::Zmm(23))),
            mask: Some(VReg::Arch(ArchReg::X86(X86Reg::K(2)))),
            scalar: false,
            negate_product: true,
            mask_zeroing: true,
            ..
        })
    ));

    // The encoded low two source-index bits select a member of the same
    // aligned source block. LL is ignored for the scalar family.
    for p2 in [0x08, 0x28, 0x48] {
        let scalar = lift_single(&[0x62, 0xF2, 0x57, p2, 0x9B, 0x08]).unwrap();
        assert!(matches!(
            scalar.ops.last().map(|op| &op.kind),
            Some(OpKind::X86FourFma {
                dst: VReg::Arch(ArchReg::X86(X86Reg::Xmm(1))),
                src0: VReg::Arch(ArchReg::X86(X86Reg::Xmm(4))),
                src1: VReg::Arch(ArchReg::X86(X86Reg::Xmm(5))),
                src2: VReg::Arch(ArchReg::X86(X86Reg::Xmm(6))),
                src3: VReg::Arch(ArchReg::X86(X86Reg::Xmm(7))),
                scalar: true,
                negate_product: false,
                ..
            })
        ));
    }

    let unmasked = lift_single(&[0x62, 0xF2, 0x5F, 0x48, 0x9A, 0x08]).unwrap();
    assert!(unmasked.ops.iter().any(|op| matches!(
        op.kind,
        OpKind::VLoad {
            width: VecWidth::V128,
            ..
        }
    )));

    for invalid in [
        &[0x62, 0xF2, 0x5F, 0x48, 0x9A, 0xC8][..], // ModRM.mod=11b
        &[0x62, 0xF2, 0x5F, 0x58, 0x9A, 0x08][..], // EVEX.b
        &[0x62, 0xF2, 0xDF, 0x48, 0x9A, 0x08][..], // EVEX.W=1
        &[0x62, 0xF2, 0x5F, 0x28, 0x9A, 0x08][..], // packed VL=256
        &[0x62, 0xF2, 0x5F, 0x68, 0x9B, 0x08][..], // EVEX.L'L=3
        &[0x62, 0xF2, 0x5F, 0xC8, 0x9A, 0x08][..], // {z} with k0
    ] {
        assert!(lift_single(invalid).is_err(), "accepted {invalid:02X?}");
    }
    let different_pp = lift_single(&[0x62, 0xF2, 0x5D, 0x48, 0x9A, 0x08]).unwrap();
    assert!(
        !different_pp
            .ops
            .iter()
            .any(|op| matches!(op.kind, OpKind::X86FourFma { .. }))
    );
    assert!(matches!(
        lift_single(&[0x62, 0xF2, 0x5F, 0x48, 0x9A]),
        Err(LiftError::Incomplete { .. })
    ));
}

#[test]
fn lift_avx512_four_dot_product_covers_groups_masks_tuple_and_invalids() {
    let saturating = lift_single(&[0x62, 0xC2, 0x5F, 0xC2, 0x53, 0x48, 0x02]).unwrap();
    assert_eq!(saturating.bytes_consumed, 7);
    assert_eq!(
        saturating
            .ops
            .iter()
            .filter(|op| matches!(
                op.kind,
                OpKind::PredVLoad {
                    width: VecWidth::V128,
                    ..
                }
            ))
            .count(),
        1,
        "masked Tuple1_4X must perform one all-or-none 16-byte read"
    );
    assert!(saturating.ops.iter().any(|op| matches!(
        op.kind,
        OpKind::PredVLoad {
            addr: Address::BaseOffset { offset: 32, .. },
            ..
        }
    )));
    assert!(matches!(
        saturating.ops.last().map(|op| &op.kind),
        Some(OpKind::X86FourDotProduct {
            dst: VReg::Arch(ArchReg::X86(X86Reg::Zmm(17))),
            src0: VReg::Arch(ArchReg::X86(X86Reg::Zmm(20))),
            src1: VReg::Arch(ArchReg::X86(X86Reg::Zmm(21))),
            src2: VReg::Arch(ArchReg::X86(X86Reg::Zmm(22))),
            src3: VReg::Arch(ArchReg::X86(X86Reg::Zmm(23))),
            mask: Some(VReg::Arch(ArchReg::X86(X86Reg::K(2)))),
            saturating: true,
            mask_zeroing: true,
            ..
        })
    ));

    let wrapping = lift_single(&[0x62, 0xF2, 0x7F, 0x48, 0x52, 0x08]).unwrap();
    assert!(wrapping.ops.iter().any(|op| matches!(
        op.kind,
        OpKind::VLoad {
            width: VecWidth::V128,
            ..
        }
    )));
    assert!(matches!(
        wrapping.ops.last().map(|op| &op.kind),
        Some(OpKind::X86FourDotProduct {
            saturating: false,
            mask: None,
            ..
        })
    ));

    for invalid in [
        &[0x62, 0xF2, 0x7F, 0x48, 0x52, 0xC8][..], // ModRM.mod=11b
        &[0x62, 0xF2, 0x7F, 0x58, 0x52, 0x08][..], // EVEX.b
        &[0x62, 0xF2, 0xFF, 0x48, 0x52, 0x08][..], // EVEX.W=1
        &[0x62, 0xF2, 0x7F, 0x28, 0x52, 0x08][..], // VL=256
        &[0x62, 0xF2, 0x7F, 0x68, 0x52, 0x08][..], // EVEX.L'L=3
        &[0x62, 0xF2, 0x7F, 0xC8, 0x52, 0x08][..], // {z} with k0
    ] {
        assert!(lift_single(invalid).is_err(), "accepted {invalid:02X?}");
    }
    let different_pp = lift_single(&[0x62, 0xF2, 0x7D, 0x48, 0x52, 0x08]).unwrap();
    assert!(
        !different_pp
            .ops
            .iter()
            .any(|op| matches!(op.kind, OpKind::X86FourDotProduct { .. }))
    );
    assert!(matches!(
        lift_single(&[0x62, 0xF2, 0x7F, 0x48, 0x52]),
        Err(LiftError::Incomplete { .. })
    ));
}
