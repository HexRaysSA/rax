use super::*;

#[test]
fn lift_evex_get_exponent_covers_all_formats_shapes_masks_sae_and_memory() {
    for (bytes, elem, width, lanes, scalar) in [
        (
            &[0x62, 0xF2, 0x7D, 0x08, 0x42, 0xCB][..],
            VecElementType::F32,
            VecWidth::V128,
            4,
            false,
        ),
        (
            &[0x62, 0xF2, 0xFD, 0x28, 0x42, 0xCB][..],
            VecElementType::F64,
            VecWidth::V256,
            4,
            false,
        ),
        (
            &[0x62, 0xF6, 0x7D, 0x48, 0x42, 0xCB][..],
            VecElementType::F16,
            VecWidth::V512,
            32,
            false,
        ),
        (
            &[0x62, 0xF2, 0x6D, 0x08, 0x43, 0xCB][..],
            VecElementType::F32,
            VecWidth::V128,
            1,
            true,
        ),
        (
            &[0x62, 0xF2, 0xED, 0x68, 0x43, 0xCB][..],
            VecElementType::F64,
            VecWidth::V128,
            1,
            true,
        ),
        (
            &[0x62, 0xF6, 0x6D, 0x08, 0x43, 0xCB][..],
            VecElementType::F16,
            VecWidth::V128,
            1,
            true,
        ),
    ] {
        let lifted = lift_single(bytes).unwrap();
        assert_eq!(lifted.bytes_consumed, bytes.len());
        assert!(matches!(
            lifted.ops.last().map(|op| &op.kind),
            Some(OpKind::X86GetExponent {
                elem: actual_elem,
                width: actual_width,
                lanes: actual_lanes,
                scalar: actual_scalar,
                suppress_exceptions: false,
                ..
            }) if *actual_elem == elem
                && *actual_width == width
                && *actual_lanes == lanes
                && *actual_scalar == scalar
        ));
    }

    let packed_sae = lift_single(&[0x62, 0xA2, 0x7D, 0x9A, 0x42, 0xCB]).unwrap();
    assert!(matches!(
        packed_sae.ops.as_slice(),
        [SmirOp {
            kind: OpKind::X86GetExponent {
                dst: VReg::Arch(ArchReg::X86(X86Reg::Zmm(17))),
                merge: None,
                src: VReg::Arch(ArchReg::X86(X86Reg::Zmm(19))),
                mask: Some(VReg::Arch(ArchReg::X86(X86Reg::K(2)))),
                elem: VecElementType::F32,
                width: VecWidth::V512,
                lanes: 16,
                scalar: false,
                mask_zeroing: true,
                suppress_exceptions: true,
            },
            x86_hint: Some(X86OpHint::EvexOp {
                map: X86VecMap::Map0F38,
                pp: X86SsePrefix::OpSize,
                opcode: 0x42,
                width: VecWidth::V512,
                w: false,
            }),
            ..
        }]
    ));

    let scalar_sae = lift_single(&[0x62, 0xA6, 0x6D, 0x12, 0x43, 0xCB]).unwrap();
    assert!(matches!(
        scalar_sae.ops.as_slice(),
        [SmirOp {
            kind: OpKind::X86GetExponent {
                dst: VReg::Arch(ArchReg::X86(X86Reg::Xmm(17))),
                merge: Some(VReg::Arch(ArchReg::X86(X86Reg::Xmm(18)))),
                src: VReg::Arch(ArchReg::X86(X86Reg::Xmm(19))),
                mask: Some(VReg::Arch(ArchReg::X86(X86Reg::K(2)))),
                elem: VecElementType::F16,
                scalar: true,
                suppress_exceptions: true,
                ..
            },
            ..
        }]
    ));

    let full_memory = lift_single(&[0x62, 0xF2, 0x7D, 0x4A, 0x42, 0x48, 0x01]).unwrap();
    assert_eq!(
        full_memory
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
        16
    );
    let broadcast = lift_single(&[0x62, 0xF6, 0x7D, 0x1A, 0x42, 0x48, 0x01]).unwrap();
    assert!(broadcast.ops.iter().any(|op| matches!(
        op.kind,
        OpKind::PredLoad {
            addr: Address::BaseOffset { offset: 2, .. },
            width: MemWidth::B2,
            ..
        }
    )));
    assert_eq!(
        broadcast
            .ops
            .iter()
            .filter(|op| matches!(op.kind, OpKind::PredLoad { .. }))
            .count(),
        1
    );
    let scalar_memory = lift_single(&[0x62, 0xF2, 0x6D, 0x8A, 0x43, 0x48, 0x01]).unwrap();
    assert!(scalar_memory.ops.iter().any(|op| matches!(
        op.kind,
        OpKind::PredLoad {
            addr: Address::BaseOffset { offset: 4, .. },
            width: MemWidth::B4,
            ..
        }
    )));
    assert!(matches!(
        scalar_memory.ops.last().map(|op| &op.kind),
        Some(OpKind::X86GetExponent {
            merge: Some(VReg::Arch(ArchReg::X86(X86Reg::Xmm(2)))),
            src: VReg::Virtual(_),
            mask_zeroing: true,
            ..
        })
    ));

    for invalid in [
        &[0x62, 0xF2, 0x7C, 0x08, 0x42, 0xCB][..], // pp != 66
        &[0x62, 0xF6, 0xFD, 0x08, 0x42, 0xCB][..], // FP16 W=1
        &[0x62, 0xF2, 0x75, 0x08, 0x42, 0xCB][..], // packed reserved vvvv
        &[0x62, 0xF2, 0x7D, 0x00, 0x42, 0xCB][..], // packed reserved V'
        &[0x62, 0xF2, 0x7D, 0x68, 0x42, 0xCB][..], // packed L'L=3
        &[0x62, 0xF2, 0x6D, 0x18, 0x43, 0x08][..], // scalar EVEX.b memory
        &[0x62, 0xF2, 0x6D, 0x88, 0x43, 0xCB][..], // {z} with k0
    ] {
        assert!(lift_single(invalid).is_err(), "accepted {invalid:02X?}");
    }
}

#[test]
fn lift_evex_get_mantissa_covers_all_formats_controls_masks_sae_and_memory() {
    for (bytes, elem, width, lanes, scalar, imm) in [
        (
            &[0x62, 0xF3, 0x7D, 0x08, 0x26, 0xCB, 0x03][..],
            VecElementType::F32,
            VecWidth::V128,
            4,
            false,
            0x03,
        ),
        (
            &[0x62, 0xF3, 0xFD, 0x28, 0x26, 0xCB, 0x07][..],
            VecElementType::F64,
            VecWidth::V256,
            4,
            false,
            0x07,
        ),
        (
            &[0x62, 0xF3, 0x7C, 0x48, 0x26, 0xCB, 0x0B][..],
            VecElementType::F16,
            VecWidth::V512,
            32,
            false,
            0x0B,
        ),
        (
            &[0x62, 0xF3, 0x6D, 0x08, 0x27, 0xCB, 0x03][..],
            VecElementType::F32,
            VecWidth::V128,
            1,
            true,
            0x03,
        ),
        (
            &[0x62, 0xF3, 0xED, 0x68, 0x27, 0xCB, 0x02][..],
            VecElementType::F64,
            VecWidth::V128,
            1,
            true,
            0x02,
        ),
        (
            &[0x62, 0xF3, 0x6C, 0x08, 0x27, 0xCB, 0x01][..],
            VecElementType::F16,
            VecWidth::V128,
            1,
            true,
            0x01,
        ),
    ] {
        let lifted = lift_single(bytes).unwrap();
        assert_eq!(lifted.bytes_consumed, bytes.len());
        assert!(matches!(
            lifted.ops.last().map(|op| &op.kind),
            Some(OpKind::X86GetMantissa {
                elem: actual_elem,
                width: actual_width,
                lanes: actual_lanes,
                imm: actual_imm,
                scalar: actual_scalar,
                suppress_exceptions: false,
                ..
            }) if *actual_elem == elem
                && *actual_width == width
                && *actual_lanes == lanes
                && *actual_imm == imm
                && *actual_scalar == scalar
        ));
    }

    let packed_sae = lift_single(&[0x62, 0xA3, 0x7C, 0x1A, 0x26, 0xCB, 0x0B]).unwrap();
    assert!(matches!(
        packed_sae.ops.as_slice(),
        [SmirOp {
            kind: OpKind::X86GetMantissa {
                dst: VReg::Arch(ArchReg::X86(X86Reg::Zmm(17))),
                merge: None,
                src: VReg::Arch(ArchReg::X86(X86Reg::Zmm(19))),
                mask: Some(VReg::Arch(ArchReg::X86(X86Reg::K(2)))),
                elem: VecElementType::F16,
                width: VecWidth::V512,
                lanes: 32,
                imm: 0x0B,
                scalar: false,
                mask_zeroing: false,
                suppress_exceptions: true,
            },
            x86_hint: Some(X86OpHint::EvexOp {
                map: X86VecMap::Map0F3A,
                pp: X86SsePrefix::None,
                opcode: 0x26,
                width: VecWidth::V512,
                w: false,
            }),
            ..
        }]
    ));

    let scalar_sae = lift_single(&[0x62, 0xA3, 0x6D, 0x92, 0x27, 0xCB, 0x03]).unwrap();
    assert!(matches!(
        scalar_sae.ops.as_slice(),
        [SmirOp {
            kind: OpKind::X86GetMantissa {
                dst: VReg::Arch(ArchReg::X86(X86Reg::Xmm(17))),
                merge: Some(VReg::Arch(ArchReg::X86(X86Reg::Xmm(18)))),
                src: VReg::Arch(ArchReg::X86(X86Reg::Xmm(19))),
                mask: Some(VReg::Arch(ArchReg::X86(X86Reg::K(2)))),
                elem: VecElementType::F32,
                imm: 3,
                scalar: true,
                mask_zeroing: true,
                suppress_exceptions: true,
                ..
            },
            ..
        }]
    ));

    let full_memory = lift_single(&[0x62, 0xF3, 0x7D, 0x4A, 0x26, 0x48, 0x01, 0x03]).unwrap();
    assert_eq!(
        full_memory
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
        16
    );
    assert!(full_memory.ops.iter().any(|op| matches!(
        op.kind,
        OpKind::Lea {
            addr: Address::BaseOffset { offset: 64, .. },
            ..
        }
    )));

    let broadcast = lift_single(&[0x62, 0xF3, 0x7C, 0x5A, 0x26, 0x48, 0x01, 0x03]).unwrap();
    assert_eq!(
        broadcast
            .ops
            .iter()
            .filter(|op| matches!(op.kind, OpKind::PredLoad { .. }))
            .count(),
        1
    );
    assert!(broadcast.ops.iter().any(|op| matches!(
        op.kind,
        OpKind::PredLoad {
            addr: Address::BaseOffset { offset: 2, .. },
            width: MemWidth::B2,
            ..
        }
    )));

    let scalar_memory = lift_single(&[0x62, 0xF3, 0x6D, 0x8A, 0x27, 0x48, 0x01, 0x03]).unwrap();
    assert!(scalar_memory.ops.iter().any(|op| matches!(
        op.kind,
        OpKind::PredLoad {
            addr: Address::BaseOffset { offset: 4, .. },
            width: MemWidth::B4,
            ..
        }
    )));
    assert!(matches!(
        scalar_memory.ops.last().map(|op| &op.kind),
        Some(OpKind::X86GetMantissa {
            merge: Some(VReg::Arch(ArchReg::X86(X86Reg::Xmm(2)))),
            src: VReg::Virtual(_),
            mask_zeroing: true,
            ..
        })
    ));

    let high_imm = lift_single(&[0x62, 0xF3, 0x7D, 0x08, 0x26, 0xCB, 0xF3]).unwrap();
    assert!(matches!(
        high_imm.ops.last().map(|op| &op.kind),
        Some(OpKind::X86GetMantissa { imm: 0xF3, .. })
    ));

    for invalid in [
        &[0x62, 0xF3, 0x7E, 0x08, 0x26, 0xCB, 0x03][..], // pp=F3
        &[0x62, 0xF3, 0xFC, 0x08, 0x26, 0xCB, 0x03][..], // FP16 W=1
        &[0x62, 0xF3, 0x75, 0x08, 0x26, 0xCB, 0x03][..], // packed reserved vvvv
        &[0x62, 0xF3, 0x7D, 0x00, 0x26, 0xCB, 0x03][..], // packed reserved V'
        &[0x62, 0xF3, 0x7D, 0x68, 0x26, 0xCB, 0x03][..], // packed L'L=3
        &[0x62, 0xF3, 0x6D, 0x18, 0x27, 0x08, 0x03][..], // scalar EVEX.b memory
        &[0x62, 0xF3, 0x6D, 0x88, 0x27, 0xCB, 0x03][..], // {z} with k0
    ] {
        assert!(lift_single(invalid).is_err(), "accepted {invalid:02X?}");
    }
    assert!(matches!(
        lift_single(&[0x62, 0xF3, 0x7D, 0x08, 0x26, 0xCB]),
        Err(LiftError::Incomplete { .. })
    ));
}

#[test]
fn lift_evex_round_scale_covers_all_formats_controls_masks_sae_and_memory() {
    for (bytes, elem, width, lanes, scalar, imm) in [
        (
            &[0x62, 0xF3, 0x7D, 0x08, 0x08, 0xCB, 0x53][..],
            VecElementType::F32,
            VecWidth::V128,
            4,
            false,
            0x53,
        ),
        (
            &[0x62, 0xF3, 0xFD, 0x28, 0x09, 0xCB, 0xA7][..],
            VecElementType::F64,
            VecWidth::V256,
            4,
            false,
            0xA7,
        ),
        (
            &[0x62, 0xF3, 0x7C, 0x48, 0x08, 0xCB, 0xB9][..],
            VecElementType::F16,
            VecWidth::V512,
            32,
            false,
            0xB9,
        ),
        (
            &[0x62, 0xF3, 0x6D, 0x08, 0x0A, 0xCB, 0x4D][..],
            VecElementType::F32,
            VecWidth::V128,
            1,
            true,
            0x4D,
        ),
        (
            &[0x62, 0xF3, 0xED, 0x08, 0x0B, 0xCB, 0x21][..],
            VecElementType::F64,
            VecWidth::V128,
            1,
            true,
            0x21,
        ),
        (
            &[0x62, 0xF3, 0x6C, 0x08, 0x0A, 0xCB, 0x10][..],
            VecElementType::F16,
            VecWidth::V128,
            1,
            true,
            0x10,
        ),
    ] {
        let lifted = lift_single(bytes).unwrap();
        assert_eq!(lifted.bytes_consumed, bytes.len());
        assert!(matches!(
            lifted.ops.last().map(|op| &op.kind),
            Some(OpKind::X86RoundScale {
                elem: actual_elem,
                width: actual_width,
                lanes: actual_lanes,
                imm: actual_imm,
                scalar: actual_scalar,
                suppress_exceptions: false,
                ..
            }) if *actual_elem == elem
                && *actual_width == width
                && *actual_lanes == lanes
                && *actual_imm == imm
                && *actual_scalar == scalar
        ));
    }

    let packed_sae = lift_single(&[0x62, 0xA3, 0x7C, 0x9A, 0x08, 0xCB, 0xB9]).unwrap();
    assert!(matches!(
        packed_sae.ops.as_slice(),
        [SmirOp {
            kind: OpKind::X86RoundScale {
                dst: VReg::Arch(ArchReg::X86(X86Reg::Zmm(17))),
                merge: None,
                src: VReg::Arch(ArchReg::X86(X86Reg::Zmm(19))),
                mask: Some(VReg::Arch(ArchReg::X86(X86Reg::K(2)))),
                elem: VecElementType::F16,
                width: VecWidth::V512,
                lanes: 32,
                imm: 0xB9,
                scalar: false,
                mask_zeroing: true,
                suppress_exceptions: true,
            },
            x86_hint: Some(X86OpHint::EvexOp {
                map: X86VecMap::Map0F3A,
                pp: X86SsePrefix::None,
                opcode: 0x08,
                width: VecWidth::V512,
                w: false,
            }),
            ..
        }]
    ));

    let scalar_sae = lift_single(&[0x62, 0xA3, 0x6D, 0x92, 0x0A, 0xCB, 0x4D]).unwrap();
    assert!(matches!(
        scalar_sae.ops.as_slice(),
        [SmirOp {
            kind: OpKind::X86RoundScale {
                dst: VReg::Arch(ArchReg::X86(X86Reg::Xmm(17))),
                merge: Some(VReg::Arch(ArchReg::X86(X86Reg::Xmm(18)))),
                src: VReg::Arch(ArchReg::X86(X86Reg::Xmm(19))),
                mask: Some(VReg::Arch(ArchReg::X86(X86Reg::K(2)))),
                elem: VecElementType::F32,
                imm: 0x4D,
                scalar: true,
                mask_zeroing: true,
                suppress_exceptions: true,
                ..
            },
            ..
        }]
    ));

    let full_memory = lift_single(&[0x62, 0xF3, 0x7D, 0x4A, 0x08, 0x48, 0x01, 0x53]).unwrap();
    assert_eq!(
        full_memory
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
        16
    );
    assert!(full_memory.ops.iter().any(|op| matches!(
        op.kind,
        OpKind::Lea {
            addr: Address::BaseOffset { offset: 64, .. },
            ..
        }
    )));

    let broadcast = lift_single(&[0x62, 0xF3, 0x7C, 0x5A, 0x08, 0x48, 0x01, 0x33]).unwrap();
    assert_eq!(
        broadcast
            .ops
            .iter()
            .filter(|op| matches!(op.kind, OpKind::PredLoad { .. }))
            .count(),
        1
    );
    assert!(broadcast.ops.iter().any(|op| matches!(
        op.kind,
        OpKind::PredLoad {
            addr: Address::BaseOffset { offset: 2, .. },
            width: MemWidth::B2,
            ..
        }
    )));

    let scalar_memory = lift_single(&[0x62, 0xF3, 0x6D, 0x8A, 0x0A, 0x48, 0x01, 0x4D]).unwrap();
    assert!(scalar_memory.ops.iter().any(|op| matches!(
        op.kind,
        OpKind::PredLoad {
            addr: Address::BaseOffset { offset: 4, .. },
            width: MemWidth::B4,
            ..
        }
    )));
    assert!(matches!(
        scalar_memory.ops.last().map(|op| &op.kind),
        Some(OpKind::X86RoundScale {
            merge: Some(VReg::Arch(ArchReg::X86(X86Reg::Xmm(2)))),
            src: VReg::Virtual(_),
            mask_zeroing: true,
            ..
        })
    ));

    for invalid in [
        &[0x62, 0xF3, 0x7E, 0x08, 0x08, 0xCB, 0x53][..], // pp=F3
        &[0x62, 0xF3, 0xFC, 0x08, 0x08, 0xCB, 0x53][..], // FP16 W=1
        &[0x62, 0xF3, 0xFD, 0x08, 0x08, 0xCB, 0x53][..], // F64 opcode 08
        &[0x62, 0xF3, 0x75, 0x08, 0x08, 0xCB, 0x53][..], // packed reserved vvvv
        &[0x62, 0xF3, 0x7D, 0x00, 0x08, 0xCB, 0x53][..], // packed reserved V'
        &[0x62, 0xF3, 0x7D, 0x68, 0x08, 0xCB, 0x53][..], // packed L'L=3
        &[0x62, 0xF3, 0x6D, 0x18, 0x0A, 0x08, 0x4D][..], // scalar EVEX.b memory
        &[0x62, 0xF3, 0x6D, 0x88, 0x0A, 0xCB, 0x4D][..], // {z} with k0
    ] {
        assert!(lift_single(invalid).is_err(), "accepted {invalid:02X?}");
    }
    assert!(matches!(
        lift_single(&[0x62, 0xF3, 0x7D, 0x08, 0x08, 0xCB]),
        Err(LiftError::Incomplete { .. })
    ));
}
