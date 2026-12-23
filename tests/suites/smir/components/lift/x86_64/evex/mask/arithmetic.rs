use super::*;

#[test]
fn lift_legacy_vex_evex_packed_add_models_element_width_masks_and_broadcast() {
    for (opcode, elem, lanes) in [
        (0xFC, VecElementType::I8, 16u8),
        (0xFD, VecElementType::I16, 8),
        (0xFE, VecElementType::I32, 4),
        (0xD4, VecElementType::I64, 2),
    ] {
        let mmx = lift_single(&[0x0F, opcode, 0xC1]).unwrap();
        assert!(matches!(
            mmx.ops.as_slice(),
            [
                SmirOp {
                    kind: OpKind::X86X87Control {
                        kind: X86X87ControlKind::EnterMmx,
                        addr: None,
                    },
                    ..
                },
                SmirOp {
                    kind: OpKind::VAdd {
                        dst: VReg::Arch(ArchReg::X86(X86Reg::Mm(0))),
                        src1: VReg::Arch(ArchReg::X86(X86Reg::Mm(0))),
                        src2: VReg::Arch(ArchReg::X86(X86Reg::Mm(1))),
                        elem: actual_elem,
                        lanes: actual_lanes,
                    },
                    x86_hint: Some(X86OpHint::SseOp {
                        prefix: X86SsePrefix::None,
                        opcode: actual_opcode,
                    }),
                    ..
                }
            ] if *actual_elem == elem && *actual_lanes == lanes / 2
                && *actual_opcode == opcode
        ));

        let legacy = lift_single(&[0x66, 0x0F, opcode, 0xC1]).unwrap();
        assert!(matches!(
            legacy.ops.as_slice(),
            [SmirOp {
                kind: OpKind::VAdd {
                    dst: VReg::Arch(ArchReg::X86(X86Reg::Xmm(0))),
                    src1: VReg::Arch(ArchReg::X86(X86Reg::Xmm(0))),
                    src2: VReg::Arch(ArchReg::X86(X86Reg::Xmm(1))),
                    elem: actual_elem,
                    lanes: actual_lanes,
                },
                x86_hint: Some(X86OpHint::SseOp {
                    prefix: X86SsePrefix::OpSize,
                    opcode: actual_opcode,
                }),
                ..
            }] if *actual_elem == elem && *actual_lanes == lanes && *actual_opcode == opcode
        ));

        let vex = lift_single(&[0xC5, 0xF5, opcode, 0xC2]).unwrap();
        assert!(matches!(
            vex.ops.as_slice(),
            [SmirOp {
                kind: OpKind::VAdd {
                    dst: VReg::Arch(ArchReg::X86(X86Reg::Ymm(0))),
                    src1: VReg::Arch(ArchReg::X86(X86Reg::Ymm(1))),
                    src2: VReg::Arch(ArchReg::X86(X86Reg::Ymm(2))),
                    elem: actual_elem,
                    lanes: actual_lanes,
                },
                ..
            }] if *actual_elem == elem && *actual_lanes == lanes * 2
        ));
    }

    let mmx_memory = lift_single(&[0x0F, 0xFC, 0x00]).unwrap();
    assert!(matches!(
        mmx_memory.ops.as_slice(),
        [
            SmirOp {
                kind: OpKind::VLoad {
                    width: VecWidth::V64,
                    ..
                },
                ..
            },
            SmirOp {
                kind: OpKind::X86X87Control {
                    kind: X86X87ControlKind::EnterMmx,
                    ..
                },
                ..
            },
            SmirOp {
                kind: OpKind::VAdd {
                    dst: VReg::Arch(ArchReg::X86(X86Reg::Mm(0))),
                    elem: VecElementType::I8,
                    lanes: 8,
                    ..
                },
                ..
            }
        ]
    ));

    for (bytes, elem, lanes, select_width) in [
        (
            &[0x62, 0xF1, 0x7D, 0xC9, 0xFC, 0xD1][..],
            VecElementType::I8,
            64usize,
            OpWidth::W8,
        ),
        (
            &[0x62, 0xF1, 0x7D, 0xC9, 0xFD, 0xD1][..],
            VecElementType::I16,
            32,
            OpWidth::W16,
        ),
        (
            &[0x62, 0xF1, 0x7D, 0xC9, 0xFE, 0xD1][..],
            VecElementType::I32,
            16,
            OpWidth::W32,
        ),
        (
            &[0x62, 0xF1, 0xFD, 0xC9, 0xD4, 0xD1][..],
            VecElementType::I64,
            8,
            OpWidth::W64,
        ),
    ] {
        let result = lift_single(bytes).unwrap();
        assert!(result.ops.iter().any(|op| matches!(
            op.kind,
            OpKind::VAdd {
                elem: actual_elem,
                lanes: actual_lanes,
                ..
            } if actual_elem == elem && usize::from(actual_lanes) == lanes
        )));
        assert_eq!(
            result
                .ops
                .iter()
                .filter(|op| matches!(
                    op.kind,
                    OpKind::Select { width, .. } if width == select_width
                ))
                .count(),
            lanes,
        );
    }

    // W is ignored for byte/word forms.
    let byte_w1 = lift_single(&[0x62, 0xF1, 0xFD, 0x48, 0xFC, 0xC1]).unwrap();
    assert!(matches!(
        byte_w1.ops.as_slice(),
        [SmirOp {
            kind: OpKind::VAdd {
                elem: VecElementType::I8,
                lanes: 64,
                ..
            },
            ..
        }]
    ));

    let masked_bytes = lift_single(&[0x62, 0xF1, 0x7D, 0x49, 0xFC, 0x50, 0x02]).unwrap();
    assert_eq!(
        masked_bytes
            .ops
            .iter()
            .filter(|op| matches!(
                op.kind,
                OpKind::PredLoad {
                    width: MemWidth::B1,
                    ..
                }
            ))
            .count(),
        64,
    );
    assert!(masked_bytes.ops.iter().any(|op| matches!(
        op.kind,
        OpKind::Lea {
            addr: Address::BaseOffset {
                offset: 128,
                disp_size: DispSize::Disp8,
                ..
            },
            ..
        }
    )));

    let dword_broadcast = lift_single(&[0x62, 0xF1, 0x7D, 0x59, 0xFE, 0x50, 0x08]).unwrap();
    assert!(dword_broadcast.ops.iter().any(|op| matches!(
        op.kind,
        OpKind::PredLoad {
            addr: Address::BaseOffset {
                offset: 32,
                disp_size: DispSize::Disp8,
                ..
            },
            width: MemWidth::B4,
            ..
        }
    )));
    assert!(dword_broadcast.ops.iter().any(|op| matches!(
        op.kind,
        OpKind::VBroadcast {
            elem: VecElementType::I32,
            lanes: 16,
            ..
        }
    )));

    for bytes in [
        &[0xF3, 0x0F, 0xFC, 0xC1][..],             // invalid legacy prefix
        &[0xF0, 0x66, 0x0F, 0xFC, 0xC1][..],       // LOCK is undefined
        &[0xC5, 0xF4, 0xFC, 0xC1][..],             // VEX requires 66
        &[0x62, 0xF1, 0xFD, 0x48, 0xFE, 0xC1][..], // VPADDD requires W0
        &[0x62, 0xF1, 0x7D, 0x48, 0xD4, 0xC1][..], // VPADDQ requires W1
        &[0x62, 0xF1, 0x7D, 0x58, 0xFC, 0x00][..], // VPADDB has no broadcast
        &[0x62, 0xF1, 0x7D, 0x58, 0xFD, 0x00][..], // VPADDW has no broadcast
    ] {
        assert!(
            matches!(
                lift_single(bytes),
                Err(LiftError::InvalidEncoding { .. } | LiftError::Unsupported { .. })
            ),
            "invalid packed add accepted: {bytes:02X?}",
        );
    }
}

#[test]
fn lift_legacy_vex_evex_packed_subtract_models_width_masks_and_broadcast() {
    for (opcode, elem, legacy_lanes) in [
        (0xF8, VecElementType::I8, 16u8),
        (0xF9, VecElementType::I16, 8),
        (0xFA, VecElementType::I32, 4),
        (0xFB, VecElementType::I64, 2),
    ] {
        let mmx = lift_single(&[0x0F, opcode, 0xC1]).unwrap();
        assert!(matches!(
            mmx.ops.as_slice(),
            [
                SmirOp {
                    kind: OpKind::X86X87Control {
                        kind: X86X87ControlKind::EnterMmx,
                        ..
                    },
                    ..
                },
                SmirOp {
                    kind: OpKind::VSub {
                        dst: VReg::Arch(ArchReg::X86(X86Reg::Mm(0))),
                        src1: VReg::Arch(ArchReg::X86(X86Reg::Mm(0))),
                        src2: VReg::Arch(ArchReg::X86(X86Reg::Mm(1))),
                        elem: actual_elem,
                        lanes,
                    },
                    x86_hint: Some(X86OpHint::SseOp {
                        prefix: X86SsePrefix::None,
                        opcode: actual_opcode,
                    }),
                    ..
                }
            ] if *actual_elem == elem && *lanes == legacy_lanes / 2
                && *actual_opcode == opcode
        ));

        let legacy = lift_single(&[0x66, 0x0F, opcode, 0xC1]).unwrap();
        assert!(matches!(
            legacy.ops.as_slice(),
            [SmirOp {
                kind: OpKind::VSub {
                    dst: VReg::Arch(ArchReg::X86(X86Reg::Xmm(0))),
                    src1: VReg::Arch(ArchReg::X86(X86Reg::Xmm(0))),
                    src2: VReg::Arch(ArchReg::X86(X86Reg::Xmm(1))),
                    elem: actual_elem,
                    lanes,
                },
                x86_hint: Some(X86OpHint::SseOp {
                    prefix: X86SsePrefix::OpSize,
                    opcode: actual_opcode,
                }),
                ..
            }] if *actual_elem == elem && *lanes == legacy_lanes && *actual_opcode == opcode
        ));

        let vex = lift_single(&[0xC5, 0xF5, opcode, 0xC2]).unwrap();
        assert!(matches!(
            vex.ops.as_slice(),
            [SmirOp {
                kind: OpKind::VSub {
                    dst: VReg::Arch(ArchReg::X86(X86Reg::Ymm(0))),
                    src1: VReg::Arch(ArchReg::X86(X86Reg::Ymm(1))),
                    src2: VReg::Arch(ArchReg::X86(X86Reg::Ymm(2))),
                    elem: actual_elem,
                    lanes,
                },
                ..
            }] if *actual_elem == elem && *lanes == legacy_lanes * 2
        ));
    }

    for (bytes, elem, lanes, width) in [
        (
            &[0x62, 0xF1, 0x7D, 0xC9, 0xF8, 0xD1][..],
            VecElementType::I8,
            64usize,
            OpWidth::W8,
        ),
        (
            &[0x62, 0xF1, 0x7D, 0xC9, 0xF9, 0xD1][..],
            VecElementType::I16,
            32,
            OpWidth::W16,
        ),
        (
            &[0x62, 0xF1, 0x7D, 0xC9, 0xFA, 0xD1][..],
            VecElementType::I32,
            16,
            OpWidth::W32,
        ),
        (
            &[0x62, 0xF1, 0xFD, 0xC9, 0xFB, 0xD1][..],
            VecElementType::I64,
            8,
            OpWidth::W64,
        ),
    ] {
        let result = lift_single(bytes).unwrap();
        assert!(result.ops.iter().any(|op| matches!(
            op.kind,
            OpKind::VSub {
                elem: actual_elem,
                lanes: actual_lanes,
                ..
            } if actual_elem == elem && usize::from(actual_lanes) == lanes
        )));
        assert_eq!(
            result
                .ops
                .iter()
                .filter(
                    |op| matches!(op.kind, OpKind::Select { width: actual, .. } if actual == width)
                )
                .count(),
            lanes,
        );
    }

    let broadcast = lift_single(&[0x62, 0xF1, 0xFD, 0x59, 0xFB, 0x50, 0x08]).unwrap();
    assert!(broadcast.ops.iter().any(|op| matches!(
        op.kind,
        OpKind::PredLoad {
            addr: Address::BaseOffset { offset: 64, .. },
            width: MemWidth::B8,
            ..
        }
    )));
    assert!(broadcast.ops.iter().any(|op| matches!(
        op.kind,
        OpKind::VBroadcast {
            elem: VecElementType::I64,
            lanes: 8,
            ..
        }
    )));

    for bytes in [
        &[0xC5, 0xF4, 0xF8, 0xC1][..],             // VEX requires 66
        &[0x62, 0xF1, 0xFD, 0x48, 0xFA, 0xC1][..], // VPSUBD requires W0
        &[0x62, 0xF1, 0x7D, 0x48, 0xFB, 0xC1][..], // VPSUBQ requires W1
        &[0x62, 0xF1, 0x7D, 0x58, 0xF8, 0x00][..], // VPSUBB has no broadcast
        &[0x62, 0xF1, 0x7D, 0x58, 0xF9, 0x00][..], // VPSUBW has no broadcast
    ] {
        assert!(
            matches!(
                lift_single(bytes),
                Err(LiftError::InvalidEncoding { .. } | LiftError::Unsupported { .. })
            ),
            "invalid packed subtract accepted: {bytes:02X?}",
        );
    }
}

#[test]
fn lift_legacy_vex_evex_saturating_packs_cover_widths_masks_tuples_and_invalids() {
    for (opcode, src_elem, to_unsigned) in [
        (0x63, VecElementType::I16, false),
        (0x67, VecElementType::I16, true),
        (0x6B, VecElementType::I32, false),
    ] {
        let lifted = lift_single(&[0x0F, opcode, 0xC1]).unwrap();
        assert!(matches!(
            lifted.ops.as_slice(),
            [
                SmirOp {
                    kind: OpKind::X86X87Control {
                        kind: X86X87ControlKind::EnterMmx,
                        ..
                    },
                    ..
                },
                SmirOp {
                    kind: OpKind::VPackSat {
                        dst: VReg::Arch(ArchReg::X86(X86Reg::Mm(0))),
                        src1: VReg::Arch(ArchReg::X86(X86Reg::Mm(1))),
                        src2: VReg::Arch(ArchReg::X86(X86Reg::Mm(0))),
                        src_elem: actual,
                        to_unsigned: actual_unsigned,
                        src_lanes,
                        block_lanes,
                    },
                    x86_hint: Some(X86OpHint::SseOp {
                        prefix: X86SsePrefix::None,
                        opcode: actual_opcode,
                    }),
                    ..
                }
            ] if *actual == src_elem
                && *actual_unsigned == to_unsigned
                && u32::from(*src_lanes) == VecWidth::V64.lanes(src_elem)
                && *src_lanes == *block_lanes
                && *actual_opcode == opcode
        ));
    }

    let mmx_memory = lift_single(&[0x0F, 0x63, 0x00]).unwrap();
    assert!(matches!(
        mmx_memory.ops.as_slice(),
        [
            SmirOp {
                kind: OpKind::VLoad {
                    width: VecWidth::V64,
                    ..
                },
                ..
            },
            SmirOp {
                kind: OpKind::X86X87Control {
                    kind: X86X87ControlKind::EnterMmx,
                    ..
                },
                ..
            },
            SmirOp {
                kind: OpKind::VPackSat {
                    dst: VReg::Arch(ArchReg::X86(X86Reg::Mm(0))),
                    src1: VReg::Virtual(_),
                    src2: VReg::Arch(ArchReg::X86(X86Reg::Mm(0))),
                    src_elem: VecElementType::I16,
                    src_lanes: 4,
                    block_lanes: 4,
                    ..
                },
                ..
            }
        ]
    ));

    let legacy_cases = [
        (&[0x66, 0x0F, 0x63, 0xC1][..], VecElementType::I16, false),
        (&[0x66, 0x0F, 0x67, 0xC1][..], VecElementType::I16, true),
        (&[0x66, 0x0F, 0x6B, 0xC1][..], VecElementType::I32, false),
        (
            &[0x66, 0x0F, 0x38, 0x2B, 0xC1][..],
            VecElementType::I32,
            true,
        ),
    ];
    for (bytes, src_elem, to_unsigned) in legacy_cases {
        let lifted = lift_single(bytes).unwrap();
        let pack = lifted
            .ops
            .iter()
            .find(|op| matches!(op.kind, OpKind::VPackSat { .. }))
            .expect("legacy saturating pack");
        assert!(matches!(
            pack.kind,
            OpKind::VPackSat {
                dst: VReg::Arch(ArchReg::X86(X86Reg::Xmm(0))),
                src1: VReg::Arch(ArchReg::X86(X86Reg::Xmm(1))),
                src2: VReg::Arch(ArchReg::X86(X86Reg::Xmm(0))),
                src_elem: actual,
                to_unsigned: actual_unsigned,
                src_lanes,
                block_lanes,
                ..
            } if actual == src_elem
                && actual_unsigned == to_unsigned
                && src_lanes == block_lanes
        ));
        assert!(matches!(
            pack.x86_hint,
            Some(X86OpHint::SseOp {
                prefix: X86SsePrefix::OpSize,
                opcode,
            }) if opcode == bytes[bytes.len() - 2]
        ));
        assert_eq!(lifted.ops.len(), 1, "register pack must remain atomic");
    }

    for (bytes, src_elem, to_unsigned) in [
        (&[0xC5, 0xF5, 0x63, 0xC2][..], VecElementType::I16, false),
        (&[0xC5, 0xF5, 0x67, 0xC2][..], VecElementType::I16, true),
        (&[0xC5, 0xF5, 0x6B, 0xC2][..], VecElementType::I32, false),
        (
            &[0xC4, 0xE2, 0x75, 0x2B, 0xC2][..],
            VecElementType::I32,
            true,
        ),
    ] {
        let lifted = lift_single(bytes).unwrap();
        assert!(matches!(
            lifted.ops.last().unwrap().kind,
            OpKind::VPackSat {
                dst: VReg::Arch(ArchReg::X86(X86Reg::Ymm(0))),
                src1: VReg::Arch(ArchReg::X86(X86Reg::Ymm(2))),
                src2: VReg::Arch(ArchReg::X86(X86Reg::Ymm(1))),
                src_elem: actual,
                to_unsigned: actual_unsigned,
                src_lanes,
                block_lanes,
            } if actual == src_elem
                && actual_unsigned == to_unsigned
                && u32::from(src_lanes) == VecWidth::V256.lanes(src_elem)
                && u32::from(block_lanes) == 16 / src_elem.bytes()
        ));
        assert!(matches!(
            lifted.ops.last().unwrap().x86_hint,
            Some(X86OpHint::VexOp {
                map,
                pp: X86SsePrefix::OpSize,
                opcode,
                width: VecWidth::V256,
                w: false,
            }) if map == if src_elem == VecElementType::I32 && to_unsigned {
                X86VecMap::Map0F38
            } else {
                X86VecMap::Map0F
            } && opcode == bytes[bytes.len() - 2]
        ));
    }

    for (bytes, src_elem, to_unsigned) in [
        (
            &[0x62, 0xF1, 0x75, 0x49, 0x63, 0xC2][..],
            VecElementType::I16,
            false,
        ),
        (
            &[0x62, 0xF1, 0x75, 0x49, 0x67, 0xC2][..],
            VecElementType::I16,
            true,
        ),
        (
            &[0x62, 0xF1, 0x75, 0x49, 0x6B, 0xC2][..],
            VecElementType::I32,
            false,
        ),
        (
            &[0x62, 0xF2, 0x75, 0x49, 0x2B, 0xC2][..],
            VecElementType::I32,
            true,
        ),
    ] {
        let lifted = lift_single(bytes).unwrap();
        assert!(lifted.ops.iter().any(|op| matches!(
            op.kind,
            OpKind::VPackSat {
                src1: VReg::Arch(ArchReg::X86(X86Reg::Zmm(2))),
                src2: VReg::Arch(ArchReg::X86(X86Reg::Zmm(1))),
                src_elem: actual,
                to_unsigned: actual_unsigned,
                ..
            } if actual == src_elem && actual_unsigned == to_unsigned
        )));
        assert!(lifted.ops.iter().any(|op| matches!(
            op.kind,
            OpKind::VExtractLane { elem, .. }
                if elem.bytes() * 2 == src_elem.bytes()
        )));
    }

    // LLVM 20 encodings: unmasked high-register native form and
    // high-register merge/zero fallback.
    let high_unmasked = lift_single(&[0x62, 0xA1, 0x75, 0x40, 0x63, 0xC2]).unwrap();
    assert!(matches!(
        high_unmasked.ops.as_slice(),
        [SmirOp {
            kind: OpKind::VPackSat {
                dst: VReg::Arch(ArchReg::X86(X86Reg::Zmm(16))),
                src1: VReg::Arch(ArchReg::X86(X86Reg::Zmm(18))),
                src2: VReg::Arch(ArchReg::X86(X86Reg::Zmm(17))),
                src_elem: VecElementType::I16,
                to_unsigned: false,
                src_lanes: 32,
                block_lanes: 8,
            },
            x86_hint: Some(X86OpHint::EvexOp {
                map: X86VecMap::Map0F,
                pp: X86SsePrefix::OpSize,
                opcode: 0x63,
                width: VecWidth::V512,
                w: false,
            }),
            ..
        }]
    ));

    let high = lift_single(&[0x62, 0xA1, 0x75, 0xC3, 0x6B, 0xC2]).unwrap();
    assert!(high.ops.iter().any(|op| matches!(
        op.kind,
        OpKind::VPackSat {
            src1: VReg::Arch(ArchReg::X86(X86Reg::Zmm(18))),
            src2: VReg::Arch(ArchReg::X86(X86Reg::Zmm(17))),
            ..
        }
    )));
    assert!(high.ops.iter().any(|op| matches!(
        op.kind,
        OpKind::VInsertLane {
            dst: VReg::Arch(ArchReg::X86(X86Reg::Zmm(16))),
            ..
        }
    )));

    // W is ignored for word-to-byte packs, but W=1 is invalid for the
    // doubleword-to-word forms. Broadcast is memory-only and dword-only.
    assert!(lift_single(&[0x62, 0xF1, 0xF5, 0x08, 0x63, 0xC1]).is_ok());
    for bytes in [
        &[0xF3, 0x66, 0x0F, 0x63, 0xC1][..],       // conflicting prefix
        &[0xF0, 0x66, 0x0F, 0x67, 0xC1][..],       // LOCK
        &[0x0F, 0x38, 0x2B, 0xC1][..],             // PACKUSDW requires 66
        &[0xC5, 0xF0, 0x63, 0xC1][..],             // VEX.pp != 66
        &[0xC5, 0xF1, 0x63][..],                   // missing ModR/M
        &[0x62, 0xF1, 0xF5, 0x08, 0x6B, 0xC1][..], // dword pack W=1
        &[0x62, 0xF2, 0xF5, 0x08, 0x2B, 0xC1][..], // PACKUSDW W=1
        &[0x62, 0xF1, 0x75, 0x18, 0x63, 0x00][..], // word pack broadcast
        &[0x62, 0xF1, 0x75, 0x18, 0x6B, 0xC1][..], // register broadcast
        &[0x62, 0xF1, 0x75, 0x88, 0x63, 0xC1][..], // {z} with k0
        &[0x62, 0xF1, 0x75, 0x68, 0x63, 0xC1][..], // EVEX.L'L=3
    ] {
        assert!(
            matches!(
                lift_single(bytes),
                Err(LiftError::InvalidEncoding { .. }
                    | LiftError::Unsupported { .. }
                    | LiftError::Incomplete { .. })
            ),
            "invalid saturating pack accepted: {bytes:02X?}",
        );
    }
}

#[test]
fn lift_pmaddubsw_covers_legacy_vex_evex_masks_memory_and_invalids() {
    let mmx = lift_single(&[0x0F, 0x38, 0x04, 0xC1]).unwrap();
    assert!(matches!(
        mmx.ops.as_slice(),
        [
            SmirOp {
                kind: OpKind::VDotProduct {
                    dst: VReg::Arch(ArchReg::X86(X86Reg::Mm(0))),
                    acc: VReg::Imm(0),
                    src1: VReg::Arch(ArchReg::X86(X86Reg::Mm(0))),
                    src2: VReg::Arch(ArchReg::X86(X86Reg::Mm(1))),
                    mask: None,
                    src_elem: VecElementType::I8,
                    acc_elem: VecElementType::I16,
                    width: VecWidth::V64,
                    src1_unsigned: true,
                    saturate: true,
                    zeroing: false,
                },
                x86_hint: Some(X86OpHint::SseOp {
                    prefix: X86SsePrefix::None,
                    opcode: 0x04,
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

    let legacy = lift_single(&[0x66, 0x0F, 0x38, 0x04, 0xC1]).unwrap();
    assert!(matches!(
        (
            &legacy.ops.last().unwrap().kind,
            legacy.ops.last().unwrap().x86_hint
        ),
        (
            OpKind::VDotProduct {
                dst: VReg::Arch(ArchReg::X86(X86Reg::Xmm(0))),
                acc: VReg::Imm(0),
                src1: VReg::Arch(ArchReg::X86(X86Reg::Xmm(0))),
                src2: VReg::Arch(ArchReg::X86(X86Reg::Xmm(1))),
                mask: None,
                src_elem: VecElementType::I8,
                acc_elem: VecElementType::I16,
                width: VecWidth::V128,
                src1_unsigned: true,
                saturate: true,
                zeroing: false,
            },
            Some(X86OpHint::SseOp {
                prefix: X86SsePrefix::OpSize,
                opcode: 0x04,
            })
        )
    ));
    assert!(
        !legacy
            .ops
            .iter()
            .any(|op| matches!(op.kind, OpKind::VInsertLane { .. }))
    );

    let legacy_mem = lift_single(&[0x66, 0x0F, 0x38, 0x04, 0x00]).unwrap();
    let alignment = legacy_mem
        .ops
        .iter()
        .position(|op| matches!(op.kind, OpKind::X86CheckAlignment { alignment: 16, .. }))
        .unwrap();
    let load = legacy_mem
        .ops
        .iter()
        .position(|op| {
            matches!(
                (&op.kind, op.x86_hint),
                (
                    OpKind::VLoad {
                        width: VecWidth::V128,
                        ..
                    },
                    Some(X86OpHint::VecAlign(X86VecAlign::Aligned))
                )
            )
        })
        .unwrap();
    assert!(alignment < load);
    assert_eq!(
        legacy_mem
            .ops
            .iter()
            .filter(|op| matches!(
                op.kind,
                OpKind::VInsertLane {
                    dst: VReg::Arch(ArchReg::X86(X86Reg::Xmm(0))),
                    elem: VecElementType::I16,
                    ..
                }
            ))
            .count(),
        8,
        "legacy memory form must merge without clearing upper vector state"
    );

    let mmx_mem = lift_single(&[0x0F, 0x38, 0x04, 0x40, 0x01]).unwrap();
    assert!(mmx_mem.ops.iter().any(|op| matches!(
        (&op.kind, op.x86_hint),
        (
            OpKind::VLoad {
                width: VecWidth::V64,
                ..
            },
            Some(X86OpHint::VecAlign(X86VecAlign::Unaligned))
        )
    )));
    assert!(mmx_mem.ops.iter().any(|op| matches!(
        op.kind,
        OpKind::VDotProduct {
            dst: VReg::Arch(ArchReg::X86(X86Reg::Mm(0))),
            width: VecWidth::V64,
            ..
        }
    )));
    assert!(
        !mmx_mem
            .ops
            .iter()
            .any(|op| matches!(op.kind, OpKind::X86CheckAlignment { .. }))
    );

    for (bytes, width, dst, src1, src2) in [
        (
            &[0xC4, 0xE2, 0x71, 0x04, 0xC2][..],
            VecWidth::V128,
            X86Reg::Xmm(0),
            X86Reg::Xmm(1),
            X86Reg::Xmm(2),
        ),
        (
            &[0xC4, 0xE2, 0x75, 0x04, 0xC2][..],
            VecWidth::V256,
            X86Reg::Ymm(0),
            X86Reg::Ymm(1),
            X86Reg::Ymm(2),
        ),
    ] {
        let result = lift_single(bytes).unwrap();
        assert!(matches!(
            (&result.ops.last().unwrap().kind, result.ops.last().unwrap().x86_hint),
            (
                OpKind::VDotProduct {
                    dst: VReg::Arch(ArchReg::X86(actual_dst)),
                    acc: VReg::Imm(0),
                    src1: VReg::Arch(ArchReg::X86(actual_src1)),
                    src2: VReg::Arch(ArchReg::X86(actual_src2)),
                    src_elem: VecElementType::I8,
                    acc_elem: VecElementType::I16,
                    width: actual_width,
                    src1_unsigned: true,
                    saturate: true,
                    ..
                },
                Some(X86OpHint::VexOp {
                    map: X86VecMap::Map0F38,
                    pp: X86SsePrefix::OpSize,
                    opcode: 0x04,
                    width: encoded_width,
                    ..
                })
            ) if *actual_width == width
                && encoded_width == width
                && *actual_dst == dst
                && *actual_src1 == src1
                && *actual_src2 == src2
        ));
    }

    let high = lift_single(&[0x62, 0xA2, 0x75, 0x40, 0x04, 0xC2]).unwrap();
    assert!(matches!(
        (
            &high.ops.last().unwrap().kind,
            high.ops.last().unwrap().x86_hint
        ),
        (
            OpKind::VDotProduct {
                dst: VReg::Arch(ArchReg::X86(X86Reg::Zmm(16))),
                acc: VReg::Imm(0),
                src1: VReg::Arch(ArchReg::X86(X86Reg::Zmm(17))),
                src2: VReg::Arch(ArchReg::X86(X86Reg::Zmm(18))),
                width: VecWidth::V512,
                ..
            },
            Some(X86OpHint::EvexOp {
                map: X86VecMap::Map0F38,
                pp: X86SsePrefix::OpSize,
                opcode: 0x04,
                width: VecWidth::V512,
                ..
            })
        )
    ));
    assert!(
        !high
            .ops
            .iter()
            .any(|op| matches!(op.kind, OpKind::VMov { .. } | OpKind::VInsertLane { .. }))
    );

    for (p2, width, dst, src1, src2) in [
        (
            0x08,
            VecWidth::V128,
            X86Reg::Xmm(0),
            X86Reg::Xmm(1),
            X86Reg::Xmm(2),
        ),
        (
            0x28,
            VecWidth::V256,
            X86Reg::Ymm(0),
            X86Reg::Ymm(1),
            X86Reg::Ymm(2),
        ),
        (
            0x48,
            VecWidth::V512,
            X86Reg::Zmm(0),
            X86Reg::Zmm(1),
            X86Reg::Zmm(2),
        ),
    ] {
        let result = lift_single(&[0x62, 0xF2, 0x75, p2, 0x04, 0xC2]).unwrap();
        assert!(matches!(
            (&result.ops.last().unwrap().kind, result.ops.last().unwrap().x86_hint),
            (
                OpKind::VDotProduct {
                    dst: VReg::Arch(ArchReg::X86(actual_dst)),
                    acc: VReg::Imm(0),
                    src1: VReg::Arch(ArchReg::X86(actual_src1)),
                    src2: VReg::Arch(ArchReg::X86(actual_src2)),
                    width: actual_width,
                    ..
                },
                Some(X86OpHint::EvexOp {
                    map: X86VecMap::Map0F38,
                    pp: X86SsePrefix::OpSize,
                    opcode: 0x04,
                    width: encoded_width,
                    ..
                })
            ) if *actual_dst == dst
                && *actual_src1 == src1
                && *actual_src2 == src2
                && *actual_width == width
                && encoded_width == width
        ));
    }

    for (p2, width, lanes) in [
        (0x09, VecWidth::V128, 8usize),
        (0x29, VecWidth::V256, 16),
        (0x49, VecWidth::V512, 32),
    ] {
        let result = lift_single(&[0x62, 0xF2, 0x75, p2, 0x04, 0xC2]).unwrap();
        assert!(result.ops.iter().any(|op| matches!(
            op.kind,
            OpKind::VDotProduct { width: actual, .. } if actual == width
        )));
        assert_eq!(
            result
                .ops
                .iter()
                .filter(|op| matches!(
                    op.kind,
                    OpKind::VInsertLane {
                        dst: VReg::Arch(ArchReg::X86(
                            X86Reg::Zmm(0) | X86Reg::Ymm(0) | X86Reg::Xmm(0)
                        )),
                        elem: VecElementType::I16,
                        ..
                    }
                ))
                .count(),
            lanes
        );
    }

    let masked_mem = lift_single(&[0x62, 0xF2, 0x75, 0xC9, 0x04, 0x40, 0x01]).unwrap();
    assert!(masked_mem.ops.iter().any(|op| matches!(
        op.kind,
        OpKind::VLoad {
            addr: Address::BaseOffset {
                offset: 64,
                disp_size: DispSize::Disp8,
                ..
            },
            width: VecWidth::V512,
            ..
        }
    )));
    assert!(
        !masked_mem
            .ops
            .iter()
            .any(|op| matches!(op.kind, OpKind::PredLoad { .. }))
    );

    // W is ignored by every VEX/EVEX form, but retained in the exact
    // encoding hint so native lowering round-trips the guest bytes.
    for bytes in [
        &[0xC4, 0xE2, 0xF5, 0x04, 0xC2][..],
        &[0x62, 0xF2, 0xF5, 0x48, 0x04, 0xC2][..],
    ] {
        let wig = lift_single(bytes).unwrap();
        assert!(matches!(
            wig.ops.last().and_then(|op| op.x86_hint),
            Some(
                X86OpHint::VexOp {
                    opcode: 0x04,
                    w: true,
                    ..
                } | X86OpHint::EvexOp {
                    opcode: 0x04,
                    w: true,
                    ..
                }
            )
        ));
    }
    for bytes in [
        &[0x0F, 0x38, 0x04][..],                   // missing ModR/M
        &[0xF3, 0x66, 0x0F, 0x38, 0x04, 0xC1][..], // conflicting prefix
        &[0xF0, 0x66, 0x0F, 0x38, 0x04, 0xC1][..], // LOCK
        &[0xC4, 0xE2, 0x70, 0x04, 0xC2][..],       // VEX.pp != 66
        &[0xC4, 0xE2, 0x71, 0x04][..],             // missing ModR/M
        &[0x62, 0xF2, 0x75, 0xC8, 0x04, 0xC2][..], // {z} with k0
        &[0x62, 0xF2, 0x75, 0x58, 0x04, 0xC2][..], // EVEX.b reserved
        &[0x62, 0xF2, 0x75, 0x68, 0x04, 0xC2][..], // EVEX.L'L=3
        &[0x62, 0xF2, 0x74, 0x48, 0x04, 0xC2][..], // EVEX.pp != 66
    ] {
        assert!(
            matches!(
                lift_single(bytes),
                Err(LiftError::InvalidEncoding { .. }
                    | LiftError::Unsupported { .. }
                    | LiftError::Incomplete { .. })
            ),
            "invalid PMADDUBSW encoding accepted: {bytes:02X?}",
        );
    }
}

#[test]
fn lift_pmulhrsw_covers_legacy_vex_evex_masks_memory_and_invalids() {
    let mmx = lift_single(&[0x0F, 0x38, 0x0B, 0xC1]).unwrap();
    assert!(matches!(
        mmx.ops.as_slice(),
        [
            SmirOp {
                kind: OpKind::VMulShiftSat {
                    dst: VReg::Arch(ArchReg::X86(X86Reg::Mm(0))),
                    src1: VReg::Arch(ArchReg::X86(X86Reg::Mm(0))),
                    src2: VReg::Arch(ArchReg::X86(X86Reg::Mm(1))),
                    src_elem: VecElementType::I16,
                    lanes: 4,
                    signed1: true,
                    signed2: true,
                    shift_left: 0,
                    round: true,
                    sat_bits: 0,
                    out_shift: 15,
                },
                x86_hint: Some(X86OpHint::SseOp {
                    prefix: X86SsePrefix::None,
                    opcode: 0x0B,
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

    let legacy = lift_single(&[0x66, 0x0F, 0x38, 0x0B, 0xC1]).unwrap();
    assert!(legacy.ops.iter().any(|op| matches!(
        (&op.kind, op.x86_hint),
        (
            OpKind::VMulShiftSat {
                dst: VReg::Arch(ArchReg::X86(X86Reg::Xmm(0))),
                src1: VReg::Arch(ArchReg::X86(X86Reg::Xmm(0))),
                src2: VReg::Arch(ArchReg::X86(X86Reg::Xmm(1))),
                src_elem: VecElementType::I16,
                lanes: 8,
                signed1: true,
                signed2: true,
                shift_left: 0,
                round: true,
                sat_bits: 0,
                out_shift: 15,
            },
            Some(X86OpHint::SseOp {
                prefix: X86SsePrefix::OpSize,
                opcode: 0x0B,
            })
        )
    )));

    let legacy_mem = lift_single(&[0x66, 0x0F, 0x38, 0x0B, 0x00]).unwrap();
    let alignment = legacy_mem
        .ops
        .iter()
        .position(|op| matches!(op.kind, OpKind::X86CheckAlignment { alignment: 16, .. }))
        .unwrap();
    let load = legacy_mem
        .ops
        .iter()
        .position(|op| {
            matches!(
                (&op.kind, op.x86_hint),
                (
                    OpKind::VLoad {
                        width: VecWidth::V128,
                        ..
                    },
                    Some(X86OpHint::VecAlign(X86VecAlign::Aligned))
                )
            )
        })
        .unwrap();
    assert!(alignment < load);

    let mmx_mem = lift_single(&[0x0F, 0x38, 0x0B, 0x40, 0x01]).unwrap();
    assert!(mmx_mem.ops.iter().any(|op| matches!(
        (&op.kind, op.x86_hint),
        (
            OpKind::VLoad {
                width: VecWidth::V64,
                ..
            },
            Some(X86OpHint::VecAlign(X86VecAlign::Unaligned))
        )
    )));
    assert!(mmx_mem.ops.iter().any(|op| matches!(
        op.kind,
        OpKind::VMulShiftSat {
            dst: VReg::Arch(ArchReg::X86(X86Reg::Mm(0))),
            lanes: 4,
            ..
        }
    )));
    assert!(
        !mmx_mem
            .ops
            .iter()
            .any(|op| matches!(op.kind, OpKind::X86CheckAlignment { .. }))
    );

    for (bytes, width, lanes, dst, src1, src2) in [
        (
            &[0xC4, 0xE2, 0x71, 0x0B, 0xC2][..],
            VecWidth::V128,
            8,
            X86Reg::Xmm(0),
            X86Reg::Xmm(1),
            X86Reg::Xmm(2),
        ),
        (
            &[0xC4, 0xE2, 0x75, 0x0B, 0xC2][..],
            VecWidth::V256,
            16,
            X86Reg::Ymm(0),
            X86Reg::Ymm(1),
            X86Reg::Ymm(2),
        ),
    ] {
        let result = lift_single(bytes).unwrap();
        assert!(matches!(
            result.ops.last().unwrap().kind,
            OpKind::VMulShiftSat {
                dst: VReg::Arch(ArchReg::X86(actual_dst)),
                src1: VReg::Arch(ArchReg::X86(actual_src1)),
                src2: VReg::Arch(ArchReg::X86(actual_src2)),
                lanes: actual_lanes,
                ..
            } if actual_dst == dst
                && actual_src1 == src1
                && actual_src2 == src2
                && actual_lanes == lanes
        ));
        assert!(matches!(
            result.ops.last().unwrap().x86_hint,
            Some(X86OpHint::VexOp {
                map: X86VecMap::Map0F38,
                pp: X86SsePrefix::OpSize,
                opcode: 0x0B,
                width: encoded_width,
                ..
            }) if encoded_width == width
        ));
        assert_eq!(width.lanes(VecElementType::I16) as u8, lanes);
    }

    let high = lift_single(&[0x62, 0xA2, 0x75, 0x40, 0x0B, 0xC2]).unwrap();
    assert!(high.ops.iter().any(|op| matches!(
        (&op.kind, op.x86_hint),
        (
            OpKind::VMulShiftSat {
                dst: VReg::Arch(ArchReg::X86(X86Reg::Zmm(16))),
                src1: VReg::Arch(ArchReg::X86(X86Reg::Zmm(17))),
                src2: VReg::Arch(ArchReg::X86(X86Reg::Zmm(18))),
                lanes: 32,
                ..
            },
            Some(X86OpHint::EvexOp {
                map: X86VecMap::Map0F38,
                pp: X86SsePrefix::OpSize,
                opcode: 0x0B,
                width: VecWidth::V512,
                ..
            })
        )
    )));

    let masked_mem = lift_single(&[0x62, 0xF2, 0x75, 0xC9, 0x0B, 0x40, 0x01]).unwrap();
    assert!(masked_mem.ops.iter().any(|op| matches!(
        op.kind,
        OpKind::Lea {
            addr: Address::BaseOffset {
                offset: 64,
                disp_size: DispSize::Disp8,
                ..
            },
            ..
        }
    )));
    assert_eq!(
        masked_mem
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
        32
    );

    assert!(lift_single(&[0xC4, 0xE2, 0xF5, 0x0B, 0xC2]).is_ok());
    assert!(lift_single(&[0x62, 0xF2, 0xF5, 0x48, 0x0B, 0xC2]).is_ok());
    for bytes in [
        &[0x0F, 0x38, 0x0B][..],
        &[0xF3, 0x66, 0x0F, 0x38, 0x0B, 0xC1][..],
        &[0xF0, 0x66, 0x0F, 0x38, 0x0B, 0xC1][..],
        &[0xC4, 0xE2, 0x70, 0x0B, 0xC2][..],
        &[0xC4, 0xE2, 0x71, 0x0B][..],
        &[0x62, 0xF2, 0x75, 0xC8, 0x0B, 0xC2][..],
        &[0x62, 0xF2, 0x75, 0x58, 0x0B, 0xC2][..],
        &[0x62, 0xF2, 0x75, 0x68, 0x0B, 0xC2][..],
        &[0x62, 0xF2, 0x74, 0x48, 0x0B, 0xC2][..],
    ] {
        assert!(
            matches!(
                lift_single(bytes),
                Err(LiftError::InvalidEncoding { .. }
                    | LiftError::Unsupported { .. }
                    | LiftError::Incomplete { .. })
            ),
            "invalid PMULHRSW encoding accepted: {bytes:02X?}",
        );
    }
}
