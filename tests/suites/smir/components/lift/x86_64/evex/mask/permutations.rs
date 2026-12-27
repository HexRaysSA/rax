use super::*;

#[test]
fn lift_evex_chunk_extract_insert_covers_families_masks_e6nf_and_invalids() {
    for opcode in [0x18u8, 0x19, 0x38, 0x39] {
        for (w, elem) in [
            (
                false,
                if opcode < 0x30 {
                    VecElementType::F32
                } else {
                    VecElementType::I32
                },
            ),
            (
                true,
                if opcode < 0x30 {
                    VecElementType::F64
                } else {
                    VecElementType::I64
                },
            ),
        ] {
            for (p2, source_width) in [(0x28, VecWidth::V256), (0x48, VecWidth::V512)] {
                let p1 = if w { 0xFD } else { 0x7D };
                let bytes = [0x62, 0xF3, p1, p2, opcode, 0xD1, 0xFF];
                let result = lift_single(&bytes).unwrap();
                assert_eq!(result.bytes_consumed, bytes.len());
                let chunk_lanes = VecWidth::V128.lanes(elem) as usize;
                assert_eq!(
                    result
                        .ops
                        .iter()
                        .filter(|op| matches!(
                            op.kind,
                            OpKind::VExtractLane { elem: actual, .. } if actual == elem
                        ))
                        .count(),
                    chunk_lanes,
                    "opcode {opcode:02X}, W={w}, width={source_width:?}",
                );
                assert!(result.ops.iter().any(|op| matches!(
                    op.kind,
                    OpKind::VMov { width, .. }
                        if width == if opcode & 1 == 0 { source_width } else { VecWidth::V128 }
                )));
            }
        }
    }

    for opcode in [0x1Au8, 0x1B, 0x3A, 0x3B] {
        for (w, elem) in [
            (
                false,
                if opcode < 0x30 {
                    VecElementType::F32
                } else {
                    VecElementType::I32
                },
            ),
            (
                true,
                if opcode < 0x30 {
                    VecElementType::F64
                } else {
                    VecElementType::I64
                },
            ),
        ] {
            let p1 = if w { 0xFD } else { 0x7D };
            let bytes = [0x62, 0xF3, p1, 0x48, opcode, 0xD1, 0xFF];
            let result = lift_single(&bytes).unwrap();
            assert_eq!(result.bytes_consumed, bytes.len());
            assert_eq!(
                result
                    .ops
                    .iter()
                    .filter(|op| matches!(
                        op.kind,
                        OpKind::VExtractLane { elem: actual, .. } if actual == elem
                    ))
                    .count(),
                VecWidth::V256.lanes(elem) as usize,
                "opcode {opcode:02X}, W={w}",
            );
            assert!(result.ops.iter().any(|op| matches!(
                op.kind,
                OpKind::VMov { width, .. }
                    if width == if opcode & 1 == 0 { VecWidth::V512 } else { VecWidth::V256 }
            )));
        }
    }

    // High register extension, zeroing masking, and immediate chunk
    // selection are independent for extract and insert forms.
    let extract = lift_single(&[0x62, 0xA3, 0x7D, 0xCB, 0x19, 0xD1, 0x03]).unwrap();
    assert!(extract.ops.iter().any(|op| matches!(
        op.kind,
        OpKind::VExtractLane {
            vec: VReg::Arch(ArchReg::X86(X86Reg::Zmm(18))),
            lane: 12,
            elem: VecElementType::F32,
            ..
        }
    )));
    assert!(extract.ops.iter().any(|op| matches!(
        op.kind,
        OpKind::VInsertLane {
            dst: VReg::Arch(ArchReg::X86(X86Reg::Xmm(17))),
            elem: VecElementType::F32,
            ..
        }
    )));

    let insert = lift_single(&[0x62, 0xA3, 0x6D, 0xC3, 0x18, 0xCB, 0x02]).unwrap();
    assert!(insert.ops.iter().any(|op| matches!(
        op.kind,
        OpKind::VAnd {
            src1: VReg::Arch(ArchReg::X86(X86Reg::Zmm(18))),
            width: VecWidth::V512,
            ..
        }
    )));
    assert!(insert.ops.iter().any(|op| matches!(
        op.kind,
        OpKind::VExtractLane {
            vec: VReg::Arch(ArchReg::X86(X86Reg::Xmm(19))),
            elem: VecElementType::F32,
            ..
        }
    )));
    assert!(insert.ops.iter().any(|op| matches!(
        op.kind,
        OpKind::VInsertLane {
            dst: VReg::Arch(ArchReg::X86(X86Reg::Zmm(17))),
            elem: VecElementType::F32,
            ..
        }
    )));

    // E6NF masked extract memory checks write access to the full tuple and
    // stores the selected elements. Insert memory performs an unconditional
    // full tuple read before masking. Both use Tuple4's 16-byte disp8 scale.
    let extract_memory = lift_single(&[0x62, 0xF3, 0x7D, 0x2A, 0x39, 0x58, 0x02, 0x01]).unwrap();
    assert!(extract_memory.ops.iter().any(|op| matches!(
        op.kind,
        OpKind::Lea {
            addr: Address::BaseOffset {
                offset: 32,
                disp_size: DispSize::Disp8,
                ..
            },
            ..
        }
    )));
    let position = |matches: fn(&OpKind) -> bool| {
        extract_memory
            .ops
            .iter()
            .position(|op| matches(&op.kind))
            .unwrap()
    };
    let check = position(|kind| matches!(kind, OpKind::X86CheckStore { bytes: 16, .. }));
    let store = position(|kind| matches!(kind, OpKind::PredStore { .. }));
    assert!(check < store);
    let stores = extract_memory.ops.iter().filter(|op| {
        matches!(
            op.kind,
            OpKind::PredStore {
                width: MemWidth::B4,
                ..
            }
        )
    });
    assert_eq!(stores.count(), 4);
    assert!(
        !extract_memory
            .ops
            .iter()
            .any(|op| op.kind.reads_memory() || matches!(op.kind, OpKind::VStore { .. }))
    );

    let insert_memory = lift_single(&[0x62, 0xF3, 0xDD, 0x2A, 0x18, 0x58, 0x02, 0x01]).unwrap();
    assert!(insert_memory.ops.iter().any(|op| matches!(
        op.kind,
        OpKind::VLoad {
            addr: Address::BaseOffset {
                offset: 32,
                disp_size: DispSize::Disp8,
                ..
            },
            width: VecWidth::V128,
            ..
        }
    )));
    assert!(
        !insert_memory
            .ops
            .iter()
            .any(|op| matches!(op.kind, OpKind::PredLoad { .. }))
    );

    // RIP-relative memory uses the PC after imm8, not after ModR/M.
    let rip = lift_single(&[0x62, 0xF3, 0x7D, 0x48, 0x18, 0x1D, 0, 0, 0, 0, 0x01]).unwrap();
    assert_eq!(rip.bytes_consumed, 11);
    assert!(rip.ops.iter().any(|op| matches!(
        op.kind,
        OpKind::VLoad {
            addr: Address::PcRel {
                base: Some(0x100B),
                ..
            },
            width: VecWidth::V128,
            ..
        }
    )));

    for bytes in [
        &[0x62, 0xF3, 0x7D, 0x08, 0x18, 0xD1, 0][..], // VL=128
        &[0x62, 0xF3, 0x7D, 0x28, 0x1A, 0xD1, 0][..], // x8 requires VL=512
        &[0x62, 0xF3, 0x7D, 0x68, 0x18, 0xD1, 0][..], // L'L=3
        &[0x62, 0xF3, 0x7C, 0x48, 0x18, 0xD1, 0][..], // pp != 66
        &[0x62, 0xF3, 0x7D, 0x58, 0x18, 0xD1, 0][..], // EVEX.b reserved
        &[0x62, 0xF3, 0x7D, 0xC8, 0x18, 0xD1, 0][..], // {z} with k0
        &[0x62, 0xF3, 0x7D, 0xAA, 0x19, 0x10, 0][..], // {z} memory extract
        &[0x62, 0xF3, 0x75, 0x48, 0x19, 0xD1, 0][..], // extract vvvv reserved
        &[0x62, 0xF3, 0x7D, 0x41, 0x19, 0xD1, 0][..], // extract V' reserved
        &[0x62, 0xF3, 0x7D, 0x48, 0x18][..],          // missing ModR/M
        &[0x62, 0xF3, 0x7D, 0x48, 0x18, 0xD1][..],    // missing imm8
    ] {
        assert!(
            matches!(
                lift_single(bytes),
                Err(LiftError::InvalidEncoding { .. }
                    | LiftError::Unsupported { .. }
                    | LiftError::Incomplete { .. })
            ),
            "invalid EVEX chunk extract/insert accepted: {bytes:02X?}",
        );
    }
}

#[test]
fn lift_evex_shuffle_128_chunks_covers_selectors_masks_e4nf_and_invalids() {
    for (opcode, w, elem) in [
        (0x23u8, false, VecElementType::F32),
        (0x23, true, VecElementType::F64),
        (0x43, false, VecElementType::I32),
        (0x43, true, VecElementType::I64),
    ] {
        for (p2, width) in [(0x28, VecWidth::V256), (0x48, VecWidth::V512)] {
            let p1 = if w { 0xFD } else { 0x7D };
            let bytes = [0x62, 0xF3, p1, p2, opcode, 0xD1, 0x4E];
            let result = lift_single(&bytes).unwrap();
            assert_eq!(result.bytes_consumed, bytes.len());
            assert_eq!(
                result
                    .ops
                    .iter()
                    .filter(|op| matches!(
                        op.kind,
                        OpKind::VExtractLane { elem: actual, .. } if actual == elem
                    ))
                    .count(),
                width.lanes(elem) as usize,
                "opcode {opcode:02X}, W={w}, width={width:?}",
            );
            assert!(result.ops.iter().any(|op| matches!(
                op.kind,
                OpKind::VMov {
                    dst: VReg::Arch(ArchReg::X86(X86Reg::Ymm(2) | X86Reg::Zmm(2))),
                    width: actual,
                    ..
                } if actual == width
            )));
        }
    }

    let high = lift_single(&[0x62, 0xA3, 0x6D, 0xC3, 0x23, 0xCB, 0x4E]).unwrap();
    assert!(high.ops.iter().any(|op| matches!(
        op.kind,
        OpKind::VExtractLane {
            vec: VReg::Arch(ArchReg::X86(X86Reg::Zmm(18))),
            lane: 8,
            elem: VecElementType::F32,
            ..
        }
    )));
    assert!(high.ops.iter().any(|op| matches!(
        op.kind,
        OpKind::VExtractLane {
            vec: VReg::Arch(ArchReg::X86(X86Reg::Zmm(19))),
            lane: 0,
            elem: VecElementType::F32,
            ..
        }
    )));
    assert!(high.ops.iter().any(|op| matches!(
        op.kind,
        OpKind::VInsertLane {
            dst: VReg::Arch(ArchReg::X86(X86Reg::Zmm(17))),
            elem: VecElementType::F32,
            ..
        }
    )));

    // Full and broadcast tuples are accessed unconditionally under E4NF.
    // Their compressed disp8 scales are 32 and 4 bytes, respectively.
    let full = lift_single(&[0x62, 0xF3, 0xED, 0xAA, 0x43, 0x48, 0x01, 0x03]).unwrap();
    assert!(full.ops.iter().any(|op| matches!(
        op.kind,
        OpKind::VLoad {
            addr: Address::BaseOffset {
                offset: 32,
                disp_size: DispSize::Disp8,
                ..
            },
            width: VecWidth::V256,
            ..
        }
    )));
    assert!(
        !full
            .ops
            .iter()
            .any(|op| matches!(op.kind, OpKind::PredLoad { .. }))
    );

    let broadcast = lift_single(&[0x62, 0xF3, 0x6D, 0x5A, 0x23, 0x48, 0x01, 0x1B]).unwrap();
    assert!(broadcast.ops.iter().any(|op| matches!(
        op.kind,
        OpKind::Load {
            addr: Address::BaseOffset {
                offset: 4,
                disp_size: DispSize::Disp8,
                ..
            },
            width: MemWidth::B4,
            ..
        }
    )));
    assert!(
        !broadcast
            .ops
            .iter()
            .any(|op| matches!(op.kind, OpKind::PredLoad { .. }))
    );

    let rip = lift_single(&[0x62, 0xF3, 0x7D, 0x48, 0x23, 0x1D, 0, 0, 0, 0, 0x4E]).unwrap();
    assert_eq!(rip.bytes_consumed, 11);
    assert!(rip.ops.iter().any(|op| matches!(
        op.kind,
        OpKind::VLoad {
            addr: Address::PcRel {
                base: Some(0x100B),
                ..
            },
            width: VecWidth::V512,
            ..
        }
    )));

    for bytes in [
        &[0x62, 0xF3, 0x7D, 0x08, 0x23, 0xD1, 0][..], // VL=128
        &[0x62, 0xF3, 0x7D, 0x68, 0x23, 0xD1, 0][..], // L'L=3
        &[0x62, 0xF3, 0x7C, 0x48, 0x23, 0xD1, 0][..], // pp != 66
        &[0x62, 0xF3, 0x7D, 0x58, 0x23, 0xD1, 0][..], // broadcast register
        &[0x62, 0xF3, 0x7D, 0xC8, 0x23, 0xD1, 0][..], // {z} with k0
        &[0x62, 0xF3, 0x7D, 0x48, 0x23][..],          // missing ModR/M
        &[0x62, 0xF3, 0x7D, 0x48, 0x23, 0xD1][..],    // missing imm8
    ] {
        assert!(
            matches!(
                lift_single(bytes),
                Err(LiftError::InvalidEncoding { .. }
                    | LiftError::Unsupported { .. }
                    | LiftError::Incomplete { .. })
            ),
            "invalid EVEX 128-bit chunk shuffle accepted: {bytes:02X?}",
        );
    }
}

#[test]
fn lift_legacy_vex_evex_pshufb_covers_lane_local_masks_and_e4nf_complete_memory() {
    let mmx = lift_single(&[0x0F, 0x38, 0x00, 0xC1]).unwrap();
    assert!(matches!(
        mmx.ops.as_slice(),
        [
            SmirOp {
                kind: OpKind::VByteShuffle {
                    dst: VReg::Arch(ArchReg::X86(X86Reg::Mm(0))),
                    src: VReg::Arch(ArchReg::X86(X86Reg::Mm(0))),
                    control: VReg::Arch(ArchReg::X86(X86Reg::Mm(1))),
                    lanes: 8,
                    block_lanes: 8,
                },
                x86_hint: Some(X86OpHint::SseOp {
                    prefix: X86SsePrefix::None,
                    opcode: 0x00,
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

    let mmx_mem = lift_single(&[0x0F, 0x38, 0x00, 0x40, 0x01]).unwrap();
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
    assert!(
        !mmx_mem
            .ops
            .iter()
            .any(|op| matches!(op.kind, OpKind::X86CheckAlignment { .. }))
    );

    let legacy = lift_single(&[0x66, 0x0F, 0x38, 0x00, 0xC1]).unwrap();
    assert_eq!(legacy.bytes_consumed, 5);
    assert!(matches!(
        legacy.ops.as_slice(),
        [SmirOp {
            kind: OpKind::VByteShuffle {
                dst: VReg::Arch(ArchReg::X86(X86Reg::Xmm(0))),
                src: VReg::Arch(ArchReg::X86(X86Reg::Xmm(0))),
                control: VReg::Arch(ArchReg::X86(X86Reg::Xmm(1))),
                lanes: 16,
                block_lanes: 16,
            },
            x86_hint: Some(X86OpHint::SseOp {
                prefix: X86SsePrefix::OpSize,
                opcode: 0x00,
            }),
            ..
        }]
    ));

    let legacy_mem = lift_single(&[0x66, 0x0F, 0x38, 0x00, 0x00]).unwrap();
    assert!(
        legacy_mem
            .ops
            .iter()
            .any(|op| matches!(op.kind, OpKind::X86CheckAlignment { alignment: 16, .. }))
    );
    assert!(legacy_mem.ops.iter().any(|op| matches!(
        (&op.kind, op.x86_hint),
        (
            OpKind::VLoad {
                width: VecWidth::V128,
                ..
            },
            Some(X86OpHint::VecAlign(X86VecAlign::Aligned))
        )
    )));
    assert!(legacy_mem.ops.iter().any(|op| matches!(
        op.kind,
        OpKind::VInsertLane {
            dst: VReg::Arch(ArchReg::X86(X86Reg::Xmm(0))),
            elem: VecElementType::I8,
            ..
        }
    )));

    for (bytes, width, lanes) in [
        (&[0xC4, 0xE2, 0x71, 0x00, 0xC2][..], VecWidth::V128, 16),
        (&[0xC4, 0xE2, 0x75, 0x00, 0xC2][..], VecWidth::V256, 32),
    ] {
        let reg = |index| {
            let register = match width {
                VecWidth::V128 => X86Reg::Xmm(index),
                VecWidth::V256 => X86Reg::Ymm(index),
                _ => panic!("unexpected VEX width {width:?}"),
            };
            VReg::Arch(ArchReg::X86(register))
        };
        let lifted = lift_single(bytes).unwrap();
        assert!(matches!(
            lifted.ops.last().unwrap().kind,
            OpKind::VByteShuffle {
                dst,
                src,
                control,
                lanes: actual_lanes,
                block_lanes: 16,
            } if dst == reg(0)
                && src == reg(1)
                && control == reg(2)
                && actual_lanes == lanes
        ));
        assert!(matches!(
            lifted.ops.last().unwrap().x86_hint,
            Some(X86OpHint::VexOp {
                map: X86VecMap::Map0F38,
                pp: X86SsePrefix::OpSize,
                opcode: 0x00,
                width: encoded_width,
                w: false,
            }) if encoded_width == width
        ));
    }

    let evex = lift_single(&[0x62, 0xF2, 0x75, 0x49, 0x00, 0xC2]).unwrap();
    assert!(evex.ops.iter().any(|op| matches!(
        (&op.kind, op.x86_hint),
        (
            OpKind::VByteShuffle {
                dst: VReg::Virtual(_),
                src: VReg::Arch(ArchReg::X86(X86Reg::Zmm(1))),
                control: VReg::Arch(ArchReg::X86(X86Reg::Zmm(2))),
                lanes: 64,
                block_lanes: 16,
            },
            Some(X86OpHint::EvexOp {
                map: X86VecMap::Map0F38,
                pp: X86SsePrefix::OpSize,
                opcode: 0x00,
                width: VecWidth::V512,
                w: false,
            })
        )
    )));
    assert!(evex.ops.iter().any(|op| matches!(
        op.kind,
        OpKind::VInsertLane {
            dst: VReg::Arch(ArchReg::X86(X86Reg::Zmm(0))),
            elem: VecElementType::I8,
            ..
        }
    )));

    // LLVM 20: EVEX.R'/V'/X select ZMM16/17/18. Unmasked register forms
    // are atomic native candidates; masked forms retain virtual raw state.
    let high_unmasked = lift_single(&[0x62, 0xA2, 0x75, 0x40, 0x00, 0xC2]).unwrap();
    assert!(matches!(
        high_unmasked.ops.as_slice(),
        [SmirOp {
            kind: OpKind::VByteShuffle {
                dst: VReg::Arch(ArchReg::X86(X86Reg::Zmm(16))),
                src: VReg::Arch(ArchReg::X86(X86Reg::Zmm(17))),
                control: VReg::Arch(ArchReg::X86(X86Reg::Zmm(18))),
                lanes: 64,
                block_lanes: 16,
            },
            x86_hint: Some(X86OpHint::EvexOp {
                map: X86VecMap::Map0F38,
                pp: X86SsePrefix::OpSize,
                opcode: 0x00,
                width: VecWidth::V512,
                w: false,
            }),
            ..
        }]
    ));

    // A Full Mem disp8*N of 1 addresses 64 bytes for EVEX.512.
    let high = lift_single(&[0x62, 0xA2, 0x75, 0xC3, 0x00, 0xC2]).unwrap();
    assert!(high.ops.iter().any(|op| matches!(
        op.kind,
        OpKind::VByteShuffle {
            src: VReg::Arch(ArchReg::X86(X86Reg::Zmm(17))),
            control: VReg::Arch(ArchReg::X86(X86Reg::Zmm(18))),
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

    let masked_mem = lift_single(&[0x62, 0xF2, 0x75, 0x49, 0x00, 0x40, 0x01]).unwrap();
    assert_eq!(
        masked_mem
            .ops
            .iter()
            .filter(|op| matches!(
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
            ))
            .count(),
        1
    );
    assert!(
        !masked_mem
            .ops
            .iter()
            .any(|op| matches!(op.kind, OpKind::PredLoad { .. }))
    );

    // W is ignored; EVEX.b is reserved because PSHUFB has no broadcast.
    let wig = lift_single(&[0x62, 0xF2, 0xF5, 0x08, 0x00, 0xC1]).unwrap();
    assert!(matches!(
        wig.ops.last().and_then(|op| op.x86_hint),
        Some(X86OpHint::EvexOp { w: true, .. })
    ));
    for bytes in [
        &[0x0F, 0x38, 0x00][..],                   // missing ModR/M
        &[0xF3, 0x66, 0x0F, 0x38, 0x00, 0xC1][..], // conflicting prefix
        &[0xF0, 0x66, 0x0F, 0x38, 0x00, 0xC1][..], // LOCK
        &[0xC4, 0xE2, 0x70, 0x00, 0xC1][..],       // VEX.pp != 66
        &[0xC4, 0xE2, 0x71, 0x00][..],             // missing ModR/M
        &[0x62, 0xF2, 0x75, 0x88, 0x00, 0xC1][..], // {z} with k0
        &[0x62, 0xF2, 0x75, 0x18, 0x00, 0xC1][..], // EVEX.b reserved
        &[0x62, 0xF2, 0x75, 0x68, 0x00, 0xC1][..], // EVEX.L'L=3
    ] {
        assert!(
            matches!(
                lift_single(bytes),
                Err(LiftError::InvalidEncoding { .. }
                    | LiftError::Unsupported { .. }
                    | LiftError::Incomplete { .. })
            ),
            "invalid PSHUFB encoding accepted: {bytes:02X?}",
        );
    }
}

#[test]
fn lift_vdbpsadbw_decomposes_shuffle_sad_masks_and_full_tuple_memory() {
    let high = lift_single(&[0x62, 0xA3, 0x6D, 0xC3, 0x42, 0xCB, 0xE4]).unwrap();
    assert_eq!(high.bytes_consumed, 7);
    assert_eq!(
        high.ops
            .iter()
            .filter_map(|op| match op.kind {
                OpKind::VMpsadbw {
                    dst: VReg::Virtual(_),
                    src1: VReg::Virtual(_),
                    src2: VReg::Arch(ArchReg::X86(X86Reg::Zmm(18))),
                    mask: None,
                    width: VecWidth::V512,
                    imm,
                    zeroing: false,
                } => Some(imm),
                _ => None,
            })
            .collect::<Vec<_>>(),
        vec![0, 9, 54, 63],
    );
    assert!(high.ops.iter().any(|op| matches!(
        op.kind,
        OpKind::VExtractLane {
            vec: VReg::Arch(ArchReg::X86(X86Reg::Zmm(19))),
            lane: 15,
            elem: VecElementType::I32,
            ..
        }
    )));
    assert!(high.ops.iter().any(|op| matches!(
        op.kind,
        OpKind::VInsertLane {
            dst: VReg::Arch(ArchReg::X86(X86Reg::Zmm(17))),
            elem: VecElementType::I16,
            ..
        }
    )));

    let ymm = lift_single(&[0x62, 0x53, 0x35, 0x28, 0x42, 0xC2, 0x63]).unwrap();
    assert_eq!(ymm.bytes_consumed, 7);
    assert_eq!(
        ymm.ops
            .iter()
            .filter(|op| matches!(
                op.kind,
                OpKind::VMpsadbw {
                    width: VecWidth::V256,
                    ..
                }
            ))
            .count(),
        4,
    );
    assert!(matches!(
        ymm.ops.last().map(|op| &op.kind),
        Some(OpKind::VMov {
            dst: VReg::Arch(ArchReg::X86(X86Reg::Ymm(8))),
            width: VecWidth::V256,
            ..
        })
    ));

    // E4NF uses a complete, non-fault-suppressible source read. FULLMEM
    // disp8 scales by the selected vector length.
    let memory = lift_single(&[0x62, 0xF3, 0x6D, 0x4A, 0x42, 0x48, 0x02, 0xA5]).unwrap();
    let load = memory
        .ops
        .iter()
        .position(|op| {
            matches!(
                op.kind,
                OpKind::VLoad {
                    addr: Address::BaseOffset { offset: 128, .. },
                    width: VecWidth::V512,
                    ..
                }
            )
        })
        .unwrap();
    let first_sad = memory
        .ops
        .iter()
        .position(|op| matches!(op.kind, OpKind::VMpsadbw { .. }))
        .unwrap();
    assert!(load < first_sad);
    assert!(
        !memory
            .ops
            .iter()
            .any(|op| matches!(op.kind, OpKind::PredLoad { .. }))
    );

    for bytes in [
        &[0x62, 0xF3, 0xED, 0x48, 0x42, 0xC8, 0][..], // W=1
        &[0x62, 0xF3, 0x6D, 0x68, 0x42, 0xC8, 0][..], // L'L=3
        &[0x62, 0xF3, 0x6D, 0x18, 0x42, 0xC8, 0][..], // EVEX.b register
        &[0x62, 0xF3, 0x6D, 0x58, 0x42, 0x08, 0][..], // EVEX.b memory
        &[0x62, 0xF3, 0x6D, 0x88, 0x42, 0xC8, 0][..], // zeroing with k0
        &[0x62, 0xF3, 0x6C, 0x48, 0x42, 0xC8, 0][..], // pp != 66/F3
        &[0x62, 0xF3, 0x6D, 0x48, 0x42, 0xC8][..],    // missing imm8
    ] {
        assert!(
            matches!(
                lift_single(bytes),
                Err(LiftError::InvalidEncoding { .. }
                    | LiftError::Unsupported { .. }
                    | LiftError::Incomplete { .. })
            ),
            "invalid VDBPSADBW encoding accepted: {bytes:02X?}",
        );
    }
}

#[test]
fn lift_evex_packed_immediate_shuffle_covers_masks_broadcast_and_reserved_bits() {
    for (bytes, width, elem, lanes) in [
        (
            &[0x62, 0xA1, 0x7D, 0x0B, 0x70, 0xCA, 0x1B][..],
            VecWidth::V128,
            VecElementType::I32,
            4usize,
        ),
        (
            &[0x62, 0xA1, 0x7E, 0x0B, 0x70, 0xCA, 0x1B][..],
            VecWidth::V128,
            VecElementType::I16,
            8,
        ),
        (
            &[0x62, 0xA1, 0x7F, 0x0B, 0x70, 0xCA, 0x1B][..],
            VecWidth::V128,
            VecElementType::I16,
            8,
        ),
        (
            &[0x62, 0xA1, 0x7D, 0x2B, 0x70, 0xCA, 0x1B][..],
            VecWidth::V256,
            VecElementType::I32,
            8,
        ),
        (
            &[0x62, 0xA1, 0x7E, 0xAB, 0x70, 0xCA, 0x1B][..],
            VecWidth::V256,
            VecElementType::I16,
            16,
        ),
        (
            &[0x62, 0xA1, 0x7F, 0xAB, 0x70, 0xCA, 0x1B][..],
            VecWidth::V256,
            VecElementType::I16,
            16,
        ),
        (
            &[0x62, 0xA1, 0x7D, 0x4B, 0x70, 0xCA, 0x1B][..],
            VecWidth::V512,
            VecElementType::I32,
            16,
        ),
        (
            &[0x62, 0xA1, 0x7E, 0x4B, 0x70, 0xCA, 0x1B][..],
            VecWidth::V512,
            VecElementType::I16,
            32,
        ),
        (
            &[0x62, 0xA1, 0x7F, 0x4B, 0x70, 0xCA, 0x1B][..],
            VecWidth::V512,
            VecElementType::I16,
            32,
        ),
    ] {
        let result = lift_single(bytes).unwrap();
        assert_eq!(result.bytes_consumed, bytes.len());
        assert!(result.ops.iter().any(|op| matches!(op.kind, OpKind::VShuffle {
                src1: VReg::Arch(ArchReg::X86(src)), elem: actual_elem, lanes: actual_lanes, ..
            } if src == match width { VecWidth::V128 => X86Reg::Xmm(18), VecWidth::V256 => X86Reg::Ymm(18), VecWidth::V512 => X86Reg::Zmm(18), _ => unreachable!() }
                && actual_elem == elem && usize::from(actual_lanes) == lanes)));
        assert_eq!(
            result
                .ops
                .iter()
                .filter(|op| matches!(op.kind, OpKind::Select { .. }))
                .count(),
            lanes
        );
    }

    let full = lift_single(&[0x62, 0xE1, 0x7E, 0x4B, 0x70, 0x48, 0x7F, 0x1B]).unwrap();
    assert!(full.ops.iter().any(|op| matches!(
        op.kind,
        OpKind::VLoad {
            addr: Address::BaseOffset { offset: 8128, .. },
            width: VecWidth::V512,
            ..
        }
    )));
    let broadcast = lift_single(&[0x62, 0xE1, 0x7D, 0x5B, 0x70, 0x48, 0x7F, 0x1B]).unwrap();
    assert!(broadcast.ops.iter().any(|op| matches!(
        op.kind,
        OpKind::Load {
            addr: Address::BaseOffset { offset: 508, .. },
            width: MemWidth::B4,
            ..
        }
    )));
    assert!(broadcast.ops.iter().any(|op| matches!(
        op.kind,
        OpKind::VBroadcast {
            elem: VecElementType::I32,
            lanes: 16,
            ..
        }
    )));

    for bytes in [
        &[0x62, 0xA1, 0xFD, 0x0B, 0x70, 0xCA, 0x1B][..],
        &[0x62, 0xA1, 0x75, 0x0B, 0x70, 0xCA, 0x1B][..],
        &[0x62, 0xA1, 0x7D, 0x03, 0x70, 0xCA, 0x1B][..],
        &[0x62, 0xA1, 0x7D, 0x6B, 0x70, 0xCA, 0x1B][..],
        &[0x62, 0xA1, 0x7D, 0x80, 0x70, 0xCA, 0x1B][..],
        &[0x62, 0xA1, 0x7D, 0x1B, 0x70, 0xCA, 0x1B][..],
        &[0x62, 0xE1, 0x7E, 0x5B, 0x70, 0x08, 0x1B][..],
        &[0x62, 0xA1, 0x7D, 0x0B, 0x70, 0xCA][..],
    ] {
        assert!(
            matches!(
                lift_single(bytes),
                Err(LiftError::InvalidEncoding { .. }
                    | LiftError::Incomplete { .. }
                    | LiftError::Unsupported { .. })
            ),
            "invalid EVEX packed shuffle accepted: {bytes:02X?}"
        );
    }
}
