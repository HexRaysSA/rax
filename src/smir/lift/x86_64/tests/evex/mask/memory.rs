use super::*;

#[test]
fn lift_vex_evex_gather_covers_vsib_shapes_masks_extensions_and_invalids() {
    for (bytes, elem, lanes, dst, index, pred_width) in [
        (
            &[0xC4, 0xE2, 0x75, 0x90, 0x1C, 0x90][..],
            VecElementType::I32,
            8usize,
            X86Reg::Ymm(3),
            X86Reg::Ymm(2),
            MemWidth::B4,
        ),
        (
            &[0xC4, 0xE2, 0x75, 0x91, 0x5C, 0x90, 0x04][..],
            VecElementType::I32,
            4,
            X86Reg::Xmm(3),
            X86Reg::Ymm(2),
            MemWidth::B4,
        ),
        (
            &[0xC4, 0xE2, 0xDD, 0x90, 0x74, 0x68, 0x08][..],
            VecElementType::I64,
            4,
            X86Reg::Ymm(6),
            X86Reg::Xmm(5),
            MemWidth::B8,
        ),
        (
            &[0xC4, 0x02, 0xAD, 0x91, 0x6C, 0x23, 0x20][..],
            VecElementType::I64,
            4,
            X86Reg::Ymm(13),
            X86Reg::Ymm(12),
            MemWidth::B8,
        ),
        (
            &[0xC4, 0xC2, 0x5D, 0x93, 0x74, 0x68, 0x08][..],
            VecElementType::I32,
            4,
            X86Reg::Xmm(6),
            X86Reg::Ymm(5),
            MemWidth::B4,
        ),
        (
            &[0xC4, 0x02, 0xC5, 0x92, 0x4C, 0xC1, 0x10][..],
            VecElementType::I64,
            4,
            X86Reg::Ymm(9),
            X86Reg::Xmm(8),
            MemWidth::B8,
        ),
        (
            &[0xC4, 0xE2, 0x75, 0x92, 0x1C, 0x90][..],
            VecElementType::I32,
            8,
            X86Reg::Ymm(3),
            X86Reg::Ymm(2),
            MemWidth::B4,
        ),
        (
            &[0xC4, 0xC2, 0xDD, 0x93, 0x74, 0x68, 0x08][..],
            VecElementType::I64,
            4,
            X86Reg::Ymm(6),
            X86Reg::Ymm(5),
            MemWidth::B8,
        ),
        (
            &[0x62, 0xE2, 0x7D, 0x43, 0x92, 0x14, 0x88][..],
            VecElementType::I32,
            16,
            X86Reg::Zmm(18),
            X86Reg::Zmm(17),
            MemWidth::B4,
        ),
        (
            &[0x62, 0xF2, 0x7D, 0x29, 0x90, 0x1C, 0x90][..],
            VecElementType::I32,
            8,
            X86Reg::Ymm(3),
            X86Reg::Ymm(2),
            MemWidth::B4,
        ),
        (
            &[0x62, 0xF2, 0x7D, 0x2A, 0x91, 0x5C, 0x90, 0x01][..],
            VecElementType::I32,
            4,
            X86Reg::Xmm(3),
            X86Reg::Ymm(2),
            MemWidth::B4,
        ),
        (
            &[0x62, 0xF2, 0xFD, 0x2B, 0x91, 0x5C, 0x50, 0x01][..],
            VecElementType::I64,
            4,
            X86Reg::Ymm(3),
            X86Reg::Ymm(2),
            MemWidth::B8,
        ),
        (
            &[0x62, 0xF2, 0xFD, 0x2C, 0x92, 0x5C, 0xD0, 0x02][..],
            VecElementType::I64,
            4,
            X86Reg::Ymm(3),
            X86Reg::Xmm(2),
            MemWidth::B8,
        ),
        (
            &[0x62, 0xF2, 0xFD, 0x2D, 0x93, 0x5C, 0x90, 0x04][..],
            VecElementType::I64,
            4,
            X86Reg::Ymm(3),
            X86Reg::Ymm(2),
            MemWidth::B8,
        ),
        (
            &[0x62, 0xC2, 0xFD, 0x45, 0x90, 0x64, 0xD8, 0x02][..],
            VecElementType::I64,
            8,
            X86Reg::Zmm(20),
            X86Reg::Ymm(19),
            MemWidth::B8,
        ),
        (
            &[0x62, 0xC2, 0x7D, 0x46, 0x93, 0x74, 0x69, 0x08][..],
            VecElementType::I32,
            8,
            X86Reg::Ymm(22),
            X86Reg::Zmm(21),
            MemWidth::B4,
        ),
    ] {
        let result = lift_single(bytes).unwrap();
        assert_eq!(result.bytes_consumed, bytes.len(), "{bytes:02X?}");
        assert_eq!(
            result
                .ops
                .iter()
                .filter(|op| matches!(
                    op.kind,
                    OpKind::PredLoad { width, .. } if width == pred_width
                ))
                .count(),
            lanes,
            "{bytes:02X?}",
        );
        assert!(result.ops.iter().any(|op| matches!(
            op.kind,
            OpKind::VExtractLane {
                vec: VReg::Arch(ArchReg::X86(actual)),
                sign: SignExtend::Sign,
                ..
            } if actual == index
        )));
        assert!(result.ops.iter().any(|op| matches!(
            op.kind,
            OpKind::VInsertLane {
                dst: VReg::Arch(ArchReg::X86(actual)),
                elem: actual_elem,
                ..
            } if actual == dst && actual_elem == elem
        )));
        assert!(
            result
                .ops
                .iter()
                .all(|op| op.kind.flags_written().is_empty())
        );
    }

    let addr32 = lift_single(&[0x67, 0xC4, 0xE2, 0x75, 0x90, 0x5C, 0x90, 0x04]).unwrap();
    assert_eq!(addr32.bytes_consumed, 8);
    assert!(addr32.ops.iter().any(|op| matches!(
        op.kind,
        OpKind::Add {
            width: OpWidth::W32,
            flags: FlagUpdate::None,
            ..
        }
    )));
    let segmented = lift_single(&[0x64, 0xC4, 0xE2, 0x75, 0x90, 0x5C, 0x90, 0x04]).unwrap();
    assert!(segmented.ops.iter().any(|op| matches!(
        op.kind,
        OpKind::PredLoad {
            addr: Address::SegmentRel {
                segment: VReg::Arch(ArchReg::X86(X86Reg::FsBase)),
                ..
            },
            ..
        }
    )));

    for bytes in [
        &[0xC4, 0xE2, 0x75, 0x90, 0xD8][..],       // memory/VSIB required
        &[0xC4, 0xE2, 0x75, 0x90, 0x18][..],       // SIB required
        &[0xC4, 0xE2, 0x75, 0x90, 0x1C, 0x98][..], // destination aliases index
        &[0xC4, 0xE2, 0x65, 0x90, 0x1C, 0x90][..], // destination aliases mask
        &[0xC4, 0xE2, 0x6D, 0x90, 0x1C, 0x90][..], // index aliases mask
        &[0xC4, 0xE2, 0x74, 0x90, 0x1C, 0x90][..], // mandatory 66 absent
        &[0x62, 0xE2, 0x7D, 0x40, 0x92, 0x14, 0x88][..], // EVEX k0
        &[0x62, 0xE2, 0x7D, 0xC3, 0x92, 0x14, 0x88][..], // EVEX zeroing
        &[0x62, 0xE2, 0x7D, 0x53, 0x92, 0x14, 0x88][..], // EVEX.b
        &[0x62, 0xE2, 0x75, 0x43, 0x92, 0x14, 0x88][..], // EVEX.vvvv reserved
        &[0x62, 0xE2, 0x7D, 0x43, 0x92, 0x14, 0x90][..], // EVEX dest/index alias
    ] {
        assert!(
            matches!(
                lift_single(bytes),
                Err(LiftError::InvalidEncoding { .. } | LiftError::Unsupported { .. })
            ),
            "invalid gather accepted: {bytes:02X?}",
        );
    }
}

#[test]
fn lift_evex_scatter_covers_integer_float_layouts_vsib_masks_and_invalids() {
    for (bytes, stores, width) in [
        (
            &[0x62, 0xF2, 0x7D, 0x09, 0xA0, 0x0C, 0x90][..],
            4,
            MemWidth::B4,
        ),
        (
            &[0x62, 0xC2, 0xFD, 0x07, 0xA0, 0x4C, 0xD5, 0x01][..],
            2,
            MemWidth::B8,
        ),
        (
            &[0x62, 0xF2, 0x7D, 0x2A, 0xA1, 0x24, 0x58][..],
            4,
            MemWidth::B4,
        ),
        (
            &[0x62, 0xC2, 0xFD, 0x43, 0xA1, 0x6C, 0xE1, 0x08][..],
            8,
            MemWidth::B8,
        ),
        (
            &[0x62, 0xF2, 0x7D, 0x29, 0xA2, 0x0C, 0x90][..],
            8,
            MemWidth::B4,
        ),
        (
            &[0x62, 0xF2, 0xFD, 0x29, 0xA2, 0x0C, 0xD0][..],
            4,
            MemWidth::B8,
        ),
        (
            &[0x62, 0xF2, 0x7D, 0x49, 0xA3, 0x0C, 0x90][..],
            8,
            MemWidth::B4,
        ),
        (
            &[0x62, 0xF2, 0xFD, 0x49, 0xA3, 0x0C, 0xD0][..],
            8,
            MemWidth::B8,
        ),
    ] {
        let lifted = lift_single(bytes).unwrap();
        assert_eq!(lifted.bytes_consumed, bytes.len());
        assert_eq!(
                lifted
                    .ops
                    .iter()
                    .filter(|op| matches!(op.kind, OpKind::PredStore { width: actual, .. } if actual == width))
                    .count(),
                stores
            );
        let last_store = lifted
            .ops
            .iter()
            .rposition(|op| matches!(op.kind, OpKind::PredStore { .. }))
            .unwrap();
        assert!(lifted.ops[last_store + 1..].iter().any(|op| matches!(
            op.kind,
            OpKind::And {
                dst: VReg::Arch(ArchReg::X86(X86Reg::K(_))),
                ..
            }
        )));
    }

    for bytes in [
        &[0xC4, 0xE2, 0x7D, 0xA0, 0x0C, 0x90][..], // EVEX-only
        &[0x62, 0xF2, 0x7C, 0x09, 0xA0, 0x0C, 0x90][..], // mandatory 66 absent
        &[0x62, 0xF2, 0x7D, 0x08, 0xA0, 0x0C, 0x90][..], // k0 reserved
        &[0x62, 0xF2, 0x7D, 0x89, 0xA0, 0x0C, 0x90][..], // {z} reserved
        &[0x62, 0xF2, 0x75, 0x09, 0xA0, 0x0C, 0x90][..], // EVEX.vvvv reserved
        &[0x62, 0xF2, 0x7D, 0x19, 0xA0, 0x0C, 0x90][..], // EVEX.b reserved
        &[0x62, 0xF2, 0x7D, 0x09, 0xA0, 0xC1][..], // register destination
        &[0x62, 0xF2, 0x7D, 0x09, 0xA0, 0x08][..], // non-VSIB memory
    ] {
        assert!(
            matches!(
                lift_single(bytes),
                Err(LiftError::InvalidEncoding { .. } | LiftError::Unsupported { .. })
            ),
            "accepted reserved scatter encoding {bytes:02X?}"
        );
    }
}

#[test]
fn lift_evex_aligned_moves_masks_every_element_and_checks_alignment_first() {
    for (bytes, elem, lanes, dst) in [
        (
            &[0x62, 0xF1, 0x7C, 0x49, 0x28, 0xD1][..],
            VecElementType::F32,
            16,
            X86Reg::Zmm(2),
        ),
        (
            &[0x62, 0xF1, 0xFD, 0xCA, 0x28, 0xE3][..],
            VecElementType::F64,
            8,
            X86Reg::Zmm(4),
        ),
        (
            &[0x62, 0xA1, 0x7D, 0x49, 0x6F, 0xC8][..],
            VecElementType::I32,
            16,
            X86Reg::Zmm(17),
        ),
        (
            &[0x62, 0xF1, 0xFD, 0xCA, 0x6F, 0xE3][..],
            VecElementType::I64,
            8,
            X86Reg::Zmm(4),
        ),
    ] {
        let lifted = lift_single(bytes).unwrap();
        assert_eq!(
            lifted
                .ops
                .iter()
                .filter(|op| matches!(
                    op.kind,
                    OpKind::VInsertLane {
                        dst: VReg::Arch(ArchReg::X86(actual_dst)),
                        elem: actual_elem,
                        ..
                    } if actual_dst == dst && actual_elem == elem
                ))
                .count(),
            lanes,
            "masked aligned register move: {bytes:02X?}"
        );
    }

    for (bytes, elem, mem_width, alignment, lanes) in [
        (
            &[0x62, 0xF1, 0x7C, 0x09, 0x28, 0x10][..],
            VecElementType::F32,
            MemWidth::B4,
            16,
            4,
        ),
        (
            &[0x62, 0xF1, 0xFD, 0x2A, 0x28, 0x10][..],
            VecElementType::F64,
            MemWidth::B8,
            32,
            4,
        ),
        (
            &[0x62, 0xF1, 0x7D, 0x4B, 0x6F, 0x28][..],
            VecElementType::I32,
            MemWidth::B4,
            64,
            16,
        ),
        (
            &[0x62, 0xF1, 0xFD, 0x4C, 0x6F, 0x28][..],
            VecElementType::I64,
            MemWidth::B8,
            64,
            8,
        ),
    ] {
        let lifted = lift_single(bytes).unwrap();
        let check = lifted
            .ops
            .iter()
            .position(|op| {
                matches!(
                    op.kind,
                    OpKind::X86CheckAlignment { alignment: actual, .. }
                        if actual == alignment
                )
            })
            .unwrap();
        let first_load = lifted
            .ops
            .iter()
            .position(|op| {
                matches!(
                    op.kind,
                    OpKind::PredLoad {
                        width: actual,
                        ..
                    } if actual == mem_width
                )
            })
            .unwrap();
        assert!(check < first_load, "Type E1 ordering: {bytes:02X?}");
        assert_eq!(
            lifted
                .ops
                .iter()
                .filter(|op| matches!(
                    op.kind,
                    OpKind::PredLoad {
                        width: actual,
                        ..
                    } if actual == mem_width
                ))
                .count(),
            lanes
        );
        assert_eq!(
            lifted
                .ops
                .iter()
                .filter(|op| matches!(
                    op.kind,
                    OpKind::VInsertLane {
                        elem: actual,
                        ..
                    } if actual == elem
                ))
                .count(),
            lanes * 2
        );
    }

    for (bytes, mem_width, alignment, lanes) in [
        (
            &[0x62, 0xF1, 0x7C, 0x09, 0x29, 0x08][..],
            MemWidth::B4,
            16,
            4,
        ),
        (
            &[0x62, 0xF1, 0xFD, 0x2A, 0x29, 0x08][..],
            MemWidth::B8,
            32,
            4,
        ),
        (
            &[0x62, 0xF1, 0x7D, 0x4B, 0x7F, 0x08][..],
            MemWidth::B4,
            64,
            16,
        ),
        (
            &[0x62, 0xF1, 0xFD, 0x4C, 0x7F, 0x08][..],
            MemWidth::B8,
            64,
            8,
        ),
    ] {
        let lifted = lift_single(bytes).unwrap();
        let check = lifted
            .ops
            .iter()
            .position(|op| {
                matches!(
                    op.kind,
                    OpKind::X86CheckAlignment { alignment: actual, .. }
                        if actual == alignment
                )
            })
            .unwrap();
        let first_store = lifted
            .ops
            .iter()
            .position(|op| {
                matches!(
                    op.kind,
                    OpKind::PredStore {
                        width: actual,
                        ..
                    } if actual == mem_width
                )
            })
            .unwrap();
        assert!(check < first_store, "Type E1 ordering: {bytes:02X?}");
        assert_eq!(
            lifted
                .ops
                .iter()
                .filter(|op| matches!(
                    op.kind,
                    OpKind::PredStore {
                        width: actual,
                        ..
                    } if actual == mem_width
                ))
                .count(),
            lanes
        );
    }

    for bytes in [
        &[0x62, 0xF1, 0x7C, 0x49, 0x28, 0x50, 0x01][..],
        &[0x62, 0xF1, 0xFD, 0x4B, 0x7F, 0x58, 0x01][..],
    ] {
        let lifted = lift_single(bytes).unwrap();
        assert!(lifted.ops.iter().any(|op| matches!(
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
    }

    let high_store = lift_single(&[0x62, 0xC1, 0xFD, 0x4C, 0x29, 0x29]).unwrap();
    assert!(high_store.ops.iter().any(|op| matches!(
        op.kind,
        OpKind::VExtractLane {
            vec: VReg::Arch(ArchReg::X86(X86Reg::Zmm(21))),
            elem: VecElementType::F64,
            ..
        }
    )));

    for bytes in [
        &[0x62, 0xF1, 0x7C, 0xC8, 0x28, 0xC1][..], // {z} with k0
        &[0x62, 0xF1, 0x7C, 0xC9, 0x29, 0x08][..], // {z} memory store
        &[0x62, 0xF1, 0xFC, 0x49, 0x28, 0xC1][..], // VMOVAPS with W=1
        &[0x62, 0xF1, 0x7D, 0x49, 0x28, 0xC1][..], // VMOVAPD with W=0
        &[0x62, 0xF1, 0x7C, 0x69, 0x28, 0xC1][..], // reserved L'L=3
        &[0x62, 0xF1, 0x7C, 0x59, 0x28, 0xC1][..], // reserved EVEX.b
        &[0x62, 0xF1, 0x74, 0x49, 0x28, 0xC1][..], // reserved vvvv
        &[0x62, 0xF1, 0x7C, 0x41, 0x28, 0xC1][..], // reserved V'
    ] {
        assert!(
            matches!(
                lift_single(bytes),
                Err(LiftError::InvalidEncoding { .. } | LiftError::Unsupported { .. })
            ),
            "invalid masked aligned move accepted: {bytes:02X?}"
        );
    }
}
