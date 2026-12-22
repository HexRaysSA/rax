use super::*;

#[test]
fn lift_evex_scalar_precision_conversion_family_masks_er_sae_map6_and_memory() {
    for (bytes, from, to) in [
        (
            &[0x62, 0xF1, 0xFF, 0x09, 0x5A, 0xCA][..],
            VecElementType::F64,
            VecElementType::F32,
        ),
        (
            &[0x62, 0xF1, 0x7E, 0x09, 0x5A, 0xCA][..],
            VecElementType::F32,
            VecElementType::F64,
        ),
        (
            &[0x62, 0xF5, 0xFF, 0x09, 0x5A, 0xCA][..],
            VecElementType::F64,
            VecElementType::F16,
        ),
        (
            &[0x62, 0xF5, 0x7E, 0x09, 0x5A, 0xCA][..],
            VecElementType::F16,
            VecElementType::F64,
        ),
        (
            &[0x62, 0xF5, 0x7C, 0x09, 0x1D, 0xCA][..],
            VecElementType::F32,
            VecElementType::F16,
        ),
        (
            &[0x62, 0xF6, 0x7C, 0x09, 0x13, 0xCA][..],
            VecElementType::F16,
            VecElementType::F32,
        ),
    ] {
        let result = lift_single(bytes).unwrap();
        assert!(matches!(
            result.ops.last().unwrap().kind,
            OpKind::X86FpConvert {
                dst: VReg::Arch(ArchReg::X86(X86Reg::Xmm(1))),
                merge: VReg::Arch(ArchReg::X86(X86Reg::Xmm(0))),
                src: VReg::Arch(ArchReg::X86(X86Reg::Xmm(2))),
                mask: Some(VReg::Arch(ArchReg::X86(X86Reg::K(1)))),
                from: actual_from,
                to: actual_to,
                mask_zeroing: false,
                round: FpRoundMode::Dynamic,
                suppress_exceptions: false,
                zero_upper: true,
            } if actual_from == from && actual_to == to
        ));
    }

    let er = lift_single(&[0x62, 0xF5, 0xFF, 0x59, 0x5A, 0xCA]).unwrap();
    assert!(matches!(
        er.ops.last().unwrap().kind,
        OpKind::X86FpConvert {
            from: VecElementType::F64,
            to: VecElementType::F16,
            round: FpRoundMode::RoundUp,
            suppress_exceptions: true,
            ..
        }
    ));
    let sae = lift_single(&[0x62, 0xF6, 0x7C, 0x19, 0x13, 0xCA]).unwrap();
    assert!(matches!(
        sae.ops.last().unwrap().kind,
        OpKind::X86FpConvert {
            from: VecElementType::F16,
            to: VecElementType::F32,
            round: FpRoundMode::Dynamic,
            suppress_exceptions: true,
            ..
        }
    ));

    let high = lift_single(&[0x62, 0xA6, 0x7C, 0x00, 0x13, 0xD1]).unwrap();
    assert!(matches!(
        high.ops.last().unwrap().kind,
        OpKind::X86FpConvert {
            dst: VReg::Arch(ArchReg::X86(X86Reg::Xmm(18))),
            merge: VReg::Arch(ArchReg::X86(X86Reg::Xmm(16))),
            src: VReg::Arch(ArchReg::X86(X86Reg::Xmm(17))),
            from: VecElementType::F16,
            to: VecElementType::F32,
            ..
        }
    ));

    for (bytes, offset, width) in [
        (
            &[0x62, 0xF5, 0x7C, 0x09, 0x1D, 0x48, 0x08][..],
            32i64,
            MemWidth::B4,
        ),
        (
            &[0x62, 0xF6, 0x7C, 0x09, 0x13, 0x48, 0x08][..],
            16,
            MemWidth::B2,
        ),
    ] {
        let result = lift_single(bytes).unwrap();
        assert!(result.ops.iter().any(|op| matches!(
            op.kind,
            OpKind::PredLoad {
                addr: Address::BaseOffset {
                    offset: actual_offset,
                    disp_size: DispSize::Disp8,
                    ..
                },
                width: actual_width,
                signed: SignExtend::Zero,
                ..
            } if actual_offset == offset && actual_width == width
        )));
    }

    for bytes in [
        &[0x62, 0xF6, 0x7C, 0x88, 0x13, 0xC2][..], // {z} without a mask
        &[0x62, 0xF5, 0xFF, 0x19, 0x5A, 0x00][..], // EVEX.b memory
        &[0x62, 0xF5, 0x7F, 0x08, 0x5A, 0xC2][..], // VCVTSD2SH W=0
        &[0x62, 0xF6, 0xFC, 0x08, 0x13, 0xC2][..], // VCVTSH2SS W=1
    ] {
        assert!(matches!(
            lift_single(bytes),
            Err(LiftError::InvalidEncoding { .. } | LiftError::Unsupported { .. })
        ));
    }
}

#[test]
fn lift_evex_vmovsh_covers_aliases_masks_load_store_fault_suppression_and_invalids() {
    let register = lift_single(&[0x62, 0xA5, 0x6E, 0x83, 0x10, 0xCB]).unwrap();
    assert_eq!(register.bytes_consumed, 6);
    assert!(register.ops.iter().any(|op| matches!(
        op.kind,
        OpKind::VExtractLane {
            vec: VReg::Arch(ArchReg::X86(X86Reg::Xmm(19))),
            lane: 0,
            elem: VecElementType::F16,
            ..
        }
    )));
    assert_eq!(
        register
            .ops
            .iter()
            .filter(|op| matches!(
                op.kind,
                OpKind::VExtractLane {
                    vec: VReg::Arch(ArchReg::X86(X86Reg::Xmm(18))),
                    lane: 1..=7,
                    elem: VecElementType::F16,
                    ..
                }
            ))
            .count(),
        7,
    );
    assert!(register.ops.iter().any(|op| matches!(
        op.kind,
        OpKind::VInsertLane {
            dst: VReg::Arch(ArchReg::X86(X86Reg::Xmm(17))),
            lane: 7,
            elem: VecElementType::F16,
            ..
        }
    )));

    let register_alias = lift_single(&[0x62, 0xF5, 0x6E, 0x0A, 0x11, 0xD9]).unwrap();
    assert!(register_alias.ops.iter().any(|op| matches!(
        op.kind,
        OpKind::VExtractLane {
            vec: VReg::Arch(ArchReg::X86(X86Reg::Xmm(3))),
            lane: 0,
            elem: VecElementType::F16,
            ..
        }
    )));
    assert!(register_alias.ops.iter().any(|op| matches!(
        op.kind,
        OpKind::VInsertLane {
            dst: VReg::Arch(ArchReg::X86(X86Reg::Xmm(1))),
            lane: 7,
            elem: VecElementType::F16,
            ..
        }
    )));

    let load = lift_single(&[0x62, 0xF5, 0x7E, 0x0A, 0x10, 0x48, 0x7F]).unwrap();
    assert!(load.ops.iter().any(|op| matches!(
        op.kind,
        OpKind::PredLoad {
            addr: Address::BaseOffset { offset: 254, .. },
            width: MemWidth::B2,
            ..
        }
    )));
    assert!(matches!(
        load.ops.last().unwrap().kind,
        OpKind::VBroadcast {
            dst: VReg::Arch(ArchReg::X86(X86Reg::Xmm(1))),
            elem: VecElementType::F16,
            lanes: 1,
            ..
        }
    ));

    let store = lift_single(&[0x62, 0xF5, 0x7E, 0x0A, 0x11, 0x50, 0x7F]).unwrap();
    assert!(store.ops.iter().any(|op| matches!(
        op.kind,
        OpKind::VExtractLane {
            vec: VReg::Arch(ArchReg::X86(X86Reg::Xmm(2))),
            lane: 0,
            elem: VecElementType::F16,
            ..
        }
    )));
    assert!(matches!(
        store.ops.last().unwrap().kind,
        OpKind::PredStore {
            addr: Address::BaseOffset { offset: 254, .. },
            width: MemWidth::B2,
            ..
        }
    ));

    // LLIG leaves L'L uninterpreted for every VMOVSH form.
    assert!(lift_single(&[0x62, 0xF5, 0x7E, 0x68, 0x10, 0xCB]).is_ok());

    for invalid in [
        &[0x62, 0xF5, 0xFE, 0x08, 0x10, 0xCB][..], // W=1
        &[0x62, 0xF5, 0x7E, 0x18, 0x10, 0xCB][..], // EVEX.b
        &[0x62, 0xF5, 0x7E, 0x88, 0x10, 0xCB][..], // {z} with k0
        &[0x62, 0xF5, 0x7D, 0x08, 0x10, 0xCB][..], // pp != F3
        &[0x62, 0xF5, 0x6E, 0x08, 0x10, 0x08][..], // memory load reserved vvvv
        &[0x62, 0xF5, 0x7E, 0x8A, 0x11, 0x10][..], // memory store cannot zero
        &[0x62, 0xF5, 0x6E, 0x0A, 0x11, 0x10][..], // memory store reserved vvvv
    ] {
        assert!(lift_single(invalid).is_err(), "accepted {invalid:02X?}");
    }
}
