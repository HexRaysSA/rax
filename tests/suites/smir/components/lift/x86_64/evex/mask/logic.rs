use super::*;

#[test]
fn lift_evex_packed_logic_models_masks_broadcast_high_regs_and_invalid_forms() {
    let high = lift_single(&[0x62, 0xA1, 0x7C, 0x40, 0x55, 0xD1]).unwrap();
    assert!(matches!(
        high.ops.as_slice(),
        [SmirOp {
            kind: OpKind::VAndNot {
                dst: VReg::Arch(ArchReg::X86(X86Reg::Zmm(18))),
                src1: VReg::Arch(ArchReg::X86(X86Reg::Zmm(16))),
                src2: VReg::Arch(ArchReg::X86(X86Reg::Zmm(17))),
                width: VecWidth::V512,
            },
            ..
        }]
    ));

    for (opcode, expected) in [(0x54, "and"), (0x55, "andn"), (0x56, "or"), (0x57, "xor")] {
        let result = lift_single(&[0x62, 0xF1, 0x7C, 0xC9, opcode, 0xD1]).unwrap();
        assert!(result.ops.iter().any(|op| match (&op.kind, expected) {
            (OpKind::VAnd { width, .. }, "and")
            | (OpKind::VAndNot { width, .. }, "andn")
            | (OpKind::VOr { width, .. }, "or")
            | (OpKind::VXor { width, .. }, "xor") => *width == VecWidth::V512,
            _ => false,
        }));
        assert_eq!(
            result
                .ops
                .iter()
                .filter(|op| matches!(
                    op.kind,
                    OpKind::Select {
                        width: OpWidth::W32,
                        ..
                    }
                ))
                .count(),
            16,
            "opcode {opcode:02X}: one mask select per dword lane",
        );
        assert!(result.ops.iter().any(|op| matches!(
            op.kind,
            OpKind::VInsertLane {
                dst: VReg::Arch(ArchReg::X86(X86Reg::Zmm(2))),
                elem: VecElementType::F32,
                lane: 15,
                ..
            }
        )));
    }
    let pd = lift_single(&[0x62, 0xF1, 0xFD, 0x49, 0x55, 0xD1]).unwrap();
    assert_eq!(
        pd.ops
            .iter()
            .filter(|op| matches!(
                op.kind,
                OpKind::Select {
                    width: OpWidth::W64,
                    ..
                }
            ))
            .count(),
        8,
    );
    assert!(pd.ops.iter().any(|op| matches!(
        op.kind,
        OpKind::VInsertLane {
            elem: VecElementType::F64,
            lane: 7,
            ..
        }
    )));

    let masked_memory = lift_single(&[0x62, 0xF1, 0x7C, 0x49, 0x55, 0x50, 0x02]).unwrap();
    assert_eq!(
        masked_memory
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
        16,
    );
    assert!(masked_memory.ops.iter().any(|op| matches!(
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

    let broadcast = lift_single(&[0x62, 0xF1, 0x7C, 0x59, 0x55, 0x50, 0x08]).unwrap();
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
        1,
    );
    assert!(broadcast.ops.iter().any(|op| matches!(
        op.kind,
        OpKind::PredLoad {
            addr: Address::BaseOffset {
                offset: 32,
                disp_size: DispSize::Disp8,
                ..
            },
            ..
        }
    )));
    assert!(broadcast.ops.iter().any(|op| matches!(
        op.kind,
        OpKind::VBroadcast {
            elem: VecElementType::F32,
            lanes: 16,
            ..
        }
    )));

    for bytes in [
        &[0x62, 0xF1, 0xFC, 0x48, 0x55, 0xC1][..], // VANDNPS requires W0
        &[0x62, 0xF1, 0x7D, 0x48, 0x55, 0xC1][..], // VANDNPD requires W1
        &[0x62, 0xF1, 0x7C, 0xC8, 0x55, 0xC1][..], // {z} requires a mask
        &[0x62, 0xF1, 0x7C, 0x58, 0x55, 0xC1][..], // EVEX.b reserved for reg
        &[0x62, 0xF1, 0x7C, 0x68, 0x55, 0xC1][..], // LL=3 is reserved
        &[0x62, 0xF1, 0x7E, 0x48, 0x55, 0xC1][..], // F3 form is undefined
    ] {
        assert!(
            matches!(
                lift_single(bytes),
                Err(LiftError::InvalidEncoding { .. } | LiftError::Unsupported { .. })
            ),
            "invalid EVEX packed logic accepted: {bytes:02X?}",
        );
    }
}

#[test]
fn lift_evex_packed_integer_logic_models_masks_broadcast_and_high_registers() {
    for (opcode, expected) in [(0xDB, "and"), (0xDF, "andn"), (0xEB, "or"), (0xEF, "xor")] {
        let result = lift_single(&[0x62, 0xF1, 0x7D, 0xC9, opcode, 0xD1]).unwrap();
        assert!(result.ops.iter().any(|op| match (&op.kind, expected) {
            (OpKind::VAnd { width, .. }, "and")
            | (OpKind::VAndNot { width, .. }, "andn")
            | (OpKind::VOr { width, .. }, "or")
            | (OpKind::VXor { width, .. }, "xor") => *width == VecWidth::V512,
            _ => false,
        }));
        assert_eq!(
            result
                .ops
                .iter()
                .filter(|op| matches!(
                    op.kind,
                    OpKind::Select {
                        width: OpWidth::W32,
                        ..
                    }
                ))
                .count(),
            16,
            "opcode {opcode:02X}: dword mask lane count",
        );
        assert!(result.ops.iter().any(|op| matches!(
            op.kind,
            OpKind::VInsertLane {
                dst: VReg::Arch(ArchReg::X86(X86Reg::Zmm(2))),
                elem: VecElementType::I32,
                lane: 15,
                ..
            }
        )));
    }

    let qword = lift_single(&[0x62, 0xF1, 0xFD, 0x49, 0xDB, 0xD1]).unwrap();
    assert_eq!(
        qword
            .ops
            .iter()
            .filter(|op| matches!(
                op.kind,
                OpKind::Select {
                    width: OpWidth::W64,
                    ..
                }
            ))
            .count(),
        8,
    );
    assert!(qword.ops.iter().any(|op| matches!(
        op.kind,
        OpKind::VInsertLane {
            elem: VecElementType::I64,
            lane: 7,
            ..
        }
    )));

    let high = lift_single(&[0x62, 0xA1, 0x7D, 0x40, 0xDB, 0xD1]).unwrap();
    assert!(matches!(
        high.ops.as_slice(),
        [SmirOp {
            kind: OpKind::VAnd {
                dst: VReg::Arch(ArchReg::X86(X86Reg::Zmm(18))),
                src1: VReg::Arch(ArchReg::X86(X86Reg::Zmm(16))),
                src2: VReg::Arch(ArchReg::X86(X86Reg::Zmm(17))),
                width: VecWidth::V512,
            },
            ..
        }]
    ));

    let masked_memory = lift_single(&[0x62, 0xF1, 0x7D, 0x49, 0xDB, 0x50, 0x02]).unwrap();
    assert_eq!(
        masked_memory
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
        16,
    );
    assert!(masked_memory.ops.iter().any(|op| matches!(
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

    let broadcast = lift_single(&[0x62, 0xF1, 0xFD, 0x59, 0xEF, 0x50, 0x08]).unwrap();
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
    );
    assert!(broadcast.ops.iter().any(|op| matches!(
        op.kind,
        OpKind::PredLoad {
            addr: Address::BaseOffset {
                offset: 64,
                disp_size: DispSize::Disp8,
                ..
            },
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
        &[0x62, 0xF1, 0x7C, 0x48, 0xDB, 0xC1][..], // 66 is mandatory
        &[0x62, 0xF1, 0x7D, 0xC8, 0xDB, 0xC1][..], // {z} requires k1-k7
        &[0x62, 0xF1, 0x7D, 0x58, 0xDB, 0xC1][..], // EVEX.b reserved for reg
        &[0x62, 0xF1, 0x7D, 0x68, 0xDB, 0xC1][..], // LL=3 is reserved
    ] {
        assert!(
            matches!(
                lift_single(bytes),
                Err(LiftError::InvalidEncoding { .. } | LiftError::Unsupported { .. })
            ),
            "invalid EVEX integer logic accepted: {bytes:02X?}",
        );
    }
}

#[test]
fn lift_evex_mask_blends_cover_types_sources_masks_e4_broadcast_and_invalids() {
    for (bytes, elem, lanes) in [
        (
            &[0x62, 0xA2, 0x7D, 0xC3, 0x65, 0xCA][..],
            VecElementType::I32,
            16u8,
        ),
        (
            &[0x62, 0xF2, 0xED, 0x2A, 0x64, 0xCB][..],
            VecElementType::I64,
            4,
        ),
        (
            &[0x62, 0xA2, 0x7D, 0xC3, 0x66, 0xCA][..],
            VecElementType::I8,
            64,
        ),
        (
            &[0x62, 0xF2, 0xED, 0x2A, 0x66, 0xCB][..],
            VecElementType::I16,
            16,
        ),
    ] {
        let lifted = lift_single(bytes).unwrap();
        assert_eq!(
            lifted
                .ops
                .iter()
                .filter(|op| matches!(op.kind, OpKind::Select { .. }))
                .count(),
            usize::from(lanes)
        );
        assert!(lifted.ops.iter().any(|op| matches!(
            op.kind,
            OpKind::VExtractLane {
                elem: actual_elem,
                lane,
                ..
            } if actual_elem == elem && lane == lanes - 1
        )));
    }
    let high = lift_single(&[0x62, 0xA2, 0x7D, 0xC3, 0x65, 0xCA]).unwrap();
    assert!(high.ops.iter().any(|op| matches!(
        op.kind,
        OpKind::VExtractLane {
            vec: VReg::Arch(ArchReg::X86(X86Reg::Zmm(18))),
            elem: VecElementType::I32,
            ..
        }
    )));
    assert!(matches!(
        high.ops.last().unwrap().kind,
        OpKind::VMov {
            dst: VReg::Arch(ArchReg::X86(X86Reg::Zmm(17))),
            ..
        }
    ));

    let memory = lift_single(&[0x62, 0xF2, 0x6D, 0xC9, 0x64, 0x48, 0x02]).unwrap();
    assert_eq!(
        memory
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
    let broadcast = lift_single(&[0x62, 0xF2, 0xED, 0x59, 0x65, 0x48, 0x08]).unwrap();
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
        1
    );

    for bytes in [
        &[0xC4, 0xE2, 0x6D, 0x64, 0xCB][..],       // EVEX-only
        &[0x62, 0xF2, 0x6C, 0x49, 0x64, 0xCB][..], // mandatory 66 absent
        &[0x62, 0xF2, 0x6D, 0x88, 0x64, 0xCB][..], // {z} requires mask
        &[0x62, 0xF2, 0x6D, 0x68, 0x64, 0xCB][..], // L'L=3
        &[0x62, 0xF2, 0x6D, 0x58, 0x64, 0xCB][..], // broadcast requires memory
        &[0x62, 0xF2, 0x6D, 0x59, 0x66, 0x08][..], // byte/word has no broadcast
    ] {
        assert!(matches!(
            lift_single(bytes),
            Err(LiftError::InvalidEncoding { .. } | LiftError::Unsupported { .. })
        ));
    }
}

#[test]
fn lift_evex_immediate_integer_compares_cover_predicates_elements_masks_and_faults() {
    let families = [
        (0x3F, false, VecElementType::I8, true),
        (0x3E, false, VecElementType::I8, false),
        (0x3F, true, VecElementType::I16, true),
        (0x3E, true, VecElementType::I16, false),
        (0x1F, false, VecElementType::I32, true),
        (0x1E, false, VecElementType::I32, false),
        (0x1F, true, VecElementType::I64, true),
        (0x1E, true, VecElementType::I64, false),
    ];
    for (opcode, w, elem, signed) in families {
        for predicate in 0u8..8 {
            let p1 = if w { 0xF5 } else { 0x75 };
            let bytes = [0x62, 0xF3, p1, 0x08, opcode, 0xDA, predicate];
            let result = lift_single(&bytes).unwrap();
            assert_eq!(result.bytes_consumed, bytes.len());
            let expected = match predicate {
                0 => Some(VecCmpCond::Eq),
                1 => Some(if signed {
                    VecCmpCond::Lt
                } else {
                    VecCmpCond::Ltu
                }),
                2 => Some(if signed {
                    VecCmpCond::Le
                } else {
                    VecCmpCond::Leu
                }),
                3 => None,
                4 => Some(VecCmpCond::Ne),
                5 => Some(if signed {
                    VecCmpCond::Ge
                } else {
                    VecCmpCond::Geu
                }),
                6 => Some(if signed {
                    VecCmpCond::Gt
                } else {
                    VecCmpCond::Gtu
                }),
                7 => None,
                _ => unreachable!(),
            };
            if let Some(expected) = expected {
                assert!(result.ops.iter().any(|op| matches!(
                    op.kind,
                    OpKind::VCmp {
                        src1: VReg::Arch(ArchReg::X86(X86Reg::Xmm(1))),
                        src2: VReg::Arch(ArchReg::X86(X86Reg::Xmm(2))),
                        cond,
                        elem: actual_elem,
                        lanes,
                        ..
                    } if cond == expected
                        && actual_elem == elem
                        && u32::from(lanes) == VecWidth::V128.lanes(elem)
                )));
            } else {
                let expected = if predicate == 3 {
                    VecCmpCond::Ne
                } else {
                    VecCmpCond::Eq
                };
                assert!(result.ops.iter().any(|op| matches!(
                    op.kind,
                    OpKind::VCmp {
                        src1: VReg::Arch(ArchReg::X86(X86Reg::Xmm(2))),
                        src2: VReg::Arch(ArchReg::X86(X86Reg::Xmm(2))),
                        cond,
                        elem: actual_elem,
                        lanes,
                        ..
                    } if cond == expected
                        && actual_elem == elem
                        && u32::from(lanes) == VecWidth::V128.lanes(elem)
                )));
            }
        }
    }

    // Reserved immediate high bits do not select the predicate; Intel's
    // operation consumes imm8[2:0]. 0xFE therefore remains unsigned GT.
    let high_imm = lift_single(&[0x62, 0xF3, 0x75, 0x08, 0x1E, 0xDA, 0xFE]).unwrap();
    assert!(high_imm.ops.iter().any(|op| matches!(
        op.kind,
        OpKind::VCmp {
            cond: VecCmpCond::Gtu,
            elem: VecElementType::I32,
            ..
        }
    )));

    // EVEX extension bits expose ZMM17/ZMM18, while aaa is a source
    // writemask and the low ModR/M.reg bits select destination K3.
    let high = lift_single(&[0x62, 0xB3, 0x75, 0x44, 0x1E, 0xDA, 0x06]).unwrap();
    assert!(high.ops.iter().any(|op| matches!(
        op.kind,
        OpKind::VCmp {
            src1: VReg::Arch(ArchReg::X86(X86Reg::Zmm(17))),
            src2: VReg::Arch(ArchReg::X86(X86Reg::Zmm(18))),
            cond: VecCmpCond::Gtu,
            ..
        }
    )));
    assert!(matches!(
        high.ops.last().map(|op| &op.kind),
        Some(OpKind::And {
            dst: VReg::Arch(ArchReg::X86(X86Reg::K(3))),
            src2: SrcOperand::Reg(VReg::Arch(ArchReg::X86(X86Reg::K(4)))),
            flags: FlagUpdate::None,
            ..
        })
    ));

    // Full-vector and broadcast disp8 tuples use N=64 and N=4,
    // respectively. Constant predicates retain every active predicated
    // memory access so TRUE/FALSE cannot suppress architectural faults.
    for (bytes, offset, predicate, expected_loads) in [
        (
            &[0x62, 0xF3, 0x75, 0x4C, 0x1F, 0x58, 0x01, 0x07][..],
            64,
            7,
            16,
        ),
        (
            &[0x62, 0xF3, 0x75, 0x5C, 0x1F, 0x58, 0x01, 0x03][..],
            4,
            3,
            1,
        ),
    ] {
        let result = lift_single(bytes).unwrap();
        assert_eq!(result.bytes_consumed, bytes.len());
        assert!(result.ops.iter().any(|op| {
            let address = match &op.kind {
                OpKind::Lea { addr, .. } | OpKind::PredLoad { addr, .. } => addr,
                _ => return false,
            };
            matches!(
                address,
                Address::BaseOffset {
                    offset: actual,
                    disp_size: DispSize::Disp8,
                    ..
                } if *actual == offset
            )
        }));
        assert_eq!(
            result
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
            expected_loads,
            "predicate {predicate} must retain active memory accesses",
        );
    }

    // RIP-relative addressing uses the PC after the immediate byte.
    let rip = lift_single(&[0x62, 0xF3, 0x75, 0x08, 0x1F, 0x1D, 0, 0, 0, 0, 0x01]).unwrap();
    assert_eq!(rip.bytes_consumed, 11);
    assert!(rip.ops.iter().any(|op| matches!(
        op.kind,
        OpKind::VLoad {
            addr: Address::PcRel {
                offset: 0,
                base: Some(0x100B),
                ..
            },
            width: VecWidth::V128,
            ..
        }
    )));

    // A 512-bit byte TRUE comparison produces all 64 architectural mask
    // bits, without a shift-by-64 overflow in the lifter.
    let all_bytes = lift_single(&[0x62, 0xF3, 0x75, 0x48, 0x3F, 0xDA, 0x07]).unwrap();
    assert!(all_bytes.ops.iter().any(|op| matches!(
        op.kind,
        OpKind::VCmp {
            src1: VReg::Arch(ArchReg::X86(X86Reg::Zmm(2))),
            src2: VReg::Arch(ArchReg::X86(X86Reg::Zmm(2))),
            cond: VecCmpCond::Eq,
            elem: VecElementType::I8,
            lanes: 64,
            ..
        }
    )));
    assert!(all_bytes.ops.iter().any(|op| matches!(
        op.kind,
        OpKind::X86MovMask {
            elem: VecElementType::I8,
            lanes: 64,
            dst_width: OpWidth::W64,
            ..
        }
    )));

    for bytes in [
        &[0x62, 0xF3, 0x75, 0x88, 0x1F, 0xDA, 0][..], // EVEX.z reserved
        &[0x62, 0xF3, 0x75, 0x68, 0x1F, 0xDA, 0][..], // EVEX.L'L=3
        &[0x62, 0xF3, 0x74, 0x08, 0x1F, 0xDA, 0][..], // pp != 66
        &[0x62, 0xF3, 0x75, 0x18, 0x1F, 0xDA, 0][..], // broadcast register
        &[0x62, 0xF3, 0x75, 0x18, 0x3F, 0x00, 0][..], // byte broadcast
        &[0x62, 0x73, 0x75, 0x08, 0x1F, 0xDA, 0][..], // extended k destination
        &[0x62, 0xE3, 0x75, 0x08, 0x1F, 0xDA, 0][..], // EVEX.R' on k destination
        &[0x62, 0xF3, 0x75, 0x08, 0x1F][..],          // missing ModR/M
        &[0x62, 0xF3, 0x75, 0x08, 0x1F, 0xDA][..],    // missing imm8
    ] {
        assert!(
            matches!(
                lift_single(bytes),
                Err(LiftError::InvalidEncoding { .. }
                    | LiftError::Unsupported { .. }
                    | LiftError::Incomplete { .. })
            ),
            "invalid immediate packed compare accepted: {bytes:02X?}",
        );
    }
}

#[test]
fn lift_evex_gfni_covers_field_ops_masks_memory_classes_and_invalids() {
    for (p3, width) in [
        (0x08, VecWidth::V128),
        (0x28, VecWidth::V256),
        (0x48, VecWidth::V512),
    ] {
        let multiply = lift_single(&[0x62, 0xF2, 0x7D, p3, 0xCF, 0xC8]).unwrap();
        assert_eq!(multiply.bytes_consumed, 6);
        assert!(multiply.ops.iter().any(|op| matches!(
            op.kind,
            OpKind::VShift {
                shift: ShiftOp::Lsl,
                elem: VecElementType::I8,
                lanes,
                ..
            } if u32::from(lanes) == width.lanes(VecElementType::I8)
        )));

        for opcode in [0xCE, 0xCF] {
            let affine = lift_single(&[0x62, 0xF3, 0xFD, p3, opcode, 0xC8, 0x63]).unwrap();
            assert_eq!(affine.bytes_consumed, 7);
            assert!(affine.ops.iter().any(|op| matches!(
                op.kind,
                OpKind::VByteShuffle {
                    lanes,
                    block_lanes: 8,
                    ..
                } if u32::from(lanes) == width.lanes(VecElementType::I8)
            )));
        }
    }

    // Every EVEX vector extension bit remains live through the expanded
    // field arithmetic, and k3 applies byte-granular zeroing to ZMM17.
    let high_mul = lift_single(&[0x62, 0xA2, 0x6D, 0xC3, 0xCF, 0xCB]).unwrap();
    assert!(high_mul.ops.iter().any(|op| matches!(
        op.kind,
        OpKind::VAnd {
            src1: VReg::Arch(ArchReg::X86(X86Reg::Zmm(18))),
            ..
        }
    )));
    assert!(high_mul.ops.iter().any(|op| matches!(
        op.kind,
        OpKind::VAnd {
            src1: VReg::Arch(ArchReg::X86(X86Reg::Zmm(19))),
            ..
        }
    )));
    assert!(high_mul.ops.iter().any(|op| matches!(
        op.kind,
        OpKind::VInsertLane {
            dst: VReg::Arch(ArchReg::X86(X86Reg::Zmm(17))),
            elem: VecElementType::I8,
            ..
        }
    )));
    assert!(high_mul.ops.iter().any(|op| matches!(
        op.kind,
        OpKind::Shr {
            src: VReg::Arch(ArchReg::X86(X86Reg::K(3))),
            ..
        }
    )));

    let high_affine = lift_single(&[0x62, 0xA3, 0xED, 0xC3, 0xCE, 0xCB, 0x63]).unwrap();
    assert!(high_affine.ops.iter().any(|op| matches!(
        op.kind,
        OpKind::VByteShuffle {
            src: VReg::Arch(ArchReg::X86(X86Reg::Zmm(19))),
            block_lanes: 8,
            ..
        }
    )));
    assert!(high_affine.ops.iter().any(|op| matches!(
        op.kind,
        OpKind::VAnd {
            src2: VReg::Arch(ArchReg::X86(X86Reg::Zmm(18))),
            ..
        }
    )));

    // VGF2P8MULB is Type E4: each inactive byte suppresses its own
    // memory access, and the full-memory disp8 tuple scales by 64 bytes.
    let multiply_memory = lift_single(&[0x62, 0xF2, 0x4D, 0x4D, 0xCF, 0x60, 0x01]).unwrap();
    assert!(multiply_memory.ops.iter().any(|op| matches!(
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
        multiply_memory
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
        64
    );

    // Affine forms are Type E4NF: the 64-bit broadcast is loaded
    // unconditionally even under k5, then replicated across eight qwords.
    let affine_broadcast = lift_single(&[0x62, 0xF3, 0xCD, 0x5D, 0xCF, 0x60, 0x01, 0x63]).unwrap();
    assert!(affine_broadcast.ops.iter().any(|op| matches!(
        op.kind,
        OpKind::Load {
            addr: Address::BaseOffset {
                offset: 8,
                disp_size: DispSize::Disp8,
                ..
            },
            width: MemWidth::B8,
            ..
        }
    )));
    assert!(affine_broadcast.ops.iter().any(|op| matches!(
        op.kind,
        OpKind::VBroadcast {
            elem: VecElementType::I64,
            lanes: 8,
            ..
        }
    )));
    assert!(
        !affine_broadcast
            .ops
            .iter()
            .any(|op| matches!(op.kind, OpKind::PredLoad { .. }))
    );

    let affine_full = lift_single(&[0x62, 0xF3, 0xCD, 0x4D, 0xCE, 0x60, 0x01, 0x63]).unwrap();
    assert!(affine_full.ops.iter().any(|op| matches!(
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
        !affine_full
            .ops
            .iter()
            .any(|op| matches!(op.kind, OpKind::PredLoad { .. }))
    );

    for bytes in [
        &[0x62, 0xF2, 0x7C, 0x08, 0xCF, 0xC8][..], // MULB pp != 66
        &[0x62, 0xF2, 0xFD, 0x08, 0xCF, 0xC8][..], // MULB W=1
        &[0x62, 0xF2, 0x7D, 0x18, 0xCF, 0xC8][..], // MULB EVEX.b
        &[0x62, 0xF2, 0x7D, 0x68, 0xCF, 0xC8][..], // L'L=3
        &[0x62, 0xF2, 0x7D, 0x88, 0xCF, 0xC8][..], // z without a mask
        &[0x62, 0xF3, 0x7D, 0x08, 0xCE, 0xC8, 0][..], // affine W=0
        &[0x62, 0xF3, 0xFD, 0x18, 0xCE, 0xC8, 0][..], // broadcast register
        &[0x62, 0xF3, 0xFD, 0x08, 0xCE][..],       // missing ModR/M
        &[0x62, 0xF3, 0xFD, 0x08, 0xCE, 0xC8][..], // missing imm8
    ] {
        assert!(
            matches!(
                lift_single(bytes),
                Err(LiftError::InvalidEncoding { .. }
                    | LiftError::Unsupported { .. }
                    | LiftError::Incomplete { .. })
            ),
            "invalid EVEX GFNI form accepted: {bytes:02X?}",
        );
    }
}

#[test]
fn lift_evex_vpopcnt_covers_elements_masks_broadcasts_high_regs_and_invalids() {
    for (bytes, elem, width) in [
        (
            &[0x62, 0xA2, 0x7D, 0x8A, 0x54, 0xCA][..],
            VecElementType::I8,
            VecWidth::V128,
        ),
        (
            &[0x62, 0xA2, 0xFD, 0x2B, 0x54, 0xDC][..],
            VecElementType::I16,
            VecWidth::V256,
        ),
        (
            &[0x62, 0xA2, 0x7D, 0xCC, 0x55, 0xEE][..],
            VecElementType::I32,
            VecWidth::V512,
        ),
        (
            &[0x62, 0x82, 0xFD, 0x0D, 0x55, 0xF8][..],
            VecElementType::I64,
            VecWidth::V128,
        ),
    ] {
        let lifted = lift_single(bytes).unwrap();
        assert!(
            lifted.ops.iter().any(|op| matches!(
                op.kind,
                OpKind::VPopcnt {
                    elem: actual_elem,
                    width: actual_width,
                    ..
                } if actual_elem == elem && actual_width == width
            )),
            "missing VPOPCNT for {bytes:02X?}"
        );
    }

    let direct_masked = lift_single(&[0x62, 0xA2, 0x7D, 0x8A, 0x54, 0xCA]).unwrap();
    assert!(direct_masked.ops.iter().any(|op| matches!(
        op.kind,
        OpKind::VPopcnt {
            dst: VReg::Arch(ArchReg::X86(X86Reg::Xmm(17))),
            src: VReg::Arch(ArchReg::X86(X86Reg::Xmm(18))),
            mask: Some(VReg::Arch(ArchReg::X86(X86Reg::K(2)))),
            elem: VecElementType::I8,
            width: VecWidth::V128,
            zeroing: true,
        }
    )));
    assert_eq!(
        direct_masked
            .ops
            .iter()
            .filter(|op| matches!(op.kind, OpKind::VPopcnt { .. }))
            .count(),
        1
    );

    let broadcast = lift_single(&[0x62, 0xE2, 0x7D, 0xDE, 0x55, 0x08]).unwrap();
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
        16
    );
    assert!(broadcast.ops.iter().any(|op| matches!(
        op.kind,
        OpKind::VPopcnt {
            elem: VecElementType::I32,
            width: VecWidth::V512,
            ..
        }
    )));
    let full_memory = lift_single(&[0x62, 0xE2, 0xFD, 0x2F, 0x55, 0x50, 0x01]).unwrap();
    assert!(full_memory.ops.iter().any(|op| matches!(
        op.kind,
        OpKind::Lea {
            addr: Address::BaseOffset { offset: 32, .. },
            ..
        }
    )));

    for bytes in [
        &[0xC4, 0xE2, 0x7D, 0x54, 0xCA][..],
        &[0x62, 0xA2, 0x75, 0x8A, 0x54, 0xCA][..],
        &[0x62, 0xA2, 0x7D, 0x80, 0x54, 0xCA][..],
        &[0x62, 0xA2, 0x7D, 0x9A, 0x54, 0x0A][..],
        &[0x62, 0xA2, 0x7D, 0x9A, 0x55, 0xCA][..],
    ] {
        assert!(
            matches!(
                lift_single(bytes),
                Err(LiftError::InvalidEncoding { .. } | LiftError::Unsupported { .. })
            ),
            "invalid VPOPCNT accepted: {bytes:02X?}",
        );
    }
}

#[test]
fn lift_evex_vplzcnt_covers_dword_qword_masks_broadcast_and_invalids() {
    for (bytes, elem, width) in [
        (
            &[0x62, 0xA2, 0x7D, 0x8A, 0x44, 0xCA][..],
            VecElementType::I32,
            VecWidth::V128,
        ),
        (
            &[0x62, 0xA2, 0xFD, 0x2B, 0x44, 0xDC][..],
            VecElementType::I64,
            VecWidth::V256,
        ),
    ] {
        let lifted = lift_single(bytes).unwrap();
        assert_eq!(lifted.ops.len(), 1);
        assert!(matches!(
            lifted.ops[0].kind,
            OpKind::VLeadingZeros {
                elem: actual_elem,
                width: actual_width,
                mask: Some(_),
                ..
            } if actual_elem == elem && actual_width == width
        ));
    }
    let broadcast = lift_single(&[0x62, 0xE2, 0x7D, 0xDC, 0x44, 0x28]).unwrap();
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
        16
    );
    for bytes in [
        &[0xC4, 0xE2, 0x7D, 0x44, 0xCA][..],
        &[0x62, 0xA2, 0x75, 0x8A, 0x44, 0xCA][..],
        &[0x62, 0xA2, 0x7D, 0x80, 0x44, 0xCA][..],
        &[0x62, 0xA2, 0x7D, 0x9A, 0x44, 0xCA][..],
    ] {
        assert!(matches!(
            lift_single(bytes),
            Err(LiftError::InvalidEncoding { .. } | LiftError::Unsupported { .. })
        ));
    }
}

#[test]
fn lift_evex_vpconflict_covers_shapes_prefix_memory_masks_and_invalids() {
    for (bytes, elem, width) in [
        (
            &[0x62, 0xA2, 0x7D, 0x8A, 0xC4, 0xCA][..],
            VecElementType::I32,
            VecWidth::V128,
        ),
        (
            &[0x62, 0xA2, 0xFD, 0x2B, 0xC4, 0xDC][..],
            VecElementType::I64,
            VecWidth::V256,
        ),
    ] {
        let lifted = lift_single(bytes).unwrap();
        assert!(lifted.ops.iter().any(|op| matches!(
            op.kind,
            OpKind::VConflict {
                elem: actual_elem,
                width: actual_width,
                ..
            } if actual_elem == elem && actual_width == width
        )));
    }
    let direct_masked = lift_single(&[0x62, 0xF2, 0x7D, 0xCC, 0xC4, 0xCA]).unwrap();
    assert_eq!(direct_masked.ops.len(), 1);
    assert!(matches!(
        direct_masked.ops[0].kind,
        OpKind::VConflict {
            dst: VReg::Arch(ArchReg::X86(X86Reg::Zmm(1))),
            src: VReg::Arch(ArchReg::X86(X86Reg::Zmm(2))),
            mask: Some(VReg::Arch(ArchReg::X86(X86Reg::K(4)))),
            elem: VecElementType::I32,
            width: VecWidth::V512,
            zeroing: true,
        }
    ));
    // The opmask does not suppress faults (exception class E4NF), so that the
    // complete operand is read.
    let memory = lift_single(&[0x62, 0xF2, 0x7D, 0x89, 0xC4, 0x00]).unwrap();
    assert!(memory.ops.iter().any(|op| matches!(
        op.kind,
        OpKind::VLoad {
            width: VecWidth::V128,
            ..
        }
    )));
    let broadcast = lift_single(&[0x62, 0xF2, 0x7D, 0x99, 0xC4, 0x00]).unwrap();
    assert!(broadcast.ops.iter().any(|op| matches!(
        op.kind,
        OpKind::Load {
            width: MemWidth::B4,
            ..
        }
    )));
    for lifted in [&memory, &broadcast] {
        assert!(
            lifted
                .ops
                .iter()
                .all(|op| !matches!(op.kind, OpKind::PredLoad { .. }))
        );
    }
    for bytes in [
        &[0xC4, 0xE2, 0x7D, 0xC4, 0xC1][..],
        &[0x62, 0xA2, 0x75, 0x8A, 0xC4, 0xCA][..],
        &[0x62, 0xA2, 0x7D, 0x80, 0xC4, 0xCA][..],
        &[0x62, 0xA2, 0x7D, 0x9A, 0xC4, 0xCA][..],
    ] {
        assert!(matches!(
            lift_single(bytes),
            Err(LiftError::InvalidEncoding { .. } | LiftError::Unsupported { .. })
        ));
    }
}

#[test]
fn lift_vpshufbitqmb_covers_widths_high_sources_masks_memory_and_invalids() {
    for (bytes, width, dst, src, indices) in [
        (
            &[0x62, 0xF2, 0x6D, 0x08, 0x8F, 0xCB][..],
            VecWidth::V128,
            X86Reg::K(1),
            X86Reg::Xmm(2),
            X86Reg::Xmm(3),
        ),
        (
            &[0x62, 0xF2, 0x55, 0x2B, 0x8F, 0xE6][..],
            VecWidth::V256,
            X86Reg::K(4),
            X86Reg::Ymm(5),
            X86Reg::Ymm(6),
        ),
        (
            &[0x62, 0xB2, 0x6D, 0x42, 0x8F, 0xFB][..],
            VecWidth::V512,
            X86Reg::K(7),
            X86Reg::Zmm(18),
            X86Reg::Zmm(19),
        ),
    ] {
        let lifted = lift_single(bytes).unwrap();
        assert!(lifted.ops.iter().any(|op| matches!(
            op.kind,
            OpKind::VShuffleBitQM {
                src: VReg::Arch(ArchReg::X86(actual_src)),
                indices: VReg::Arch(ArchReg::X86(actual_indices)),
                width: actual_width,
                ..
            } if actual_src == src && actual_indices == indices && actual_width == width
        )));
        assert!(
            lifted
                .ops
                .iter()
                .any(|op| op.kind.dests().contains(&VReg::Arch(ArchReg::X86(dst))))
        );
    }

    let memory = lift_single(&[0x62, 0xF2, 0x55, 0x43, 0x8F, 0x60, 0x01]).unwrap();
    assert_eq!(
        memory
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
        64
    );
    assert!(matches!(
        memory.ops.last().unwrap().kind,
        OpKind::VShuffleBitQM {
            dst: VReg::Arch(ArchReg::X86(X86Reg::K(4))),
            mask: Some(VReg::Arch(ArchReg::X86(X86Reg::K(3)))),
            width: VecWidth::V512,
            ..
        }
    ));

    for bytes in [
        &[0xC4, 0xE2, 0x6D, 0x8F, 0xCB][..],       // EVEX-only
        &[0x62, 0xF2, 0xED, 0x08, 0x8F, 0xCB][..], // W=1
        &[0x62, 0xF2, 0x6D, 0x68, 0x8F, 0xCB][..], // L'L=3
        &[0x62, 0xF2, 0x6D, 0x88, 0x8F, 0xCB][..], // EVEX.z is reserved
        &[0x62, 0xF2, 0x6D, 0x18, 0x8F, 0xCB][..], // EVEX.b is reserved
        &[0x62, 0x72, 0x6D, 0x08, 0x8F, 0xCB][..], // extended K destination
        &[0x62, 0xE2, 0x6D, 0x08, 0x8F, 0xCB][..], // EVEX.R' on K destination
    ] {
        assert!(matches!(
            lift_single(bytes),
            Err(LiftError::InvalidEncoding { .. } | LiftError::Unsupported { .. })
        ));
    }
}

#[test]
fn lift_evex_integer_test_masks_cover_elements_polarities_e4_memory_and_invalids() {
    for bytes in [
        &[0x62, 0xF2, 0x65, 0x08, 0x26, 0xD4][..],
        &[0x62, 0xB2, 0xDD, 0x21, 0x26, 0xDD][..],
        &[0x62, 0xF2, 0x75, 0x52, 0x27, 0x60, 0x7F][..],
        &[0x62, 0x92, 0x8D, 0x40, 0x27, 0xEF][..],
        &[0x62, 0xF2, 0x66, 0x08, 0x26, 0xD4][..],
        &[0x62, 0xB2, 0xDE, 0x21, 0x26, 0xDD][..],
        &[0x62, 0xF2, 0x76, 0x52, 0x27, 0x60, 0x7F][..],
        &[0x62, 0x92, 0x8E, 0x40, 0x27, 0xEF][..],
    ] {
        let lifted = lift_single(bytes).unwrap();
        assert_eq!(lifted.bytes_consumed, bytes.len());
        assert!(matches!(
            lifted.ops.last().unwrap().kind,
            OpKind::Mov {
                dst: VReg::Arch(ArchReg::X86(X86Reg::K(_))),
                ..
            } | OpKind::And {
                dst: VReg::Arch(ArchReg::X86(X86Reg::K(_))),
                ..
            }
        ));
    }
    let memory = lift_single(&[0x62, 0xF2, 0x75, 0x52, 0x27, 0x60, 0x7F]).unwrap();
    assert_eq!(
        memory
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
        1,
        "one broadcast memory operand must issue at most one scalar read"
    );

    for bytes in [
        &[0xC4, 0xE2, 0x65, 0x26, 0xD4][..],       // EVEX-only
        &[0x62, 0xF2, 0x64, 0x08, 0x26, 0xD4][..], // mandatory prefix absent
        &[0x62, 0xF2, 0x65, 0x68, 0x26, 0xD4][..], // L'L=3
        &[0x62, 0xF2, 0x65, 0x88, 0x26, 0xD4][..], // EVEX.z reserved
        &[0x62, 0xF2, 0x65, 0x18, 0x26, 0xD4][..], // byte broadcast reserved
        &[0x62, 0xE2, 0x65, 0x08, 0x26, 0xD4][..], // extended K destination
    ] {
        assert!(
            matches!(
                lift_single(bytes),
                Err(LiftError::InvalidEncoding { .. } | LiftError::Unsupported { .. })
            ),
            "accepted reserved integer-test-mask encoding {bytes:02X?}"
        );
    }
}
