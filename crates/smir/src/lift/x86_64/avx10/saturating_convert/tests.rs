use super::*;

#[test]
fn standalone_scalar_saturation_lifts_registers_guards_egprs_and_rejects_memory() {
    let lifter = Avx10Lifter::new();
    let mut ctx = LiftContext::new(SourceArch::X86_64);

    let regular = lifter
        .try_lift(&[0x62, 0xF5, 0xFF, 0x18, 0x6D, 0xC2], 0x1000, &mut ctx)
        .unwrap()
        .unwrap();
    assert!(matches!(
        regular.ops.as_slice(),
        [SmirOp {
            kind: OpKind::X86ScalarFpToIntSat {
                dst: VReg::Arch(ArchReg::X86(X86Reg::Rax)),
                src: VReg::Arch(ArchReg::X86(X86Reg::Xmm(2))),
                elem: VecElementType::F64,
                int_width: OpWidth::W64,
                signed: true,
                suppress_exceptions: true,
            },
            ..
        }]
    ));

    let egpr = lifter
        .try_lift(&[0x62, 0xA5, 0x7E, 0x08, 0x6C, 0xCA], 0x1000, &mut ctx)
        .unwrap()
        .unwrap();
    assert!(matches!(
        egpr.ops.as_slice(),
        [
            SmirOp {
                kind: OpKind::X86RequireApx,
                ..
            },
            SmirOp {
                kind: OpKind::X86ScalarFpToIntSat {
                    dst: VReg::Arch(ArchReg::X86(X86Reg::R17)),
                    src: VReg::Arch(ArchReg::X86(X86Reg::Xmm(18))),
                    elem: VecElementType::F32,
                    int_width: OpWidth::W32,
                    signed: false,
                    suppress_exceptions: false,
                },
                ..
            }
        ]
    ));

    assert!(matches!(
        lifter
            .try_lift(&[0x62, 0xF5, 0x7F, 0x08, 0x6D, 0x00], 0x1000, &mut ctx,)
            .unwrap(),
        Err(LiftError::Unsupported { .. })
    ));
    assert!(matches!(
        lifter
            .try_lift(&[0x62, 0xF5, 0x7E, 0x38, 0x6D, 0xC2], 0x1000, &mut ctx,)
            .unwrap(),
        Err(LiftError::InvalidEncoding { .. })
    ));
}
