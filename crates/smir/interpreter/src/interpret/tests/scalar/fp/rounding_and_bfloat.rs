use super::*;

#[test]
fn lea_scaled_index_address_wraps() {
    let rdx = VReg::Arch(ArchReg::X86(X86Reg::Rdx));
    let rsi = VReg::Arch(ArchReg::X86(X86Reg::Rsi));
    let mut ctx = SmirContext::new_x86_64();
    ctx.write_vreg(rsi, i64::MIN as u64);

    let mut memory = FlatMemory::new(0x1000);
    let interp = SmirInterpreter::new();
    interp
        .execute_op(
            &mut ctx,
            &mut memory,
            &SmirOp::new(
                OpId(0),
                0x1000,
                OpKind::Lea {
                    dst: rdx,
                    addr: Address::BaseIndexScale {
                        base: None,
                        index: rsi,
                        scale: 8,
                        disp: 0,
                        disp_size: DispSize::Auto,
                    },
                },
            ),
        )
        .unwrap();

    assert_eq!(ctx.read_vreg(rdx), (i64::MIN as u64).wrapping_mul(8));
}
#[test]
fn fp_to_int_honors_rounding_mode() {
    let interp = SmirInterpreter::new();
    let src = VReg::Arch(ArchReg::Arm(ArmReg::V(1)));
    let dst = VReg::Arch(ArchReg::Arm(ArmReg::X(0)));
    let mut memory = FlatMemory::new(0x1000);

    let cases: [(FpRoundMode, f64, u64); 7] = [
        (FpRoundMode::RoundNearest, 2.5, 2_u64),
        (FpRoundMode::RoundNearestTiesAway, 2.5, 3),
        (FpRoundMode::RoundNearestTiesAway, -2.5, (-3_i64) as u64),
        (FpRoundMode::RoundUp, 2.1, 3),
        (FpRoundMode::RoundDown, -2.1, (-3_i64) as u64),
        (FpRoundMode::RoundTowardZero, -2.9, (-2_i64) as u64),
        (FpRoundMode::Dynamic, 2.1, 3),
    ];

    for (mode, input, expected) in cases {
        let mut ctx = SmirContext::new_aarch64();
        ctx.write_vreg(src, input.to_bits());
        if mode == FpRoundMode::Dynamic {
            ctx.write_vreg(VReg::Arch(ArchReg::Arm(ArmReg::Fpcr)), 0b01 << 22);
        }

        interp
            .execute_op(
                &mut ctx,
                &mut memory,
                &SmirOp::new(
                    OpId(0),
                    0x1000,
                    OpKind::FpToInt {
                        dst,
                        src,
                        fp_precision: FpPrecision::F64,
                        int_width: OpWidth::W64,
                        signed: true,
                        round: mode,
                    },
                ),
            )
            .unwrap();

        assert_eq!(ctx.read_vreg(dst), expected, "{mode:?} input {input}");
    }
}
#[test]
fn executes_bf16_converts_dot_masks_rounding_aliases_and_fault_classes() {
    fn vector_u32(values: &[u32], fill: u64) -> VecValue {
        let mut result = [fill; 16];
        for (lane, value) in values.iter().enumerate() {
            SmirInterpreter::set_lane(&mut result, lane as u8, 32, u64::from(*value));
        }
        result
    }
    fn vector_bf16(values: &[u16], fill: u64) -> VecValue {
        let mut result = [fill; 16];
        for (lane, value) in values.iter().enumerate() {
            SmirInterpreter::set_lane(&mut result, lane as u8, 16, u64::from(*value));
        }
        result
    }

    let mut ctx = SmirContext::new_x86_64();
    let mut memory = FlatMemory::new(0x400);
    let conversion_inputs = [
        0x0000_0001,
        0x8000_0001,
        0x7F80_0000,
        0x7F80_0001,
        0x3F80_0000,
        0x3F80_8000,
        0x3F81_8000,
        0xBF80_0001,
    ];
    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.xmm[4] = [0xDEAD_BEEF_DEAD_BEEF; 16];
        x86.xmm[6] = vector_u32(&conversion_inputs, 0x1111_1111_1111_1111);
    }
    ctx.flags.materialized = MaterializedFlags::from_rflags(0x8D5);
    ctx.flags.lazy = None;
    execute_lifted_x86(&[0xC4, 0xE2, 0x7E, 0x72, 0xE6], &mut ctx, &mut memory);
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        for (lane, expected) in [
            0x0000u16, 0x8000, 0x7F80, 0x7FC0, 0x3F80, 0x3F80, 0x3F82, 0xBF80,
        ]
        .into_iter()
        .enumerate()
        {
            assert_eq!(
                SmirInterpreter::get_lane(&x86.xmm[4], lane as u8, 16),
                u64::from(expected)
            );
        }
        assert_eq!(&x86.xmm[4][2..], &[0; 14]);
    }
    ctx.flags.materialize_all();
    assert_eq!(
        ctx.flags.materialized.to_rflags(),
        MaterializedFlags::from_rflags(0x8D5).to_rflags()
    );

    // The one-source EVEX form masks only the converted low half; all
    // higher destination bits are unconditionally zero.
    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.xmm[1] = vector_bf16(&[0xA55A; 8], 0xA55A_A55A_A55A_A55A);
        x86.xmm[2] = vector_u32(&[0x3F80_0000, 0x4000_0000, 0x4040_0000, 0x4080_0000], 0);
        x86.k[1] = 0b0101;
    }
    execute_lifted_x86(&[0x62, 0xF2, 0x7E, 0x09, 0x72, 0xCA], &mut ctx, &mut memory);
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        assert_eq!(
            (0..8)
                .map(|lane| SmirInterpreter::get_lane(&x86.xmm[1], lane, 16) as u16)
                .collect::<Vec<_>>(),
            vec![0x3F80, 0xA55A, 0x4040, 0xA55A, 0, 0, 0, 0]
        );
        assert_eq!(&x86.xmm[1][2..], &[0; 14]);
    }

    // Two-source conversion stores src2 in the low half and src1 in the
    // high half, with a mask spanning the complete BF16 result.
    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.xmm[1] = vector_bf16(&[0xA55A; 8], 0xA55A_A55A_A55A_A55A);
        x86.xmm[2] = vector_u32(
            &[
                10.0f32.to_bits(),
                20.0f32.to_bits(),
                30.0f32.to_bits(),
                40.0f32.to_bits(),
            ],
            0,
        );
        x86.xmm[3] = vector_u32(
            &[
                1.0f32.to_bits(),
                2.0f32.to_bits(),
                3.0f32.to_bits(),
                4.0f32.to_bits(),
            ],
            0,
        );
        x86.k[1] = 0b1010_0101;
    }
    execute_lifted_x86(&[0x62, 0xF2, 0x6F, 0x09, 0x72, 0xCB], &mut ctx, &mut memory);
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        let raw = [
            0x3F80u16, 0x4000, 0x4040, 0x4080, 0x4120, 0x41A0, 0x41F0, 0x4220,
        ];
        for (lane, raw) in raw.into_iter().enumerate() {
            let expected = if 0b1010_0101 & (1 << lane) != 0 {
                raw
            } else {
                0xA55A
            };
            assert_eq!(
                SmirInterpreter::get_lane(&x86.xmm[1], lane as u8, 16),
                u64::from(expected)
            );
        }
    }

    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.xmm[1] = vector_u32(&[1.0f32.to_bits(), 0, 0, f32::INFINITY.to_bits()], 0);
        x86.xmm[2] = vector_bf16(
            &[
                0x4000, 0x4040, 0x0080, 0x0001, 0x7F81, 0x7FC3, 0x0000, 0x0000,
            ],
            0,
        );
        x86.xmm[3] = vector_bf16(
            &[
                0x4080, 0x40A0, 0x3F00, 0x7F7F, 0x7FC2, 0x7FC4, 0x7F80, 0x0000,
            ],
            0,
        );
    }
    execute_lifted_x86(&[0x62, 0xF2, 0x6E, 0x08, 0x52, 0xCB], &mut ctx, &mut memory);
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        assert_eq!(
            SmirInterpreter::get_lane(&x86.xmm[1], 0, 32),
            24.0f32.to_bits() as u64
        );
        assert_eq!(SmirInterpreter::get_lane(&x86.xmm[1], 1, 32), 0);
        assert_eq!(SmirInterpreter::get_lane(&x86.xmm[1], 2, 32), 0x7FC1_0000);
        assert_eq!(SmirInterpreter::get_lane(&x86.xmm[1], 3, 32), 0xFFC0_0000);
        assert_eq!(&x86.xmm[1][2..], &[0; 14]);
    }

    // All three operands may alias; every lane must use the original bits.
    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.xmm[1] = vector_u32(&[1.0f32.to_bits(); 4], 0xFFFF_FFFF_FFFF_FFFF);
    }
    execute_lifted_x86(&[0x62, 0xF2, 0x76, 0x08, 0x52, 0xC9], &mut ctx, &mut memory);
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        for lane in 0..4 {
            assert_eq!(
                SmirInterpreter::get_lane(&x86.xmm[1], lane, 32),
                2.0f32.to_bits() as u64
            );
        }
    }

    // VCVTNEPS2BF16 and VDPBF16PS are E4 fault-suppressing; the two-source
    // conversion explicitly is not.
    let sentinel = [0x4242_4242_4242_4242; 16];
    ctx.write_vreg(VReg::Arch(ArchReg::X86(X86Reg::Rax)), 0x400);
    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.xmm[1] = sentinel;
        x86.k[1] = 0;
    }
    let no_fault = execute_lifted_x86(&[0x62, 0xF2, 0x7E, 0x09, 0x72, 0x08], &mut ctx, &mut memory);
    assert!(matches!(no_fault, BlockResult::Exit(ExitReason::Halt)));
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        assert_eq!(&x86.xmm[1][..1], &sentinel[..1]);
        assert_eq!(&x86.xmm[1][1..], &[0; 15]);
    }

    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.xmm[1] = sentinel;
        x86.k[1] = 1;
    }
    let fault = execute_lifted_x86(&[0x62, 0xF2, 0x7E, 0x09, 0x72, 0x08], &mut ctx, &mut memory);
    assert!(matches!(
        fault,
        BlockResult::Exit(ExitReason::MemoryFault { write: false, .. })
    ));
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        assert_eq!(x86.xmm[1], sentinel);
    }

    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.xmm[1] = sentinel;
        x86.k[1] = 0;
    }
    let pair_fault =
        execute_lifted_x86(&[0x62, 0xF2, 0x6F, 0x09, 0x72, 0x08], &mut ctx, &mut memory);
    assert!(matches!(
        pair_fault,
        BlockResult::Exit(ExitReason::MemoryFault { write: false, .. })
    ));
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        assert_eq!(x86.xmm[1], sentinel);
    }

    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.xmm[1] = sentinel;
        x86.k[1] = 0;
    }
    let dot_no_fault =
        execute_lifted_x86(&[0x62, 0xF2, 0x6E, 0x09, 0x52, 0x08], &mut ctx, &mut memory);
    assert!(matches!(dot_no_fault, BlockResult::Exit(ExitReason::Halt)));
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        assert_eq!(&x86.xmm[1][..2], &sentinel[..2]);
        assert_eq!(&x86.xmm[1][2..], &[0; 14]);
    }
    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.xmm[1] = sentinel;
        x86.k[1] = 1;
    }
    let dot_fault =
        execute_lifted_x86(&[0x62, 0xF2, 0x6E, 0x09, 0x52, 0x08], &mut ctx, &mut memory);
    assert!(matches!(
        dot_fault,
        BlockResult::Exit(ExitReason::MemoryFault { write: false, .. })
    ));
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        assert_eq!(x86.xmm[1], sentinel);
    }
}
