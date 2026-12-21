use super::*;

#[test]
fn lifted_evex_fp_class_executes_all_classes_daz_masks_and_fault_suppression() {
    let rax = VReg::Arch(ArchReg::X86(X86Reg::Rax));
    let flags_before = 0xCD7;
    let mut ctx = SmirContext::new_x86_64();
    let mut memory = FlatMemory::new(0x400);
    ctx.flags.materialized = MaterializedFlags::from_rflags(flags_before);
    ctx.flags.lazy = None;

    // Each lane is one of the eight SDM classes. imm8=0xff accepts every
    // class, leaving the input writemask as the exact destination value.
    let classes = [
        0x7FC0_0001u64, // qNaN
        0x0000_0000,    // +0
        0x8000_0000,    // -0
        0x7F80_0000,    // +infinity
        0xFF80_0000,    // -infinity
        0x0000_0001,    // denormal
        0xBF80_0000,    // negative finite
        0x7F80_0001,    // sNaN
    ];
    let mask = 0xA55Au64;
    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        for lane in 0..16u8 {
            SmirInterpreter::set_lane(&mut x86.xmm[17], lane, 32, classes[usize::from(lane % 8)]);
        }
        x86.k[2] = u64::MAX;
        x86.k[3] = mask;
        x86.mxcsr = 0x1F80;
    }
    assert!(matches!(
        execute_lifted_x86(
            &[0x62, 0xB3, 0x7D, 0x4B, 0x66, 0xD1, 0xFF],
            &mut ctx,
            &mut memory,
        ),
        BlockResult::Exit(ExitReason::Halt)
    ));
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        assert_eq!(x86.k[2], mask);
        assert_eq!(x86.mxcsr, 0x1F80);
    }

    // FP16 uses the same eight classes but does not apply MXCSR.DAZ. A
    // denormal lane therefore remains classified as denormal with DAZ set.
    let fp16_classes = [
        0x7E01u64, // qNaN
        0x0000,    // +0
        0x8000,    // -0
        0x7C00,    // +infinity
        0xFC00,    // -infinity
        0x0001,    // denormal
        0xBC00,    // negative finite
        0x7C01,    // sNaN
    ];
    let fp16_mask = 0xA55A_5AA5u64;
    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        for lane in 0..32u8 {
            SmirInterpreter::set_lane(
                &mut x86.xmm[17],
                lane,
                16,
                fp16_classes[usize::from(lane % 8)],
            );
        }
        x86.k[2] = u64::MAX;
        x86.k[3] = fp16_mask;
        x86.mxcsr = 0x1F80 | (1 << 6);
    }
    execute_lifted_x86(
        &[0x62, 0xB3, 0x7C, 0x4B, 0x66, 0xD1, 0xFF],
        &mut ctx,
        &mut memory,
    );
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        assert_eq!(x86.k[2], fp16_mask);
        assert_eq!(x86.mxcsr, 0x1F80 | (1 << 6));
    }

    // Scalar classification accepts high XMM sources and distinguishes an
    // sNaN from a qNaN using the raw quiet bit.
    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        SmirInterpreter::set_lane(&mut x86.xmm[18], 0, 64, 0x7FF0_0000_0000_0001);
        x86.k[1] = u64::MAX;
    }
    execute_lifted_x86(
        &[0x62, 0xB3, 0xFD, 0x08, 0x67, 0xCA, 0x80],
        &mut ctx,
        &mut memory,
    );
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        assert_eq!(x86.k[1], 1);
    }
    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        SmirInterpreter::set_lane(&mut x86.xmm[18], 0, 16, 0x7C01);
        x86.k[1] = u64::MAX;
    }
    execute_lifted_x86(
        &[0x62, 0xB3, 0x7C, 0x08, 0x67, 0xCA, 0x80],
        &mut ctx,
        &mut memory,
    );
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        assert_eq!(x86.k[1], 1);
    }

    // A broadcasted binary64 subnormal is classified as denormal with DAZ
    // clear and as zero with DAZ set. FPCLASS never changes MXCSR status.
    memory.write(0x108, &1u64.to_le_bytes()).unwrap();
    ctx.write_vreg(rax, 0x100);
    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.k[5] = 0xAD;
        x86.mxcsr = 0x1F80;
    }
    execute_lifted_x86(
        &[0x62, 0xF3, 0xFD, 0x5D, 0x66, 0x60, 0x01, 0x20],
        &mut ctx,
        &mut memory,
    );
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        assert_eq!(x86.k[4], 0xAD);
        assert_eq!(x86.mxcsr, 0x1F80);
    }
    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.k[5] = 0xAD;
        x86.mxcsr = 0x1F80 | (1 << 6);
    }
    execute_lifted_x86(
        &[0x62, 0xF3, 0xFD, 0x5D, 0x66, 0x60, 0x01, 0x20],
        &mut ctx,
        &mut memory,
    );
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        assert_eq!(x86.k[4], 0);
        assert_eq!(x86.mxcsr, 0x1F80 | (1 << 6));
    }

    // E4/E6 fault suppression skips an invalid packed broadcast or scalar
    // memory source when every relevant input-mask bit is clear.
    ctx.write_vreg(rax, 0x400);
    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.k[5] = 0;
        x86.k[7] = 0;
        x86.k[4] = u64::MAX;
        x86.k[6] = u64::MAX;
    }
    assert!(matches!(
        execute_lifted_x86(
            &[0x62, 0xF3, 0xFD, 0x5D, 0x66, 0x60, 0x01, 0x20],
            &mut ctx,
            &mut memory,
        ),
        BlockResult::Exit(ExitReason::Halt)
    ));
    assert!(matches!(
        execute_lifted_x86(
            &[0x62, 0xF3, 0x7D, 0x0F, 0x67, 0x70, 0x01, 0x7F],
            &mut ctx,
            &mut memory,
        ),
        BlockResult::Exit(ExitReason::Halt)
    ));
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        assert_eq!(x86.k[4], 0);
        assert_eq!(x86.k[6], 0);
    }

    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.k[7] = 1;
        x86.k[6] = 0x55;
    }
    assert!(matches!(
        execute_lifted_x86(
            &[0x62, 0xF3, 0x7D, 0x0F, 0x67, 0x70, 0x01, 0x7F],
            &mut ctx,
            &mut memory,
        ),
        BlockResult::Exit(ExitReason::MemoryFault { write: false, .. })
    ));
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        assert_eq!(x86.k[6], 0x55);
    }

    ctx.flags.materialize_all();
    assert_eq!(ctx.flags.materialized.to_rflags(), flags_before);
}
#[test]
fn x86_fp16_fma_is_single_round_mask_aware_and_exception_precise() {
    for (mode, expected) in [
        (FpRoundMode::RoundNearest, 0x3C00),
        (FpRoundMode::RoundDown, 0x3C00),
        (FpRoundMode::RoundUp, 0x3C01),
        (FpRoundMode::RoundTowardZero, 0x3C00),
    ] {
        // 1 * 1 + 2^-11 is exactly halfway between 1 and the next FP16
        // value. The result must be rounded once in the selected mode.
        let result = SmirInterpreter::x86_simd_fp_fma_non_nan(
            0x3C00,
            0x3C00,
            0x1000,
            X86_SIMD_F16,
            mode,
            0x1F80,
        );
        assert_eq!(result.bits, expected, "{mode:?}");
        assert_eq!(result.status, 1 << 5, "{mode:?}");
    }
    let gradual = SmirInterpreter::x86_simd_fp_fma_non_nan(
        0x0001,
        0x3C00,
        0,
        X86_SIMD_F16,
        FpRoundMode::RoundNearest,
        0x1F80 | (1 << 15),
    );
    assert_eq!(gradual.bits, 0x0001, "AVX512-FP16 ignores MXCSR.FTZ");

    let regs = [
        X86Reg::Xmm(0),
        X86Reg::Xmm(1),
        X86Reg::Xmm(2),
        X86Reg::Xmm(3),
    ]
    .map(|reg| VReg::Arch(ArchReg::X86(reg)));
    let k1 = VReg::Arch(ArchReg::X86(X86Reg::K(1)));
    let make_function = |round| {
        let mut builder = FunctionBuilder::new(FunctionId(0), 0x1000);
        builder.push_op(
            0x1000,
            OpKind::X86FP16Fma {
                dst: regs[3],
                src1: regs[0],
                src2: regs[1],
                src3: regs[2],
                mask: Some(k1),
                kind: X86FmaKind::Add,
                order: X86FmaOrder::Order132,
                round,
                lanes: 2,
            },
        );
        builder.set_terminator(Terminator::Trap {
            kind: TrapKind::Halt,
        });
        builder.finish()
    };
    let initialize = |ctx: &mut SmirContext| {
        if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
            // Lane zero would raise invalid and denormal-operand, but K1
            // suppresses it. Lane one is the exact halfway case above.
            SmirInterpreter::set_lane(&mut x86.xmm[0], 0, 16, 0x7D01);
            SmirInterpreter::set_lane(&mut x86.xmm[1], 0, 16, 0x0001);
            SmirInterpreter::set_lane(&mut x86.xmm[2], 0, 16, 0x7E55);
            SmirInterpreter::set_lane(&mut x86.xmm[0], 1, 16, 0x3C00);
            SmirInterpreter::set_lane(&mut x86.xmm[1], 1, 16, 0x1000);
            SmirInterpreter::set_lane(&mut x86.xmm[2], 1, 16, 0x3C00);
        }
        ctx.write_vreg(k1, 1 << 1);
    };

    let mut memory = FlatMemory::new(0x100);
    let mut dynamic = SmirContext::new_x86_64();
    initialize(&mut dynamic);
    let function = make_function(FpRoundMode::Dynamic);
    assert!(matches!(
        SmirInterpreter::new().execute_block(&mut dynamic, &mut memory, &function.blocks[0]),
        BlockResult::Exit(ExitReason::Halt)
    ));
    if let ArchRegState::X86_64(x86) = &dynamic.arch_regs {
        assert_eq!(SmirInterpreter::get_lane(&x86.xmm[3], 0, 16), 0);
        assert_eq!(SmirInterpreter::get_lane(&x86.xmm[3], 1, 16), 0x3C00);
        assert_eq!(x86.mxcsr & 0x3F, 1 << 5);
    }

    let mut embedded = SmirContext::new_x86_64();
    initialize(&mut embedded);
    let function = make_function(FpRoundMode::RoundUp);
    assert!(matches!(
        SmirInterpreter::new().execute_block(&mut embedded, &mut memory, &function.blocks[0]),
        BlockResult::Exit(ExitReason::Halt)
    ));
    if let ArchRegState::X86_64(x86) = &embedded.arch_regs {
        assert_eq!(SmirInterpreter::get_lane(&x86.xmm[3], 1, 16), 0x3C01);
        assert_eq!(x86.mxcsr & 0x3F, 0, "embedded rounding implies SAE");
    }

    let mut nan = SmirContext::new_x86_64();
    if let ArchRegState::X86_64(x86) = &mut nan.arch_regs {
        SmirInterpreter::set_lane(&mut x86.xmm[0], 0, 16, 0x7E11);
        SmirInterpreter::set_lane(&mut x86.xmm[1], 0, 16, 0x7E22);
        SmirInterpreter::set_lane(&mut x86.xmm[2], 0, 16, 0x7E33);
    }
    nan.write_vreg(k1, 1);
    let function = make_function(FpRoundMode::Dynamic);
    assert!(matches!(
        SmirInterpreter::new().execute_block(&mut nan, &mut memory, &function.blocks[0]),
        BlockResult::Exit(ExitReason::Halt)
    ));
    if let ArchRegState::X86_64(x86) = &nan.arch_regs {
        assert_eq!(SmirInterpreter::get_lane(&x86.xmm[3], 0, 16), 0x7E11);
        assert_eq!(x86.mxcsr & 0x3F, 0);
    }

    let mut invalid = SmirContext::new_x86_64();
    if let ArchRegState::X86_64(x86) = &mut invalid.arch_regs {
        SmirInterpreter::set_lane(&mut x86.xmm[0], 0, 16, 0);
        SmirInterpreter::set_lane(&mut x86.xmm[1], 0, 16, 0x3C00);
        SmirInterpreter::set_lane(&mut x86.xmm[2], 0, 16, 0x7C00);
    }
    invalid.write_vreg(k1, 1);
    assert!(matches!(
        SmirInterpreter::new().execute_block(&mut invalid, &mut memory, &function.blocks[0]),
        BlockResult::Exit(ExitReason::Halt)
    ));
    if let ArchRegState::X86_64(x86) = &invalid.arch_regs {
        assert_eq!(SmirInterpreter::get_lane(&x86.xmm[3], 0, 16), 0xFE00);
        assert_eq!(x86.mxcsr & 0x3F, 1);
    }

    let mut fault = SmirContext::new_x86_64();
    initialize(&mut fault);
    fault.write_vreg(k1, 1);
    let sentinel = [0xA5A5_A5A5_A5A5_A5A5; 16];
    if let ArchRegState::X86_64(x86) = &mut fault.arch_regs {
        x86.mxcsr &= !(1 << 7);
        x86.xmm[3] = sentinel;
    }
    let function = make_function(FpRoundMode::Dynamic);
    assert!(matches!(
        SmirInterpreter::new().execute_block(&mut fault, &mut memory, &function.blocks[0]),
        BlockResult::Exit(ExitReason::SimdFloatingPoint { .. })
    ));
    if let ArchRegState::X86_64(x86) = &fault.arch_regs {
        assert_eq!(
            x86.xmm[3], sentinel,
            "unmasked exception committed a result"
        );
        assert_ne!(x86.mxcsr & 1, 0);
    }
}
#[test]
fn lifted_evex_fp16_fma_executes_and_zero_mask_suppresses_memory_faults() {
    let mut ctx = SmirContext::new_x86_64();
    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        for lane in 0..8 {
            SmirInterpreter::set_lane(&mut x86.xmm[0], lane, 16, 0x3C00);
            SmirInterpreter::set_lane(&mut x86.xmm[1], lane, 16, 0x3C00);
        }
    }
    let mut memory = FlatMemory::new(0x100);
    assert!(matches!(
        execute_lifted_x86(&[0x62, 0xF6, 0x7D, 0x08, 0x98, 0xC8], &mut ctx, &mut memory),
        BlockResult::Exit(ExitReason::Halt)
    ));
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        for lane in 0..8 {
            assert_eq!(SmirInterpreter::get_lane(&x86.xmm[1], lane, 16), 0x4000);
        }
    }

    let rax = VReg::Arch(ArchReg::X86(X86Reg::Rax));
    let k1 = VReg::Arch(ArchReg::X86(X86Reg::K(1)));
    ctx.write_vreg(rax, 0x1_0000);
    ctx.write_vreg(k1, 0);
    assert!(matches!(
        execute_lifted_x86(&[0x62, 0xF6, 0x7D, 0x99, 0x98, 0x10], &mut ctx, &mut memory),
        BlockResult::Exit(ExitReason::Halt)
    ));
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        assert!(x86.xmm[2].iter().all(|word| *word == 0));
    }
}
#[test]
fn x86_fp16_complex_preserves_boundary_rounding_pair_masks_scalar_copy_and_masked_exceptions() {
    let dst = VReg::Arch(ArchReg::X86(X86Reg::Xmm(0)));
    let src1 = VReg::Arch(ArchReg::X86(X86Reg::Xmm(1)));
    let src2 = VReg::Arch(ArchReg::X86(X86Reg::Xmm(2)));
    let k1 = VReg::Arch(ArchReg::X86(X86Reg::K(1)));
    let make_function = |mask, pairs, scalar, mask_zeroing, accumulate, conjugate, round| {
        let mut builder = FunctionBuilder::new(FunctionId(0), 0x1000);
        builder.push_op(
            0x1000,
            OpKind::X86FP16Complex {
                dst,
                src1,
                src2,
                mask,
                width: VecWidth::V128,
                pairs,
                scalar,
                mask_zeroing,
                accumulate,
                conjugate,
                round,
            },
        );
        builder.set_terminator(Terminator::Trap {
            kind: TrapKind::Halt,
        });
        builder.finish()
    };
    let mut memory = FlatMemory::new(0x100);

    for (accumulate, conjugate, expected_real, expected_imag) in [
        (false, false, 0x4000, 0x4200),
        (false, true, 0x4000, 0xC200),
        (true, false, 0x4200, 0x4500),
        (true, true, 0x4200, 0xBC00),
    ] {
        let mut ctx = SmirContext::new_x86_64();
        if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
            SmirInterpreter::set_lane(&mut x86.xmm[0], 0, 16, 0x3C00); // 1 + 2i accumulator
            SmirInterpreter::set_lane(&mut x86.xmm[0], 1, 16, 0x4000);
            SmirInterpreter::set_lane(&mut x86.xmm[1], 0, 16, 0x3C00); // 1 + 0i
            SmirInterpreter::set_lane(&mut x86.xmm[1], 1, 16, 0);
            SmirInterpreter::set_lane(&mut x86.xmm[2], 0, 16, 0x4000); // 2 + 3i
            SmirInterpreter::set_lane(&mut x86.xmm[2], 1, 16, 0x4200);
        }
        let function = make_function(
            None,
            1,
            false,
            false,
            accumulate,
            conjugate,
            FpRoundMode::Dynamic,
        );
        assert!(matches!(
            SmirInterpreter::new().execute_block(&mut ctx, &mut memory, &function.blocks[0]),
            BlockResult::Exit(ExitReason::Halt)
        ));
        if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
            assert_eq!(SmirInterpreter::get_lane(&x86.xmm[0], 0, 16), expected_real);
            assert_eq!(SmirInterpreter::get_lane(&x86.xmm[0], 1, 16), expected_imag);
        }
    }

    // The first product is rounded to 106.125 before the second FMA.
    // Collapsing the two architectural boundaries would produce 0x56A1.
    let mut boundary = SmirContext::new_x86_64();
    if let ArchRegState::X86_64(x86) = &mut boundary.arch_regs {
        SmirInterpreter::set_lane(&mut x86.xmm[1], 0, 16, 0x44E5);
        SmirInterpreter::set_lane(&mut x86.xmm[1], 1, 16, 0x2A72);
        SmirInterpreter::set_lane(&mut x86.xmm[2], 0, 16, 0x4D6C);
        SmirInterpreter::set_lane(&mut x86.xmm[2], 1, 16, 0x3FFB);
    }
    let function = make_function(None, 1, false, false, false, false, FpRoundMode::Dynamic);
    assert!(matches!(
        SmirInterpreter::new().execute_block(&mut boundary, &mut memory, &function.blocks[0]),
        BlockResult::Exit(ExitReason::Halt)
    ));
    if let ArchRegState::X86_64(x86) = &boundary.arch_regs {
        assert_eq!(SmirInterpreter::get_lane(&x86.xmm[0], 0, 16), 0x56A0);
    }

    for (round, expected) in [
        (FpRoundMode::RoundNearest, 0x3C00),
        (FpRoundMode::RoundDown, 0x3BFF),
        (FpRoundMode::RoundUp, 0x3C00),
        (FpRoundMode::RoundTowardZero, 0x3BFF),
    ] {
        let mut directed = SmirContext::new_x86_64();
        if let ArchRegState::X86_64(x86) = &mut directed.arch_regs {
            SmirInterpreter::set_lane(&mut x86.xmm[1], 0, 16, 0x3C00);
            SmirInterpreter::set_lane(&mut x86.xmm[1], 1, 16, 0x3C00);
            SmirInterpreter::set_lane(&mut x86.xmm[2], 0, 16, 0x3C00);
            SmirInterpreter::set_lane(&mut x86.xmm[2], 1, 16, 0x0C00);
        }
        let function = make_function(None, 1, false, false, false, false, round);
        assert!(matches!(
            SmirInterpreter::new().execute_block(&mut directed, &mut memory, &function.blocks[0]),
            BlockResult::Exit(ExitReason::Halt)
        ));
        if let ArchRegState::X86_64(x86) = &directed.arch_regs {
            assert_eq!(
                SmirInterpreter::get_lane(&x86.xmm[0], 0, 16),
                expected,
                "{round:?}"
            );
            assert_eq!(x86.mxcsr & 0x3F, 0, "embedded rounding leaked status");
        }
    }

    let mut gradual = SmirContext::new_x86_64();
    if let ArchRegState::X86_64(x86) = &mut gradual.arch_regs {
        x86.mxcsr |= (1 << 6) | (1 << 15); // DAZ and FTZ are ignored for FP16
        SmirInterpreter::set_lane(&mut x86.xmm[1], 0, 16, 0x0001);
        SmirInterpreter::set_lane(&mut x86.xmm[1], 1, 16, 0);
        SmirInterpreter::set_lane(&mut x86.xmm[2], 0, 16, 0x3C00);
        SmirInterpreter::set_lane(&mut x86.xmm[2], 1, 16, 0);
    }
    let function = make_function(None, 1, false, false, false, false, FpRoundMode::Dynamic);
    assert!(matches!(
        SmirInterpreter::new().execute_block(&mut gradual, &mut memory, &function.blocks[0]),
        BlockResult::Exit(ExitReason::Halt)
    ));
    if let ArchRegState::X86_64(x86) = &gradual.arch_regs {
        assert_eq!(SmirInterpreter::get_lane(&x86.xmm[0], 0, 16), 0x0001);
        assert_ne!(x86.mxcsr & (1 << 1), 0);
    }

    let initialize_masked = |ctx: &mut SmirContext| {
        if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
            SmirInterpreter::set_lane(&mut x86.xmm[0], 0, 16, 0x3555);
            SmirInterpreter::set_lane(&mut x86.xmm[0], 1, 16, 0x3666);
            SmirInterpreter::set_lane(&mut x86.xmm[1], 0, 16, 0x7D01);
            SmirInterpreter::set_lane(&mut x86.xmm[1], 1, 16, 0);
            SmirInterpreter::set_lane(&mut x86.xmm[2], 0, 16, 0x3C00);
            SmirInterpreter::set_lane(&mut x86.xmm[2], 1, 16, 0);
            SmirInterpreter::set_lane(&mut x86.xmm[1], 2, 16, 0x3C00);
            SmirInterpreter::set_lane(&mut x86.xmm[1], 3, 16, 0);
            SmirInterpreter::set_lane(&mut x86.xmm[2], 2, 16, 0x4000);
            SmirInterpreter::set_lane(&mut x86.xmm[2], 3, 16, 0x4200);
        }
        ctx.write_vreg(k1, 1 << 1);
    };
    let mut masked_merge = SmirContext::new_x86_64();
    initialize_masked(&mut masked_merge);
    let function = make_function(
        Some(k1),
        4,
        false,
        false,
        false,
        false,
        FpRoundMode::Dynamic,
    );
    assert!(matches!(
        SmirInterpreter::new().execute_block(&mut masked_merge, &mut memory, &function.blocks[0]),
        BlockResult::Exit(ExitReason::Halt)
    ));
    if let ArchRegState::X86_64(x86) = &masked_merge.arch_regs {
        assert_eq!(SmirInterpreter::get_lane(&x86.xmm[0], 0, 16), 0x3555);
        assert_eq!(SmirInterpreter::get_lane(&x86.xmm[0], 1, 16), 0x3666);
        assert_eq!(SmirInterpreter::get_lane(&x86.xmm[0], 2, 16), 0x4000);
        assert_eq!(SmirInterpreter::get_lane(&x86.xmm[0], 3, 16), 0x4200);
        assert_eq!(x86.mxcsr & 0x3F, 0, "masked pair raised an exception");
    }

    let mut scalar = SmirContext::new_x86_64();
    if let ArchRegState::X86_64(x86) = &mut scalar.arch_regs {
        SmirInterpreter::set_lane(&mut x86.xmm[1], 0, 16, 0x3C00);
        SmirInterpreter::set_lane(&mut x86.xmm[1], 1, 16, 0);
        for lane in 2..8 {
            SmirInterpreter::set_lane(&mut x86.xmm[1], lane, 16, 0x3000 + u64::from(lane));
        }
        x86.xmm[1][2..].fill(u64::MAX);
        SmirInterpreter::set_lane(&mut x86.xmm[2], 0, 16, 0x4000);
        SmirInterpreter::set_lane(&mut x86.xmm[2], 1, 16, 0x4200);
    }
    let function = make_function(None, 1, true, false, false, false, FpRoundMode::Dynamic);
    assert!(matches!(
        SmirInterpreter::new().execute_block(&mut scalar, &mut memory, &function.blocks[0]),
        BlockResult::Exit(ExitReason::Halt)
    ));
    if let ArchRegState::X86_64(x86) = &scalar.arch_regs {
        for lane in 2..8 {
            assert_eq!(
                SmirInterpreter::get_lane(&x86.xmm[0], lane, 16),
                0x3000 + u64::from(lane)
            );
        }
        assert!(x86.xmm[0][2..].iter().all(|word| *word == 0));
    }

    let mut mandatory_masking = SmirContext::new_x86_64();
    if let ArchRegState::X86_64(x86) = &mut mandatory_masking.arch_regs {
        x86.mxcsr &= !(1 << 7); // invalid is architecturally unmasked in MXCSR
        SmirInterpreter::set_lane(&mut x86.xmm[1], 0, 16, 0x7D01);
        SmirInterpreter::set_lane(&mut x86.xmm[1], 1, 16, 0);
        SmirInterpreter::set_lane(&mut x86.xmm[2], 0, 16, 0x3C00);
        SmirInterpreter::set_lane(&mut x86.xmm[2], 1, 16, 0);
    }
    let function = make_function(None, 1, false, false, false, false, FpRoundMode::Dynamic);
    assert!(matches!(
        SmirInterpreter::new().execute_block(
            &mut mandatory_masking,
            &mut memory,
            &function.blocks[0]
        ),
        BlockResult::Exit(ExitReason::Halt)
    ));
    if let ArchRegState::X86_64(x86) = &mandatory_masking.arch_regs {
        assert_eq!(SmirInterpreter::get_lane(&x86.xmm[0], 0, 16), 0x7F01);
        assert_ne!(x86.mxcsr & 1, 0);
    }

    let mut embedded = SmirContext::new_x86_64();
    if let ArchRegState::X86_64(x86) = &mut embedded.arch_regs {
        SmirInterpreter::set_lane(&mut x86.xmm[1], 0, 16, 0x7D01);
        SmirInterpreter::set_lane(&mut x86.xmm[1], 1, 16, 0);
        SmirInterpreter::set_lane(&mut x86.xmm[2], 0, 16, 0x3C00);
        SmirInterpreter::set_lane(&mut x86.xmm[2], 1, 16, 0);
    }
    let function = make_function(
        None,
        1,
        false,
        false,
        false,
        false,
        FpRoundMode::RoundNearest,
    );
    assert!(matches!(
        SmirInterpreter::new().execute_block(&mut embedded, &mut memory, &function.blocks[0]),
        BlockResult::Exit(ExitReason::Halt)
    ));
    if let ArchRegState::X86_64(x86) = &embedded.arch_regs {
        assert_eq!(
            x86.mxcsr & 0x3F,
            0,
            "embedded rounding did not suppress status"
        );
    }
}
#[test]
fn lifted_evex_fp16_complex_zero_mask_suppresses_memory_fault() {
    let mut ctx = SmirContext::new_x86_64();
    let rax = VReg::Arch(ArchReg::X86(X86Reg::Rax));
    let k1 = VReg::Arch(ArchReg::X86(X86Reg::K(1)));
    ctx.write_vreg(rax, 0x1_0000);
    ctx.write_vreg(k1, 0);
    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.xmm[2][0] = 0xA5A5_5A5A_1234_5678;
    }
    let mut memory = FlatMemory::new(0x100);
    assert!(matches!(
        execute_lifted_x86(&[0x62, 0xF6, 0x7E, 0x09, 0xD7, 0x10], &mut ctx, &mut memory),
        BlockResult::Exit(ExitReason::Halt)
    ));
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        assert_eq!(x86.xmm[2][0] & 0xFFFF_FFFF, 0x1234_5678);
        assert!(x86.xmm[2][2..].iter().all(|word| *word == 0));
    }
}
