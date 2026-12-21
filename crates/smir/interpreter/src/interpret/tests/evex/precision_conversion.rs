use super::*;

#[test]
fn lifted_x86_packed_int_to_fp16_is_exact_masked_atomic_and_sae_aware() {
    let rax = VReg::Arch(ArchReg::X86(X86Reg::Rax));
    let k2 = VReg::Arch(ArchReg::X86(X86Reg::K(2)));
    let k5 = VReg::Arch(ArchReg::X86(X86Reg::K(5)));
    let k6 = VReg::Arch(ArchReg::X86(X86Reg::K(6)));
    let sentinel = 0xCAFE_BABE_DEAD_BEEFu64;
    let mut memory = FlatMemory::new(0x400);
    let mut ctx = SmirContext::new_x86_64();
    ctx.flags.materialized = MaterializedFlags::from_rflags(0xCD7);
    ctx.flags.lazy = None;

    // Nearest-even integer conversion is performed directly at binary16
    // precision. A zero-masked lane contributes no precision status, and
    // narrowing clears every architectural bit above the FP16 results.
    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.xmm[1] = [sentinel; 16];
        for (lane, value) in [2049i32, -2049, 65_520, 3].into_iter().enumerate() {
            SmirInterpreter::set_lane(&mut x86.xmm[3], lane as u8, 32, u64::from(value as u32));
        }
        x86.mxcsr = 0x1F80;
    }
    ctx.write_vreg(k2, 0b1101);
    let exit = execute_lifted_x86(&[0x62, 0xF5, 0x7C, 0x8A, 0x5B, 0xCB], &mut ctx, &mut memory);
    assert!(matches!(exit, BlockResult::Exit(ExitReason::Halt)));
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        assert_eq!(SmirInterpreter::get_lane(&x86.xmm[1], 0, 16), 0x6800);
        assert_eq!(SmirInterpreter::get_lane(&x86.xmm[1], 1, 16), 0);
        assert_eq!(SmirInterpreter::get_lane(&x86.xmm[1], 2, 16), 0x7C00);
        assert_eq!(SmirInterpreter::get_lane(&x86.xmm[1], 3, 16), 0x4200);
        assert!(x86.xmm[1][1..].iter().all(|word| *word == 0));
        assert_eq!(x86.mxcsr & ((1 << 3) | (1 << 5)), (1 << 3) | (1 << 5));
    }

    // A 512-bit unsigned-quadword form with RZ-SAE retains merging lanes,
    // rounds the full u64 domain to max-finite FP16, and leaves MXCSR exact.
    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.xmm[4] = [sentinel; 16];
        x86.xmm[6] = [u64::MAX; 16];
        x86.mxcsr = (0x1F80 & !(3 << 13)) | (2 << 13);
    }
    ctx.write_vreg(k5, 1);
    let mxcsr_before = match &ctx.arch_regs {
        ArchRegState::X86_64(x86) => x86.mxcsr,
        _ => unreachable!(),
    };
    let exit = execute_lifted_x86(&[0x62, 0xF5, 0xFF, 0x7D, 0x7A, 0xE6], &mut ctx, &mut memory);
    assert!(matches!(exit, BlockResult::Exit(ExitReason::Halt)));
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        assert_eq!(SmirInterpreter::get_lane(&x86.xmm[4], 0, 16), 0x7BFF);
        for lane in 1..8 {
            assert_eq!(
                SmirInterpreter::get_lane(&x86.xmm[4], lane, 16),
                SmirInterpreter::get_lane(&[sentinel; 16], lane, 16),
            );
        }
        assert!(x86.xmm[4][2..].iter().all(|word| *word == 0));
        assert_eq!(x86.mxcsr, mxcsr_before);
    }

    // Unmasked overflow sets OE+PE and traps before the destination commits.
    let original = [0x0123_4567_89AB_CDEFu64; 16];
    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.xmm[7] = original;
        x86.xmm[8] = [0; 16];
        SmirInterpreter::set_lane(&mut x86.xmm[8], 0, 16, 65_535);
        x86.mxcsr = 0x1F80 & !(1 << 10);
    }
    ctx.write_vreg(k6, 1);
    let exit = execute_lifted_x86(&[0x62, 0xD5, 0x7F, 0x2E, 0x7D, 0xF8], &mut ctx, &mut memory);
    assert!(matches!(
        exit,
        BlockResult::Exit(ExitReason::SimdFloatingPoint { .. })
    ));
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        assert_eq!(x86.xmm[7], original);
        assert_eq!(x86.mxcsr & ((1 << 3) | (1 << 5)), (1 << 3) | (1 << 5));
    }

    // An all-zero mask suppresses an out-of-range broadcast access. Making
    // one lane active exposes the fault and preserves the old destination.
    ctx.write_vreg(rax, 0x1000);
    ctx.write_vreg(k2, 0);
    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.xmm[1] = [sentinel; 16];
        x86.mxcsr = 0x1F80;
    }
    let bytes = [0x62, 0xF5, 0x7C, 0x9A, 0x5B, 0x48, 0x7F];
    let exit = execute_lifted_x86(&bytes, &mut ctx, &mut memory);
    assert!(matches!(exit, BlockResult::Exit(ExitReason::Halt)));
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        assert!(x86.xmm[1].iter().all(|word| *word == 0));
    }
    ctx.write_vreg(k2, 1);
    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.xmm[1] = original;
    }
    let exit = execute_lifted_x86(&bytes, &mut ctx, &mut memory);
    assert!(matches!(
        exit,
        BlockResult::Exit(ExitReason::MemoryFault { write: false, .. })
    ));
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        assert_eq!(x86.xmm[1], original);
    }

    ctx.flags.materialize_all();
    assert_eq!(ctx.flags.materialized.to_rflags(), 0xCD7);
}
#[test]
fn lifted_x86_packed_fp16_to_int_is_exact_masked_atomic_and_sae_aware() {
    let rax = VReg::Arch(ArchReg::X86(X86Reg::Rax));
    let k2 = VReg::Arch(ArchReg::X86(X86Reg::K(2)));
    let original = [0xCAFE_BABE_DEAD_BEEFu64; 16];
    let mut memory = FlatMemory::new(0x400);
    let mut ctx = SmirContext::new_x86_64();
    ctx.flags.materialized = MaterializedFlags::from_rflags(0xCD7);
    ctx.flags.lazy = None;

    // Nearest-even conversion is exact at the binary16 source precision;
    // masked-invalid and inexact lanes accumulate IE and PE atomically.
    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.xmm[1] = original;
        for (lane, bits) in [0x4100u16, 0xC100, 0x3A00, 0x7E01].into_iter().enumerate() {
            SmirInterpreter::set_lane(&mut x86.xmm[3], lane as u8, 16, u64::from(bits));
        }
        x86.mxcsr = 0x1F80;
    }
    ctx.write_vreg(k2, 0b1111);
    let exit = execute_lifted_x86(&[0x62, 0xF5, 0x7D, 0x8A, 0x5B, 0xCB], &mut ctx, &mut memory);
    assert!(matches!(exit, BlockResult::Exit(ExitReason::Halt)));
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        assert_eq!(SmirInterpreter::get_lane(&x86.xmm[1], 0, 32), 2);
        assert_eq!(
            SmirInterpreter::get_lane(&x86.xmm[1], 1, 32),
            (-2i32) as u32 as u64
        );
        assert_eq!(SmirInterpreter::get_lane(&x86.xmm[1], 2, 32), 1);
        assert_eq!(SmirInterpreter::get_lane(&x86.xmm[1], 3, 32), 0x8000_0000);
        assert!(x86.xmm[1][2..].iter().all(|word| *word == 0));
        assert_eq!(x86.mxcsr & ((1 << 0) | (1 << 5)), (1 << 0) | (1 << 5));
    }

    // An unmasked precision exception updates MXCSR but commits no vector
    // destination state.
    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.xmm[1] = original;
        x86.xmm[3] = [0; 16];
        SmirInterpreter::set_lane(&mut x86.xmm[3], 0, 16, 0x4100);
        x86.mxcsr = 0x1F80 & !(1 << 12);
    }
    let exit = execute_lifted_x86(&[0x62, 0xF5, 0x7D, 0x08, 0x5B, 0xCB], &mut ctx, &mut memory);
    assert!(matches!(
        exit,
        BlockResult::Exit(ExitReason::SimdFloatingPoint { .. })
    ));
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        assert_eq!(x86.xmm[1], original);
        assert_ne!(x86.mxcsr & (1 << 5), 0);
    }

    // Embedded rounding with SAE is fixed to the 512-bit form and leaves
    // MXCSR unchanged while applying directed rounding per active lane.
    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.xmm[1] = original;
        x86.xmm[3] = [0; 16];
        SmirInterpreter::set_lane(&mut x86.xmm[3], 0, 16, 0x4100);
        SmirInterpreter::set_lane(&mut x86.xmm[3], 1, 16, 0xC100);
        x86.mxcsr = 0x1F80 | 0x21;
    }
    let mxcsr_before = match &ctx.arch_regs {
        ArchRegState::X86_64(x86) => x86.mxcsr,
        _ => unreachable!(),
    };
    let exit = execute_lifted_x86(&[0x62, 0xF5, 0x7D, 0x38, 0x7D, 0xCB], &mut ctx, &mut memory);
    assert!(matches!(exit, BlockResult::Exit(ExitReason::Halt)));
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        assert_eq!(SmirInterpreter::get_lane(&x86.xmm[1], 0, 16), 2);
        assert_eq!(
            SmirInterpreter::get_lane(&x86.xmm[1], 1, 16),
            (-3i16) as u16 as u64
        );
        assert_eq!(x86.mxcsr, mxcsr_before);
    }

    // The 128-bit quadword destination consumes exactly two FP16 lanes
    // (four bytes), not the eight-byte minimum architectural XMM region.
    ctx.write_vreg(rax, 0x3FC);
    memory.write(0x3FC, &[0x00, 0x3C, 0x00, 0x40]).unwrap(); // +1, +2
    let exit = execute_lifted_x86(&[0x62, 0xF5, 0x7D, 0x08, 0x7B, 0x08], &mut ctx, &mut memory);
    assert!(matches!(exit, BlockResult::Exit(ExitReason::Halt)));
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        assert_eq!(SmirInterpreter::get_lane(&x86.xmm[1], 0, 64), 1);
        assert_eq!(SmirInterpreter::get_lane(&x86.xmm[1], 1, 64), 2);
    }

    // A zero opmask suppresses every broadcast access. Activating one lane
    // exposes the fault before the old destination can be modified.
    ctx.write_vreg(rax, 0x1000);
    ctx.write_vreg(k2, 0);
    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.xmm[1] = original;
        x86.mxcsr = 0x1F80;
    }
    let bytes = [0x62, 0xF5, 0x7D, 0x1A, 0x7B, 0x48, 0x7F];
    let exit = execute_lifted_x86(&bytes, &mut ctx, &mut memory);
    assert!(matches!(exit, BlockResult::Exit(ExitReason::Halt)));
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        assert_eq!(x86.xmm[1][0], original[0]);
        assert!(x86.xmm[1][2..].iter().all(|word| *word == 0));
    }
    ctx.write_vreg(k2, 1);
    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.xmm[1] = original;
    }
    let exit = execute_lifted_x86(&bytes, &mut ctx, &mut memory);
    assert!(matches!(
        exit,
        BlockResult::Exit(ExitReason::MemoryFault { write: false, .. })
    ));
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        assert_eq!(x86.xmm[1], original);
    }

    ctx.flags.materialize_all();
    assert_eq!(ctx.flags.materialized.to_rflags(), 0xCD7);
}
#[test]
fn x86_fp16_to_integer_exact_boundaries_cover_rounding_signedness_and_status() {
    let cvt = |bits, width, signed, round| {
        SmirInterpreter::x86_simd_fp_to_int(bits, X86_SIMD_F16, width, signed, round)
    };
    for (round, positive, negative) in [
        (FpRoundMode::RoundNearest, 0, 0),
        (FpRoundMode::RoundDown, 0, u32::MAX as u64),
        (FpRoundMode::RoundUp, 1, 0),
        (FpRoundMode::RoundTowardZero, 0, 0),
    ] {
        let plus_half = cvt(0x3800, 32, true, round);
        let minus_half = cvt(0xB800, 32, true, round);
        assert_eq!(plus_half.bits, positive);
        assert_eq!(minus_half.bits, negative);
        assert_eq!(plus_half.status, 1 << 5);
        assert_eq!(minus_half.status, 1 << 5);
    }

    for (bits, signed, expected, status) in [
        (0x77FF, true, 32_752, 0),
        (0x7800, true, 0x8000, 1),
        (0xF800, true, 0x8000, 0),
        (0x7BFF, false, 65_504, 0),
        (0xBC00, false, 0xFFFF, 1),
        (0x7C00, false, 0xFFFF, 1),
        (0x7E01, false, 0xFFFF, 1),
        (0x0001, false, 0, 1 << 5),
    ] {
        let actual = cvt(bits, 16, signed, FpRoundMode::RoundNearest);
        assert_eq!(actual.bits, expected, "bits={bits:04X}");
        assert_eq!(actual.status, status, "bits={bits:04X}");
    }

    let unsigned_negative_half_nearest = cvt(0xB800, 16, false, FpRoundMode::RoundNearest);
    assert_eq!(unsigned_negative_half_nearest.bits, 0);
    assert_eq!(unsigned_negative_half_nearest.status, 1 << 5);
    let unsigned_negative_half_down = cvt(0xB800, 16, false, FpRoundMode::RoundDown);
    assert_eq!(unsigned_negative_half_down.bits, 0xFFFF);
    assert_eq!(unsigned_negative_half_down.status, 1);

    for width in [32, 64] {
        let max_finite = cvt(0x7BFF, width, true, FpRoundMode::RoundNearest);
        assert_eq!(max_finite.bits, 65_504);
        assert_eq!(max_finite.status, 0);
    }
}
#[test]
fn lifted_evex_scalar_precision_family_executes_masks_er_sae_faults_and_exceptions() {
    let rax = VReg::Arch(ArchReg::X86(X86Reg::Rax));
    let mut memory = FlatMemory::new(0x400);
    let mut ctx = SmirContext::new_x86_64();
    ctx.flags.materialized = MaterializedFlags::from_rflags(0xCD7);
    ctx.flags.lazy = None;
    let merge = [0x0123_4567_89AB_CDEFu64; 16];

    for (name, bytes, source, to_bits, expected) in [
        (
            "VCVTSD2SS",
            &[0x62, 0xF1, 0xFF, 0x09, 0x5A, 0xCA][..],
            1.5f64.to_bits(),
            32u32,
            u64::from(1.5f32.to_bits()),
        ),
        (
            "VCVTSS2SD",
            &[0x62, 0xF1, 0x7E, 0x09, 0x5A, 0xCA][..],
            u64::from(1.5f32.to_bits()),
            64,
            1.5f64.to_bits(),
        ),
        (
            "VCVTSD2SH",
            &[0x62, 0xF5, 0xFF, 0x09, 0x5A, 0xCA][..],
            1.5f64.to_bits(),
            16,
            0x3E00,
        ),
        (
            "VCVTSH2SD",
            &[0x62, 0xF5, 0x7E, 0x09, 0x5A, 0xCA][..],
            0x3E00,
            64,
            1.5f64.to_bits(),
        ),
        (
            "VCVTSS2SH",
            &[0x62, 0xF5, 0x7C, 0x09, 0x1D, 0xCA][..],
            u64::from(1.5f32.to_bits()),
            16,
            0x3E00,
        ),
        (
            "VCVTSH2SS",
            &[0x62, 0xF6, 0x7C, 0x09, 0x13, 0xCA][..],
            0x3E00,
            32,
            u64::from(1.5f32.to_bits()),
        ),
    ] {
        if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
            x86.xmm[0] = merge;
            x86.xmm[1] = [u64::MAX; 16];
            x86.xmm[2] = [0; 16];
            x86.xmm[2][0] = source;
            x86.k[1] = 1;
            x86.mxcsr = 0x1F80;
        }
        assert!(matches!(
            execute_lifted_x86(bytes, &mut ctx, &mut memory),
            BlockResult::Exit(ExitReason::Halt)
        ));
        if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
            let low_mask = if to_bits == 64 {
                u64::MAX
            } else {
                (1u64 << to_bits) - 1
            };
            assert_eq!(x86.xmm[1][0] & low_mask, expected, "{name}: result");
            assert_eq!(
                x86.xmm[1][0] & !low_mask,
                merge[0] & !low_mask,
                "{name}: merge"
            );
            assert_eq!(x86.xmm[1][1], merge[1], "{name}: merge");
            assert!(x86.xmm[1][2..].iter().all(|word| *word == 0));
        }
    }

    let midpoint = 1.0f64 + 2.0f64.powi(-11);
    for (name, bytes, source, mxcsr, expected, expected_status) in [
        (
            "embedded nearest direct",
            &[0x62, 0xF5, 0xFF, 0x19, 0x5A, 0xCA][..],
            midpoint + 2.0f64.powi(-30),
            (0x1F80 & !(3 << 13)) | (1 << 13),
            0x3C01u16,
            0u32,
        ),
        (
            "embedded round up",
            &[0x62, 0xF5, 0xFF, 0x59, 0x5A, 0xCA][..],
            midpoint,
            (0x1F80 & !(3 << 13)) | (1 << 13),
            0x3C01,
            0,
        ),
        (
            "MXCSR round down",
            &[0x62, 0xF5, 0xFF, 0x09, 0x5A, 0xCA][..],
            midpoint,
            (0x1F80 & !(3 << 13)) | (1 << 13),
            0x3C00,
            1 << 5,
        ),
    ] {
        if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
            x86.xmm[0] = merge;
            x86.xmm[1] = [u64::MAX; 16];
            x86.xmm[2][0] = source.to_bits();
            x86.k[1] = 1;
            x86.mxcsr = mxcsr;
        }
        execute_lifted_x86(bytes, &mut ctx, &mut memory);
        if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
            assert_eq!(x86.xmm[1][0] as u16, expected, "{name}");
            assert_eq!(x86.mxcsr & 0x3F, expected_status, "{name}: MXCSR");
        }
    }

    // SAE quiets an SNaN result without updating MXCSR.INVALID.
    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.xmm[0] = merge;
        x86.xmm[1] = [u64::MAX; 16];
        x86.xmm[2][0] = 0x7C01;
        x86.k[1] = 1;
        x86.mxcsr = 0x1F80;
    }
    execute_lifted_x86(&[0x62, 0xF6, 0x7C, 0x19, 0x13, 0xCA], &mut ctx, &mut memory);
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        assert_eq!(x86.xmm[1][0] as u32, 0x7FC0_2000);
        assert_eq!(x86.mxcsr & 0x3F, 0);
    }

    // FP16 denormals are never treated as zero, even when DAZ is set;
    // scalar SH conversions still report the denormal status.
    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.xmm[0] = merge;
        x86.xmm[1] = [u64::MAX; 16];
        x86.xmm[2][0] = 1;
        x86.k[1] = 1;
        x86.mxcsr = 0x1F80 | (1 << 6);
    }
    execute_lifted_x86(&[0x62, 0xF6, 0x7C, 0x09, 0x13, 0xCA], &mut ctx, &mut memory);
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        assert_eq!(x86.xmm[1][0] as u32, 0x3380_0000);
        assert_eq!(x86.mxcsr & (1 << 1), 1 << 1);
    }

    // Inactive memory masks suppress the load and all FP exceptions.
    ctx.write_vreg(rax, 0x400);
    for (zeroing, p2, expected_low) in [(false, 0x09u8, 0xBEEF), (true, 0x89, 0)] {
        let old = [0xCAFE_BABE_DEAD_BEEFu64; 16];
        if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
            x86.xmm[0] = merge;
            x86.xmm[1] = old;
            x86.k[1] = 0;
            x86.mxcsr = 0x1F80 & !(1 << 7);
        }
        let exit = execute_lifted_x86(&[0x62, 0xF5, 0x7C, p2, 0x1D, 0x08], &mut ctx, &mut memory);
        assert!(
            matches!(exit, BlockResult::Exit(ExitReason::Halt)),
            "{zeroing}"
        );
        if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
            assert_eq!(x86.xmm[1][0] as u16, expected_low);
            assert_eq!(x86.xmm[1][0] & !0xFFFF, merge[0] & !0xFFFF);
            assert_eq!(x86.mxcsr & 0x3F, 0);
        }
    }

    let original = [0xA5A5_5A5A_0123_4567u64; 16];
    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.xmm[1] = original;
        x86.k[1] = 1;
        x86.mxcsr = 0x1F80;
    }
    let fault = execute_lifted_x86(&[0x62, 0xF5, 0x7C, 0x09, 0x1D, 0x08], &mut ctx, &mut memory);
    assert!(matches!(
        fault,
        BlockResult::Exit(ExitReason::MemoryFault { write: false, .. })
    ));
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        assert_eq!(x86.xmm[1], original);
        assert_eq!(x86.mxcsr & 0x3F, 0);
    }

    // An unmasked overflow records MXCSR status and traps atomically.
    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.xmm[1] = original;
        x86.xmm[2][0] = u64::from(f32::MAX.to_bits());
        x86.k[1] = 1;
        x86.mxcsr = 0x1F80 & !(1 << 10);
    }
    let overflow = execute_lifted_x86(&[0x62, 0xF5, 0x7C, 0x09, 0x1D, 0xCA], &mut ctx, &mut memory);
    assert!(matches!(
        overflow,
        BlockResult::Exit(ExitReason::SimdFloatingPoint { .. })
    ));
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        assert_eq!(x86.xmm[1], original);
        assert_ne!(x86.mxcsr & (1 << 3), 0);
    }
    ctx.flags.materialize_all();
    assert_eq!(ctx.flags.materialized.to_rflags(), 0xCD7);
}
#[test]
fn lifted_evex_packed_fp_convert_honors_masks_high_regs_and_embedded_rounding() {
    let k1 = VReg::Arch(ArchReg::X86(X86Reg::K(1)));
    let k3 = VReg::Arch(ArchReg::X86(X86Reg::K(3)));
    let k4 = VReg::Arch(ArchReg::X86(X86Reg::K(4)));
    let sentinel = 0xCAFE_BABE_DEAD_BEEFu64;
    let mut ctx = SmirContext::new_x86_64();
    let mut memory = FlatMemory::new(0x1000);
    ctx.flags.materialized = MaterializedFlags::from_rflags(0xCD7);
    ctx.flags.lazy = None;

    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.xmm[0] = [sentinel; 16];
        for lane in 0..8 {
            SmirInterpreter::set_lane(
                &mut x86.xmm[1],
                lane,
                32,
                (f32::from(lane + 1)).to_bits().into(),
            );
        }
    }
    ctx.write_vreg(k1, 0b0101_0101);
    execute_lifted_x86(&[0x62, 0xF1, 0x7C, 0xC9, 0x5A, 0xC1], &mut ctx, &mut memory); // VCVTPS2PD zmm0{k1}{z},ymm1
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        for lane in 0..8 {
            let actual = SmirInterpreter::get_lane(&x86.xmm[0], lane, 64);
            let expected = if lane % 2 == 0 {
                f64::from(lane + 1).to_bits()
            } else {
                0
            };
            assert_eq!(actual, expected, "zero-mask lane {lane}");
        }
        assert!(x86.xmm[0][8..].iter().all(|word| *word == 0));
    }

    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.xmm[18] = [sentinel; 16];
        for lane in 0..8 {
            SmirInterpreter::set_lane(
                &mut x86.xmm[17],
                lane,
                32,
                (f32::from(lane + 10)).to_bits().into(),
            );
        }
    }
    ctx.write_vreg(k3, 0b0000_1111);
    execute_lifted_x86(&[0x62, 0xA1, 0x7C, 0x4B, 0x5A, 0xD1], &mut ctx, &mut memory); // VCVTPS2PD zmm18{k3},ymm17
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        for lane in 0..8 {
            let actual = SmirInterpreter::get_lane(&x86.xmm[18], lane, 64);
            let expected = if lane < 4 {
                f64::from(lane + 10).to_bits()
            } else {
                sentinel
            };
            assert_eq!(actual, expected, "merge-mask high lane {lane}");
        }
        assert!(x86.xmm[18][8..].iter().all(|word| *word == 0));
    }

    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.xmm[5] = [sentinel; 16];
        for lane in 0..8 {
            x86.xmm[6][lane as usize] = f64::from(lane + 1).to_bits();
        }
    }
    ctx.write_vreg(k4, 0b1010_0101);
    execute_lifted_x86(&[0x62, 0xF1, 0xFD, 0xCC, 0x5A, 0xEE], &mut ctx, &mut memory); // VCVTPD2PS ymm5{k4}{z},zmm6
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        for lane in 0..8 {
            let actual = SmirInterpreter::get_lane(&x86.xmm[5], lane, 32) as u32;
            let expected = if 0b1010_0101 & (1 << lane) != 0 {
                (f32::from(lane + 1)).to_bits()
            } else {
                0
            };
            assert_eq!(actual, expected, "narrow mask lane {lane}");
        }
        assert!(x86.xmm[5][4..].iter().all(|word| *word == 0));
    }

    let midpoint = 1.0f64 + 2.0f64.powi(-24);
    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.xmm[0] = [sentinel; 16];
        x86.xmm[1][..8].fill(midpoint.to_bits());
        x86.mxcsr = (0x1F80 & !(3 << 13)) | (2 << 13); // MXCSR rounds up.
    }
    ctx.write_vreg(k1, 0xFF);
    execute_lifted_x86(&[0x62, 0xF1, 0xFD, 0x39, 0x5A, 0xC1], &mut ctx, &mut memory); // VCVTPD2PS ymm0{k1},zmm1,{rd-sae}
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        for lane in 0..8 {
            assert_eq!(
                SmirInterpreter::get_lane(&x86.xmm[0], lane, 32) as u32,
                1.0f32.to_bits(),
                "embedded round-down lane {lane}"
            );
        }
    }

    // VCVTPS2PD is exact: register-source EVEX.b selects SAE and a 512-bit
    // result, while all four L'L encodings are ignored rather than selecting
    // rounding control. Unmasked invalid/denormal exceptions therefore neither
    // trap nor update MXCSR.
    let source: [u32; 8] = [
        0x7F80_0001,
        0x0000_0001,
        0xFF80_0001,
        0x8000_0001,
        0x3F80_0000,
        0xC000_0000,
        0x7F80_0000,
        0xFF80_0000,
    ];
    let mut first_result = None;
    for p2 in [0x19, 0x39, 0x59, 0x79] {
        if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
            x86.xmm[0] = [sentinel; 16];
            for (lane, bits) in source.into_iter().enumerate() {
                SmirInterpreter::set_lane(&mut x86.xmm[1], lane as u8, 32, u64::from(bits));
            }
            x86.k[1] = 0xFF;
            x86.mxcsr = 0x1F80 & !((1 << 7) | (1 << 8));
        }
        let mxcsr_before = match &ctx.arch_regs {
            ArchRegState::X86_64(x86) => x86.mxcsr,
            _ => unreachable!(),
        };
        let exit = execute_lifted_x86(&[0x62, 0xF1, 0x7C, p2, 0x5A, 0xC1], &mut ctx, &mut memory);
        assert!(matches!(exit, BlockResult::Exit(ExitReason::Halt)));
        if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
            assert_eq!(x86.mxcsr, mxcsr_before, "SAE status for p2={p2:#04X}");
            assert_eq!(
                x86.xmm[0][1],
                f64::from(f32::from_bits(1)).to_bits(),
                "exact denormal widening for p2={p2:#04X}"
            );
            assert_eq!(
                x86.xmm[0][0] & 0x7FF8_0000_0000_0000,
                0x7FF8_0000_0000_0000,
                "SNaN quieting for p2={p2:#04X}"
            );
            assert!(x86.xmm[0][8..].iter().all(|word| *word == 0));
            if let Some(expected) = first_result {
                assert_eq!(x86.xmm[0], expected, "L'L must be ignored for p2={p2:#04X}");
            } else {
                first_result = Some(x86.xmm[0]);
            }
        }
    }

    ctx.flags.materialize_all();
    assert_eq!(ctx.flags.materialized.to_rflags(), 0xCD7);
}
#[test]
fn lifted_packed_fp16_precision_conversions_are_exact_and_honor_daz_ftz_er_sae() {
    let rax = VReg::Arch(ArchReg::X86(X86Reg::Rax));
    let k1 = VReg::Arch(ArchReg::X86(X86Reg::K(1)));
    let sentinel = 0xCAFE_BABE_DEAD_BEEFu64;
    let mut ctx = SmirContext::new_x86_64();
    let mut memory = FlatMemory::new(0x1000);
    ctx.flags.materialized = MaterializedFlags::from_rflags(0xCD7);
    ctx.flags.lazy = None;

    // VCVTPH2PS explicitly ignores DAZ and reports no denormal status.
    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.xmm[0] = [sentinel; 16];
        x86.xmm[1][0] = 0x7C00_0001_C000_3C00;
        x86.mxcsr = 0x1F80 | (1 << 6);
    }
    let exit = execute_lifted_x86(&[0xC4, 0xE2, 0x79, 0x13, 0xC1], &mut ctx, &mut memory);
    assert!(matches!(exit, BlockResult::Exit(ExitReason::Halt)));
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        assert_eq!(
            [
                SmirInterpreter::get_lane(&x86.xmm[0], 0, 32) as u32,
                SmirInterpreter::get_lane(&x86.xmm[0], 1, 32) as u32,
                SmirInterpreter::get_lane(&x86.xmm[0], 2, 32) as u32,
                SmirInterpreter::get_lane(&x86.xmm[0], 3, 32) as u32,
            ],
            [
                1.0f32.to_bits(),
                (-2.0f32).to_bits(),
                0x3380_0000,
                f32::INFINITY.to_bits(),
            ]
        );
        assert_eq!(x86.mxcsr & (1 << 1), 0);
        assert!(x86.xmm[0][2..].iter().all(|word| *word == 0));
    }

    // VCVTPH2PD preserves FP16 denormals despite DAZ, reports DE, and
    // observes merging-mask semantics.
    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.xmm[0] = [sentinel; 16];
        x86.xmm[1][0] = 1;
        x86.mxcsr = 0x1F80 | (1 << 6);
    }
    ctx.write_vreg(k1, 1);
    let exit = execute_lifted_x86(&[0x62, 0xF5, 0x7C, 0x09, 0x5A, 0xC1], &mut ctx, &mut memory);
    assert!(matches!(exit, BlockResult::Exit(ExitReason::Halt)));
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        assert_eq!(x86.xmm[0][0], 2.0f64.powi(-24).to_bits());
        assert_eq!(x86.xmm[0][1], sentinel);
        assert!(x86.xmm[0][2..].iter().all(|word| *word == 0));
        assert_eq!(x86.mxcsr & (1 << 1), 1 << 1);
    }

    // VCVTPH2PSX broadcast preserves an FP16 denormal despite DAZ and,
    // unlike its non-broadcast form, reports the denormal exception.
    ctx.write_vreg(rax, 0x200);
    memory.write(0x200, &1u16.to_le_bytes()).unwrap();
    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.xmm[0] = [sentinel; 16];
        x86.mxcsr = 0x1F80 | (1 << 6);
    }
    ctx.write_vreg(k1, 1);
    let exit = execute_lifted_x86(&[0x62, 0xF6, 0x7D, 0x19, 0x13, 0x00], &mut ctx, &mut memory);
    assert!(matches!(exit, BlockResult::Exit(ExitReason::Halt)));
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        assert_eq!(SmirInterpreter::get_lane(&x86.xmm[0], 0, 32), 0x3380_0000);
        assert_eq!(x86.mxcsr & (1 << 1), 1 << 1);
        assert!(x86.xmm[0][2..].iter().all(|word| *word == 0));
    }

    // VCVTPS2PHX uses embedded round-up and never flushes FP16 outputs.
    let midpoint = 1.0f32 + 2.0f32.powi(-11);
    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.xmm[0] = [sentinel; 16];
        for lane in 0..16 {
            SmirInterpreter::set_lane(
                &mut x86.xmm[1],
                lane,
                32,
                u64::from(if lane == 0 {
                    midpoint.to_bits()
                } else if lane == 1 {
                    2.0f32.powi(-24).to_bits()
                } else {
                    1.0f32.to_bits()
                }),
            );
        }
        x86.mxcsr = ((0x1F80 & !(3 << 13)) | (1 << 13)) | (1 << 15);
    }
    ctx.write_vreg(k1, 0xFFFF);
    let mxcsr_before = match &ctx.arch_regs {
        ArchRegState::X86_64(x86) => x86.mxcsr,
        _ => unreachable!(),
    };
    let exit = execute_lifted_x86(&[0x62, 0xF5, 0x7D, 0x59, 0x1D, 0xC1], &mut ctx, &mut memory);
    assert!(matches!(exit, BlockResult::Exit(ExitReason::Halt)));
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        assert_eq!(SmirInterpreter::get_lane(&x86.xmm[0], 0, 16), 0x3C01);
        assert_eq!(SmirInterpreter::get_lane(&x86.xmm[0], 1, 16), 0x0001);
        assert!(x86.xmm[0][4..].iter().all(|word| *word == 0));
        assert_eq!(x86.mxcsr, mxcsr_before, "ER must suppress status updates");
    }

    // Direct FP64->FP16 conversion must avoid an FP32 double-rounding step.
    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.xmm[0] = [0; 16];
        x86.xmm[1][0] = (1.0f64 + 2.0f64.powi(-11) + 2.0f64.powi(-30)).to_bits();
        x86.mxcsr = 0x1F80;
    }
    ctx.write_vreg(k1, 1);
    let exit = execute_lifted_x86(&[0x62, 0xF5, 0xFD, 0x19, 0x5A, 0xC1], &mut ctx, &mut memory);
    assert!(matches!(exit, BlockResult::Exit(ExitReason::Halt)));
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        assert_eq!(SmirInterpreter::get_lane(&x86.xmm[0], 0, 16), 0x3C01);
    }

    // SAE suppresses an FP16 signaling-NaN invalid exception and status.
    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.xmm[0] = [sentinel; 16];
        x86.xmm[1][0] = 0x7D00;
        x86.mxcsr = 0x1F80 & !(1 << 7);
    }
    ctx.write_vreg(k1, 1);
    let mxcsr_before = match &ctx.arch_regs {
        ArchRegState::X86_64(x86) => x86.mxcsr,
        _ => unreachable!(),
    };
    let exit = execute_lifted_x86(&[0x62, 0xF5, 0x7C, 0x19, 0x5A, 0xC1], &mut ctx, &mut memory);
    assert!(matches!(exit, BlockResult::Exit(ExitReason::Halt)));
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        let result = x86.xmm[0][0];
        assert_eq!(result & 0x7FF0_0000_0000_0000, 0x7FF0_0000_0000_0000);
        assert_ne!(result & 0x0008_0000_0000_0000, 0);
        assert_eq!(x86.mxcsr, mxcsr_before);
    }

    ctx.flags.materialize_all();
    assert_eq!(ctx.flags.materialized.to_rflags(), 0xCD7);
}
#[test]
fn lifted_packed_fp16_precision_masks_suppress_faults_and_traps_atomically() {
    let rax = VReg::Arch(ArchReg::X86(X86Reg::Rax));
    let k1 = VReg::Arch(ArchReg::X86(X86Reg::K(1)));
    let original = [0x0123_4567_89AB_CDEFu64; 16];
    let mut ctx = SmirContext::new_x86_64();
    let mut memory = FlatMemory::new(0x202);
    ctx.write_vreg(rax, 0x200);
    ctx.flags.materialized = MaterializedFlags::from_rflags(0xCD7);
    ctx.flags.lazy = None;
    memory.write(0x200, &0x3C00u16.to_le_bytes()).unwrap();

    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.xmm[0] = original;
    }
    ctx.write_vreg(k1, 1);
    let exit = execute_lifted_x86(&[0x62, 0xF5, 0x7C, 0x09, 0x5A, 0x00], &mut ctx, &mut memory);
    assert!(matches!(exit, BlockResult::Exit(ExitReason::Halt)));
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        assert_eq!(x86.xmm[0][0], 1.0f64.to_bits());
        assert_eq!(x86.xmm[0][1], original[1]);
    }

    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.xmm[0] = original;
    }
    ctx.write_vreg(k1, 0b11);
    let exit = execute_lifted_x86(&[0x62, 0xF5, 0x7C, 0x09, 0x5A, 0x00], &mut ctx, &mut memory);
    assert!(matches!(
        exit,
        BlockResult::Exit(ExitReason::MemoryFault { write: false, .. })
    ));
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        assert_eq!(x86.xmm[0], original);
    }

    // A zero mask suppresses an out-of-range broadcast load.
    ctx.write_vreg(rax, 0x2000);
    ctx.write_vreg(k1, 0);
    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.xmm[0] = original;
    }
    let exit = execute_lifted_x86(&[0x62, 0xF6, 0x7D, 0x99, 0x13, 0x00], &mut ctx, &mut memory);
    assert!(matches!(exit, BlockResult::Exit(ExitReason::Halt)));
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        assert!(x86.xmm[0].iter().all(|word| *word == 0));
    }

    // Unmasked overflow records sticky status, traps, and preserves DEST.
    ctx.write_vreg(k1, 1);
    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.xmm[0] = original;
        x86.xmm[1][0] = u64::from(f32::MAX.to_bits());
        x86.mxcsr = 0x1F80 & !(1 << 10);
    }
    let exit = execute_lifted_x86(&[0x62, 0xF5, 0x7D, 0x09, 0x1D, 0xC1], &mut ctx, &mut memory);
    assert!(matches!(
        exit,
        BlockResult::Exit(ExitReason::SimdFloatingPoint { .. })
    ));
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        assert_eq!(x86.mxcsr & (1 << 3), 1 << 3);
        assert_eq!(x86.xmm[0], original);
    }

    ctx.flags.materialize_all();
    assert_eq!(ctx.flags.materialized.to_rflags(), 0xCD7);
}
#[test]
fn lifted_evex_packed_fp_convert_suppresses_masked_memory_faults_per_lane() {
    let rax = VReg::Arch(ArchReg::X86(X86Reg::Rax));
    let k3 = VReg::Arch(ArchReg::X86(X86Reg::K(3)));
    let original = [0x0123_4567_89AB_CDEFu64; 16];

    let mut ctx = SmirContext::new_x86_64();
    let mut memory = FlatMemory::new(0x204);
    ctx.write_vreg(rax, 0x200);
    ctx.write_vreg(k3, 0);
    ctx.flags.materialized = MaterializedFlags::from_rflags(0xCD7);
    ctx.flags.lazy = None;
    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.xmm[0] = original;
    }
    let exit = execute_lifted_x86(&[0x62, 0xF1, 0x7C, 0x4B, 0x5A, 0x00], &mut ctx, &mut memory); // VCVTPS2PD zmm0{k3},[rax]
    assert!(matches!(exit, BlockResult::Exit(ExitReason::Halt)));
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        assert_eq!(&x86.xmm[0][..8], &original[..8]);
        assert!(x86.xmm[0][8..].iter().all(|word| *word == 0));
    }

    memory
        .write(0x200, &1.5f32.to_bits().to_le_bytes())
        .unwrap();
    ctx.write_vreg(k3, 1);
    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.xmm[0] = original;
    }
    let exit = execute_lifted_x86(&[0x62, 0xF1, 0x7C, 0x4B, 0x5A, 0x00], &mut ctx, &mut memory);
    assert!(matches!(exit, BlockResult::Exit(ExitReason::Halt)));
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        assert_eq!(x86.xmm[0][0], 1.5f64.to_bits());
        assert_eq!(&x86.xmm[0][1..8], &original[1..8]);
    }

    ctx.write_vreg(k3, 0b11);
    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.xmm[0] = original;
    }
    let exit = execute_lifted_x86(&[0x62, 0xF1, 0x7C, 0x4B, 0x5A, 0x00], &mut ctx, &mut memory);
    assert!(matches!(
        exit,
        BlockResult::Exit(ExitReason::MemoryFault { write: false, .. })
    ));
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        assert_eq!(x86.xmm[0], original, "fault committed destination");
    }

    ctx.write_vreg(rax, 0x2000);
    ctx.write_vreg(k3, 0);
    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.xmm[0] = original;
    }
    let exit = execute_lifted_x86(&[0x62, 0xF1, 0x7C, 0xDB, 0x5A, 0x00], &mut ctx, &mut memory); // VCVTPS2PD zmm0{k3}{z},dword [rax]{1to8}
    assert!(matches!(exit, BlockResult::Exit(ExitReason::Halt)));
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        assert!(x86.xmm[0].iter().all(|word| *word == 0));
    }

    ctx.flags.materialize_all();
    assert_eq!(ctx.flags.materialized.to_rflags(), 0xCD7);
}
