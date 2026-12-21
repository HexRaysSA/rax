use super::*;

#[test]
fn x86_exp2_semantics_cover_error_bound_exact_specials_denormals_and_overflow() {
    let one32 = u64::from(1.0f32.to_bits());
    let one64 = 1.0f64.to_bits();
    for (bits, format, expected) in [
        (0u64, X86_SIMD_F32, one32),
        (0x8000_0000, X86_SIMD_F32, one32),
        (1, X86_SIMD_F32, one32),
        (0x8000_0001, X86_SIMD_F32, one32),
        (0, X86_SIMD_F64, one64),
        (0x8000_0000_0000_0000, X86_SIMD_F64, one64),
        (1, X86_SIMD_F64, one64),
        (0x8000_0000_0000_0001, X86_SIMD_F64, one64),
    ] {
        assert_eq!(
            SmirInterpreter::x86_simd_exp2(bits, format),
            X86SimdFpResult {
                bits: expected,
                status: 0
            }
        );
    }

    for (input, expected) in [
        (-126.0f32, 0x0080_0000u64),
        (-1.0, u64::from(0.5f32.to_bits())),
        (0.0, one32),
        (1.0, u64::from(2.0f32.to_bits())),
        (127.0, 0x7F00_0000),
    ] {
        let result = SmirInterpreter::x86_simd_exp2(u64::from(input.to_bits()), X86_SIMD_F32);
        assert_eq!(result.bits, expected, "FP32 integral {input}");
        assert_eq!(result.status, 0);
    }
    assert_eq!(
        SmirInterpreter::x86_simd_exp2(u64::from((-127.0f32).to_bits()), X86_SIMD_F32,),
        X86SimdFpResult { bits: 0, status: 0 },
        "exact subnormal result is architecturally flushed",
    );
    assert_eq!(
        SmirInterpreter::x86_simd_exp2(u64::from(128.0f32.to_bits()), X86_SIMD_F32,),
        X86SimdFpResult {
            bits: 0x7F80_0000,
            status: 1 << 3,
        }
    );

    for input in [-100.25f32, -1.5, -0.125, 0.1, 17.75, 127.25] {
        let result = SmirInterpreter::x86_simd_exp2(u64::from(input.to_bits()), X86_SIMD_F32);
        if result.status == 0 && result.bits != 0 {
            let actual = f64::from(f32::from_bits(result.bits as u32));
            let reference = f64::from(input).exp2();
            let relative_error = ((actual - reference) / reference).abs();
            assert!(
                relative_error < 2.0f64.powi(-23),
                "FP32 {input}: relative error {relative_error:e}"
            );
        }
    }
    for input in [-1000.25f64, -1.5, -0.125, 0.1, 17.75, 1000.25] {
        let result = SmirInterpreter::x86_simd_exp2(input.to_bits(), X86_SIMD_F64);
        if result.status == 0 && result.bits != 0 {
            let actual = f64::from_bits(result.bits);
            let reference = input.exp2();
            let relative_error = ((actual - reference) / reference).abs();
            assert!(
                relative_error < 2.0f64.powi(-23),
                "FP64 {input}: relative error {relative_error:e}"
            );
        }
    }

    for (input, expected) in [
        (f32::INFINITY.to_bits(), 0x7F80_0000u64),
        (f32::NEG_INFINITY.to_bits(), 0),
    ] {
        assert_eq!(
            SmirInterpreter::x86_simd_exp2(u64::from(input), X86_SIMD_F32),
            X86SimdFpResult {
                bits: expected,
                status: 0,
            }
        );
    }
    let qnan = SmirInterpreter::x86_simd_exp2(0xFFC1_2345, X86_SIMD_F32);
    assert_eq!(qnan.bits, 0xFFC1_2345);
    assert_eq!(qnan.status, 0);
    let snan = SmirInterpreter::x86_simd_exp2(0xFF81_2345, X86_SIMD_F32);
    assert_eq!(snan.bits, 0xFFC1_2345);
    assert_eq!(snan.status, 1);
}
#[test]
fn x86_exp2_matches_intel_reference_polynomial_and_segment_error_bound() {
    for (input, expected) in [
        (-100.25f32, 0x0D57_44FDu64),
        (-1.5, 0x3EB5_04F3),
        (-0.125, 0x3F6A_C0C7),
        (0.1, 0x3F89_2FDF),
        (17.75, 0x4857_44FD),
        (127.25, 0x7F18_37F0),
    ] {
        assert_eq!(
            SmirInterpreter::x86_simd_exp2(u64::from(input.to_bits()), X86_SIMD_F32),
            X86SimdFpResult {
                bits: expected,
                status: 0,
            },
            "Intel EXP2S reference vector {input}",
        );
    }
    for (input, expected) in [
        (-1000.25f64, 0x016A_E89F_A000_0000u64),
        (-1.5, 0x3FD6_A09E_6000_0000),
        (-0.125, 0x3FED_5818_E000_0000),
        (0.1, 0x3FF1_25FB_E000_0000),
        (17.75, 0x410A_E89F_A000_0000),
        (1000.25, 0x7E73_06FE_0000_0000),
    ] {
        assert_eq!(
            SmirInterpreter::x86_simd_exp2(input.to_bits(), X86_SIMD_F64),
            X86SimdFpResult {
                bits: expected,
                status: 0,
            },
            "Intel EXP2D reference vector {input}",
        );
    }

    // Exercise both sides and the interior of every one of the 64 table
    // segments at representative output scales, including the finite
    // boundaries. The exact ISA requirement is relative error < 2^-23.
    let limit = 2.0f64.powi(-23);
    for scale in [-126, -100, -1, 0, 17, 126] {
        for segment in 0..64 {
            for offset in [1, 0x1F_FFFF, 0x20_0000, 0x3F_FFFF] {
                let fraction = ((segment << 22) + offset) as f64 / 268_435_456.0;
                let input = scale as f64 + fraction;
                let input32 = input as f32;
                let result =
                    SmirInterpreter::x86_simd_exp2(u64::from(input32.to_bits()), X86_SIMD_F32);
                let actual = f64::from(f32::from_bits(result.bits as u32));
                let reference = f64::from(input32).exp2();
                let relative_error = ((actual - reference) / reference).abs();
                assert!(
                    relative_error < limit,
                    "EXP2S {input32}: relative error {relative_error:e}",
                );
            }
        }
    }
    for scale in [-1022, -1000, -1, 0, 17, 1000, 1022] {
        for segment in 0..64 {
            for offset in [1, 0x1F_FFFF, 0x20_0000, 0x3F_FFFF] {
                let fraction = ((segment << 22) + offset) as f64 / 268_435_456.0;
                let input = scale as f64 + fraction;
                let result = SmirInterpreter::x86_simd_exp2(input.to_bits(), X86_SIMD_F64);
                let actual = f64::from_bits(result.bits);
                let reference = input.exp2();
                let relative_error = ((actual - reference) / reference).abs();
                assert!(
                    relative_error < limit,
                    "EXP2D {input}: relative error {relative_error:e}",
                );
            }
        }
    }
}
#[test]
fn x86_recip14_matches_intel_reference_all_segments_mxcsr_and_special_values() {
    // FNV-1a accumulation over outputs generated by Intel's RECIP14.c
    // RCP14S/RCP14D implementation. The corpus covers every polynomial
    // segment, both signs, four exponent scales, and four segment offsets.
    const FNV_OFFSET: u64 = 0xCBF2_9CE4_8422_2325;
    const FNV_PRIME: u64 = 0x0000_0100_0000_01B3;
    let mut hash32 = FNV_OFFSET;
    let mut count32 = 0usize;
    for sign in [0u32, 1] {
        for exponent in [1u32, 127, 253, 254] {
            for segment in 0u32..64 {
                for tail in [0u32, 1, 0xFFFF, 0x1_FFFF] {
                    let bits = (sign << 31) | (exponent << 23) | (segment << 17) | tail;
                    let result =
                        SmirInterpreter::x86_simd_recip14(u64::from(bits), X86_SIMD_F32, 0);
                    hash32 = (hash32 ^ result.bits).wrapping_mul(FNV_PRIME);
                    assert_eq!(result.status, 0);
                    count32 += 1;
                }
            }
        }
    }
    assert_eq!(count32, 2_048);
    assert_eq!(hash32, 0x3458_3FF8_E41E_DD25);

    let mut hash64 = FNV_OFFSET;
    let mut count64 = 0usize;
    for sign in [0u64, 1] {
        for exponent in [1u64, 1023, 2045, 2046] {
            for segment in 0u64..64 {
                for tail in [0u64, 1, (1 << 45) - 1, (1 << 46) - 1] {
                    let bits = (sign << 63) | (exponent << 52) | (segment << 46) | tail;
                    let result = SmirInterpreter::x86_simd_recip14(bits, X86_SIMD_F64, 0);
                    hash64 = (hash64 ^ result.bits).wrapping_mul(FNV_PRIME);
                    assert_eq!(result.status, 0);
                    count64 += 1;
                }
            }
        }
    }
    assert_eq!(count64, 2_048);
    assert_eq!(hash64, 0xD3E9_7608_DF2E_C325);

    for (bits, format, mxcsr, expected) in [
        (0, X86_SIMD_F32, 0, 0x7F80_0000),
        (0x8000_0000, X86_SIMD_F32, 0, 0xFF80_0000),
        (0x7F80_0000, X86_SIMD_F32, 0, 0),
        (0xFF80_0000, X86_SIMD_F32, 0, 0x8000_0000),
        (0x7FC1_2345, X86_SIMD_F32, 0, 0x7FC1_2345),
        (0x7F81_2345, X86_SIMD_F32, 0, 0x7FC1_2345),
        (0x0020_0000, X86_SIMD_F32, 0, 0x7F80_0000),
        (0x0020_0001, X86_SIMD_F32, 0, 0x7F7F_FE00),
        (0x0020_0001, X86_SIMD_F32, 1 << 6, 0x7F80_0000),
        (0x0040_0000, X86_SIMD_F32, 0, 0x7F00_0000),
        (0x7E80_0001, X86_SIMD_F32, 0, 0x007F_FF00),
        (0x7E80_0001, X86_SIMD_F32, 1 << 15, 0),
        (0x7F00_0001, X86_SIMD_F32, 0, 0x003F_FF80),
        (0, X86_SIMD_F64, 0, 0x7FF0_0000_0000_0000),
        (
            0x8000_0000_0000_0000,
            X86_SIMD_F64,
            0,
            0xFFF0_0000_0000_0000,
        ),
        (0x7FF0_0000_0000_0000, X86_SIMD_F64, 0, 0),
        (
            0xFFF0_0000_0000_0000,
            X86_SIMD_F64,
            0,
            0x8000_0000_0000_0000,
        ),
        (
            0x7FF8_1234_5678_9ABC,
            X86_SIMD_F64,
            0,
            0x7FF8_1234_5678_9ABC,
        ),
        (
            0x7FF0_1234_5678_9ABC,
            X86_SIMD_F64,
            0,
            0x7FF8_1234_5678_9ABC,
        ),
        (
            0x0004_0000_0000_0000,
            X86_SIMD_F64,
            0,
            0x7FF0_0000_0000_0000,
        ),
        (
            0x0004_0000_0000_0001,
            X86_SIMD_F64,
            0,
            0x7FEF_FFC0_0000_0000,
        ),
        (
            0x0004_0000_0000_0001,
            X86_SIMD_F64,
            1 << 6,
            0x7FF0_0000_0000_0000,
        ),
        (
            0x7FD0_0000_0000_0001,
            X86_SIMD_F64,
            0,
            0x000F_FFE0_0000_0000,
        ),
        (0x7FD0_0000_0000_0001, X86_SIMD_F64, 1 << 15, 0),
    ] {
        assert_eq!(
            SmirInterpreter::x86_simd_recip14(bits, format, mxcsr),
            X86SimdFpResult {
                bits: expected,
                status: 0,
            }
        );
    }

    let limit = 2.0f64.powi(-14);
    for exponent in [1u64, 256, 1023, 1792, 2046] {
        for segment in 0u64..64 {
            for tail in [1u64, (1 << 45) - 1, (1 << 46) - 1] {
                let bits = (exponent << 52) | (segment << 46) | tail;
                let input = f64::from_bits(bits);
                let actual =
                    f64::from_bits(SmirInterpreter::x86_simd_recip14(bits, X86_SIMD_F64, 0).bits);
                let reference = input.recip();
                let relative_error = ((actual - reference) / reference).abs();
                assert!(
                    relative_error < limit,
                    "VRCP14D {input:e}: relative error {relative_error:e}"
                );
            }
        }
    }
}
#[test]
fn x86_recip28_matches_intel_reference_all_segments_and_special_values() {
    // FNV-1a-style accumulation over outputs and status flags generated by
    // Intel's RECIP28EXP2.c RCP28S/RCP28D implementation. The corpus
    // exercises all 256 polynomial segments, both signs, four in-segment
    // positions, and minimum/central/maximum normal exponent fields.
    const FNV_OFFSET: u64 = 0xCBF2_9CE4_8422_2325;
    const FNV_PRIME: u64 = 0x0000_0100_0000_01B3;
    let mut hash32 = FNV_OFFSET;
    let mut count32 = 0usize;
    for sign in [0u32, 1] {
        for exponent in [1u32, 127, 254] {
            for segment in 0u32..256 {
                for tail in [0u32, 1, 0x3FFF, 0x7FFF] {
                    let fraction = (segment << 15) | tail;
                    if fraction == 0 {
                        continue;
                    }
                    let bits = (sign << 31) | (exponent << 23) | fraction;
                    let result = SmirInterpreter::x86_simd_recip28(u64::from(bits), X86_SIMD_F32);
                    hash32 = (hash32 ^ result.bits).wrapping_mul(FNV_PRIME);
                    hash32 = (hash32 ^ u64::from(result.status)).wrapping_mul(FNV_PRIME);
                    count32 += 1;
                }
            }
        }
    }
    assert_eq!(count32, 6_138);
    assert_eq!(hash32, 0x033E_3A71_C458_F825);

    let mut hash64 = FNV_OFFSET;
    let mut count64 = 0usize;
    for sign in [0u64, 1] {
        for exponent in [1u64, 1023, 2046] {
            for segment in 0u64..256 {
                for tail in [0u64, 1, 0x1F_FFFF, 0x3F_FFFF] {
                    let fraction = (segment << 44) | (tail << 22) | (tail & 0x3F_FFFF);
                    if fraction == 0 {
                        continue;
                    }
                    let bits = (sign << 63) | (exponent << 52) | fraction;
                    let result = SmirInterpreter::x86_simd_recip28(bits, X86_SIMD_F64);
                    hash64 = (hash64 ^ result.bits).wrapping_mul(FNV_PRIME);
                    hash64 = (hash64 ^ u64::from(result.status)).wrapping_mul(FNV_PRIME);
                    count64 += 1;
                }
            }
        }
    }
    assert_eq!(count64, 6_138);
    assert_eq!(hash64, 0xC358_27E9_E21A_2AD5);

    for (bits, format, expected, status) in [
        (0, X86_SIMD_F32, 0x7F80_0000, 1 << 2),
        (0x8000_0000, X86_SIMD_F32, 0xFF80_0000, 1 << 2),
        (1, X86_SIMD_F32, 0x7F80_0000, 1 << 2),
        (0x8000_0001, X86_SIMD_F32, 0xFF80_0000, 1 << 2),
        (0x7F80_0000, X86_SIMD_F32, 0, 0),
        (0xFF80_0000, X86_SIMD_F32, 0x8000_0000, 0),
        (0, X86_SIMD_F64, 0x7FF0_0000_0000_0000, 1 << 2),
        (
            0x8000_0000_0000_0000,
            X86_SIMD_F64,
            0xFFF0_0000_0000_0000,
            1 << 2,
        ),
        (1, X86_SIMD_F64, 0x7FF0_0000_0000_0000, 1 << 2),
        (
            0x8000_0000_0000_0001,
            X86_SIMD_F64,
            0xFFF0_0000_0000_0000,
            1 << 2,
        ),
        (0x7FF0_0000_0000_0000, X86_SIMD_F64, 0, 0),
        (
            0xFFF0_0000_0000_0000,
            X86_SIMD_F64,
            0x8000_0000_0000_0000,
            0,
        ),
    ] {
        assert_eq!(
            SmirInterpreter::x86_simd_recip28(bits, format),
            X86SimdFpResult {
                bits: expected,
                status,
            }
        );
    }

    for (input, expected) in [(0.5f64, 2.0f64), (1.0, 1.0), (2.0, 0.5), (-4.0, -0.25)] {
        assert_eq!(
            SmirInterpreter::x86_simd_recip28(input.to_bits(), X86_SIMD_F64),
            X86SimdFpResult {
                bits: expected.to_bits(),
                status: 0,
            }
        );
    }

    let qnan = SmirInterpreter::x86_simd_recip28(0xFFC1_2345, X86_SIMD_F32);
    assert_eq!(
        qnan,
        X86SimdFpResult {
            bits: 0xFFC1_2345,
            status: 0
        }
    );
    let snan = SmirInterpreter::x86_simd_recip28(0xFF81_2345, X86_SIMD_F32);
    assert_eq!(
        snan,
        X86SimdFpResult {
            bits: 0xFFC1_2345,
            status: 1
        }
    );

    let limit = 2.0f64.powi(-28);
    for exponent in [1u64, 256, 1023, 1792, 2046] {
        for segment in 0u64..256 {
            for tail in [1u64, 0x1F_FFFF, 0x3F_FFFF] {
                let bits = (exponent << 52) | (segment << 44) | (tail << 22);
                let input = f64::from_bits(bits);
                let result = SmirInterpreter::x86_simd_recip28(bits, X86_SIMD_F64);
                if result.bits == 0 || result.bits == 0x7FF0_0000_0000_0000 {
                    continue;
                }
                let actual = f64::from_bits(result.bits);
                let reference = input.recip();
                let relative_error = ((actual - reference) / reference).abs();
                assert!(
                    relative_error < limit,
                    "VRCP28D {input:e}: relative error {relative_error:e}"
                );
            }
        }
    }
}
#[test]
fn lifted_x86_recip14_preserves_widths_scalar_merge_masks_mxcsr_and_fault_suppression() {
    let mut ctx = SmirContext::new_x86_64();
    let mut memory = FlatMemory::new(0x100);
    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.xmm[1] = [0xAAAA_AAAA_DEAD_BEEF; 16];
        x86.xmm[2] = [
            0x0123_4567_89AB_CDEF,
            0x0FED_CBA9_8765_4321,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
        ];
        x86.xmm[3][0] = u64::from(3.0f32.to_bits());
    }
    assert!(matches!(
        execute_lifted_x86(&[0x62, 0xF2, 0x6D, 0x08, 0x4D, 0xCB], &mut ctx, &mut memory,),
        BlockResult::Exit(ExitReason::Halt)
    ));
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        assert_eq!(x86.xmm[1][0], 0x0123_4567_3EAA_AA80);
        assert_eq!(x86.xmm[1][1], 0x0FED_CBA9_8765_4321);
        assert!(x86.xmm[1][2..].iter().all(|word| *word == 0));
    }

    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.xmm[1][0] = 0xAAAA_AAAA_DEAD_BEEF;
        x86.k[1] = 0;
    }
    execute_lifted_x86(&[0x62, 0xF2, 0x6D, 0x09, 0x4D, 0xCB], &mut ctx, &mut memory);
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        assert_eq!(x86.xmm[1][0], 0x0123_4567_DEAD_BEEF);
    }

    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.xmm[1][0] = 0xAAAA_AAAA_DEAD_BEEF;
    }
    execute_lifted_x86(&[0x62, 0xF2, 0x6D, 0x89, 0x4D, 0xCB], &mut ctx, &mut memory);
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        assert_eq!(x86.xmm[1][0], 0x0123_4567_0000_0000);
    }

    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.xmm[3][0] = 0x0020_0001;
        x86.mxcsr = 0;
    }
    execute_lifted_x86(&[0x62, 0xF2, 0x6D, 0x08, 0x4D, 0xCB], &mut ctx, &mut memory);
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        assert_eq!(x86.xmm[1][0] as u32, 0x7F7F_FE00);
    }
    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.mxcsr = 1 << 6;
    }
    execute_lifted_x86(&[0x62, 0xF2, 0x6D, 0x08, 0x4D, 0xCB], &mut ctx, &mut memory);
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        assert_eq!(x86.xmm[1][0] as u32, 0x7F80_0000);
    }

    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.xmm[3][0] = 0x7E80_0001;
        x86.mxcsr = 0;
    }
    execute_lifted_x86(&[0x62, 0xF2, 0x6D, 0x08, 0x4D, 0xCB], &mut ctx, &mut memory);
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        assert_eq!(x86.xmm[1][0] as u32, 0x007F_FF00);
    }
    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.mxcsr = 1 << 15;
    }
    execute_lifted_x86(&[0x62, 0xF2, 0x6D, 0x08, 0x4D, 0xCB], &mut ctx, &mut memory);
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        assert_eq!(x86.xmm[1][0] as u32, 0);
    }

    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.xmm[1] = [0xDEAD_BEEF_CAFE_BABE; 16];
        x86.xmm[3][0] = (u64::from(4.0f32.to_bits()) << 32) | u64::from(2.0f32.to_bits());
        x86.xmm[3][1] = (u64::from(16.0f32.to_bits()) << 32) | u64::from(8.0f32.to_bits());
        x86.mxcsr = 0;
    }
    execute_lifted_x86(&[0x62, 0xF2, 0x7D, 0x08, 0x4C, 0xCB], &mut ctx, &mut memory);
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        assert_eq!(x86.xmm[1][0], 0x3E80_0000_3F00_0000);
        assert_eq!(x86.xmm[1][1], 0x3D80_0000_3E00_0000);
        assert!(x86.xmm[1][2..].iter().all(|word| *word == 0));
    }

    let rax = VReg::Arch(ArchReg::X86(X86Reg::Rax));
    let k1 = VReg::Arch(ArchReg::X86(X86Reg::K(1)));
    ctx.write_vreg(rax, 0x100);
    ctx.write_vreg(k1, 0);
    assert!(matches!(
        execute_lifted_x86(&[0x62, 0xF2, 0x6D, 0x09, 0x4D, 0x08], &mut ctx, &mut memory,),
        BlockResult::Exit(ExitReason::Halt)
    ));
    ctx.write_vreg(k1, 1);
    assert!(matches!(
        execute_lifted_x86(&[0x62, 0xF2, 0x6D, 0x09, 0x4D, 0x08], &mut ctx, &mut memory,),
        BlockResult::Exit(ExitReason::MemoryFault { write: false, .. })
    ));
}
#[test]
fn lifted_x86_recip28_preserves_scalar_merge_masks_sae_and_fault_atomicity() {
    let mut ctx = SmirContext::new_x86_64();
    let mut memory = FlatMemory::new(0x100);
    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.xmm[1] = [0xAAAA_AAAA_DEAD_BEEF; 16];
        x86.xmm[2] = [
            0x0123_4567_89AB_CDEF,
            0x0FED_CBA9_8765_4321,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
        ];
        x86.xmm[3][0] = u64::from(2.0f32.to_bits());
    }
    assert!(matches!(
        execute_lifted_x86(&[0x62, 0xF2, 0x6D, 0x08, 0xCB, 0xCB], &mut ctx, &mut memory,),
        BlockResult::Exit(ExitReason::Halt)
    ));
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        assert_eq!(x86.xmm[1][0], 0x0123_4567_3F00_0000);
        assert_eq!(x86.xmm[1][1], 0x0FED_CBA9_8765_4321);
        assert!(x86.xmm[1][2..].iter().all(|word| *word == 0));
    }

    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.xmm[1][0] = 0xAAAA_AAAA_DEAD_BEEF;
        x86.k[1] = 0;
    }
    execute_lifted_x86(&[0x62, 0xF2, 0x6D, 0x09, 0xCB, 0xCB], &mut ctx, &mut memory);
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        assert_eq!(x86.xmm[1][0], 0x0123_4567_DEAD_BEEF);
    }

    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.xmm[1][0] = 0xAAAA_AAAA_DEAD_BEEF;
    }
    execute_lifted_x86(&[0x62, 0xF2, 0x6D, 0x89, 0xCB, 0xCB], &mut ctx, &mut memory);
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        assert_eq!(x86.xmm[1][0], 0x0123_4567_0000_0000);
    }

    let sentinel = [0xDEAD_BEEF_CAFE_BABEu64; 16];
    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.xmm[1] = sentinel;
        x86.xmm[3][0] = 0x7F80_1234;
        x86.k[1] = 1;
        x86.mxcsr = 0;
    }
    assert!(matches!(
        execute_lifted_x86(&[0x62, 0xF2, 0x6D, 0x09, 0xCB, 0xCB], &mut ctx, &mut memory,),
        BlockResult::Exit(ExitReason::SimdFloatingPoint { .. })
    ));
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        assert_eq!(x86.xmm[1], sentinel);
        assert_ne!(x86.mxcsr & 1, 0);
    }

    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.xmm[1] = sentinel;
        x86.mxcsr = 0;
    }
    assert!(matches!(
        execute_lifted_x86(&[0x62, 0xF2, 0x6D, 0x19, 0xCB, 0xCB], &mut ctx, &mut memory,),
        BlockResult::Exit(ExitReason::Halt)
    ));
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        assert_eq!(x86.xmm[1][0], 0x0123_4567_7FC0_1234);
        assert_eq!(x86.mxcsr & 0x3F, 0);
    }

    let rax = VReg::Arch(ArchReg::X86(X86Reg::Rax));
    let k1 = VReg::Arch(ArchReg::X86(X86Reg::K(1)));
    ctx.write_vreg(rax, 0x100);
    ctx.write_vreg(k1, 0);
    assert!(matches!(
        execute_lifted_x86(&[0x62, 0xF2, 0x6D, 0x09, 0xCB, 0x08], &mut ctx, &mut memory,),
        BlockResult::Exit(ExitReason::Halt)
    ));
    ctx.write_vreg(k1, 1);
    assert!(matches!(
        execute_lifted_x86(&[0x62, 0xF2, 0x6D, 0x09, 0xCB, 0x08], &mut ctx, &mut memory,),
        BlockResult::Exit(ExitReason::MemoryFault { write: false, .. })
    ));
}
#[test]
fn lifted_x86_exp2_preserves_masks_fault_suppression_sae_and_exception_atomicity() {
    let mut ctx = SmirContext::new_x86_64();
    let mut memory = FlatMemory::new(0x100);
    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.xmm[1] = [0xAAAA_AAAA_DEAD_BEEF; 16];
        x86.xmm[3][0] = (u64::from(2.0f32.to_bits()) << 32) | u64::from(1.0f32.to_bits());
        x86.k[1] = 1;
    }
    assert!(matches!(
        execute_lifted_x86(&[0x62, 0xF2, 0x7D, 0x49, 0xC8, 0xCB], &mut ctx, &mut memory,),
        BlockResult::Exit(ExitReason::Halt)
    ));
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        assert_eq!(x86.xmm[1][0], 0xAAAA_AAAA_4000_0000);
        assert!(
            x86.xmm[1][1..8]
                .iter()
                .all(|word| *word == 0xAAAA_AAAA_DEAD_BEEF)
        );
    }

    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.xmm[1] = [u64::MAX; 16];
        x86.k[1] = 0;
    }
    execute_lifted_x86(&[0x62, 0xF2, 0x7D, 0xC9, 0xC8, 0xCB], &mut ctx, &mut memory);
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        assert!(x86.xmm[1][..8].iter().all(|word| *word == 0));
    }

    let sentinel = [0xDEAD_BEEF_CAFE_BABEu64; 16];
    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.xmm[1] = sentinel;
        x86.xmm[3][0] = 0x7F80_1234;
        x86.k[1] = 1;
        x86.mxcsr = 0;
    }
    assert!(matches!(
        execute_lifted_x86(&[0x62, 0xF2, 0x7D, 0x49, 0xC8, 0xCB], &mut ctx, &mut memory,),
        BlockResult::Exit(ExitReason::SimdFloatingPoint { .. })
    ));
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        assert_eq!(x86.xmm[1], sentinel);
        assert_ne!(x86.mxcsr & 1, 0);
    }

    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.xmm[1] = sentinel;
        x86.mxcsr = 0;
    }
    assert!(matches!(
        execute_lifted_x86(&[0x62, 0xF2, 0x7D, 0x19, 0xC8, 0xCB], &mut ctx, &mut memory,),
        BlockResult::Exit(ExitReason::Halt)
    ));
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        assert_eq!(x86.xmm[1][0] & 0xFFFF_FFFF, 0x7FC0_1234);
        assert_eq!(x86.mxcsr & 0x3F, 0);
    }

    let rax = VReg::Arch(ArchReg::X86(X86Reg::Rax));
    let k1 = VReg::Arch(ArchReg::X86(X86Reg::K(1)));
    ctx.write_vreg(rax, 0x100);
    ctx.write_vreg(k1, 0);
    assert!(matches!(
        execute_lifted_x86(&[0x62, 0xF2, 0x7D, 0x49, 0xC8, 0x08], &mut ctx, &mut memory,),
        BlockResult::Exit(ExitReason::Halt)
    ));
    ctx.write_vreg(k1, 1);
    assert!(matches!(
        execute_lifted_x86(&[0x62, 0xF2, 0x7D, 0x49, 0xC8, 0x08], &mut ctx, &mut memory,),
        BlockResult::Exit(ExitReason::MemoryFault { write: false, .. })
    ));
}
#[test]
fn lifted_x86_range_preserves_scalar_merge_fault_suppression_and_exception_atomicity() {
    let mut ctx = SmirContext::new_x86_64();
    let mut memory = FlatMemory::new(0x100);
    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.xmm[1] = [0xCCCC_CCCC_4120_0000; 16];
        x86.xmm[2] = [
            0xA5A5_A5A5_C000_0000,
            0x0123_4567_89AB_CDEF,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
        ];
        x86.xmm[3][0] = u64::from(3.0f32.to_bits());
    }
    assert!(matches!(
        execute_lifted_x86(
            &[0x62, 0xF3, 0x6D, 0x08, 0x51, 0xCB, 0x05],
            &mut ctx,
            &mut memory,
        ),
        BlockResult::Exit(ExitReason::Halt)
    ));
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        assert_eq!(x86.xmm[1][0], 0xA5A5_A5A5_4040_0000);
        assert_eq!(x86.xmm[1][1], 0x0123_4567_89AB_CDEF);
        assert!(x86.xmm[1][2..].iter().all(|word| *word == 0));
    }

    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.k[1] = 0;
        x86.xmm[1][0] = 0xCCCC_CCCC_4120_0000;
    }
    execute_lifted_x86(
        &[0x62, 0xF3, 0x6D, 0x09, 0x51, 0xCB, 0x05],
        &mut ctx,
        &mut memory,
    );
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        assert_eq!(x86.xmm[1][0], 0xA5A5_A5A5_4120_0000);
    }
    execute_lifted_x86(
        &[0x62, 0xF3, 0x6D, 0x89, 0x51, 0xCB, 0x05],
        &mut ctx,
        &mut memory,
    );
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        assert_eq!(x86.xmm[1][0], 0xA5A5_A5A5_0000_0000);
    }

    let rax = VReg::Arch(ArchReg::X86(X86Reg::Rax));
    let k1 = VReg::Arch(ArchReg::X86(X86Reg::K(1)));
    ctx.write_vreg(rax, 0x100);
    ctx.write_vreg(k1, 0);
    assert!(matches!(
        execute_lifted_x86(
            &[0x62, 0xF3, 0x6D, 0x09, 0x51, 0x08, 0x05],
            &mut ctx,
            &mut memory,
        ),
        BlockResult::Exit(ExitReason::Halt)
    ));
    ctx.write_vreg(k1, 1);
    assert!(matches!(
        execute_lifted_x86(
            &[0x62, 0xF3, 0x6D, 0x09, 0x51, 0x08, 0x05],
            &mut ctx,
            &mut memory,
        ),
        BlockResult::Exit(ExitReason::MemoryFault { write: false, .. })
    ));

    let sentinel = [0xDEAD_BEEF_CAFE_BABEu64; 16];
    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.mxcsr = 0x1F00;
        x86.xmm[1] = sentinel;
        x86.xmm[2][0] = 0x7F80_1234;
        x86.xmm[3][0] = u64::from(1.0f32.to_bits());
    }
    assert!(matches!(
        execute_lifted_x86(
            &[0x62, 0xF3, 0x6D, 0x08, 0x51, 0xCB, 0x0C],
            &mut ctx,
            &mut memory,
        ),
        BlockResult::Exit(ExitReason::SimdFloatingPoint { .. })
    ));
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        assert_eq!(x86.xmm[1], sentinel);
        assert_ne!(x86.mxcsr & 1, 0);
    }

    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.mxcsr = 0x1F00;
        x86.xmm[1] = sentinel;
    }
    assert!(matches!(
        execute_lifted_x86(
            &[0x62, 0xF3, 0x6D, 0x18, 0x51, 0xCB, 0x0C],
            &mut ctx,
            &mut memory,
        ),
        BlockResult::Exit(ExitReason::Halt)
    ));
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        assert_eq!(x86.xmm[1][0] & 0xFFFF_FFFF, 0x7FC0_1234);
        assert_eq!(x86.mxcsr, 0x1F00);
    }
}
#[test]
fn x86_scale_f_exact_semantics_cover_floor_specials_daz_ftz_and_rounding() {
    let run32 = |first: f32, second: f32, mxcsr: u32| {
        SmirInterpreter::x86_simd_scale_f(
            u64::from(first.to_bits()),
            u64::from(second.to_bits()),
            X86_SIMD_F32,
            FpRoundMode::RoundNearest,
            mxcsr,
            false,
        )
    };
    assert_eq!(run32(1.5, 2.75, 0x1F80).bits, u64::from(6.0f32.to_bits()));
    assert_eq!(
        run32(1.5, -1.25, 0x1F80).bits,
        u64::from(0.375f32.to_bits())
    );

    let first_qnan = 0x7FC1_2345u64;
    let second_snan = 0x7F81_5678u64;
    let nan = SmirInterpreter::x86_simd_scale_f(
        first_qnan,
        second_snan,
        X86_SIMD_F32,
        FpRoundMode::RoundNearest,
        0x1F80,
        false,
    );
    assert_eq!(nan.bits, first_qnan);
    assert_eq!(nan.status, 1);

    let qnan_positive_infinity = SmirInterpreter::x86_simd_scale_f(
        first_qnan,
        u64::from(f32::INFINITY.to_bits()),
        X86_SIMD_F32,
        FpRoundMode::RoundNearest,
        0x1F80,
        false,
    );
    assert_eq!(
        qnan_positive_infinity.bits,
        u64::from(f32::INFINITY.to_bits())
    );
    assert_eq!(qnan_positive_infinity.status, 0);
    let qnan_negative_infinity = SmirInterpreter::x86_simd_scale_f(
        first_qnan,
        u64::from(f32::NEG_INFINITY.to_bits()),
        X86_SIMD_F32,
        FpRoundMode::RoundNearest,
        0x1F80,
        false,
    );
    assert_eq!(qnan_negative_infinity.bits, 0);
    assert_eq!(qnan_negative_infinity.status, 0);

    let denormal_then_nan = SmirInterpreter::x86_simd_scale_f(
        1,
        second_snan,
        X86_SIMD_F32,
        FpRoundMode::RoundNearest,
        0x1F80,
        false,
    );
    assert_eq!(denormal_then_nan.status, 1, "src2 NaN suppresses src1 DE");

    for (first, second, expected, status) in [
        (f32::INFINITY, f32::NEG_INFINITY, 0xFFC0_0000u64, 1u32),
        (0.0, f32::INFINITY, 0xFFC0_0000, 1),
        (
            -1.0,
            f32::INFINITY,
            u64::from(f32::NEG_INFINITY.to_bits()),
            0,
        ),
        (-1.0, f32::NEG_INFINITY, u64::from((-0.0f32).to_bits()), 0),
    ] {
        let result = run32(first, second, 0x1F80);
        assert_eq!(result.bits, expected);
        assert_eq!(result.status, status);
    }

    let denormal = SmirInterpreter::x86_simd_scale_f(
        1,
        u64::from(0.0f32.to_bits()),
        X86_SIMD_F32,
        FpRoundMode::RoundNearest,
        0x1F80,
        false,
    );
    assert_eq!(denormal.bits, 1);
    assert_eq!(denormal.status, 1 << 1);
    let daz = SmirInterpreter::x86_simd_scale_f(
        1,
        u64::from(0.0f32.to_bits()),
        X86_SIMD_F32,
        FpRoundMode::RoundNearest,
        0x1FC0,
        false,
    );
    assert_eq!(daz.bits, 0);
    assert_eq!(daz.status, 0);

    let negative_denormal_scale = 0x8000_0001u64;
    let no_daz = SmirInterpreter::x86_simd_scale_f(
        u64::from(1.0f32.to_bits()),
        negative_denormal_scale,
        X86_SIMD_F32,
        FpRoundMode::RoundNearest,
        0x1F80,
        false,
    );
    assert_eq!(no_daz.bits, u64::from(0.5f32.to_bits()));
    assert_eq!(no_daz.status, 0, "src2 denormal never raises DE");
    let with_daz = SmirInterpreter::x86_simd_scale_f(
        u64::from(1.0f32.to_bits()),
        negative_denormal_scale,
        X86_SIMD_F32,
        FpRoundMode::RoundNearest,
        0x1FC0,
        false,
    );
    assert_eq!(with_daz.bits, u64::from(1.0f32.to_bits()));

    let fp16_gradual = SmirInterpreter::x86_simd_scale_f(
        1,
        0,
        X86_SIMD_F16,
        FpRoundMode::RoundNearest,
        0x9FC0,
        false,
    );
    assert_eq!(fp16_gradual.bits, 1, "packed FP16 ignores DAZ and FTZ");
    assert_eq!(fp16_gradual.status, 1 << 1);
    let fp16_scalar_ftz = SmirInterpreter::x86_simd_scale_f(
        1,
        0,
        X86_SIMD_F16,
        FpRoundMode::RoundNearest,
        0x9FC0,
        true,
    );
    assert_eq!(fp16_scalar_ftz.bits, 0, "scalar FP16 honors FTZ");
    assert_eq!(fp16_scalar_ftz.status, (1 << 1) | (1 << 4) | (1 << 5));

    let max_f32 = 0x7F7F_FFFFu64;
    let overflow_nearest = SmirInterpreter::x86_simd_scale_f(
        max_f32,
        u64::from(1.0f32.to_bits()),
        X86_SIMD_F32,
        FpRoundMode::RoundNearest,
        0x1F80,
        false,
    );
    assert_eq!(overflow_nearest.bits, u64::from(f32::INFINITY.to_bits()));
    assert_eq!(overflow_nearest.status, (1 << 3) | (1 << 5));
    let overflow_zero = SmirInterpreter::x86_simd_scale_f(
        max_f32,
        u64::from(1.0f32.to_bits()),
        X86_SIMD_F32,
        FpRoundMode::RoundTowardZero,
        0x1F80,
        false,
    );
    assert_eq!(overflow_zero.bits, max_f32);
    assert_eq!(overflow_zero.status, (1 << 3) | (1 << 5));
}
#[test]
fn lifted_x86_scale_f_preserves_scalar_merge_and_exception_atomicity() {
    let mut ctx = SmirContext::new_x86_64();
    let mut memory = FlatMemory::new(0x100);
    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.xmm[1] = [0xCCCC_CCCC_4120_0000; 16];
        x86.xmm[2] = [
            0xA5A5_A5A5_3FC0_0000,
            0x0123_4567_89AB_CDEF,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
        ];
        x86.xmm[3][0] = u64::from(2.75f32.to_bits());
    }
    assert!(matches!(
        execute_lifted_x86(&[0x62, 0xF2, 0x6D, 0x08, 0x2D, 0xCB], &mut ctx, &mut memory),
        BlockResult::Exit(ExitReason::Halt)
    ));
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        assert_eq!(x86.xmm[1][0], 0xA5A5_A5A5_40C0_0000);
        assert_eq!(x86.xmm[1][1], 0x0123_4567_89AB_CDEF);
        assert!(x86.xmm[1][2..].iter().all(|word| *word == 0));
    }

    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.k[1] = 0;
        x86.xmm[1][0] = 0xCCCC_CCCC_4120_0000;
    }
    execute_lifted_x86(&[0x62, 0xF2, 0x6D, 0x09, 0x2D, 0xCB], &mut ctx, &mut memory);
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        assert_eq!(x86.xmm[1][0], 0xA5A5_A5A5_4120_0000);
    }
    execute_lifted_x86(&[0x62, 0xF2, 0x6D, 0x89, 0x2D, 0xCB], &mut ctx, &mut memory);
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        assert_eq!(x86.xmm[1][0], 0xA5A5_A5A5_0000_0000);
    }

    let rax = VReg::Arch(ArchReg::X86(X86Reg::Rax));
    let k1 = VReg::Arch(ArchReg::X86(X86Reg::K(1)));
    ctx.write_vreg(rax, 0x100);
    ctx.write_vreg(k1, 0);
    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.xmm[1] = [0xCCCC_CCCC_CCCC_CCCCu64; 16];
    }
    assert!(matches!(
        execute_lifted_x86(&[0x62, 0xF2, 0x6D, 0x09, 0x2D, 0x08], &mut ctx, &mut memory),
        BlockResult::Exit(ExitReason::Halt)
    ));
    let masked_memory_result = match &ctx.arch_regs {
        ArchRegState::X86_64(x86) => x86.xmm[1],
        _ => unreachable!(),
    };
    ctx.write_vreg(k1, 1);
    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.xmm[1] = [0xCCCC_CCCC_CCCC_CCCCu64; 16];
    }
    assert!(matches!(
        execute_lifted_x86(&[0x62, 0xF2, 0x6D, 0x09, 0x2D, 0x08], &mut ctx, &mut memory),
        BlockResult::Exit(ExitReason::MemoryFault { write: false, .. })
    ));
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        assert_eq!(x86.xmm[1], [0xCCCC_CCCC_CCCC_CCCCu64; 16]);
        assert_ne!(masked_memory_result, x86.xmm[1]);
    }

    let sentinel = [0xDEAD_BEEF_CAFE_BABEu64; 16];
    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.mxcsr = 0x1F00;
        x86.xmm[1] = sentinel;
        x86.xmm[2][0] = u64::from(f32::INFINITY.to_bits());
        x86.xmm[3][0] = u64::from(f32::NEG_INFINITY.to_bits());
    }
    assert!(matches!(
        execute_lifted_x86(&[0x62, 0xF2, 0x6D, 0x08, 0x2D, 0xCB], &mut ctx, &mut memory),
        BlockResult::Exit(ExitReason::SimdFloatingPoint { .. })
    ));
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        assert_eq!(x86.xmm[1], sentinel);
        assert_ne!(x86.mxcsr & 1, 0);
    }

    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.mxcsr = 0x1F00;
        x86.xmm[1] = sentinel;
    }
    assert!(matches!(
        execute_lifted_x86(&[0x62, 0xF2, 0x6D, 0x18, 0x2D, 0xCB], &mut ctx, &mut memory),
        BlockResult::Exit(ExitReason::Halt)
    ));
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        assert_eq!(x86.xmm[1][0] & 0xFFFF_FFFF, 0xFFC0_0000);
        assert_eq!(x86.mxcsr, 0x1F00);
    }
}
