use super::*;

#[test]
fn x86_fixup_imm_exact_semantics_cover_tokens_responses_daz_and_reports() {
    let dest32 = 0xDEAD_BEEFu64;
    let positive_two32 = u64::from(2.0f32.to_bits());
    let expected32 = [
        dest32,
        positive_two32,
        0x7FC0_0000,
        0xFFC0_0000,
        0xFF80_0000,
        0x7F80_0000,
        0x7F80_0000,
        0x8000_0000,
        0x0000_0000,
        0xBF80_0000,
        0x3F80_0000,
        0x3F00_0000,
        0x42B4_0000,
        0x3FC9_0FDB,
        0x7F7F_FFFF,
        0xFF7F_FFFF,
    ];
    for response in 0..16u8 {
        let result = SmirInterpreter::x86_simd_fixup_imm(
            dest32,
            positive_two32,
            u64::from(response) << 28,
            X86_SIMD_F32,
            0x1F80,
            0,
        );
        assert_eq!(
            result.bits, expected32[response as usize],
            "FP32 response {response:#x}"
        );
        assert_eq!(result.status, 0);
    }

    let dest64 = 0xDEAD_BEEF_CAFE_BABEu64;
    let positive_two64 = 2.0f64.to_bits();
    let expected64 = [
        dest64,
        positive_two64,
        0x7FF8_0000_0000_0000,
        0xFFF8_0000_0000_0000,
        0xFFF0_0000_0000_0000,
        0x7FF0_0000_0000_0000,
        0x7FF0_0000_0000_0000,
        0x8000_0000_0000_0000,
        0x0000_0000_0000_0000,
        0xBFF0_0000_0000_0000,
        0x3FF0_0000_0000_0000,
        0x3FE0_0000_0000_0000,
        0x4056_8000_0000_0000,
        0x3FF9_21FB_5444_2D18,
        0x7FEF_FFFF_FFFF_FFFF,
        0xFFEF_FFFF_FFFF_FFFF,
    ];
    for response in 0..16u8 {
        let result = SmirInterpreter::x86_simd_fixup_imm(
            dest64,
            positive_two64,
            u64::from(response) << 28,
            X86_SIMD_F64,
            0x1F80,
            0,
        );
        assert_eq!(
            result.bits, expected64[response as usize],
            "FP64 response {response:#x}"
        );
        assert_eq!(result.status, 0);
    }

    let tokens = [
        (0x7FC1_2345u64, 0),
        (0x7F81_2345, 1),
        (0x8000_0000, 2),
        (0x3F80_0000, 3),
        (0xFF80_0000, 4),
        (0x7F80_0000, 5),
        (0xC000_0000, 6),
        (0x4000_0000, 7),
    ];
    for (src, token) in tokens {
        let result = SmirInterpreter::x86_simd_fixup_imm(
            dest32,
            src,
            0xAu64 << (token * 4),
            X86_SIMD_F32,
            0x1F80,
            0xFF,
        );
        assert_eq!(result.bits, 0x3F80_0000, "token {token}");
        assert_eq!(
            result.status,
            match token {
                1 | 4 | 5 | 6 => 1 << 0,
                2 | 3 => (1 << 0) | (1 << 2),
                _ => 0,
            },
            "token {token} report"
        );
    }

    let qnan = SmirInterpreter::x86_simd_fixup_imm(dest32, 0xFFC1_2345, 2, X86_SIMD_F32, 0x1F80, 0);
    assert_eq!(qnan.bits, 0xFFC1_2345);
    let snan = SmirInterpreter::x86_simd_fixup_imm(
        dest32,
        0xFF81_2345,
        2u64 << 4,
        X86_SIMD_F32,
        0x1F80,
        0,
    );
    assert_eq!(snan.bits, 0xFFC1_2345);
    assert_eq!(snan.status, 0, "sNaN reporting depends only on imm[4]");

    let negative_subnormal = 0x8000_0001u64;
    let table = (0xAu64 << 8) | (0x9u64 << 24);
    assert_eq!(
        SmirInterpreter::x86_simd_fixup_imm(
            dest32,
            negative_subnormal,
            table,
            X86_SIMD_F32,
            0x1F80,
            0,
        )
        .bits,
        0xBF80_0000,
    );
    assert_eq!(
        SmirInterpreter::x86_simd_fixup_imm(
            dest32,
            negative_subnormal,
            table,
            X86_SIMD_F32,
            0x1FC0,
            0,
        )
        .bits,
        0x3F80_0000,
        "DAZ maps a negative subnormal to the zero token",
    );

    // The zero that DAZ makes keeps the sign, see
    // `x86_fixup_imm_matches_this_processor`.
    for (response, expected) in [(1, 0x8000_0000), (2, 0xFFC0_0000), (6, 0xFF80_0000)] {
        for source in [0x8000_0000, negative_subnormal] {
            let table = response << 8;
            let result =
                SmirInterpreter::x86_simd_fixup_imm(dest32, source, table, X86_SIMD_F32, 0x1FC0, 0);
            assert_eq!(result.bits, expected, "{source:#x} response {response}");
        }
    }
    // A number that becomes a NaN keeps its sign and its fraction.
    for (source, token, expected) in [
        (0x0000_0001u64, 7, 0x7FC0_0001u64),
        (0xC013_64A3, 6, 0xFFD3_64A3),
        (0xFF80_0000, 4, 0xFFC0_0000),
        (0x4000_0001, 7, 0x7FC0_0001),
    ] {
        let table = 2u64 << (4 * token);
        let result =
            SmirInterpreter::x86_simd_fixup_imm(dest32, source, table, X86_SIMD_F32, 0x1F80, 0);
        assert_eq!(result.bits, expected, "{source:#x}");
    }
}

/// The result of `VFIXUPIMMSS` or `VFIXUPIMMSD` with an immediate of 0xFF on this
/// processor, and the exceptions that it adds to `mxcsr`.
///
/// # Safety
///
/// The processor and the operating system support AVX-512F.
#[cfg(target_arch = "x86_64")]
unsafe fn fixup_on_this_processor(
    dest: u64,
    source: u64,
    table: u64,
    format: X86SimdFpFormat,
    mxcsr: u32,
) -> (u64, u32) {
    use std::arch::x86_64::{__m128i, _mm_cvtsi64_si128, _mm_cvtsi128_si64};

    let mut result: __m128i = _mm_cvtsi64_si128(dest as i64);
    let source = _mm_cvtsi64_si128(source as i64);
    let table = _mm_cvtsi64_si128(table as i64);
    let (mut before, mut after) = (0u32, 0u32);
    macro_rules! fix_up {
        ($instruction:literal) => {
            // SAFETY: The caller guarantees the instruction set. The pointers are
            // those of local variables, and MXCSR gets its old value back.
            unsafe {
                std::arch::asm!(
                    "stmxcsr [{before}]",
                    "ldmxcsr [{mxcsr}]",
                    concat!($instruction, " {result}, {source}, {table}, 255"),
                    "stmxcsr [{after}]",
                    "ldmxcsr [{before}]",
                    before = in(reg) &mut before,
                    mxcsr = in(reg) &mxcsr,
                    after = in(reg) &mut after,
                    result = inout(xmm_reg) result,
                    source = in(xmm_reg) source,
                    table = in(xmm_reg) table,
                    options(nostack),
                )
            }
        };
    }
    if format.total_bits == 32 {
        fix_up!("vfixupimmss");
    } else {
        fix_up!("vfixupimmsd");
    }
    let bits = _mm_cvtsi128_si64(result) as u64;
    let lane = u64::MAX >> (64 - format.total_bits);
    (bits & lane, after & 0x3F)
}

/// Every response for each class of operands, with and without DAZ.
#[cfg(target_arch = "x86_64")]
#[test]
fn x86_fixup_imm_matches_this_processor() {
    const SINGLE: [u64; 16] = [
        0x0000_0000,
        0x8000_0000,
        0x0000_0001,
        0x807F_FFFF,
        0x0080_0000,
        0x8080_0001,
        0x3F80_0000,
        0xBF80_0000,
        0x3F80_0001,
        0x4049_0FDB,
        0x7F7F_FFFF,
        0x7F80_0000,
        0xFF80_0000,
        0x7F81_2345,
        0xFFC1_2345,
        0xFFA0_0000,
    ];
    const DOUBLE: [u64; 16] = [
        0x0000_0000_0000_0000,
        0x8000_0000_0000_0000,
        0x0000_0000_0000_0001,
        0x800F_FFFF_FFFF_FFFF,
        0x0010_0000_0000_0000,
        0x8010_0000_0000_0001,
        0x3FF0_0000_0000_0000,
        0xBFF0_0000_0000_0000,
        0x3FF0_0000_0000_0001,
        0x4009_21FB_5444_2D18,
        0x7FEF_FFFF_FFFF_FFFF,
        0x7FF0_0000_0000_0000,
        0xFFF0_0000_0000_0000,
        0x7FF0_1234_5678_9ABC,
        0xFFF8_0000_0001_2345,
        0xFFF4_0000_0000_0000,
    ];
    const DEST: u64 = 0x1234_5678_9ABC_DEF0;

    if !std::is_x86_feature_detected!("avx512f") {
        return;
    }
    let mut differences = Vec::new();
    for (format, sources, lane) in [
        (X86_SIMD_F32, SINGLE, u64::from(u32::MAX)),
        (X86_SIMD_F64, DOUBLE, u64::MAX),
    ] {
        for source in sources {
            for response in 0..16u64 {
                for mxcsr in [0x1F80, 0x1FC0] {
                    // Each class of operands has the same response.
                    let table = response * 0x1111_1111;
                    let dest = DEST & lane;
                    let result = SmirInterpreter::x86_simd_fixup_imm(
                        dest, source, table, format, mxcsr, 0xFF,
                    );
                    // SAFETY: AVX-512F was detected above.
                    let expected =
                        unsafe { fixup_on_this_processor(dest, source, table, format, mxcsr) };
                    if (result.bits, result.status) != expected {
                        differences.push(format!(
                            "{source:#x} response {response:#x} MXCSR {mxcsr:#x}: \
                             {:#x} {:#x}, the processor has {:#x} {:#x}",
                            result.bits, result.status, expected.0, expected.1
                        ));
                    }
                }
            }
        }
    }
    assert!(differences.is_empty(), "{}", differences.join("\n"));
}

#[test]
fn lifted_x86_fixup_imm_preserves_old_dst_masks_upper_lanes_and_masked_reporting() {
    let run = |encoding: &[u8], mask: u64, initial_mxcsr: u32| {
        let mut ctx = SmirContext::new_x86_64();
        let mut memory = FlatMemory::new(0x100);
        if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
            x86.xmm[1][0] = 0xAAAA_AAAA_DEAD_BEEF;
            x86.xmm[1][1] = 0xBBBB_BBBB_CCCC_CCCC;
            x86.xmm[2][0] = 0x1111_1111_0000_0000;
            x86.xmm[2][1] = 0x2222_2222_3333_3333;
            x86.xmm[3][0] = 0x0000_0000_0000_0A00;
            x86.k[1] = mask;
            x86.mxcsr = initial_mxcsr;
        }
        let exit = execute_lifted_x86(encoding, &mut ctx, &mut memory);
        assert!(matches!(exit, BlockResult::Exit(ExitReason::Halt)));
        ctx
    };

    // Active +zero chooses table response +1 and imm[1:0] reports IE+ZE.
    // Even with MXCSR exception masks cleared, VFIXUPIMM never raises #XM.
    let active = run(&[0x62, 0xF3, 0x6D, 0x09, 0x55, 0xCB, 0x03], 1, 0);
    if let ArchRegState::X86_64(x86) = &active.arch_regs {
        assert_eq!(x86.xmm[1][0], 0x1111_1111_3F80_0000);
        assert_eq!(x86.xmm[1][1], 0x2222_2222_3333_3333);
        assert_eq!(x86.mxcsr & 0x3F, (1 << 0) | (1 << 2));
    }

    let sae = run(&[0x62, 0xF3, 0x6D, 0x19, 0x55, 0xCB, 0x03], 1, 0);
    if let ArchRegState::X86_64(x86) = &sae.arch_regs {
        assert_eq!(x86.xmm[1][0], 0x1111_1111_3F80_0000);
        assert_eq!(x86.mxcsr & 0x3F, 0);
    }

    let merge = run(&[0x62, 0xF3, 0x6D, 0x09, 0x55, 0xCB, 0x03], 0, 0);
    if let ArchRegState::X86_64(x86) = &merge.arch_regs {
        assert_eq!(x86.xmm[1][0], 0x1111_1111_DEAD_BEEF);
        assert_eq!(x86.mxcsr & 0x3F, 0, "inactive lane does not report");
    }

    let zero = run(&[0x62, 0xF3, 0x6D, 0x89, 0x55, 0xCB, 0x03], 0, 0);
    if let ArchRegState::X86_64(x86) = &zero.arch_regs {
        assert_eq!(x86.xmm[1][0], 0x1111_1111_0000_0000);
        assert_eq!(x86.mxcsr & 0x3F, 0);
    }

    // An active response-zero lane consumes and preserves the old low dst.
    let response_zero = run(&[0x62, 0xF3, 0x6D, 0x09, 0x55, 0xCA, 0x00], 1, 0);
    if let ArchRegState::X86_64(x86) = &response_zero.arch_regs {
        assert_eq!(x86.xmm[1][0], 0x1111_1111_DEAD_BEEF);
    }

    let mut ctx = SmirContext::new_x86_64();
    let mut memory = FlatMemory::new(0x100);
    let rax = VReg::Arch(ArchReg::X86(X86Reg::Rax));
    let k1 = VReg::Arch(ArchReg::X86(X86Reg::K(1)));
    ctx.write_vreg(rax, 0x100);
    ctx.write_vreg(k1, 0);
    assert!(matches!(
        execute_lifted_x86(
            &[0x62, 0xF3, 0x6D, 0x09, 0x55, 0x08, 0xFF],
            &mut ctx,
            &mut memory,
        ),
        BlockResult::Exit(ExitReason::Halt)
    ));
    ctx.write_vreg(k1, 1);
    assert!(matches!(
        execute_lifted_x86(
            &[0x62, 0xF3, 0x6D, 0x09, 0x55, 0x08, 0xFF],
            &mut ctx,
            &mut memory,
        ),
        BlockResult::Exit(ExitReason::MemoryFault { write: false, .. })
    ));
}
#[test]
fn x86_fp16_approx_exhaustively_satisfies_special_cases_and_error_bound() {
    let limit = 2.0f64.powi(-11) + 2.0f64.powi(-14);
    for bits in 0u16..=u16::MAX {
        let magnitude = bits & 0x7FFF;
        let fraction = bits & 0x03FF;
        let input = f64::from(SmirInterpreter::x86_fp16_to_f32(bits));

        let reciprocal = SmirInterpreter::x86_fp16_approx(bits, false);
        if magnitude & 0x7C00 == 0x7C00 && fraction != 0 {
            assert_eq!(reciprocal, bits | 0x0200, "VRCP NaN {bits:04X}");
        } else if magnitude == 0 {
            assert_eq!(reciprocal, (bits & 0x8000) | 0x7C00);
        } else if magnitude == 0x7C00 {
            assert_eq!(reciprocal, bits & 0x8000);
        } else {
            let actual = f64::from(SmirInterpreter::x86_fp16_to_f32(reciprocal));
            let reference = input.recip();
            if actual.is_infinite() {
                assert!(input.abs() <= 2.0f64.powi(-16));
            } else if reciprocal & 0x7C00 == 0 {
                // The stated relative bound is unrepresentable for some
                // binary16 subnormal reciprocals. The error of the rounding is
                // at most half of the last bit there, and that of the rounded
                // estimate below 2^-14 of its value.
                let bound = 2.0f64.powi(-25) + 2.0f64.powi(-14) * reference.abs();
                assert!(
                    (actual - reference).abs() <= bound,
                    "VRCPH {bits:04X}: subnormal absolute error {:e}",
                    (actual - reference).abs()
                );
            } else {
                let relative_error = ((actual - reference) / reference).abs();
                assert!(
                    relative_error < limit,
                    "VRCPH {bits:04X}: relative error {relative_error:e}"
                );
            }
        }

        let rsqrt = SmirInterpreter::x86_fp16_approx(bits, true);
        if magnitude & 0x7C00 == 0x7C00 && fraction != 0 {
            assert_eq!(rsqrt, bits | 0x0200, "VRSQRT NaN {bits:04X}");
        } else if bits & 0x8000 != 0 && magnitude != 0 {
            assert_eq!(rsqrt, 0xFE00, "VRSQRT negative {bits:04X}");
        } else if magnitude == 0 {
            assert_eq!(rsqrt, (bits & 0x8000) | 0x7C00);
        } else if magnitude == 0x7C00 {
            assert_eq!(rsqrt, 0);
        } else {
            let actual = f64::from(SmirInterpreter::x86_fp16_to_f32(rsqrt));
            let reference = input.sqrt().recip();
            let relative_error = ((actual - reference) / reference).abs();
            assert!(
                relative_error < limit,
                "VRSQRTH {bits:04X}: relative error {relative_error:e}"
            );
            if magnitude < 0x0400 {
                assert_ne!(rsqrt & 0x7C00, 0, "denormal input returned denormal");
            }
        }
    }

    for exponent in -14..=15 {
        let input = 2.0f32.powi(exponent);
        let bits = SmirInterpreter::x86_f32_to_fp16(input, 0);
        let expected = SmirInterpreter::x86_f32_to_fp16(input.recip(), 0);
        assert_eq!(SmirInterpreter::x86_fp16_approx(bits, false), expected);
        if exponent % 2 == 0 {
            let expected_rsqrt = SmirInterpreter::x86_f32_to_fp16(2.0f32.powi(-exponent / 2), 0);
            assert_eq!(SmirInterpreter::x86_fp16_approx(bits, true), expected_rsqrt);
        }
    }
}
/// Results of a Xeon with AVX512-FP16 for which the nearest FP16 value, or a tie
/// rounded to even, would be another one.
#[test]
fn x86_fp16_approx_returns_the_results_of_intel_cpus() {
    for (input, expected) in [
        (0x5BFF, 0x1C00),
        (0x3BFF, 0x3C00),
        (0x51B8, 0x2599),
        (0x70B7, 0x06CA),
        (0x3EEC, 0x38A0),
    ] {
        for sign in [0, 0x8000] {
            assert_eq!(
                SmirInterpreter::x86_fp16_approx(input | sign, false),
                expected | sign,
                "VRCPPH {:04X}",
                input | sign
            );
        }
    }
    for (input, expected) in [
        (0x77FF, 0x1DA8),
        (0x03FF, 0x5800),
        (0x0EE6, 0x5218),
        (0x4612, 0x367F),
        (0x576C, 0x2DE0),
        (0x5BFE, 0x2C00),
    ] {
        assert_eq!(
            SmirInterpreter::x86_fp16_approx(input, true),
            expected,
            "VRSQRTPH {input:04X}"
        );
    }
}
#[test]
fn lifted_x86_fp16_approx_preserves_masks_scalar_merge_mxcsr_and_fault_suppression() {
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
        x86.xmm[3][0] = 0x4400;
        x86.mxcsr = 0xA5A5;
    }
    execute_lifted_x86(&[0x62, 0xF6, 0x6D, 0x08, 0x4F, 0xCB], &mut ctx, &mut memory);
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        assert_eq!(x86.xmm[1][0], 0x0123_4567_89AB_3800);
        assert_eq!(x86.xmm[1][1], 0x0FED_CBA9_8765_4321);
        assert!(x86.xmm[1][2..].iter().all(|word| *word == 0));
        assert_eq!(x86.mxcsr, 0xA5A5);
    }

    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.xmm[1] = [0xDEAD_BEEF_CAFE_BABE; 16];
        for lane in 0..8 {
            SmirInterpreter::set_lane(
                &mut x86.xmm[3],
                lane,
                16,
                u64::from(0x3C00u16 + u16::from(lane)),
            );
        }
        x86.k[2] = 0x55;
        x86.mxcsr = 0x5A5A;
    }
    execute_lifted_x86(&[0x62, 0xF6, 0x7D, 0x0A, 0x4C, 0xCB], &mut ctx, &mut memory);
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        for lane in 0..8 {
            let actual = SmirInterpreter::get_lane(&x86.xmm[1], lane, 16) as u16;
            if lane % 2 == 0 {
                assert_eq!(
                    actual,
                    SmirInterpreter::x86_fp16_approx(0x3C00 + u16::from(lane), false)
                );
            } else {
                assert_eq!(
                    actual,
                    SmirInterpreter::get_lane(&[0xDEAD_BEEF_CAFE_BABE; 16], lane, 16) as u16
                );
            }
        }
        assert!(x86.xmm[1][2..].iter().all(|word| *word == 0));
        assert_eq!(x86.mxcsr, 0x5A5A);
    }

    let rax = VReg::Arch(ArchReg::X86(X86Reg::Rax));
    let k1 = VReg::Arch(ArchReg::X86(X86Reg::K(1)));
    ctx.write_vreg(rax, 0x100);
    ctx.write_vreg(k1, 0);
    assert!(matches!(
        execute_lifted_x86(&[0x62, 0xF6, 0x6D, 0x09, 0x4D, 0x08], &mut ctx, &mut memory),
        BlockResult::Exit(ExitReason::Halt)
    ));
    ctx.write_vreg(k1, 1);
    assert!(matches!(
        execute_lifted_x86(&[0x62, 0xF6, 0x6D, 0x09, 0x4D, 0x08], &mut ctx, &mut memory),
        BlockResult::Exit(ExitReason::MemoryFault { write: false, .. })
    ));
}
