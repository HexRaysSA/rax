//! AVX10.2 MAP5 saturating-conversion execution tests.

use super::*;
use crate::interpret::*;

const SENTINEL: [u64; 16] = [0xA5A5_5A5A_A5A5_5A5A; 16];

fn set_f32_lanes(value: &mut [u64; 16], lanes: &[f32]) {
    for (lane, input) in lanes.iter().enumerate() {
        SmirInterpreter::set_lane(value, lane as u8, 32, u64::from(input.to_bits()));
    }
}

fn set_f64_lanes(value: &mut [u64; 16], lanes: &[f64]) {
    for (lane, input) in lanes.iter().enumerate() {
        SmirInterpreter::set_lane(value, lane as u8, 64, input.to_bits());
    }
}

fn set_u16_lanes(value: &mut [u64; 16], lanes: &[u16]) {
    for (lane, input) in lanes.iter().enumerate() {
        SmirInterpreter::set_lane(value, lane as u8, 16, u64::from(*input));
    }
}

#[test]
fn lifted_saturating_byte_conversions_use_dword_slots_and_exact_status() {
    for (opcode, inputs, expected) in [
        (
            0x68,
            [-129.0, -128.9, 127.9, 128.0],
            [0x80u64, 0x80, 0x7F, 0x7F],
        ),
        (0x6A, [-1.0, -0.5, 255.9, 256.0], [0u64, 0, 0xFF, 0xFF]),
    ] {
        let mut ctx = SmirContext::new_x86_64();
        if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
            x86.xmm[1] = SENTINEL;
            set_f32_lanes(&mut x86.xmm[2], &inputs);
            x86.mxcsr = 0x1F80;
        }
        let exit = execute_lifted_x86(
            &[0x62, 0xF5, 0x7D, 0x08, opcode, 0xCA],
            &mut ctx,
            &mut FlatMemory::new(0x100),
        );
        assert!(matches!(exit, BlockResult::Exit(ExitReason::Halt)));
        if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
            for (lane, expected) in expected.into_iter().enumerate() {
                assert_eq!(
                    SmirInterpreter::get_lane(&x86.xmm[1], lane as u8, 32),
                    expected,
                    "opcode {opcode:#04x}, dword lane {lane}"
                );
            }
            assert!(x86.xmm[1][2..].iter().all(|word| *word == 0));
            assert_eq!(x86.mxcsr & 0x3F, (1 << 5) | 1);
        }
    }
}

#[test]
fn lifted_i32_i64_saturation_preserves_narrowing_and_widening_lane_geometry() {
    let mut narrowing = SmirContext::new_x86_64();
    if let ArchRegState::X86_64(x86) = &mut narrowing.arch_regs {
        x86.xmm[1] = SENTINEL;
        set_f64_lanes(&mut x86.xmm[2], &[-2_147_483_648.9, 2_147_483_648.0]);
        x86.mxcsr = 0x1F80;
    }
    let exit = execute_lifted_x86(
        &[0x62, 0xF5, 0xFC, 0x08, 0x6D, 0xCA],
        &mut narrowing,
        &mut FlatMemory::new(0x100),
    );
    assert!(matches!(exit, BlockResult::Exit(ExitReason::Halt)));
    let ArchRegState::X86_64(x86) = &narrowing.arch_regs else {
        unreachable!()
    };
    assert_eq!(SmirInterpreter::get_lane(&x86.xmm[1], 0, 32), 0x8000_0000);
    assert_eq!(SmirInterpreter::get_lane(&x86.xmm[1], 1, 32), 0x7FFF_FFFF);
    assert!(x86.xmm[1][1..].iter().all(|word| *word == 0));
    assert_eq!(x86.mxcsr & 0x3F, 1 | (1 << 5));

    let mut equal = SmirContext::new_x86_64();
    if let ArchRegState::X86_64(x86) = &mut equal.arch_regs {
        x86.xmm[1] = SENTINEL;
        set_f32_lanes(&mut x86.xmm[2], &[-0.5, 1.9, 4_294_967_296.0, f32::NAN]);
        x86.mxcsr = 0x1F80;
    }
    let exit = execute_lifted_x86(
        &[0x62, 0xF5, 0x7C, 0x08, 0x6C, 0xCA],
        &mut equal,
        &mut FlatMemory::new(0x100),
    );
    assert!(matches!(exit, BlockResult::Exit(ExitReason::Halt)));
    let ArchRegState::X86_64(x86) = &equal.arch_regs else {
        unreachable!()
    };
    for (lane, expected) in [0, 1, 0xFFFF_FFFF, 0].into_iter().enumerate() {
        assert_eq!(
            SmirInterpreter::get_lane(&x86.xmm[1], lane as u8, 32),
            expected
        );
    }
    assert!(x86.xmm[1][2..].iter().all(|word| *word == 0));
    assert_eq!(x86.mxcsr & 0x3F, 1 | (1 << 5));

    let mut widening = SmirContext::new_x86_64();
    if let ArchRegState::X86_64(x86) = &mut widening.arch_regs {
        x86.xmm[1] = SENTINEL;
        set_f32_lanes(
            &mut x86.xmm[2],
            &[
                -9_223_372_036_854_775_808.0,
                -1.9,
                1.9,
                9_223_372_036_854_775_808.0,
            ],
        );
        x86.mxcsr = 0x1F80;
    }
    let exit = execute_lifted_x86(
        &[0x62, 0xF5, 0x7D, 0x28, 0x6D, 0xCA],
        &mut widening,
        &mut FlatMemory::new(0x100),
    );
    assert!(matches!(exit, BlockResult::Exit(ExitReason::Halt)));
    let ArchRegState::X86_64(x86) = &widening.arch_regs else {
        unreachable!()
    };
    for (lane, expected) in [0x8000_0000_0000_0000, u64::MAX, 1, i64::MAX as u64]
        .into_iter()
        .enumerate()
    {
        assert_eq!(x86.xmm[1][lane], expected);
    }
    assert!(x86.xmm[1][4..].iter().all(|word| *word == 0));
    assert_eq!(x86.mxcsr & 0x3F, 1 | (1 << 5));
}

#[test]
fn saturating_conversion_helper_handles_nan_infinity_and_i64_u64_boundaries() {
    for (bits, format, int_bits, signed, expected, status) in [
        (u64::from(f32::NAN.to_bits()), X86_SIMD_F32, 8, true, 0, 1),
        (
            u64::from(f32::INFINITY.to_bits()),
            X86_SIMD_F32,
            8,
            true,
            0x7F,
            1,
        ),
        (
            u64::from(f32::NEG_INFINITY.to_bits()),
            X86_SIMD_F32,
            8,
            true,
            0x80,
            1,
        ),
        (
            (-9_223_372_036_854_775_808.0f64).to_bits(),
            X86_SIMD_F64,
            64,
            true,
            0x8000_0000_0000_0000,
            0,
        ),
        (
            9_223_372_036_854_775_808.0f64.to_bits(),
            X86_SIMD_F64,
            64,
            true,
            0x7FFF_FFFF_FFFF_FFFF,
            1,
        ),
        ((-1.0f64).to_bits(), X86_SIMD_F64, 64, false, 0, 1),
        (
            18_446_744_073_709_551_616.0f64.to_bits(),
            X86_SIMD_F64,
            64,
            false,
            u64::MAX,
            1,
        ),
    ] {
        let converted = SmirInterpreter::x86_simd_fp_to_int_sat(
            bits,
            format,
            int_bits,
            signed,
            FpRoundMode::RoundTowardZero,
        );
        assert_eq!(converted.bits, expected);
        assert_eq!(converted.status, status);
    }

    // The representable binary64 value immediately below 2^64 is 2^64-2048.
    let next_down = f64::from_bits(18_446_744_073_709_551_616.0f64.to_bits() - 1);
    let converted = SmirInterpreter::x86_simd_fp_to_int_sat(
        next_down.to_bits(),
        X86_SIMD_F64,
        64,
        false,
        FpRoundMode::RoundTowardZero,
    );
    assert_eq!(converted.bits, u64::MAX - 2047);
    assert_eq!(converted.status, 0);
}

#[test]
fn bf16_saturation_exhaustively_matches_avx10_2_pseudocode() {
    fn reference(raw: u16, signed: bool, truncate: bool) -> u64 {
        let exponent = raw & 0x7F80;
        let fraction = raw & 0x007F;
        if exponent == 0x7F80 && fraction != 0 {
            return 0;
        }

        let daz = if exponent == 0 { raw & 0x8000 } else { raw };
        let source = f32::from_bits(u32::from(daz) << 16);
        if signed {
            if source > 127.0 {
                return 0x7F;
            }
            if source < -128.0 {
                return 0x80;
            }
        } else {
            if source > 255.0 {
                return 0xFF;
            }
            if source < 0.0 {
                return 0;
            }
        }

        let rounded = if truncate {
            source.trunc()
        } else {
            source.round_ties_even()
        };
        if signed {
            u64::from((rounded as i8) as u8)
        } else {
            u64::from(rounded as u8)
        }
    }

    for raw in 0..=u16::MAX {
        let widened = u64::from(SmirInterpreter::x86_bf16_to_fp32_daz(raw));
        for (signed, truncate, mode) in [
            (true, false, FpRoundMode::RoundNearest),
            (true, true, FpRoundMode::RoundTowardZero),
            (false, false, FpRoundMode::RoundNearest),
            (false, true, FpRoundMode::RoundTowardZero),
        ] {
            let actual =
                SmirInterpreter::x86_simd_fp_to_int_sat(widened, X86_SIMD_F32, 8, signed, mode);
            assert_eq!(
                actual.bits,
                reference(raw, signed, truncate),
                "raw={raw:#06X}, signed={signed}, truncate={truncate}"
            );
        }
    }
}

#[test]
fn nontruncating_byte_helper_uses_pre_round_avx10_2_saturation_thresholds() {
    for (mode, signed_expected, unsigned_expected) in [
        (
            FpRoundMode::RoundNearest,
            [0x80, 0xFE, 2, 0x7F],
            [0, 0, 0xFE, 0xFF],
        ),
        (
            FpRoundMode::RoundDown,
            [0x80, 0xFE, 1, 0x7F],
            [0, 0, 0xFE, 0xFF],
        ),
        (
            FpRoundMode::RoundUp,
            [0x80, 0xFF, 2, 0x7F],
            [0, 1, 0xFF, 0xFF],
        ),
        (
            FpRoundMode::RoundTowardZero,
            [0x80, 0xFF, 1, 0x7F],
            [0, 0, 0xFE, 0xFF],
        ),
    ] {
        for (signed, inputs, expected) in [
            (true, [-128.5f32, -1.5, 1.5, 127.25], signed_expected),
            (false, [-0.75f32, 0.5, 254.5, 255.75], unsigned_expected),
        ] {
            for (lane, input) in inputs.into_iter().enumerate() {
                let converted = SmirInterpreter::x86_simd_fp_to_int_sat(
                    u64::from(input.to_bits()),
                    X86_SIMD_F32,
                    8,
                    signed,
                    mode,
                );
                assert_eq!(converted.bits, expected[lane]);
                let invalid = signed
                    && ((mode == FpRoundMode::RoundDown && lane == 0)
                        || (mode == FpRoundMode::RoundUp && lane == 3));
                assert_eq!(converted.status, if invalid { 1 } else { 1 << 5 });
            }
        }
    }

    for (input, expected) in [(-1.0f32, 0), (256.0, 0xFF)] {
        let converted = SmirInterpreter::x86_simd_fp_to_int_sat(
            u64::from(input.to_bits()),
            X86_SIMD_F32,
            8,
            false,
            FpRoundMode::RoundUp,
        );
        assert_eq!(converted.bits, expected);
        assert_eq!(converted.status, 1);
    }

    let next_more_negative = |value: f32| f32::from_bits(value.to_bits() + 1);
    let next_more_positive = |value: f32| f32::from_bits(value.to_bits() - 1);
    let next_up = |value: f32| f32::from_bits(value.to_bits() + 1);
    for (mode, input, signed, expected, status) in [
        (FpRoundMode::RoundNearest, -128.5, true, 0x80, 1 << 5),
        (FpRoundMode::RoundNearest, 127.5, true, 0x7F, 1),
        (FpRoundMode::RoundDown, -128.0, true, 0x80, 0),
        (
            FpRoundMode::RoundDown,
            next_more_negative(-128.0),
            true,
            0x80,
            1,
        ),
        (FpRoundMode::RoundUp, 127.0, true, 0x7F, 0),
        (FpRoundMode::RoundUp, next_up(127.0), true, 0x7F, 1),
        (FpRoundMode::RoundUp, -1.0, false, 0, 1),
        (
            FpRoundMode::RoundUp,
            next_more_positive(-1.0),
            false,
            0,
            1 << 5,
        ),
        (FpRoundMode::RoundUp, 256.0, false, 0xFF, 1),
    ] {
        let converted = SmirInterpreter::x86_simd_fp_to_int_sat(
            u64::from(input.to_bits()),
            X86_SIMD_F32,
            8,
            signed,
            mode,
        );
        assert_eq!(converted.bits, expected, "{mode:?}, {input:?}");
        assert_eq!(converted.status, status, "{mode:?}, {input:?}");
    }
}

#[test]
fn lifted_nontruncating_byte_conversion_resolves_mxcsr_and_embedded_rounding() {
    for (bytes, mxcsr, expected) in [
        (
            &[0x62, 0xF5, 0x7D, 0x08, 0x69, 0xCA][..],
            0x1F80 | (1 << 13),
            [0x80, 0xFE, 1, 0x7F],
        ),
        (
            &[0x62, 0xF5, 0x7D, 0x58, 0x69, 0xCA][..],
            0,
            [0x80, 0xFF, 2, 0x7F],
        ),
    ] {
        let mut ctx = SmirContext::new_x86_64();
        if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
            set_f32_lanes(&mut x86.xmm[2], &[-128.5, -1.5, 1.5, 127.25]);
            x86.mxcsr = mxcsr;
        }
        let exit = execute_lifted_x86(bytes, &mut ctx, &mut FlatMemory::new(0x100));
        assert!(matches!(exit, BlockResult::Exit(ExitReason::Halt)));
        if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
            for (lane, expected) in expected.into_iter().enumerate() {
                assert_eq!(
                    SmirInterpreter::get_lane(&x86.xmm[1], lane as u8, 32),
                    expected
                );
            }
            if mxcsr == 0 {
                assert_eq!(x86.mxcsr, 0, "embedded rounding must imply SAE");
            } else {
                assert_eq!(x86.mxcsr & 0x3F, 1 | (1 << 5));
            }
        }
    }
}

#[test]
fn lifted_fp16_saturation_uses_word_slots_ieee_subnormals_and_exact_thresholds() {
    let mut truncating = SmirContext::new_x86_64();
    if let ArchRegState::X86_64(x86) = &mut truncating.arch_regs {
        x86.xmm[1] = SENTINEL;
        let mut inputs = [-129.0, -128.5, -1.5, -0.0, 1.5, 127.5, 128.0]
            .map(|value| SmirInterpreter::x86_f32_to_fp16(value, 0))
            .to_vec();
        inputs.push(0x7E01);
        set_u16_lanes(&mut x86.xmm[2], &inputs);
        x86.mxcsr = 0x1F80 | (1 << 6);
    }
    let exit = execute_lifted_x86(
        &[0x62, 0xF5, 0x7C, 0x08, 0x68, 0xCA],
        &mut truncating,
        &mut FlatMemory::new(0x100),
    );
    assert!(matches!(exit, BlockResult::Exit(ExitReason::Halt)));
    let ArchRegState::X86_64(x86) = &truncating.arch_regs else {
        unreachable!()
    };
    for (lane, expected) in [0x80, 0x80, 0xFF, 0, 1, 0x7F, 0x7F, 0]
        .into_iter()
        .enumerate()
    {
        assert_eq!(
            SmirInterpreter::get_lane(&x86.xmm[1], lane as u8, 16),
            expected,
            "binary16 lane {lane}"
        );
    }
    assert!(x86.xmm[1][2..].iter().all(|word| *word == 0));
    assert_eq!(x86.mxcsr & 0x3F, 1 | (1 << 5));

    let mut gradual = SmirContext::new_x86_64();
    if let ArchRegState::X86_64(x86) = &mut gradual.arch_regs {
        set_u16_lanes(&mut x86.xmm[2], &[0x0001, 0, 0, 0, 0, 0, 0, 0]);
        x86.mxcsr = 0x1F80 | (1 << 6);
    }
    let exit = execute_lifted_x86(
        &[0x62, 0xF5, 0x7C, 0x08, 0x68, 0xCA],
        &mut gradual,
        &mut FlatMemory::new(0x100),
    );
    assert!(matches!(exit, BlockResult::Exit(ExitReason::Halt)));
    let ArchRegState::X86_64(x86) = &gradual.arch_regs else {
        unreachable!()
    };
    assert_eq!(SmirInterpreter::get_lane(&x86.xmm[1], 0, 16), 0);
    assert_eq!(
        x86.mxcsr & 0x3F,
        1 << 5,
        "MXCSR.DAZ is ignored for binary16 inputs"
    );

    let mut unsigned_boundary = SmirContext::new_x86_64();
    if let ArchRegState::X86_64(x86) = &mut unsigned_boundary.arch_regs {
        set_u16_lanes(
            &mut x86.xmm[2],
            &[SmirInterpreter::x86_f32_to_fp16(-0.75, 0); 8],
        );
        x86.mxcsr = 0x1F80;
    }
    let exit = execute_lifted_x86(
        &[0x62, 0xF5, 0x7C, 0x08, 0x6B, 0xCA],
        &mut unsigned_boundary,
        &mut FlatMemory::new(0x100),
    );
    assert!(matches!(exit, BlockResult::Exit(ExitReason::Halt)));
    let ArchRegState::X86_64(x86) = &unsigned_boundary.arch_regs else {
        unreachable!()
    };
    assert!((0..8).all(|lane| SmirInterpreter::get_lane(&x86.xmm[1], lane, 16) == 0));
    assert_eq!(
        x86.mxcsr & 0x3F,
        1,
        "binary16 RNE treats -0.75 as invalid, not merely inexact"
    );

    let mut embedded = SmirContext::new_x86_64();
    if let ArchRegState::X86_64(x86) = &mut embedded.arch_regs {
        set_u16_lanes(
            &mut x86.xmm[2],
            &[SmirInterpreter::x86_f32_to_fp16(1.5, 0); 32],
        );
        x86.mxcsr = 0;
    }
    let exit = execute_lifted_x86(
        &[0x62, 0xF5, 0x7C, 0x58, 0x69, 0xCA],
        &mut embedded,
        &mut FlatMemory::new(0x100),
    );
    assert!(matches!(exit, BlockResult::Exit(ExitReason::Halt)));
    let ArchRegState::X86_64(x86) = &embedded.arch_regs else {
        unreachable!()
    };
    assert!((0..32).all(|lane| SmirInterpreter::get_lane(&x86.xmm[1], lane, 16) == 2));
    assert_eq!(x86.mxcsr, 0);
}

#[test]
fn lifted_bf16_saturation_is_fixed_rounding_daz_and_mxcsr_independent() {
    let mut ctx = SmirContext::new_x86_64();
    let initial_mxcsr = 3 << 13;
    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.xmm[1] = SENTINEL;
        set_u16_lanes(
            &mut x86.xmm[2],
            &[
                0x3FC0, // 1.5 -> 2 (RNE)
                0x4020, // 2.5 -> 2 (ties-to-even)
                0xBFC0, // -1.5 -> -2
                0x7FC1, // NaN -> 0
                0x7F80, // +INF -> INT_MAX
                0xFF80, // -INF -> INT_MIN
                0x0001, // positive denormal -> +0
                0x8001, // negative denormal -> -0
            ],
        );
        x86.mxcsr = initial_mxcsr;
    }
    let exit = execute_lifted_x86(
        &[0x62, 0xF5, 0x7F, 0x08, 0x69, 0xCA],
        &mut ctx,
        &mut FlatMemory::new(0x100),
    );
    assert!(matches!(exit, BlockResult::Exit(ExitReason::Halt)));
    let ArchRegState::X86_64(x86) = &ctx.arch_regs else {
        unreachable!()
    };
    for (lane, expected) in [2, 2, 0xFE, 0, 0x7F, 0x80, 0, 0].into_iter().enumerate() {
        assert_eq!(
            SmirInterpreter::get_lane(&x86.xmm[1], lane as u8, 16),
            expected,
            "BF16 lane {lane}"
        );
    }
    assert!(x86.xmm[1][2..].iter().all(|word| *word == 0));
    assert_eq!(
        x86.mxcsr, initial_mxcsr,
        "BF16 saturation must neither consult nor update MXCSR"
    );

    let mut truncating = SmirContext::new_x86_64();
    let truncating_mxcsr = (1 << 13) | 0x21;
    if let ArchRegState::X86_64(x86) = &mut truncating.arch_regs {
        x86.xmm[1] = SENTINEL;
        set_u16_lanes(
            &mut x86.xmm[2],
            &[
                0x3FC0, // 1.5 -> 1 (RTZ)
                0xBFC0, // -1.5 -> -1 (RTZ)
                0x4020, // 2.5 -> 2
                0xC020, // -2.5 -> -2
                0x7FC1, // NaN -> 0
                0x7F80, // +INF -> INT_MAX
                0xFF80, // -INF -> INT_MIN
                0x0001, // positive denormal -> +0
            ],
        );
        x86.mxcsr = truncating_mxcsr;
    }
    let exit = execute_lifted_x86(
        &[0x62, 0xF5, 0x7F, 0x08, 0x68, 0xCA],
        &mut truncating,
        &mut FlatMemory::new(0x100),
    );
    assert!(matches!(exit, BlockResult::Exit(ExitReason::Halt)));
    let ArchRegState::X86_64(x86) = &truncating.arch_regs else {
        unreachable!()
    };
    for (lane, expected) in [1, 0xFF, 2, 0xFE, 0, 0x7F, 0x80, 0].into_iter().enumerate() {
        assert_eq!(
            SmirInterpreter::get_lane(&x86.xmm[1], lane as u8, 16),
            expected,
            "truncating BF16 lane {lane}"
        );
    }
    assert_eq!(
        x86.mxcsr, truncating_mxcsr,
        "truncating BF16 saturation must neither consult nor update MXCSR"
    );
}

#[test]
fn lifted_saturating_conversion_masks_exceptions_and_commits_atomically() {
    for (zeroing, p2, inactive) in [(false, 0x09, 0xA5A5_5A5A), (true, 0x89, 0)] {
        let mut ctx = SmirContext::new_x86_64();
        if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
            x86.xmm[1] = SENTINEL;
            set_f32_lanes(&mut x86.xmm[2], &[1.0, f32::NAN, 3.9, f32::INFINITY]);
            x86.k[1] = 0b0101;
            x86.mxcsr = 0x1F80 & !(1 << 7);
        }
        let exit = execute_lifted_x86(
            &[0x62, 0xF5, 0x7D, p2, 0x68, 0xCA],
            &mut ctx,
            &mut FlatMemory::new(0x100),
        );
        assert!(matches!(exit, BlockResult::Exit(ExitReason::Halt)));
        if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
            assert_eq!(SmirInterpreter::get_lane(&x86.xmm[1], 0, 32), 1);
            assert_eq!(SmirInterpreter::get_lane(&x86.xmm[1], 1, 32), inactive);
            assert_eq!(SmirInterpreter::get_lane(&x86.xmm[1], 2, 32), 3);
            assert_eq!(SmirInterpreter::get_lane(&x86.xmm[1], 3, 32), inactive);
            assert_eq!(x86.mxcsr & 0x3F, 1 << 5, "zeroing={zeroing}");
        }
    }

    let mut unmasked = SmirContext::new_x86_64();
    if let ArchRegState::X86_64(x86) = &mut unmasked.arch_regs {
        x86.xmm[1] = SENTINEL;
        set_f32_lanes(&mut x86.xmm[2], &[f32::NAN, 1.0, 2.0, 3.0]);
        x86.mxcsr = 0x1F80 & !(1 << 7);
    }
    let exit = execute_lifted_x86(
        &[0x62, 0xF5, 0x7D, 0x08, 0x68, 0xCA],
        &mut unmasked,
        &mut FlatMemory::new(0x100),
    );
    assert!(matches!(
        exit,
        BlockResult::Exit(ExitReason::SimdFloatingPoint { .. })
    ));
    if let ArchRegState::X86_64(x86) = &unmasked.arch_regs {
        assert_eq!(x86.xmm[1], SENTINEL);
        assert_eq!(x86.mxcsr & 0x3F, 1);
    }

    for (invalid_masked, expected_status) in [(false, 1), (true, 1 | (1 << 5))] {
        let mut mixed = SmirContext::new_x86_64();
        if let ArchRegState::X86_64(x86) = &mut mixed.arch_regs {
            x86.xmm[1] = SENTINEL;
            set_f32_lanes(&mut x86.xmm[2], &[f32::NAN, 1.5, 0.0, 0.0]);
            x86.mxcsr = (0x1F80 & !(1 << 12)) & if invalid_masked { u32::MAX } else { !(1 << 7) };
        }
        let exit = execute_lifted_x86(
            &[0x62, 0xF5, 0x7D, 0x08, 0x68, 0xCA],
            &mut mixed,
            &mut FlatMemory::new(0x100),
        );
        assert!(matches!(
            exit,
            BlockResult::Exit(ExitReason::SimdFloatingPoint { .. })
        ));
        if let ArchRegState::X86_64(x86) = &mixed.arch_regs {
            assert_eq!(x86.xmm[1], SENTINEL);
            assert_eq!(x86.mxcsr & 0x3F, expected_status);
        }
    }

    let mut sae = SmirContext::new_x86_64();
    if let ArchRegState::X86_64(x86) = &mut sae.arch_regs {
        x86.xmm[1] = SENTINEL;
        set_f32_lanes(&mut x86.xmm[2], &[f32::NAN, f32::INFINITY, -129.0, 1.9]);
        x86.mxcsr = 0;
    }
    let exit = execute_lifted_x86(
        &[0x62, 0xF5, 0x7D, 0x18, 0x68, 0xCA],
        &mut sae,
        &mut FlatMemory::new(0x100),
    );
    assert!(matches!(exit, BlockResult::Exit(ExitReason::Halt)));
    if let ArchRegState::X86_64(x86) = &sae.arch_regs {
        assert_eq!(x86.mxcsr & 0x3F, 0);
        for (lane, expected) in [0, 0x7F, 0x80, 1].into_iter().enumerate() {
            assert_eq!(
                SmirInterpreter::get_lane(&x86.xmm[1], lane as u8, 32),
                expected
            );
        }
    }
}

#[test]
fn lifted_saturating_conversion_honors_daz_and_masked_memory_fault_suppression() {
    for (mxcsr, expected_status) in [(0x1F80, 1 << 5), (0x1F80 | (1 << 6), 0)] {
        let mut ctx = SmirContext::new_x86_64();
        if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
            set_f32_lanes(&mut x86.xmm[2], &[f32::from_bits(1), 0.0, 0.0, 0.0]);
            x86.mxcsr = mxcsr;
        }
        let exit = execute_lifted_x86(
            &[0x62, 0xF5, 0x7D, 0x08, 0x68, 0xCA],
            &mut ctx,
            &mut FlatMemory::new(0x100),
        );
        assert!(matches!(exit, BlockResult::Exit(ExitReason::Halt)));
        if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
            assert_eq!(SmirInterpreter::get_lane(&x86.xmm[1], 0, 32), 0);
            assert_eq!(x86.mxcsr & 0x3F, expected_status);
        }
    }

    let rax = VReg::Arch(ArchReg::X86(X86Reg::Rax));
    let mut ctx = SmirContext::new_x86_64();
    ctx.write_vreg(rax, 0x100);
    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.xmm[1] = SENTINEL;
        x86.k[2] = 0;
    }
    let exit = execute_lifted_x86(
        &[0x62, 0xF5, 0x7D, 0x1A, 0x68, 0x08],
        &mut ctx,
        &mut FlatMemory::new(0x100),
    );
    assert!(matches!(exit, BlockResult::Exit(ExitReason::Halt)));
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        assert_eq!(x86.xmm[1][0..2], SENTINEL[0..2]);
        assert!(x86.xmm[1][2..].iter().all(|word| *word == 0));
    }

    if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
        x86.xmm[1] = SENTINEL;
        x86.k[2] = 1;
    }
    let exit = execute_lifted_x86(
        &[0x62, 0xF5, 0x7D, 0x1A, 0x68, 0x08],
        &mut ctx,
        &mut FlatMemory::new(0x100),
    );
    assert!(matches!(
        exit,
        BlockResult::Exit(ExitReason::MemoryFault { write: false, .. })
    ));
    if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
        assert_eq!(x86.xmm[1], SENTINEL);
    }

    let mut bf16 = SmirContext::new_x86_64();
    bf16.write_vreg(rax, 0x100);
    if let ArchRegState::X86_64(x86) = &mut bf16.arch_regs {
        x86.xmm[1] = SENTINEL;
        x86.k[2] = 0;
    }
    let exit = execute_lifted_x86(
        &[0x62, 0xF5, 0x7F, 0x1A, 0x68, 0x08],
        &mut bf16,
        &mut FlatMemory::new(0x100),
    );
    assert!(matches!(exit, BlockResult::Exit(ExitReason::Halt)));
    if let ArchRegState::X86_64(x86) = &bf16.arch_regs {
        assert_eq!(x86.xmm[1][0..2], SENTINEL[0..2]);
        assert!(x86.xmm[1][2..].iter().all(|word| *word == 0));
    }
    if let ArchRegState::X86_64(x86) = &mut bf16.arch_regs {
        x86.xmm[1] = SENTINEL;
        x86.k[2] = 1;
    }
    let exit = execute_lifted_x86(
        &[0x62, 0xF5, 0x7F, 0x1A, 0x68, 0x08],
        &mut bf16,
        &mut FlatMemory::new(0x100),
    );
    assert!(matches!(
        exit,
        BlockResult::Exit(ExitReason::MemoryFault { write: false, .. })
    ));
    if let ArchRegState::X86_64(x86) = &bf16.arch_regs {
        assert_eq!(x86.xmm[1], SENTINEL);
    }

    let mut rounded = SmirContext::new_x86_64();
    rounded.write_vreg(rax, 0x40);
    if let ArchRegState::X86_64(x86) = &mut rounded.arch_regs {
        x86.mxcsr = 0x1F80 | (2 << 13);
    }
    let mut memory = FlatMemory::new(0x100);
    memory.write(0x40, &0.5f32.to_bits().to_le_bytes()).unwrap();
    let exit = execute_lifted_x86(
        &[0x62, 0xF5, 0x7D, 0x18, 0x6B, 0x08],
        &mut rounded,
        &mut memory,
    );
    assert!(matches!(exit, BlockResult::Exit(ExitReason::Halt)));
    if let ArchRegState::X86_64(x86) = &rounded.arch_regs {
        for lane in 0..4 {
            assert_eq!(SmirInterpreter::get_lane(&x86.xmm[1], lane, 32), 1);
        }
        assert_eq!(x86.mxcsr & 0x3F, 1 << 5);
        assert_eq!((x86.mxcsr >> 13) & 3, 2);
    }
}

#[test]
fn optimized_saturating_conversion_matches_o0_o1_o2() {
    use rax_smir::lift::x86_64::X86_64Lifter;
    use rax_smir::lift::{LiftContext, SmirLifter};
    use rax_smir::optimize::{OptLevel, optimize_function};

    let bytes = [0x62, 0xF5, 0x7D, 0x09, 0x68, 0xCA];
    let mut observed = Vec::new();
    for level in [OptLevel::O0, OptLevel::O1, OptLevel::O2] {
        let mut lifter = X86_64Lifter::strict();
        let mut lift_ctx = LiftContext::new(SourceArch::X86_64);
        let lifted = lifter.lift_insn(0x1000, &bytes, &mut lift_ctx).unwrap();
        let mut builder = FunctionBuilder::new(FunctionId(0), 0x1000);
        builder.set_terminator(Terminator::Trap {
            kind: TrapKind::Halt,
        });
        let mut function = builder.finish();
        function.blocks[0].ops = lifted.ops;
        optimize_function(&mut function, level);

        let mut ctx = SmirContext::new_x86_64();
        if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
            x86.xmm[1] = SENTINEL;
            set_f32_lanes(&mut x86.xmm[2], &[1.9, f32::NAN, 127.9, f32::INFINITY]);
            x86.k[1] = 0b0101;
            x86.mxcsr = 0x1F80;
        }
        let exit = SmirInterpreter::new().execute_block(
            &mut ctx,
            &mut FlatMemory::new(0x100),
            &function.blocks[0],
        );
        assert!(matches!(exit, BlockResult::Exit(ExitReason::Halt)));
        if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
            observed.push((x86.xmm[1], x86.mxcsr));
        }
    }
    assert_eq!(observed[0], observed[1]);
    assert_eq!(observed[0], observed[2]);
    assert_eq!(SmirInterpreter::get_lane(&observed[0].0, 0, 32), 1);
    assert_eq!(SmirInterpreter::get_lane(&observed[0].0, 2, 32), 0x7F);
    assert_eq!(observed[0].1 & 0x3F, 1 << 5);
}

#[test]
fn optimized_narrowing_and_widening_saturation_match_o0_o1_o2() {
    use rax_smir::lift::x86_64::X86_64Lifter;
    use rax_smir::lift::{LiftContext, SmirLifter};
    use rax_smir::optimize::{OptLevel, optimize_function};

    for (bytes, narrowing) in [
        (&[0x62, 0xF5, 0xFC, 0x08, 0x6D, 0xCA][..], true),
        (&[0x62, 0xF5, 0x7D, 0x28, 0x6D, 0xCA][..], false),
    ] {
        let mut observed = Vec::new();
        for level in [OptLevel::O0, OptLevel::O1, OptLevel::O2] {
            let mut lifter = X86_64Lifter::strict();
            let mut lift_ctx = LiftContext::new(SourceArch::X86_64);
            let lifted = lifter.lift_insn(0x1000, bytes, &mut lift_ctx).unwrap();
            let mut builder = FunctionBuilder::new(FunctionId(0), 0x1000);
            builder.set_terminator(Terminator::Trap {
                kind: TrapKind::Halt,
            });
            let mut function = builder.finish();
            function.blocks[0].ops = lifted.ops;
            optimize_function(&mut function, level);

            let mut ctx = SmirContext::new_x86_64();
            if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
                x86.xmm[1] = SENTINEL;
                if narrowing {
                    set_f64_lanes(&mut x86.xmm[2], &[-2_147_483_648.9, 2_147_483_648.0]);
                } else {
                    set_f32_lanes(&mut x86.xmm[2], &[-1.9, 1.9, f32::NAN, f32::INFINITY]);
                }
                x86.mxcsr = 0x1F80;
            }
            let exit = SmirInterpreter::new().execute_block(
                &mut ctx,
                &mut FlatMemory::new(0x100),
                &function.blocks[0],
            );
            assert!(matches!(exit, BlockResult::Exit(ExitReason::Halt)));
            let ArchRegState::X86_64(x86) = &ctx.arch_regs else {
                unreachable!()
            };
            observed.push((x86.xmm[1], x86.mxcsr));
        }
        assert_eq!(observed[0], observed[1]);
        assert_eq!(observed[0], observed[2]);
        assert_eq!(observed[0].1 & 0x3F, 1 | (1 << 5));
    }
}

#[test]
fn optimized_nontruncating_conversion_matches_o0_o1_o2() {
    use rax_smir::lift::x86_64::X86_64Lifter;
    use rax_smir::lift::{LiftContext, SmirLifter};
    use rax_smir::optimize::{OptLevel, optimize_function};

    let bytes = [0x62, 0xF5, 0x7D, 0x08, 0x69, 0xCA];
    let mut observed = Vec::new();
    for level in [OptLevel::O0, OptLevel::O1, OptLevel::O2] {
        let mut lifter = X86_64Lifter::strict();
        let mut lift_ctx = LiftContext::new(SourceArch::X86_64);
        let lifted = lifter.lift_insn(0x1000, &bytes, &mut lift_ctx).unwrap();
        let mut builder = FunctionBuilder::new(FunctionId(0), 0x1000);
        builder.set_terminator(Terminator::Trap {
            kind: TrapKind::Halt,
        });
        let mut function = builder.finish();
        function.blocks[0].ops = lifted.ops;
        optimize_function(&mut function, level);

        let mut ctx = SmirContext::new_x86_64();
        if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
            set_f32_lanes(&mut x86.xmm[2], &[-128.5, -1.5, 1.5, 127.25]);
            x86.mxcsr = 0x1F80 | (1 << 13);
        }
        let exit = SmirInterpreter::new().execute_block(
            &mut ctx,
            &mut FlatMemory::new(0x100),
            &function.blocks[0],
        );
        assert!(matches!(exit, BlockResult::Exit(ExitReason::Halt)));
        if let ArchRegState::X86_64(x86) = &ctx.arch_regs {
            observed.push((x86.xmm[1], x86.mxcsr));
        }
    }
    assert_eq!(observed[0], observed[1]);
    assert_eq!(observed[0], observed[2]);
    for (lane, expected) in [0x80, 0xFE, 1, 0x7F].into_iter().enumerate() {
        assert_eq!(
            SmirInterpreter::get_lane(&observed[0].0, lane as u8, 32),
            expected
        );
    }
    assert_eq!(observed[0].1 & 0x3F, 1 | (1 << 5));
}

#[test]
fn lifted_scalar_saturation_clamps_signed_unsigned_nan_and_infinity_exactly() {
    let rax = VReg::Arch(ArchReg::X86(X86Reg::Rax));
    for (bytes, elem, bits, expected, status) in [
        (
            &[0x62, 0xF5, 0x7E, 0x08, 0x6D, 0xC2][..],
            VecElementType::F32,
            u64::from(2.9f32.to_bits()),
            2,
            1 << 5,
        ),
        (
            &[0x62, 0xF5, 0x7E, 0x08, 0x6C, 0xC2][..],
            VecElementType::F32,
            u64::from((-1.0f32).to_bits()),
            0,
            1,
        ),
        (
            &[0x62, 0xF5, 0x7E, 0x08, 0x6C, 0xC2][..],
            VecElementType::F32,
            u64::from((-0.5f32).to_bits()),
            0,
            1 << 5,
        ),
        (
            &[0x62, 0xF5, 0x7F, 0x08, 0x6D, 0xC2][..],
            VecElementType::F64,
            2_147_483_647.9f64.to_bits(),
            0x7FFF_FFFF,
            1 << 5,
        ),
        (
            &[0x62, 0xF5, 0xFF, 0x08, 0x6D, 0xC2][..],
            VecElementType::F64,
            f64::INFINITY.to_bits(),
            i64::MAX as u64,
            1,
        ),
        (
            &[0x62, 0xF5, 0xFF, 0x08, 0x6D, 0xC2][..],
            VecElementType::F64,
            f64::NEG_INFINITY.to_bits(),
            i64::MIN as u64,
            1,
        ),
        (
            &[0x62, 0xF5, 0xFF, 0x08, 0x6C, 0xC2][..],
            VecElementType::F64,
            f64::NAN.to_bits(),
            0,
            1,
        ),
        (
            &[0x62, 0xF5, 0xFF, 0x08, 0x6C, 0xC2][..],
            VecElementType::F64,
            f64::INFINITY.to_bits(),
            u64::MAX,
            1,
        ),
    ] {
        let mut ctx = SmirContext::new_x86_64();
        if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
            SmirInterpreter::set_lane(&mut x86.xmm[2], 0, elem.bytes() * 8, bits);
            x86.mxcsr = 0x1F80;
        }
        ctx.write_vreg(rax, 0xFFFF_FFFF_FFFF_FFFF);
        let exit = execute_lifted_x86(bytes, &mut ctx, &mut FlatMemory::new(0x100));
        assert!(matches!(exit, BlockResult::Exit(ExitReason::Halt)));
        assert_eq!(ctx.read_vreg(rax), expected, "{bytes:02X?}");
        let ArchRegState::X86_64(x86) = &ctx.arch_regs else {
            unreachable!()
        };
        assert_eq!(x86.mxcsr & 0x3F, status, "{bytes:02X?}");
    }

    // W0 writes a 32-bit GPR and therefore clears the architectural upper half.
    let mut zero_extend = SmirContext::new_x86_64();
    if let ArchRegState::X86_64(x86) = &mut zero_extend.arch_regs {
        SmirInterpreter::set_lane(&mut x86.xmm[2], 0, 32, u64::from(7.0f32.to_bits()));
        x86.mxcsr = 0x1F80;
    }
    zero_extend.write_vreg(rax, u64::MAX);
    execute_lifted_x86(
        &[0x62, 0xF5, 0x7E, 0x08, 0x6D, 0xC2],
        &mut zero_extend,
        &mut FlatMemory::new(0x100),
    );
    assert_eq!(zero_extend.read_vreg(rax), 7);
}

#[test]
fn lifted_scalar_saturation_unmasked_exceptions_are_precise_and_sae_suppresses_them() {
    let rax = VReg::Arch(ArchReg::X86(X86Reg::Rax));
    for (name, bits, mxcsr, expected_status) in [
        (
            "invalid",
            u64::from(f32::NAN.to_bits()),
            0x1F80 & !(1 << 7),
            1,
        ),
        (
            "precision",
            u64::from(2.5f32.to_bits()),
            0x1F80 & !(1 << 12),
            1 << 5,
        ),
    ] {
        let mut ctx = SmirContext::new_x86_64();
        if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
            SmirInterpreter::set_lane(&mut x86.xmm[2], 0, 32, bits);
            x86.mxcsr = mxcsr;
        }
        ctx.write_vreg(rax, 0x0123_4567_89AB_CDEF);
        let exit = execute_lifted_x86(
            &[0x62, 0xF5, 0x7E, 0x08, 0x6D, 0xC2],
            &mut ctx,
            &mut FlatMemory::new(0x100),
        );
        assert!(
            matches!(
                exit,
                BlockResult::Exit(ExitReason::SimdFloatingPoint { .. })
            ),
            "{name}: {exit:?}"
        );
        assert_eq!(ctx.read_vreg(rax), 0x0123_4567_89AB_CDEF, "{name}");
        let ArchRegState::X86_64(x86) = &ctx.arch_regs else {
            unreachable!()
        };
        assert_eq!(
            x86.mxcsr & expected_status,
            expected_status,
            "{name}: MXCSR"
        );
    }

    let mut sae = SmirContext::new_x86_64();
    if let ArchRegState::X86_64(x86) = &mut sae.arch_regs {
        SmirInterpreter::set_lane(&mut x86.xmm[2], 0, 32, u64::from(f32::NAN.to_bits()));
        x86.mxcsr = (0x1F80 & !(1 << 7)) | (1 << 5);
    }
    sae.write_vreg(rax, u64::MAX);
    let exit = execute_lifted_x86(
        &[0x62, 0xF5, 0xFE, 0x18, 0x6D, 0xC2],
        &mut sae,
        &mut FlatMemory::new(0x100),
    );
    assert!(matches!(exit, BlockResult::Exit(ExitReason::Halt)));
    assert_eq!(sae.read_vreg(rax), 0);
    let ArchRegState::X86_64(x86) = &sae.arch_regs else {
        unreachable!()
    };
    assert_eq!(x86.mxcsr & 0x3F, 1 << 5, "SAE preserves prior status");
}

#[test]
fn lifted_scalar_saturation_honors_daz_apx_addresses_and_memory_fault_order() {
    let rax = VReg::Arch(ArchReg::X86(X86Reg::Rax));
    for (daz, expected_status) in [(false, 1 << 5), (true, 0)] {
        let mut ctx = SmirContext::new_x86_64();
        if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
            SmirInterpreter::set_lane(&mut x86.xmm[2], 0, 32, 1);
            x86.mxcsr = 0x1F80 | if daz { 1 << 6 } else { 0 };
        }
        execute_lifted_x86(
            &[0x62, 0xF5, 0x7E, 0x08, 0x6D, 0xC2],
            &mut ctx,
            &mut FlatMemory::new(0x100),
        );
        assert_eq!(ctx.read_vreg(rax), 0);
        let ArchRegState::X86_64(x86) = &ctx.arch_regs else {
            unreachable!()
        };
        assert_eq!(x86.mxcsr & 0x3F, expected_status);
    }

    let r31 = VReg::Arch(ArchReg::X86(X86Reg::R31));
    let mut memory = FlatMemory::new(0x400);
    memory
        .write(0x120, &123.75f32.to_bits().to_le_bytes())
        .unwrap();
    let mut extended = SmirContext::new_x86_64();
    if let ArchRegState::X86_64(x86) = &mut extended.arch_regs {
        x86.apx_enabled = true;
        x86.gpr[17] = 4;
        x86.gpr[18] = 0x100;
        x86.gpr[31] = u64::MAX;
        x86.mxcsr = 0x1F80;
    }
    let bytes = [0x62, 0x6D, 0x7A, 0x08, 0x6C, 0x7C, 0x8A, 0x04];
    let exit = execute_lifted_x86(&bytes, &mut extended, &mut memory);
    assert!(matches!(exit, BlockResult::Exit(ExitReason::Halt)));
    assert_eq!(extended.read_vreg(r31), 123);
    let ArchRegState::X86_64(x86) = &extended.arch_regs else {
        unreachable!()
    };
    assert_eq!(x86.mxcsr & 0x3F, 1 << 5);

    let mut no_apx = SmirContext::new_x86_64();
    if let ArchRegState::X86_64(x86) = &mut no_apx.arch_regs {
        x86.gpr[17] = 4;
        // The effective address is deliberately unmapped: APX #UD must win
        // before address generation or the memory read.
        x86.gpr[18] = 0x1000;
        x86.gpr[31] = 0x0123_4567_89AB_CDEF;
        x86.mxcsr = 0x1F80;
    }
    let exit = execute_lifted_x86(&bytes, &mut no_apx, &mut memory);
    assert!(matches!(
        exit,
        BlockResult::Exit(ExitReason::Undefined { .. })
    ));
    assert_eq!(no_apx.read_vreg(r31), 0x0123_4567_89AB_CDEF);

    let rcx = VReg::Arch(ArchReg::X86(X86Reg::Rcx));
    let mut fault = SmirContext::new_x86_64();
    fault.write_vreg(rax, 0x200);
    fault.write_vreg(rcx, 0x0123_4567_89AB_CDEF);
    if let ArchRegState::X86_64(x86) = &mut fault.arch_regs {
        x86.mxcsr = 0x1F80;
    }
    let exit = execute_lifted_x86(
        &[0x62, 0xF5, 0x7E, 0x08, 0x6D, 0x08],
        &mut fault,
        &mut FlatMemory::new(0x100),
    );
    assert!(matches!(
        exit,
        BlockResult::Exit(ExitReason::MemoryFault { write: false, .. })
    ));
    assert_eq!(fault.read_vreg(rcx), 0x0123_4567_89AB_CDEF);
    let ArchRegState::X86_64(x86) = &fault.arch_regs else {
        unreachable!()
    };
    assert_eq!(x86.mxcsr, 0x1F80);
}

#[test]
fn malformed_scalar_saturation_ir_fails_closed_without_committing() {
    let rax = VReg::Arch(ArchReg::X86(X86Reg::Rax));
    for (elem, int_width) in [
        (VecElementType::F16, OpWidth::W32),
        (VecElementType::F32, OpWidth::W16),
    ] {
        let mut builder = FunctionBuilder::new(FunctionId(0), 0x1000);
        builder.push_op(
            0x1000,
            OpKind::X86ScalarFpToIntSat {
                dst: rax,
                src: VReg::Arch(ArchReg::X86(X86Reg::Xmm(2))),
                elem,
                int_width,
                signed: true,
                suppress_exceptions: true,
            },
        );
        builder.set_terminator(Terminator::Trap {
            kind: TrapKind::Halt,
        });
        let function = builder.finish();
        let mut ctx = SmirContext::new_x86_64();
        ctx.write_vreg(rax, 0x0123_4567_89AB_CDEF);
        let exit = SmirInterpreter::new().execute_block(
            &mut ctx,
            &mut FlatMemory::new(0x100),
            &function.blocks[0],
        );
        assert!(matches!(
            exit,
            BlockResult::Exit(ExitReason::Undefined { .. })
        ));
        assert_eq!(ctx.read_vreg(rax), 0x0123_4567_89AB_CDEF);
    }
}

#[test]
fn optimized_scalar_saturation_matches_o0_o1_o2() {
    use rax_smir::lift::x86_64::X86_64Lifter;
    use rax_smir::lift::{LiftContext, SmirLifter};
    use rax_smir::optimize::{OptLevel, optimize_function};

    let bytes = [0x62, 0xF5, 0x7E, 0x08, 0x6D, 0xC2];
    let rax = VReg::Arch(ArchReg::X86(X86Reg::Rax));
    let mut observed = Vec::new();
    for level in [OptLevel::O0, OptLevel::O1, OptLevel::O2] {
        let mut lifter = X86_64Lifter::strict();
        let mut lift_ctx = LiftContext::new(SourceArch::X86_64);
        let lifted = lifter.lift_insn(0x1000, &bytes, &mut lift_ctx).unwrap();
        let mut builder = FunctionBuilder::new(FunctionId(0), 0x1000);
        builder.set_terminator(Terminator::Trap {
            kind: TrapKind::Halt,
        });
        let mut function = builder.finish();
        function.blocks[0].ops = lifted.ops;
        optimize_function(&mut function, level);

        let mut ctx = SmirContext::new_x86_64();
        if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
            SmirInterpreter::set_lane(&mut x86.xmm[2], 0, 32, u64::from(127.75f32.to_bits()));
            x86.mxcsr = 0x1F80;
        }
        let exit = SmirInterpreter::new().execute_block(
            &mut ctx,
            &mut FlatMemory::new(0x100),
            &function.blocks[0],
        );
        assert!(matches!(exit, BlockResult::Exit(ExitReason::Halt)));
        let ArchRegState::X86_64(x86) = &ctx.arch_regs else {
            unreachable!()
        };
        observed.push((ctx.read_vreg(rax), x86.mxcsr));
    }
    assert_eq!(observed[0], observed[1]);
    assert_eq!(observed[0], observed[2]);
    assert_eq!(observed[0], (127, 0x1FA0));
}
