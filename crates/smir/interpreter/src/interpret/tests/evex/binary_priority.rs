//! Cross-operation x86 SIMD NaN/denormal exception-priority tests.

use super::*;

type BinaryCore = fn(u64, u64, X86SimdFpFormat, FpRoundMode, u32) -> X86SimdFpResult;

#[test]
fn arithmetic_nan_precedence_suppresses_same_lane_denormal_status_for_every_core() {
    let cores: [(&str, BinaryCore); 4] = [
        ("add", SmirInterpreter::x86_simd_fp_add),
        ("sub", SmirInterpreter::x86_simd_fp_sub),
        ("mul", SmirInterpreter::x86_simd_fp_mul),
        ("div", SmirInterpreter::x86_simd_fp_div),
    ];
    let denormal = 1u64;
    let qnan = 0x7FC1_2345u64;
    let snan = 0x7F81_2345u64;
    let quieted_snan = 0x7FC1_2345u64;

    for (name, core) in cores {
        for mxcsr in [0x1F80, 0x1F80 | (1 << 6)] {
            for (nan, expected, invalid) in [(qnan, qnan, 0), (snan, quieted_snan, 1)] {
                let first_nan = core(
                    nan,
                    denormal,
                    X86_SIMD_F32,
                    FpRoundMode::RoundNearest,
                    mxcsr,
                );
                assert_eq!(first_nan.bits, expected, "{name} first NaN");
                assert_eq!(
                    first_nan.status, invalid,
                    "{name} first NaN must suppress src2 DE, MXCSR={mxcsr:#06X}"
                );

                let second_nan = core(
                    denormal,
                    nan,
                    X86_SIMD_F32,
                    FpRoundMode::RoundNearest,
                    mxcsr,
                );
                assert_eq!(second_nan.bits, expected, "{name} second NaN");
                assert_eq!(
                    second_nan.status, invalid,
                    "{name} second NaN must suppress src1 DE, MXCSR={mxcsr:#06X}"
                );
            }
        }
    }
}

#[test]
fn divide_by_zero_precedence_suppresses_same_lane_denormal_status() {
    for (format, denormals, zeroes, infinity, indefinite) in [
        (
            X86_SIMD_F32,
            [1u64, 0x8000_0001],
            [0u64, 0x8000_0000],
            0x7F80_0000u64,
            0xFFC0_0000u64,
        ),
        (
            X86_SIMD_F64,
            [1u64, 0x8000_0000_0000_0001],
            [0u64, 0x8000_0000_0000_0000],
            0x7FF0_0000_0000_0000u64,
            0xFFF8_0000_0000_0000u64,
        ),
    ] {
        let (sign, _, _, _) = SmirInterpreter::x86_simd_fp_masks(format);
        for denormal in denormals {
            for zero in zeroes {
                let result = SmirInterpreter::x86_simd_fp_div(
                    denormal,
                    zero,
                    format,
                    FpRoundMode::RoundNearest,
                    0x1F80,
                );
                assert_eq!(
                    result.bits,
                    ((denormal ^ zero) & sign) | infinity,
                    "masked #Z result"
                );
                assert_eq!(
                    result.status,
                    1 << 2,
                    "higher-priority #Z must suppress same-lane #D"
                );

                let daz = SmirInterpreter::x86_simd_fp_div(
                    denormal,
                    zero,
                    format,
                    FpRoundMode::RoundNearest,
                    0x1F80 | (1 << 6),
                );
                assert_eq!(
                    daz.bits, indefinite,
                    "DAZ changes denormal/zero to zero/zero"
                );
                assert_eq!(daz.status, 1, "DAZ zero/zero reports #I only");
            }
        }
    }
}

#[test]
fn minmax_nan_precedence_selects_src2_without_denormal_status() {
    for (format, denormals, nans) in [
        (
            X86_SIMD_F32,
            [1u64, 0x8000_0001],
            [0x7FC1_2345u64, 0x7F81_2345],
        ),
        (
            X86_SIMD_F64,
            [1u64, 0x8000_0000_0000_0001],
            [0x7FF8_2468_ACE0_1357u64, 0x7FF0_2468_ACE0_1357],
        ),
    ] {
        let (sign, _, _, _) = SmirInterpreter::x86_simd_fp_masks(format);
        for min in [true, false] {
            for daz in [false, true] {
                let mxcsr = 0x1F80 | (u32::from(daz) << 6);
                for denormal in denormals {
                    let selected_src2 = if daz { denormal & sign } else { denormal };
                    for nan in nans {
                        let first_nan =
                            SmirInterpreter::x86_simd_fp_min_max(nan, denormal, format, mxcsr, min);
                        assert_eq!(
                            first_nan.bits, selected_src2,
                            "MIN/MAX selects DAZ-transformed src2; DAZ={daz}"
                        );
                        assert_eq!(
                            first_nan.status, 1,
                            "MIN/MAX NaN must suppress src2 DE; DAZ={daz}"
                        );

                        let second_nan =
                            SmirInterpreter::x86_simd_fp_min_max(denormal, nan, format, mxcsr, min);
                        assert_eq!(second_nan.bits, nan, "MIN/MAX selects NaN src2");
                        assert_eq!(
                            second_nan.status, 1,
                            "MIN/MAX NaN must suppress src1 DE; DAZ={daz}"
                        );
                    }
                }
            }
        }
    }
}

/// Tables 11.2 to 11.7 of the AVX10.2 specification (361050-001) and figure 5.9.
#[test]
fn vminmax_follows_the_tables_of_the_specification() {
    const INVALID: u32 = 1;
    const DENORMAL: u32 = 2;
    const DAZ: u32 = 1 << 6;
    const ONE: u64 = 0x3F80_0000;
    const TWO: u64 = 0x4000_0000;
    const SIGN: u64 = 0x8000_0000;
    const QUIET: u64 = 0x7FC0_0001;
    const OTHER_QUIET: u64 = 0xFFC0_0002;
    const SIGNALING: u64 = 0x7F80_0003;
    const QUIETED: u64 = 0x7FC0_0003;
    const TINY: u64 = 5;
    // Operands, immediate, bits of MXCSR, result, exceptions. The immediate
    // selects the sign of the comparison result (0x04) unless a case says more.
    let cases: [(u64, u64, u8, u32, u64, u32); 28] = [
        (ONE, TWO, 0x04, 0, ONE, 0),
        (ONE, TWO, 0x05, 0, TWO, 0),
        (ONE, TWO | SIGN, 0x04, 0, TWO | SIGN, 0),
        (ONE, TWO | SIGN, 0x06, 0, ONE, 0),
        (ONE, TWO | SIGN, 0x07, 0, TWO | SIGN, 0),
        // Zeros and equal magnitudes of different sign.
        (0, SIGN, 0x04, 0, SIGN, 0),
        (SIGN, 0, 0x05, 0, 0, 0),
        (0, SIGN, 0x06, 0, SIGN, 0),
        (SIGN, 0, 0x07, 0, 0, 0),
        (ONE, ONE | SIGN, 0x06, 0, ONE | SIGN, 0),
        (ONE | SIGN, ONE, 0x07, 0, ONE, 0),
        // The sign of the first source, positive, and negative.
        (ONE | SIGN, TWO, 0x01, 0, TWO | SIGN, 0),
        (ONE, TWO | SIGN, 0x00, 0, TWO, 0),
        (ONE | SIGN, TWO, 0x08, 0, ONE, 0),
        (ONE, TWO, 0x0D, 0, TWO | SIGN, 0),
        // NaNs, which no sign control changes.
        (QUIET, ONE, 0x0C, 0, QUIET, 0),
        (ONE, OTHER_QUIET, 0x08, 0, OTHER_QUIET, 0),
        (QUIET, OTHER_QUIET, 0x10, 0, QUIET, 0),
        (QUIET, SIGNALING, 0x00, 0, QUIETED, INVALID),
        (QUIET, SIGNALING, 0x10, 0, QUIETED, INVALID),
        (SIGNALING, ONE, 0x00, 0, QUIETED, INVALID),
        // The number beside a NaN. The sign of the NaN is ignored.
        (OTHER_QUIET, ONE, 0x10, 0, ONE, 0),
        (SIGNALING, ONE, 0x1C, 0, ONE | SIGN, INVALID),
        (ONE | SIGN, SIGNALING, 0x18, 0, ONE, INVALID),
        // Denormals.
        (TINY, ONE, 0x04, 0, TINY, DENORMAL),
        (TINY | SIGN, ONE, 0x04, DAZ, SIGN, 0),
        (QUIET, TINY, 0x14, 0, TINY, 0),
        (ONE, TINY, 0x05, 0, ONE, DENORMAL),
    ];
    for (first, second, imm, control, bits, status) in cases {
        let result =
            SmirInterpreter::x86_simd_minmax(first, second, X86_SIMD_F32, 0x1F80 | control, imm);
        assert_eq!(
            (result.bits, result.status),
            (bits, status),
            "{first:#x} {second:#x} imm={imm:#x} control={control:#x}"
        );
    }
    // The FP16 forms ignore DAZ.
    let half = SmirInterpreter::x86_simd_minmax(5, 0x3C00, X86_SIMD_F16, 0x1F80 | DAZ, 0x04);
    assert_eq!((half.bits, half.status), (5, DENORMAL));
}

/// VMINMAXPS writes nothing when it raises an unmasked exception.
#[test]
fn vminmax_records_and_raises_exceptions() {
    // vminmaxps xmm1, xmm2, xmm3, 4
    let code = [0x62, 0xF3, 0x6D, 0x08, 0x52, 0xCB, 0x04];
    for (mxcsr, raises) in [(0x1F80, false), (0x1F00, true)] {
        let mut context = SmirContext::new_x86_64();
        if let ArchRegState::X86_64(x86) = &mut context.arch_regs {
            x86.xmm[1] = [7; 16];
            SmirInterpreter::set_lane(&mut x86.xmm[2], 0, 32, 0x7F80_0001);
            x86.mxcsr = mxcsr;
        }
        let exit = execute_lifted_x86(&code, &mut context, &mut FlatMemory::new(1));
        let ArchRegState::X86_64(x86) = &context.arch_regs else {
            unreachable!()
        };
        assert_eq!(x86.mxcsr, mxcsr | 1);
        if raises {
            assert!(matches!(
                exit,
                BlockResult::Exit(ExitReason::SimdFloatingPoint { .. })
            ));
            assert_eq!(x86.xmm[1], [7; 16]);
        } else {
            assert!(matches!(exit, BlockResult::Exit(ExitReason::Halt)));
            assert_eq!(SmirInterpreter::get_lane(&x86.xmm[1], 0, 32), 0x7FC0_0001);
        }
    }
}

#[test]
fn packed_arithmetic_nan_precedence_is_lane_local_when_status_is_aggregated() {
    let mut context = SmirContext::new_x86_64();
    if let ArchRegState::X86_64(x86) = &mut context.arch_regs {
        // Lane 0 returns QNaN and must suppress its same-lane denormal. Lane 1
        // has no NaN and independently contributes DE to the packed result.
        SmirInterpreter::set_lane(&mut x86.xmm[1], 0, 32, 0x7FC1_2345);
        SmirInterpreter::set_lane(&mut x86.xmm[2], 0, 32, 1);
        SmirInterpreter::set_lane(&mut x86.xmm[1], 1, 32, u64::from(1.0f32.to_bits()));
        SmirInterpreter::set_lane(&mut x86.xmm[2], 1, 32, 1);
        x86.mxcsr = 0x1F80;
    }

    let exit = execute_lifted_x86(&[0x0F, 0x59, 0xCA], &mut context, &mut FlatMemory::new(1));
    assert!(matches!(exit, BlockResult::Exit(ExitReason::Halt)));
    let ArchRegState::X86_64(x86) = &context.arch_regs else {
        unreachable!()
    };
    assert_eq!(SmirInterpreter::get_lane(&x86.xmm[1], 0, 32), 0x7FC1_2345);
    assert_eq!(x86.mxcsr & 0x3F, 1 << 1);
}
