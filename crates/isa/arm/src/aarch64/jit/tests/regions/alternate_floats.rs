//! The FPCR controls FIZ, AH and NEP of FEAT_AFP. The encoding sweeps of
//! `encodings.rs` compare every instruction with these controls as well.

use std::collections::BTreeSet;

use super::encodings::{Side, difference, run_region, setting};
use super::*;
#[cfg(target_arch = "aarch64")]
use crate::aarch64::execute::math::f64_to_fp16_bits_with_fpcr;
use crate::aarch64::execute::math::{FPCR_AH, FPCR_ALTERNATE, FPCR_NEP};
use crate::aarch64::jit::tests::walker::{Random, a64_encodings};
use rax_model_arm::aarch64::alternate_controls::uses_alternate_controls;

/// Where a scalar result gets its other elements from with FPCR.NEP set.
#[derive(Clone, Copy, Debug)]
enum Upper {
    Destination,
    First,
    Second,
    Addend,
    /// NEP does not apply to the instruction.
    Zero,
}

/// Scalar instructions `op v0, v1, v2, v3`, the bits of their results and the
/// register of the other elements, from the description of FPCR.NEP in Arm
/// DDI 0487.
const SCALARS: &[(u32, u32, Upper, &str)] = &[
    (0x1e22_2820, 32, Upper::First, "fadd s0, s1, s2"),
    (0x1e62_3820, 64, Upper::First, "fsub d0, d1, d2"),
    (0x1ee2_0820, 16, Upper::First, "fmul h0, h1, h2"),
    (0x1e62_8820, 64, Upper::First, "fnmul d0, d1, d2"),
    (0x1e22_1820, 32, Upper::First, "fdiv s0, s1, s2"),
    (0x1e62_4820, 64, Upper::First, "fmax d0, d1, d2"),
    (0x1e22_7820, 32, Upper::First, "fminnm s0, s1, s2"),
    (0x7ea2_d420, 32, Upper::First, "fabd s0, s1, s2"),
    (0x5e62_dc20, 64, Upper::First, "fmulx d0, d1, d2"),
    (0x5f82_9020, 32, Upper::First, "fmul s0, s1, v2.s[0]"),
    (0x7f82_9020, 32, Upper::First, "fmulx s0, s1, v2.s[0]"),
    (0x5e22_fc20, 32, Upper::First, "frecps s0, s1, s2"),
    (0x5ee2_fc20, 64, Upper::First, "frsqrts d0, d1, d2"),
    (0x1f02_0c20, 32, Upper::Addend, "fmadd s0, s1, s2, s3"),
    (0x1f42_8c20, 64, Upper::Addend, "fmsub d0, d1, d2, d3"),
    (0x1f22_0c20, 32, Upper::Addend, "fnmadd s0, s1, s2, s3"),
    (0x5f82_1020, 32, Upper::Destination, "fmla s0, s1, v2.s[0]"),
    (0x5fc2_5020, 64, Upper::Destination, "fmls d0, d1, v2.d[0]"),
    (0x5e22_e420, 32, Upper::Second, "fcmeq s0, s1, s2"),
    (0x7e62_e420, 64, Upper::Second, "fcmge d0, d1, d2"),
    (0x7ea2_ec20, 32, Upper::Second, "facgt s0, s1, s2"),
    (0x5ea0_d820, 32, Upper::Zero, "fcmeq s0, s1, #0.0"),
    (0x7ee0_c820, 64, Upper::Zero, "fcmge d0, d1, #0.0"),
    (0x1e60_c020, 64, Upper::Destination, "fabs d0, d1"),
    (0x1e21_4020, 32, Upper::Destination, "fneg s0, s1"),
    (0x1e61_c020, 64, Upper::Destination, "fsqrt d0, d1"),
    (0x1e22_c020, 64, Upper::Destination, "fcvt d0, s1"),
    (0x1e62_4020, 32, Upper::Destination, "fcvt s0, d1"),
    (0x1e23_c020, 16, Upper::Destination, "fcvt h0, s1"),
    (0x7e61_6820, 32, Upper::Destination, "fcvtxn s0, d1"),
    (0x1e24_4020, 32, Upper::Destination, "frintn s0, s1"),
    (0x1e67_4020, 64, Upper::Destination, "frintx d0, d1"),
    (0x5ea1_d820, 32, Upper::Destination, "frecpe s0, s1"),
    (0x7ee1_d820, 64, Upper::Destination, "frsqrte d0, d1"),
    (0x5ea1_f820, 32, Upper::Destination, "frecpx s0, s1"),
    (0x5ea1_b820, 32, Upper::Destination, "fcvtzs s0, s1"),
    (0x7e61_a820, 64, Upper::Destination, "fcvtnu d0, d1"),
    (0x5f21_fc20, 32, Upper::Destination, "fcvtzs s0, s1, #31"),
    (0x5e21_d820, 32, Upper::Destination, "scvtf s0, s1"),
    (0x7f41_e420, 64, Upper::Destination, "ucvtf d0, d1, #63"),
    (0x1e22_0020, 32, Upper::Destination, "scvtf s0, w1"),
    (0x9e63_0020, 64, Upper::Destination, "ucvtf d0, x1"),
    (0x9e02_c020, 32, Upper::Destination, "scvtf s0, x1, #16"),
    (0x1e20_4020, 32, Upper::Zero, "fmov s0, s1"),
    (0x1e62_0c20, 64, Upper::Zero, "fcsel d0, d1, d2, eq"),
    (0x1e27_0020, 32, Upper::Zero, "fmov s0, w1"),
    (0x7e30_d820, 32, Upper::Zero, "faddp s0, v1.2s"),
    (0x5e0c_0420, 32, Upper::Zero, "mov s0, v1.s[1]"),
    (0x6e30_f820, 32, Upper::Zero, "fmaxv s0, v1.4s"),
    (0x5ee2_8420, 64, Upper::Zero, "add d0, d1, d2"),
];

/// Run `check` as on this host, and as on an AArch64 host without FEAT_AFP.
pub(super) fn on_every_host(check: impl Fn()) {
    check();
    #[cfg(target_arch = "aarch64")]
    rax_smir::lower::aarch64::without_afp_for_test(check);
}

#[test]
fn scalar_results_keep_other_elements_with_nep() {
    on_every_host(compare_elements_above_scalar_results);
}

/// NEP has no effect in streaming mode (`IsMerging`, shared pseudocode of 2025-12).
fn compare_elements_above_scalar_results() {
    let mut sides = [true, false].map(|jit| Side::with_every_extension(Setup::at(1).sctlr, jit));
    for &(word, bits, upper, name) in SCALARS {
        for (nep, streaming) in [(0, 0), (FPCR_NEP, 0), (FPCR_NEP, 1)] {
            for side in &mut sides {
                side.prepare(word, 1, 0);
                let cpu = &mut side.cpu;
                cpu.restore_streaming_state(streaming, [0; 16]);
                cpu.fpcr = nep;
                cpu.set_x(1, 5);
                for register in 0..4 {
                    // 1 or another normal number of each size, and other elements.
                    let number = u128::from(1.5f64.to_bits()) | 0x3fc0_3e00;
                    let other = 0x0123_4567_89ab_cdef_u64.rotate_left(8 * u32::from(register));
                    cpu.set_simd(register, u128::from(other) << 64 | number);
                }
            }
            let [native, direct] = &mut sides;
            if direct.cpu.forbids_while_streaming(word) {
                continue;
            }
            let before = direct.cpu.v;
            let context = format!("{name}, FPCR {nep:#x}, SVCR {streaming}");
            let source = match upper {
                _ if nep == 0 || streaming != 0 => None,
                Upper::Destination => Some(0),
                Upper::First => Some(1),
                Upper::Second => Some(2),
                Upper::Addend => Some(3),
                Upper::Zero => None,
            };
            let expected = source.map_or(0, |source: usize| before[source] >> bits);
            let attempts = run_region(&mut native.cpu);
            assert_ne!(attempts, 0, "{context}: no region");
            assert_eq!(native.cpu.v[0] >> bits, expected, "{context}: native");
            for _ in 0..attempts {
                direct.cpu.step_system().unwrap();
            }
            assert_eq!(difference(native, direct), None, "{context}");
        }
    }
}

/// The bits of the fraction and the bias of the exponent.
fn format(bits: u32) -> (u32, u64) {
    match bits {
        16 => (10, 15),
        32 => (23, 127),
        _ => (52, 1023),
    }
}

/// Two operands and an addend whose product, quotient, sum or fused sum is next to
/// the smallest normal number. Each has a sign of its own.
fn operands_next_to_the_smallest_normal(random: &mut Random, bits: u32) -> [u64; 3] {
    let (fraction, bias) = format(bits);
    // This is the smallest normal number as well.
    let one = 1u64 << fraction;
    let number = |exponent: u64, significand: u64| {
        exponent << fraction | significand.clamp(one, 2 * one - 1) - one
    };
    let near = random.below(5) as i64 - 2;
    let significand = one + random.next() % one;
    let other = one + random.next() % one;
    let operands = match random.below(4) {
        0 => {
            let factor = (1u128 << (2 * fraction + 1)) / u128::from(significand);
            let exponent = 1 + random.below(bias - 1);
            let factor = (factor as u64).saturating_add_signed(near);
            [
                number(exponent, factor),
                number(bias - exponent, significand),
                0,
            ]
        }
        1 => {
            let exponent = bias + random.below(bias + 1);
            let dividend = significand.saturating_add_signed(near);
            [
                number(exponent + 1 - bias, dividend),
                number(exponent, significand),
                random.below(4),
            ]
        }
        2 => [one + random.below(4), 1 + random.below(4), random.below(4)],
        _ => {
            // The product is between an eighth and four units of a denormal number.
            let sum = bias - u64::from(fraction) - random.below(4);
            let exponent = 1 + random.below(sum - 1);
            [
                number(exponent, other),
                number(sum - exponent, significand),
                one.saturating_add_signed(near),
            ]
        }
    };
    operands.map(|operand| operand | random.below(2) << (bits - 1))
}

/// A number of `bits` bits next to the smallest normal number of `result` bits.
fn number_next_to_the_smallest_normal(random: &mut Random, bits: u32, result: u32) -> u64 {
    let (fraction, bias) = format(bits);
    let limit = bias + 1 - format(result).1;
    let distance = 1 << random.below(fraction.into());
    let number = (limit << fraction).wrapping_add_signed(random.pick(&[-distance, 0, distance]));
    number | random.below(2) << (bits - 1)
}

/// There, FZ, FZ16, FIZ, AH and the rounding mode decide whether a result is
/// denormal, flushed or inexact. On an AArch64 host with FEAT_AFP, the CPU of the
/// host is the reference.
#[test]
fn results_next_to_the_smallest_normal_number_match_the_interpreter() {
    on_every_host(compare_results_next_to_the_smallest_normal_number);
}

/// `op v0, v1, v2, v3` and the bits of an element.
const ARITHMETIC: &[(u32, u32, &str)] = &[
    (0x1e22_2820, 32, "fadd s0, s1, s2"),
    (0x1e62_3820, 64, "fsub d0, d1, d2"),
    (0x1e22_0820, 32, "fmul s0, s1, s2"),
    (0x1e62_0820, 64, "fmul d0, d1, d2"),
    (0x1ee2_0820, 16, "fmul h0, h1, h2"),
    (0x1e22_8820, 32, "fnmul s0, s1, s2"),
    (0x1e22_1820, 32, "fdiv s0, s1, s2"),
    (0x1e62_1820, 64, "fdiv d0, d1, d2"),
    (0x1ee2_1820, 16, "fdiv h0, h1, h2"),
    (0x1f02_0c20, 32, "fmadd s0, s1, s2, s3"),
    (0x1f42_8c20, 64, "fmsub d0, d1, d2, d3"),
    (0x1fe2_0c20, 16, "fnmadd h0, h1, h2, h3"),
    (0x1f22_8c20, 32, "fnmsub s0, s1, s2, s3"),
    (0x5e62_dc20, 64, "fmulx d0, d1, d2"),
    (0x5f82_1020, 32, "fmla s0, s1, v2.s[0]"),
    (0x4e22_d420, 32, "fadd v0.4s, v1.4s, v2.4s"),
    (0x6ea2_d420, 32, "fabd v0.4s, v1.4s, v2.4s"),
    (0x6e22_dc20, 32, "fmul v0.4s, v1.4s, v2.4s"),
    (0x6e62_dc20, 64, "fmul v0.2d, v1.2d, v2.2d"),
    (0x6e42_1c20, 16, "fmul v0.8h, v1.8h, v2.8h"),
    (0x6e22_fc20, 32, "fdiv v0.4s, v1.4s, v2.4s"),
    (0x6e62_fc20, 64, "fdiv v0.2d, v1.2d, v2.2d"),
    (0x6e42_3c20, 16, "fdiv v0.8h, v1.8h, v2.8h"),
    (0x4e22_cc20, 32, "fmla v0.4s, v1.4s, v2.4s"),
    (0x4ee2_cc20, 64, "fmls v0.2d, v1.2d, v2.2d"),
    (0x4e42_0c20, 16, "fmla v0.8h, v1.8h, v2.8h"),
    (0x6e22_d420, 32, "faddp v0.4s, v1.4s, v2.4s"),
];

fn compare_results_next_to_the_smallest_normal_number() {
    /// `op v0, v1`, the bits of the operand and those of the result.
    const CONVERSIONS: &[(u32, u32, u32, &str)] = &[
        (0x1e62_4020, 64, 32, "fcvt s0, d1"),
        (0x1e63_c020, 64, 16, "fcvt h0, d1"),
        (0x1e23_c020, 32, 16, "fcvt h0, s1"),
        (0x0e61_6820, 64, 32, "fcvtn v0.2s, v1.2d"),
        (0x0e21_6820, 32, 16, "fcvtn v0.4h, v1.4s"),
        (0x7e61_6820, 64, 32, "fcvtxn s0, d1"),
        (0x2e61_6820, 64, 32, "fcvtxn v0.2s, v1.2d"),
        // The exponent of BF16 is that of single precision.
        (0x1e63_4020, 32, 32, "bfcvt h0, s1"),
        (0x0ea1_6820, 32, 32, "bfcvtn v0.4h, v1.4s"),
    ];
    /// Operands and controls for each instruction, as a multiple of the words per
    /// encoding in the sweeps.
    const ROUNDS: u64 = 4;

    let mut sides = [true, false].map(|jit| Side::with_every_extension(Setup::at(1).sctlr, jit));
    let random = &mut Random(setting("RAX_A64_JIT_SWEEP_SEED", 0));
    let rounds = ROUNDS * setting("RAX_A64_JIT_SWEEP_WORDS", 10);
    let arithmetic = ARITHMETIC
        .iter()
        .map(|&(word, bits, name)| (word, bits, None, name));
    let conversions = CONVERSIONS
        .iter()
        .map(|&(word, bits, result, name)| (word, bits, Some(result), name));
    for (word, bits, result, name) in arithmetic.chain(conversions) {
        for _ in 0..rounds {
            let mut registers = [0u128; 3];
            for shift in (0..128).step_by(bits as usize) {
                let elements = match result {
                    Some(result) => [number_next_to_the_smallest_normal(random, bits, result); 3],
                    None => operands_next_to_the_smallest_normal(random, bits),
                };
                for (register, element) in registers.iter_mut().zip(elements) {
                    *register |= u128::from(element) << shift;
                }
            }
            let [first, second, addend] = registers;
            let flush = random.pick(&[0, 1 << 19, 1 << 24, 1 << 24 | 1 << 19]);
            let fpcr = flush | random.below(4) << 22 | random.below(u64::from(FPCR_ALTERNATE) + 1);
            for side in &mut sides {
                side.prepare(word, 1, 0);
                side.cpu.fpcr = fpcr as u32;
                side.cpu.fpsr = 0;
                for (register, value) in [addend, first, second, addend].into_iter().enumerate() {
                    side.cpu.set_simd(register as u8, value);
                }
            }
            let context = format!("{name}, {first:#x}, {second:#x}, {addend:#x}, FPCR {fpcr:#x}");
            assert_same_result(&mut sides, &context);
        }
    }
}

/// A host without FEAT_AFP computes with operands in a certain range itself. Its
/// limits are powers of two between those of the type.
#[test]
fn operands_at_the_limits_of_their_ranges_match_the_interpreter() {
    on_every_host(compare_operands_at_the_limits_of_their_ranges);
}

fn compare_operands_at_the_limits_of_their_ranges() {
    /// More of `op v0, v1, v2, v3`, with one or two sources.
    const OTHERS: &[(u32, u32, &str)] = &[
        (0x1e61_c020, 64, "fsqrt d0, d1"),
        (0x4e22_f420, 32, "fmax v0.4s, v1.4s, v2.4s"),
        (0x1ee2_5820, 16, "fmin h0, h1, h2"),
        (0x4e22_c420, 32, "fmaxnm v0.4s, v1.4s, v2.4s"),
        (0x4e22_fc20, 32, "frecps v0.4s, v1.4s, v2.4s"),
        (0x5ee2_fc20, 64, "frsqrts d0, d1, d2"),
        (0x4e42_3c20, 16, "frecps v0.8h, v1.8h, v2.8h"),
        (0x4ea1_d820, 32, "frecpe v0.4s, v1.4s"),
        (0x6ee1_d820, 64, "frsqrte v0.2d, v1.2d"),
        (0x5ef9_d820, 16, "frecpe h0, h1"),
        (0x5ee1_f820, 64, "frecpx d0, d1"),
        (0x1e23_c020, 32, "fcvt h0, s1"),
        (0x1e62_4020, 64, "fcvt s0, d1"),
        (0x1e27_4020, 32, "frintx s0, s1"),
        (0x6e30_f820, 32, "fmaxv s0, v1.4s"),
        (0x4ee0_f820, 64, "fabs v0.2d, v1.2d"),
        (0x6582_0020, 32, "fadd z0.s, z1.s, z2.s"),
        (0x65cd_8020, 64, "fdiv z0.d, p0/m, z0.d, z1.d"),
        (0x65a2_0020, 32, "fmla z0.s, p0/m, z1.s, z2.s"),
        (0x65a2_8020, 32, "fmad z0.s, p0/m, z1.s, z2.s"),
        (0x6582_0c20, 32, "ftsmul z0.s, z1.s, z2.s"),
        (0x6591_8020, 32, "ftmad z0.s, z0.s, z1.s, #1"),
        (0x65c4_2020, 64, "fmaxnmv d0, p0, z1.d"),
        (0x6580_2020, 32, "faddv s0, p0, z1.s"),
        (0x65c9_8020, 64, "fscale z0.d, p0/m, z0.d, z1.d"),
        (0x64a2_e420, 32, "fmmla z0.s, z1.s, z2.s"),
    ];
    /// Operands and controls for each instruction, as a multiple of the words per
    /// encoding in the sweeps.
    const ROUNDS: u64 = 16;

    /// Zero, or a number next to the limit of a range.
    fn element(random: &mut Random, bits: u32) -> u64 {
        let (fraction, bias) = format(bits);
        let (fraction, least) = (i64::from(fraction), 1 - bias as i64);
        if random.below(8) == 0 {
            return random.below(2) << (bits - 1);
        }
        let limit = random.pick(&[
            least,
            least + fraction,
            least / 2,
            (least + fraction + 1).div_euclid(2),
            (least + 2 * fraction + 1).div_euclid(2),
            0,
            -least / 2,
            -least - 4,
            -least,
        ]);
        let exponent = (limit + random.below(3) as i64 - 1 - least + 1).max(0) as u64;
        let last = (1u64 << fraction) - 1;
        let digits = random.pick(&[0, 0, 1, last / 2, last - 1, last]);
        let sign = random.below(2) << (bits - 1);
        sign | exponent.min(2 * bias) << fraction | digits
    }

    let mut sides = [true, false].map(|jit| Side::with_every_extension(Setup::at(1).sctlr, jit));
    let random = &mut Random(setting("RAX_A64_JIT_SWEEP_SEED", 0));
    let rounds = ROUNDS * setting("RAX_A64_JIT_SWEEP_WORDS", 10);
    for &(word, bits, name) in ARITHMETIC.iter().chain(OTHERS) {
        for round in 0..rounds {
            let mut registers = [0u128; 4];
            for register in &mut registers {
                let shifts = (0..128).step_by(bits as usize);
                *register = shifts.fold(0, |register, shift| {
                    register | u128::from(element(random, bits)) << shift
                });
            }
            let flush = random.pick(&[0, 1 << 19, 1 << 24, 1 << 24 | 1 << 19]);
            let default_nan = random.below(2) << 25;
            let alternate = 1 + random.below(FPCR_ALTERNATE.into());
            let fpcr = (flush | default_nan | random.below(4) << 22 | alternate) as u32;
            for side in &mut sides {
                side.prepare(word, 1, round);
                side.cpu.restore_streaming_state(0, [0; 16]);
                side.cpu.fpcr = fpcr;
                side.cpu.fpsr = 0;
                for (register, value) in registers.into_iter().enumerate() {
                    side.cpu.set_simd(register as u8, value);
                }
            }
            let context = format!("{name}, {registers:#x?}, FPCR {fpcr:#x}");
            assert_same_result(&mut sides, &context);
        }
    }
}

/// Without FEAT_AFP, the CPU executes an instruction only for operands that the
/// controls can matter for.
#[cfg(target_arch = "aarch64")]
#[test]
fn ordinary_operands_need_no_host_with_alternate_controls() {
    /// The number in all elements.
    fn vector(bits: u32, number: f64) -> u128 {
        let element = match bits {
            16 => f64_to_fp16_bits_with_fpcr(number, 0).into(),
            32 => u64::from((number as f32).to_bits()),
            _ => number.to_bits(),
        };
        let shifts = (0..128).step_by(bits as usize);
        shifts.fold(0, |vector, shift| vector | u128::from(element) << shift)
    }

    rax_smir::lower::aarch64::without_afp_for_test(|| {
        let mut side = Side::with_every_extension(Setup::at(1).sctlr, true);
        for &(word, bits, name) in ARITHMETIC {
            // A divisor is not zero.
            for (first, second, helped) in [
                (1.5, -0.75, false),
                (0.0, 3.0, false),
                (f64::NAN, 1.0, true),
                (2.0, f64::INFINITY, true),
            ] {
                side.prepare(word, 1, 0);
                side.cpu.fpcr = FPCR_ALTERNATE;
                side.cpu.jit.stats = Some(Box::new(Aarch64JitStats::new(false)));
                for (register, number) in [first, first, second, first].into_iter().enumerate() {
                    side.cpu.set_simd(register as u8, vector(bits, number));
                }
                assert_ne!(run_region(&mut side.cpu), 0, "{name}: no region");
                let stats = side.cpu.jit.stats.as_ref().unwrap();
                let context = format!("{name}, {first} and {second}");
                assert_eq!(stats.helped_instructions != 0, helped, "{context}");
            }
        }
    });
}

/// Run the word at the PC of both sides, which ends the region, and compare them.
fn assert_same_result([native, direct]: &mut [Side; 2], context: &str) {
    let attempts = run_region(&mut native.cpu);
    assert_ne!(attempts, 0, "{context}: no region");
    for _ in 0..attempts {
        direct.cpu.step_system().unwrap();
    }
    assert_eq!(difference(native, direct), None, "{context}");
}

/// A host with FEAT_RPRES has estimates of 12 bits with AH. This CPU does not have
/// the extension.
#[test]
fn estimates_of_singles_have_eight_bits_with_ah() {
    const FRACTION: u32 = 23;
    const ESTIMATE: u32 = 8;
    let words = [
        (0x4ea1_d820, "frecpe v0.4s, v1.4s"),
        (0x6ea1_d820, "frsqrte v0.4s, v1.4s"),
        (0x5ea1_d820, "frecpe s0, s1"),
        (0x7ea1_d820, "frsqrte s0, s1"),
        (0x658e_3020, "frecpe z0.s, z1.s"),
        (0x658f_3020, "frsqrte z0.s, z1.s"),
    ];
    let mut sides = [true, false].map(|jit| Side::with_every_extension(Setup::at(1).sctlr, jit));
    let random = &mut Random(setting("RAX_A64_JIT_SWEEP_SEED", 0));
    // The estimate depends on the upper bits of the fraction, and that of a square
    // root on the lowest bit of the exponent.
    for index in 0..1u32 << (ESTIMATE + 1) {
        let mut operand = 0;
        for lane in 0..4 {
            let step = index.wrapping_add(lane * 0x41) & 0x1ff;
            let exponent_and_sign = (random.next() as u32 & 0xff) << (FRACTION + 1);
            let dropped = random.pick(&[0, 1, 0x7fff]) as u32;
            let element = exponent_and_sign | step << (FRACTION - ESTIMATE) | dropped;
            operand |= u128::from(element) << (32 * lane);
        }
        for (word, name) in words {
            let fpcr = FPCR_AH | random.below(8) as u32 | (random.below(4) as u32) << 24;
            for side in &mut sides {
                side.prepare(word, 1, index.into());
                side.cpu.restore_streaming_state(0, [0; 16]);
                side.cpu.fpcr = fpcr;
                side.cpu.set_simd(1, operand);
            }
            assert_same_result(&mut sides, &format!("{name}, {operand:#x}, FPCR {fpcr:#x}"));
            let result = sides[1].cpu.get_simd(0) as u32;
            let is_normal = (1..255).contains(&(result >> FRACTION & 0xff));
            assert!(!is_normal || result & 0x7fff == 0, "{name}: {result:#x}");
        }
    }
}

/// Instructions whose native code differs with FIZ, AH or NEP, for operands at the
/// limits of each type.
#[test]
fn sequences_follow_alternate_controls() {
    on_every_host(compare_sequences_with_alternate_controls);
}

fn compare_sequences_with_alternate_controls() {
    /// `op z0, p0/m, z1, z2` or its scalar form, and the bits of an operand.
    const WORDS: &[(u32, u32, &str)] = &[
        (0x6549_8020, 16, "fscale z0.h, p0/m, z0.h, z1.h"),
        (0x6589_8020, 32, "fscale z0.s, p0/m, z0.s, z1.s"),
        (0x65c9_8020, 64, "fscale z0.d, p0/m, z0.d, z1.d"),
        (0x6482_2020, 32, "fcmla z0.s, p0/m, z1.s, z2.s, #90"),
        (0x6482_4020, 32, "fcmla z0.s, p0/m, z1.s, z2.s, #180"),
        (0x6442_6020, 16, "fcmla z0.h, p0/m, z1.h, z2.h, #270"),
        (0x64c2_2020, 64, "fcmla z0.d, p0/m, z1.d, z2.d, #90"),
        (0x65dc_a020, 32, "fcvtzs z0.d, p0/m, z1.s"),
        (0x65dd_a020, 32, "fcvtzu z0.d, p0/m, z1.s"),
        (0x65d4_a020, 64, "scvtf z0.s, p0/m, z1.d"),
        (0x65d5_a020, 64, "ucvtf z0.s, p0/m, z1.d"),
        (0x6554_a020, 32, "scvtf z0.h, p0/m, z1.s"),
        (0x6556_a020, 64, "scvtf z0.h, p0/m, z1.d"),
        (0x65c8_a020, 64, "fcvt z0.h, p0/m, z1.d"),
        (0x65ca_a020, 64, "fcvt z0.s, p0/m, z1.d"),
        (0x6588_a020, 32, "fcvt z0.h, p0/m, z1.s"),
        (0x65c9_a020, 16, "fcvt z0.d, p0/m, z1.h"),
        (0x6589_a020, 16, "fcvt z0.s, p0/m, z1.h"),
        (0x65cb_a020, 32, "fcvt z0.d, p0/m, z1.s"),
        (0x6558_2020, 16, "fadda h0, p0, h0, z1.h"),
        (0x6598_2020, 32, "fadda s0, p0, s0, z1.s"),
        (0x65d8_2020, 64, "fadda d0, p0, d0, z1.d"),
        (0x658c_a020, 32, "frecpx z0.s, p0/m, z1.s"),
        (0x5ea1_f820, 32, "frecpx s0, s1"),
        (0x1e63_c020, 64, "fcvt h0, d1"),
        (0x1e23_c020, 32, "fcvt h0, s1"),
        (0x1ee2_c020, 16, "fcvt d0, h1"),
        (0x1ee2_4020, 16, "fcvt s0, h1"),
    ];
    /// Operands and controls for each instruction, as a multiple of the words per
    /// encoding in the sweeps.
    const ROUNDS: u64 = 8;

    /// A number at one of the limits of its type, a NaN or a small integer.
    fn element(random: &mut Random, bits: u32) -> u64 {
        let (fraction, bias) = format(bits);
        let infinity = (2 * bias + 1) << fraction;
        let quiet = 1 << (fraction - 1);
        let near = random.below(4);
        let magnitude = match random.below(8) {
            0 => near,
            1 => (1 << fraction) - near,
            2 => (1 << fraction) + near,
            3 => infinity - near,
            4 => infinity | near,
            5 => infinity | quiet | near,
            6 => (bias + random.below(5) - 2) << fraction | near << (fraction - 2),
            // For FSCALE, a distance between two of these numbers.
            _ => bias * near + random.below(5),
        };
        if random.below(2) == 0 {
            magnitude
        } else if random.below(2) == 0 {
            magnitude | 1 << (bits - 1)
        } else {
            magnitude.wrapping_neg() & (u64::MAX >> (64 - bits))
        }
    }

    let mut sides = [true, false].map(|jit| Side::with_every_extension(Setup::at(1).sctlr, jit));
    let random = &mut Random(setting("RAX_A64_JIT_SWEEP_SEED", 0));
    let rounds = ROUNDS * setting("RAX_A64_JIT_SWEEP_WORDS", 10);
    for &(word, bits, name) in WORDS {
        for round in 0..rounds {
            let registers: [u128; 3] = std::array::from_fn(|_| {
                (0..128).step_by(bits as usize).fold(0, |register, shift| {
                    register | u128::from(element(random, bits)) << shift
                })
            });
            let flush = random.pick(&[0, 1 << 19, 1 << 24, 1 << 24 | 1 << 19]);
            let default_nan = random.below(2) << 25;
            let alternate = 1 + random.below(FPCR_ALTERNATE.into());
            let fpcr = (flush | default_nan | random.below(4) << 22 | alternate) as u32;
            for side in &mut sides {
                side.prepare(word, 1, round);
                side.cpu.restore_streaming_state(0, [0; 16]);
                side.cpu.fpcr = fpcr;
                side.cpu.fpsr = 0;
                for (register, value) in registers.into_iter().enumerate() {
                    side.cpu.set_simd(register as u8, value);
                }
            }
            let context = format!("{name}, {registers:#x?}, FPCR {fpcr:#x}");
            assert_same_result(&mut sides, &context);
        }
    }
}

/// Native code ignores the controls for the other instructions.
#[test]
fn every_instruction_that_changes_with_the_controls_is_known() {
    /// Words per encoding.
    const WORDS: u64 = 40;

    let mut sides = [0, 1].map(|_| Side::with_every_extension(Setup::at(1).sctlr, false));
    let random = &mut Random(0xaf9);
    let mut unknown = BTreeSet::new();
    let mut changed = BTreeSet::new();
    for encoding in a64_encodings() {
        for _ in 0..WORDS {
            let word = encoding.word(random);
            let is_vector = matches!(word >> 25 & 15, 0b0010 | 0b0111 | 0b1111);
            if !is_vector {
                continue;
            }
            let seed = random.next();
            let controls = 1 + random.below(FPCR_ALTERNATE.into()) as u32;
            for (side, alternate) in sides.iter_mut().zip([0, controls]) {
                side.prepare(word, 1, seed);
                side.cpu.fpcr = side.cpu.fpcr & !FPCR_ALTERNATE | alternate;
                side.cpu.step_system().unwrap();
                side.cpu.fpcr &= !FPCR_ALTERNATE;
            }
            let [ordinary, alternate] = &sides;
            if difference(ordinary, alternate).is_none() {
                continue;
            }
            changed.insert(encoding.name.clone());
            if !uses_alternate_controls(word) {
                unknown.insert(format!("{} ({word:#010x})", encoding.name));
            }
        }
    }
    assert!(unknown.is_empty(), "{unknown:#?}");
    assert!(
        changed.len() >= 200,
        "only {} encodings change",
        changed.len()
    );
}
