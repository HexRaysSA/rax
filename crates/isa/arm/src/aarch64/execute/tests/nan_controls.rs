//! FPCR.DN and FPCR.AHP: default NaNs and the alternative half-precision format.
//!
//! The expectations follow FPProcessNaN, FPDefaultNaN and FPConvert of the Arm
//! ASL. LLVM 23 gave the instruction words.

use super::*;

/// Negative signaling NaNs with a payload that every narrower format keeps.
const SIGNALING_HALF: u64 = 0xfd00;
const SIGNALING_SINGLE: u64 = 0xffa0_0000;
const SIGNALING_DOUBLE: u64 = 0xfff4_0000_0000_0000;

/// `value` in every lane of `size` bytes.
fn in_every_lane(size: usize, value: u64) -> u128 {
    let lanes = 0..16 / size;
    lanes.fold(0, |all, lane| all | u128::from(value) << (8 * size * lane))
}

fn signaling_nan(size: usize) -> u64 {
    match size {
        2 => SIGNALING_HALF,
        4 => SIGNALING_SINGLE,
        _ => SIGNALING_DOUBLE,
    }
}

/// The state after `insn` with `first` in V1, `second` in V0 and V2, all lanes of
/// P0 active, and `fpcr`.
fn run(insn: u32, first: u128, second: u128, fpcr: u32) -> AArch64Cpu {
    let mut cpu = create_cpu_with_insn(insn);
    cpu.config.features |= ArmFeatures::FP16 | ArmFeatures::BF16;
    cpu.config.features |= ArmFeatures::SVE2 | ArmFeatures::SVE2P1;
    cpu.sysregs.el1.cpacr |= 0b11 << 16 | 0b11 << 20; // ZEN and FPEN
    cpu.set_sve_pred(0, 0xffff);
    cpu.v[0] = second;
    cpu.v[1] = first;
    cpu.v[2] = second;
    cpu.fpcr = fpcr;
    assert_eq!(cpu.step().unwrap(), CpuExit::Continue, "{insn:#010x}");
    cpu
}

/// Instruction word, bytes of a source element, bytes of a result element and
/// number of results.
const NAN_RESULTS: [(u32, usize, usize, usize); 23] = [
    (0x1e22_6820, 4, 4, 1), // fmaxnm s0, s1, s2
    (0x4e22_f420, 4, 4, 4), // fmax v0.4s, v1.4s, v2.4s
    (0x6ec2_3420, 2, 2, 4), // fminp v0.8h, v1.8h, v2.8h
    (0x1e64_4020, 8, 8, 1), // frintn d0, d1
    (0x6e79_9820, 2, 2, 8), // frintx v0.8h, v1.8h
    (0x6ee1_f820, 8, 8, 2), // fsqrt v0.2d, v1.2d
    (0x1ee1_c020, 2, 2, 1), // fsqrt h0, h1
    (0x5ea1_d820, 4, 4, 1), // frecpe s0, s1
    (0x6ef9_d820, 2, 2, 8), // frsqrte v0.8h, v1.8h
    (0x7ee1_d820, 8, 8, 1), // frsqrte d0, d1
    (0x4e62_fc20, 8, 8, 2), // frecps v0.2d, v1.2d, v2.2d
    (0x5ec2_3c20, 2, 2, 1), // frsqrts h0, h1, h2
    (0x5ea1_f820, 4, 4, 1), // frecpx s0, s1
    (0x5ef9_f820, 2, 2, 1), // frecpx h0, h1
    (0x1e22_c020, 4, 8, 1), // fcvt d0, s1
    (0x1e63_c020, 8, 2, 1), // fcvt h0, d1
    (0x0e61_6820, 8, 4, 2), // fcvtn v0.2s, v1.2d
    (0x7e61_6820, 8, 4, 1), // fcvtxn s0, d1
    (0x6e30_c820, 4, 4, 1), // fmaxnmv s0, v1.4s
    (0x4eb0_f820, 2, 2, 1), // fminv h0, v1.8h
    (0x7e30_c820, 4, 4, 1), // fmaxnmp s0, v1.2s
    (0x1e22_2820, 4, 4, 1), // fadd s0, s1, s2
    (0x658d_a020, 4, 4, 4), // fsqrt z0.s, p0/m, z1.s
];

#[test]
fn operations_give_the_default_nan_with_fpcr_dn() {
    for (insn, source, result, count) in NAN_RESULTS {
        let first = in_every_lane(source, signaling_nan(source));
        let (default_nan, sign) = match result {
            2 => (0x7e00, 1 << 15),
            4 => (0x7fc0_0000, 1 << 31),
            _ => (0x7ff8_0000_0000_0000, 1 << 63),
        };
        let lanes = |cpu: &AArch64Cpu| -> Vec<u64> {
            let mask = u64::MAX >> (64 - 8 * result);
            let lane = |lane: usize| (cpu.v[0] >> (8 * result * lane)) as u64 & mask;
            (0..count).map(lane).collect()
        };

        // The payload of the operand stays without the control.
        let propagated = run(insn, first, 0, 0);
        for nan in lanes(&propagated) {
            assert_eq!(nan & default_nan, default_nan, "{insn:#010x}: {nan:#x}");
            assert_ne!(nan & !sign, default_nan, "{insn:#010x}: {nan:#x}");
        }
        assert_eq!(propagated.fpsr, FPSR_IOC, "{insn:#010x}");

        let default = run(insn, first, 0, FPCR_DN);
        assert_eq!(lanes(&default), vec![default_nan; count], "{insn:#010x}");
        assert_eq!(default.fpsr, FPSR_IOC, "{insn:#010x}");
    }
}

#[test]
fn the_default_nan_is_negative_with_fpcr_ah() {
    for (insn, size, expected) in [
        (0x1e64_4020, 8, 0xfff8_0000_0000_0000), // frintn d0, d1
        (0x1ee1_c020, 2, 0xfe00),                // fsqrt h0, h1
        (0x5ea1_d820, 4, 0xffc0_0000),           // frecpe s0, s1
        (0x7ee1_d820, 8, 0xfff8_0000_0000_0000), // frsqrte d0, d1
        (0x5ec2_3c20, 2, 0xfe00),                // frsqrts h0, h1, h2
        (0x1e22_2820, 4, 0xffc0_0000),           // fadd s0, s1, s2
        (0x5ea1_f820, 4, 0xffc0_0000),           // frecpx s0, s1
    ] {
        let positive = signaling_nan(size) & !(1 << (8 * size - 1));
        let cpu = run(insn, in_every_lane(size, positive), 0, FPCR_DN | FPCR_AH);
        assert_eq!(cpu.v[0], expected, "{insn:#010x}");
    }
}

#[test]
fn sign_changes_comparisons_and_integers_ignore_fpcr_dn() {
    let single = in_every_lane(4, SIGNALING_SINGLE);
    for (insn, expected) in [
        (0x1e20_c020, 0x7fa0_0000), // fabs s0, s1
        (0x1e21_4020, 0x7fa0_0000), // fneg s0, s1
        (0x5e21_e420, 0),           // fcmeq s0, s1, s1
        (0x1e20_4020, 0xffa0_0000), // fmov s0, s1
        (0x5ea1_b820, 0),           // fcvtzs s0, s1
    ] {
        let cpu = run(insn, single, 0, FPCR_DN);
        assert_eq!(cpu.v[0], expected, "{insn:#010x}");
    }
    // An all-ones mask has the bits of a NaN.
    let equal = run(0x5e21_e420, in_every_lane(4, 0x3f80_0000), 0, FPCR_DN);
    assert_eq!(equal.v[0], 0xffff_ffff);
}

#[test]
fn bfloat16_conversions_give_the_default_nan() {
    const BFCVT: u32 = 0x1e63_4020; // bfcvt h0, s1
    const BFCVTN: u32 = 0x0ea1_6820; // bfcvtn v0.4h, v1.4s
    let single = in_every_lane(4, SIGNALING_SINGLE);
    for (insn, fpcr, expected) in [
        (BFCVT, 0, 0xffe0),
        (BFCVT, FPCR_DN, 0x7fc0),
        (BFCVT, FPCR_DN | FPCR_AH, 0xffc0),
        (BFCVTN, FPCR_DN, 0x7fc0_7fc0_7fc0_7fc0),
    ] {
        let cpu = run(insn, single, 0, fpcr);
        assert_eq!(cpu.v[0], expected, "{insn:#010x} with {fpcr:#x}");
    }
}

#[test]
fn conversions_to_alternative_half_have_no_infinities_or_nans() {
    const SINGLE_TO_HALF: u32 = 0x1e23_c020; // fcvt h0, s1
    const DOUBLE_TO_HALF: u32 = 0x1e63_c020; // fcvt h0, d1
    for (value, expected, status) in [
        (0x4780_0000, 0x7c00, 0),        // 2^16, which has exponent 31
        (0xc7c0_0000, 0xfe00, 0),        // -1.5 * 2^16
        (0x47ff_e000, 0x7fff, 0),        // the largest number, 131008
        (0x4800_0000, 0x7fff, FPSR_IOC), // 2^17 is too large
        (0xc800_0000, 0xffff, FPSR_IOC), // -2^17
        (0x7f80_0000, 0x7fff, FPSR_IOC), // infinity
        (0xff80_0000, 0xffff, FPSR_IOC), // -infinity
        (0x7fc0_0001, 0, FPSR_IOC),      // a quiet NaN
        (0xff80_0001, 0x8000, FPSR_IOC), // a negative signaling NaN
        (0x3f80_0001, 0x3c00, FPSR_IXC), // rounds to 1.0
        (0x477f_f000, 0x7c00, FPSR_IXC), // 65520 rounds to 65536
    ] {
        // The alternate handling of FEAT_AFP leaves these cases alone.
        for other in [0, FPCR_DN, FPCR_AH] {
            let cpu = run(SINGLE_TO_HALF, value.into(), 0, FPCR_AHP | other);
            assert_eq!((cpu.v[0], cpu.fpsr), (expected, status), "{value:#x}");
        }
        let wide = f64::from(f32::from_bits(value));
        if !wide.is_nan() {
            let cpu = run(DOUBLE_TO_HALF, wide.to_bits().into(), 0, FPCR_AHP);
            assert_eq!((cpu.v[0], cpu.fpsr), (expected, status), "{wide}");
        }
    }
}

#[test]
fn alternative_half_operands_are_numbers() {
    const HALF_TO_SINGLE: u32 = 0x1ee2_4020; // fcvt s0, h1
    const HALF_TO_DOUBLE: u32 = 0x1ee2_c020; // fcvt d0, h1
    const HALVES_TO_SINGLES: u32 = 0x0e21_7820; // fcvtl v0.4s, v1.4h

    // Exponent 31: 2^16, and -1.5 * 2^16, whose IEEE format is a NaN.
    for (half, single) in [(0x7c00, 0x4780_0000), (0xfe00, 0xc7c0_0000)] {
        let double = f64::from(f32::from_bits(single)).to_bits();
        let halves = in_every_lane(2, half);
        let singles = in_every_lane(4, single.into());
        for (insn, expected) in [
            (HALF_TO_SINGLE, single.into()),
            (HALF_TO_DOUBLE, double.into()),
            (HALVES_TO_SINGLES, singles),
        ] {
            for other in [0, FPCR_DN, FPCR_AH] {
                let cpu = run(insn, halves, 0, FPCR_AHP | other);
                assert_eq!((cpu.v[0], cpu.fpsr), (expected, 0), "{insn:#010x}");
            }
        }
    }
}

/// `FPConvertSVE()` clears AHP. An Apple M4 gives these results in streaming mode.
#[test]
fn sve_conversions_ignore_the_alternative_format() {
    let words = |value| in_every_lane(4, value);
    let doublewords = |value| in_every_lane(8, value);
    let infinity = f64::INFINITY.to_bits();
    for (insn, operand, expected) in [
        // fcvt z0.h, p0/m, z1.s, and z1.d, zero-extended to their containers
        (0x6588_a020, words(0x7f80_0000), words(0x7c00)),
        (0x65c8_a020, doublewords(infinity), doublewords(0x7c00)),
        // fcvtnt z0.h, p0/m, z1.s
        (0x6488_a020, words(0x7f80_0000), words(0x7c00_0000)),
        // fcvt z0.s, p0/m, z1.h, and z0.d
        (0x6589_a020, words(0x7c00), words(0x7f80_0000)),
        (0x65c9_a020, doublewords(0x7c00), doublewords(infinity)),
        // fcvtlt z0.s, p0/m, z1.h
        (0x6489_a020, words(0x7c00_0000), words(0x7f80_0000)),
    ] {
        for fpcr in [0, FPCR_AHP] {
            let cpu = run(insn, operand, 0, fpcr);
            let context = format!("{insn:#010x}, FPCR {fpcr:#x}");
            assert_eq!((cpu.v[0], cpu.fpsr), (expected, 0), "{context}");
        }
    }
}

#[test]
fn vector_conversions_write_alternative_half() {
    let numbers = in_every_lane(4, 0x4780_0000);
    // fcvtn v0.4h, v1.4s
    let vector = run(0x0e21_6820, numbers, 0, FPCR_AHP);
    assert_eq!((vector.v[0], vector.fpsr), (0x7c00_7c00_7c00_7c00, 0));
    // Half-precision arithmetic has infinities whatever FPCR.AHP is.
    let sum = run(0x1ee2_2820, 0x7bff, 0x7bff, FPCR_AHP); // fadd h0, h1, h2
    assert_eq!((sum.v[0], sum.fpsr), (0x7c00, FPSR_OFC | FPSR_IXC));
}
