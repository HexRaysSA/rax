//! Comparison of native VFP and Advanced SIMD data processing with the
//! interpreter.
//!
//! The register file holds operands at the boundaries of every element
//! format, because random bits rarely reach the special cases of
//! floating-point arithmetic and saturation.

use super::differential::{Random, check, interpret, randomize};
use super::env::{CODE, TestEnv};
use crate::aarch32::jit::{RegionEnv, Step};
use rax_core::guest::Aarch32Isa;
use rax_model_arm::aarch32::profile::Aarch32CoreProfile;
use rax_model_arm::decoder::{Decoder, Mnemonic};

/// The exponent and fraction sizes of a floating-point format.
#[derive(Clone, Copy)]
pub(super) struct Format {
    exponent_bits: u32,
    fraction_bits: u32,
}

pub(super) const HALF: Format = Format {
    exponent_bits: 5,
    fraction_bits: 10,
};
pub(super) const BRAIN: Format = Format {
    exponent_bits: 8,
    fraction_bits: 7,
};
pub(super) const SINGLE: Format = Format {
    exponent_bits: 8,
    fraction_bits: 23,
};
const DOUBLE: Format = Format {
    exponent_bits: 11,
    fraction_bits: 52,
};

impl Format {
    fn bits(self) -> u32 {
        1 + self.exponent_bits + self.fraction_bits
    }

    /// A value of a random class with a random sign.
    pub(super) fn value(self, random: &mut Random) -> u64 {
        let bias = (1u64 << (self.exponent_bits - 1)) - 1;
        let special = bias * 2 + 1;
        let fraction_mask = (1u64 << self.fraction_bits) - 1;
        let quiet = 1u64 << (self.fraction_bits - 1);
        let near = |random: &mut Random, center: u64, spread: u32| {
            (center + u64::from(random.below(2 * spread + 1)))
                .saturating_sub(u64::from(spread))
                .min(special - 1)
        };
        let fraction = match random.below(4) {
            0 => 0,
            1 => fraction_mask,
            2 => 1 << random.below(self.fraction_bits),
            _ => random.next() & fraction_mask,
        };
        let (exponent, fraction) = match random.below(14) {
            0 => (0, 0),
            1 => (0, fraction),
            2 => (special, 0),
            3 => (special, quiet | fraction),
            4 => (special, (fraction & !quiet).max(1)),
            5 => (special - 1, fraction),
            6 => (1, fraction),
            // The limits of the integer types.
            7 => (near(random, bias + 15, 2), fraction),
            8 => (near(random, bias + 31, 2), fraction),
            // Halves and small integers.
            9 => (near(random, bias, 3), fraction),
            // Products and quotients at the limits of the exponent.
            10 => (near(random, bias / 2 + 1, 2), fraction),
            11 => (near(random, bias / 2 * 3, 2), fraction),
            _ => (near(random, bias, 14), fraction),
        };
        let sign = random.next() & 1;
        sign << (self.bits() - 1) | exponent << self.fraction_bits | fraction
    }
}

/// A doubleword of elements of `bits` bits.
pub(super) fn fill(bits: u32, value: &mut dyn FnMut() -> u64) -> u64 {
    let mask = u64::MAX >> (64 - bits);
    (0..64 / bits).fold(0, |word, index| word | (value() & mask) << (index * bits))
}

/// A doubleword of elements of one type.
pub(super) fn elements(random: &mut Random) -> u64 {
    match random.below(8) {
        0 => random.next(),
        1..=3 => {
            // Integers at the limits of their size.
            let bits = 8 << random.below(4);
            fill(bits, &mut || {
                let limit = 1u64 << (bits - 1);
                let distance = u64::from(random.below(3));
                match random.below(4) {
                    0 => distance,
                    1 => limit.wrapping_add(distance).wrapping_sub(1),
                    2 => 0u64.wrapping_sub(distance),
                    _ => random.next(),
                }
            })
        }
        4 => fill(16, &mut || HALF.value(random)),
        5 | 6 => fill(32, &mut || SINGLE.value(random)),
        _ => DOUBLE.value(random),
    }
}

/// A data-processing word of either extension. Most random words of the
/// encoding space are valid.
pub(super) fn word(random: &mut Random) -> u32 {
    let word = random.word();
    match random.below(8) {
        // Scalar VFP, conditional and unconditional.
        0..=2 => 0xee00_0800 | word & 0x00ff_f3ef,
        3 => 0xfe00_0800 | word & 0x00ff_f3ef,
        // Two registers miscellaneous.
        4 => 0xf3b0_0000 | word & 0x004f_ffef,
        // Shifts and constants.
        5 => 0xf280_0010 | word & 0x017f_ffff,
        _ => 0xf200_0000 | word & 0x01ff_ffff,
    }
}

/// The T32 encoding, with its first halfword in the lower bits, of a VFP or
/// Advanced SIMD data-processing word for A32.
pub(super) fn thumb_vector(word: u32) -> u32 {
    let first = match word >> 24 {
        0xf2 => 0xef00,
        0xf3 => 0xff00,
        _ => word >> 16 & 0xff00,
    };
    word << 16 | first | word >> 16 & 0xff
}

/// A CPU with boundary values in the extension registers.
pub(super) fn start(profile: Aarch32CoreProfile, random: &mut Random) -> TestEnv {
    let mut env = TestEnv::with_profile(profile);
    if profile.isa == Aarch32Isa::V8A32 {
        env.enable_extensions();
    }
    randomize(&mut env, random);
    let doubles = if env.cpu.vfp.mvfr0 & 15 == 2 { 32 } else { 16 };
    for register in &mut env.cpu.vfp.dregs[..doubles] {
        *register = elements(random);
    }
    let control = match random.below(3) {
        0 => 0,
        1 => 0x0300_0000,
        _ => random.word() & 0x07c8_0000,
    };
    let status = match random.below(4) {
        0 => random.word() & 0xf800_009f,
        _ => 0,
    };
    env.cpu.vfp.write_fpscr(control | status);
    env
}

/// Integer operations that a host without them composes from several others:
/// A32 words with Q2 or D4 as the destination, Q0 or D0 as the first operand
/// of the encoding and Q1 or D2 as the second.
fn composed_operations() -> Vec<(Mnemonic, u32)> {
    const UNSIGNED: u32 = 1 << 24;
    const QUAD: u32 = 1 << 6;
    let mut words = Vec::new();
    for unsigned in [0, UNSIGNED] {
        for quad in [0, QUAD] {
            for size in 0..4 {
                let form = unsigned | quad | size << 20;
                words.extend([
                    (Mnemonic::VSHL, 0xf200_4402 | form),
                    (Mnemonic::VQSHL, 0xf200_4412 | form),
                    (Mnemonic::VRSHL, 0xf200_4502 | form),
                    (Mnemonic::VQRSHL, 0xf200_4512 | form),
                ]);
            }
            let form = unsigned | quad;
            words.extend([
                (Mnemonic::VQADD, 0xf230_4012 | form),
                (Mnemonic::VQSUB, 0xf230_4212 | form),
            ]);
            for distance in [0, 1, 5, 31, 32, 33, 62, 63] {
                let immediate = distance << 16;
                words.push((Mnemonic::VQSHL, 0xf280_4792 | form | immediate));
                if unsigned != 0 {
                    words.push((Mnemonic::VQSHLU, 0xf280_4692 | form | immediate));
                }
            }
        }
        for distance in [1, 2, 7, 16, 31, 32] {
            let immediate = (64 - distance) << 16;
            words.extend([
                (Mnemonic::VQSHRN, 0xf280_4912 | unsigned | immediate),
                (Mnemonic::VQRSHRN, 0xf280_4952 | unsigned | immediate),
            ]);
            if unsigned != 0 {
                words.extend([
                    (Mnemonic::VQSHRUN, 0xf280_4812 | unsigned | immediate),
                    (Mnemonic::VQRSHRUN, 0xf280_4852 | unsigned | immediate),
                ]);
            }
        }
    }
    for quad in [0, QUAD] {
        words.push((Mnemonic::VMUL, 0xf300_4912 | quad));
        for size in 0..3 {
            let form = quad | size << 18;
            words.extend([
                (Mnemonic::VCLS, 0xf3b0_4402 | form),
                (Mnemonic::VCLZ, 0xf3b0_4482 | form),
            ]);
        }
    }
    words.extend([
        (Mnemonic::VMULL, 0xf280_4e02),
        (Mnemonic::VQDMLAL, 0xf2a0_4902),
        (Mnemonic::VQDMLSL, 0xf2a0_4b02),
        (Mnemonic::VQMOVUN, 0xf3ba_4242),
        (Mnemonic::VQMOVN, 0xf3ba_4282),
        (Mnemonic::VQMOVN, 0xf3ba_42c2),
    ]);
    words
}

#[test]
fn composed_integer_operations_match_the_interpreter() {
    const SEED: u64 = 0x5417_f7ed;
    println!("seed {SEED:#x}");
    let mut random = Random::new(SEED);
    let profile = Aarch32CoreProfile::cortex_a32_v8a32();
    for (mnemonic, word) in composed_operations() {
        let decoded = Decoder::new_arm()
            .decode_for_isa(&word.to_le_bytes(), profile.isa)
            .unwrap_or_else(|error| panic!("{word:#010x} {error:?}"));
        assert_eq!(decoded.mnemonic, mnemonic, "{word:#010x}");
        for case in 0..60 {
            let mut env = start(profile, &mut random);
            // The amounts of the shifts by a register: every one in reach of
            // an element, and larger ones.
            for register in &mut env.cpu.vfp.dregs[0..2] {
                if random.below(4) == 0 {
                    continue;
                }
                let bits = 8 << random.below(4);
                *register = (0..64).step_by(bits).fold(0, |word, position| {
                    // Only the low byte of an element counts.
                    let amount = random.below(145).wrapping_sub(72) as u8;
                    let element = random.next() << 8 | u64::from(amount);
                    word | (element & u64::MAX >> (64 - bits)) << position
                });
            }
            env.cpu.vfp.write_fpscr(0);
            env.load_words(CODE, &[word, 0xeaff_fffe]);
            let stats = check(&env, 2, &|| {
                format!("case {case}: {word:#010x} {mnemonic:?}")
            });
            assert!(stats.native_instructions > 0, "{word:#010x} {mnemonic:?}");
            if host_has_extensions() {
                assert_eq!(stats.helpers, 0, "{word:#010x} {mnemonic:?}");
            }
        }
    }
}

#[test]
fn cryptographic_operations_match_the_interpreter() {
    const SEED: u64 = 0xae5_5a1;
    println!("seed {SEED:#x}");
    let mut random = Random::new(SEED);
    // Q2 or D4 as the destination, then Q0 or D0, and Q1 or D2.
    let words: [(Mnemonic, u32); 15] = [
        (Mnemonic::AESE, 0xf3b0_4302),
        (Mnemonic::AESD, 0xf3b0_4342),
        (Mnemonic::AESMC, 0xf3b0_4382),
        (Mnemonic::AESIMC, 0xf3b0_43c2),
        (Mnemonic::SHA1C, 0xf200_4c42),
        (Mnemonic::SHA1P, 0xf210_4c42),
        (Mnemonic::SHA1M, 0xf220_4c42),
        (Mnemonic::SHA1SU0, 0xf230_4c42),
        (Mnemonic::SHA256H, 0xf300_4c42),
        (Mnemonic::SHA256H2, 0xf310_4c42),
        (Mnemonic::SHA256SU1, 0xf320_4c42),
        (Mnemonic::SHA1H, 0xf3b9_42c2),
        (Mnemonic::SHA1SU1, 0xf3ba_4382),
        (Mnemonic::SHA256SU0, 0xf3ba_43c2),
        (Mnemonic::VMULL_P64, 0xf2a0_4e02),
    ];
    let is_native = |mnemonic| match mnemonic {
        Mnemonic::AESE | Mnemonic::AESD | Mnemonic::AESMC | Mnemonic::AESIMC => {
            #[cfg(target_arch = "aarch64")]
            let has_aes = std::arch::is_aarch64_feature_detected!("aes");
            #[cfg(not(target_arch = "aarch64"))]
            let has_aes = std::arch::is_x86_feature_detected!("aes");
            has_aes
        }
        Mnemonic::VMULL_P64 => {
            #[cfg(target_arch = "aarch64")]
            let has_product = std::arch::is_aarch64_feature_detected!("pmull");
            #[cfg(not(target_arch = "aarch64"))]
            let has_product = std::arch::is_x86_feature_detected!("pclmulqdq");
            has_product
        }
        _ => {
            #[cfg(target_arch = "aarch64")]
            let has_hashes = std::arch::is_aarch64_feature_detected!("sha2");
            #[cfg(not(target_arch = "aarch64"))]
            let has_hashes = true;
            has_hashes
        }
    };
    let profile = Aarch32CoreProfile::cortex_a32_v8a32();
    for (mnemonic, word) in words {
        let decoded = Decoder::new_arm()
            .decode_for_isa(&word.to_le_bytes(), profile.isa)
            .unwrap_or_else(|error| panic!("{word:#010x} {error:?}"));
        assert_eq!(decoded.mnemonic, mnemonic, "{word:#010x}");
        for case in 0..100 {
            let mut env = start(profile, &mut random);
            for register in &mut env.cpu.vfp.dregs {
                *register = random.next();
            }
            env.load_words(CODE, &[word, 0xeaff_fffe]);
            let stats = check(&env, 2, &|| format!("case {case}: {mnemonic:?}"));
            assert_eq!(stats.callouts, 0, "{mnemonic:?}");
            if is_native(mnemonic) {
                assert_eq!(stats.helpers, 0, "{mnemonic:?}");
            }
        }
    }
}

/// Operations of the optional extensions with sums of integer products, with
/// the operands of [`composed_operations`].
fn integer_products() -> Vec<(Mnemonic, u32)> {
    const QUAD: u32 = 1 << 6;
    let mut words = vec![
        (Mnemonic::VSMMLA, 0xfc20_4c42),
        (Mnemonic::VUMMLA, 0xfc20_4c52),
        (Mnemonic::VUSMMLA, 0xfca0_4c42),
    ];
    for quad in [0, QUAD] {
        for size in [1 << 20, 2 << 20] {
            let form = quad | size;
            // The forms with a scalar have the Q bit elsewhere.
            let scalar_form = quad << 18 | size;
            words.extend([
                (Mnemonic::VQRDMLAH, 0xf300_4b12 | form),
                (Mnemonic::VQRDMLSH, 0xf300_4c12 | form),
                (Mnemonic::VQRDMLAH, 0xf280_4e42 | scalar_form),
                (Mnemonic::VQRDMLSH, 0xf280_4f62 | scalar_form),
            ]);
        }
        words.extend([
            (Mnemonic::VSDOT, 0xfc20_4d02 | quad),
            (Mnemonic::VUDOT, 0xfc20_4d12 | quad),
            (Mnemonic::VUSDOT, 0xfca0_4d02 | quad),
            (Mnemonic::VSDOT, 0xfe20_4d02 | quad),
            (Mnemonic::VUDOT, 0xfe20_4d32 | quad),
            (Mnemonic::VUSDOT, 0xfe80_4d22 | quad),
            (Mnemonic::VSUDOT, 0xfe80_4d12 | quad),
        ]);
    }
    words
}

/// The same for complex numbers and BF16.
fn floating_products() -> Vec<(Mnemonic, u32)> {
    const QUAD: u32 = 1 << 6;
    let mut words = vec![
        (Mnemonic::VMMLA_BF16, 0xfc00_4c42),
        (Mnemonic::VFMAB_BF16, 0xfc30_4812),
        (Mnemonic::VFMAT_BF16, 0xfc30_4852),
        (Mnemonic::VFMAB_BF16, 0xfe30_4832),
        (Mnemonic::VFMAT_BF16, 0xfe30_485a),
        (Mnemonic::VCVT_BF16_F32, 0xf3b6_4642),
        (Mnemonic::VCVTB_BF16_F32, 0xeeb3_4940),
        (Mnemonic::VCVTT_BF16_F32, 0xeeb3_49c0),
    ];
    for quad in [0, QUAD] {
        words.extend([
            (Mnemonic::VDOT_BF16, 0xfc00_4d02 | quad),
            (Mnemonic::VDOT_BF16, 0xfe00_4d22 | quad),
        ]);
        for single in [0, 1] {
            for rotation in 0..4 {
                let vector = 0xfc20_4802 | quad | single << 20 | rotation << 23;
                let scalar = 0xfe00_4802 | quad | single << 23 | rotation << 20;
                words.extend([(Mnemonic::VCMLA, vector), (Mnemonic::VCMLA, scalar)]);
            }
            for rotation in 0..2 {
                let word = 0xfc80_4802 | quad | single << 20 | rotation << 24;
                words.push((Mnemonic::VCADD, word));
            }
        }
    }
    words
}

/// Runs each word on its own with many operands. No word may need the helper
/// if `is_native`.
fn check_words(seed: u64, words: &[(Mnemonic, u32)], is_native: bool) {
    println!("seed {seed:#x}");
    let mut random = Random::new(seed);
    let profile = Aarch32CoreProfile::cortex_a32_v8a32();
    for &(mnemonic, word) in words {
        let decoded = Decoder::new_arm()
            .decode_for_isa(&word.to_le_bytes(), profile.isa)
            .unwrap_or_else(|error| panic!("{word:#010x} {error:?}"));
        assert_eq!(decoded.mnemonic, mnemonic, "{word:#010x}");
        for case in 0..300 {
            let mut env = start(profile, &mut random);
            let control = env.cpu.vfp.read_fpscr() & 0x07c8_0000;
            env.cpu.vfp.write_fpscr(control);
            env.load_words(CODE, &[word, 0xeaff_fffe]);
            let stats = check(&env, 2, &|| {
                format!("case {case}: {word:#010x} {mnemonic:?} {control:#010x}")
            });
            assert_eq!(stats.callouts, 0, "{word:#010x} {mnemonic:?}");
            if is_native {
                assert_eq!(stats.helpers, 0, "{word:#010x} {mnemonic:?}");
            }
        }
    }
}

#[test]
fn integer_products_match_the_interpreter() {
    #[cfg(target_arch = "aarch64")]
    let is_native = std::arch::is_aarch64_feature_detected!("rdm")
        && std::arch::is_aarch64_feature_detected!("dotprod")
        && std::arch::is_aarch64_feature_detected!("i8mm");
    #[cfg(not(target_arch = "aarch64"))]
    let is_native = true;
    check_words(0x0d07_95ed, &integer_products(), is_native);
}

#[test]
fn floating_products_match_the_interpreter() {
    #[cfg(target_arch = "aarch64")]
    let is_native = std::arch::is_aarch64_feature_detected!("fp16")
        && std::arch::is_aarch64_feature_detected!("fcma")
        && std::arch::is_aarch64_feature_detected!("bf16");
    // On an x86-64 host, the runtime takes the special numbers and the other
    // rounding modes.
    #[cfg(not(target_arch = "aarch64"))]
    let is_native = false;
    check_words(0xbf16_95ed, &floating_products(), is_native);
}

#[test]
fn estimates_and_unusual_conversions_match_the_interpreter() {
    const QUAD: u32 = 1 << 6;
    let mut words = vec![
        (Mnemonic::VCVT_F32_F16, 0xf3b6_8702),
        (Mnemonic::VCVT_F16_F32, 0xf3b6_4602),
        (Mnemonic::VCVTB_F32_F16, 0xeeb2_4a40),
        (Mnemonic::VCVTT_F32_F16, 0xeeb2_4ac0),
        (Mnemonic::VCVTB_F16_F32, 0xeeb3_4a40),
        (Mnemonic::VCVTT_F16_F32, 0xeeb3_4ac0),
        (Mnemonic::VCVTB_F64_F16, 0xeeb2_4b40),
        (Mnemonic::VCVTT_F64_F16, 0xeeb2_4bc0),
        (Mnemonic::VCVTB_F16_F64, 0xeeb3_4b40),
        (Mnemonic::VRINTA_F32, 0xfeb8_4a40),
        (Mnemonic::VRINTA_F64, 0xfeb8_4b40),
        (Mnemonic::VCVTA_U32_F32, 0xfebc_4a40),
        (Mnemonic::VCVTA_S32_F32, 0xfebc_4ac0),
        (Mnemonic::VCVTA_U32_F64, 0xfebc_4b40),
        (Mnemonic::VCVTA_S32_F64, 0xfebc_4bc0),
        (Mnemonic::VFMAL, 0xfc20_4811),
        (Mnemonic::VFMLS, 0xfca0_4811),
        (Mnemonic::VFMAL, 0xfc20_4852),
        (Mnemonic::VFMLS, 0xfca0_4852),
        (Mnemonic::VFMAL, 0xfe00_4819),
        (Mnemonic::VFMLS, 0xfe10_4811),
        (Mnemonic::VFMAL, 0xfe00_487a),
        (Mnemonic::VFMLS, 0xfe10_4852),
    ];
    for quad in [0, QUAD] {
        words.extend([
            (Mnemonic::VRECPE, 0xf3bb_4400 | quad),
            (Mnemonic::VRSQRTE, 0xf3bb_4480 | quad),
            (Mnemonic::VRECPE, 0xf3bb_4500 | quad),
            (Mnemonic::VRSQRTE, 0xf3bb_4580 | quad),
            (Mnemonic::VRINTA_F32, 0xf3ba_4500 | quad),
            (Mnemonic::VCVTA_S32_F32, 0xf3bb_4000 | quad),
            (Mnemonic::VCVTA_U32_F32, 0xf3bb_4080 | quad),
        ]);
    }
    check_words(0xe571_3a7e, &words, false);
}

#[test]
fn estimates_and_unusual_conversions_of_ordinary_numbers_need_no_helper() {
    let mut env = TestEnv::with_profile(Aarch32CoreProfile::cortex_a32_v8a32());
    env.enable_extensions();
    let singles = [1.5f32, 2.25, 7.0, 100.0].map(f32::to_bits);
    env.cpu.vfp.dregs[0] = u64::from(singles[1]) << 32 | u64::from(singles[0]);
    env.cpu.vfp.dregs[1] = u64::from(singles[3]) << 32 | u64::from(singles[2]);
    // 1.0, 2.0, 0.5 and 3.0 in half precision.
    env.cpu.vfp.dregs[2] = 0x4200_3800_4000_3c00;
    env.cpu.vfp.write_fpscr(0);
    let words = [
        0xf3fb_0540, // vrecpe.f32 q8, q0
        0xf3fb_05c0, // vrsqrte.f32 q8, q0
        0xf3fb_0440, // vrecpe.u32 q8, q0
        0xf3fa_0540, // vrinta.f32 q8, q0
        0xf3fb_0040, // vcvta.s32.f32 q8, q0
        0xf3f6_0600, // vcvt.f16.f32 d16, q0
        0xf3f6_0702, // vcvt.f32.f16 q8, d2
        0xfc62_0852, // vfmal.f16 q8, d2, d2
        0xfc70_0840, // vcmla.f32 q8, q0, q0, #0
        0xfcd0_0840, // vcadd.f32 q8, q0, q0, #90
        0xeeb2_6a42, // vcvtb.f32.f16 s12, s4
        0xeeb3_6a40, // vcvtb.f16.f32 s12, s0
        0xfeb8_6a40, // vrinta.f32 s12, s0
        0xfebc_6ac0, // vcvta.s32.f32 s12, s0
        0xeaff_fffe, // b .
    ];
    env.load_words(CODE, &words);
    let stats = check(&env, words.len() as u32, &|| "ordinary numbers".to_string());
    assert_eq!(stats.native_instructions, words.len() as u64);
    #[cfg(target_arch = "aarch64")]
    let is_native = std::arch::is_aarch64_feature_detected!("fhm")
        && std::arch::is_aarch64_feature_detected!("fcma");
    #[cfg(target_arch = "x86_64")]
    let is_native = std::arch::is_x86_feature_detected!("f16c") && host_has_extensions();
    if is_native {
        assert_eq!(stats.helpers, 0);
    }
}

#[test]
fn conversions_to_halfwords_match_the_interpreter() {
    let mut words = Vec::new();
    for fraction in [0, 1, 8, 15, 16] {
        let immediate = 16 - fraction;
        let fields = immediate >> 1 | (immediate & 1) << 5;
        words.extend([
            (Mnemonic::VCVT_S16_F16_FIXED, 0xeebe_1940 | fields),
            (Mnemonic::VCVT_U16_F16_FIXED, 0xeebf_1940 | fields),
            (Mnemonic::VCVT_S16_F32_FIXED, 0xeebe_1a40 | fields),
            (Mnemonic::VCVT_U16_F32_FIXED, 0xeebf_1a40 | fields),
            (Mnemonic::VCVT_S16_F64_FIXED, 0xeebe_1b40 | fields),
            (Mnemonic::VCVT_U16_F64_FIXED, 0xeebf_1b40 | fields),
        ]);
    }
    // The runtime converts the numbers out of range.
    check_words(0xf1c5_0016, &words, false);
}

/// Advanced SIMD arithmetic flushes subnormal numbers and scalar arithmetic
/// does not. The runtime converts the number between the two, and scalar
/// arithmetic after it still has to see the control bits of the FPSCR.
#[test]
fn a_conversion_by_the_runtime_ends_the_advanced_simd_mode() {
    const SUBNORMAL_DOUBLE: u64 = 3;
    const TWO_SUBNORMAL_SINGLES: u64 = 0x0000_0003_0000_0003;
    for conversion in [
        0xeebe_1b46, // vcvt.s16.f64 d1, d1, #4
        0xeebf_1a46, // vcvt.u16.f32 s2, s2, #4
    ] {
        let mut env = TestEnv::with_profile(Aarch32CoreProfile::for_isa(Aarch32Isa::V7A));
        // Neither the double nor the single in its lower word fits 16 bits.
        env.cpu.vfp.dregs[1] = 0x7fe0_0000_7f00_0000;
        for double in [3, 4, 6, 8] {
            env.cpu.vfp.dregs[double] = SUBNORMAL_DOUBLE;
        }
        env.cpu.vfp.dregs[10] = TWO_SUBNORMAL_SINGLES;
        env.cpu.vfp.write_fpscr(0);
        let words = [
            0xf200_0d00, // vadd.f32 d0, d0, d0
            conversion,
            0xee33_2b04, // vadd.f64 d2, d3, d4
            0xee3a_9a0a, // vadd.f32 s18, s20, s20
            0xeaff_fffe, // b .
        ];
        env.load_words(CODE, &words);
        let stats = check(&env, words.len() as u32, &|| format!("{conversion:#010x}"));
        assert_eq!(stats.native_instructions, words.len() as u64);

        interpret(&mut env, words.len() as u32);
        assert_eq!(env.cpu.vfp.dregs[2], 2 * SUBNORMAL_DOUBLE);
        assert_eq!(env.cpu.vfp.dregs[9] as u32, 6);
    }
}

/// Whether the host has the optional instructions that region code uses.
fn host_has_extensions() -> bool {
    #[cfg(target_arch = "x86_64")]
    return std::arch::is_x86_feature_detected!("avx2")
        && std::arch::is_x86_feature_detected!("fma");
    #[cfg(not(target_arch = "x86_64"))]
    true
}

/// FPSCR.FZ.
const FLUSH_TO_ZERO: u32 = 1 << 24;

/// Runs random scalar instructions one by one. The FPSCR has the bits of
/// `modes`, and random ones where `varied` is set.
fn check_scalars(profile: Aarch32CoreProfile, seed: u64, modes: u32, varied: u32) {
    println!("seed {seed:#x}");
    let mut random = Random::new(seed);
    let mut case = 0;
    while case < 24_000 {
        let word = 0xee00_0a00 | random.word() & 0x00ff_f1ef;
        let mut env = start(profile, &mut random);
        env.cpu.vfp.write_fpscr(modes | random.word() & varied);
        env.load_words(CODE, &[word, 0xeaff_fffe]);
        if env.clone().step() != Step::Continue {
            continue;
        }
        check(&env, 2, &|| {
            format!(
                "case {case}: {word:#010x} FPSCR {:#010x}",
                env.cpu.vfp.read_fpscr()
            )
        });
        case += 1;
    }
}

/// DN and the rounding mode.
const DEFAULT_NAN_AND_ROUNDING: u32 = 0x02c0_0000;

#[test]
fn scalar_operations_that_flush_match_the_interpreter() {
    check_scalars(
        Aarch32CoreProfile::cortex_a32_v8a32(),
        0xf1a5_4e20,
        FLUSH_TO_ZERO,
        DEFAULT_NAN_AND_ROUNDING,
    );
}

#[test]
fn vfp11_operations_match_the_interpreter() {
    let profile = Aarch32CoreProfile::arm1176_v6k();
    assert!(TestEnv::with_profile(profile).cpu.vfp.is_arm11());
    check_scalars(
        profile,
        0x0f11_1176,
        0,
        FLUSH_TO_ZERO | DEFAULT_NAN_AND_ROUNDING,
    );
}

#[test]
fn vfp9_operations_match_the_interpreter() {
    let profile = Aarch32CoreProfile::arm926ejs(true);
    assert!(TestEnv::with_profile(profile).cpu.vfp.is_vfp9_s());
    check_scalars(
        profile,
        0x0f09_0926,
        0,
        FLUSH_TO_ZERO | DEFAULT_NAN_AND_ROUNDING,
    );
}

/// Inexact results that round up to the least normal number, although they
/// are below it with the precision of a normal number. An ARM1176 finds no
/// underflow (DDI 0301H section 22.9), but an x86 host does. The words are
/// from `llvm-mc`.
#[test]
fn a_vfp11_has_no_underflow_when_the_result_becomes_normal() {
    /// Rounding toward plus infinity.
    const ROUND_UP: u32 = 1 << 22;
    /// IXC without UFC.
    const INEXACT: u32 = 1 << 4;
    let profile = Aarch32CoreProfile::arm1176_v6k();
    for word in [
        0xee21_0a21, // vmul.f32 s0, s2, s3
        0xee21_0a61, // vnmul.f32 s0, s2, s3
        0xee01_ba21, // vmla.f32 s22, s2, s3
        0xee84_0a24, // vdiv.f32 s0, s8, s9
        0xee22_0b02, // vmul.f64 d0, d2, d2
        0xee86_0b07, // vdiv.f64 d0, d6, d7
        0xeeb7_0bc9, // vcvt.f32.f64 s0, d9
    ] {
        let mut env = TestEnv::with_profile(profile);
        // Just below 2^-63 and 2^-511.
        env.cpu.vfp.dregs[1] = 0x1fff_ffff_1fff_ffff;
        env.cpu.vfp.dregs[2] = 0x1fff_ffff_ffff_ffff;
        // 1 and a number just above 2^126 or 2^1022.
        env.cpu.vfp.dregs[4] = 0x7e80_0001_3f80_0000;
        env.cpu.vfp.dregs[6] = 0x3ff0_0000_0000_0000;
        env.cpu.vfp.dregs[7] = 0x7fd0_0000_0000_0001;
        // 2^-126 * (1 - 2^-24 - 2^-30).
        env.cpu.vfp.dregs[9] = 0x380f_ffff_df80_0000;
        env.cpu.vfp.write_fpscr(ROUND_UP);
        env.load_words(CODE, &[word, 0xeaff_fffe]);
        check(&env, 2, &|| format!("{word:#010x}"));

        interpret(&mut env, 2);
        assert_eq!(env.cpu.vfp.read_fpscr(), ROUND_UP | INEXACT, "{word:#010x}");
    }
}

#[test]
fn a_vfp11_leaves_ordinary_numbers_to_native_code() {
    for modes in [0, FLUSH_TO_ZERO | 1 << 25] {
        check_ordinary_numbers(Aarch32CoreProfile::arm1176_v6k(), modes);
    }
}

#[test]
fn a_flush_to_zero_leaves_ordinary_numbers_to_native_code() {
    // Flush to zero, default NaN: the RunFast mode.
    let modes = FLUSH_TO_ZERO | 1 << 25;
    check_ordinary_numbers(Aarch32CoreProfile::cortex_a32_v8a32(), modes);
}

/// Compares one instruction of each kind for normal numbers. None may need
/// the helper.
fn check_ordinary_numbers(profile: Aarch32CoreProfile, modes: u32) {
    let mut env = TestEnv::with_profile(profile);
    for (register, value) in [1.5f32, -2.25, 0.0, 7.0].into_iter().enumerate() {
        let shift = 32 * (register % 2);
        env.cpu.vfp.dregs[register / 2 * 3] |= u64::from(value.to_bits()) << shift;
    }
    env.cpu.vfp.dregs[1] = 1e200f64.to_bits();
    env.cpu.vfp.dregs[11] = 1e-3f64.to_bits();
    env.cpu.vfp.write_fpscr(modes);
    let mut words = vec![
        0xee30_2a20, // vadd.f32 s4, s0, s1
        0xee60_2a20, // vmul.f32 s5, s0, s1
        0xee80_3a20, // vdiv.f32 s6, s0, s1
        0xee40_3a20, // vmla.f32 s7, s0, s1
        0xeeb1_8bc1, // vsqrt.f64 d8, d1
        0xeeb4_1b48, // vcmp.f64 d1, d8
        0xeeb7_4bc8, // vcvt.f32.f64 s8, d8
        0xeeb7_aac0, // vcvt.f64.f32 d10, s0
        0xeefd_4ac0, // vcvt.s32.f32 s9, s0
        0xee01_bb0a, // vmla.f64 d11, d1, d10
        0xee21_cb0a, // vmul.f64 d12, d1, d10
        0xee81_db0a, // vdiv.f64 d13, d1, d10
        0xee3d_eb4c, // vsub.f64 d14, d13, d12
    ];
    if profile.isa == Aarch32Isa::V8A32 {
        words.push(0xeea1_bb0a); // vfma.f64 d11, d1, d10
        words.push(0xeebe_0a44); // vcvt.s16.f32 s0, s0, #8
    }
    words.push(0xeaff_fffe); // b .
    env.load_words(CODE, &words);
    let stats = check(&env, words.len() as u32, &|| "ordinary numbers".to_string());
    assert_eq!(stats.native_instructions, words.len() as u64);
    if host_has_extensions() {
        assert_eq!(stats.helpers, 0);
    }
}

#[test]
fn vfp_and_simd_operations_match_the_interpreter() {
    const SEED: u64 = 0xf10a_7001;
    println!("seed {SEED:#x}");
    let mut random = Random::new(SEED);
    let profiles = [
        Aarch32CoreProfile::cortex_a32_v8a32(),
        Aarch32CoreProfile::for_isa(Aarch32Isa::V7A),
    ];
    let mut native = 0;
    for case in 0..60_000 {
        let profile = profiles[random.below(2) as usize];
        let env = start(profile, &mut random);
        // A block shows how instructions follow each other, and a single
        // instruction which exceptions it raises.
        let count = 1 + random.below(4) as usize;
        let mut trial = env.clone();
        let mut words = Vec::new();
        while words.len() < count {
            let word = word(&mut random);
            let pc = trial.cpu.regs[15];
            let mut next = trial.clone();
            next.load(pc, &word.to_le_bytes());
            if next.step() == Step::Continue {
                trial = next;
                words.push(word);
            }
        }
        words.push(0xeaff_fffe); // b .
        let mut env = env;
        env.load_words(CODE, &words);
        let stats = check(&env, words.len() as u32, &|| {
            let decoded: Vec<String> = words
                .iter()
                .map(|word| {
                    let decoded =
                        Decoder::new_arm().decode_for_isa(&word.to_le_bytes(), profile.isa);
                    match decoded {
                        Ok(insn) => format!("{word:#010x} {:?}", insn.mnemonic),
                        Err(error) => format!("{word:#010x} {error:?}"),
                    }
                })
                .collect();
            format!("case {case}: {:?} {decoded:?}", profile.isa)
        });
        native += stats.native_instructions;
    }
    println!("{native} instructions ran natively");
    assert!(native > 150_000);
}
