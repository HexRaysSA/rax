//! Comparison of native half-precision and BF16 instructions with the
//! interpreter.
//!
//! Random words of the whole encoding space seldom select these instructions
//! together with half-precision operands, so the words and the registers
//! come from narrower classes here.

use super::differential::{Random, check};
use super::env::{CODE, TestEnv};
use super::vector::{BRAIN, HALF, SINGLE, fill, start};
use crate::aarch32::jit::{RegionEnv, Step};
#[cfg(target_arch = "aarch64")]
use rax_core::extensions::aarch64::{self as extensions, Extensions};
use rax_model_arm::aarch32::profile::Aarch32CoreProfile;
use rax_model_arm::decoder::Decoder;

/// Fixed bits and random bits of the classes of instructions.
const CLASSES: [(u32, u32); 15] = [
    // Scalars, conditional and unconditional.
    (0xee00_0900, 0x00ff_f0ef),
    (0xfe00_0900, 0x00ff_f0ef),
    // Three registers of the same length.
    (0xf210_0c00, 0x016f_f3ff),
    // Two registers miscellaneous.
    (0xf3b4_0000, 0x0043_f7ef),
    // Conversions from and to fixed point.
    (0xf2b0_0c10, 0x014f_f1ef),
    // Two registers and a scalar.
    (0xf290_0040, 0x014f_ffaf),
    // VCMLA, VCADD, and VCMLA with a scalar.
    (0xfc20_0800, 0x01cf_f0ef),
    (0xfc80_0800, 0x014f_f0ef),
    (0xfe00_0800, 0x007f_f0ef),
    // VCVT, VCVTB and VCVTT to BF16.
    (0xf3b6_0640, 0x0040_f02e),
    (0xeeb3_0940, 0x0040_f0af),
    // VCVTB and VCVTT from double to half precision.
    (0xeeb3_0b40, 0x0040_f0af),
    // VDOT, VDOT with a scalar, and VMMLA of BF16.
    (0xfc00_0d00, 0x004f_f0ef),
    (0xfe00_0d00, 0x004f_f0ef),
    (0xfc00_0c40, 0x004f_f0af),
];

/// AHP, DN, FZ, the rounding mode and FZ16.
const CONTROL: u32 = 0x07c8_0000;
const DEFAULT_NAN_AND_ROUNDING: u32 = 0x02c0_0000;

fn is_valid(env: &TestEnv, word: u32) -> bool {
    let mut trial = env.clone();
    trial.load_words(CODE, &[word]);
    trial.step() == Step::Continue
}

#[test]
fn half_precision_operations_match_the_interpreter() {
    const SEED: u64 = 0xf16_a417;
    const CASES: u32 = 30_000;
    println!("seed {SEED:#x}");
    let mut random = Random::new(SEED);
    let profile = Aarch32CoreProfile::cortex_a32_v8a32();
    let mut helpers = 0;
    let mut case = 0;
    while case < CASES {
        let (fixed, varied) = CLASSES[random.below(CLASSES.len() as u32) as usize];
        let word = fixed | random.word() & varied;
        let mut env = start(profile, &mut random);
        for register in &mut env.cpu.vfp.dregs {
            match random.below(8) {
                0 => {}
                1 => *register = fill(32, &mut || SINGLE.value(&mut random)),
                2 => *register = random.next(),
                3 => *register = fill(16, &mut || BRAIN.value(&mut random)),
                _ => *register = fill(16, &mut || HALF.value(&mut random)),
            }
        }
        let control = match random.below(3) {
            0 => 0,
            1 => random.word() & DEFAULT_NAN_AND_ROUNDING,
            _ => random.word() & CONTROL,
        };
        env.cpu.vfp.write_fpscr(control);
        if !is_valid(&env, word) {
            continue;
        }
        env.load_words(CODE, &[word, 0xeaff_fffe]);
        let stats = check(&env, 2, &|| {
            let decoded = Decoder::new_arm()
                .decode_for_isa(&word.to_le_bytes(), profile.isa)
                .map(|insn| insn.mnemonic);
            format!("case {case}: {word:#010x} {decoded:?} FPSCR {control:#010x}")
        });
        assert_eq!(stats.callouts, 0, "{word:#010x}");
        helpers += stats.helpers;
        case += 1;
    }
    println!("{helpers} of {CASES} instructions needed the helper");
}

#[test]
fn half_precision_operations_of_ordinary_numbers_need_no_helper() {
    let mut env = TestEnv::with_profile(Aarch32CoreProfile::cortex_a32_v8a32());
    env.enable_extensions();
    // 1.0, 2.0, 0.5 and 3.0, then 1.5, -1.25, 7.0 and 100.0.
    env.cpu.vfp.dregs[0] = 0x4200_3800_4000_3c00;
    env.cpu.vfp.dregs[1] = 0x4200_3800_4000_3c00;
    env.cpu.vfp.dregs[2] = 0x5640_4700_bd00_3e00;
    env.cpu.vfp.dregs[3] = 0x5640_4700_bd00_3e00;
    env.cpu.vfp.dregs[4] = 1.3f64.to_bits();
    env.cpu.vfp.dregs[5] = u64::from(1.3f32.to_bits()) << 32 | u64::from((-7.1f32).to_bits());
    env.cpu.vfp.write_fpscr(0);
    let words = [
        0xee70_8902, // vadd.f16 s17, s0, s4
        0xee70_8942, // vsub.f16 s17, s0, s4
        0xee60_8902, // vmul.f16 s17, s0, s4
        0xee60_8942, // vnmul.f16 s17, s0, s4
        0xeec0_8902, // vdiv.f16 s17, s0, s4
        0xee40_8902, // vmla.f16 s17, s0, s4
        0xeee0_8902, // vfma.f16 s17, s0, s4
        0xeef1_89c2, // vsqrt.f16 s17, s4
        0xeeb4_0942, // vcmp.f16 s0, s4
        0xeef6_8942, // vrintr.f16 s17, s4
        0xeefd_89c2, // vcvt.s32.f16 s17, s4
        0xeef8_89c2, // vcvt.f16.s32 s17, s4
        0xfec0_8902, // vmaxnm.f16 s17, s0, s4
        0xeef3_8b44, // vcvtb.f16.f64 s17, d4
        0xeef3_894a, // vcvtb.bf16.f32 s17, s20
        0xf250_0d44, // vadd.f16 q8, q0, q2
        0xf350_0d54, // vmul.f16 q8, q0, q2
        0xf350_2d02, // vpadd.f16 d18, d0, d2
        0xf252_4c50, // vfma.f16 q10, q1, q0
        0xf252_4d50, // vmla.f16 q10, q1, q0
        0xf392_4148, // vmla.f16 q2, q1, d0[1]
        0xf250_0e44, // vceq.f16 q8, q0, q2
        0xf3f5_0540, // vceq.f16 q8, q0, #0
        0xf3f7_0540, // vrecpe.f16 q8, q0
        0xf3f7_05c0, // vrsqrte.f16 q8, q0
        0xf250_0f50, // vrecps.f16 q8, q0, q0
        0xf3f7_0742, // vcvt.s16.f16 q8, q1
        0xf3f7_0640, // vcvt.f16.s16 q8, q0
        0xf3fd_0c50, // vcvt.f16.u16 q8, q0, #3
        0xf2fd_0d50, // vcvt.s16.f16 q8, q0, #3
        0xf3f6_04c2, // vrintx.f16 q8, q1
        0xfce0_0840, // vcmla.f16 q8, q0, q0, #90
        0xfcc0_0840, // vcadd.f16 q8, q0, q0, #90
        0xf3f6_0644, // vcvt.bf16.f32 d16, q2
        0xfc42_0d44, // vdot.bf16 q8, q1, q2
        0xfe42_0d64, // vdot.bf16 q8, q1, d4[1]
        0xfc42_0c44, // vmmla.bf16 q8, q1, q2
        0xeaff_fffe, // b .
    ];
    env.load_words(CODE, &words);
    let stats = check(&env, words.len() as u32, &|| "ordinary numbers".to_string());
    assert_eq!(stats.native_instructions, words.len() as u64);
    #[cfg(target_arch = "aarch64")]
    {
        // The conversions to Brain numbers and their products.
        const BRAIN_FLOATS: u32 = 5;
        let has_brain_floats = extensions::host().contains(Extensions::BF16);
        let helpers = if has_brain_floats { 0 } else { BRAIN_FLOATS };
        assert_eq!(stats.helpers, u64::from(helpers));
    }
    #[cfg(target_arch = "x86_64")]
    assert_eq!(stats.helpers, 0);
}
