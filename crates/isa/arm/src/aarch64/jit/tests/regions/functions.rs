//! SVE instructions for elementary functions, searches and saturated sums, and
//! the operations that the runtime computes for native code, with operands at
//! the limits of their cases, compared with the interpreter.

use std::collections::BTreeMap;

use super::alternate_floats::on_every_host;
use super::encodings::{Side, difference, element};
use super::vectors::is_native_vector;
use super::*;
use crate::aarch64::execute::math::{FPCR_AH, FPCR_AHP, FPCR_FIZ, FPCR_NEP};
use crate::aarch64::jit::tests::walker::Random;
use crate::aarch64::jit::words::converts_scalable_halves;
use rax_model_arm::aarch64::scalar_float::upper_elements;
use rax_smir::abi::aarch64::Aarch64GuestRegs;

/// Repetitions of an instruction, each with other operands, rounding modes and
/// flush controls.
const ROUNDS: u64 = 300;

/// What the elements of a register hold.
#[derive(Clone, Copy, Debug)]
enum Operand {
    /// Floating-point numbers, most of them special ones.
    Float,
    /// The same with the format BF16.
    BrainFloat,
    /// BF16 numbers whose sums and products are often between two results, or close
    /// to the middle between them.
    CloseBrainFloat,
    /// Singles around a BF16 number, or around the middle between two of them.
    NearBrainFloat,
    /// Doubles around a half, or around the middle between two of them.
    NearHalf,
    /// Integers around the exponents of the format, and far beyond them.
    Exponent,
    /// One of three numbers.
    Common,
    /// Numbers whose products are close to a limit or between two results.
    Extreme,
    Any,
}

use Operand::{
    Any, BrainFloat, CloseBrainFloat, Common, Exponent, Extreme, Float, NearBrainFloat, NearHalf,
};

/// The arithmetic of BF16 numbers in Z1, Z2 and Z3.
const BRAIN_FLOAT_ARITHMETIC: [u32; 17] = [
    0x6503_0041, // bfadd z1.h, z2.h, z3.h
    0x6503_0441, // bfsub z1.h, z2.h, z3.h
    0x6503_0841, // bfmul z1.h, z2.h, z3.h
    0x6500_8441, // bfadd z1.h, p1/m, z1.h, z2.h
    0x6501_8441, // bfsub z1.h, p1/m, z1.h, z2.h
    0x6502_8441, // bfmul z1.h, p1/m, z1.h, z2.h
    0x6504_8441, // bfmaxnm z1.h, p1/m, z1.h, z2.h
    0x6505_8441, // bfminnm z1.h, p1/m, z1.h, z2.h
    0x6506_8441, // bfmax z1.h, p1/m, z1.h, z2.h
    0x6507_8441, // bfmin z1.h, p1/m, z1.h, z2.h
    0x6523_0441, // bfmla z1.h, p1/m, z2.h, z3.h
    0x6523_2441, // bfmls z1.h, p1/m, z2.h, z3.h
    0x6423_2441, // bfclamp z1.h, z2.h, z3.h
    0x6423_2841, // bfmul z1.h, z2.h, z3.h[0]
    0x647b_2841, // bfmul z1.h, z2.h, z3.h[7]
    0x642b_0841, // bfmla z1.h, z2.h, z3.h[1]
    0x6473_0c41, // bfmls z1.h, z2.h, z3.h[6]
];

/// An instruction with elements of so many bits in Z1, Z2 and Z3.
const CASES: [(u32, u32, [Operand; 3]); 39] = [
    (0x6549_8441, 16, [Float, Exponent, Any]), // fscale z1.h, p1/m, z1.h, z2.h
    (0x6589_8441, 32, [Float, Exponent, Any]), // fscale z1.s, p1/m, z1.s, z2.s
    (0x65c9_8441, 64, [Float, Exponent, Any]), // fscale z1.d, p1/m, z1.d, z2.d
    (0x651a_a441, 16, [Any, Float, Any]),      // flogb z1.h, p1/m, z2.h
    (0x651c_a441, 32, [Any, Float, Any]),      // flogb z1.s, p1/m, z2.s
    (0x651e_a441, 64, [Any, Float, Any]),      // flogb z1.d, p1/m, z2.d
    (0x0463_b041, 16, [Any, Float, Any]),      // ftssel z1.h, z2.h, z3.h
    (0x04a3_b041, 32, [Any, Float, Any]),      // ftssel z1.s, z2.s, z3.s
    (0x04e3_b041, 64, [Any, Float, Any]),      // ftssel z1.d, z2.d, z3.d
    (0x6543_0c41, 16, [Any, Float, Any]),      // ftsmul z1.h, z2.h, z3.h
    (0x6583_0c41, 32, [Any, Float, Any]),      // ftsmul z1.s, z2.s, z3.s
    (0x65c3_0c41, 64, [Any, Float, Any]),      // ftsmul z1.d, z2.d, z3.d
    (0x6551_8041, 16, [Float, Float, Any]),    // ftmad z1.h, z1.h, z2.h, #1
    (0x6592_8041, 32, [Float, Float, Any]),    // ftmad z1.s, z1.s, z2.s, #2
    (0x65d7_8041, 64, [Float, Float, Any]),    // ftmad z1.d, z1.d, z2.d, #7
    (0x0460_b841, 16, [Any, Any, Any]),        // fexpa z1.h, z2.h
    (0x04a0_b841, 32, [Any, Any, Any]),        // fexpa z1.s, z2.s
    (0x04e0_b841, 64, [Any, Any, Any]),        // fexpa z1.d, z2.d
    (0x4523_8442, 8, [Any, Common, Common]),   // match p2.b, p1/z, z2.b, z3.b
    (0x4563_8442, 16, [Any, Common, Common]),  // match p2.h, p1/z, z2.h, z3.h
    (0x4523_8452, 8, [Any, Common, Common]),   // nmatch p2.b, p1/z, z2.b, z3.b
    (0x4563_8452, 16, [Any, Common, Common]),  // nmatch p2.h, p1/z, z2.h, z3.h
    (0x4523_a041, 8, [Any, Common, Common]),   // histseg z1.b, z2.b, z3.b
    (0x45a3_c441, 32, [Any, Common, Common]),  // histcnt z1.s, p1/z, z2.s, z3.s
    (0x45e3_c441, 64, [Any, Common, Common]),  // histcnt z1.d, p1/z, z2.d, z3.d
    (0x44c3_7041, 64, [Extreme, Extreme, Extreme]), // sqrdmlah z1.d, z2.d, z3.d
    (0x44c3_7441, 64, [Extreme, Extreme, Extreme]), // sqrdmlsh z1.d, z2.d, z3.d
    (0x44f3_1041, 64, [Extreme, Extreme, Extreme]), // sqrdmlah z1.d, z2.d, z3.d[1]
    (0x44e3_1441, 64, [Extreme, Extreme, Extreme]), // sqrdmlsh z1.d, z2.d, z3.d[0]
    (0x44c3_3041, 64, [Extreme, Extreme, Extreme]), // sqrdcmlah z1.d, z2.d, z3.d, #0
    (0x44c3_3441, 64, [Extreme, Extreme, Extreme]), // sqrdcmlah z1.d, z2.d, z3.d, #90
    (0x44c3_3841, 64, [Extreme, Extreme, Extreme]), // sqrdcmlah z1.d, z2.d, z3.d, #180
    (0x44c3_3c41, 64, [Extreme, Extreme, Extreme]), // sqrdcmlah z1.d, z2.d, z3.d, #270
    (0x4403_3441, 8, [Extreme, Extreme, Extreme]), // sqrdcmlah z1.b, z2.b, z3.b, #90
    (0x4443_3841, 16, [Extreme, Extreme, Extreme]), // sqrdcmlah z1.h, z2.h, z3.h, #180
    (0x4483_3c41, 32, [Extreme, Extreme, Extreme]), // sqrdcmlah z1.s, z2.s, z3.s, #270
    (0x44ab_7441, 16, [Extreme, Extreme, Extreme]), // sqrdcmlah z1.h, z2.h, z3.h[1], #90
    (0x44f3_7041, 32, [Extreme, Extreme, Extreme]), // sqrdcmlah z1.s, z2.s, z3.s[1], #0
    (0x1e63_c041, 64, [Any, NearHalf, Any]),   // fcvt h1, d2
];

/// Conversions, estimates and sums, with the operands in registers 1, 2 and 3.
/// [`RUNTIME_CASES`] has more of them.
const CONVERSIONS: [(u32, u32, [Operand; 3]); 14] = [
    (0x65c8_a441, 64, [Any, Float, Any]),    // fcvt z1.h, p1/m, z2.d
    (0x65c8_a441, 64, [Any, NearHalf, Any]), // fcvt z1.h, p1/m, z2.d
    (0x6e61_6841, 64, [Any, NearHalf, Any]), // fcvtxn2 v1.4s, v2.2d
    (0x5ea1_f841, 32, [Any, Float, Any]),    // frecpx s1, s2
    (0x5ee1_f841, 64, [Any, Float, Any]),    // frecpx d1, d2
    (0x0ea1_c841, 32, [Any, Extreme, Any]),  // urecpe v1.2s, v2.2s
    (0x4ea1_c841, 32, [Any, Any, Any]),      // urecpe v1.4s, v2.4s
    (0x2ea1_c841, 32, [Any, Extreme, Any]),  // ursqrte v1.2s, v2.2s
    (0x6ea1_c841, 32, [Any, Any, Any]),      // ursqrte v1.4s, v2.4s
    (0x6558_2041, 16, [Float, Float, Any]),  // fadda h1, p0, h1, z2.h
    (0x6598_2041, 32, [Float, Float, Any]),  // fadda s1, p0, s1, z2.s
    (0x65d8_2041, 64, [Float, Float, Any]),  // fadda d1, p0, d1, z2.d
    (0x1e63_4041, 32, [Any, NearBrainFloat, Any]), // bfcvt h1, s2
    (0x4ea1_6841, 32, [Any, NearBrainFloat, Any]), // bfcvtn2 v1.8h, v2.4s
];

/// The sums of products of BF16 numbers in registers 2 and 3.
const BRAIN_FLOAT_PRODUCTS: [u32; 8] = [
    0x2e43_fc41, // bfdot v1.2s, v2.4h, v3.4h
    0x6e43_fc41, // bfdot v1.4s, v2.8h, v3.8h
    0x0f63_f841, // bfdot v1.2s, v2.4h, v3.2h[3]
    0x4f43_f041, // bfdot v1.4s, v2.8h, v3.2h[0]
    0x6e43_ec41, // bfmmla v1.4s, v2.8h, v3.8h
    0x6463_8041, // bfdot z1.s, z2.h, z3.h
    0x647b_4041, // bfdot z1.s, z2.h, z3.h[3]
    0x6463_e441, // bfmmla z1.s, z2.h, z3.h
];

/// The operations that the runtime computes for native code, and the operands in
/// their registers 1, 2 and 3 with the size of an element.
const RUNTIME_CASES: [(u32, u32, Operand); 32] = [
    (0x7e61_6841, 64, Float),      // fcvtxn s1, d2
    (0x2e61_6841, 64, Float),      // fcvtxn v1.2s, v2.2d
    (0x6e61_6841, 64, Float),      // fcvtxn2 v1.4s, v2.2d
    (0x650a_a441, 64, Float),      // fcvtx z1.s, p1/m, z2.d
    (0x640a_a441, 64, Float),      // fcvtxnt z1.s, p1/m, z2.d
    (0x1e63_4041, 32, Float),      // bfcvt h1, s2
    (0x0ea1_6841, 32, Float),      // bfcvtn v1.4h, v2.4s
    (0x4ea1_6841, 32, Float),      // bfcvtn2 v1.8h, v2.4s
    (0x658a_a441, 32, Float),      // bfcvt z1.h, p1/m, z2.s
    (0x648a_a441, 32, Float),      // bfcvtnt z1.h, p1/m, z2.s
    (0x5ef9_f841, 16, Float),      // frecpx h1, h2
    (0x654c_a441, 16, Float),      // frecpx z1.h, p1/m, z2.h
    (0x658c_a441, 32, Float),      // frecpx z1.s, p1/m, z2.s
    (0x65cc_a441, 64, Float),      // frecpx z1.d, p1/m, z2.d
    (0x4480_a441, 32, Extreme),    // urecpe z1.s, p1/m, z2.s
    (0x4481_a441, 32, Extreme),    // ursqrte z1.s, p1/m, z2.s
    (0x6503_0041, 16, BrainFloat), // bfadd z1.h, z2.h, z3.h
    (0x6503_0441, 16, BrainFloat), // bfsub z1.h, z2.h, z3.h
    (0x6503_0841, 16, BrainFloat), // bfmul z1.h, z2.h, z3.h
    (0x6500_8441, 16, BrainFloat), // bfadd z1.h, p1/m, z1.h, z2.h
    (0x6501_8441, 16, BrainFloat), // bfsub z1.h, p1/m, z1.h, z2.h
    (0x6504_8441, 16, BrainFloat), // bfmaxnm z1.h, p1/m, z1.h, z2.h
    (0x6507_8441, 16, BrainFloat), // bfmin z1.h, p1/m, z1.h, z2.h
    (0x6523_0441, 16, BrainFloat), // bfmla z1.h, p1/m, z2.h, z3.h
    (0x6523_2441, 16, BrainFloat), // bfmls z1.h, p1/m, z2.h, z3.h
    (0x6423_2441, 16, BrainFloat), // bfclamp z1.h, z2.h, z3.h
    (0x6423_2841, 16, BrainFloat), // bfmul z1.h, z2.h, z3.h[0]
    (0x647b_2841, 16, BrainFloat), // bfmul z1.h, z2.h, z3.h[7]
    (0x642b_0841, 16, BrainFloat), // bfmla z1.h, z2.h, z3.h[1]
    (0x6473_0c41, 16, BrainFloat), // bfmls z1.h, z2.h, z3.h[6]
    (0x6423_8041, 16, Float),      // fdot z1.s, z2.h, z3.h
    (0x643b_4041, 16, Float),      // fdot z1.s, z2.h, z3.h[3]
];

/// The bits of a double for [`Operand::NearHalf`].
fn near_half(random: &mut Random) -> u64 {
    const LARGEST: u64 = 0x7bff;
    let any = random.below(LARGEST + 0x400);
    let half = random.pick(&[any, any, any, 0, 1, 0x3ff, 0x400, LARGEST]);
    let exponent = half >> 10;
    let fraction = half & 0x3ff | u64::from(exponent != 0) << 10;
    // Twice the number of units in the last place, so that an odd one is a middle.
    let twice = 2 * fraction + random.below(2);
    let number = twice as f64 * 2f64.powi(exponent.max(1) as i32 - 26);
    let step = random.pick(&[0, 0, 1, u64::MAX, 1 << 28, 1 << 29]);
    number.to_bits().wrapping_add(step) | random.below(2) << 63
}

fn value(random: &mut Random, operand: Operand, bits: u32) -> u64 {
    let any = random.next();
    match operand {
        Float => element(random, bits),
        BrainFloat => element(random, 2 * bits) >> bits,
        CloseBrainFloat => {
            let near = random.pick(&[127, 127, 127, 118, 110, 102, 64, 2, 252]);
            let exponent = near + random.below(4);
            let fraction = random.pick(&[0, 1, 2, 0x40, 0x7e, 0x7f, any & 0x7f, any & 0x7f]);
            random.below(2) << 15 | exponent << 7 | fraction
        }
        NearBrainFloat => {
            let lower = random.pick(&[0, 1, 0x7fff, 0x8000, 0x8001, 0xffff, any & 0xffff]);
            value(random, CloseBrainFloat, 16) << 16 | lower
        }
        NearHalf => near_half(random),
        Exponent => {
            let largest = match bits {
                16 => 15,
                32 => 127,
                _ => 1023,
            };
            let factor = random.below(4) as i64;
            let near = factor * largest + random.below(60) as i64 - 30;
            let exponent = if random.below(2) == 0 { near } else { -near };
            random.pick(&[exponent, exponent, exponent, exponent / 2, any as i64]) as u64
        }
        Common => random.pick(&[0, 1, u64::MAX]),
        Extreme => {
            let power = 1 << random.below(u64::from(bits));
            let smallest = 1 << (bits - 1);
            let limits = [smallest, smallest, smallest - 1, smallest / 2];
            let limit = random.pick(&limits);
            random.pick(&[limit, limit, limit, power, 1, 3, 0, any])
        }
        Any => any,
    }
}

fn vector(random: &mut Random, operand: Operand, bits: u32) -> u128 {
    (0..128).step_by(bits as usize).fold(0, |vector, shift| {
        let value = value(random, operand, bits) & (u64::MAX >> (64 - bits));
        vector | u128::from(value) << shift
    })
}

/// Prepare `side` for `word` outside of streaming mode, in which some of the
/// instructions are illegal, with `vectors` in the registers from 1.
fn prepare(side: &mut Side, word: u32, seed: u64, vectors: [u128; 3]) {
    side.prepare(word, 1, seed);
    side.cpu.svcr &= !1;
    for (number, vector) in (1..).zip(vectors) {
        side.cpu.set_simd(number, vector);
    }
}

/// Execute `word` as the runtime does for a region. Returns `false`, and changes
/// nothing, if the CPU has to execute it.
fn execute_for_native_code(cpu: &mut AArch64Cpu, word: u32) -> bool {
    let mut registers = Aarch64GuestRegs::default();
    cpu.jit.native_fp = true;
    cpu.load_native_registers(&mut registers, true);
    let executed = cpu.execute_float_function(&mut registers, word);
    if executed {
        registers.pc += 4;
    }
    cpu.jit_publish_with_fp(&registers, true);
    executed
}

#[test]
fn functions_of_the_runtime_match_the_interpreter() {
    let [mut runtime, mut direct] =
        [true, false].map(|jit| Side::with_every_extension(SCTLR_M, jit));
    let random = &mut Random(0xf10a);
    for (word, bits, operand) in RUNTIME_CASES {
        for _ in 0..ROUNDS {
            let seed = random.next();
            let vectors = [(); 3].map(|()| vector(random, operand, bits));
            for side in [&mut runtime, &mut direct] {
                prepare(side, word, seed, vectors);
                if upper_elements(word).is_some() {
                    side.cpu.fpcr &= !FPCR_NEP;
                }
            }
            assert!(
                execute_for_native_code(&mut runtime.cpu, word),
                "{word:#010x} needs the CPU"
            );
            direct.cpu.step_system().unwrap();
            let fpcr = direct.cpu.fpcr;
            assert_eq!(
                difference(&runtime, &direct),
                None,
                "{word:#010x} with {vectors:#x?} and FPCR {fpcr:#x}"
            );
        }
    }
}

/// The CPU knows the other elements of a scalar result with NEP outside of
/// streaming mode, and vectors of 256 bits.
#[test]
fn the_runtime_leaves_other_modes_to_the_cpu() {
    let mut side = Side::with_every_extension(SCTLR_M, true);
    for (word, ..) in RUNTIME_CASES {
        prepare(&mut side, word, u64::from(word), [0; 3]);
        for (fpcr, executes) in [
            (0, true),
            (FPCR_FIZ, true),
            (FPCR_AH, true),
            (FPCR_NEP, upper_elements(word).is_none()),
            (1 << 25, true),
        ] {
            side.cpu.fpcr = fpcr;
            let executed = execute_for_native_code(&mut side.cpu, word);
            assert_eq!(executed, executes, "{word:#010x} with FPCR {fpcr:#x}");
        }
    }
    side.cpu.set_wide_vectors(true);
    side.cpu.fpcr = 0;
    for (word, ..) in RUNTIME_CASES {
        let is_advanced_simd = word >> 25 & 15 != 0b0010;
        let executed = execute_for_native_code(&mut side.cpu, word);
        assert_eq!(executed, is_advanced_simd, "{word:#010x}");
    }
}

#[test]
fn functions_and_searches_match_the_interpreter() {
    compare_native_code(&CASES, ROUNDS, 0x5e1e);
}

#[test]
fn arithmetic_of_brain_floats_rounds_once() {
    let cases: Vec<(u32, u32, [Operand; 3])> = [BrainFloat, CloseBrainFloat]
        .into_iter()
        .flat_map(|operand| BRAIN_FLOAT_ARITHMETIC.map(|word| (word, 16, [operand; 3])))
        .collect();
    on_every_host(|| compare_native_code(&cases, 4 * ROUNDS, 0xbf16));
}

/// The runtime has functions for these, but native code only needs them for special
/// operands. It always needs that for `FDOT` of halves.
#[test]
fn conversions_and_estimates_match_the_interpreter() {
    let cases: Vec<_> = RUNTIME_CASES
        .into_iter()
        .filter(|&(word, _, operand)| !matches!(operand, BrainFloat) && word >> 21 != 0x321)
        .map(|(word, bits, operand)| (word, bits, [Any, operand, operand]))
        .chain(CONVERSIONS)
        .collect();
    compare_native_code(&cases, ROUNDS, 0xfc7);
}

#[test]
fn products_of_brain_floats_round_to_odd() {
    let cases: Vec<_> = [BrainFloat, CloseBrainFloat]
        .into_iter()
        .flat_map(|operand| BRAIN_FLOAT_PRODUCTS.map(|word| (word, 16, [operand; 3])))
        .collect();
    on_every_host(|| compare_native_code(&cases, 4 * ROUNDS, 0xbfd0));
}

/// Whether this is an AArch64 host without FEAT_BF16, on which the runtime computes
/// with BF16 numbers. There are replacements for the instructions of the other
/// extensions.
fn lacks_brain_floats() -> bool {
    use rax_core::extensions::aarch64::{Extensions, host};

    cfg!(target_arch = "aarch64") && !host().contains(Extensions::BF16)
}

/// Compare native code for each instruction of `cases` with the interpreter, with
/// `rounds` random values of the registers. Some operands of each instruction do
/// without the CPU.
fn compare_native_code(cases: &[(u32, u32, [Operand; 3])], rounds: u64, seed: u64) {
    let sides = || [true, false].map(|jit| Side::with_every_extension(SCTLR_M, jit));
    let mut current = sides();
    let random = &mut Random(seed);
    let mut failures = Vec::new();
    // Runs of each instruction that did without the CPU.
    let mut without_help = BTreeMap::new();
    for &(word, bits, operands) in cases {
        // Code for some controls is left to the CPU. The census knows the instructions
        // that this host has no code for.
        current[0].cpu.fpcr = 0;
        let is_native = is_native_vector(&current[0].cpu, word);
        assert!(is_native || lacks_brain_floats(), "{word:#010x}");
        for _ in 0..rounds {
            let seed = random.next();
            let vectors = operands.map(|operand| vector(random, operand, bits));
            for side in &mut current {
                prepare(side, word, seed, vectors);
            }
            let [native, direct] = &mut current;
            let helped = |side: &Side| side.cpu.jit.stats.as_ref().unwrap().helped_instructions;
            let before = helped(native);
            let mode = native.cpu.jit_mode_tag();
            let region = native.cpu.jit_promote_head(mode).expect("a region");
            let attempts = native.cpu.jit_run_fast_chain(region, 64, false).attempts;
            assert!(attempts > 0, "{word:#010x} did not run");
            // An x86-64 host asks the CPU for special floating-point operands, and
            // so does every host for some instructions with FIZ, AH or NEP, and for
            // conversions of SVE with AHP. Without FEAT_FP16, a host asks for FZ16 too.
            let ignores_format = native.cpu.fpcr & FPCR_AHP != 0 && converts_scalable_halves(word)
                || native.cpu.follows_half_controls(word);
            let may_need_help = native.cpu.alternates_fp() || ignores_format || !is_native;
            if cfg!(target_arch = "aarch64") && !may_need_help {
                assert_eq!(helped(native), before, "{word:#010x} needed the CPU");
            }
            *without_help.entry(word).or_insert(0) += u64::from(helped(native) == before);
            for _ in 0..attempts {
                direct.cpu.step_system().unwrap();
            }
            if let Some(difference) = difference(native, direct) {
                let fpcr = direct.cpu.fpcr;
                failures.push(format!(
                    "{word:#010x} with {vectors:#x?} and FPCR {fpcr:#x}: {difference}"
                ));
                current = sides();
                break;
            }
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
    // With SSE2 alone, x86-64 has no code for conversions of halves.
    let has_code_for_all = if cfg!(target_arch = "x86_64") {
        use rax_core::extensions::x86_64::{Extensions, host};
        host().contains(Extensions::SSE42)
    } else {
        !lacks_brain_floats()
    };
    for (word, count) in without_help {
        assert!(
            count != 0 || !has_code_for_all,
            "{word:#010x} always needed the CPU"
        );
    }
}
