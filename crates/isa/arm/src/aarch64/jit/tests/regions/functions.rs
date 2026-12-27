//! SVE instructions for elementary functions, searches and saturated sums, and
//! the operations that the runtime computes for native code, with operands at
//! the limits of their cases, compared with the interpreter.

use super::encodings::{Side, difference, element};
use super::vectors::is_native_vector;
use super::*;
use crate::aarch64::execute::math::FPCR_ALTERNATE;
use crate::aarch64::jit::tests::walker::Random;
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
    /// Integers around the exponents of the format, and far beyond them.
    Exponent,
    /// One of three numbers.
    Common,
    /// Numbers whose products are close to a limit or between two results.
    Extreme,
    Any,
}

use Operand::{Any, BrainFloat, Common, Exponent, Extreme, Float};

/// An instruction with elements of so many bits in Z1, Z2 and Z3.
const CASES: [(u32, u32, [Operand; 3]); 38] = [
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
];

/// The operations that the runtime computes for native code, and the operands in
/// their registers 1, 2 and 3 with the size of an element.
const RUNTIME_CASES: [(u32, u32, Operand); 30] = [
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
];

fn value(random: &mut Random, operand: Operand, bits: u32) -> u64 {
    let any = random.next();
    match operand {
        Float => element(random, bits),
        BrainFloat => element(random, 2 * bits) >> bits,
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
                side.prepare(word, 1, seed);
                side.cpu.fpcr &= !FPCR_ALTERNATE;
                for (number, vector) in (1..).zip(vectors) {
                    side.cpu.set_simd(number, vector);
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

/// The CPU follows FIZ, AH and NEP, and knows vectors of 256 bits.
#[test]
fn the_runtime_leaves_other_modes_to_the_cpu() {
    let mut side = Side::with_every_extension(SCTLR_M, true);
    for (word, ..) in RUNTIME_CASES {
        side.prepare(word, 1, u64::from(word));
        for (fpcr, executes) in [
            (0, true),
            (1 << 0, false),
            (1 << 1, false),
            (1 << 2, false),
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
    let sides = || [true, false].map(|jit| Side::with_every_extension(SCTLR_M, jit));
    let mut current = sides();
    let random = &mut Random(0x5e1e);
    let mut failures = Vec::new();
    for (word, bits, operands) in CASES {
        // Code for some controls is left to the CPU.
        current[0].cpu.fpcr = 0;
        assert!(is_native_vector(&current[0].cpu, word), "{word:#010x}");
        for _ in 0..ROUNDS {
            let seed = random.next();
            let vectors = operands.map(|operand| vector(random, operand, bits));
            for side in &mut current {
                side.prepare(word, 1, seed);
                for (number, vector) in (1..).zip(vectors) {
                    side.cpu.set_simd(number, vector);
                }
            }
            let [native, direct] = &mut current;
            let helped = |side: &Side| side.cpu.jit.stats.as_ref().unwrap().helped_instructions;
            let before = helped(native);
            let mode = native.cpu.jit_mode_tag();
            let region = native.cpu.jit_promote_head(mode).expect("a region");
            let attempts = native.cpu.jit_run_fast_chain(region, 64, false).attempts;
            assert!(attempts > 0, "{word:#010x} did not run");
            // An x86-64 host asks the CPU for special floating-point operands.
            if cfg!(target_arch = "aarch64") {
                assert_eq!(helped(native), before, "{word:#010x} needed the CPU");
            }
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
}
