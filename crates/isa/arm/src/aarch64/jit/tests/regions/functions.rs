//! SVE instructions for elementary functions, searches and saturated sums, with
//! operands at the limits of their cases, compared with the interpreter.

use super::encodings::{Side, difference, element};
use super::vectors::is_native_vector;
use super::*;
use crate::aarch64::jit::tests::walker::Random;

/// Repetitions of an instruction, each with other operands, rounding modes and
/// flush controls.
const ROUNDS: u64 = 300;

/// What the elements of a register hold.
#[derive(Clone, Copy, Debug)]
enum Operand {
    /// Floating-point numbers, most of them special ones.
    Float,
    /// Integers around the exponents of the format, and far beyond them.
    Exponent,
    /// One of three numbers.
    Common,
    /// Numbers whose products are close to a limit or between two results.
    Extreme,
    Any,
}

use Operand::{Any, Common, Exponent, Extreme, Float};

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

fn value(random: &mut Random, operand: Operand, bits: u32) -> u64 {
    let any = random.next();
    match operand {
        Float => element(random, bits),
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
