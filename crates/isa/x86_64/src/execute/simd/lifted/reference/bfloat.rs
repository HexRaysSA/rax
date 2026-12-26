//! Values of VDPBF16PS, VCVTNEPS2BF16 and VCVTNE2PS2BF16. They round to the
//! nearest number, treat subnormal numbers as zeros and return zeros for them
//! whatever MXCSR says.

use super::{Exact, Format, Rounding, SINGLE};
use crate::cpu::X86_64Vcpu;
use crate::execute::simd::avx512::operands::{get_zmm, set_zmm};
use crate::execute::simd::lifted::tests::{CODE, DATA, cpu, step};
use crate::execute::simd::lifted::{evaluations, with_operations};
use vm_memory::{Bytes, GuestAddress};

const BFLOAT: Format = Format {
    exponent_bits: 8,
    fraction_bits: 7,
};
/// The upper half of a doubleword, which holds a BF16 number as the same number
/// in single precision.
const UPPER: u32 = 0xFFFF_0000;
/// All rounding and flush modes, and no exception masked.
const HOSTILE_MXCSR: u32 = 0xE040;

/// Doublewords of a vector register.
type Lanes = [u32; 16];

fn without_subnormals(number: u32) -> u64 {
    let number = u64::from(number);
    if SINGLE.is_denormal(number) {
        number & SINGLE.sign()
    } else {
        number
    }
}

/// `first * second + third` in single precision with one rounding.
fn multiply_add(first: u32, second: u32, third: u32) -> u32 {
    let sources = [first, second, third].map(without_subnormals);
    if let Some(&nan) = sources.iter().find(|&&source| SINGLE.is_nan(source)) {
        return (nan | SINGLE.quiet()) as u32;
    }
    let [first, second, third] = sources;
    let product_sign = (first ^ second) & SINGLE.sign();
    let infinite = SINGLE.is_infinite(first) || SINGLE.is_infinite(second);
    let zero = SINGLE.is_zero(first) || SINGLE.is_zero(second);
    let opposes = SINGLE.is_infinite(third) && third & SINGLE.sign() != product_sign;
    let result = if infinite && (zero || opposes) {
        SINGLE.indefinite()
    } else if infinite {
        product_sign | SINGLE.infinity()
    } else if SINGLE.is_infinite(third) {
        third
    } else if zero && SINGLE.is_zero(third) {
        // Zeros of different signs give +0.
        product_sign & third
    } else if zero {
        third
    } else {
        let (left, right) = (SINGLE.exact(first), SINGLE.exact(second));
        let product = Exact {
            negative: product_sign != 0,
            significand: left.significand * right.significand,
            exponent: left.exponent + right.exponent,
        };
        sum(product, SINGLE.exact(third))
    };
    without_subnormals(result as u32) as u32
}

/// The rounded sum of a number other than zero and any number.
fn sum(first: Exact, second: Exact) -> u64 {
    let top = |value: &Exact| match value.significand {
        0 => i32::MIN,
        significand => value.exponent + 127 - significand.leading_zeros() as i32,
    };
    let (larger, smaller) = if top(&first) >= top(&second) {
        (first, second)
    } else {
        (second, first)
    };
    // The larger number has at most 48 bits. Bits of the smaller one below
    // the unit are far behind the last bit of the result, so that one bit
    // stands for all of them.
    let unit = larger.exponent - 60;
    let shift = smaller.exponent - unit;
    let aligned = if smaller.significand == 0 {
        0
    } else if shift >= 0 {
        smaller.significand << shift
    } else {
        let shift = shift.unsigned_abs().min(127);
        let kept = smaller.significand >> shift;
        kept | u128::from(kept << shift != smaller.significand)
    };
    let signed = |negative: bool, magnitude: u128| {
        let magnitude = magnitude as i128;
        if negative { -magnitude } else { magnitude }
    };
    let total =
        signed(larger.negative, larger.significand << 60) + signed(smaller.negative, aligned);
    if total == 0 {
        return 0;
    }
    let value = Exact {
        negative: total < 0,
        significand: total.unsigned_abs(),
        exponent: unit,
    };
    SINGLE.encode(value, Rounding::Nearest, false).0
}

fn dot_product(first: u32, second: u32, accumulator: u32) -> u32 {
    let odd = multiply_add(first & UPPER, second & UPPER, accumulator);
    multiply_add(first << 16, second << 16, odd)
}

fn convert(number: u32) -> u16 {
    let number = without_subnormals(number);
    let sign = number & SINGLE.sign();
    let bits = if SINGLE.is_nan(number) {
        number >> 16 | BFLOAT.quiet()
    } else if SINGLE.is_zero(number) || SINGLE.is_infinite(number) {
        number >> 16
    } else {
        let magnitude = SINGLE.exact(number & !sign);
        sign >> 16 | BFLOAT.encode(magnitude, Rounding::Nearest, false).0
    };
    bits as u16
}

/// Two BF16 numbers in the lower and the upper half.
fn halves([low, high]: [u16; 2]) -> u32 {
    u32::from(low) | u32::from(high) << 16
}

fn expected(name: &str, first: &Lanes, second: &Lanes, old: &Lanes) -> Lanes {
    let words = |source: &Lanes, lane: usize| [source[lane], source[lane + 1]].map(convert);
    std::array::from_fn(|lane| match (name, lane) {
        ("vdpbf16ps", _) => dot_product(first[lane], second[lane], old[lane]),
        ("vcvtneps2bf16", 0..8) => halves(words(second, 2 * lane)),
        ("vcvtneps2bf16", _) => 0,
        (_, 0..8) => halves(words(second, 2 * lane)),
        _ => halves(words(first, 2 * (lane - 8))),
    })
}

/// SplitMix64.
fn random(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut value = *state;
    value = (value ^ (value >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    value = (value ^ (value >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    value ^ (value >> 31)
}

/// BF16 pairs and single-precision numbers whose products and sums overflow,
/// underflow and cancel in many ways.
fn operands(state: &mut u64) -> [Lanes; 3] {
    let limits: Vec<u32> = SINGLE
        .samples()
        .into_iter()
        .map(|number| number as u32)
        .collect();
    // One range of exponents for each case.
    let center = random(state) % 256;
    let spread = 1 + random(state) % 24;
    let mut number = || {
        let bits = random(state);
        if bits % 8 == 0 {
            return limits[(bits >> 8) as usize % limits.len()];
        }
        let exponent = center + (bits >> 8) % spread;
        let fraction = [0, 0x7F_FFFF, 0x7F_0000, 0x7F_8000][(bits >> 16) as usize % 4];
        let sign = (bits >> 24 & 1) << 31;
        (sign | (exponent & 0xFF) << 23 | bits >> 32 & fraction) as u32
    };
    let mut result = [[0; 16]; 3];
    for lane in 0..16 {
        let [first, second] = [0; 2].map(|_| {
            let [low, high] = [number() >> 16, number() & UPPER];
            low | high
        });
        let third = number();
        result[0][lane] = if third & 7 == 0 { number() } else { first };
        result[1][lane] = if third & 7 == 1 { number() } else { second };
        // Often the negated product, so that the sum cancels.
        let product = multiply_add(result[0][lane] & UPPER, result[1][lane] & UPPER, 0);
        result[2][lane] = if third & 3 == 2 {
            product ^ 0x8000_0000 ^ (third >> 8 & 1)
        } else {
            third
        };
    }
    result
}

fn words(lanes: &Lanes) -> [u64; 8] {
    std::array::from_fn(|word| u64::from(lanes[2 * word]) | u64::from(lanes[2 * word + 1]) << 32)
}

fn run(cpu: &mut X86_64Vcpu, rip: u64, [first, second, old]: &[Lanes; 3]) -> [u64; 8] {
    set_zmm(cpu, 0, words(first));
    set_zmm(cpu, 1, words(second));
    set_zmm(cpu, 2, words(old));
    cpu.regs.rip = rip;
    cpu.regs.k[1] = u64::MAX;
    cpu.mxcsr = HOSTILE_MXCSR;
    step(cpu).unwrap();
    assert_eq!(cpu.mxcsr, HOSTILE_MXCSR);
    get_zmm(cpu, 2)
}

/// The handlers and the lifted operations, which perform masked operands in
/// memory here, agree with the model.
#[test]
fn bfloat_results_follow_the_definitions() {
    let mut state = 0x6266_3136;
    for (name, prefix, opcode) in [
        ("vdpbf16ps", 2, 0x52),
        ("vcvtneps2bf16", 2, 0x72),
        ("vcvtne2ps2bf16", 3, 0x72),
    ] {
        // zmm2 is the destination. The first source is zmm0 except for
        // VCVTNEPS2BF16, which requires that field to be unused. The second
        // source is zmm1 or [rbx] with the opmask k1.
        let register = [0x62, 0xF2, 0x7C | prefix, 0x48, opcode, 0xD1];
        let in_memory = [0x62, 0xF2, 0x7C | prefix, 0x49, opcode, 0x13];
        let (mut cpu, memory) = cpu(&register);
        memory
            .write_slice(&in_memory, GuestAddress(CODE + 16))
            .unwrap();
        for case in 0..4000 {
            let sources = operands(&mut state);
            let [first, second, old] = &sources;
            let model = words(&expected(name, first, second, old));
            let context = || format!("{name} case {case} {first:08x?} {second:08x?} {old:08x?}");

            let result = run(&mut cpu, CODE, &sources);
            assert_eq!(result, model, "handler: {}", context());

            let bytes: Vec<u8> = second.iter().flat_map(|lane| lane.to_le_bytes()).collect();
            memory.write_slice(&bytes, GuestAddress(DATA)).unwrap();
            let before = evaluations();
            let result = with_operations(|| run(&mut cpu, CODE + 16, &sources));
            assert_eq!(evaluations(), before + 1);
            assert_eq!(result, model, "operations: {}", context());
        }
    }
}

/// The model itself, for sums whose exact value is easy to see.
#[test]
fn the_model_rounds_once() {
    let one = 1f32.to_bits();
    let small = 2f32.powi(-24).to_bits();
    let smaller = 2f32.powi(-60).to_bits();
    // Half a unit rounds to even, and more than half a unit rounds up.
    assert_eq!(multiply_add(one, small, one), one);
    assert_eq!(multiply_add(one, small, one + 1), one + 2);
    let more_than_half = (2f32.powi(-24) * (1.0 + 2f32.powi(-7))).to_bits();
    assert_eq!(multiply_add(one, more_than_half, one), one + 1);
    assert_eq!(multiply_add(one, smaller, one), one);
    let minus_one = (-1f32).to_bits();
    assert_eq!(multiply_add(one, one, minus_one), 0);
    assert_eq!(multiply_add(minus_one, 0, 0), 0);
    assert_eq!(multiply_add(minus_one, 0, 1 << 31), 1 << 31);
    // Subnormal operands and results.
    let least = f32::MIN_POSITIVE.to_bits();
    assert_eq!(multiply_add(one, least - 1, one), one);
    assert_eq!(multiply_add(least, 0.5f32.to_bits(), 0), 0);
    assert_eq!(convert(one | 0x8000), 0x3F80);
    assert_eq!(convert(one | 0x1_8000), 0x3F82);
    assert_eq!(convert(f32::MAX.to_bits()), 0x7F80);
    assert_eq!(convert(least - 1), 0);
}
