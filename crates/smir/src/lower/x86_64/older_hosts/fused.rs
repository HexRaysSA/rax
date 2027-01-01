//! Fused multiply-add with one rounding, without FMA.
//!
//! Single precision computes in FP64, where the product is exact. The sum is rounded to
//! odd: an inexact one becomes the number toward zero with its last bit set. The
//! conversion to FP32 then rounds like an exact sum, and raises its exceptions (S. Boldo,
//! G. Melquiond, "Emulation of a FMA and Correctly Rounded Sums: Proved Algorithms Using
//! Rounding to Odd", IEEE Transactions on Computers 57(4), 2008).
//!
//! Double precision splits the product and the sums into a number and its error, as that
//! paper describes. The exponents of its operands must keep the errors above the
//! denormals. Other operands, and NaNs and infinities of both formats, need the exact
//! arithmetic of a function. [`classify`] finds them.

use super::steps::*;

const SHUFPS: Insn = insn(1, 0, 0xC6);
const CVTPS2PD: Insn = insn(1, 0, 0x5A);
const CVTPD2PS: Insn = insn(1, 1, 0x5A);
const UNPCKLPD: Insn = insn(1, 1, 0x14);
const ADDPD: Insn = insn(1, 1, 0x58);
const MULPD: Insn = insn(1, 1, 0x59);
const SUBPD: Insn = insn(1, 1, 0x5C);
const CMPPD: Insn = insn(1, 1, 0xC2);
const EQUAL: u8 = 0;
const NOT_EQUAL: u8 = 4;
const PADDQ: Insn = insn(1, 1, 0xD4);
const PSUBQ: Insn = insn(1, 1, 0xFB);
const PCMPEQQ: Insn = insn(2, 1, 0x29);
const PCMPGTQ: Insn = insn(2, 1, 0x37);
const PMAXSD: Insn = insn(2, 1, 0x3D);

/// MXCSR with all exceptions masked and rounding to nearest.
pub const TO_NEAREST: u32 = 0x1F80;
const SIGN: u64 = 1 << 63;

/// Largest magnitude of the exponent of a factor.
const FACTOR_EXPONENT: u32 = 450;
/// The exponent of an addend is not below the negative of this one.
const ADDEND_EXPONENT: u64 = 960;

/// Slots of a sequence: MXCSR, the operands, the result of the exact arithmetic and
/// numbers in between.
pub const CONTROL: i32 = 0;
pub const MULTIPLICAND: i32 = 3;
pub const MULTIPLIER: i32 = 4;
pub const ADDEND: i32 = 5;
pub const RESULT: i32 = 6;
const PRODUCT: i32 = 7;
const SUM: i32 = 8;
const REST: i32 = RESULT;

/// Operation of an instruction, without the order of its operands.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Fused {
    pub is_double: bool,
    pub is_scalar: bool,
    pub negates_product: bool,
    /// Whether the even and the odd elements subtract the addend.
    pub subtracts: [bool; 2],
}

impl Fused {
    pub fn new(insn: Insn) -> Self {
        let kind = insn.opcode & 0x0F;
        Self {
            is_double: insn.wide,
            is_scalar: kind >= 9 && kind & 1 == 1,
            negates_product: kind >= 0xC,
            subtracts: match kind {
                // VFMADDSUB, VFMSUBADD.
                0x6 => [true, false],
                0x7 => [false, true],
                _ => [kind & 2 != 0; 2],
            },
        }
    }

    /// Argument of the function with the exact arithmetic.
    pub fn descriptor(self) -> u32 {
        let [even, odd] = self.subtracts;
        [
            self.is_double,
            self.is_scalar,
            self.negates_product,
            even,
            odd,
        ]
        .into_iter()
        .enumerate()
        .fold(0, |bits, (index, bit)| bits | u32::from(bit) << index)
    }

    pub fn from_descriptor(descriptor: u32) -> Self {
        let bit = |index: u32| descriptor >> index & 1 != 0;
        Self {
            is_double: bit(0),
            is_scalar: bit(1),
            negates_product: bit(2),
            subtracts: [bit(3), bit(4)],
        }
    }

    /// Bits that change the sign of the FP64 value of the addend, if any do. They repeat
    /// for every pair of elements.
    fn addend_signs(self) -> Option<Value> {
        let [even, odd] = self.subtracts;
        (even || odd).then(|| {
            let sign = |byte: usize| byte % 8 == 7 && self.subtracts[byte / 8];
            bytes(|byte| if sign(byte) { 0x80 } else { 0 })
        })
    }

    /// Bits of the elements that take part.
    fn selected(self) -> Value {
        let size = if self.is_double { 8 } else { 4 };
        bytes(|byte| if byte < size { 0xFF } else { 0 })
    }
}

/// Copy the two factors and the addend to their slots. The sign bits of the result select
/// the elements for which [`fuse`] is not exact.
pub fn classify(
    code: &mut impl Steps,
    operation: Fused,
    operands: [Value; 3],
    free: [u8; 5],
) -> u8 {
    if operation.is_double {
        classify_doubles(code, operation, operands, free)
    } else {
        classify_singles(code, operation, operands, free)
    }
}

/// Fused operation of the numbers in the slots. Returns the one of the `free` registers
/// that holds the result. The elements above that of a scalar have no meaning.
pub fn fuse(code: &mut impl Steps, operation: Fused, free: [u8; 5]) -> u8 {
    if operation.is_double {
        fuse_doubles(code, operation, free)
    } else {
        fuse_singles(code, operation, free)
    }
}

/// Copy an operand to its slot, with zeros for the elements that do not take part, and to
/// `register`.
fn stage_operand(
    code: &mut impl Steps,
    operation: Fused,
    index: i32,
    register: u8,
    operand: Value,
) {
    code.get(register, operand);
    if operation.is_scalar {
        code.step(PAND, register, operation.selected(), None);
    }
    code.put(index, register);
}

/// Elements with a NaN or an infinity.
fn classify_singles(
    code: &mut impl Steps,
    operation: Fused,
    operands: [Value; 3],
    free: [u8; 5],
) -> u8 {
    let [largest, value, ..] = free;
    let [first, second, addend] = operands;
    let digits = dwords(0x7FFF_FFFF);
    stage_operand(code, operation, MULTIPLICAND, largest, first);
    code.step(PAND, largest, digits, None);
    for (index, operand) in [(MULTIPLIER, second), (ADDEND, addend)] {
        stage_operand(code, operation, index, value, operand);
        code.step(PAND, value, digits, None);
        code.registers(PMAXSD, largest, value);
    }
    code.step(PCMPGTD, largest, dwords(0x7F7F_FFFF), None);
    largest
}

/// Fused operation of FP32 numbers, in the last of the `free` registers.
fn fuse_singles(code: &mut impl Steps, operation: Fused, free: [u8; 5]) -> u8 {
    let [high, low, sum, other, result] = free;
    let register = Value::Register;
    let groups = if operation.is_scalar { 1 } else { 2 };
    for group in 0..groups {
        let pair = |index: i32| Value::Slot(16 * index + 8 * group);
        // The product has up to 48 significant bits.
        code.step(CVTPS2PD, high, pair(MULTIPLICAND), None);
        code.step(CVTPS2PD, sum, pair(MULTIPLIER), None);
        code.registers(MULPD, high, sum);
        if operation.negates_product {
            code.step(PXOR, high, qwords(SIGN), None);
        }
        code.step(CVTPS2PD, low, pair(ADDEND), None);
        if let Some(signs) = operation.addend_signs() {
            code.step(PXOR, low, signs, None);
        }

        // Exchange both where the addend is larger.
        code.get(sum, register(high));
        code.step(PAND, sum, qwords(!SIGN), None);
        code.get(other, register(low));
        code.step(PAND, other, qwords(!SIGN), None);
        code.registers(PCMPGTQ, other, sum);
        code.get(sum, register(high));
        code.registers(PXOR, sum, low);
        code.registers(PAND, sum, other);
        code.registers(PXOR, high, sum);
        code.registers(PXOR, low, sum);

        // The difference of the sum and the larger operand is exact in every rounding
        // mode. What is left of the smaller one is the error. It can be rounded itself,
        // but then only its sign counts.
        code.get(sum, register(high));
        code.registers(ADDPD, sum, low);
        code.get(other, register(sum));
        code.registers(SUBPD, other, high);
        code.registers(SUBPD, low, other);
        round_to_odd(code, sum, low, other);
        code.registers(CVTPD2PS, sum, sum);
        if group == 0 {
            code.get(result, register(sum));
        } else {
            code.registers(UNPCKLPD, result, sum);
        }
    }
    result
}

/// Replace `sum`, a rounding of `sum + error`, by the rounding to odd. `error` and `free`
/// change.
fn round_to_odd(code: &mut impl Steps, sum: u8, error: u8, free: u8) {
    let inexact = free;
    code.get(inexact, Value::Register(error));
    code.step(CMPPD, inexact, ZERO, Some(NOT_EQUAL));
    // The sum is too large if the error has the other sign.
    code.registers(PXOR, error, sum);
    code.shift(SHIFT_QWORDS, RIGHT, error, 63);
    code.registers(PAND, error, inexact);
    code.registers(PSUBQ, sum, error);
    code.step(PAND, inexact, qwords(1), None);
    code.registers(POR, sum, inexact);
}

/// Elements whose exponents are not those of the comment on [`fuse_doubles`].
fn classify_doubles(
    code: &mut impl Steps,
    operation: Fused,
    operands: [Value; 3],
    free: [u8; 5],
) -> u8 {
    let [special, value, other, ..] = free;
    let register = Value::Register;
    let [first, second, addend] = operands;
    // The upper doublewords of both factors have the exponents.
    stage_operand(code, operation, MULTIPLIER, value, second);
    stage_operand(code, operation, MULTIPLICAND, special, first);
    code.step(SHUFPS, special, register(value), Some(0xDD));
    code.step(PAND, special, dwords(0x7FFF_FFFF), None);
    code.get(other, dwords((1023 - FACTOR_EXPONENT) << 20));
    code.registers(PCMPGTD, other, special);
    let largest = ((1024 + FACTOR_EXPONENT) << 20) - 1;
    code.step(PCMPGTD, special, dwords(largest), None);
    code.registers(POR, other, special);
    // Zero is no exception.
    code.get(special, slot(MULTIPLICAND));
    for number in [special, value] {
        code.registers(PADDQ, number, number);
        code.step(PCMPEQQ, number, ZERO, None);
    }
    code.step(SHUFPS, special, register(value), Some(0xDD));
    code.registers(PANDN, special, other);

    stage_operand(code, operation, ADDEND, value, addend);
    code.step(PAND, value, qwords(!SIGN), None);
    // The comparisons do not hold for any lower doubleword.
    code.get(other, qwords((1023 - ADDEND_EXPONENT) << 52 | 1 << 31));
    code.registers(PCMPGTD, other, value);
    code.step(PCMPGTD, value, qwords(0x7FEF_FFFF_7FFF_FFFF), None);
    code.registers(POR, value, other);
    code.get(other, slot(ADDEND));
    code.registers(PADDQ, other, other);
    code.step(PCMPEQQ, other, ZERO, None);
    code.registers(PANDN, other, value);
    code.registers(POR, special, other);
    special
}

/// Fused operation of FP64 numbers, in the second of the `free` registers.
///
/// Each factor is zero or has an exponent of at most [`FACTOR_EXPONENT`] in magnitude.
/// The addend is zero or has an exponent from -[`ADDEND_EXPONENT`]. The exact result is
/// then a multiple of 2^-1012, so that nothing here is a denormal, and a tiny result does
/// not exist.
fn fuse_doubles(code: &mut impl Steps, operation: Fused, free: [u8; 5]) -> u8 {
    let [r0, r1, r2, r3, r4] = free;
    let register = Value::Register;
    let control = slot(CONTROL);
    code.step(LDMXCSR_STMXCSR, STORE, control, None);
    code.step(LDMXCSR_STMXCSR, LOAD, dwords(TO_NEAREST), None);
    code.get(r0, slot(ADDEND));
    if let Some(signs) = operation.addend_signs() {
        code.step(PXOR, r0, signs, None);
        code.put(ADDEND, r0);
    }

    // T. J. Dekker's product: halves of 26 bits and a sign have exact products. Integer
    // arithmetic rounds to the upper half.
    let (low_a, low_b, product, high_a, error) = (r0, r1, r2, r3, r4);
    code.get(low_a, slot(MULTIPLICAND));
    if operation.negates_product {
        code.step(PXOR, low_a, qwords(SIGN), None);
    }
    code.get(low_b, slot(MULTIPLIER));
    code.get(product, register(low_a));
    code.registers(MULPD, product, low_b);
    code.put(PRODUCT, product);
    let high_b = error;
    for (low, high) in [(low_a, high_a), (low_b, high_b)] {
        code.get(high, register(low));
        code.step(PADDQ, high, qwords(1 << 26), None);
        code.step(PAND, high, qwords(!((1 << 27) - 1)), None);
        code.registers(SUBPD, low, high);
    }
    code.put(REST, high_b);
    code.registers(MULPD, error, high_a);
    code.registers(SUBPD, error, product);
    code.registers(MULPD, high_a, low_b);
    code.registers(ADDPD, error, high_a);
    let high_b = high_a;
    code.get(high_b, slot(REST));
    code.registers(MULPD, high_b, low_a);
    code.registers(ADDPD, error, high_b);
    code.registers(MULPD, low_a, low_b);
    code.registers(ADDPD, error, low_a);

    // addend + error = r1 + rest
    code.get(r0, slot(ADDEND));
    add_exactly(code, [r0, r4], r1, [r2, r3]);
    code.put(REST, r0);
    // product + r1 = sum + r2
    code.get(r2, slot(PRODUCT));
    add_exactly(code, [r2, r1], r3, [r0, r4]);
    code.put(SUM, r3);
    // The two rests in one number, rounded to odd
    code.get(r1, slot(REST));
    add_exactly(code, [r2, r1], r0, [r3, r4]);
    round_to_odd(code, r0, r2, r1);
    code.step(LDMXCSR_STMXCSR, LOAD, control, None);

    let sum = r3;
    code.get(sum, slot(SUM));
    code.registers(ADDPD, sum, r0);
    // The steps above lose the sign of a zero. It is the one of the rounded product and
    // the addend.
    let (is_zero, zero, addend) = (r1, r2, r0);
    code.get(is_zero, register(sum));
    code.step(CMPPD, is_zero, ZERO, Some(EQUAL));
    code.get(zero, slot(PRODUCT));
    code.registers(PAND, zero, is_zero);
    code.get(addend, slot(ADDEND));
    code.registers(PAND, addend, is_zero);
    code.registers(ADDPD, zero, addend);
    code.registers(PANDN, is_zero, sum);
    code.registers(POR, is_zero, zero);
    is_zero
}

/// D. E. Knuth's sum: write the rounded sum of `a` and `b` to `sum` and its error to `a`.
/// `b` and the other registers change.
fn add_exactly(code: &mut impl Steps, [a, b]: [u8; 2], sum: u8, [part, other]: [u8; 2]) {
    code.get(sum, Value::Register(a));
    code.registers(ADDPD, sum, b);
    code.get(part, Value::Register(sum));
    code.registers(SUBPD, part, a);
    code.get(other, Value::Register(sum));
    code.registers(SUBPD, other, part);
    code.registers(SUBPD, a, other);
    code.registers(SUBPD, b, part);
    code.registers(ADDPD, a, b);
}
