//! Conversions between FP16 and FP32 without F16C.

use super::steps::*;

const PMOVZXWD: Insn = insn(2, 1, 0x33);
const CVTDQ2PS: Insn = insn(1, 0, 0x5B);
const ADDPS: Insn = insn(1, 0, 0x58);
const SUBPS: Insn = insn(1, 0, 0x5C);
const MULPS: Insn = insn(1, 0, 0x59);
const CMPPS: Insn = insn(1, 0, 0xC2);
const EQUAL: u8 = 0;
const PADDD: Insn = insn(1, 1, 0xFE);
const PSUBD: Insn = insn(1, 1, 0xFA);
const PMINUD: Insn = insn(2, 1, 0x3B);
const PMAXUD: Insn = insn(2, 1, 0x3F);

const SIGN: u32 = 1 << 31;
/// All bits of FP32 without the sign.
const DIGITS: u32 = !SIGN;
/// Rounding mode in MXCSR.
const ROUNDING: u32 = 3 << 13;

/// FP32 number 2^`exponent`.
const fn power(exponent: i32) -> u32 {
    ((127 + exponent) as u32) << 23
}

/// Smallest number that is no denormal of FP16.
const LEAST_NORMAL: u32 = power(-14);
/// Difference of the exponent biases, in the place of the exponent of FP32.
const REBIAS: u32 = (127 - 15) << 23;

/// Slot with the source of [`halves_from_singles`].
const SOURCE: i32 = 1;

/// The FP32 values of the four FP16 numbers in the lower half of `source`. Returns the
/// one of the `free` registers that holds them.
pub fn singles_from_halves(code: &mut impl Steps, source: Value, free: [u8; 5]) -> u8 {
    let [sign, value, small, result, other] = free;
    code.step(PMOVZXWD, sign, source, None);
    code.get(value, Value::Register(sign));
    code.step(PAND, value, dwords(0x7FFF), None);
    code.registers(PXOR, sign, value);
    code.shift(SHIFT_DWORDS, LEFT, sign, 16);

    // Zero and the denormals are integers in units of 2^-24.
    code.get(small, dwords(0x0400));
    code.registers(PCMPGTD, small, value);
    code.registers(CVTDQ2PS, result, value);
    // The others keep their digits. The largest exponent stays the largest one.
    code.shift(SHIFT_DWORDS, LEFT, value, 13);
    code.get(other, Value::Register(value));
    code.step(PCMPGTD, other, dwords((0x7C00 << 13) - 1), None);
    code.step(PAND, other, dwords(REBIAS), None);
    code.registers(PADDD, value, other);
    code.step(PADDD, value, dwords(REBIAS), None);

    code.registers(PAND, result, small);
    code.get(other, Value::Register(small));
    code.registers(PANDN, other, value);
    code.registers(POR, result, other);
    code.registers(POR, result, sign);
    // Multiply by the unit, or by 1. This also makes a signaling NaN quiet and raises
    // its exception.
    code.step(PAND, small, dwords(power(-24) ^ power(0)), None);
    code.step(PXOR, small, dwords(power(0)), None);
    code.registers(MULPS, result, small);
    result
}

/// Doublewords with the FP16 values of the four FP32 numbers in `source`. Returns the
/// one of the `free` registers that holds them, which is the third one. The slot 1
/// changes.
pub fn halves_from_singles(code: &mut impl Steps, source: Value, free: [u8; 5]) -> u8 {
    let [mut tiny, step, result, rounded, digits] = free;
    let number = tiny;
    code.get(number, source);
    code.put(SOURCE, number);
    let source = slot(SOURCE);

    // A number that is 2^13 times as large as the one with the last bit of the result.
    // It is at least 2^-1, for the denormals, and has the sign of the source, so that a
    // sum rounds in the same direction.
    code.get(step, Value::Register(number));
    code.step(PAND, step, dwords(0x7F80_0000), None);
    code.step(PMAXUD, step, dwords(LEAST_NORMAL), None);
    code.step(PMINUD, step, dwords(power(16)), None);
    code.step(PADDD, step, dwords(13 << 23), None);
    code.get(digits, Value::Register(number));
    code.step(PAND, digits, dwords(SIGN), None);
    code.registers(POR, step, digits);
    code.get(result, Value::Register(number));
    code.registers(ADDPS, result, step);
    code.get(rounded, Value::Register(result));
    code.registers(SUBPS, rounded, step);
    // Units of the last bit, which are a denormal of FP16.
    code.registers(PSUBD, result, step);

    // From 2^16, this product overflows like the conversion does.
    let normal = step;
    code.get(normal, Value::Register(rounded));
    code.step(MULPS, normal, dwords(power(112)), None);
    code.step(PAND, normal, dwords(DIGITS), None);
    code.shift(SHIFT_DWORDS, RIGHT, normal, 13);
    code.step(PSUBD, normal, dwords((2 * 112) << 10), None);

    code.get(digits, Value::Register(number));
    code.step(PAND, digits, dwords(DIGITS), None);
    code.get(tiny, dwords(LEAST_NORMAL));
    code.registers(PCMPGTD, tiny, digits);
    code.registers(PXOR, result, normal);
    code.registers(PAND, result, tiny);
    code.registers(PXOR, result, normal);
    let sign = normal;
    code.get(sign, source);
    code.shift(SHIFT_DWORDS, RIGHT, sign, 16);
    code.step(PAND, sign, dwords(SIGN >> 16), None);
    code.registers(POR, result, sign);

    // An inexact result underflows if the source is tiny after its rounding to 11 bits
    // (Intel SDM Vol. 1, 4.9.1.5). This rounding is the one of numbers from 2^-15 here.
    // Smaller ones are tiny in any case.
    let inexact = rounded;
    code.step(PAND, inexact, dwords(DIGITS), None);
    code.registers(PCMPEQD, inexact, digits);
    code.registers(PANDN, inexact, tiny);
    // MXCSR.DAZ makes a denormal of FP32 zero.
    let underflows = digits;
    code.get(underflows, source);
    code.step(CMPPS, underflows, ZERO, Some(EQUAL));
    code.registers(PANDN, underflows, inexact);
    let value = rounded;
    code.get(value, source);
    code.registers(PAND, value, tiny);
    code.get(step, Value::Register(value));
    code.step(PAND, step, dwords(SIGN), None);
    code.step(POR, step, dwords(power(-2)), None);
    code.registers(ADDPS, value, step);
    code.registers(SUBPS, value, step);
    code.step(PAND, value, dwords(DIGITS), None);
    tiny = step;
    code.get(tiny, dwords(LEAST_NORMAL));
    code.registers(PCMPGTD, tiny, value);
    code.registers(PAND, tiny, underflows);
    // The half of an odd FP32 number at the lower end underflows.
    code.step(PAND, tiny, dwords(power(-126) | 1), None);
    code.step(MULPS, tiny, dwords(power(-1)), None);
    result
}

/// Round in the direction `mode` until [`return_rounding`]. The `controls` are two
/// positions in the slots.
pub fn replace_rounding(code: &mut impl Steps, mode: u8, controls: [i32; 2], free: u8) {
    let controls = controls.map(Value::Slot);
    code.step(LDMXCSR_STMXCSR, STORE, controls[0], None);
    code.step(MOVD_LOAD, free, controls[0], None);
    code.step(PAND, free, dwords(!ROUNDING), None);
    code.step(POR, free, dwords(u32::from(mode) << 13), None);
    code.step(MOVD_STORE, free, controls[1], None);
    code.step(LDMXCSR_STMXCSR, LOAD, controls[1], None);
}

/// Return to the rounding mode of the guest, and keep the exceptions.
pub fn return_rounding(code: &mut impl Steps, controls: [i32; 2], free: [u8; 2]) {
    let controls = controls.map(Value::Slot);
    let [value, other] = free;
    code.step(LDMXCSR_STMXCSR, STORE, controls[1], None);
    code.step(MOVD_LOAD, value, controls[1], None);
    code.step(PAND, value, dwords(!ROUNDING), None);
    code.step(MOVD_LOAD, other, controls[0], None);
    code.step(PAND, other, dwords(ROUNDING), None);
    code.registers(POR, value, other);
    code.step(MOVD_STORE, value, controls[1], None);
    code.step(LDMXCSR_STMXCSR, LOAD, controls[1], None);
}
