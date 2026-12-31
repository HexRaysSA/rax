//! `VCVTPH2PS` and `VCVTPS2PH` of F16C.
//!
//! The arithmetic of the host rounds and raises the exceptions. It works on FP32
//! values whose exponents make its rounding position the one of FP16.

use super::super::emit::{Operand, Split, VPAND, VPANDN, VPOR, VPXOR, Vex, dwords, vex};
use super::{LEFT, RIGHT, SCRATCH, SHIFT_DWORDS, ZERO, spill};

const PMOVZXWD: Vex = vex(2, 1, 0x33);
const PACKUSDW: Vex = vex(2, 1, 0x2B);
const PMINUD: Vex = vex(2, 1, 0x3B);
const PMAXUD: Vex = vex(2, 1, 0x3F);
const PCMPGTD: Vex = vex(1, 1, 0x66);
const PCMPEQD: Vex = vex(1, 1, 0x76);
const PSUBD: Vex = vex(1, 1, 0xFA);
const PADDD: Vex = vex(1, 1, 0xFE);
const CVTDQ2PS: Vex = vex(1, 0, 0x5B);
const ADDPS: Vex = vex(1, 0, 0x58);
const MULPS: Vex = vex(1, 0, 0x59);
const SUBPS: Vex = vex(1, 0, 0x5C);
const CMPPS: Vex = vex(1, 0, 0xC2);
const EQUAL: u8 = 0;
const MOVQ_STORE: Vex = vex(1, 1, 0xD6);
const MOVD_LOAD: Vex = vex(1, 1, 0x6E);
const MOVD_STORE: Vex = vex(1, 1, 0x7E);
const LDMXCSR_STMXCSR: Vex = vex(1, 0, 0xAE);
const LOAD: u8 = 2;
const STORE: u8 = 3;

const SIGN: u32 = 0x8000_0000;
const DIGITS: u32 = !SIGN;
/// Rounding control in MXCSR.
const ROUNDING: u32 = 0x6000;

/// FP32 value of 2 to the power of `exponent`.
const fn power(exponent: i32) -> u32 {
    ((exponent + 127) as u32) << 23
}

/// Difference of the exponent fields for the same number, in an FP32 value.
const REBIAS: u32 = (127 - 15) << 23;
/// Least normal number of FP16.
const LEAST_NORMAL: u32 = power(-14);

/// MXCSR of the instruction, and behind it the one for another rounding mode.
fn control(index: i32) -> Operand {
    match spill(SCRATCH) {
        Operand::State(offset) => Operand::State(offset + 4 * index),
        _ => unreachable!("the spill area is a part of the state"),
    }
}

impl Split<'_> {
    /// `VCVTPH2PS`.
    pub(super) fn convert_from_half(&mut self, long: bool, target: u8, source: Operand) {
        self.write_halves(long, target, |split, upper| {
            let words = split.part(source, false);
            let words = if upper { split.behind(words, 8) } else { words };
            let [sign, value, small, result, other] = split.all_spares();
            split.sse_op(PMOVZXWD, sign, words, None);
            split.get(value, Operand::Register(sign));
            split.sse_op(VPAND, value, dwords(0x7FFF), None);
            split.sse_registers(VPXOR, sign, value);
            split.sse_shift(SHIFT_DWORDS, LEFT, sign, 16);

            // Zero and the denormals are integers in units of 2^-24.
            split.get(small, dwords(0x0400));
            split.sse_registers(PCMPGTD, small, value);
            split.sse_registers(CVTDQ2PS, result, value);
            // The others keep their digits. The largest exponent stays the
            // largest one.
            split.sse_shift(SHIFT_DWORDS, LEFT, value, 13);
            split.get(other, Operand::Register(value));
            split.sse_op(PCMPGTD, other, dwords((0x7C00 << 13) - 1), None);
            split.sse_op(VPAND, other, dwords(REBIAS), None);
            split.sse_registers(PADDD, value, other);
            split.sse_op(PADDD, value, dwords(REBIAS), None);

            split.sse_registers(VPAND, result, small);
            split.get(other, Operand::Register(small));
            split.sse_registers(VPANDN, other, value);
            split.sse_registers(VPOR, result, other);
            split.sse_registers(VPOR, result, sign);
            // Multiply by the unit, or by 1. This also makes a signaling NaN
            // quiet and raises its exception.
            split.sse_op(VPAND, small, dwords(power(-24) ^ power(0)), None);
            split.sse_op(VPXOR, small, dwords(power(0)), None);
            split.sse_registers(MULPS, result, small);
            result
        });
    }

    /// `VCVTPS2PH` to `target`, a register or the memory operand.
    pub(super) fn convert_to_half(
        &mut self,
        long: bool,
        source: u8,
        target: Operand,
        immediate: u8,
    ) {
        let own_mode = (immediate & 4 == 0).then_some(immediate & 3);
        if let Some(mode) = own_mode {
            self.replace_rounding(mode);
        }
        let half = self.register_part(source, false);
        let mut words = self.round_to_words(half);
        if long {
            let lower = spill(SCRATCH + 2);
            self.put(lower, words);
            let half = self.register_part(source, true);
            let upper = self.round_to_words(half);
            words = self.spare(0);
            self.get(words, lower);
            self.sse_registers(PACKUSDW, words, upper);
        } else {
            self.sse_op(PACKUSDW, words, ZERO, None);
        }
        if own_mode.is_some() {
            self.return_rounding();
        }
        match target {
            Operand::Register(register) => {
                self.put_lower(register, words);
                self.clear_upper(register);
            }
            _ if long => self.put(target, words),
            _ => self.sse_op(MOVQ_STORE, words, target, None),
        }
    }

    /// Doublewords with the FP16 values of one half, in the register 2 of the
    /// spares.
    fn round_to_words(&mut self, half: Operand) -> u8 {
        let source = spill(SCRATCH + 1);
        let [mut tiny, step, result, rounded, digits] = self.all_spares();
        let number = tiny;
        self.get(number, half);
        self.put(source, number);

        // A number that is 2^13 times as large as the one with the last bit of
        // the result. It is at least 2^-1, for the denormals, and has the sign of
        // the source, so that a sum rounds in the same direction.
        self.get(step, Operand::Register(number));
        self.sse_op(VPAND, step, dwords(0x7F80_0000), None);
        self.sse_op(PMAXUD, step, dwords(LEAST_NORMAL), None);
        self.sse_op(PMINUD, step, dwords(power(16)), None);
        self.sse_op(PADDD, step, dwords(13 << 23), None);
        self.get(digits, Operand::Register(number));
        self.sse_op(VPAND, digits, dwords(SIGN), None);
        self.sse_registers(VPOR, step, digits);
        self.get(result, Operand::Register(number));
        self.sse_registers(ADDPS, result, step);
        self.get(rounded, Operand::Register(result));
        self.sse_registers(SUBPS, rounded, step);
        // Units of the last bit, which are a denormal of FP16.
        self.sse_registers(PSUBD, result, step);

        // From 2^16, this product overflows like the conversion does.
        let normal = step;
        self.get(normal, Operand::Register(rounded));
        self.sse_op(MULPS, normal, dwords(power(112)), None);
        self.sse_op(VPAND, normal, dwords(DIGITS), None);
        self.sse_shift(SHIFT_DWORDS, RIGHT, normal, 13);
        self.sse_op(PSUBD, normal, dwords((2 * 112) << 10), None);

        self.get(digits, Operand::Register(number));
        self.sse_op(VPAND, digits, dwords(DIGITS), None);
        self.get(tiny, dwords(LEAST_NORMAL));
        self.sse_registers(PCMPGTD, tiny, digits);
        self.sse_registers(VPXOR, result, normal);
        self.sse_registers(VPAND, result, tiny);
        self.sse_registers(VPXOR, result, normal);
        let sign = normal;
        self.get(sign, source);
        self.sse_shift(SHIFT_DWORDS, RIGHT, sign, 16);
        self.sse_op(VPAND, sign, dwords(SIGN >> 16), None);
        self.sse_registers(VPOR, result, sign);

        // An inexact result underflows if the source is tiny after its rounding
        // to 11 bits (Intel SDM Vol. 1, 4.9.1.5). This rounding is the one of
        // numbers from 2^-15 here. Smaller ones are tiny in any case.
        let inexact = rounded;
        self.sse_op(VPAND, inexact, dwords(DIGITS), None);
        self.sse_registers(PCMPEQD, inexact, digits);
        self.sse_registers(VPANDN, inexact, tiny);
        // MXCSR.DAZ makes a denormal of FP32 zero.
        let underflows = digits;
        self.get(underflows, source);
        self.sse_op(CMPPS, underflows, ZERO, Some(EQUAL));
        self.sse_registers(VPANDN, underflows, inexact);
        let (value, step) = (rounded, step);
        self.get(value, source);
        self.sse_registers(VPAND, value, tiny);
        self.get(step, Operand::Register(value));
        self.sse_op(VPAND, step, dwords(SIGN), None);
        self.sse_op(VPOR, step, dwords(power(-2)), None);
        self.sse_registers(ADDPS, value, step);
        self.sse_registers(SUBPS, value, step);
        self.sse_op(VPAND, value, dwords(DIGITS), None);
        tiny = step;
        self.get(tiny, dwords(LEAST_NORMAL));
        self.sse_registers(PCMPGTD, tiny, value);
        self.sse_registers(VPAND, tiny, underflows);
        // The half of an odd FP32 number at the lower end underflows.
        self.sse_op(VPAND, tiny, dwords(power(-126) | 1), None);
        self.sse_op(MULPS, tiny, dwords(power(-1)), None);
        result
    }

    /// Round in the direction `mode` until [`Self::return_rounding`].
    pub(super) fn replace_rounding(&mut self, mode: u8) {
        let value = self.spare(0);
        self.sse_op(LDMXCSR_STMXCSR, STORE, control(0), None);
        self.sse_op(MOVD_LOAD, value, control(0), None);
        self.sse_op(VPAND, value, dwords(!ROUNDING), None);
        self.sse_op(VPOR, value, dwords(u32::from(mode) << 13), None);
        self.sse_op(MOVD_STORE, value, control(1), None);
        self.sse_op(LDMXCSR_STMXCSR, LOAD, control(1), None);
    }

    /// Return to the rounding mode of the guest, and keep the exceptions. The
    /// register 2 of the spares stays as it is.
    pub(super) fn return_rounding(&mut self) {
        let [value, other] = [self.spare(3), self.spare(4)];
        self.sse_op(LDMXCSR_STMXCSR, STORE, control(1), None);
        self.sse_op(MOVD_LOAD, value, control(1), None);
        self.sse_op(VPAND, value, dwords(!ROUNDING), None);
        self.sse_op(MOVD_LOAD, other, control(0), None);
        self.sse_op(VPAND, other, dwords(ROUNDING), None);
        self.sse_registers(VPOR, value, other);
        self.sse_op(MOVD_STORE, value, control(1), None);
        self.sse_op(LDMXCSR_STMXCSR, LOAD, control(1), None);
    }
}
