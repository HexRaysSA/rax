//! Scalar VFP data processing.
//!
//! The host runs with the guest's control bits, which select the same NaN,
//! flush and rounding behavior in both architectures, and accumulates the
//! same exception flags. The module `vfp11` has the checks for the units
//! that differ.

use super::asm::{Reg, Shift, Shifted, System, Transfer};
use super::{AddImmediate, Emitter, HostFeatures, STATE, T0, T1, T2, VECTOR};
use crate::abi::aarch32::region::A32NativeState;
use crate::lower::cross::arm::aarch32::region::copies::{View, view};
use crate::lower::cross::arm::aarch32::region::emit::Label;
use crate::lower::cross::arm::aarch32::region::scalar::{
    Binary, Precision, Rounding, Scalar, Unary,
};

/// Holds a result that has no copy.
const D: Reg = 0;
/// Hold halves, which have no copy.
const N: Reg = 1;
const M: Reg = 2;
const PRODUCT: Reg = 3;

/// The `ftype` field.
fn format(precision: Precision) -> u32 {
    let ftype = match precision {
        Precision::Single => 0,
        Precision::Double => 1,
        Precision::Half => 3,
    };
    ftype << 22
}

fn two_source(op: Binary, precision: Precision, d: Reg, n: Reg, m: Reg) -> u32 {
    0x1e20_0800
        | format(precision)
        | u32::from(m) << 16
        | (op as u32) << 12
        | u32::from(n) << 5
        | u32::from(d)
}

/// Operation of the one-source class.
fn one_source(opcode: u32, precision: Precision, d: Reg, m: Reg) -> u32 {
    0x1e20_4000 | format(precision) | opcode << 15 | u32::from(m) << 5 | u32::from(d)
}

/// The `rmode` and `opcode` fields of a conversion to an integer.
fn conversion(rounding: Rounding, signed: bool) -> u32 {
    let (rmode, opcode) = match rounding {
        Rounding::Nearest => (0, 0b000),
        Rounding::PlusInfinity => (1, 0b000),
        Rounding::MinusInfinity => (2, 0b000),
        Rounding::Zero => (3, 0b000),
        Rounding::TiesAway => (0, 0b100),
    };
    rmode << 19 | (opcode | u32::from(!signed)) << 16
}

/// The base of a conversion between a 32-bit integer and a floating-point
/// register, with the number of fraction bits.
fn integer_conversion(precision: Precision, fraction: u8) -> u32 {
    let base = if fraction == 0 {
        0x1e20_0000
    } else {
        0x1e00_0000 | (64 - u32::from(fraction)) << 10
    };
    base | format(precision)
}

/// Conversion of the integer in one S register to a single in another, with the
/// number of fraction bits.
fn single_from_word(signed: bool, fraction: u8, d: Reg, m: Reg) -> u32 {
    let base = if fraction == 0 {
        0x5e21_d800
    } else {
        0x5f00_e400 | (64 - u32::from(fraction)) << 16
    };
    base | u32::from(!signed) << 29 | u32::from(m) << 5 | u32::from(d)
}

/// The opposite conversion. `None` if there is no such instruction.
fn word_from_single(signed: bool, fraction: u8, rounding: Rounding, d: Reg, m: Reg) -> Option<u32> {
    let base = match (rounding, fraction) {
        (Rounding::Nearest, 0) => 0x5e21_a800,
        (Rounding::MinusInfinity, 0) => 0x5e21_b800,
        (Rounding::TiesAway, 0) => 0x5e21_c800,
        (Rounding::PlusInfinity, 0) => 0x5ea1_a800,
        (Rounding::Zero, 0) => 0x5ea1_b800,
        (Rounding::Zero, _) => 0x5f00_fc00 | (64 - u32::from(fraction)) << 16,
        _ => return None,
    };
    Some(base | u32::from(!signed) << 29 | u32::from(m) << 5 | u32::from(d))
}

/// Whether the host has the instructions for `scalar`, or replacements of them.
pub(super) fn is_supported(scalar: &Scalar, features: &HostFeatures) -> bool {
    match scalar {
        Scalar::Binary { precision, .. }
        | Scalar::MultiplyAccumulate { precision, .. }
        | Scalar::Unary { precision, .. }
        | Scalar::Compare { precision, .. }
        | Scalar::Round { precision, .. }
        | Scalar::FromInteger { precision, .. }
        | Scalar::ToInteger { precision, .. } => *precision != Precision::Half || features.fp16,
        Scalar::ToBrain { .. } => features.bf16,
        Scalar::Select { .. }
        | Scalar::Resize { .. }
        | Scalar::MoveHalf { .. }
        | Scalar::Constant { .. } => true,
    }
}

impl Emitter {
    /// Emits an operation that [`is_supported`]. `live` are the condition
    /// flags that later code reads. `special` is where the results go that a
    /// VFP11 computes differently.
    pub(super) fn scalar(&mut self, scalar: &Scalar, live: u8, special: Option<Label>) {
        if scalar.is_floating() {
            self.use_guest_fp();
        }
        match *scalar {
            Scalar::Binary {
                op,
                precision,
                d,
                n,
                m,
            } => {
                let n = self.operand(view(precision, n));
                let m = self.operand(view(precision, m));
                let result = view(precision, d);
                let d = self.destination(result);
                self.asm.word(two_source(op, precision, d, n, m));
                let is_sum = matches!(op, Binary::Add | Binary::Subtract);
                self.check_result(d, precision, is_sum, special);
                self.result(d, result);
            }
            Scalar::MultiplyAccumulate {
                negates_product,
                negates_addend,
                fused,
                precision,
                d,
                n,
                m,
            } => {
                let result = view(precision, d);
                let d = self.update(result);
                let n = self.operand(view(precision, n));
                let m = self.operand(view(precision, m));
                if fused {
                    // The bit named o0 negates the product relative to the
                    // addend.
                    let word = 0x1f00_0000
                        | format(precision)
                        | u32::from(negates_addend) << 21
                        | u32::from(m) << 16
                        | u32::from(negates_product != negates_addend) << 15
                        | u32::from(d) << 10
                        | u32::from(n) << 5
                        | u32::from(d);
                    self.asm.word(word);
                } else {
                    // The negation follows the rounding, so that it also
                    // applies to a NaN and to a directed rounding.
                    let multiply = if negates_product {
                        Binary::MultiplyNegate
                    } else {
                        Binary::Multiply
                    };
                    self.asm
                        .word(two_source(multiply, precision, PRODUCT, n, m));
                    if negates_addend {
                        const FNEG: u32 = 0x1e21_4000;
                        self.asm
                            .word(FNEG | format(precision) | u32::from(d) << 5 | u32::from(d));
                    }
                    self.asm
                        .word(two_source(Binary::Add, precision, d, d, PRODUCT));
                }
                self.check_result(d, precision, true, special);
                self.result(d, result);
            }
            Scalar::Unary {
                op,
                precision,
                d,
                m,
            } => {
                let m = self.operand(view(precision, m));
                let result = view(precision, d);
                let d = self.destination(result);
                self.asm.word(one_source(op as u32, precision, d, m));
                if op == Unary::SquareRoot {
                    self.check_result(d, precision, false, special);
                }
                self.result(d, result);
            }
            Scalar::Compare {
                signals,
                precision,
                n,
                m,
            } => self.compare(signals, precision, n, m, live != 0),
            Scalar::Select {
                condition,
                precision,
                d,
                n,
                m,
            } => {
                // The single-precision form moves a zero-extended half as
                // well.
                let (moved, n, m) = if precision == Precision::Half {
                    for (vt, first) in [(N, n), (M, m)] {
                        self.settle(View { first, words: 1 });
                        let offset = u32::from(first) * 4;
                        self.asm.transfer(Transfer::LdrH, vt, VECTOR, offset);
                    }
                    (Precision::Single, N, M)
                } else {
                    let n = self.operand(view(precision, n));
                    (precision, n, self.operand(view(precision, m)))
                };
                let result = view(precision, d);
                let d = self.destination(result);
                self.asm.word(
                    0x1e20_0c00
                        | format(moved)
                        | u32::from(m) << 16
                        | (condition as u32) << 12
                        | u32::from(n) << 5
                        | u32::from(d),
                );
                self.result(d, result);
            }
            Scalar::Round {
                rounding,
                exact,
                precision,
                d,
                m,
            } => {
                let opcode = match rounding {
                    // FRINTX rounds as FPCR selects.
                    _ if exact => 14,
                    Rounding::Nearest => 8,
                    Rounding::PlusInfinity => 9,
                    Rounding::MinusInfinity => 10,
                    Rounding::Zero => 11,
                    Rounding::TiesAway => 12,
                };
                let m = self.operand(view(precision, m));
                let result = view(precision, d);
                let d = self.destination(result);
                self.asm.word(one_source(opcode, precision, d, m));
                self.result(d, result);
            }
            Scalar::Resize { from, to, d, m } => {
                let m = self.operand_at(from, m);
                let opcode = match to {
                    Precision::Single => 4,
                    Precision::Double => 5,
                    Precision::Half => 7,
                };
                if to == Precision::Half {
                    self.asm.word(one_source(opcode, from, D, m));
                    self.check_result(D, to, false, special);
                    self.write_half(D, d);
                } else {
                    let result = view(to, d / 4);
                    let d = self.destination(result);
                    self.asm.word(one_source(opcode, from, d, m));
                    self.check_result(d, to, false, special);
                    self.result(d, result);
                }
            }
            Scalar::ToBrain { d, m } => {
                const BFCVT: u32 = 6;
                let m = self.operand_at(Precision::Single, m);
                // The encoding has the type field of double precision.
                self.asm.word(one_source(BFCVT, Precision::Double, D, m));
                self.write_half(D, d);
            }
            Scalar::FromInteger {
                signed,
                bits,
                fraction,
                precision,
                d,
                m,
            } => {
                let result = view(precision, d);
                if precision == Precision::Single && bits == 32 {
                    let m = self.operand(view(precision, m));
                    let d = self.destination(result);
                    self.asm.word(single_from_word(signed, fraction, d, m));
                    self.result(d, result);
                    return;
                }
                let size = if bits == 16 { 1 } else { 2 };
                self.element_to_core(T0, m * 4, size, signed && bits == 16);
                let opcode = 0b010 | u32::from(!signed);
                let d = self.destination(result);
                self.asm.word(
                    integer_conversion(precision, fraction)
                        | opcode << 16
                        | u32::from(T0) << 5
                        | u32::from(d),
                );
                self.result(d, result);
            }
            Scalar::ToInteger {
                signed,
                bits: _,
                fraction,
                words,
                rounding,
                precision,
                d,
                m,
            } => {
                let m = self.operand(view(precision, m));
                if precision == Precision::Single
                    && words == 1
                    && let Some(word) = word_from_single(signed, fraction, rounding, 0, m)
                {
                    let result = View { first: d, words };
                    let d = self.destination(result);
                    self.asm.word(word | u32::from(d));
                    self.result(d, result);
                    return;
                }
                self.asm.word(
                    integer_conversion(precision, fraction)
                        | conversion(rounding, signed)
                        | u32::from(m) << 5
                        | u32::from(T0),
                );
                if words == 2 && signed {
                    self.asm.sxtw(T0, T0);
                }
                self.result_from_core(T0, View { first: d, words });
            }
            Scalar::MoveHalf { clears, d, m } => {
                self.element_to_core(T0, m, 1, false);
                if clears {
                    self.result_from_core(T0, view(Precision::Single, d / 4));
                } else {
                    self.element_from_core(T0, d, 1);
                }
            }
            Scalar::Constant { value, words, d } => {
                self.constant_x(T0, value, T2);
                self.result_from_core(T0, View { first: d, words });
            }
        }
    }

    /// Emits a [`Scalar::is_halfword_conversion`]. The runtime converts the
    /// numbers that might not fit 16 bits. Leaves the condition flags alone.
    pub(super) fn halfword_conversion(&mut self, scalar: &Scalar, site: u32, live: u8) {
        let Scalar::ToInteger {
            signed,
            fraction,
            precision,
            m,
            ..
        } = *scalar
        else {
            unreachable!("{scalar:?} is not a conversion to an integer");
        };
        // The stub returns with the control bits of this point, so they must
        // already be those that the conversion leaves.
        self.use_guest_fp();
        let service = self.service_stub(site);
        let special = self.near_label(service.slow);
        self.bind_service(service.retry);
        // The position and the width of the exponent in the word that has it,
        // and its bias.
        let (size, offset, position, width, bias) = match precision {
            Precision::Half => (1, 0, 10, 5, 15),
            Precision::Single => (2, 0, 23, 8, 127),
            Precision::Double => (2, 4, 20, 11, 1023),
        };
        // The magnitude of a number in range is below a power of two. The
        // sign bit makes a negative number large.
        let (integer_bits, width) = if signed { (15, width) } else { (16, width + 1) };
        let limit = bias + integer_bits - u32::from(fraction);
        self.element_to_core(T0, m * 4 + offset, size, false);
        self.asm.ubfx(T0, T0, position, width);
        self.asm.add_immediate(AddImmediate::Sub, T0, T0, limit);
        self.asm.tbz(T0, 31, special);
        self.scalar(scalar, live, None);
        self.bind_service(service.resume);
    }

    /// VCMP and VCMPE. The host sets its condition flags as the guest sets
    /// FPSCR.NZCV, so the guest's condition flags move out of the way.
    fn compare(&mut self, signals: bool, precision: Precision, n: u8, m: Option<u8>, keeps: bool) {
        const FCMP: u32 = 0x1e20_2000;
        const WITH_ZERO: u32 = 1 << 3;
        const SIGNALS: u32 = 1 << 4;
        let n = self.operand(view(precision, n));
        let second = match m {
            Some(m) => u32::from(self.operand(view(precision, m))) << 16,
            None => WITH_ZERO,
        };
        if keeps {
            self.asm.mrs(T1, System::Nzcv);
        }
        let signals = if signals { SIGNALS } else { 0 };
        self.asm
            .word(FCMP | format(precision) | second | signals | u32::from(n) << 5);
        self.asm.mrs(T0, System::Nzcv);
        if keeps {
            self.asm.msr(System::Nzcv, T1);
        }
        self.asm
            .transfer(Transfer::Ldr, T2, STATE, A32NativeState::FPSCR_OFFSET);
        self.asm.ubfx(T2, T2, 0, 28);
        self.asm.shifted(Shifted::Orr, T0, T0, T2, Shift::Lsl, 0);
        self.asm
            .transfer(Transfer::Str, T0, STATE, A32NativeState::FPSCR_OFFSET);
    }

    /// The operand at a byte offset of the register file, which can be the
    /// upper half of a word.
    fn operand_at(&mut self, precision: Precision, byte: u8) -> Reg {
        if byte % 4 == 0 {
            return self.operand(view(precision, byte / 4));
        }
        self.settle(View::word_at(byte));
        self.asm
            .transfer(Transfer::LdrH, M, VECTOR, u32::from(byte));
        M
    }

    /// Stores a half at a byte offset of the register file. The other halfword
    /// of the word stays as it is.
    fn write_half(&mut self, vt: Reg, byte: u8) {
        let word = View::word_at(byte);
        self.settle(word);
        self.asm
            .transfer(Transfer::StrH, vt, VECTOR, u32::from(byte));
        self.written(word);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Expected words are from `llvm-mc -triple=aarch64 -mattr=+fullfp16`.
    #[test]
    fn class_encodings_match_the_reference_assembler() {
        let gpr = u32::from(T0);
        let from_single = u32::from(N) << 5;
        let to_word = |signed, fraction, rounding| {
            word_from_single(signed, fraction, rounding, 3, 9).unwrap()
        };
        for (word, expected) in [
            // fnmul s0, s1, s2
            (
                two_source(Binary::MultiplyNegate, Precision::Single, 0, 1, 2),
                0x1e22_8820,
            ),
            // fsqrt d0, d2
            (one_source(3, Precision::Double, D, 2), 0x1e61_c040),
            // ucvtf s3, s9
            (single_from_word(false, 0, 3, 9), 0x7e21_d923),
            // scvtf s3, s9
            (single_from_word(true, 0, 3, 9), 0x5e21_d923),
            // ucvtf s3, s9, #5
            (single_from_word(false, 5, 3, 9), 0x7f3b_e523),
            // scvtf s3, s9, #5
            (single_from_word(true, 5, 3, 9), 0x5f3b_e523),
            // fcvtzs s3, s9
            (to_word(true, 0, Rounding::Zero), 0x5ea1_b923),
            // fcvtzu s3, s9
            (to_word(false, 0, Rounding::Zero), 0x7ea1_b923),
            // fcvtns s3, s9
            (to_word(true, 0, Rounding::Nearest), 0x5e21_a923),
            // fcvtps s3, s9
            (to_word(true, 0, Rounding::PlusInfinity), 0x5ea1_a923),
            // fcvtms s3, s9
            (to_word(true, 0, Rounding::MinusInfinity), 0x5e21_b923),
            // fcvtau s3, s9
            (to_word(false, 0, Rounding::TiesAway), 0x7e21_c923),
            // fcvtzs s3, s9, #5
            (to_word(true, 5, Rounding::Zero), 0x5f3b_fd23),
            // fcvtzu s3, s9, #5
            (to_word(false, 5, Rounding::Zero), 0x7f3b_fd23),
            // fcvtas w15, s1
            (
                integer_conversion(Precision::Single, 0)
                    | conversion(Rounding::TiesAway, true)
                    | from_single
                    | gpr,
                0x1e24_002f,
            ),
            // fcvtzs w15, s1, #5
            (
                integer_conversion(Precision::Single, 5)
                    | conversion(Rounding::Zero, true)
                    | from_single
                    | gpr,
                0x1e18_ec2f,
            ),
            // scvtf d0, w15, #32
            (
                integer_conversion(Precision::Double, 32) | 0b010 << 16 | gpr << 5,
                0x1e42_81e0,
            ),
        ] {
            assert_eq!(word, expected, "{word:#010x}");
        }
    }
}
