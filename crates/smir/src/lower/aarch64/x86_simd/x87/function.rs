//! Functions of the top of the x87 stack: constants, classification, roots,
//! remainders, scaling and decimal numbers.
//!
//! As in the other calculations, operands that are not normal numbers or zeros,
//! and results that are not, need the instruction helper.

use crate::abi::aarch64::x86_guest::X86A64ExtState;
use crate::ir::ops::X86X87Constant;
use crate::ir::types::{ArmReg, OpWidth};
use crate::lower::LowerError;

use super::super::graph::{X_ADD, X_AND, X_EOR, X_ORR, X_SUB};
use super::code::{
    ADC, ADCS, ADDS, Code, EQ, FCVTZU_W, FSQRT, GT, HI, HS, INVERT, LO, LS, LSLV, LSRV, LT, MI,
    MUL, NE, PL, SBCS, SUBS, UCVTF, UDIV, XZR,
};
use super::number::LOW;
use super::{
    A_EXP, A_SIG, B_EXP, B_SIG, EXT_STATE, FSW_C1, FSW_CONDITIONS, SIGN, STATUS, T0, T1, T2, Tag,
};

/// Exponent of the result.
const V_EXPONENT: u8 = 20;
/// One for a negative dividend.
const V_SIGN: u8 = 21;
const V_DIVIDEND: u8 = 22;
/// The part of the quotient that comes from its first bit.
const V_QUOTIENT: u8 = 23;
/// One if the remainder is only a partial one.
const V_PARTIAL: u8 = 24;
/// Scratch of the estimate of a root.
const V_ROOT: u8 = 22;

const FSW_C0: u64 = 1 << 8;
const FSW_C2: u64 = 1 << 10;
const FSW_C3: u64 = 1 << 14;

impl Code<'_> {
    /// Push a constant, which has 64 bits in every precision and depends on the
    /// rounding mode.
    pub(super) fn load_constant(&mut self, constant: X86X87Constant) -> Result<(), LowerError> {
        // The significand rounded down, whether rounding to nearest increases
        // it, and the exponent. FLD1 and FLDZ are exact.
        let (significand, nearest_is_up, exponent) = match constant {
            X86X87Constant::Zero => (0, None, 0),
            X86X87Constant::One => (1 << 63, None, 0x3fff),
            X86X87Constant::Log2Ten => (0xd49a_784b_cd1b_8afe, Some(false), 0x4000),
            X86X87Constant::Log2E => (0xb8aa_3b29_5c17_f0bb, Some(true), 0x3fff),
            X86X87Constant::Pi => (0xc90f_daa2_2168_c234, Some(true), 0x4000),
            X86X87Constant::Log10Two => (0x9a20_9a84_fbcf_f798, Some(true), 0x3ffd),
            X86X87Constant::LnTwo => (0xb172_17f7_d1cf_79ab, Some(true), 0x3ffe),
        };
        self.mov_imm(B_SIG, significand)?;
        if let Some(nearest_is_up) = nearest_is_up {
            self.load_field(T0, X86A64ExtState::FCW_OFFSET);
            self.bits(T0, T0, 10, 2)?;
            if nearest_is_up {
                // Modes 0, to nearest, and 2, up.
                self.not(T0, T0);
                self.and_imm(T0, T0, 1)?;
            } else {
                self.shift_right(T1, T0, 1)?;
                self.x3(X_AND | INVERT, T0, T1, T0);
            }
            self.x3(X_ADD, B_SIG, B_SIG, T0);
        }
        self.mov_imm(B_EXP, exponent)?;
        self.push(Tag::OfNumber)
    }

    /// Set the condition codes to the class of ST(0), which can be any value or
    /// an empty register.
    pub(super) fn examine(&mut self) -> Result<(), LowerError> {
        self.physical_index(T1, 0)?;
        self.shift_left(T0, T1, 1)?;
        self.load_field(B_EXP, X86A64ExtState::FTW_OFFSET);
        self.x3(LSRV, B_EXP, B_EXP, T0);
        // The tag of an empty register is three.
        self.not(B_EXP, B_EXP);
        self.and_imm(B_EXP, B_EXP, 3)?;
        self.element_base(T1, T1);
        self.load(A_SIG, T1, X86A64ExtState::X87_OFFSET, 8);
        self.load(A_EXP, T1, X86A64ExtState::X87_OFFSET + 8, 8);
        self.bits(T0, A_EXP, 0, 15)?;

        self.mov_imm(STATUS, FSW_C3 | FSW_C0)?;
        let empty = self.branch_if_zero(B_EXP);
        let has_exponent = self.branch_if_nonzero(T0);
        self.mov_imm(STATUS, FSW_C3)?;
        let zero = self.branch_if_zero(A_SIG);
        self.mov_imm(STATUS, FSW_C3 | FSW_C2)?;
        let denormal = self.branch();

        self.land(has_exponent)?;
        self.mov_imm(STATUS, 0)?;
        self.shift_right(T1, A_SIG, 63)?;
        let unsupported = self.branch_if_zero(T1);
        self.mov_imm(STATUS, FSW_C2)?;
        self.add_imm(T0, T0, 1)?;
        self.shift_right(T0, T0, 15)?;
        let normal = self.branch_if_zero(T0);
        self.mov_imm(STATUS, FSW_C2 | FSW_C0)?;
        self.shift_left(T1, A_SIG, 1)?;
        let infinity = self.branch_if_zero(T1);
        self.mov_imm(STATUS, FSW_C0)?;

        for class in [empty, zero, denormal, unsupported, normal, infinity] {
            self.land(class)?;
        }
        self.bits(T0, A_EXP, 15, 1)?;
        self.x3_shifted(X_ORR, STATUS, STATUS, T0, FSW_C1.trailing_zeros());
        self.finish_status(Some(STATUS), FSW_CONDITIONS, 0)
    }

    /// Replace A, which is ST(0), by its exponent and push its significand.
    pub(super) fn extract(&mut self) -> Result<(), LowerError> {
        self.require_number(A_SIG, A_EXP)?;
        self.fail_if_zero(A_SIG);
        self.unbiased_exponent(T0, A_EXP)?;
        self.to_v(V_EXPONENT, T0);
        self.mov(B_SIG, A_SIG);
        self.and_imm(B_EXP, A_EXP, SIGN)?;
        self.orr_imm(B_EXP, B_EXP, 0x3fff)?;
        self.push(Tag::OfNumber)?;
        self.from_v(B_SIG, V_EXPONENT);
        self.integer_to_number()?;
        self.put(1, B_SIG, B_EXP, Tag::OfNumber)
    }

    /// Add the integer part of B, which is ST(1), to the exponent of A, which is
    /// ST(0).
    pub(super) fn scale(&mut self) -> Result<(), LowerError> {
        self.require_number(A_SIG, A_EXP)?;
        self.require_number(B_SIG, B_EXP)?;
        let is_zero = self.branch_if_zero(A_SIG);

        self.unbiased_exponent(T0, B_EXP)?;
        // The exponents of a larger number would be out of range.
        self.compare_imm(T0, 15)?;
        self.fail_if(GT);
        self.mov_imm(T1, 63)?;
        self.x3(X_SUB, T1, T1, T0);
        self.x3(LSRV, T1, B_SIG, T1);
        self.compare_imm(T0, 0)?;
        self.select(T1, XZR, T1, MI);
        self.shift_right(T0, B_EXP, 15)?;
        self.compare_imm(T0, 0)?;
        self.negate_unless(T1, T1, EQ);

        self.bits(T0, A_EXP, 0, 15)?;
        self.x3(X_ADD, T0, T0, T1);
        self.add_imm(T1, T0, -1)?;
        self.mov_imm(B_EXP, 0x7ffd)?;
        self.compare(T1, B_EXP);
        self.fail_if(HI);
        self.insert(A_EXP, T0, 0, 15)?;
        self.land(is_zero)?;
        self.put(0, A_SIG, A_EXP, Tag::OfNumber)?;
        self.finish_status(None, FSW_C1, 0)
    }

    /// Round A to an integer that is an extended number.
    pub(super) fn round_to_integral(&mut self) -> Result<(), LowerError> {
        self.require_number(A_SIG, A_EXP)?;
        self.load_rounding_mode()?;
        self.mov_imm(STATUS, 0)?;
        let is_zero = self.branch_if_zero(A_SIG);
        self.unbiased_exponent(T0, A_EXP)?;
        self.compare_imm(T0, 62)?;
        let is_integral = self.branch_if(GT);
        self.round_to_magnitude()?;
        self.shift_right(A_EXP, A_EXP, 15)?;
        self.magnitude_to_number(A_SIG, A_EXP)?;
        self.land(is_zero)?;
        self.land(is_integral)
    }

    /// Replace A by its square root.
    ///
    /// The significand has 128 bits as the radicand and 64 bits as the root. A
    /// root of 32 bits comes from the upper half of the radicand, and a division
    /// gives the others (Zimmermann, Karatsuba Square Root, algorithm SqrtRem).
    pub(super) fn square_root(&mut self) -> Result<(), LowerError> {
        let root = B_SIG;
        // The only bit of the lower half of the radicand that can be set.
        let last_bit = B_EXP;

        self.require_number(A_SIG, A_EXP)?;
        self.require_rounding_mode(true)?;
        self.mov_imm(STATUS, 0)?;
        let is_zero = self.branch_if_zero(A_SIG);
        self.shift_right(T0, A_EXP, 15)?;
        self.fail_if_nonzero(T0);
        // Half of the exponent; an even one shifts the radicand by one bit.
        self.mov_imm(T1, 0x3fff)?;
        self.x3(X_ADD, T0, A_EXP, T1);
        self.not(T1, T0);
        self.and_imm(T1, T1, 1)?;
        self.shift_right(T0, T0, 1)?;
        self.to_v(V_EXPONENT, T0);
        self.x3(X_AND, last_bit, A_SIG, T1);
        self.x3(LSRV, A_SIG, A_SIG, T1);

        // The estimate for the upper half can be wrong by one. The conversion and
        // the root must not change the exception flags of the guest.
        self.lowerer.emit_sysreg(T2, ArmReg::Fpsr, true)?;
        self.x3(UCVTF, V_ROOT, A_SIG, 0);
        self.x3(FSQRT, V_ROOT, V_ROOT, 0);
        self.x3(FCVTZU_W, root, V_ROOT, 0);
        self.lowerer.emit_sysreg(T2, ArmReg::Fpsr, false)?;
        self.msub(A_SIG, root, root, A_SIG);
        self.x3_shifted(X_ADD, T0, A_SIG, root, 1);
        self.add_imm(T0, T0, -1)?;
        self.compare_imm(A_SIG, 0)?;
        self.select(A_SIG, T0, A_SIG, MI);
        self.set_if(T0, MI);
        self.x3(X_SUB, root, root, T0);
        self.x3_shifted(X_SUB, T0, A_SIG, root, 1);
        self.add_imm(T0, T0, -1)?;
        self.compare_imm(T0, 0)?;
        self.select(A_SIG, A_SIG, T0, MI);
        self.set_if(T0, PL);
        self.x3(X_ADD, root, root, T0);

        // Divide the remainder and the next 32 bits by twice the root. Both have
        // a zero as their last bit here, which the division omits.
        self.shift_left(T0, A_SIG, 31)?;
        self.x3_shifted(X_ORR, T0, T0, last_bit, 30);
        self.x3(UDIV, T1, T0, root);
        self.msub(T0, T1, root, T0);
        self.x3_shifted(X_ADD, A_SIG, T1, root, 32);
        // The new remainder has 65 bits and a sign: X22 and X20.
        let (high, low) = (B_EXP, A_EXP);
        self.shift_left(low, T0, 33)?;
        self.shift_right(high, T0, 31)?;
        self.x3(MUL, T0, T1, T1);
        self.shift_right(T1, T1, 32)?;
        self.x3(SUBS, low, low, T0);
        self.x3(SBCS, high, high, T1);
        let is_floor = self.branch_if(PL);
        self.add_imm(A_SIG, A_SIG, -1)?;
        // Add twice the root and, as a carry, one.
        self.compare(XZR, XZR);
        self.x3(ADCS, low, low, A_SIG);
        self.x3(ADC, high, high, XZR);
        self.x3(ADDS, low, low, A_SIG);
        self.x3(ADC, high, high, XZR);
        self.land(is_floor)?;

        // The root continues with more than one half if the remainder is larger
        // than it.
        self.compare(A_SIG, low);
        self.set_if(T1, LO);
        self.x3(X_ORR, T1, T1, high);
        self.x3(X_ORR, T0, low, high);
        self.compare_imm(T0, 0)?;
        self.set_if(LOW, NE);
        self.x3_shifted(X_ORR, LOW, LOW, T1, 63);
        self.mov_imm(A_EXP, 0)?;
        self.from_v(T0, V_EXPONENT);
        self.round()?;
        self.land(is_zero)
    }

    /// Replace A, which is ST(0), by its remainder of the division by B, which
    /// is ST(1), and set the condition codes. The quotient is truncated or, with
    /// `nearest`, rounded to nearest. If it has more than 64 bits, the remainder
    /// is that of the first 63 bits.
    pub(super) fn remainder(&mut self, nearest: bool) -> Result<(), LowerError> {
        self.require_number(A_SIG, A_EXP)?;
        self.require_number(B_SIG, B_EXP)?;
        self.fail_if_zero(B_SIG);
        let mut unchanged = vec![self.branch_if_zero(A_SIG)];
        let distance = T2;
        self.bits(T0, A_EXP, 0, 15)?;
        self.bits(T1, B_EXP, 0, 15)?;
        self.shift_right(distance, A_EXP, 15)?;
        self.to_v(V_SIGN, distance);
        self.x3(X_SUB, distance, T0, T1);
        self.compare_imm(distance, 0)?;
        let is_large = self.branch_if(PL);
        let mut rounded_to_one = None;
        if nearest {
            // A quotient between one half and one becomes one.
            self.add_imm(distance, distance, 1)?;
            unchanged.push(self.branch_if_nonzero(distance));
            self.compare(A_SIG, B_SIG);
            unchanged.push(self.branch_if(LS));
            self.x3(X_SUB, T1, A_SIG, B_SIG);
            self.x3(X_SUB, A_SIG, B_SIG, T1);
            self.to_v(V_EXPONENT, T0);
            self.from_v(A_EXP, V_SIGN);
            self.eor_imm(A_EXP, A_EXP, 1)?;
            self.mov_imm(T0, 1)?;
            rounded_to_one = Some(self.branch());
        } else {
            unchanged.push(self.branch());
        }

        self.land(is_large)?;
        self.mov_imm(B_EXP, 0)?;
        self.compare_imm(distance, 64)?;
        let is_complete = self.branch_if(LO);
        self.add_imm(T1, T0, -63)?;
        self.mov_imm(distance, 63)?;
        self.mov_imm(B_EXP, 1)?;
        self.land(is_complete)?;
        self.to_v(V_EXPONENT, T1);
        self.to_v(V_PARTIAL, B_EXP);
        self.divide_significands(distance)?;
        self.from_v(A_EXP, V_SIGN);
        self.from_v(T2, V_PARTIAL);
        let is_partial = self.branch_if_nonzero(T2);
        if nearest {
            // Compare the remainder with its distance to the divisor. With an odd
            // quotient, equality is enough.
            self.x3(X_SUB, T1, B_SIG, A_SIG);
            self.and_imm(T2, T0, 1)?;
            self.x3(X_SUB, T2, T1, T2);
            self.compare(A_SIG, T2);
            self.select(A_SIG, T1, A_SIG, HI);
            self.set_if(T2, HI);
            self.x3(X_ADD, T0, T0, T2);
            self.x3(X_EOR, A_EXP, A_EXP, T2);
        }
        if let Some(branch) = rounded_to_one {
            self.land(branch)?;
        }
        // The low three bits of the quotient are C1, C3 and C0.
        self.and_imm(STATUS, T0, 1)?;
        self.shift_left(STATUS, STATUS, FSW_C1.trailing_zeros())?;
        self.bits(T1, T0, 1, 1)?;
        self.x3_shifted(X_ORR, STATUS, STATUS, T1, FSW_C3.trailing_zeros());
        self.bits(T1, T0, 2, 1)?;
        self.x3_shifted(X_ORR, STATUS, STATUS, T1, FSW_C0.trailing_zeros());
        let has_status = self.branch();
        self.land(is_partial)?;
        // The other condition codes are undefined and stay the same.
        self.load_field(STATUS, X86A64ExtState::FSW_OFFSET);
        self.keep_bits(STATUS, FSW_CONDITIONS & !FSW_C2, T1)?;
        self.orr_imm(STATUS, STATUS, FSW_C2)?;
        self.land(has_status)?;

        let is_zero = self.branch_if_zero(A_SIG);
        self.clz(T1, A_SIG);
        self.x3(LSLV, A_SIG, A_SIG, T1);
        self.from_v(T0, V_EXPONENT);
        self.x3(X_SUB, T0, T0, T1);
        self.compare_imm(T0, 1)?;
        self.fail_if(LT);
        let is_normal = self.branch();
        self.land(is_zero)?;
        self.mov_imm(T0, 0)?;
        self.land(is_normal)?;
        self.x3_shifted(X_ORR, A_EXP, T0, A_EXP, 15);
        let done = self.branch();
        for branch in unchanged {
            self.land(branch)?;
        }
        self.mov_imm(STATUS, 0)?;
        self.land(done)?;
        self.put(0, A_SIG, A_EXP, Tag::OfNumber)?;
        self.finish_status(Some(STATUS), FSW_CONDITIONS, 0)
    }

    /// Divide the significand of A, shifted to the left by `distance` bits, by
    /// that of B. X19 becomes the remainder, and the low bits of X16 are those
    /// of the quotient. `distance` is less than 64.
    fn divide_significands(&mut self, distance: u8) -> Result<(), LowerError> {
        self.x3(SUBS, T0, A_SIG, B_SIG);
        self.select(A_SIG, T0, A_SIG, HS);
        self.set_if(T0, HS);
        self.x3(LSLV, T0, T0, distance);
        self.to_v(V_QUOTIENT, T0);
        // The remainder is less than the divisor, so the quotient of the other
        // bits has at most 64 bits.
        self.not(T0, distance);
        self.x3(LSLV, T1, A_SIG, distance);
        self.to_v(V_DIVIDEND, T1);
        self.shift_right(A_SIG, A_SIG, 1)?;
        self.x3(LSRV, A_SIG, A_SIG, T0);
        self.shift_right(T1, T1, 32)?;
        self.shift_right(B_EXP, B_SIG, 32)?;
        self.quotient_digit()?;
        self.from_v(T1, V_DIVIDEND);
        self.bits(T1, T1, 0, 32)?;
        self.quotient_digit()?;
        self.lowerer.load_ext_pointer(EXT_STATE);
        self.from_v(T1, V_QUOTIENT);
        self.x3(X_ADD, T0, T0, T1);
        Ok(())
    }

    /// Convert the 18 decimal digits and the sign in X21 and X22 to an extended
    /// number there. Digits above nine count with their value.
    pub(super) fn decimal_to_number(&mut self) -> Result<(), LowerError> {
        self.and_imm(T2, B_EXP, 0xff)?;
        self.shift_right(B_EXP, B_EXP, 15)?;
        for (register, steps) in [(T2, 1), (B_SIG, 4)] {
            for step in 0..steps {
                let (shift, mask, weight) = [
                    (4, 0x0f0f_0f0f_0f0f_0f0f, 10),
                    (8, 0x00ff_00ff_00ff_00ff, 100),
                    (16, 0x0000_ffff_0000_ffff, 10_000),
                    (32, 0x0000_0000_ffff_ffff, 100_000_000),
                ][step];
                self.shift_right(T0, register, shift)?;
                self.and_imm(T0, T0, mask)?;
                self.and_imm(register, register, mask)?;
                self.mov_imm(T1, weight)?;
                self.madd(register, T0, T1, register);
            }
        }
        self.mov_imm(T1, 10_000_000_000_000_000)?;
        self.madd(B_SIG, T2, T1, B_SIG);
        self.magnitude_to_number(B_SIG, B_EXP)
    }

    /// Round A to an integer and convert it to 18 decimal digits and a sign in
    /// X19 and X20.
    pub(super) fn number_to_decimal(&mut self) -> Result<(), LowerError> {
        /// Digits in X19.
        const LOW_DIGITS: u64 = 16;
        self.require_number(A_SIG, A_EXP)?;
        self.load_rounding_mode()?;
        self.mov_imm(STATUS, 0)?;
        let is_zero = self.branch_if_zero(A_SIG);
        self.unbiased_exponent(T0, A_EXP)?;
        self.compare_imm(T0, 59)?;
        self.fail_if(GT);
        self.round_to_magnitude()?;
        self.mov_imm(T1, 1_000_000_000_000_000_000)?;
        self.compare(A_SIG, T1);
        self.fail_if(HS);
        self.land(is_zero)?;

        let digits = B_EXP;
        self.mov_imm(T1, 10)?;
        self.mov_imm(T2, LOW_DIGITS)?;
        let next_digit = self.position();
        self.x3(UDIV, T0, A_SIG, T1);
        self.msub(A_SIG, T0, T1, A_SIG);
        self.extr(digits, A_SIG, digits, 4);
        self.mov(A_SIG, T0);
        self.add_imm(T2, T2, -1)?;
        self.repeat_if_nonzero(T2, next_digit)?;
        self.x3(UDIV, T0, A_SIG, T1);
        self.msub(A_SIG, T0, T1, A_SIG);
        self.and_imm(A_EXP, A_EXP, SIGN)?;
        self.x3(X_ORR, A_EXP, A_EXP, A_SIG);
        self.x3_shifted(X_ORR, A_EXP, A_EXP, T0, 4);
        self.mov(A_SIG, digits);
        Ok(())
    }

    /// Convert the signed integer in X21 to an extended number in X21 and X22.
    pub(super) fn integer_to_number(&mut self) -> Result<(), LowerError> {
        const ASR_63: u32 = (0b10 << 22) | (63 << 10);
        self.shift_right(B_EXP, B_SIG, 63)?;
        // The magnitude is `(x ^ sign) - sign`.
        self.x3(X_ORR | ASR_63, T0, XZR, B_SIG);
        self.x3(X_EOR, B_SIG, B_SIG, T0);
        self.x3(X_SUB, B_SIG, B_SIG, T0);
        self.magnitude_to_number(B_SIG, B_EXP)
    }

    /// Convert an integer and its sign, which is zero or one, to an extended
    /// number. Zero keeps its sign.
    fn magnitude_to_number(&mut self, magnitude: u8, sign: u8) -> Result<(), LowerError> {
        self.shift_left(sign, sign, 15)?;
        let is_zero = self.branch_if_zero(magnitude);
        self.clz(T0, magnitude);
        self.x3(LSLV, magnitude, magnitude, T0);
        // The exponent of the most significant bit is 63 minus its distance.
        self.mov_imm(T1, 0x3fff + 63)?;
        self.x3(X_SUB, T0, T1, T0);
        self.x3(X_ORR, sign, sign, T0);
        self.land(is_zero)
    }
}
