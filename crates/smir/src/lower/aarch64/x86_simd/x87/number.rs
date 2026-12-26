//! Calculations with extended numbers in integer registers.
//!
//! The operands are normal numbers or zeros. Before rounding, a result is a
//! significand of 128 bits: X19 has the upper half and X30 the lower half, in
//! which bit 0 also stands for all bits that did not fit.

use crate::abi::aarch64::x86_guest::X86A64ExtState;
use crate::ir::ops::{X86X87FloatWidth, X86X87IntWidth};
use crate::lower::LowerError;

use super::super::super::Aarch64Lowerer;
use super::super::graph::{X_ADD, X_AND, X_EOR, X_ORR, X_SUB};
use super::code::{
    ADDS, Code, EQ, GT, HI, HS, INVERT, LO, LSLV, LSRV, MI, MUL, NE, SBC, SBCS, SHIFT_RIGHT, SUBS,
    TST, UDIV, UMULH, UMULL, XZR,
};
use super::{A_EXP, A_SIG, B_EXP, B_SIG, EXT_STATE, SIGN, STATUS, T0, T1, T2};

/// Set in the status if the operands need the instruction helper.
const FAILURE: u64 = 1 << 16;
/// Position of the precision exception flag in the status word.
const PE_BIT: u32 = 5;
/// Position of C1, which is set if rounding increased the magnitude.
const C1_BIT: u32 = 9;

/// Values that a division keeps outside the general-purpose registers.
const V_EXPONENT: u8 = 20;
const V_SIGN: u8 = 21;
const V_DIGIT: u8 = 22;

/// The significand of the result and, up to rounding, its upper half.
const HIGH: u8 = A_SIG;
pub(super) const LOW: u8 = T2;
/// Rounding mode of a conversion to an integer.
const MODE: u8 = B_EXP;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum NumberRoutine {
    /// A plus B.
    Add,
    Multiply,
    /// A divided by B.
    Divide,
    /// C0 for A less than B, C3 for equality.
    Compare,
    /// The IEEE format of A in X19.
    Narrow(X86X87FloatWidth),
    /// The integer of A in X19.
    ToInteger {
        width: X86X87IntWidth,
        truncate: bool,
    },
}

impl Aarch64Lowerer {
    pub(super) fn emit_x87_number_routine(
        &mut self,
        routine: NumberRoutine,
    ) -> Result<(), LowerError> {
        let mut code = Code::new(self);
        code.enter_core();
        code.require_number(A_SIG, A_EXP)?;
        match routine {
            NumberRoutine::Add => code.add_numbers()?,
            NumberRoutine::Multiply => code.multiply_numbers()?,
            NumberRoutine::Divide => code.divide_numbers()?,
            NumberRoutine::Compare => code.compare_numbers()?,
            NumberRoutine::Narrow(X86X87FloatWidth::F32) => code.narrow_number(8, 23)?,
            NumberRoutine::Narrow(X86X87FloatWidth::F64) => code.narrow_number(11, 52)?,
            NumberRoutine::ToInteger { width, truncate } => {
                let bits = match width {
                    X86X87IntWidth::I16 => 16,
                    X86X87IntWidth::I32 => 32,
                    X86X87IntWidth::I64 => 64,
                };
                code.number_to_integer(bits, truncate)?;
            }
        }
        code.leave_core(STATUS, FAILURE)
    }
}

impl Code<'_> {
    /// Fail unless the control word masks the precision exception and rounds to
    /// nearest and, for arithmetic, has a precision of 53 or 64 bits.
    pub(super) fn require_rounding_mode(&mut self, is_arithmetic: bool) -> Result<(), LowerError> {
        const PRECISION_MASK: u64 = 1 << 5;
        const ROUNDING: u64 = 0b11 << 10;
        /// Set for 53 and for 64 bits.
        const PRECISION: u64 = 1 << 9;
        let expected = PRECISION_MASK | if is_arithmetic { PRECISION } else { 0 };
        self.load_field(T0, X86A64ExtState::FCW_OFFSET);
        self.keep_bits(T0, expected | ROUNDING, T1)?;
        self.mov_imm(T1, expected)?;
        self.x3(X_EOR, T0, T0, T1);
        self.fail_if_nonzero(T0);
        Ok(())
    }

    /// Add the operands, whose signs decide between addition and subtraction of
    /// the magnitudes.
    fn add_numbers(&mut self) -> Result<(), LowerError> {
        self.require_number(B_SIG, B_EXP)?;
        self.require_rounding_mode(true)?;

        // Make A the operand with the larger magnitude.
        self.bits(T0, A_EXP, 0, 15)?;
        self.bits(T1, B_EXP, 0, 15)?;
        self.compare(A_SIG, B_SIG);
        self.x3(SBCS, XZR, T0, T1);
        let ordered = self.branch_if(HS);
        self.swap(A_SIG, B_SIG);
        self.swap(A_EXP, B_EXP);
        self.swap(T0, T1);
        self.land(ordered)?;
        self.x3(X_SUB, T1, T0, T1);
        // Bit 15 tells whether the signs differ.
        self.x3(X_EOR, B_EXP, B_EXP, A_EXP);

        // Align B: X21 and X30 become the shifted significand.
        self.compare_imm(T1, 64)?;
        let is_far = self.branch_if(HS);
        self.not(T2, T1);
        self.x3(LSLV, T2, B_SIG, T2);
        self.shift_left(T2, T2, 1)?;
        self.x3(LSRV, B_SIG, B_SIG, T1);
        let aligned = self.branch();
        self.land(is_far)?;
        self.add_imm(T1, T1, -64)?;
        self.mov_imm(T2, 63)?;
        self.compare(T1, T2);
        self.select(T1, T1, T2, LO);
        self.not(T2, T1);
        self.x3(LSLV, T2, B_SIG, T2);
        self.shift_left(T2, T2, 1)?;
        self.compare_imm(T2, 0)?;
        self.set_if(T2, NE);
        self.x3(LSRV, T1, B_SIG, T1);
        self.x3(X_ORR, T2, T2, T1);
        self.mov_imm(B_SIG, 0)?;
        self.land(aligned)?;

        self.and_imm(B_EXP, B_EXP, SIGN)?;
        let is_difference = self.branch_if_nonzero(B_EXP);
        self.x3(ADDS, HIGH, HIGH, B_SIG);
        let no_carry = self.branch_if(LO);
        self.and_imm(T1, LOW, 1)?;
        self.x3_shifted(X_ORR | SHIFT_RIGHT, LOW, T1, LOW, 1);
        self.x3_shifted(X_ORR, LOW, LOW, HIGH, 63);
        self.shift_right(HIGH, HIGH, 1)?;
        self.orr_imm(HIGH, HIGH, 1 << 63)?;
        self.add_imm(T0, T0, 1)?;
        self.land(no_carry)?;
        // The sum of two zeros keeps their sign.
        let is_nonzero = self.branch_if_nonzero(HIGH);
        self.and_imm(A_EXP, A_EXP, SIGN)?;
        self.mov_imm(STATUS, 0)?;
        let zero_sum = self.branch();

        self.land(is_difference)?;
        self.x3(SUBS, LOW, XZR, LOW);
        self.x3(SBC, HIGH, HIGH, B_SIG);
        let has_high = self.branch_if_nonzero(HIGH);
        self.mov(HIGH, LOW);
        self.mov_imm(LOW, 0)?;
        self.add_imm(T0, T0, -64)?;
        self.land(has_high)?;
        let is_nonzero_difference = self.branch_if_nonzero(HIGH);
        // Rounding to nearest gives a positive zero.
        self.mov_imm(A_EXP, 0)?;
        self.mov_imm(STATUS, 0)?;
        let zero_difference = self.branch();
        self.land(is_nonzero_difference)?;
        self.clz(T1, HIGH);
        self.x3(LSLV, HIGH, HIGH, T1);
        self.not(B_EXP, T1);
        self.shift_right(B_SIG, LOW, 1)?;
        self.x3(LSRV, B_SIG, B_SIG, B_EXP);
        self.x3(X_ORR, HIGH, HIGH, B_SIG);
        self.x3(LSLV, LOW, LOW, T1);
        self.x3(X_SUB, T0, T0, T1);

        self.land(is_nonzero)?;
        self.round()?;
        self.land(zero_sum)?;
        self.land(zero_difference)
    }

    fn multiply_numbers(&mut self) -> Result<(), LowerError> {
        self.require_number(B_SIG, B_EXP)?;
        self.require_rounding_mode(true)?;
        self.bits(T0, A_EXP, 0, 15)?;
        self.bits(T1, B_EXP, 0, 15)?;
        self.x3(X_ADD, T0, T0, T1);
        self.mov_imm(T1, 0x3ffe)?;
        self.x3(X_SUB, T0, T0, T1);
        self.x3(X_EOR, A_EXP, A_EXP, B_EXP);
        self.and_imm(A_EXP, A_EXP, SIGN)?;
        self.x3(MUL, LOW, A_SIG, B_SIG);
        self.x3(UMULH, HIGH, A_SIG, B_SIG);
        self.mov_imm(STATUS, 0)?;
        let is_zero = self.branch_if_zero(HIGH);
        // The product of two significands has 127 or 128 bits.
        self.shift_right(T1, HIGH, 63)?;
        let is_normalized = self.branch_if_nonzero(T1);
        self.extr(HIGH, HIGH, LOW, 63);
        self.shift_left(LOW, LOW, 1)?;
        self.add_imm(T0, T0, -1)?;
        self.land(is_normalized)?;
        self.round()?;
        self.land(is_zero)
    }

    fn divide_numbers(&mut self) -> Result<(), LowerError> {
        self.require_number(B_SIG, B_EXP)?;
        self.require_rounding_mode(true)?;
        self.fail_if_zero(B_SIG);
        self.bits(T0, A_EXP, 0, 15)?;
        self.bits(T1, B_EXP, 0, 15)?;
        self.x3(X_SUB, T0, T0, T1);
        self.mov_imm(T1, 0x3ffe)?;
        self.x3(X_ADD, T0, T0, T1);
        self.x3(X_EOR, A_EXP, A_EXP, B_EXP);
        self.and_imm(A_EXP, A_EXP, SIGN)?;
        self.mov_imm(LOW, 0)?;
        let is_zero = self.branch_if_zero(A_SIG);

        // The dividend is A with 64 more bits, or 63 if the quotient would need
        // 65 bits. X17 is bits 63:32 of its lower half; the others are zero.
        self.compare(A_SIG, B_SIG);
        self.set_if(B_EXP, HS);
        self.x3(X_ADD, T0, T0, B_EXP);
        self.shift_left(T1, A_SIG, 63)?;
        self.select(T1, T1, XZR, HS);
        self.shift_right(T1, T1, 32)?;
        self.x3(LSRV, A_SIG, A_SIG, B_EXP);
        self.to_v(V_EXPONENT, T0);
        self.to_v(V_SIGN, A_EXP);
        self.shift_right(B_EXP, B_SIG, 32)?;
        self.quotient_digit()?;
        self.to_v(V_DIGIT, T0);
        self.mov_imm(T1, 0)?;
        self.quotient_digit()?;
        self.from_v(T1, V_DIGIT);
        self.x3_shifted(X_ADD, B_EXP, T0, T1, 32);

        // Compare the remainder in X19 with half of the divisor.
        self.x3(X_SUB, T1, B_SIG, A_SIG);
        self.compare(A_SIG, T1);
        self.set_if(LOW, HS);
        self.compare_zero_if(NE, A_SIG);
        self.set_if(T1, NE);
        self.x3_shifted(X_ORR, LOW, T1, LOW, 63);
        self.mov(HIGH, B_EXP);
        self.from_v(T0, V_EXPONENT);
        self.from_v(A_EXP, V_SIGN);
        self.lowerer.load_ext_pointer(EXT_STATE);
        self.round()?;
        let done = self.branch();
        self.land(is_zero)?;
        self.mov_imm(STATUS, 0)?;
        self.land(done)
    }

    /// Divide the 96 bits of X19 and X17 by the 64 bits of X21, whose upper half
    /// is in X22 (Knuth, The Art of Computer Programming, volume 2, algorithm
    /// 4.3.1D). X16 becomes the quotient, which has 32 bits, and X19 the
    /// remainder. Clobbers X20, X29 and X30.
    pub(super) fn quotient_digit(&mut self) -> Result<(), LowerError> {
        // The upper halves give an estimate that is at most two too large.
        self.x3(UDIV, T0, A_SIG, B_EXP);
        self.msub(A_EXP, T0, B_EXP, A_SIG);
        let check = self.position();
        self.shift_right(T2, T0, 32)?;
        let is_large = self.branch_if_nonzero(T2);
        self.x3(UMULL, T2, T0, B_SIG);
        self.x3_shifted(X_ORR, EXT_STATE, T1, A_EXP, 32);
        self.compare(EXT_STATE, T2);
        let is_exact = self.branch_if(HS);
        self.land(is_large)?;
        self.add_imm(T0, T0, -1)?;
        self.x3(X_ADD, A_EXP, A_EXP, B_EXP);
        self.shift_right(T2, A_EXP, 32)?;
        self.repeat_if_zero(T2, check)?;
        self.land(is_exact)?;
        self.x3_shifted(X_ORR, A_SIG, T1, A_SIG, 32);
        self.msub(A_SIG, T0, B_SIG, A_SIG);
        Ok(())
    }

    /// One in `d` if rounding to nearest, ties to even, increases X19. Bits of
    /// X22 select the last bit of the result. Clobbers the flags.
    fn rounds_up_to_nearest(&mut self, d: u8) {
        self.x3(TST, XZR, HIGH, B_EXP);
        self.set_if(d, NE);
        // The increment needs bit 63 of the lower half and another reason.
        self.x3_shifted(X_ORR, d, d, LOW, 1);
        self.x3(SUBS, XZR, d, XZR);
        self.select(d, LOW, XZR, NE);
        self.x3_shifted(X_ORR | SHIFT_RIGHT, d, XZR, d, 63);
    }

    /// Set PE if the lower half is not zero, and C1 to `up`.
    fn set_rounding_status(&mut self, up: u8) -> Result<(), LowerError> {
        self.compare_imm(LOW, 0)?;
        self.set_if(STATUS, NE);
        self.shift_left(STATUS, STATUS, PE_BIT)?;
        self.x3_shifted(X_ORR, STATUS, STATUS, up, C1_BIT);
        Ok(())
    }

    /// Round the normalized significand with the exponent X16 and the sign in
    /// X20 to the precision of the control word.
    pub(super) fn round(&mut self) -> Result<(), LowerError> {
        // Leave the largest exponent to the helper, because the increment could
        // make the result infinite.
        self.add_imm(T1, T0, -1)?;
        self.mov_imm(B_EXP, 0x7ffc)?;
        self.compare(T1, B_EXP);
        self.fail_if(HI);

        self.load_field(T1, X86A64ExtState::FCW_OFFSET);
        self.and_imm(T1, T1, 1 << 8)?;
        self.mov_imm(B_EXP, 1)?;
        let is_64_bit = self.branch_if_nonzero(T1);
        self.compare_imm(LOW, 0)?;
        self.set_if(LOW, NE);
        self.x3_shifted(X_ORR, LOW, LOW, HIGH, 53);
        self.and_imm(HIGH, HIGH, !0x7ff)?;
        self.mov_imm(B_EXP, 0x800)?;
        self.land(is_64_bit)?;

        self.rounds_up_to_nearest(T1);
        self.set_rounding_status(T1)?;
        self.compare_imm(T1, 0)?;
        self.select(B_EXP, B_EXP, XZR, NE);
        self.x3(ADDS, HIGH, HIGH, B_EXP);
        self.set_if(T1, HS);
        self.x3(X_ADD, T0, T0, T1);
        self.x3_shifted(X_ORR, HIGH, HIGH, T1, 63);
        self.bits(A_EXP, A_EXP, 15, 1)?;
        self.x3_shifted(X_ORR, A_EXP, T0, A_EXP, 15);
        Ok(())
    }

    fn compare_numbers(&mut self) -> Result<(), LowerError> {
        self.require_number(B_SIG, B_EXP)?;
        self.bits(T0, A_EXP, 0, 15)?;
        self.bits(T1, B_EXP, 0, 15)?;
        // X30: the magnitude of A is less. X16: the magnitudes are equal.
        self.compare(A_SIG, B_SIG);
        self.x3(SBCS, XZR, T0, T1);
        self.set_if(T2, LO);
        self.x3(X_EOR, T0, T0, T1);
        self.x3(X_EOR, T1, A_SIG, B_SIG);
        self.x3(X_ORR, T0, T0, T1);
        self.compare_imm(T0, 0)?;
        self.set_if(T0, EQ);

        self.shift_right(T1, A_EXP, 15)?;
        self.shift_right(B_EXP, B_EXP, 15)?;
        self.compare(T1, B_EXP);
        let signs_differ = self.branch_if(NE);
        self.x3(X_EOR, T2, T2, T1);
        let ordered = self.branch();
        self.land(signs_differ)?;
        // Zeros with different signs are equal.
        self.x3(X_ORR, T0, A_SIG, B_SIG);
        self.compare_imm(T0, 0)?;
        self.set_if(T0, EQ);
        self.mov(T2, T1);
        self.land(ordered)?;
        self.x3(X_AND | INVERT, T2, T2, T0);
        self.shift_left(STATUS, T2, 8)?;
        self.x3_shifted(X_ORR, STATUS, STATUS, T0, 14);
        Ok(())
    }

    /// Convert A to binary32 or binary64. Results that are subnormal or too
    /// large fail.
    fn narrow_number(&mut self, exponent_bits: u32, fraction_bits: u32) -> Result<(), LowerError> {
        let bias = (1 << (exponent_bits - 1)) - 1;
        let dropped_bits = 63 - fraction_bits;
        self.require_rounding_mode(false)?;
        self.mov_imm(STATUS, 0)?;
        let is_zero = self.branch_if_zero(A_SIG);

        // The exponent field minus one, because the integer bit adds one.
        self.bits(T0, A_EXP, 0, 15)?;
        self.mov_imm(T1, 0x3fff - bias + 1)?;
        self.x3(X_SUB, T0, T0, T1);
        // Leave the largest exponent to the helper, as in `round`.
        self.compare_imm(T0, (1 << exponent_bits) - 4)?;
        self.fail_if(HI);
        self.shift_left(LOW, HIGH, 64 - dropped_bits)?;
        self.shift_right(HIGH, HIGH, dropped_bits)?;
        self.mov_imm(B_EXP, 1)?;
        self.rounds_up_to_nearest(T1);
        self.set_rounding_status(T1)?;
        self.x3(X_ADD, HIGH, HIGH, T1);
        self.x3_shifted(X_ADD, HIGH, HIGH, T0, fraction_bits);
        self.land(is_zero)?;
        self.shift_right(A_EXP, A_EXP, 15)?;
        self.x3_shifted(X_ORR, HIGH, HIGH, A_EXP, exponent_bits + fraction_bits);
        Ok(())
    }

    /// Convert A to an integer of `width` bits. The least integer fails as well
    /// as numbers out of range.
    fn number_to_integer(&mut self, width: u32, truncate: bool) -> Result<(), LowerError> {
        const TRUNCATE: u64 = 3;
        self.load_rounding_mode()?;
        if truncate {
            self.mov_imm(MODE, TRUNCATE)?;
        }
        self.mov_imm(STATUS, 0)?;
        let is_zero = self.branch_if_zero(A_SIG);

        self.unbiased_exponent(T0, A_EXP)?;
        self.compare_imm(T0, width - 2)?;
        self.fail_if(GT);
        self.round_to_magnitude()?;
        self.shift_right(T1, HIGH, width - 1)?;
        self.fail_if_nonzero(T1);
        self.shift_right(T1, A_EXP, 15)?;
        self.compare_imm(T1, 0)?;
        self.negate_unless(HIGH, HIGH, EQ);
        self.land(is_zero)
    }

    /// The rounding mode of the control word in X22. Fails unless the precision
    /// exception is masked.
    pub(super) fn load_rounding_mode(&mut self) -> Result<(), LowerError> {
        self.load_field(T0, X86A64ExtState::FCW_OFFSET);
        self.and_imm(T1, T0, 1 << PE_BIT)?;
        self.fail_if_zero(T1);
        self.bits(MODE, T0, 10, 2)
    }

    /// The exponent of a normal number without the bias. Clobbers X17.
    pub(super) fn unbiased_exponent(&mut self, d: u8, sign_exponent: u8) -> Result<(), LowerError> {
        self.bits(d, sign_exponent, 0, 15)?;
        self.mov_imm(T1, 0x3fff)?;
        self.x3(X_SUB, d, d, T1);
        Ok(())
    }

    /// Round the magnitude of A to an integer in X19 and set the status. X16 is
    /// the exponent of A, which is less than 63, and X22 the rounding mode.
    pub(super) fn round_to_magnitude(&mut self) -> Result<(), LowerError> {
        // Split the significand at the binary point.
        self.mov_imm(T1, 63)?;
        self.x3(X_SUB, T1, T1, T0);
        self.compare_imm(T1, 64)?;
        let is_fraction = self.branch_if(HS);
        self.x3(X_SUB, T0, XZR, T1);
        self.x3(LSLV, LOW, A_SIG, T0);
        self.x3(LSRV, HIGH, A_SIG, T1);
        let split = self.branch();
        self.land(is_fraction)?;
        self.mov_imm(LOW, 1)?;
        self.select(LOW, A_SIG, LOW, EQ);
        self.mov_imm(HIGH, 0)?;
        self.land(split)?;

        let is_directed = self.branch_if_nonzero(MODE);
        self.mov_imm(B_EXP, 1)?;
        self.rounds_up_to_nearest(T0);
        let rounded = self.branch();
        self.land(is_directed)?;
        // Mode 1 increases the magnitude of negative numbers and mode 2 that of
        // positive numbers.
        self.shift_right(T1, A_EXP, 15)?;
        self.mov_imm(T0, 2)?;
        self.x3(X_SUB, T0, T0, T1);
        self.compare(T0, MODE);
        self.compare_zero_if(EQ, LOW);
        self.set_if(T0, NE);
        self.land(rounded)?;

        self.set_rounding_status(T0)?;
        self.x3(X_ADD, HIGH, HIGH, T0);
        Ok(())
    }
}
