//! Scalar VFP data processing of an AArch32 region.
//!
//! These operations follow IEEE 754 for every operand, with the rounding
//! mode, the NaN mode and the flush mode of the FPSCR. A decoder that finds
//! another configuration uses the helper instead.

use rax_model_arm::decoder::Condition;

/// The format of a floating-point operand.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Precision {
    Half,
    Single,
    Double,
}

impl Precision {
    /// The size of a register that holds the format, in words.
    pub fn words(self) -> u8 {
        match self {
            Precision::Half | Precision::Single => 1,
            Precision::Double => 2,
        }
    }
}

/// A rounding direction. The first four have the values of FPSCR.RMode.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum Rounding {
    Nearest = 0,
    PlusInfinity = 1,
    MinusInfinity = 2,
    Zero = 3,
    /// To nearest, with ties away from zero.
    TiesAway = 4,
}

impl Rounding {
    /// The direction that FPSCR.RMode selects.
    pub fn from_fpscr(control: u32) -> Self {
        match control >> 22 & 3 {
            0 => Rounding::Nearest,
            1 => Rounding::PlusInfinity,
            2 => Rounding::MinusInfinity,
            _ => Rounding::Zero,
        }
    }
}

/// One instruction.
///
/// A register operand is the number of its first word in the register file,
/// unless the field says otherwise. A half-precision result clears the upper
/// halfword.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Scalar {
    Binary {
        op: Binary,
        precision: Precision,
        d: u8,
        n: u8,
        m: u8,
    },
    /// The sum of `d` and the product of `n` and `m`, each negated on
    /// request. The product is rounded before the addition unless `fused`.
    MultiplyAccumulate {
        negates_product: bool,
        negates_addend: bool,
        fused: bool,
        precision: Precision,
        d: u8,
        n: u8,
        m: u8,
    },
    Unary {
        op: Unary,
        precision: Precision,
        d: u8,
        m: u8,
    },
    /// Writes FPSCR.NZCV. The second operand is zero if there is no `m`.
    /// With `signals`, a quiet NaN is an invalid operand too.
    Compare {
        signals: bool,
        precision: Precision,
        n: u8,
        m: Option<u8>,
    },
    /// `n` if the condition holds and `m` otherwise.
    Select {
        condition: Condition,
        precision: Precision,
        d: u8,
        n: u8,
        m: u8,
    },
    /// Rounds to an integral value. With `exact`, a different result raises
    /// the inexact exception.
    Round {
        rounding: Rounding,
        exact: bool,
        precision: Precision,
        d: u8,
        m: u8,
    },
    /// Converts between formats. The registers are byte offsets. A
    /// half-precision result keeps the other halfword of its word.
    Resize {
        from: Precision,
        to: Precision,
        d: u8,
        m: u8,
    },
    /// Converts single precision to BF16. The registers are byte offsets, and
    /// the word of the result keeps its other halfword.
    ToBrain { d: u8, m: u8 },
    /// Converts an integer of `bits` (16 or 32), of which the low `fraction`
    /// bits are a fraction.
    FromInteger {
        signed: bool,
        bits: u8,
        fraction: u8,
        precision: Precision,
        d: u8,
        m: u8,
    },
    /// Converts to an integer of `bits` (16 or 32) whose low `fraction` bits
    /// are a fraction, and extends it to `words` words.
    ToInteger {
        signed: bool,
        bits: u8,
        fraction: u8,
        words: u8,
        rounding: Rounding,
        precision: Precision,
        d: u8,
        m: u8,
    },
    /// Copies a halfword between byte offsets. With `clears`, the halfword
    /// after the destination becomes zero.
    MoveHalf { clears: bool, d: u8, m: u8 },
    /// Writes one word or two.
    Constant { value: u64, words: u8, d: u8 },
}

impl Scalar {
    /// Whether this converts to 16 bits. No host has the conversion. One to
    /// 32 bits gives the same result and exceptions for an operand in range.
    pub fn is_halfword_conversion(&self) -> bool {
        matches!(self, Scalar::ToInteger { bits: 16, .. })
    }

    /// Whether the floating-point control bits affect the result or the
    /// operation raises exceptions.
    pub fn is_floating(&self) -> bool {
        !matches!(
            self,
            Scalar::Unary {
                op: Unary::Absolute | Unary::Negate,
                ..
            } | Scalar::Select { .. }
                | Scalar::MoveHalf { .. }
                | Scalar::Constant { .. }
        )
    }
}

/// Operations with two operands: the opcode of the A64 instruction with the
/// same effect.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum Binary {
    Multiply = 0b0000,
    Divide = 0b0001,
    Add = 0b0010,
    Subtract = 0b0011,
    MaxNumber = 0b0110,
    MinNumber = 0b0111,
    /// Negates the rounded product.
    MultiplyNegate = 0b1000,
}

/// Operations with one operand: the opcode of the A64 instruction with the
/// same effect.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum Unary {
    Absolute = 1,
    Negate = 2,
    SquareRoot = 3,
}
