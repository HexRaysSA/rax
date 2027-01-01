//! Floating-point instructions that keep their A64 encoding.
//!
//! [`super::float`] describes when a host result holds. [`super::encoded_half`]
//! has the instructions with half-precision results.

use crate::ir::ops::X86SsePrefix;
use crate::ir::types::{FpPrecision, OpWidth, VecElementType};
use crate::lower::LowerError;
use crate::lower::regalloc::PhysReg;
use crate::lower::x86_64::X86Cond;

use super::asm::*;
use super::encoded_estimate::Estimate;
use super::encoded_instruction::Word;
use super::flags::FlagForm;
use super::float::{Extent, FloatBinary, FloatShape};
use super::float_convert::{DOWN, NEAREST, Rounding, TRUNCATE, ToInteger, UP};
use super::float_environment::FloatControls;
use super::vector::splat;
use super::{ACC, Aarch64X86_64Lowerer, B0, HostFeatures};

/// Upper word of the largest finite magnitude.
pub(super) const LARGEST_FINITE: [u32; 2] = [0x7F7F_FFFF, 0x7FEF_FFFF];
/// Upper word of the largest magnitude below 2^63.
pub(super) const BELOW_2_63: [u32; 2] = [0x5EFF_FFFF, 0x43DF_FFFF];
/// The largest F32 below 2^31.
pub(super) const BELOW_2_31: u32 = 0x4EFF_FFFF;

pub(super) const SCALAR_DOUBLE: FloatShape = FloatShape {
    double: true,
    extent: Extent::Scalar,
};
pub(super) const FOUR_SINGLES: FloatShape = FloatShape {
    double: false,
    extent: Extent::Full,
};

/// Where the operands of an operation come from.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Operands {
    /// The elements of the first and of the second source.
    Vectors,
    /// The second one is the same element for all of the first source.
    Element,
    /// Adjacent elements of both sources, or of the only source of a scalar.
    Pairs,
}

/// `Vn op Vm`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Comparison {
    Equal,
    GreaterOrEqual,
    Greater,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum CompareWith {
    Vector,
    /// Magnitudes of both sources.
    Magnitude,
    Zero,
    /// Zero is the first operand.
    ZeroFirst,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Operation {
    Binary {
        op: FloatBinary,
        operands: Operands,
        /// Clear the sign of the result.
        absolute: bool,
    },
    /// Add the product to the destination, or subtract it.
    Fused {
        subtract: bool,
        operands: Operands,
    },
    Compare {
        comparison: Comparison,
        with: CompareWith,
    },
    /// Round to an integral value. `exact` reports an inexact result.
    Round {
        rounding: Rounding,
        exact: bool,
    },
    /// Convert to a fixed-point number with `fraction` fraction bits. The width
    /// is that of the elements unless the destination is `general`.
    ToInteger {
        conversion: ToInteger,
        fraction: u8,
        general: bool,
    },
    FromInteger {
        width: OpWidth,
        signed: bool,
        fraction: u8,
        general: bool,
    },
    /// `FCVTL`, to elements of the shape.
    Widen {
        upper: bool,
    },
    /// `FCVTN`, from elements of the shape.
    Narrow {
        upper: bool,
    },
    /// `FMULX`, which gives 2 for zero times infinity.
    MultiplyExtended {
        operands: Operands,
    },
    /// `FRECPS` and, if `root`, `FRSQRTS`.
    ReciprocalStep {
        root: bool,
    },
    Estimate(Estimate),
    /// `FRINT32X`, `FRINT64Z` and so on: round to an integral value that has to
    /// fit in a signed integer of `width`.
    RoundToWidth {
        width: OpWidth,
        rounding: Rounding,
    },
    /// `FCADD`: add the second source rotated by 90 degrees, or by 270.
    ComplexAdd {
        rotate_270: bool,
    },
    /// `FCMLA`: add products of one part of each number of the first source and
    /// both parts of the second one, rotated by `rotation` times 90 degrees.
    ComplexFused {
        rotation: u8,
        by_element: bool,
    },
    /// `FMLAL` and `FMLSL`: add products of halfwords, or subtract them.
    FusedLong {
        subtract: bool,
        upper: bool,
        by_element: bool,
    },
    /// `BFMLALB` and `BFMLALT`: add products of BFloat16 numbers.
    FusedBfloat {
        upper: bool,
        by_element: bool,
    },
    SquareRoot,
    /// `FABS`, or `FNEG`.
    Sign {
        negate: bool,
    },
    /// `FNMUL`.
    MultiplyNegated,
    /// `FMADD`, `FMSUB`, `FNMADD` and `FNMSUB`.
    FusedScalar {
        negate_product: bool,
        negate_accumulator: bool,
    },
    /// `FCVT` between a word and a doubleword, which is the element of the shape.
    Convert,
    /// The minimum or maximum of all four words.
    Reduce(FloatBinary),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct FloatInstruction {
    shape: FloatShape,
    operation: Operation,
}

/// The shape of a vector instruction whose element type is in bit 22.
fn shape(word: Word, scalar: bool, double: bool) -> Option<FloatShape> {
    let extent = match (scalar, word.bit(30)) {
        (true, _) => Extent::Scalar,
        (false, true) => Extent::Full,
        (false, false) if double => return None,
        (false, false) => Extent::Low,
    };
    Some(FloatShape { double, extent })
}

fn decode_three_same(word: Word) -> Option<(bool, Operation)> {
    let scalar = word.class(0x0f20_c400, 0x0e20_c400)?;
    // FMLAL and FMLSL, whose results are words.
    let upper = match (word.bit(29), word.field(11, 3)) {
        (false, 0b101) => Some(false),
        (true, 0b001) => Some(true),
        _ => None,
    };
    if let Some(upper) = upper.filter(|_| !scalar && !word.bit(22)) {
        let operation = Operation::FusedLong {
            subtract: word.bit(23),
            upper,
            by_element: false,
        };
        return Some((false, operation));
    }
    Some((scalar, three_same_operation(word, scalar)?))
}

/// The operation that U, bit 23 and bits 13 to 11 select, for every type.
pub(super) fn three_same_operation(word: Word, scalar: bool) -> Option<Operation> {
    use FloatBinary as Op;
    let binary = |op, operands| Operation::Binary {
        op,
        operands,
        absolute: false,
    };
    let compare = |comparison, with| Operation::Compare { comparison, with };
    let [vectors, pairs] = [Operands::Vectors, Operands::Pairs];
    let fused = |subtract| Operation::Fused {
        subtract,
        operands: vectors,
    };
    Some(match (word.bit(29), word.bit(23), word.field(11, 3)) {
        (true, true, 0b010) => Operation::Binary {
            op: Op::Subtract,
            operands: vectors,
            absolute: true,
        },
        (false, false, 0b100) => compare(Comparison::Equal, CompareWith::Vector),
        (true, false, 0b100) => compare(Comparison::GreaterOrEqual, CompareWith::Vector),
        (true, true, 0b100) => compare(Comparison::Greater, CompareWith::Vector),
        (true, false, 0b101) => compare(Comparison::GreaterOrEqual, CompareWith::Magnitude),
        (true, true, 0b101) => compare(Comparison::Greater, CompareWith::Magnitude),
        (false, false, 0b011) => Operation::MultiplyExtended { operands: vectors },
        (false, root, 0b111) => Operation::ReciprocalStep { root },
        _ if scalar => return None,
        // The two kinds of minimum and maximum differ only for NaNs.
        (false, false, 0b000 | 0b110) => binary(Op::Maximum, vectors),
        (false, true, 0b000 | 0b110) => binary(Op::Minimum, vectors),
        (true, false, 0b000 | 0b110) => binary(Op::Maximum, pairs),
        (true, true, 0b000 | 0b110) => binary(Op::Minimum, pairs),
        (false, subtract, 0b001) => fused(subtract),
        (false, false, 0b010) => binary(Op::Add, vectors),
        (false, true, 0b010) => binary(Op::Subtract, vectors),
        (true, false, 0b010) => binary(Op::Add, pairs),
        (true, false, 0b011) => binary(Op::Multiply, vectors),
        (true, false, 0b111) => binary(Op::Divide, vectors),
        _ => return None,
    })
}

/// Instructions with one source.
fn decode_two_registers(word: Word) -> Option<(bool, Operation)> {
    let scalar = word.class(0x0f3e_0c00, 0x0e20_0800)?;
    let operation = two_registers_operation(word, scalar, word_or_doubleword(word.bit(22)))?;
    Some((scalar, operation))
}

/// The operation that U, bit 23 and bits 16 to 12 select for elements of
/// `width`.
pub(super) fn two_registers_operation(
    word: Word,
    scalar: bool,
    width: OpWidth,
) -> Option<Operation> {
    let unsigned = word.bit(29);
    let zero = |comparison, with| Operation::Compare { comparison, with };
    let round = |rounding| Operation::Round {
        rounding,
        exact: false,
    };
    Some(match (unsigned, word.bit(23), word.field(12, 5)) {
        (false, true, 0b01100) => zero(Comparison::Greater, CompareWith::Zero),
        (false, true, 0b01101) => zero(Comparison::Equal, CompareWith::Zero),
        (false, true, 0b01110) => zero(Comparison::Greater, CompareWith::ZeroFirst),
        (true, true, 0b01100) => zero(Comparison::GreaterOrEqual, CompareWith::Zero),
        (true, true, 0b01101) => zero(Comparison::GreaterOrEqual, CompareWith::ZeroFirst),
        (_, high, code @ (0b11010..=0b11100)) => {
            let rounding = match (high, code) {
                (false, 0b11010) => Rounding::Host(NEAREST),
                (false, 0b11011) => Rounding::Host(DOWN),
                (true, 0b11010) => Rounding::Host(UP),
                (true, 0b11011) => Rounding::Host(TRUNCATE),
                (false, _) => Rounding::TiesAway,
                _ => return None,
            };
            to_integer(word, width, rounding, 0)
        }
        (_, false, 0b11101) => from_integer(word, width, 0),
        (false, true, 0b11101) => Operation::Estimate(Estimate::Reciprocal),
        (true, true, 0b11101) => Operation::Estimate(Estimate::ReciprocalRoot),
        (false, true, 0b11111) if scalar => Operation::Estimate(Estimate::ReciprocalExponent),
        _ if scalar => return None,
        (negate, true, 0b01111) => Operation::Sign { negate },
        (true, true, 0b11111) => Operation::SquareRoot,
        // FRINT32Z, FRINT32X, FRINT64Z and FRINT64X.
        (current, false, code @ (0b11110 | 0b11111)) => Operation::RoundToWidth {
            width: word_or_doubleword(code & 1 != 0),
            rounding: current_or_truncate(current),
        },
        (false, false, 0b11000) => round(Rounding::Host(NEAREST)),
        (false, false, 0b11001) => round(Rounding::Host(DOWN)),
        (false, true, 0b11000) => round(Rounding::Host(UP)),
        (false, true, 0b11001) => round(Rounding::Host(TRUNCATE)),
        (true, false, 0b11000) => round(Rounding::TiesAway),
        // FRINTX and FRINTI.
        (true, silent, 0b11001) => Operation::Round {
            rounding: Rounding::Control,
            exact: !silent,
        },
        _ => return None,
    })
}

/// The mode of `FRINT32X`, or that of `FRINT32Z`.
fn current_or_truncate(current: bool) -> Rounding {
    if current {
        Rounding::Control
    } else {
        Rounding::Host(TRUNCATE)
    }
}

fn word_or_doubleword(double: bool) -> OpWidth {
    if double { OpWidth::W64 } else { OpWidth::W32 }
}

/// A conversion of vector elements of `width`.
pub(super) fn to_integer(
    word: Word,
    width: OpWidth,
    rounding: Rounding,
    fraction: u8,
) -> Operation {
    Operation::ToInteger {
        conversion: ToInteger {
            width,
            signed: !word.bit(29),
            rounding,
        },
        fraction,
        general: false,
    }
}

pub(super) fn from_integer(word: Word, width: OpWidth, fraction: u8) -> Operation {
    Operation::FromInteger {
        width,
        signed: !word.bit(29),
        fraction,
        general: false,
    }
}

/// Conversions of vector elements from and to fixed-point numbers.
fn decode_fixed_point(word: Word) -> Option<FloatInstruction> {
    let scalar = word.class(0x0f80_0400, 0x0f00_0400)?;
    // The highest bit that is set gives the element size.
    let count = word.field(16, 7);
    let double = count >= 64;
    if count < 32 {
        return None;
    }
    let fraction = (if double { 128 } else { 64 } - count) as u8;
    let width = word_or_doubleword(double);
    let operation = match word.field(11, 5) {
        0b11100 => from_integer(word, width, fraction),
        0b11111 => to_integer(word, width, Rounding::Host(TRUNCATE), fraction),
        _ => return None,
    };
    Some(FloatInstruction {
        shape: shape(word, scalar, double)?,
        operation,
    })
}

/// `FMUL`, `FMULX`, `FMLA`, `FMLS`, `FCMLA`, `FMLAL` and `FMLSL` by element.
fn decode_by_element(word: Word) -> Option<FloatInstruction> {
    let scalar = word.class(0x0f80_0400, 0x0f80_0000)?;
    let double = word.bit(22);
    let operands = Operands::Element;
    let operation = match (word.bit(29), word.field(12, 4)) {
        (false, code @ (0b0001 | 0b0101)) => Operation::Fused {
            subtract: code == 0b0101,
            operands,
        },
        (false, 0b1001) => Operation::Binary {
            op: FloatBinary::Multiply,
            operands,
            absolute: false,
        },
        (true, 0b1001) => Operation::MultiplyExtended { operands },
        // The scalar forms are reserved, and so are the ones for doublewords.
        _ if scalar || double => return None,
        (upper @ false, code @ (0b0000 | 0b0100)) | (upper @ true, code @ (0b1000 | 0b1100)) => {
            Operation::FusedLong {
                subtract: code & 0b0100 != 0,
                upper,
                by_element: true,
            }
        }
        (true, 0b0001 | 0b0011 | 0b0101 | 0b0111) => {
            // The number of the element has only one bit, H.
            if word.bit(21) || !word.bit(30) {
                return None;
            }
            Operation::ComplexFused {
                rotation: word.field(13, 2) as u8,
                by_element: true,
            }
        }
        _ => return None,
    };
    let shape = shape(word, scalar, double)?;
    word.indexed_element(shape.width().bytes())?;
    Some(FloatInstruction { shape, operation })
}

/// `FCADD` and `FCMLA` by vector.
fn decode_complex(word: Word) -> Option<FloatInstruction> {
    if word.field(22, 2) < 2 {
        return None;
    }
    let operation = if word.matches(0xbf20_ec00, 0x2e00_e400) {
        Operation::ComplexAdd {
            rotate_270: word.bit(12),
        }
    } else if word.matches(0xbf20_e400, 0x2e00_c400) {
        Operation::ComplexFused {
            rotation: word.field(11, 2) as u8,
            by_element: false,
        }
    } else {
        return None;
    };
    Some(FloatInstruction {
        shape: shape(word, false, word.bit(22))?,
        operation,
    })
}

/// `BFMLALB` and `BFMLALT`, where bit 30 selects a half of each word.
fn decode_bfloat(word: Word) -> Option<FloatInstruction> {
    let by_element = word.matches(0xbfc0_f400, 0x0fc0_f000);
    let allocated = by_element || word.matches(0xbfe0_fc00, 0x2ec0_fc00);
    allocated.then(|| FloatInstruction {
        shape: FOUR_SINGLES,
        operation: Operation::FusedBfloat {
            upper: word.bit(30),
            by_element,
        },
    })
}

/// `FCVTL` and `FCVTN`, where bit 30 selects a half of the longer vector.
fn decode_resize(word: Word) -> Option<FloatInstruction> {
    let upper = word.bit(30);
    let operation = match word.0 & 0xbfbf_fc00 {
        0x0e21_6800 => Operation::Narrow { upper },
        0x0e21_7800 => Operation::Widen { upper },
        _ => return None,
    };
    Some(FloatInstruction {
        shape: FloatShape {
            double: word.bit(22),
            extent: Extent::Full,
        },
        operation,
    })
}

/// Scalar instructions that the lifter has operations for. Those do not follow
/// FIZ, AH and NEP in FPCR.
fn decode_lifted_scalar(word: Word) -> Option<Operation> {
    if word.matches(0xff80_0000, 0x1f00_0000) {
        let [negate_accumulator, subtract] = [21, 15].map(|bit| word.bit(bit));
        return Some(Operation::FusedScalar {
            negate_product: negate_accumulator != subtract,
            negate_accumulator,
        });
    }
    if word.matches(0xffa0_fc00, 0x1e20_8800) {
        return Some(Operation::MultiplyNegated);
    }
    if word.matches(0xffbc_7c00, 0x1e24_4000) {
        return Some(Operation::Round {
            rounding: scalar_rounding(word)?,
            exact: word.field(15, 3) == 6,
        });
    }
    match word.0 & 0xffbf_fc00 {
        0x1e20_c000 => Some(Operation::Sign { negate: false }),
        0x1e21_4000 => Some(Operation::Sign { negate: true }),
        0x1e21_c000 => Some(Operation::SquareRoot),
        _ => None,
    }
}

/// The mode of `FRINTN`, `FRINTP` and so on, for each type.
pub(super) fn scalar_rounding(word: Word) -> Option<Rounding> {
    Some(match word.field(15, 3) {
        0 => Rounding::Host(NEAREST),
        1 => Rounding::Host(UP),
        2 => Rounding::Host(DOWN),
        3 => Rounding::Host(TRUNCATE),
        4 => Rounding::TiesAway,
        // FRINTX and FRINTI.
        6 | 7 => Rounding::Control,
        _ => return None,
    })
}

/// Scalar instructions, including conversions from and to general registers. The
/// type is in bit 22, and bit 23 is zero.
pub(super) fn decode_scalar(word: Word) -> Option<Operation> {
    use FloatBinary as Op;
    let binary = |op, operands| Operation::Binary {
        op,
        operands,
        absolute: false,
    };
    // Additions, minima and maxima of a pair.
    match word.0 & 0xffbf_fc00 {
        0x7e30_d800 => return Some(binary(Op::Add, Operands::Pairs)),
        0x7e30_c800 | 0x7e30_f800 => return Some(binary(Op::Maximum, Operands::Pairs)),
        0x7eb0_c800 | 0x7eb0_f800 => return Some(binary(Op::Minimum, Operands::Pairs)),
        // FRINTX.
        0x1e27_4000 => {
            return Some(Operation::Round {
                rounding: Rounding::Control,
                exact: true,
            });
        }
        _ => {}
    }
    // FRINT32Z, FRINT32X, FRINT64Z and FRINT64X.
    if word.matches(0xffbe_7c00, 0x1e28_4000) {
        return Some(Operation::RoundToWidth {
            width: word_or_doubleword(word.bit(16)),
            rounding: current_or_truncate(word.bit(15)),
        });
    }
    if word.matches(0xffa0_0c00, 0x1e20_0800) {
        let op = match word.field(12, 4) {
            0 => Op::Multiply,
            1 => Op::Divide,
            2 => Op::Add,
            3 => Op::Subtract,
            4 | 6 => Op::Maximum,
            5 | 7 => Op::Minimum,
            _ => return None,
        };
        return Some(binary(op, Operands::Vectors));
    }
    let fraction = if word.matches(0x7fa0_fc00, 0x1e20_0000) {
        0
    } else if word.matches(0x7fa0_0000, 0x1e00_0000) && (word.bit(31) || word.bit(15)) {
        64 - word.field(10, 6) as u8
    } else {
        return None;
    };
    let width = word_or_doubleword(word.bit(31));
    let signed = !word.bit(16);
    let rounding = match (word.field(19, 2), word.field(17, 2)) {
        (0, 0b01) => {
            return Some(Operation::FromInteger {
                width,
                signed,
                fraction,
                general: true,
            });
        }
        (0b11, 0b00) => Rounding::Host(TRUNCATE),
        _ if fraction != 0 => return None,
        (0b00, 0b00) => Rounding::Host(NEAREST),
        (0b01, 0b00) => Rounding::Host(UP),
        (0b10, 0b00) => Rounding::Host(DOWN),
        (0b00, 0b10) => Rounding::TiesAway,
        _ => return None,
    };
    Some(Operation::ToInteger {
        conversion: ToInteger {
            width,
            signed,
            rounding,
        },
        fraction,
        general: true,
    })
}

impl FloatInstruction {
    pub(super) fn decode(word: Word) -> Option<Self> {
        // FCVT to a doubleword and to a word.
        if let opcode @ (0x1e22_c000 | 0x1e62_4000) = word.0 & 0xffff_fc00 {
            let shape = FloatShape {
                double: opcode == 0x1e22_c000,
                extent: Extent::Scalar,
            };
            return Some(Self {
                shape,
                operation: Operation::Convert,
            });
        }
        // FMAXNMV, FMAXV, FMINNMV and FMINV.
        let reduction = match word.0 & 0xffff_fc00 {
            0x6e30_c800 | 0x6e30_f800 => Some(FloatBinary::Maximum),
            0x6eb0_c800 | 0x6eb0_f800 => Some(FloatBinary::Minimum),
            _ => None,
        };
        if let Some(op) = reduction {
            return Some(Self {
                shape: FOUR_SINGLES,
                operation: Operation::Reduce(op),
            });
        }
        if let Some(operation) = decode_scalar(word).or_else(|| decode_lifted_scalar(word)) {
            let shape = shape(word, true, word.bit(22))?;
            return Some(Self { shape, operation });
        }
        let same_type = decode_three_same(word).or_else(|| decode_two_registers(word));
        if let Some((scalar, operation)) = same_type {
            let shape = shape(word, scalar, word.bit(22))?;
            return Some(Self { shape, operation });
        }
        decode_resize(word)
            .or_else(|| decode_fixed_point(word))
            .or_else(|| decode_by_element(word))
            .or_else(|| decode_complex(word))
            .or_else(|| decode_bfloat(word))
    }

    pub(super) fn is_inline(&self, host: &HostFeatures, controls: FloatControls) -> bool {
        let halves = host.converts_halves() && controls.has_ieee_halves();
        let fuses = host.has_fused_operations();
        match self.operation {
            Operation::Fused { .. }
            | Operation::FusedScalar { .. }
            | Operation::ComplexFused { .. } => fuses,
            Operation::ReciprocalStep { .. } => fuses && !controls.has_alternate_handling(),
            Operation::FusedBfloat { .. } => fuses && controls.is_default(),
            Operation::FusedLong { .. } => halves,
            Operation::Widen { .. } | Operation::Narrow { .. } => self.shape.double || halves,
            _ => true,
        }
    }
}

impl FloatShape {
    /// The integer type with the width of the elements.
    pub(super) fn integer_element(self) -> VecElementType {
        if self.double {
            VecElementType::I64
        } else {
            VecElementType::I32
        }
    }

    fn select(self, [single, double]: [u32; 2]) -> u32 {
        if self.double { double } else { single }
    }

    /// 2 to the power of `exponent` in each element.
    pub(super) fn power_of_two(self, exponent: i32) -> u128 {
        let single = ((127 + exponent) as u32) << 23;
        let double = ((1023 + exponent) as u64) << 52;
        self.splat(single, double)
    }
}

impl Aarch64X86_64Lowerer {
    /// Returns the jumps for results that need the CPU.
    pub(super) fn lower_encoded_float(
        &mut self,
        word: Word,
        instruction: FloatInstruction,
    ) -> Result<Vec<usize>, LowerError> {
        let FloatInstruction { shape, operation } = instruction;
        let mut slow = self.begin_float();
        match operation {
            Operation::Binary {
                op,
                operands,
                absolute,
            } => {
                let doubled = op == FloatBinary::Divide;
                let [first, second] = self.read_float_operands(word, shape, operands, doubled)?;
                slow.extend(self.emit_float_binary(op, shape, X2, first, second));
                if absolute {
                    self.load_constant(X3, !shape.sign_mask());
                    self.sse(ANDPS, X2, X3);
                }
            }
            Operation::Fused { subtract, operands } => {
                let [first, second] = self.read_float_operands(word, shape, operands, false)?;
                let old = self.read_float(word.vd(), shape, X2)?;
                self.copy_vector(X2, old);
                let negate = [subtract, false];
                slow.extend(self.emit_float_fused(shape, X2, first, second, negate));
            }
            Operation::Compare { comparison, with } => {
                self.emit_float_comparison(word, shape, comparison, with, &mut slow)?;
            }
            Operation::Round { rounding, exact } => {
                let source = self.read_float(word.vn(), shape, X0)?;
                self.emit_report_subnormal(shape, source);
                self.emit_rounded_nan_check(shape, source, &mut slow);
                if exact {
                    self.emit_exact_round(shape, rounding, X2, source);
                } else {
                    if rounding == Rounding::TiesAway {
                        slow.push(self.emit_magnitude_check(shape, source, LARGEST_FINITE));
                    }
                    self.emit_round(shape, rounding, X2, source);
                }
            }
            Operation::ToInteger {
                conversion,
                fraction,
                general,
            } => {
                self.emit_to_fixed_point(word, shape, conversion, fraction, &mut slow)?;
                if shape.extent == Extent::Scalar {
                    self.end_float(&mut slow);
                    if general {
                        self.write_gpr(word.general(0), ACC)?;
                    } else {
                        self.gpr_to_vector(X2, ACC);
                        self.write_encoded_result(word, shape.bytes())?;
                    }
                    return Ok(slow);
                }
            }
            Operation::FromInteger {
                width,
                signed,
                fraction,
                general,
            } => {
                if shape.extent == Extent::Scalar {
                    let source = if general { word.general(5) } else { word.vn() };
                    self.load_vreg_to(source, ACC, OpWidth::W64)?;
                    slow.extend(self.emit_scalar_from_integer(shape.double, width, signed));
                } else {
                    let source = self.read_float(word.vn(), shape, X0)?;
                    self.emit_vector_from_integer(shape.double, signed, source);
                }
                if fraction != 0 {
                    // Exact, because no result is close to the smallest number.
                    self.load_constant(X1, shape.power_of_two(-i32::from(fraction)));
                    self.sse(MUL.with_prefix(shape.prefix()), X2, X1);
                }
            }
            Operation::Widen { upper } => {
                let mut source = self.read_vector(word.vn(), X0)?;
                if upper {
                    self.vector_op(PUNPCKHQDQ, X0, source, source);
                    source = X0;
                }
                if shape.double {
                    self.sse(CVT_FLOAT, X2, source); // CVTPS2PD
                } else {
                    self.emit_half_to_single(X2, source);
                }
                self.emit_payload_check(shape, X2, &mut slow);
            }
            Operation::Narrow { upper } => {
                let source = self.read_vector(word.vn(), X0)?;
                if shape.double {
                    self.sse(CVT_FLOAT.with_prefix(X86SsePrefix::OpSize), X2, source); // CVTPD2PS
                    slow.extend(self.emit_result_checks(FOUR_SINGLES, X2, true));
                } else {
                    self.emit_payload_check(FOUR_SINGLES, source, &mut slow);
                    self.emit_single_to_half(X2, source);
                    // The smallest normal number needs the CPU here too.
                    self.load_constant(X3, splat(0x7FFF, 2));
                    self.sse(PAND, X3, X2);
                    self.load_constant(X4, splat(1 << 10, 2));
                    self.sse(PCMPEQW, X3, X4);
                    slow.push(self.emit_jump_if_sign(X3, VecElementType::I16, 8));
                }
                if upper {
                    let old = self.read_vector(word.vd(), X0)?;
                    self.vector_op(PUNPCKLQDQ, X2, old, X2);
                }
            }
            Operation::MultiplyExtended { operands } => {
                let [first, second] = self.read_float_operands(word, shape, operands, false)?;
                slow.push(self.emit_finite_operands_check(shape, first, second));
                let multiply = FloatBinary::Multiply;
                slow.extend(self.emit_float_binary(multiply, shape, X2, first, second));
            }
            Operation::ReciprocalStep { root } => {
                let [first, second] =
                    self.read_float_operands(word, shape, Operands::Vectors, false)?;
                slow.push(self.emit_finite_operands_check(shape, first, second));
                let constant = if root {
                    // The result may be finite although twice of it is not.
                    slow.push(self.emit_product_check(shape, first, second));
                    shape.splat(3f32.to_bits(), 3f64.to_bits())
                } else {
                    shape.splat(2f32.to_bits(), 2f64.to_bits())
                };
                self.load_constant(X2, constant);
                slow.extend(self.emit_float_fused(shape, X2, first, second, [true, false]));
                if root {
                    // Exact, because a product cannot be so close to 3 that the
                    // difference is a small number.
                    self.load_constant(X3, shape.power_of_two(-1));
                    self.sse(MUL.with_prefix(shape.prefix()), X2, X3);
                }
            }
            Operation::Estimate(estimate) => {
                let source = self.read_vector(word.vn(), X0)?;
                slow.extend(self.emit_estimate(estimate, shape, source));
            }
            Operation::RoundToWidth { width, rounding } => {
                let source = self.read_float(word.vn(), shape, X0)?;
                let limit = if width == OpWidth::W64 {
                    BELOW_2_63
                } else {
                    [BELOW_2_31, 0x41DF_FFFE]
                };
                self.emit_report_subnormal(shape, source);
                slow.push(self.emit_magnitude_check(shape, source, limit));
                self.emit_exact_round(shape, rounding, X2, source);
            }
            Operation::ComplexAdd { rotate_270 } => {
                let first = self.read_float(word.vn(), shape, X0)?;
                let second = self.read_float(word.vm(), shape, X1)?;
                self.emit_rotated(shape, second, if rotate_270 { 3 } else { 1 });
                slow.extend(self.emit_float_binary(FloatBinary::Add, shape, X2, first, X1));
            }
            Operation::ComplexFused {
                rotation,
                by_element,
            } => {
                let mut second = self.read_float(word.vm(), shape, X1)?;
                if by_element {
                    // Bit 11 selects a pair of words.
                    let copies = if word.bit(11) { PUNPCKHQDQ } else { PUNPCKLQDQ };
                    self.vector_op(copies, X1, second, second);
                    second = X1;
                }
                self.emit_rotated(shape, second, rotation);
                // The real or the imaginary part for both products.
                let first = self.read_float(word.vn(), shape, X0)?;
                match (shape.double, rotation & 1 != 0) {
                    (false, false) => self.sse_imm(PSHUFD, X0, first, 0b1010_0000),
                    (false, true) => self.sse_imm(PSHUFD, X0, first, 0b1111_0101),
                    (true, false) => self.vector_op(PUNPCKLQDQ, X0, first, first),
                    (true, true) => self.vector_op(PUNPCKHQDQ, X0, first, first),
                }
                let old = self.read_float(word.vd(), shape, X2)?;
                self.copy_vector(X2, old);
                slow.extend(self.emit_float_fused(shape, X2, X0, X1, [false; 2]));
            }
            Operation::FusedLong {
                subtract,
                upper,
                by_element,
            } => {
                self.read_halves(word, shape, upper, by_element)?;
                // The products are exact.
                self.sse(MUL, X1, X0);
                let old = self.read_float(word.vd(), shape, X0)?;
                let op = if subtract {
                    FloatBinary::Subtract
                } else {
                    FloatBinary::Add
                };
                slow.extend(self.emit_float_binary(op, FOUR_SINGLES, X2, old, X1));
            }
            Operation::FusedBfloat { upper, by_element } => {
                if by_element {
                    self.load_indexed_element(word, VecElementType::F16)?;
                } else {
                    self.load_vector(word.vm(), X1)?;
                }
                self.load_vector(word.vn(), X0)?;
                // A BFloat16 number is the upper half of a single.
                for register in [X0, X1] {
                    if upper {
                        self.vector_shift_imm(PSRLD_IMM, register, 16);
                    }
                    self.vector_shift_imm(PSLLD_IMM, register, 16);
                }
                self.load_vector(word.vd(), X2)?;
                slow.extend(self.emit_float_fused(shape, X2, X0, X1, [false; 2]));
            }
            Operation::SquareRoot => {
                let source = self.read_float(word.vn(), shape, X0)?;
                // The packed form has no second source, not even in VEX encoding.
                self.sse(SQRT.with_prefix(shape.prefix()), X2, source);
                slow.extend(self.emit_result_checks(shape, X2, false));
            }
            Operation::Sign { negate } => {
                let source = self.read_float(word.vn(), shape, X0)?;
                // With AH, a NaN keeps its sign.
                if self.controls.has_alternate_handling() {
                    slow.extend(self.emit_unordered_check(shape, source, source));
                }
                let (operation, mask) = if negate {
                    (XORPS, shape.sign_mask())
                } else {
                    (ANDPS, !shape.sign_mask())
                };
                self.load_constant(X2, mask);
                self.sse(operation, X2, source);
            }
            Operation::MultiplyNegated => {
                let [first, second] =
                    self.read_float_operands(word, shape, Operands::Vectors, false)?;
                let multiply = FloatBinary::Multiply;
                slow.extend(self.emit_float_binary(multiply, shape, X2, first, second));
                // The instruction negates the rounded product.
                self.load_constant(X3, shape.sign_mask());
                self.sse(XORPS, X2, X3);
            }
            Operation::FusedScalar {
                negate_product,
                negate_accumulator,
            } => {
                let [first, second] =
                    self.read_float_operands(word, shape, Operands::Vectors, false)?;
                self.load_vector(word.va(), X2)?;
                let negate = [negate_product, negate_accumulator];
                slow.extend(self.emit_float_fused(shape, X2, first, second, negate));
            }
            Operation::Convert => {
                let source = self.read_vector(word.vn(), X0)?;
                let from = if shape.double {
                    X86SsePrefix::Rep // CVTSS2SD
                } else {
                    X86SsePrefix::Repne // CVTSD2SS
                };
                self.zero_vector(X2);
                self.sse(CVT_FLOAT.with_prefix(from), X2, source);
                slow.extend(self.emit_result_checks(shape, X2, !shape.double));
            }
            Operation::Reduce(op) => {
                let source = self.read_vector(word.vn(), X0)?;
                slow.extend(self.emit_float_reduction(op, source));
                self.end_float(&mut slow);
                self.write_encoded_result(word, 4)?;
                return Ok(slow);
            }
        }
        self.end_float(&mut slow);
        self.write_encoded_result(word, shape.bytes())?;
        Ok(slow)
    }

    /// Jump if an element of either register is infinite or a NaN. An instruction
    /// for which zero times infinity is a number must not try to multiply them,
    /// because the host would record an invalid operation. Uses `X3` to `X5` and
    /// `ACC`.
    pub(super) fn emit_finite_operands_check(
        &mut self,
        shape: FloatShape,
        first: PhysReg,
        second: PhysReg,
    ) -> usize {
        self.load_constant(X5, splat(u64::from(shape.select(LARGEST_FINITE)), 4));
        for (magnitude, source) in [(X3, first), (X4, second)] {
            self.copy_vector(magnitude, source);
            self.vector_shift_imm(PSLLD_IMM, magnitude, 1);
            self.vector_shift_imm(PSRLD_IMM, magnitude, 1);
            self.sse(PCMPGTD, magnitude, X5);
        }
        self.sse(POR, X3, X4);
        self.emit_jump_if_sign(X3, shape.integer_element(), shape.bytes())
    }

    /// Jump if the product of two finite elements could be close to the largest
    /// number. Uses `X3`, `X4` and `ACC`.
    fn emit_product_check(&mut self, shape: FloatShape, first: PhysReg, second: PhysReg) -> usize {
        for (half, source) in [(X3, first), (X4, second)] {
            // Half of the upper word without the sign, so that the sum has no
            // carry.
            self.copy_vector(half, source);
            self.vector_shift_imm(PSLLD_IMM, half, 1);
            self.vector_shift_imm(PSRLD_IMM, half, 2);
        }
        self.sse(PADDD, X3, X4);
        // Half of the sum of the biased exponents for a product of 2^126 or
        // 2^1022.
        let limit = if shape.double { 3068 << 19 } else { 380 << 22 };
        self.load_constant(X4, splat(limit, 4));
        self.sse(PCMPGTD, X3, X4);
        self.emit_jump_if_sign(X3, shape.integer_element(), shape.bytes())
    }

    /// Set `X1` to the complex numbers of `source`, multiplied by the imaginary
    /// unit to the power of `rotation`. Uses `X3`.
    pub(super) fn emit_rotated(&mut self, shape: FloatShape, source: PhysReg, rotation: u8) {
        if rotation & 1 != 0 {
            // Exchange the parts of each number.
            let order = if shape.double {
                0b0100_1110
            } else {
                0b1011_0001
            };
            self.sse_imm(PSHUFD, X1, source, order);
        } else {
            self.copy_vector(X1, source);
        }
        // The signs of the odd elements.
        let imaginary = if shape.double {
            1 << 127
        } else {
            splat(1 << 63, 8)
        };
        let changed = match rotation {
            0 => return,
            1 => shape.sign_mask() & !imaginary,
            2 => shape.sign_mask(),
            _ => imaginary,
        };
        self.load_constant(X3, changed);
        self.sse(XORPS, X1, X3);
    }

    /// Set `X0` and `X1` to the halfwords of both sources of `FMLAL`, extended to
    /// words. Two of them are repeated.
    fn read_halves(
        &mut self,
        word: Word,
        shape: FloatShape,
        upper: bool,
        by_element: bool,
    ) -> Result<(), LowerError> {
        let order = match (shape.extent, upper) {
            (Extent::Full, false) => 0b1110_0100,
            (Extent::Full, true) => 0b1110_1110,
            (_, false) => 0b0000_0000,
            (_, true) => 0b0101_0101,
        };
        if by_element {
            self.load_indexed_element(word, VecElementType::F16)?;
        } else {
            let second = self.read_vector(word.vm(), X1)?;
            self.sse_imm(PSHUFD, X1, second, order);
        }
        let first = self.read_vector(word.vn(), X0)?;
        self.sse_imm(PSHUFD, X0, first, order);
        self.emit_half_to_single(X0, X0);
        self.emit_half_to_single(X1, X1);
        Ok(())
    }

    /// `UCOMIS` or `COMIS` of the two sources of a scalar instruction, or of the
    /// first one and zero. Those of half precision need F16C. Adds the jumps that
    /// need the CPU to `slow`.
    pub(super) fn emit_encoded_compare(
        &mut self,
        word: Word,
        precision: FpPrecision,
        signaling: bool,
        with_zero: bool,
        slow: &mut Vec<usize>,
    ) -> Result<(), LowerError> {
        let shape = FloatShape {
            double: precision == FpPrecision::F64,
            extent: Extent::Scalar,
        };
        let mut first = self.read_vector(word.vn(), X0)?;
        let mut second = X1;
        if with_zero {
            self.zero_vector(X1);
        } else {
            second = self.read_vector(word.vm(), X1)?;
        }
        if precision == FpPrecision::F16 {
            for (register, work) in [(&mut first, X0), (&mut second, X1)] {
                self.emit_isolate_half(work, *register);
                self.emit_half_to_single(work, work);
                *register = work;
            }
        }
        self.emit_float_compare(shape, first, second, signaling, slow);
        self.set_host_nzcv(FlagForm::Float);
        Ok(())
    }

    /// The registers with both operands of each result, one of which is `X0` and
    /// `X1` or the home of a guest register. Elements that the shape does not
    /// include raise no exception. With `doubled` they repeat those that it has,
    /// because zero divided by zero would raise one. Uses `X3`.
    fn read_float_operands(
        &mut self,
        word: Word,
        shape: FloatShape,
        operands: Operands,
        doubled: bool,
    ) -> Result<[PhysReg; 2], LowerError> {
        if doubled {
            let first = self.read_float_doubled(word.vn(), shape, X0)?;
            let second = self.read_float_doubled(word.vm(), shape, X1)?;
            return Ok([first, second]);
        }
        match operands {
            Operands::Vectors => {
                let first = self.read_float(word.vn(), shape, X0)?;
                let second = self.read_float(word.vm(), shape, X1)?;
                Ok([first, second])
            }
            Operands::Element => {
                let elem = if shape.double {
                    VecElementType::F64
                } else {
                    VecElementType::F32
                };
                self.load_indexed_element(word, elem)?;
                if shape.extent == Extent::Low {
                    self.sse(MOVQ, X1, X1);
                }
                Ok([self.read_float(word.vn(), shape, X0)?, X1])
            }
            Operands::Pairs => self.read_float_pairs(word, shape),
        }
    }

    /// The first and the second elements of all pairs.
    fn read_float_pairs(
        &mut self,
        word: Word,
        shape: FloatShape,
    ) -> Result<[PhysReg; 2], LowerError> {
        let low = self.read_vector(word.vn(), X0)?;
        if shape.extent == Extent::Scalar {
            if shape.double {
                self.vector_op(PUNPCKHQDQ, X1, low, low);
            } else {
                self.sse_imm(PSHUFD, X1, low, 0b0101_0101);
            }
            return Ok([low, X1]);
        }
        let high = self.read_vector(word.vm(), X1)?;
        match (shape.extent, shape.double) {
            (Extent::Low, _) => {
                self.vector_op(PUNPCKLDQ, X3, low, high);
                self.sse(MOVQ, X0, X3);
                self.vector_shift_imm(PSRLDQ, X3, 8);
            }
            (_, false) => {
                self.vector_op_imm(SHUFPS, X3, low, high, 0b1101_1101);
                self.vector_op_imm(SHUFPS, X0, low, high, 0b1000_1000);
            }
            (_, true) => {
                self.vector_op(PUNPCKHQDQ, X3, low, high);
                self.vector_op(PUNPCKLQDQ, X0, low, high);
            }
        }
        self.copy_vector(X1, X3);
        Ok([X0, X1])
    }

    /// Jump if the magnitude of an element is larger than `limit`, which is the
    /// upper word of a number for each element type. Uses `X3`, `X4` and `ACC`.
    pub(super) fn emit_magnitude_check(
        &mut self,
        shape: FloatShape,
        source: PhysReg,
        limit: [u32; 2],
    ) -> usize {
        let limit = shape.select(limit);
        if shape.extent == Extent::Scalar {
            self.emit_high_word(shape.double, source);
            let mut e = self.asm();
            e.emit_and_ri(ACC, 0x7FFF_FFFF, OpWidth::W32);
            e.emit_cmp_ri(ACC, i64::from(limit), OpWidth::W32);
            return self.emit_jcc_placeholder(X86Cond::A);
        }
        self.load_constant(X4, splat(0x7FFF_FFFF, 4));
        self.sse(PAND, X4, source);
        if shape.double {
            self.sse_imm(PSHUFD, X4, X4, 0b1111_0101);
        }
        self.load_constant(X3, splat(u64::from(limit), 4));
        self.sse(PCMPGTD, X4, X3);
        self.emit_jump_if_any(shape, X4)
    }

    /// Set `X2` to all ones in the elements for which `comparison` holds. For a NaN
    /// it does not, and only the test for equality accepts quiet NaNs, on both
    /// architectures. Adds the jumps that need the CPU to `slow`.
    fn emit_float_comparison(
        &mut self,
        word: Word,
        shape: FloatShape,
        comparison: Comparison,
        with: CompareWith,
        slow: &mut Vec<usize>,
    ) -> Result<(), LowerError> {
        let first = self.read_float(word.vn(), shape, X0)?;
        let second = match with {
            CompareWith::Vector | CompareWith::Magnitude => {
                let second = self.read_float(word.vm(), shape, X1)?;
                self.emit_hidden_subnormal_check(shape, first, second, slow);
                second
            }
            CompareWith::Zero | CompareWith::ZeroFirst => X1,
        };
        self.emit_compare_elements(shape, [first, second], comparison, with);
        Ok(())
    }

    /// [`Self::emit_float_comparison`] of two registers. A comparison with zero
    /// only changes the second one. Changes `X0` to `X3`.
    pub(super) fn emit_compare_elements(
        &mut self,
        shape: FloatShape,
        [mut first, mut second]: [PhysReg; 2],
        comparison: Comparison,
        with: CompareWith,
    ) {
        if matches!(with, CompareWith::Zero | CompareWith::ZeroFirst) {
            self.zero_vector(second);
        }
        if with == CompareWith::Magnitude {
            self.load_constant(X3, !shape.sign_mask());
            self.vector_op(ANDPS, X0, first, X3);
            self.vector_op(ANDPS, X1, second, X3);
            [first, second] = [X0, X1];
        }
        if with == CompareWith::ZeroFirst {
            std::mem::swap(&mut first, &mut second);
        }
        // The host has only the opposite order.
        let predicate = match comparison {
            Comparison::Equal => CMP_EQ,
            Comparison::GreaterOrEqual => CMP_LE,
            Comparison::Greater => CMP_LT,
        };
        let compare = CMP.with_prefix(shape.prefix());
        self.vector_op_imm(compare, X2, second, first, predicate);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn operation(word: u32) -> Option<Operation> {
        FloatInstruction::decode(Word(word)).map(|instruction| instruction.operation)
    }

    #[test]
    fn conversions_follow_the_encoding() {
        let to = |width, signed, rounding, fraction, general| Operation::ToInteger {
            conversion: ToInteger {
                width,
                signed,
                rounding,
            },
            fraction,
            general,
        };
        let from = |width, signed, fraction, general| Operation::FromInteger {
            width,
            signed,
            fraction,
            general,
        };
        let (word, doubleword) = (OpWidth::W32, OpWidth::W64);
        let [down, up, truncate] = [DOWN, UP, TRUNCATE].map(Rounding::Host);
        let away = Rounding::TiesAway;
        for (raw, expected) in [
            // fcvtps w23, s17
            (0x1e28_0237, Some(to(word, true, up, 0, true))),
            // fcvtau x22, d22
            (0x9e65_02d6, Some(to(doubleword, false, away, 0, true))),
            // fcvtzs x19, d26, #11
            (0x9e58_d753, Some(to(doubleword, true, truncate, 11, true))),
            // scvtf s9, w6, #6
            (0x1e02_e8c9, Some(from(word, true, 6, true))),
            // The fraction would have more bits than the word.
            (0x1e02_68c9, None),
            // fcvtzu v1.4s, v2.4s, #3
            (0x6f3d_fc41, Some(to(word, false, truncate, 3, false))),
            // ucvtf d1, d2, #64
            (0x7f40_e441, Some(from(doubleword, false, 64, false))),
            // fcvtms v1.2s, v2.2s
            (0x0e21_b841, Some(to(word, true, down, 0, false))),
            // fjcvtzs w1, d2
            (0x1e7e_0041, None),
            // fmov w1, s2
            (0x1e26_0041, None),
        ] {
            assert_eq!(operation(raw), expected, "{raw:#010x}");
        }
    }

    #[test]
    fn other_operations_follow_the_encoding() {
        let fused = |rotation, by_element| Operation::ComplexFused {
            rotation,
            by_element,
        };
        let long = |subtract, upper, by_element| Operation::FusedLong {
            subtract,
            upper,
            by_element,
        };
        let bfloat = |upper, by_element| Operation::FusedBfloat { upper, by_element };
        let to_width = |width, rounding| Operation::RoundToWidth { width, rounding };
        let extended = |operands| Operation::MultiplyExtended { operands };
        let estimate = Operation::Estimate;
        for (raw, expected) in [
            // fmulx v0.4s, v1.4s, v2.4s
            (0x4e22_dc20, extended(Operands::Vectors)),
            // frecps d0, d1, d2 and frsqrts v0.2s, v1.2s, v2.2s
            (0x5e62_fc20, Operation::ReciprocalStep { root: false }),
            (0x0ea2_fc20, Operation::ReciprocalStep { root: true }),
            // frecpe v0.4s, v1.4s, frsqrte d0, d1 and frecpx s0, s1
            (0x4ea1_d820, estimate(Estimate::Reciprocal)),
            (0x7ee1_d820, estimate(Estimate::ReciprocalRoot)),
            (0x5ea1_f820, estimate(Estimate::ReciprocalExponent)),
            // frint32z s0, s1 and frint64x v0.2d, v1.2d
            (
                0x1e28_4020,
                to_width(OpWidth::W32, Rounding::Host(TRUNCATE)),
            ),
            (0x6e61_f820, to_width(OpWidth::W64, Rounding::Control)),
            // fcadd v0.4s, v1.4s, v2.4s, #270
            (0x6e82_f420, Operation::ComplexAdd { rotate_270: true }),
            // fcmla v0.2d, v1.2d, v2.2d, #180 and
            // fcmla v0.4s, v1.4s, v2.s[1], #90
            (0x6ec2_d420, fused(2, false)),
            (0x6f82_3820, fused(1, true)),
            // fmlal v0.4s, v1.4h, v2.4h and fmlsl2 v0.2s, v1.2h, v2.h[0]
            (0x4e22_ec20, long(false, false, false)),
            (0x2f82_c020, long(true, true, true)),
            // bfmlalt v0.4s, v1.8h, v2.8h and bfmlalb v0.4s, v1.8h, v2.h[3]
            (0x6ec2_fc20, bfloat(true, false)),
            (0x0ff2_f020, bfloat(false, true)),
            // fabs s0, s1, fneg v0.2d, v1.2d and fsqrt v0.4s, v1.4s
            (0x1e20_c020, Operation::Sign { negate: false }),
            (0x6ee0_f820, Operation::Sign { negate: true }),
            (0x6ea1_f820, Operation::SquareRoot),
            // fnmul d0, d1, d2 and fnmsub d0, d1, d2, d3
            (0x1e62_8820, Operation::MultiplyNegated),
            (
                0x1f62_8c20,
                Operation::FusedScalar {
                    negate_product: false,
                    negate_accumulator: true,
                },
            ),
            // fmaxv s0, v1.4s and fminnmv s0, v1.4s
            (0x6e30_f820, Operation::Reduce(FloatBinary::Maximum)),
            (0x6eb0_c820, Operation::Reduce(FloatBinary::Minimum)),
            // fcvt d0, s1 and frintp s0, s1
            (0x1e22_c020, Operation::Convert),
            (
                0x1e24_c020,
                Operation::Round {
                    rounding: Rounding::Host(UP),
                    exact: false,
                },
            ),
        ] {
            assert_eq!(operation(raw), Some(expected), "{raw:#010x}");
        }
    }

    #[test]
    fn half_precision_and_reserved_words_are_no_operations() {
        // fmla v0.4s, v10.4s, v10.s[0]
        assert!(operation(0x4f8a_1140).is_some());
        for raw in [
            0x0e42_1420, // fadd v0.4h, v1.4h, v2.4h
            0x0e62_d420, // fadd with doublewords in half a register
            0x0fc0_1000, // fmla with doublewords in half a register
            0x4fe0_1000, // fmla v0.2d, v0.2d with the reserved L
            0x1ee2_2820, // fadd h0, h1, h2
            0x2f82_3020, // fcmla by element with words in half a register
        ] {
            assert_eq!(operation(raw), None, "{raw:#010x}");
        }
    }
}
