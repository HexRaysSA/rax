//! Half-precision instructions, which keep their A64 encoding.
//!
//! The operands are extended to single precision, which has more than twice the
//! fraction bits of half precision. A sum, product, quotient or square root that
//! is rounded to single precision first therefore gives the same half as the
//! exact one, and products of two halves are exact. Only a fused operation can
//! round twice, which [`Aarch64X86_64Lowerer::emit_half_sum`] finds.
//!
//! Four elements fit in a host register, so eight take two passes. A scalar is
//! copied to all four elements, because unrelated ones could raise exceptions.
//! The CPU behind the guest state computes the results that are NaNs, or that
//! were rounded up to the smallest normal number, see [`super::float`].

use crate::ir::ops::X86SsePrefix;
use crate::ir::types::{OpWidth, VReg, VecElementType};
use crate::lower::LowerError;
use crate::lower::regalloc::PhysReg;
use crate::lower::x86_64::X86Cond;

use super::asm::*;
use super::encoded_estimate::Estimate;
use super::encoded_float::{
    CompareWith, FOUR_SINGLES, LARGEST_FINITE, Operands, Operation, decode_scalar, from_integer,
    scalar_rounding, three_same_operation, to_integer, two_registers_operation,
};
use super::encoded_instruction::Word;
use super::float::{Extent, FloatBinary, FloatShape};
use super::float_convert::{NEAREST, Rounding, SCALAR_SINGLE, TRUNCATE};
use super::float_environment::FloatControls;
use super::vector::splat;
use super::{ACC, Aarch64X86_64Lowerer, HostFeatures, RHS};

/// The largest single-precision numbers below 2^15 and 2^16.
const BELOW_2_15: u32 = 0x46FF_FFFF;
const BELOW_2_16: u32 = 0x477F_FFFF;
/// Integers up to this one are exact in single precision.
const EXACT_INTEGER: i64 = 1 << 24;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum HalfOperation {
    /// An operation that words and doublewords have, too.
    Shared(Operation),
    /// `FCVT` to a half, from a doubleword or from a word.
    FromFloat {
        double: bool,
    },
    /// `FCVT` from a half.
    ToFloat {
        double: bool,
    },
    SquareRoot,
    /// `FNMUL`.
    MultiplyNegated,
    /// `FMADD`, `FMSUB`, `FNMADD` and `FNMSUB`.
    FusedScalar {
        negate_product: bool,
        negate_accumulator: bool,
    },
    /// The minimum or maximum of all elements.
    Reduce(FloatBinary),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct HalfInstruction {
    operation: HalfOperation,
    /// That of the source.
    extent: Extent,
}

/// The four halfwords of a register that one pass computes with.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Part {
    /// Copies of the lowest one.
    Scalar,
    Low,
    High,
}

fn decode_scalar_half(word: Word) -> Option<HalfOperation> {
    match word.0 & 0xffff_fc00 {
        0x1e23_c000 => return Some(HalfOperation::FromFloat { double: false }),
        0x1e63_c000 => return Some(HalfOperation::FromFloat { double: true }),
        0x1ee2_4000 => return Some(HalfOperation::ToFloat { double: false }),
        0x1ee2_c000 => return Some(HalfOperation::ToFloat { double: true }),
        _ => {}
    }
    if word.matches(0xffc0_0000, 0x1fc0_0000) {
        let [negate_accumulator, subtract] = [21, 15].map(|bit| word.bit(bit));
        return Some(HalfOperation::FusedScalar {
            negate_product: negate_accumulator != subtract,
            negate_accumulator,
        });
    }
    if !word.matches(0x7fc0_0000, 0x1ec0_0000) {
        return None;
    }
    if word.matches(0xffe0_fc00, 0x1ee0_8800) {
        return Some(HalfOperation::MultiplyNegated);
    }
    if word.matches(0xffff_fc00, 0x1ee1_c000) {
        return Some(HalfOperation::SquareRoot);
    }
    if word.matches(0xfffc_7c00, 0x1ee4_4000) {
        return Some(HalfOperation::Shared(Operation::Round {
            rounding: scalar_rounding(word)?,
            exact: word.field(15, 3) == 6,
        }));
    }
    let operation = decode_scalar(Word(word.0 & !(1 << 23)))?;
    let has_half = !matches!(operation, Operation::RoundToWidth { .. });
    has_half.then_some(HalfOperation::Shared(operation))
}

/// The minima and maxima of all elements, and the operations on the pair in a
/// scalar source.
fn decode_reduction(word: Word) -> Option<HalfInstruction> {
    use FloatBinary::{Add, Maximum, Minimum};
    let pair = |op| Operation::Binary {
        op,
        operands: Operands::Pairs,
        absolute: false,
    };
    let scalar = match word.0 & 0xffff_fc00 {
        0x5e30_d800 => Some(Add),
        0x5e30_c800 | 0x5e30_f800 => Some(Maximum),
        0x5eb0_c800 | 0x5eb0_f800 => Some(Minimum),
        _ => None,
    };
    if let Some(op) = scalar {
        return Some(HalfInstruction {
            operation: HalfOperation::Shared(pair(op)),
            extent: Extent::Scalar,
        });
    }
    let op = match word.0 & 0xbfff_fc00 {
        0x0e30_c800 | 0x0e30_f800 => Maximum,
        0x0eb0_c800 | 0x0eb0_f800 => Minimum,
        _ => return None,
    };
    Some(HalfInstruction {
        operation: HalfOperation::Reduce(op),
        extent: extent(word, false),
    })
}

/// Instructions whose second operand is one element, or one complex number.
fn decode_by_element(word: Word) -> Option<(bool, Operation)> {
    // The number of a complex element has only the bits H and L.
    if word.matches(0xbfc0_9400, 0x2f40_1000) {
        let exists = word.bit(30) || !word.bit(11);
        let operation = Operation::ComplexFused {
            rotation: word.field(13, 2) as u8,
            by_element: true,
        };
        return exists.then_some((false, operation));
    }
    let scalar = word.class(0x0fc0_0400, 0x0f00_0000)?;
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
        _ => return None,
    };
    Some((scalar, operation))
}

/// Vector instructions and their scalar forms.
fn decode_vector(word: Word) -> Option<(bool, HalfOperation)> {
    let shared = |(scalar, operation)| (scalar, HalfOperation::Shared(operation));
    if let Some(scalar) = word.class(0x0f60_c400, 0x0e40_0400) {
        return Some(shared((scalar, three_same_operation(word, scalar)?)));
    }
    if let Some(scalar) = word.class(0x0f7e_0c00, 0x0e78_0800) {
        if !scalar && word.matches(0xbfff_fc00, 0x2ef9_f800) {
            return Some((false, HalfOperation::SquareRoot));
        }
        let operation = two_registers_operation(word, scalar, OpWidth::W16)?;
        return match operation {
            // The sign has no single-precision arithmetic.
            Operation::RoundToWidth { .. } | Operation::Sign { .. } => None,
            _ => Some(shared((scalar, operation))),
        };
    }
    if let Some(scalar) = word.class(0x0f80_0400, 0x0f00_0400) {
        let count = word.field(16, 7);
        if !(16..32).contains(&count) {
            return None;
        }
        let fraction = (32 - count) as u8;
        let operation = match word.field(11, 5) {
            0b11100 => from_integer(word, OpWidth::W16, fraction),
            0b11111 => to_integer(word, OpWidth::W16, Rounding::Host(TRUNCATE), fraction),
            _ => return None,
        };
        return Some(shared((scalar, operation)));
    }
    if word.matches(0xbfe0_ec00, 0x2e40_e400) {
        let rotate_270 = word.bit(12);
        return Some(shared((false, Operation::ComplexAdd { rotate_270 })));
    }
    if word.matches(0xbfe0_e400, 0x2e40_c400) {
        let operation = Operation::ComplexFused {
            rotation: word.field(11, 2) as u8,
            by_element: false,
        };
        return Some(shared((false, operation)));
    }
    decode_by_element(word).map(shared)
}

fn extent(word: Word, scalar: bool) -> Extent {
    match (scalar, word.bit(30)) {
        (true, _) => Extent::Scalar,
        (false, true) => Extent::Full,
        (false, false) => Extent::Low,
    }
}

impl HalfInstruction {
    pub(super) fn decode(word: Word) -> Option<Self> {
        if let Some(operation) = decode_scalar_half(word) {
            return Some(Self {
                operation,
                extent: Extent::Scalar,
            });
        }
        if let Some(instruction) = decode_reduction(word) {
            return Some(instruction);
        }
        let (scalar, operation) = decode_vector(word)?;
        Some(Self {
            operation,
            extent: extent(word, scalar),
        })
    }

    pub(super) fn is_inline(&self, host: &HostFeatures, controls: FloatControls) -> bool {
        // With AH, the steps round to nearest and raise no exception.
        let is_step = matches!(
            self.operation,
            HalfOperation::Shared(Operation::ReciprocalStep { .. })
        );
        let is_exact =
            controls.has_ieee_halves() && !(is_step && controls.has_alternate_handling());
        host.converts_halves() && host.sse42 && is_exact
    }
}

impl Aarch64X86_64Lowerer {
    /// Returns the jumps for results that need the CPU.
    pub(super) fn lower_encoded_half(
        &mut self,
        word: Word,
        instruction: HalfInstruction,
    ) -> Result<Vec<usize>, LowerError> {
        let HalfInstruction { operation, extent } = instruction;
        let mut slow = self.begin_float();
        match operation {
            HalfOperation::Shared(Operation::ToInteger {
                conversion,
                fraction,
                general: true,
            }) => {
                self.read_half(word.vn(), X0, Part::Scalar)?;
                self.emit_scale(X0, i32::from(fraction));
                slow.extend(self.emit_scalar_to_integer(SCALAR_SINGLE, conversion, X0));
                self.end_float(&mut slow);
                self.write_gpr(word.general(0), ACC)?;
                return Ok(slow);
            }
            HalfOperation::Shared(Operation::FromInteger {
                width,
                signed,
                fraction,
                general: true,
            }) => {
                self.load_vreg_to(word.general(5), ACC, OpWidth::W64)?;
                if fraction != 0 {
                    slow.push(self.emit_exact_integer_check(width, signed));
                }
                // Without a fraction, an integer that is rounded here is larger
                // than every half.
                slow.extend(self.emit_scalar_from_integer(false, width, signed));
                self.emit_scale(X2, -i32::from(fraction));
                slow.push(self.emit_half_result());
                self.end_float(&mut slow);
                self.write_encoded_result(word, 2)?;
                return Ok(slow);
            }
            HalfOperation::FromFloat { double } => {
                let source = self.read_vector(word.vn(), X0)?;
                self.emit_convert_to_half(double, source, &mut slow);
                self.end_float(&mut slow);
                self.write_encoded_result(word, 2)?;
                return Ok(slow);
            }
            HalfOperation::ToFloat { double } => {
                let source = self.read_vector(word.vn(), X0)?;
                self.emit_convert_from_half(double, source, &mut slow);
                self.end_float(&mut slow);
                self.write_encoded_result(word, if double { 8 } else { 4 })?;
                return Ok(slow);
            }
            // Its exponent depends on the type.
            HalfOperation::Shared(Operation::Estimate(Estimate::ReciprocalExponent)) => {
                let source = self.read_vector(word.vn(), X0)?;
                slow.extend(self.emit_reciprocal_exponent(OpWidth::W16, source));
                self.write_encoded_result(word, 2)?;
                return Ok(slow);
            }
            HalfOperation::Reduce(op) => {
                slow.extend(self.emit_half_reduction(word, op, extent)?);
                self.end_float(&mut slow);
                self.write_encoded_result(word, 2)?;
                return Ok(slow);
            }
            _ => {}
        }
        let bytes = match extent {
            Extent::Scalar => {
                slow.extend(self.emit_half_elements(word, operation, extent, Part::Scalar)?);
                2
            }
            Extent::Low => {
                slow.extend(self.emit_half_elements(word, operation, extent, Part::Low)?);
                8
            }
            Extent::Full => {
                let block = Self::frame_mem(self.call_block());
                slow.extend(self.emit_half_elements(word, operation, extent, Part::Low)?);
                self.store_vector64(block, X2);
                slow.extend(self.emit_half_elements(word, operation, extent, Part::High)?);
                self.load_vector64(X3, block);
                self.vector_op(PUNPCKLQDQ, X2, X3, X2);
                16
            }
        };
        self.end_float(&mut slow);
        self.write_encoded_result(word, bytes)?;
        Ok(slow)
    }

    /// Set the low half of `X2` to the four results for `part` of the sources.
    /// Returns the jumps for results that need the CPU.
    fn emit_half_elements(
        &mut self,
        word: Word,
        operation: HalfOperation,
        extent: Extent,
        part: Part,
    ) -> Result<Vec<usize>, LowerError> {
        let mut slow = Vec::new();
        let operation = match operation {
            HalfOperation::Shared(operation) => operation,
            HalfOperation::SquareRoot => {
                self.read_half(word.vn(), X0, part)?;
                self.sse(SQRT, X2, X0);
                return Ok(vec![self.emit_half_result()]);
            }
            HalfOperation::MultiplyNegated => {
                self.read_half(word.vn(), X0, part)?;
                self.read_half(word.vm(), X1, part)?;
                self.emit_half_product(false);
                let slow = self.emit_half_result();
                // The instruction negates the rounded product.
                self.load_constant(X3, splat(0x8000, 2));
                self.sse(PXOR, X2, X3);
                return Ok(vec![slow]);
            }
            HalfOperation::FusedScalar {
                negate_product,
                negate_accumulator,
            } => {
                self.read_half(word.vn(), X0, part)?;
                self.read_half(word.vm(), X1, part)?;
                self.emit_half_product(negate_product);
                self.read_half(word.va(), X0, part)?;
                if negate_accumulator {
                    self.load_constant(X3, FOUR_SINGLES.sign_mask());
                    self.sse(XORPS, X0, X3);
                }
                slow.extend(self.emit_half_sum());
                slow.push(self.emit_half_result());
                return Ok(slow);
            }
            HalfOperation::Reduce(_)
            | HalfOperation::FromFloat { .. }
            | HalfOperation::ToFloat { .. } => unreachable!("lowered as a whole"),
        };
        match operation {
            Operation::Binary {
                op,
                operands,
                absolute,
            } => {
                self.read_half_operands(word, extent, part, operands)?;
                slow.extend(self.emit_half_binary(op));
                if absolute {
                    // Rounding depends on the sign, so it comes first.
                    slow.push(self.emit_half_result());
                    self.load_constant(X3, splat(0x7FFF, 2));
                    self.sse(PAND, X2, X3);
                    return Ok(slow);
                }
            }
            Operation::MultiplyExtended { operands } => {
                self.read_half_operands(word, extent, part, operands)?;
                slow.push(self.emit_finite_operands_check(FOUR_SINGLES, X0, X1));
                self.emit_half_product(false);
            }
            Operation::Fused { subtract, operands } => {
                self.read_half_operands(word, extent, part, operands)?;
                self.emit_half_product(subtract);
                self.read_half(word.vd(), X0, part)?;
                slow.extend(self.emit_half_sum());
            }
            Operation::ReciprocalStep { root } => {
                self.read_half_operands(word, extent, part, Operands::Vectors)?;
                slow.push(self.emit_finite_operands_check(FOUR_SINGLES, X0, X1));
                self.emit_half_product(true);
                let constant = if root { 3f32 } else { 2f32 };
                self.load_constant(X0, splat(constant.to_bits().into(), 4));
                slow.extend(self.emit_half_sum());
                self.emit_scale(X2, if root { -1 } else { 0 });
            }
            Operation::ComplexAdd { rotate_270 } => {
                self.read_half(word.vn(), X0, part)?;
                self.read_half(word.vm(), X1, part)?;
                self.emit_rotated(FOUR_SINGLES, X1, if rotate_270 { 3 } else { 1 });
                self.vector_op(ADD, X2, X0, X1);
            }
            Operation::ComplexFused {
                rotation,
                by_element,
            } => {
                if by_element {
                    let source = self.read_vector(word.vm(), X1)?;
                    let pair = (word.field(11, 1) << 1 | word.field(21, 1)) as u8;
                    self.sse_imm(PSHUFD, X1, source, pair * 0b0101_0101);
                    self.emit_half_to_single(X1, X1);
                } else {
                    self.read_half(word.vm(), X1, part)?;
                }
                self.emit_rotated(FOUR_SINGLES, X1, rotation);
                // The real or the imaginary part for both products. The other one
                // could be a signaling NaN, which the conversion would report.
                let source = self.select_halves(word.vn(), X0, part)?;
                let odd = rotation & 1 != 0;
                let repeated = if odd { 0b1111_0101 } else { 0b1010_0000 };
                self.sse_imm(PSHUFLW, X0, source, repeated);
                self.emit_half_to_single(X0, X0);
                self.emit_half_product(false);
                self.read_half(word.vd(), X0, part)?;
                slow.extend(self.emit_half_sum());
            }
            Operation::Compare { comparison, with } => {
                self.read_half(word.vn(), X0, part)?;
                if matches!(with, CompareWith::Vector | CompareWith::Magnitude) {
                    self.read_half(word.vm(), X1, part)?;
                }
                self.emit_compare_elements(FOUR_SINGLES, [X0, X1], comparison, with);
                self.sse(PACKSSDW, X2, X2);
                return Ok(slow);
            }
            Operation::Round { rounding, exact } => {
                self.read_half(word.vn(), X0, part)?;
                if exact {
                    self.emit_exact_round(FOUR_SINGLES, rounding, X2, X0);
                } else {
                    if rounding == Rounding::TiesAway {
                        slow.push(self.emit_magnitude_check(FOUR_SINGLES, X0, LARGEST_FINITE));
                    }
                    self.emit_round(FOUR_SINGLES, rounding, X2, X0);
                }
            }
            Operation::ToInteger {
                conversion,
                fraction,
                ..
            } => {
                self.read_half(word.vn(), X0, part)?;
                self.emit_scale(X0, i32::from(fraction));
                // No number below the limit rounds to it, because a half that is
                // larger than 2^11 is an integer.
                let (limit, pack) = if conversion.signed {
                    (BELOW_2_15, PACKSSDW)
                } else {
                    (BELOW_2_16, PACKUSDW)
                };
                let limit = Some(limit);
                self.emit_words_from_singles(FOUR_SINGLES, conversion, X0, limit, &mut slow);
                self.sse(pack, X2, X2);
                return Ok(slow);
            }
            Operation::FromInteger {
                signed, fraction, ..
            } => {
                let source = self.select_halves(word.vn(), X0, part)?;
                self.sse(if signed { PMOVSXWD } else { PMOVZXWD }, X2, source);
                self.sse(CVT_WORDS, X2, X2); // CVTDQ2PS
                self.emit_scale(X2, -i32::from(fraction));
            }
            Operation::Estimate(estimate @ (Estimate::Reciprocal | Estimate::ReciprocalRoot)) => {
                // Estimates have eight fraction bits for every type, so a half
                // represents them, even as a subnormal number.
                self.read_half(word.vn(), X0, part)?;
                if estimate == Estimate::Reciprocal {
                    // The reciprocal of a smaller number is too large.
                    self.load_constant(X3, !FOUR_SINGLES.sign_mask());
                    self.sse(PAND, X3, X0);
                    self.load_constant(X4, FOUR_SINGLES.power_of_two(-16));
                    self.sse(PCMPGTD, X4, X3);
                    slow.push(self.emit_jump_if_any(FOUR_SINGLES, X4));
                }
                slow.extend(self.emit_estimate(estimate, FOUR_SINGLES, X0));
            }
            Operation::Widen { .. }
            | Operation::Narrow { .. }
            | Operation::Estimate(Estimate::ReciprocalExponent)
            | Operation::RoundToWidth { .. }
            | Operation::FusedLong { .. }
            | Operation::FusedBfloat { .. }
            | Operation::SquareRoot
            | Operation::Sign { .. }
            | Operation::MultiplyNegated
            | Operation::FusedScalar { .. }
            | Operation::Convert
            | Operation::Reduce(_) => {
                return Err(LowerError::UnsupportedOp {
                    op: format!("AArch64 instruction {:#010x}", word.0),
                });
            }
        }
        slow.push(self.emit_half_result());
        Ok(slow)
    }

    /// A register whose low half has the four halfwords `part` of `vreg`. That is
    /// `scratch` or the home of `vreg`.
    fn select_halves(
        &mut self,
        vreg: VReg,
        scratch: PhysReg,
        part: Part,
    ) -> Result<PhysReg, LowerError> {
        let source = self.read_vector(vreg, scratch)?;
        match part {
            Part::Low => return Ok(source),
            Part::Scalar => self.sse_imm(PSHUFLW, scratch, source, 0),
            Part::High => self.sse_imm(PSHUFD, scratch, source, 0b1110_1110),
        }
        Ok(scratch)
    }

    /// Set `dst` to the halfwords `part` of `vreg` in single precision.
    fn read_half(&mut self, vreg: VReg, dst: PhysReg, part: Part) -> Result<(), LowerError> {
        let source = self.select_halves(vreg, dst, part)?;
        self.emit_half_to_single(dst, source);
        Ok(())
    }

    /// Set `X0` and `X1` to the operands of four results in single precision.
    fn read_half_operands(
        &mut self,
        word: Word,
        extent: Extent,
        part: Part,
        operands: Operands,
    ) -> Result<(), LowerError> {
        match operands {
            Operands::Vectors => {
                self.read_half(word.vn(), X0, part)?;
                self.read_half(word.vm(), X1, part)
            }
            Operands::Element => {
                self.load_indexed_element(word, VecElementType::F16)?;
                self.emit_half_to_single(X1, X1);
                self.read_half(word.vn(), X0, part)
            }
            Operands::Pairs if part == Part::Scalar => {
                let source = self.read_vector(word.vn(), X0)?;
                self.sse_imm(PSHUFLW, X1, source, 0b0101_0101);
                self.sse_imm(PSHUFLW, X0, source, 0);
                self.emit_half_to_single(X0, X0);
                self.emit_half_to_single(X1, X1);
                Ok(())
            }
            Operands::Pairs => {
                // Four pairs, of both sources or of one with eight elements.
                let source = if part == Part::High {
                    word.vm()
                } else {
                    word.vn()
                };
                self.load_vector(source, X0)?;
                if extent == Extent::Low {
                    let second = self.read_vector(word.vm(), X1)?;
                    self.sse(PUNPCKLQDQ, X0, second);
                }
                // The first elements go to the low half and the second ones to
                // the high half.
                let order = [0, 1, 4, 5, 8, 9, 12, 13, 2, 3, 6, 7, 10, 11, 14, 15];
                self.load_constant(X3, u128::from_le_bytes(order));
                self.sse(PSHUFB, X0, X3);
                self.sse_imm(PSHUFD, X1, X0, 0b1110_1110);
                self.emit_half_to_single(X0, X0);
                self.emit_half_to_single(X1, X1);
                Ok(())
            }
        }
    }

    /// Set `X2` to `X0 op X1`. Returns the jump for operands that need the CPU.
    fn emit_half_binary(&mut self, op: FloatBinary) -> Vec<usize> {
        if matches!(op, FloatBinary::Minimum | FloatBinary::Maximum) {
            return self.emit_float_binary(op, FOUR_SINGLES, X2, X0, X1);
        }
        self.vector_op(op.instruction(), X2, X0, X1);
        Vec::new()
    }

    /// Set `X2` to the product of `X0` and `X1`, which is exact, or to its
    /// negation.
    fn emit_half_product(&mut self, negate: bool) {
        self.vector_op(MUL, X2, X0, X1);
        if negate {
            self.load_constant(X3, FOUR_SINGLES.sign_mask());
            self.sse(XORPS, X2, X3);
        }
    }

    /// Multiply the elements of `register`, which have few enough bits to stay
    /// exact, by 2 to the power of `exponent`. Uses `X3`.
    fn emit_scale(&mut self, register: PhysReg, exponent: i32) {
        if exponent != 0 {
            self.load_constant(X3, FOUR_SINGLES.power_of_two(exponent));
            self.sse(MUL, register, X3);
        }
    }

    /// Add `X0` to the product in `X2`. Rounding the sum to a half gives the same
    /// as rounding the exact one, unless one of the returned jumps is taken.
    /// Changes `X0`, `X1`, `X3`, `X4` and `X5`.
    fn emit_half_sum(&mut self) -> Vec<usize> {
        if self.controls.rounding() != NEAREST {
            return self.emit_directed_half_sum();
        }
        self.vector_op(ADD, X1, X2, X0);
        // The code below has no infinite operands.
        let mut slow = vec![self.emit_magnitude_check(FOUR_SINGLES, X1, LARGEST_FINITE)];
        // The error of the sum, which is exact (Knuth's TwoSum).
        self.vector_op(SUB, X3, X1, X2);
        self.vector_op(SUB, X4, X1, X3);
        self.vector_op(SUB, X4, X2, X4);
        self.vector_op(SUB, X0, X0, X3);
        self.sse(ADD, X4, X0);
        self.zero_vector(X0);
        self.sse_imm(CMP, X4, X0, CMP_NOT_EQUAL);
        // An error matters if the rounded sum is halfway between two halves, and
        // for results that are subnormal or close to that.
        self.load_constant(X3, splat(0x1FFF, 4));
        self.sse(PAND, X3, X1);
        self.load_constant(X0, splat(0x1000, 4));
        self.sse(PCMPEQD, X3, X0);
        self.copy_vector(X0, X1);
        self.vector_shift_imm(PSLLD_IMM, X0, 1);
        self.vector_shift_imm(PSRLD_IMM, X0, 1);
        self.load_constant(X5, FOUR_SINGLES.power_of_two(-13));
        self.sse(PCMPGTD, X5, X0);
        self.sse(POR, X3, X5);
        self.sse(PAND, X4, X3);
        slow.push(self.emit_jump_if_any(FOUR_SINGLES, X4));
        self.copy_vector(X2, X1);
        slow
    }

    /// [`Self::emit_half_sum`] with rounding in one direction. Rounding twice
    /// gives the same number then. The second rounding may be exact although the
    /// first one is not, which hides an underflow, so the CPU computes results
    /// that are subnormal or close to that.
    fn emit_directed_half_sum(&mut self) -> Vec<usize> {
        self.sse(ADD, X2, X0);
        self.load_constant(X3, !FOUR_SINGLES.sign_mask());
        self.sse(PAND, X3, X2);
        self.zero_vector(X0);
        self.vector_op(PCMPGTD, X4, X3, X0);
        self.load_constant(X5, FOUR_SINGLES.power_of_two(-13));
        self.sse(PCMPGTD, X5, X3);
        self.sse(PAND, X4, X5);
        vec![self.emit_jump_if_any(FOUR_SINGLES, X4)]
    }

    /// Round the elements of `X2` to halves in its low half. Returns the jump for
    /// NaNs and for the smallest normal number. Uses `X3` to `X5` and `ACC`.
    fn emit_half_result(&mut self) -> usize {
        self.emit_single_to_half(X2, X2);
        self.load_constant(X3, splat(0x7FFF, 2));
        self.sse(PAND, X3, X2);
        self.load_constant(X4, splat(0x0400, 2));
        self.sse(PCMPEQW, X4, X3);
        self.load_constant(X5, splat(0x7C00, 2));
        self.sse(PCMPGTW, X3, X5);
        self.sse(POR, X3, X4);
        self.emit_jump_if_sign(X3, VecElementType::I16, 8)
    }

    /// Set the lowest element of `X2` to the minimum or maximum of the source.
    fn emit_half_reduction(
        &mut self,
        word: Word,
        op: FloatBinary,
        extent: Extent,
    ) -> Result<Vec<usize>, LowerError> {
        let mut slow = Vec::new();
        self.read_half(word.vn(), X0, Part::Low)?;
        if extent == Extent::Full {
            self.read_half(word.vn(), X1, Part::High)?;
            slow.extend(self.emit_half_binary(op));
            self.copy_vector(X0, X2);
        }
        // The upper two of four elements, then the upper one of two.
        for order in [0b1110_1110, 0b0101_0101] {
            self.sse_imm(PSHUFD, X1, X0, order);
            slow.extend(self.emit_half_binary(op));
            self.copy_vector(X0, X2);
        }
        slow.push(self.emit_half_result());
        Ok(slow)
    }

    /// Jump if single precision may not represent the integer in `ACC`. Uses
    /// `RHS`.
    fn emit_exact_integer_check(&mut self, width: OpWidth, signed: bool) -> usize {
        let mut e = self.asm();
        if !signed {
            e.emit_cmp_ri(ACC, EXACT_INTEGER, width);
            return self.emit_jcc_placeholder(X86Cond::A);
        }
        e.emit_mov_rr(RHS, ACC, width);
        e.emit_add_ri(RHS, EXACT_INTEGER, width);
        e.emit_cmp_ri(RHS, 2 * EXACT_INTEGER, width);
        self.emit_jcc_placeholder(X86Cond::A)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn decode(word: u32) -> Option<(HalfOperation, Extent)> {
        HalfInstruction::decode(Word(word)).map(|found| (found.operation, found.extent))
    }

    #[test]
    fn instructions_follow_the_encoding() {
        use Extent::{Full, Low, Scalar};
        let binary = |op, operands| {
            HalfOperation::Shared(Operation::Binary {
                op,
                operands,
                absolute: false,
            })
        };
        let fused =
            |subtract, operands| HalfOperation::Shared(Operation::Fused { subtract, operands });
        let [vectors, element] = [Operands::Vectors, Operands::Element];
        let add = binary(FloatBinary::Add, vectors);
        let add_pair = binary(FloatBinary::Add, Operands::Pairs);
        let maximum = HalfOperation::Reduce(FloatBinary::Maximum);
        let [estimate, exponent] = [Estimate::Reciprocal, Estimate::ReciprocalExponent]
            .map(|estimate| HalfOperation::Shared(Operation::Estimate(estimate)));
        for (word, expected) in [
            // fadd v0.4h, v1.4h, v2.4h and fadd h0, h1, h2
            (0x0e42_1420, Some((add, Low))),
            (0x1ee2_2820, Some((add, Scalar))),
            // fmla v0.8h, v1.8h, v2.8h and fmls h13, h14, v13.h[0]
            (0x4e42_0c20, Some((fused(false, vectors), Full))),
            (0x5f0d_51cd, Some((fused(true, element), Scalar))),
            // faddp h30, v21.2h
            (0x5e30_dabe, Some((add_pair, Scalar))),
            // fmaxv h31, v31.4h
            (0x0e30_fbff, Some((maximum, Low))),
            // fsqrt v3.8h, v21.8h and fsqrt h1, h9
            (0x6ef9_faa3, Some((HalfOperation::SquareRoot, Full))),
            (0x1ee1_c121, Some((HalfOperation::SquareRoot, Scalar))),
            // fnmsub h15, h5, h5, h11
            (
                0x1fe5_acaf,
                Some((
                    HalfOperation::FusedScalar {
                        negate_product: false,
                        negate_accumulator: true,
                    },
                    Scalar,
                )),
            ),
            // fcvt h8, d6 and fcvt d6, h8
            (
                0x1e63_c0c8,
                Some((HalfOperation::FromFloat { double: true }, Scalar)),
            ),
            (
                0x1ee2_c106,
                Some((HalfOperation::ToFloat { double: true }, Scalar)),
            ),
            // fadd v0.4s, v1.4s, v2.4s and fadd s0, s1, s2
            (0x4e22_d420, None),
            (0x1e22_2820, None),
            // frecpe v28.4h, v28.4h
            (0x0ef9_db9c, Some((estimate, Low))),
            // frecpx h27, h25
            (0x5ef9_fb3b, Some((exponent, Scalar))),
            // fcmp h1, h2
            (0x1ee2_2020, None),
            // fcmla v3.4h, v3.4h, v19.h[2], #90 without that element
            (0x2f53_3863, None),
        ] {
            assert_eq!(decode(word), expected, "{word:#010x}");
        }
    }

    #[test]
    fn conversions_follow_the_encoding() {
        let conversion = |word| match decode(word) {
            Some((
                HalfOperation::Shared(Operation::ToInteger {
                    conversion: to,
                    fraction,
                    general,
                }),
                extent,
            )) => Some((to.width, to.signed, fraction, general, extent)),
            _ => None,
        };
        for (word, expected) in [
            // fcvtps w18, h18
            (0x1ee8_0252, (OpWidth::W32, true, 0, true, Extent::Scalar)),
            // fcvtzu x4, h4, #61
            (0x9ed9_0c84, (OpWidth::W64, false, 61, true, Extent::Scalar)),
            // fcvtzs v11.8h, v9.8h, #14
            (0x4f12_fd2b, (OpWidth::W16, true, 14, false, Extent::Full)),
            // fcvtas h20, h6
            (0x5e79_c8d4, (OpWidth::W16, true, 0, false, Extent::Scalar)),
        ] {
            assert_eq!(conversion(word), Some(expected), "{word:#010x}");
        }
    }
}
