//! Arithmetic of half precision (FEAT_FP16) in single and double precision.
//!
//! Armv8.0 converts halves to and from both. Single precision has more than twice the
//! bits of a half and two more, so the second rounding of a sum, a difference, a
//! product, a quotient or a square root changes nothing (Figueroa, "When is double
//! rounding innocuous?", 1995). The product of two halves is even exact. A fused
//! operation is exact in double precision, or its smaller operand is far below the
//! last bit of the other one.
//!
//! The conversion of a signaling NaN sets FPSR.IOC like the operation, but makes the
//! NaN quiet. The operations return the first signaling NaN before any quiet one, so
//! [`Expansion::take_signaling`] puts it in the first place.

use super::{ADD, BIC, BIT, CMHI, EOR, Expansion, MOVI_ZERO, ORR, Q, RA, RD, RM, RN, SHL, splat};

/// Bits of a half.
const HALF: u32 = 16;
const SIGN: u64 = 0x8000;

// Conversions of the low elements, the high ones with `Q`.
const FCVTL_HALVES: u32 = 0x0e21_7800;
const FCVTL_SINGLES: u32 = 0x0e61_7800;
const FCVTN_TO_HALVES: u32 = 0x0e21_6800;
/// `FCVTXN`, whose result has an odd last bit if it is inexact, so that the next
/// rounding is that of the exact value.
const FCVTXN_TO_SINGLES: u32 = 0x2e61_6800;
const XTN_TO_HALVES: u32 = 0x0e61_2800;
/// `SXTL` and, with `UNSIGNED`, `UXTL` of 16-bit elements.
const SXTL_HALVES: u32 = 0x0f10_a400;
const UNSIGNED: u32 = 1 << 29;

const FCVT_HALF_TO_SINGLE: u32 = 0x1ee2_4000;
const FCVT_HALF_TO_DOUBLE: u32 = 0x1ee2_c000;
const FCVT_SINGLE_TO_HALF: u32 = 0x1e23_c000;
const FCVT_DOUBLE_TO_HALF: u32 = 0x1e63_c000;

/// `BIC` of the sign bit of eight halves in place, and `MOVI` of these bits.
const BIC_SIGNS: u32 = 0x6f04_b400;
const MOVI_SIGNS: u32 = 0x4f04_a400;

const FCMEQ_SINGLES: u32 = 0x4e20_e400;
const FMLA_DOUBLES: u32 = 0x4e60_cc00;

/// The elements that an instruction computes.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum Shape {
    /// One element. The instruction clears the others.
    Scalar,
    /// Four halves.
    Low,
    /// Eight halves.
    All,
}

impl Shape {
    fn of_vector(word: u32) -> Self {
        if word & Q != 0 { Self::All } else { Self::Low }
    }

    /// The bit of Q for an operation on halves.
    fn q(self) -> u32 {
        if self == Self::All { Q } else { 0 }
    }
}

/// The word for single precision of an Advanced SIMD instruction with three registers
/// of halves, for four elements or as a scalar.
fn three_singles(word: u32, shape: Shape) -> u32 {
    let singles = word & 0xffa0_fc00 & !(1 << 22) | 1 << 21 | 0xc000;
    if shape == Shape::Scalar {
        singles
    } else {
        singles | Q
    }
}

/// The word for single precision of an Advanced SIMD instruction with two registers
/// of halves.
fn two_singles(word: u32, shape: Shape) -> u32 {
    let singles = word & 0xffff_fc00 & !0x0058_0000;
    if shape == Shape::Scalar {
        singles
    } else {
        singles | Q
    }
}

impl Expansion {
    /// The replacement of an instruction of FEAT_FP16.
    pub(super) fn halves(&mut self) -> Option<()> {
        let word = self.word;
        let class = |mask: u32, value: u32| word & mask == value;
        let vector = Shape::of_vector(word);
        if class(0x9f60_c400, 0x0e40_0400) {
            self.three_registers(vector)
        } else if class(0xdf60_c400, 0x5e40_0400) {
            self.three_registers(Shape::Scalar)
        } else if class(0x9f7e_0c00, 0x0e78_0800) {
            self.two_registers(vector)
        } else if class(0xdf7e_0c00, 0x5e78_0800) {
            self.two_registers(Shape::Scalar)
        } else if class(0xff3e_cc00, 0x5e30_c800) {
            self.scalar_pair()
        } else if class(0xbf3e_cc00, 0x0e30_c800) {
            self.across_lanes(vector)
        } else if class(0xbff8_fc00, 0x0f00_fc00) {
            self.vector_immediate(vector)
        } else if class(0x9ff0_fc00, 0x0f10_e400) || class(0x9ff0_fc00, 0x0f10_fc00) {
            self.fixed_point(vector)
        } else if class(0xdff0_fc00, 0x5f10_e400) || class(0xdff0_fc00, 0x5f10_fc00) {
            self.fixed_point(Shape::Scalar)
        } else if class(0xbfc0_b400, 0x0f00_1000) || class(0x9fc0_f400, 0x0f00_9000) {
            self.by_element(vector)
        } else if class(0xffc0_b400, 0x5f00_1000) || class(0xdfc0_f400, 0x5f00_9000) {
            self.by_element(Shape::Scalar)
        } else if class(0xffc0_0000, 0x1fc0_0000) {
            self.scalar_fused()
        } else if class(0x7fe0_fc00, 0x1ee0_0000) {
            self.convert_integer()
        } else if class(0x7fe0_0000, 0x1ec0_0000) {
            self.convert_fixed_point()
        } else {
            self.scalar_float()
        }
    }

    /// The low or, with `high`, the upper halves of `rn` in single precision.
    fn singles(&mut self, shape: Shape, rn: u32, high: bool) -> Option<u32> {
        let opcode = match shape {
            Shape::Scalar => FCVT_HALF_TO_SINGLE,
            _ if high => FCVTL_HALVES | Q,
            _ => FCVTL_HALVES,
        };
        self.unary(opcode, rn)
    }

    /// Write the elements of `low` and `high` to `Vd` in half precision.
    fn round_to_halves(&mut self, shape: Shape, low: u32, high: Option<u32>) {
        let rd = self.register(RD);
        if shape == Shape::Scalar {
            self.unary_in(FCVT_SINGLE_TO_HALF, rd, low);
        } else {
            self.unary_in(FCVTN_TO_HALVES, rd, low);
        }
        if let Some(high) = high {
            self.unary_in(FCVTN_TO_HALVES | Q, rd, high);
        }
    }

    /// Write the low 16 bits of the elements of `low` and `high` to `Vd`.
    fn narrow(&mut self, shape: Shape, low: u32, high: Option<u32>) {
        let rd = self.register(RD);
        if shape == Shape::Scalar {
            self.isolate_in(HALF, rd, low, 0);
        } else {
            self.unary_in(XTN_TO_HALVES, rd, low);
        }
        if let Some(high) = high {
            self.unary_in(XTN_TO_HALVES | Q, rd, high);
        }
    }

    /// Compute `operation` for the low and the upper elements of `operands` in single
    /// precision. The results are in new registers.
    fn in_singles(
        &mut self,
        shape: Shape,
        operands: &[u32],
        mut operation: impl FnMut(&mut Self, &[u32]) -> Option<u32>,
    ) -> Option<(u32, Option<u32>)> {
        let mut half = |expansion: &mut Self, high: bool| {
            let mut wide = Vec::with_capacity(operands.len());
            for &operand in operands {
                wide.push(expansion.singles(shape, operand, high)?);
            }
            let result = operation(expansion, &wide)?;
            wide.retain(|&register| register != result);
            expansion.release(&wide);
            Some(result)
        };
        let low = half(self, false)?;
        let high = match shape {
            Shape::All => Some(half(self, true)?),
            _ => None,
        };
        Some((low, high))
    }

    /// All ones in the halves of `rn` that are signaling NaNs.
    pub(super) fn signaling(&mut self, rn: u32, limits: [u32; 2]) -> Option<u32> {
        // Without its sign, such a NaN is between 0xf800 and 0xfc00.
        let result = self.temporary()?;
        self.shift_left_in(SHL, HALF, result, rn, 1);
        self.binary_in(super::ADD | 1 << 22, result, result, limits[0]);
        self.binary_in(CMHI | 1 << 22, result, limits[1], result);
        Some(result)
    }

    /// The constants for [`Self::signaling`].
    pub(super) fn signaling_limits(&mut self) -> Option<[u32; 2]> {
        Some([
            self.constant(splat(HALF, 0x07ff))?,
            self.constant(splat(HALF, 0x03ff))?,
        ])
    }

    /// `first` with the signaling NaNs of `second` in the elements where `first` has
    /// none. An operation then finds the NaN that it has to return in `first`. With
    /// `both`, the second result has it as well, for operations that prefer a number to
    /// a quiet NaN.
    fn take_signaling(&mut self, first: u32, second: u32, both: bool) -> Option<[u32; 2]> {
        let limits = self.signaling_limits()?;
        let in_first = self.signaling(first, limits)?;
        let in_second = self.signaling(second, limits)?;
        self.release(&limits);
        let new_second = if both {
            let copy = self.copy(second)?;
            self.binary_in(BIT, copy, first, in_first);
            copy
        } else {
            second
        };
        self.binary_in(super::BIC, in_second, in_second, in_first);
        let new_first = self.copy(first)?;
        self.binary_in(BIT, new_first, second, in_second);
        self.release(&[in_first, in_second]);
        Some([new_first, new_second])
    }

    /// The halves of `rn` with the opposite sign, also those of NaNs.
    fn negated(&mut self, rn: u32) -> Option<u32> {
        let signs = self.temporary()?;
        self.emit(MOVI_SIGNS | signs);
        self.binary_in(EOR, signs, signs, rn);
        Some(signs)
    }

    fn three_registers(&mut self, shape: Shape) -> Option<()> {
        self.operate(shape, self.register(RN), self.register(RM))
    }

    fn by_element(&mut self, shape: Shape) -> Option<()> {
        let index = self.field(11, 1) << 2 | self.field(20, 2);
        let element = self.duplicate(HALF, self.field(RM, 4), index)?;
        let rn = self.register(RN);
        let operation = match self.field(12, 4) {
            0b0001 | 0b0101 => {
                let subtracts = self.field(14, 1) != 0;
                return self.fused(shape, rn, element, subtracts);
            }
            _ if self.field(29, 1) != 0 => FMULX,
            _ => FMUL,
        };
        self.operate_as(shape, operation, rn, element)
    }

    /// Write the sums of the halves of `rn` and `rm` to `Vd`.
    pub(super) fn add_halves(&mut self, shape: Shape, rn: u32, rm: u32) -> Option<()> {
        const FADD: Operation = Operation {
            unsigned: 0,
            high: 0,
            opcode: 0b010,
        };
        self.operate_as(shape, FADD, rn, rm)
    }

    /// The operation of the instruction for the elements of `rn` and `rm`.
    fn operate(&mut self, shape: Shape, rn: u32, rm: u32) -> Option<()> {
        let operation = Operation {
            unsigned: self.field(29, 1),
            high: self.field(23, 1),
            opcode: self.field(11, 3),
        };
        self.operate_as(shape, operation, rn, rm)
    }

    fn operate_as(&mut self, shape: Shape, operation: Operation, rn: u32, rm: u32) -> Option<()> {
        const UZP1: u32 = 0x0e40_1800;
        const UZP2: u32 = 0x0e40_5800;
        let is_scalar = shape == Shape::Scalar;
        let single = operation.single(shape);
        let (mut first, mut second) = (rn, rm);
        let kind = operation.kind(is_scalar)?;
        match kind {
            Kind::Fused { subtracts } => return self.fused(shape, rn, rm, subtracts),
            Kind::Comparison => {
                let (low, high) = self.in_singles(shape, &[rn, rm], |expansion, operands| {
                    expansion.binary_in(single, operands[0], operands[0], operands[1]);
                    Some(operands[0])
                })?;
                self.narrow(shape, low, high);
                return Some(());
            }
            Kind::Pairs(_) => {
                first = self.binary(UZP1 | shape.q(), rn, rm)?;
                second = self.binary(UZP2 | shape.q(), rn, rm)?;
            }
            Kind::Arithmetic | Kind::Number | Kind::Step | Kind::Distance => {}
        }
        let prefers_numbers = matches!(kind, Kind::Number | Kind::Pairs(true));
        let single = match kind {
            // The same operation, but not on pairs.
            Kind::Pairs(_) => pair_operation(operation),
            Kind::Distance if is_scalar => FSUB_SINGLE,
            Kind::Distance => FSUB.single(shape),
            _ => single,
        };
        if kind == Kind::Step {
            return self.step(shape, single, first, second);
        }
        let [first, second] = self.take_signaling(first, second, prefers_numbers)?;
        let (low, high) = self.in_singles(shape, &[first, second], |expansion, operands| {
            expansion.binary_in(single, operands[0], operands[0], operands[1]);
            Some(operands[0])
        })?;
        self.round_to_halves(shape, low, high);
        if kind == Kind::Distance {
            // The rounding depends on the sign of the difference.
            self.emit(BIC_SIGNS & !Q | shape.q() | self.register(RD));
        }
        Some(())
    }

    /// `FRECPS` or `FRSQRTS`, whose result is exact in double precision.
    fn step(&mut self, shape: Shape, single: u32, rn: u32, rm: u32) -> Option<()> {
        // The operation changes the sign of its first operand, also that of a NaN.
        let second = self.negated(rm)?;
        let limits = self.signaling_limits()?;
        let in_first = self.signaling(rn, limits)?;
        let in_second = self.signaling(rm, limits)?;
        self.release(&limits);
        self.binary_in(super::BIC, in_second, in_second, in_first);
        let first = self.copy(rn)?;
        self.binary_in(BIT, first, second, in_second);
        self.release(&[in_first, in_second, second]);
        let double = single | 1 << 22;
        self.in_doubles(shape, &[first, rm], |expansion, operands| {
            expansion.binary_in(double, operands[0], operands[0], operands[1]);
            Some(operands[0])
        })
    }

    /// Compute `operation` in double precision and write the results to `Vd`.
    fn in_doubles(
        &mut self,
        shape: Shape,
        operands: &[u32],
        mut operation: impl FnMut(&mut Self, &[u32]) -> Option<u32>,
    ) -> Option<()> {
        if shape == Shape::Scalar {
            let mut wide = Vec::with_capacity(operands.len());
            for &operand in operands {
                wide.push(self.unary(FCVT_HALF_TO_DOUBLE, operand)?);
            }
            let result = operation(self, &wide)?;
            self.unary_in(FCVT_DOUBLE_TO_HALF, self.register(RD), result);
            return Some(());
        }
        let (low, high) = self.in_singles(shape, operands, |expansion, singles| {
            let result = expansion.temporary()?;
            for q in [0, Q] {
                let mut wide = Vec::with_capacity(singles.len());
                for &single in singles {
                    // The upper elements can take the place of all four.
                    let register = if q == 0 {
                        expansion.temporary()?
                    } else {
                        single
                    };
                    expansion.unary_in(FCVTL_SINGLES | q, register, single);
                    wide.push(register);
                }
                let doubles = operation(expansion, &wide)?;
                expansion.unary_in(FCVTXN_TO_SINGLES | q, result, doubles);
                if q == 0 {
                    expansion.release(&wide);
                }
            }
            Some(result)
        })?;
        self.round_to_halves(shape, low, high);
        Some(())
    }

    /// `Vd` plus or minus the products of `rn` and `rm`, rounded once.
    pub(super) fn fused(&mut self, shape: Shape, rn: u32, rm: u32, subtracts: bool) -> Option<()> {
        let first = if subtracts { self.negated(rn)? } else { rn };
        self.fused_with(shape, self.register(RD), first, rm)
    }

    /// `addend` plus the products of `rn` and `rm`, rounded once, in `Vd`.
    fn fused_with(&mut self, shape: Shape, addend: u32, rn: u32, rm: u32) -> Option<()> {
        // The addend is the first operand, then `rn`. If one of the three is a
        // signaling NaN, both have the first one. A quiet addend alone would give the
        // default NaN for the product of infinity and zero.
        let limits = self.signaling_limits()?;
        let in_addend = self.signaling(addend, limits)?;
        let in_first = self.signaling(rn, limits)?;
        let any = self.signaling(rm, limits)?;
        self.release(&limits);
        let signaling = self.copy(rm)?;
        self.binary_in(BIT, signaling, rn, in_first);
        self.binary_in(BIT, signaling, addend, in_addend);
        self.binary_in(ORR, any, any, in_first);
        self.binary_in(ORR, any, any, in_addend);
        self.release(&[in_addend, in_first]);
        let addend = self.copy(addend)?;
        let first = self.copy(rn)?;
        self.binary_in(BIT, addend, signaling, any);
        self.binary_in(BIT, first, signaling, any);
        self.release(&[signaling, any]);
        let is_scalar = shape == Shape::Scalar;
        self.in_doubles(shape, &[addend, first, rm], |expansion, operands| {
            let [addend, first, second] = *operands else {
                return None;
            };
            if is_scalar {
                const FMADD_DOUBLE: u32 = 0x1f40_0000;
                expansion.emit(FMADD_DOUBLE | second << RM | addend << RA | first << RN | addend);
            } else {
                expansion.binary_in(FMLA_DOUBLES, addend, first, second);
            }
            Some(addend)
        })
    }

    /// `FMADD`, `FMSUB`, `FNMADD` and `FNMSUB`.
    fn scalar_fused(&mut self) -> Option<()> {
        let [rn, rm, ra] = [RN, RM, RA].map(|low| self.register(low));
        let (negates_all, negates_product) = (self.field(21, 1) != 0, self.field(15, 1) != 0);
        let addend = if negates_all { self.negated(ra)? } else { ra };
        let first = if negates_all != negates_product {
            self.negated(rn)?
        } else {
            rn
        };
        self.fused_with(Shape::Scalar, addend, first, rm)
    }

    fn two_registers(&mut self, shape: Shape) -> Option<()> {
        let rn = self.register(RN);
        let (unsigned, high) = (self.field(29, 1), self.field(23, 1));
        let single = two_singles(self.word, shape);
        match (self.field(12, 5), high) {
            // FCVTN, FCVTP, FCVTM, FCVTZ and FCVTA.
            (0b11010 | 0b11011, _) | (0b11100, 0) => self.to_integers(shape, rn, single, 0),
            (0b11101, 0) => self.from_integers(shape, rn, single),
            (0b01100..=0b01110, 1) => {
                let (low, high) = self.in_singles(shape, &[rn], |expansion, operands| {
                    expansion.unary_in(single, operands[0], operands[0]);
                    Some(operands[0])
                })?;
                self.narrow(shape, low, high);
                Some(())
            }
            (0b01111, 1) => self.change_sign(shape, unsigned != 0),
            (0b11111, 1) if unsigned == 0 => self.reciprocal_exponent(),
            // FRINT, FSQRT, FRECPE and FRSQRTE.
            _ => {
                let (low, high) = self.in_singles(shape, &[rn], |expansion, operands| {
                    expansion.unary_in(single, operands[0], operands[0]);
                    Some(operands[0])
                })?;
                self.round_to_halves(shape, low, high);
                Some(())
            }
        }
    }

    /// `FABS` or, if it `negates`, `FNEG`.
    fn change_sign(&mut self, shape: Shape, negates: bool) -> Option<()> {
        let [rd, rn] = [RD, RN].map(|low| self.register(low));
        let source = if shape == Shape::Scalar {
            self.isolate(HALF, rn, 0)?
        } else {
            rn
        };
        let q = shape.q();
        if negates {
            let signs = self.temporary()?;
            let first = splat(HALF, SIGN) & if shape == Shape::Scalar { 0xffff } else { !0 };
            self.constant_in(signs, first);
            self.binary_in(EOR & !Q | q, rd, source, signs);
        } else {
            self.binary_in(ORR & !Q | q, rd, source, source);
            self.emit(BIC_SIGNS & !Q | q | rd);
        }
        Some(())
    }

    /// `FRECPX`: the exponent of the reciprocal, without a fraction.
    fn reciprocal_exponent(&mut self) -> Option<()> {
        const EXPONENT: u128 = 0x7c00;
        const LARGEST: u128 = 0x7800;
        let rd = self.register(RD);
        let source = self.isolate(HALF, self.register(RN), 0)?;
        let single = self.unary(FCVT_HALF_TO_SINGLE, source)?;
        // A NaN becomes quiet, or the default one. Everything else keeps its value.
        let nan = self.unary(FCVT_SINGLE_TO_HALF, single)?;
        let mask = self.constant(EXPONENT)?;
        let exponent = self.binary(super::AND, source, mask)?;
        let inverted = self.binary(EOR, exponent, mask)?;
        self.unary_in(CMEQ_ZERO_HALVES, exponent, exponent);
        self.constant_in(mask, LARGEST);
        self.binary_in(BIT, inverted, mask, exponent);
        self.constant_in(mask, u128::from(SIGN));
        self.binary_in(BIT, inverted, source, mask);
        self.binary_in(FCMEQ_SINGLES, single, single, single);
        self.binary_in(super::BSL, single, inverted, nan);
        self.isolate_in(HALF, rd, single, 0);
        Some(())
    }

    /// Convert halves with `operation`, which gives integers of 32 bits, and saturate
    /// them to 16 bits. The integers have `fraction` bits after the point.
    fn to_integers(&mut self, shape: Shape, rn: u32, operation: u32, fraction: u32) -> Option<()> {
        const FCVTZS_FIXED: u32 = 0x4f00_fc00;
        const SMIN: u32 = 0x4ea0_6c00;
        const SMAX: u32 = 0x4ea0_6400;
        const UMIN: u32 = 0x6ea0_6c00;
        let unsigned = self.field(29, 1) * UNSIGNED;
        let limits = match (unsigned != 0, fraction) {
            // Infinity alone is too large. It gives all ones, also in the low half.
            (true, 0) => Vec::new(),
            (true, _) => vec![(UMIN, self.constant(splat(32, 0xffff))?)],
            (false, _) => vec![
                (SMIN, self.constant(splat(32, 0x7fff))?),
                (SMAX, self.constant(splat(32, 0xffff_8000))?),
            ],
        };
        let zero = self.temporary()?;
        if unsigned != 0 && fraction != 0 {
            self.emit(MOVI_ZERO | zero);
        }
        // The other elements are zeros, which every step keeps.
        let operation = if shape == Shape::Scalar {
            operation & !(1 << 28) | Q
        } else {
            operation
        };
        let (low, high) = self.in_singles(shape, &[rn], |expansion, operands| {
            let source = operands[0];
            let result = expansion.unary(operation, source)?;
            if !limits.is_empty() {
                // With 16 more bits, the numbers that do not fit into 16 bits do not
                // fit into 32, and set FPSR.IOC. Those are integers, so the first
                // conversion did not set FPSR.IXC.
                let position = 64 - (16 + fraction);
                if unsigned != 0 {
                    // The first conversion decides about negative numbers. Those above
                    // -1 are zero.
                    expansion.binary_in(SMAX, source, source, zero);
                }
                expansion.unary_in(FCVTZS_FIXED | unsigned | position << 16, source, source);
            }
            for &(limit, value) in &limits {
                expansion.binary_in(limit, result, result, value);
            }
            Some(result)
        })?;
        self.narrow(shape, low, high);
        Some(())
    }

    /// Convert integers of 16 bits with `operation` for integers of 32 bits, which
    /// gives exact singles.
    fn from_integers(&mut self, shape: Shape, rn: u32, operation: u32) -> Option<()> {
        let unsigned = self.field(29, 1) * UNSIGNED;
        let (source, operation) = if shape == Shape::Scalar {
            (self.isolate(HALF, rn, 0)?, operation & !(1 << 28) | Q)
        } else {
            (rn, operation)
        };
        let low = self.unary(SXTL_HALVES | unsigned, source)?;
        self.unary_in(operation, low, low);
        let high = if shape == Shape::All {
            let high = self.unary(SXTL_HALVES | unsigned | Q, source)?;
            self.unary_in(operation, high, high);
            Some(high)
        } else {
            None
        };
        let shape = if shape == Shape::Scalar {
            Shape::Low
        } else {
            shape
        };
        self.round_to_halves(shape, low, high);
        Some(())
    }

    /// `SCVTF`, `UCVTF`, `FCVTZS` and `FCVTZU` between halves and fixed-point numbers of
    /// 16 bits.
    fn fixed_point(&mut self, shape: Shape) -> Option<()> {
        let rn = self.register(RN);
        let fraction = 32 - self.field(16, 7);
        let opcode = self.word & (UNSIGNED | 1 << 28 | 0x0f00_fc00);
        let single = opcode | Q | (64 - fraction) << 16;
        if self.field(12, 1) != 0 {
            self.to_integers(shape, rn, single, fraction)
        } else {
            self.from_integers(shape, rn, single)
        }
    }

    /// `FADDP`, `FMAXP`, `FMINP`, `FMAXNMP` and `FMINNMP` of the two lowest halves.
    fn scalar_pair(&mut self) -> Option<()> {
        let rn = self.register(RN);
        let (operation, prefers_numbers) = self.reduction()?;
        let second = self.isolate(HALF, rn, 1)?;
        let [first, second] = self.take_signaling(rn, second, prefers_numbers)?;
        let (low, _) = self.in_singles(Shape::Scalar, &[first, second], |expansion, singles| {
            expansion.binary_in(operation, singles[0], singles[0], singles[1]);
            Some(singles[0])
        })?;
        self.round_to_halves(Shape::Scalar, low, None);
        Some(())
    }

    /// The scalar operation in single precision of a reduction, and whether it prefers
    /// a number to a quiet NaN.
    fn reduction(&self) -> Option<(u32, bool)> {
        const FADD: u32 = 0x1e20_2800;
        const FMAX: u32 = 0x1e20_4800;
        const FMIN: u32 = 0x1e20_5800;
        const FMAXNM: u32 = 0x1e20_6800;
        const FMINNM: u32 = 0x1e20_7800;
        Some(match (self.field(12, 5), self.field(23, 1)) {
            (0b01100, 0) => (FMAXNM, true),
            (0b01100, 1) => (FMINNM, true),
            (0b01101, 0) => (FADD, false),
            (0b01111, 0) => (FMAX, false),
            (0b01111, 1) => (FMIN, false),
            _ => return None,
        })
    }

    /// `FMAXV`, `FMINV`, `FMAXNMV` and `FMINNMV`. Pairs of neighbors give the same tree
    /// of operations as the halves of the vector.
    fn across_lanes(&mut self, shape: Shape) -> Option<()> {
        const UZP1: u32 = 0x0e40_1800;
        const UZP2: u32 = 0x0e40_5800;
        const FMAXNMP: u32 = 0x6e20_c400;
        const FMAXP: u32 = 0x6e20_f400;
        /// The bit for the smaller of two numbers.
        const SMALLER: u32 = 1 << 23;
        let rn = self.register(RN);
        let (scalar, prefers_numbers) = self.reduction()?;
        let is_smaller = self.field(23, 1) * SMALLER;
        let pairs = is_smaller | if prefers_numbers { FMAXNMP } else { FMAXP };
        let first = self.binary(UZP1 | shape.q(), rn, rn)?;
        let second = self.binary(UZP2 | shape.q(), rn, rn)?;
        let [first, second] = self.take_signaling(first, second, prefers_numbers)?;
        let [low, other] = [first, second].map(|rn| self.singles(Shape::Low, rn, false));
        let (low, other) = (low?, other?);
        // The same operation without pairs, for four singles.
        let vector = pairs & !UNSIGNED;
        self.binary_in(vector, low, low, other);
        if shape == Shape::All {
            self.binary_in(pairs, low, low, low);
        }
        self.isolate_in(32, other, low, 1);
        self.binary_in(scalar, low, low, other);
        self.round_to_halves(Shape::Scalar, low, None);
        Some(())
    }

    /// `FMOV` of an immediate to four or eight halves.
    fn vector_immediate(&mut self, shape: Shape) -> Option<()> {
        let immediate = self.field(16, 3) << 5 | self.field(5, 5);
        let value = splat(HALF, expanded_half(immediate));
        let kept = if shape == Shape::All { !0 } else { !0 >> 64 };
        self.constant_in(self.register(RD), value & kept);
        Some(())
    }

    /// The scalar instructions with one or two operands, comparisons and `FCSEL`.
    fn scalar_float(&mut self) -> Option<()> {
        /// The bits that select half precision.
        const TYPE: u32 = 3 << 22;
        let word = self.word;
        let class = |mask: u32, value: u32| word & mask == value;
        let single = word & !TYPE;
        let [rd, rn, rm] = [RD, RN, RM].map(|low| self.register(low));
        if class(0xffe0_0c00, 0x1ee0_0800) {
            // FMAXNM and FMINNM.
            let prefers_numbers = matches!(self.field(12, 4), 6 | 7);
            // The rounding of FNMUL depends on the sign that the product has first.
            let negates = self.field(12, 4) == 8;
            let opcode = if negates {
                FMUL.single(Shape::Scalar)
            } else {
                single & 0xffe0_fc00
            };
            let [first, second] = self.take_signaling(rn, rm, prefers_numbers)?;
            let (low, _) =
                self.in_singles(Shape::Scalar, &[first, second], |expansion, singles| {
                    expansion.binary_in(opcode, singles[0], singles[0], singles[1]);
                    Some(singles[0])
                })?;
            self.round_to_halves(Shape::Scalar, low, None);
            if negates {
                let sign = self.constant(u128::from(SIGN))?;
                self.binary_in(EOR, rd, rd, sign);
            }
        } else if class(0xffe0_1fe0, 0x1ee0_1000) {
            let value = expanded_half(self.field(13, 8));
            self.constant_in(rd, u128::from(value));
        } else if class(0xffe0_fc07, 0x1ee0_2000) {
            let first = self.unary(FCVT_HALF_TO_SINGLE, rn)?;
            let with_zero = self.field(3, 1) != 0;
            let second = if with_zero {
                0
            } else {
                self.unary(FCVT_HALF_TO_SINGLE, rm)?
            };
            self.emit(single & !(31 << RN | 31 << RM) | first << RN | second << RM);
            self.writes_flags = true;
        } else if class(0xffe0_0c00, 0x1ee0_0400) {
            // Without the comparison, the operands must not set FPSR.IOC.
            const FCSEL: u32 = 0x1e20_0c00;
            let condition = self.field(12, 4) << 12;
            let zero = self.temporary()?;
            self.emit(MOVI_ZERO | zero);
            let [first, second] = [rn, rm].map(|operand| {
                let chosen = self.binary(FCSEL | condition, operand, zero)?;
                self.unary_in(FCVT_HALF_TO_SINGLE, chosen, chosen);
                Some(chosen)
            });
            self.emit(single & !(31 << RN | 31 << RM) | first? << RN | second? << RM);
            self.writes_flags = true;
        } else if class(0xffe0_0c00, 0x1ee0_0c00) {
            let first = self.isolate(HALF, rn, 0)?;
            let second = self.isolate(HALF, rm, 0)?;
            self.binary_in(single & 0xffe0_fc00, rd, first, second);
        } else if class(0xffe0_7c00, 0x1ee0_4000) {
            match self.field(15, 6) {
                0 => self.isolate_in(HALF, rd, rn, 0),
                1 => self.change_sign(Shape::Scalar, false)?,
                2 => self.change_sign(Shape::Scalar, true)?,
                _ => {
                    let source = self.unary(FCVT_HALF_TO_SINGLE, rn)?;
                    self.unary_in(single & 0xffff_fc00, source, source);
                    self.unary_in(FCVT_SINGLE_TO_HALF, rd, source);
                }
            }
        } else {
            return None;
        }
        Some(())
    }

    /// Conversions between a half and an integer in a general-purpose register, and
    /// `FMOV`.
    fn convert_integer(&mut self) -> Option<()> {
        const UMOV_HALF: u32 = 0x0e02_3c00;
        const FMOV_FROM_WORD: u32 = 0x1e27_0000;
        /// The type of doubles in place of that of halves.
        const DOUBLE: u32 = 2 << 22;
        let word = self.word;
        let [rd, rn] = [RD, RN].map(|low| self.register(low));
        match self.field(16, 3) {
            0b110 => self.emit_general(UMOV_HALF | rn << RN | rd, 1 << RD),
            0b111 => {
                let value = self.temporary()?;
                self.emit_general(FMOV_FROM_WORD | rn << RN | value, 1 << RN);
                self.isolate_in(HALF, rd, value, 0);
            }
            0b010 | 0b011 => {
                // The conversion is exact, or the number is too large for a half.
                let double = self.temporary()?;
                self.emit_general(word & !31 ^ DOUBLE | double, 1 << RN);
                self.unary_in(FCVT_DOUBLE_TO_HALF, rd, double);
            }
            _ => {
                let double = self.unary(FCVT_HALF_TO_DOUBLE, rn)?;
                self.emit_general(word & !(31 << RN) ^ DOUBLE | double << RN, 1 << RD);
            }
        }
        Some(())
    }

    /// `SCVTF`, `UCVTF`, `FCVTZS` and `FCVTZU` between a half and a fixed-point number
    /// in a general-purpose register.
    fn convert_fixed_point(&mut self) -> Option<()> {
        const DOUBLE: u32 = 2 << 22;
        let word = self.word;
        let [rd, rn] = [RD, RN].map(|low| self.register(low));
        let fraction = 64 - self.field(10, 6);
        let is_wide = self.field(31, 1) != 0;
        if self.field(16, 3) & 0b110 != 0b010 {
            let double = self.unary(FCVT_HALF_TO_DOUBLE, rn)?;
            self.emit_general(word & !(31 << RN) ^ DOUBLE | double << RN, 1 << RD);
        } else if is_wide && fraction > 37 {
            self.convert_long_fraction(fraction)?;
        } else {
            // A number that does not fit into 53 bits is too large for a half.
            let double = self.temporary()?;
            self.emit_general(word & !31 ^ DOUBLE | double, 1 << RN);
            self.unary_in(FCVT_DOUBLE_TO_HALF, rd, double);
        }
        Some(())
    }

    /// Convert an integer of 64 bits with more than 37 bits after the point to a half.
    fn convert_long_fraction(&mut self, fraction: u32) -> Option<()> {
        const FMOV_TO_DOUBLE: u32 = 0x9e67_0000;
        const ABS: u32 = 0x4ee0_b800;
        const SCVTF_FIXED: u32 = 0x5f00_e400;
        const DOUBLEWORDS: u32 = 3 << 22;
        // A double has 11 bits less than the integer. They only matter as a whole for
        // the rounding of a large number: the lowest bit of the others stands for them.
        const LOW_BITS: u64 = 0x7ff;
        const LARGE: u64 = 1 << 40;
        let [rd, rn] = [RD, RN].map(|low| self.register(low));
        let is_unsigned = self.field(16, 1) != 0;
        let value = self.temporary()?;
        self.emit_general(FMOV_TO_DOUBLE | rn << RN | value, 1 << RN);
        let low = self.constant(splat(64, LOW_BITS))?;
        let sticky = self.binary(CMTST_DOUBLEWORDS, value, low)?;
        let bit = self.constant(splat(64, LOW_BITS + 1))?;
        self.binary_in(super::AND, sticky, sticky, bit);
        self.binary_in(super::BIC, low, value, low);
        self.binary_in(ORR, sticky, sticky, low);
        let magnitude = if is_unsigned {
            self.copy(value)?
        } else {
            self.unary(ABS, value)?
        };
        self.constant_in(low, splat(64, LARGE));
        self.binary_in(CMHI | DOUBLEWORDS, magnitude, magnitude, low);
        self.binary_in(BIT, value, sticky, magnitude);
        let unsigned = u32::from(is_unsigned) * UNSIGNED;
        self.unary_in(
            SCVTF_FIXED | unsigned | (128 - fraction) << 16,
            value,
            value,
        );
        self.unary_in(FCVT_DOUBLE_TO_HALF, rd, value);
        Some(())
    }
}

const CMEQ_ZERO_HALVES: u32 = 0x4e60_9800;
const CMTST_DOUBLEWORDS: u32 = super::CMTST | 3 << 22;

/// The operation of an instruction with three registers.
#[derive(Clone, Copy, PartialEq, Eq)]
struct Operation {
    unsigned: u32,
    high: u32,
    opcode: u32,
}

const FMUL: Operation = Operation {
    unsigned: 1,
    high: 0,
    opcode: 0b011,
};
const FMULX: Operation = Operation {
    unsigned: 0,
    high: 0,
    opcode: 0b011,
};

const FSUB: Operation = Operation {
    unsigned: 0,
    high: 1,
    opcode: 0b010,
};
/// The scalar form in single precision, which is no Advanced SIMD instruction.
const FSUB_SINGLE: u32 = 0x1e20_3800;

#[derive(Clone, Copy, PartialEq, Eq)]
enum Kind {
    Arithmetic,
    /// `FABD`.
    Distance,
    /// `FMAXNM` and `FMINNM`.
    Number,
    Comparison,
    /// An operation on neighbors, which can prefer numbers to quiet NaNs.
    Pairs(bool),
    /// `FRECPS` and `FRSQRTS`.
    Step,
    Fused {
        subtracts: bool,
    },
}

impl Operation {
    fn kind(self, is_scalar: bool) -> Option<Kind> {
        Some(match (self.unsigned, self.high, self.opcode) {
            (0, _, 0b000) => Kind::Number,
            (0, high, 0b001) => Kind::Fused {
                subtracts: high != 0,
            },
            (0, _, 0b111) => Kind::Step,
            (0, 0, 0b100) | (1, _, 0b100 | 0b101) => Kind::Comparison,
            (1, 0, 0b010) if !is_scalar => Kind::Pairs(false),
            (1, _, 0b110) => Kind::Pairs(false),
            (1, _, 0b000) => Kind::Pairs(true),
            (1, 1, 0b010) => Kind::Distance,
            (0, _, 0b010 | 0b110) | (0 | 1, 0, 0b011) | (1, 0, 0b111) => Kind::Arithmetic,
            _ => return None,
        })
    }

    /// The instruction for four singles, or for one.
    fn single(self, shape: Shape) -> u32 {
        // FMUL has no scalar form with the same encoding.
        if self == FMUL && shape == Shape::Scalar {
            const FMUL_SINGLE: u32 = 0x1e20_0800;
            return FMUL_SINGLE;
        }
        let base = if shape == Shape::Scalar {
            0x5e40_0400
        } else {
            0x0e40_0400
        };
        let word = base | self.unsigned << 29 | self.high << 23 | self.opcode << 11;
        three_singles(word, shape)
    }
}

/// The instruction that computes for elements of two vectors what `operation` computes
/// for neighbors.
fn pair_operation(operation: Operation) -> u32 {
    let operation = Operation {
        unsigned: 0,
        ..operation
    };
    operation.single(Shape::All)
}

/// `VFPExpandImm` for halves.
fn expanded_half(immediate: u32) -> u64 {
    let sign = immediate >> 7;
    let exponent = if immediate >> 6 & 1 != 0 {
        0b01100
    } else {
        0b10000
    } | immediate >> 4 & 3;
    u64::from(sign << 15 | exponent << 10 | (immediate & 15) << 6)
}
