//! `VRCP28`, `VRSQRT28` and `VEXP2`.
//!
//! The instructions divide the argument into segments and evaluate a quadratic
//! function with 53 fraction bits in each. The runtime provides the coefficients
//! in the table that [`X86A64ExtState::estimate_table`] points to. All results
//! that this code computes are between 0.5 and 2 before the exponent changes
//! them, so an integer addition combines the significand with the exponent.
//!
//! [`X86A64ExtState::estimate_table`]: crate::abi::aarch64::x86_guest::X86A64ExtState::estimate_table

use crate::abi::aarch64::x86_guest::X86A64ExtState;
use crate::ir::ops::{OpKind, SmirOp};
use crate::ir::types::VReg;

use super::super::encoding::{
    ADD, CMEQ, FCVTNS, FMUL, SHL, SHRN, SMLAL, SSHR, SUB, UMULL, UPPER, USHR, UZP1, UZP2, XTN,
    ZIP1, ZIP2, vector_fp,
};
use super::super::graph::{Graph, Id, Inline, ZERO_BITS};
use super::Builder;
use super::special::{ESTIMATE, Format, Lanes};

/// Bits of the argument that are the position in a segment.
const POSITION_BITS: u32 = 22;
/// Fraction bits of the fixed-point argument of `VEXP2`.
const POWER_FRACTION_BITS: u32 = 24;

#[derive(Clone, Copy, PartialEq, Eq)]
enum Function {
    /// 2^x.
    Power,
    /// 1 / x.
    Reciprocal,
    /// 1 / sqrt(x).
    ReciprocalRoot,
}

impl Function {
    /// Position of the first entry in the table.
    fn first_entry(self) -> usize {
        match self {
            Self::Power => X86A64ExtState::ESTIMATE_POWER_ENTRY,
            Self::Reciprocal => X86A64ExtState::ESTIMATE_RECIPROCAL28_ENTRY,
            Self::ReciprocalRoot => X86A64ExtState::ESTIMATE_ROOT28_ENTRY,
        }
    }

    /// Bits of the argument that select an entry of the table.
    fn index_bits(self) -> usize {
        match self {
            Self::Power => 6,
            Self::Reciprocal => 8,
            Self::ReciprocalRoot => 9,
        }
    }

    /// Number of fraction bits that the significand of the function has below
    /// the 23 bits of a binary32 number. Reciprocals are less than one.
    fn excess_bits(self) -> u32 {
        match self {
            Self::Power => 30,
            Self::Reciprocal | Self::ReciprocalRoot => 29,
        }
    }
}

impl Builder {
    pub(super) fn polynomial_op(&mut self, op: &SmirOp) -> Inline<bool> {
        let (function, dst, merge, src, lanes) = match &op.kind {
            OpKind::X86Exp2 {
                dst,
                src,
                mask,
                elem,
                width,
                lanes,
                mask_zeroing,
                ..
            } => {
                let lanes = Lanes {
                    elem: *elem,
                    count: *lanes,
                    width: *width,
                    mask: *mask,
                    zeroing: *mask_zeroing,
                };
                (Function::Power, *dst, None, *src, lanes)
            }
            OpKind::X86Recip28 {
                dst,
                merge,
                src,
                mask,
                elem,
                width,
                lanes,
                mask_zeroing,
                ..
            } => {
                let lanes = Lanes {
                    elem: *elem,
                    count: *lanes,
                    width: *width,
                    mask: *mask,
                    zeroing: *mask_zeroing,
                };
                (Function::Reciprocal, *dst, *merge, *src, lanes)
            }
            OpKind::X86Rsqrt28 {
                dst,
                merge,
                src,
                mask,
                elem,
                width,
                lanes,
                mask_zeroing,
                ..
            } => {
                let lanes = Lanes {
                    elem: *elem,
                    count: *lanes,
                    width: *width,
                    mask: *mask,
                    zeroing: *mask_zeroing,
                };
                (Function::ReciprocalRoot, *dst, *merge, *src, lanes)
            }
            _ => return Ok(false),
        };
        let format = Format::new(lanes.elem.bytes());
        let source = self.vector_ids(src, lanes.bytes())?;
        self.check_lanes(lanes, |graph, piece| {
            graph.needs_helper(function, format, source[piece])
        })?;
        let per_piece = 16 / format.lane;
        let mut results = Vec::new();
        for (piece, source) in (0u32..).zip(&source) {
            let count = (u32::from(lanes.count) - piece * per_piece).min(per_piece);
            results.push(self.graph().approximate(function, format, *source, count)?);
        }
        let results = self.graph().pieces(&results);
        self.write_destination(&lanes.destination(dst, merge), &results)?;
        Ok(true)
    }
}

impl Graph {
    /// Set the top bit of the lanes with special operands or whose result is
    /// not a normal number.
    fn needs_helper(&mut self, function: Function, format: Format, source: Id) -> Id {
        let normal = format.smallest_normal();
        match function {
            Function::Power => {
                // The largest integer n for which 2^n and 2^-n are normal.
                let limit = if format.lane == 4 {
                    f32::to_bits(126.0).into()
                } else {
                    f64::to_bits(1022.0)
                };
                self.is_outside(format, source, 0, Some(limit + 1), false)
            }
            Function::Reciprocal => {
                let highest = format.power(format.bias as i64 - 1);
                self.is_outside(format, source, normal, Some(highest), false)
            }
            Function::ReciprocalRoot => {
                let outside = self.is_outside(format, source, normal, None, false);
                self.orr(outside, source)
            }
        }
    }

    /// The results for the first `count` lanes of `source`.
    fn approximate(
        &mut self,
        function: Function,
        format: Format,
        source: Id,
        count: u32,
    ) -> Inline<Id> {
        let (lane, fraction_bits) = (format.lane, format.fraction_bits);
        let mut fixed = source;
        // The index and the position below it, in 32-bit lanes.
        let argument = if function == Function::Power {
            let factor = self.splat(lane, format.power(POWER_FRACTION_BITS.into()));
            let scaled = self.fp(vector_fp(FMUL, lane), ESTIMATE, &[source, factor], 16);
            fixed = self.fp(vector_fp(FCVTNS, lane), ESTIMATE, &[scaled], 16);
            let low_words = if lane == 8 {
                self.v2s(XTN, 4, fixed)
            } else {
                fixed
            };
            self.shl(SHL, 4, low_words, 4)
        } else if lane == 8 {
            self.shr(SHRN, 4, source, fraction_bits - 30)
        } else {
            self.shl(SHL, 4, source, 30 - fraction_bits)
        };
        let low = self.quadratic_functions(function, argument, 0, count)?;

        let significand = if lane == 4 {
            let excess_bits = function.excess_bits();
            let low = self.round_to_even(low, excess_bits);
            let high = if count > 2 {
                let high = self.quadratic_functions(function, argument, 2, count)?;
                self.round_to_even(high, excess_bits)
            } else {
                low
            };
            self.v3s(UZP1, 4, low, high)
        } else if function == Function::Power {
            // The result only has the precision of a binary32 number.
            let excess_bits = function.excess_bits();
            let rounded = self.round_to_even(low, excess_bits);
            self.shl(SHL, 8, rounded, excess_bits - 1)
        } else {
            self.replace_exact_results(function, format, source, low)
        };

        // The hidden bit of the significand adds one to these exponents.
        let bias = format.bias;
        if function == Function::Power {
            let exponent = self.shr(SSHR, lane, fixed, POWER_FRACTION_BITS);
            let offset = self.splat(lane, bias - 1);
            let exponent = self.v3s(ADD, lane, exponent, offset);
            let exponent = self.shl(SHL, lane, exponent, fraction_bits);
            return Ok(self.v3s(ADD, lane, exponent, significand));
        }
        let (exponent, largest) = if function == Function::Reciprocal {
            (source, 2 * bias - 2)
        } else {
            let one = self.splat(lane, format.smallest_normal());
            let next = self.v3s(ADD, lane, source, one);
            (self.shr(USHR, lane, next, 1), bias - 2 + bias.div_ceil(2))
        };
        let exponents = self.splat(lane, format.infinity());
        let exponent = self.and(exponent, exponents);
        let largest = self.splat(lane, largest << fraction_bits);
        let exponent = self.v3s(SUB, lane, largest, exponent);
        let magnitude = self.v3s(ADD, lane, exponent, significand);
        if function == Function::ReciprocalRoot {
            return Ok(magnitude);
        }
        let sign = self.splat(lane, format.sign());
        let sign = self.and(source, sign);
        Ok(self.orr(magnitude, sign))
    }

    /// Evaluate the functions for the 32-bit lanes `first` and `first + 1` of
    /// `argument`. The results are 64-bit integers.
    fn quadratic_functions(
        &mut self,
        function: Function,
        argument: Id,
        first: u32,
        count: u32,
    ) -> Inline<Id> {
        let bytes = self.piece(argument);
        let mut entries = [0; 2];
        for (lane, entry) in (first..).zip(&mut entries) {
            let start = 32 * lane.min(count - 1) + POSITION_BITS;
            let mut index = ZERO_BITS;
            for (bit, value) in (start..).zip(&mut index[..function.index_bits()]) {
                *value = Self::bit_of_byte(bytes[bit as usize / 8], (bit % 8) as u8);
            }
            let index = self.scalar(&index)?;
            *entry = self.quadratic_estimate(function.first_entry(), index);
        }
        let [low, high] = entries;
        let constant = self.v3s(ZIP1, 8, low, high);
        let factors = self.v3s(ZIP2, 8, low, high);
        let linear = self.v3s(UZP1, 4, factors, factors);
        let quadratic = self.v3s(UZP2, 4, factors, factors);

        let half = if first == 0 { 0 } else { UPPER };
        let position_mask = self.splat(4, (1 << POSITION_BITS) - 1);
        let position = self.and(argument, position_mask);
        let square = self.v3s(UMULL | half, 4, position, position);
        let square = self.shr(SHRN, 4, square, 24);
        let sum = self.tied_s(SMLAL | half, 4, constant, &[linear, position]);
        Ok(self.tied_s(SMLAL, 4, sum, &[quadratic, square]))
    }

    /// Shift 64-bit lanes to the right and round to the nearest integer, or to
    /// the even one of two.
    fn round_to_even(&mut self, value: Id, bits: u32) -> Id {
        let truncated = self.shr(USHR, 8, value, bits);
        let one = self.splat(8, 1);
        let is_odd = self.and(truncated, one);
        let less_than_half = self.splat(8, (1 << (bits - 1)) - 1);
        let sum = self.v3s(ADD, 8, value, less_than_half);
        let sum = self.v3s(ADD, 8, sum, is_odd);
        self.shr(USHR, 8, sum, bits)
    }

    /// The significands of binary64 results. The function of an exact power of
    /// two, or of four for the square root, is slightly less than one. The
    /// rounding to binary32 corrects that.
    fn replace_exact_results(
        &mut self,
        function: Function,
        format: Format,
        source: Id,
        significand: Id,
    ) -> Id {
        let one = format.smallest_normal();
        let (relevant, exact) = if function == Function::Reciprocal {
            (one - 1, 0)
        } else {
            // The bias is odd.
            (2 * one - 1, one)
        };
        let relevant = self.splat(format.lane, relevant);
        let relevant = self.and(source, relevant);
        let exact = self.splat(format.lane, exact);
        let is_exact = self.v3s(CMEQ, format.lane, relevant, exact);
        let two = self.splat(format.lane, 2 * one);
        self.select(is_exact, two, significand)
    }
}
