//! 3DNow! instructions on pairs of single-precision numbers in MMX registers.
//!
//! They round to nearest, use zero for denormal numbers and ignore MXCSR. An
//! operand with the highest exponent is not supported by the architecture, and a
//! result with this exponent becomes the largest number. The helper handles both.

use crate::ir::ops::{OpKind, SmirOp, X86ThreeDNowKind};
use crate::ir::types::VReg;

use super::super::encoding::{
    BIC, CMEQ_ZERO, FADD, FCMEQ, FCMGE, FCMGT, FCVTZS, FDIV, FMAX, FMIN, FMUL, FSQRT, FSUB, RSHRN,
    SCVTF, SHL, SMAX, SMIN, SMULL, SSHR, UPPER, UZP1, UZP2,
};
use super::super::graph::{FpEnv, Graph, Id, Inline};
use super::Builder;
use super::fp::FpShape;
use super::special::Format;

/// Bytes of an operand and of a lane.
const OPERAND: u32 = 8;
const LANE: u32 = 4;
/// Single-precision constants.
const HALF: u64 = 0x3f00_0000;
const TWO: u64 = 0x4000_0000;
const THREE: u64 = 0x4040_0000;

const ENVIRONMENT: FpEnv = FpEnv {
    rounding: Some(0),
    quiet: true,
    denormals: true,
};

impl Builder {
    pub(super) fn three_d_now_op(&mut self, op: &SmirOp) -> Inline<bool> {
        let OpKind::X86ThreeDNow {
            dst,
            src1,
            src2,
            kind,
        } = &op.kind
        else {
            return Ok(false);
        };
        let first = self.vector_ids(*src1, OPERAND)?[0];
        let second = self.vector_ids(*src2, OPERAND)?[0];
        let result = self.three_d_now_result(*kind, first, second);
        self.write_ids(*dst, &[result], OPERAND, false)?;
        Ok(true)
    }

    fn three_d_now_result(&mut self, kind: X86ThreeDNowKind, first: Id, second: Id) -> Id {
        use X86ThreeDNowKind::*;

        let pair = FpShape::new(LANE, 2, ENVIRONMENT);
        match kind {
            Pi2Fw => {
                let graph = self.graph();
                let words = graph.shl(SHL, LANE, second, 16);
                let words = graph.shr(SSHR, LANE, words, 16);
                graph.fp_op(pair, SCVTF, &[words])
            }
            Pi2Fd => self.graph().fp_op(pair, SCVTF, &[second]),
            Pf2Iw | Pf2Id => {
                self.check_exponents(pair, &[second], true);
                let graph = self.graph();
                let integers = graph.fp_op(pair, FCVTZS, &[second]);
                if kind == Pf2Id {
                    return integers;
                }
                let highest = graph.splat(LANE, i16::MAX as u64);
                let lowest = graph.splat(LANE, u64::from(i16::MIN as u32));
                let integers = graph.v3s(SMIN, LANE, integers, highest);
                graph.v3s(SMAX, LANE, integers, lowest)
            }
            PmulHrw => {
                let graph = self.graph();
                let products = graph.v3s(SMULL, 2, first, second);
                graph.shr(RSHRN, 2, products, 16)
            }
            PfRcp | PfRsqrt => {
                // Only the low lane has an influence on the result.
                let single = FpShape::new(LANE, 1, ENVIRONMENT);
                self.check_exponents(single, &[second], false);
                let graph = self.graph();
                let sign = graph.splat(LANE, 0x8000_0000);
                let sign = graph.and(second, sign);
                let magnitude = graph.bitwise(BIC, second, sign);
                let divisor = if kind == PfRsqrt {
                    graph.fp_op(single, FSQRT, &[magnitude])
                } else {
                    magnitude
                };
                let one = graph.fp_one(LANE);
                let quotient = graph.fp_op(single, FDIV, &[one, divisor]);
                let quotient = graph.without_denormals(quotient);
                let result = graph.orr(quotient, sign);
                graph.duplicate(LANE, result, 0)
            }
            PfRcpIt1 | PfRcpIt2 | PfRsqIt1 => {
                // The product with a zero is the result of all three.
                self.check_exponents(pair, &[first, second], false);
                let graph = self.graph();
                let product = graph.fp_op(pair, FMUL, &[first, second]);
                let result = match kind {
                    PfRcpIt1 => {
                        let two = graph.splat(LANE, TWO);
                        graph.fp_op(pair, FSUB, &[two, product])
                    }
                    PfRsqIt1 => {
                        let three = graph.splat(LANE, THREE);
                        let half = graph.splat(LANE, HALF);
                        let difference = graph.fp_op(pair, FSUB, &[three, product]);
                        graph.fp_op(pair, FMUL, &[difference, half])
                    }
                    _ => product,
                };
                self.finish_three_d_now(pair, result)
            }
            PfAcc | PfNAcc | PfPNAcc => {
                let operands = self.three_d_now_operands(pair, first, second);
                let graph = self.graph();
                // The 64-bit forms of the two instructions.
                let [low, high] = [UZP1, UZP2]
                    .map(|word| graph.v3s(word & !UPPER, LANE, operands[0], operands[1]));
                let result = match kind {
                    PfAcc => graph.fp_op(pair, FADD, &[low, high]),
                    PfNAcc => graph.fp_op(pair, FSUB, &[low, high]),
                    _ => {
                        let high = graph.negate_even_lanes(LANE, high, true);
                        graph.fp_op(pair, FADD, &[low, high])
                    }
                };
                self.finish_three_d_now(pair, result)
            }
            PfAdd | PfSub | PfSubR | PfMul => {
                let operands = self.three_d_now_operands(pair, first, second);
                let [first, second] = operands;
                let graph = self.graph();
                let result = match kind {
                    PfAdd => graph.fp_op(pair, FADD, &operands),
                    PfSub => graph.fp_op(pair, FSUB, &operands),
                    PfSubR => graph.fp_op(pair, FSUB, &[second, first]),
                    _ => graph.fp_op(pair, FMUL, &operands),
                };
                self.finish_three_d_now(pair, result)
            }
            PfCmpEq | PfCmpGe | PfCmpGt => {
                let operands = self.three_d_now_operands(pair, first, second);
                let word = match kind {
                    PfCmpEq => FCMEQ,
                    PfCmpGe => FCMGE,
                    _ => FCMGT,
                };
                self.graph().fp_op(pair, word, &operands)
            }
            PfMax | PfMin => {
                let operands = self.three_d_now_operands(pair, first, second);
                let word = if kind == PfMax { FMAX } else { FMIN };
                let graph = self.graph();
                let result = graph.fp_op(pair, word, &operands);
                // A zero as the result is positive.
                let is_zero = graph.fp_zero_lanes(result);
                graph.bitwise(BIC, result, is_zero)
            }
        }
    }

    /// Operands with zeros instead of denormal numbers.
    fn three_d_now_operands(&mut self, shape: FpShape, first: Id, second: Id) -> [Id; 2] {
        self.check_exponents(shape, &[first, second], true);
        [first, second].map(|operand| self.graph().without_denormals(operand))
    }

    fn finish_three_d_now(&mut self, shape: FpShape, result: Id) -> Id {
        self.check_exponents(shape, &[result], true);
        self.graph().without_denormals(result)
    }

    /// Use the helper if a lane has the highest exponent or, unless
    /// `allow_small`, is a zero or a denormal number.
    fn check_exponents(&mut self, shape: FpShape, values: &[Id], allow_small: bool) {
        let format = Format::new(LANE);
        let lowest = if allow_small {
            0
        } else {
            format.smallest_normal()
        };
        for value in values {
            let graph = self.graph();
            let outside = graph.is_outside(format, *value, lowest, None, false);
            let any = graph.any_lane(shape, outside);
            self.helper_if_nonzero(any);
        }
    }
}

impl Graph {
    fn fp_zero_lanes(&mut self, value: Id) -> Id {
        let magnitude = self.shl(SHL, LANE, value, 1);
        self.v2s(CMEQ_ZERO, LANE, magnitude)
    }
}
