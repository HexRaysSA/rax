//! Lane-wise integer arithmetic and comparisons.

use crate::ir::ops::{OpKind, SmirOp};
use crate::ir::types::{VLaneOp, VReg, VecCmpCond, VecElementType, VecUnaryOp, VecWidth};

use super::super::encoding::{
    ABS, ADD, ADDP, BIC, CLZ, CMEQ, CMEQ_ZERO, CMGE, CMGT, CMHI, CMHS, CNT, MUL, NEG, ORN, REV32,
    REV64, RSHRN, SADDLP, SDOT, SHL, SHRN, SMAX, SMIN, SMULL, SQADD, SQSUB, SQXTN, SRHADD, SSHLL,
    SSHR, SUB, UABD, UABDL, UADDLP, UDOT, UHADD, UMAX, UMIN, UMINV, UMULL, UPPER, UQADD, UQSUB,
    URHADD, USDOT, USHLL, USHR, UZP1, UZP2, XTN, ZIP1, ZIP2,
};
use super::super::graph::{ANY_PIECE, Bit, Bits, Byte, Graph, Id, Inline, NoInline};
use super::{Builder, is_legacy, lane_bits};

/// Operands of a dot product.
#[derive(Clone, Copy)]
struct DotProduct {
    /// Bytes of a source lane, 1 or 2.
    source: u32,
    /// Bytes of an accumulator lane, 2 or 4.
    target: u32,
    signed1: bool,
    signed2: bool,
    saturate: bool,
}

impl Builder {
    pub(super) fn integer_op(&mut self, op: &SmirOp) -> Inline<bool> {
        match &op.kind {
            OpKind::VAdd {
                dst,
                src1,
                src2,
                elem,
                lanes,
            } if !elem.is_float() => {
                self.lane_word(op, (*dst, *src1, *src2), *elem, *lanes, ADD)?;
            }
            OpKind::VSub {
                dst,
                src1,
                src2,
                elem,
                lanes,
            } if !elem.is_float() => {
                self.lane_word(op, (*dst, *src1, *src2), *elem, *lanes, SUB)?;
            }
            OpKind::VAddSubSat {
                dst,
                src1,
                src2,
                elem,
                lanes,
                subtract,
                signed,
            } => {
                let word = match (subtract, signed) {
                    (false, false) => UQADD,
                    (false, true) => SQADD,
                    (true, false) => UQSUB,
                    (true, true) => SQSUB,
                };
                self.lane_word(op, (*dst, *src1, *src2), *elem, *lanes, word)?;
            }
            OpKind::VMul {
                dst,
                src1,
                src2,
                elem,
                lanes,
            } if !elem.is_float() => {
                let lane = elem.bytes();
                let bytes = u32::from(*lanes) * lane;
                self.map2(op, (*dst, *src1, *src2), bytes, |graph, left, right| {
                    graph.multiply_lanes(lane, left, right)
                })?;
            }
            OpKind::VLane {
                dst,
                src1,
                src2,
                elem,
                lanes,
                op: kind,
                signed,
                set_ovf: false,
            } => {
                let lane = elem.bytes();
                let bytes = u32::from(*lanes) * lane;
                let (kind, signed) = (*kind, *signed);
                if !Graph::has_lane_op(kind, lane) {
                    return Err(NoInline);
                }
                self.map2(op, (*dst, *src1, *src2), bytes, |graph, left, right| {
                    graph.lane_op(kind, signed, lane, left, right)
                })?;
            }
            OpKind::VUnary {
                dst,
                src,
                elem,
                lanes,
                op: kind @ (VecUnaryOp::Neg | VecUnaryOp::Abs),
            } => {
                let word = if *kind == VecUnaryOp::Neg { NEG } else { ABS };
                let lane = elem.bytes();
                let legacy = is_legacy(&op.x86_hint) && *kind == VecUnaryOp::Abs;
                let source = self.vector_ids(*src, u32::from(*lanes) * lane)?;
                let ids: Vec<Id> = source
                    .iter()
                    .map(|source| self.graph().v2s(word, lane, *source))
                    .collect();
                self.write_ids(*dst, &ids, u32::from(*lanes) * lane, legacy)?;
            }
            OpKind::VCmp {
                dst,
                src1,
                src2,
                cond,
                elem,
                lanes,
            } if !elem.is_float() => {
                let lane = elem.bytes();
                let bytes = u32::from(*lanes) * lane;
                let cond = *cond;
                self.map2(op, (*dst, *src1, *src2), bytes, |graph, left, right| {
                    graph.compare_lanes(cond, lane, left, right)
                })?;
            }
            OpKind::VHorizontalBin {
                dst,
                src1,
                src2,
                elem,
                lanes,
                block_lanes,
                subtract,
                saturating,
            } => {
                let lane = elem.bytes();
                let word = match (subtract, saturating) {
                    (false, false) => ADDP,
                    (false, true) => SQADD,
                    (true, false) => SUB,
                    (true, true) => SQSUB,
                };
                let bytes = u32::from(*lanes) * lane;
                let is_half = u32::from(*block_lanes) * lane == 8;
                self.horizontal(op, (*dst, *src1, *src2), lane, bytes, is_half, word)?;
            }
            OpKind::VMulShiftSat {
                dst,
                src1,
                src2,
                src_elem: VecElementType::I16,
                lanes,
                signed1,
                signed2,
                shift_left: 0,
                round,
                sat_bits: 0,
                out_shift,
            } if signed1 == signed2 && (1..=16).contains(out_shift) => {
                let bytes = 2 * u32::from(*lanes);
                let multiply = if *signed1 { SMULL } else { UMULL };
                let (round, shift) = (*round, u32::from(*out_shift));
                self.map2(op, (*dst, *src1, *src2), bytes, |graph, left, right| {
                    graph.multiply_high(multiply, round, shift, bytes == 8, left, right)
                })?;
            }
            OpKind::VDotProduct {
                dst,
                acc,
                src1,
                src2,
                mask,
                src_elem,
                acc_elem,
                width,
                src1_unsigned,
                saturate,
                zeroing,
            } => {
                let shape = DotProduct {
                    source: src_elem.bytes(),
                    target: acc_elem.bytes(),
                    signed1: !src1_unsigned,
                    signed2: true,
                    saturate: *saturate,
                };
                let ids = self.dot_product(shape, *acc, *src1, *src2, *width)?;
                let legacy = is_legacy(&op.x86_hint);
                if mask.is_some() && !zeroing && acc != dst {
                    return Err(NoInline);
                }
                self.write_masked(*dst, &ids, *acc_elem, *width, *mask, *zeroing, legacy)?;
            }
            OpKind::VDotProductExt {
                dst,
                acc,
                src1,
                src2,
                mask,
                src_elem,
                acc_elem,
                width,
                src1_signed,
                src2_signed,
                saturate,
                zeroing,
            } => {
                let shape = DotProduct {
                    source: src_elem.bytes(),
                    target: acc_elem.bytes(),
                    signed1: *src1_signed,
                    signed2: *src2_signed,
                    saturate: *saturate,
                };
                let ids = self.dot_product(shape, *acc, *src1, *src2, *width)?;
                self.write_masked(*dst, &ids, *acc_elem, *width, *mask, *zeroing, false)?;
            }
            OpKind::VMultiplyAdd52 {
                dst,
                acc,
                src1,
                src2,
                mask,
                width,
                high,
                zeroing,
            } => {
                if mask.is_some() && !zeroing && acc != dst {
                    return Err(NoInline);
                }
                let accumulator = self.vector_ids(*acc, width.bytes())?;
                let left = self.vector_ids(*src1, width.bytes())?;
                let right = self.vector_ids(*src2, width.bytes())?;
                let ids: Vec<Id> = (0..accumulator.len())
                    .map(|piece| {
                        let product = self.graph().multiply_52(*high, left[piece], right[piece]);
                        self.graph().sum(8, accumulator[piece], product)
                    })
                    .collect();
                let elem = VecElementType::I64;
                self.write_masked(*dst, &ids, elem, *width, *mask, *zeroing, false)?;
            }
            OpKind::VPopcnt {
                dst,
                src,
                mask,
                elem,
                width,
                zeroing,
            } => {
                let source = self.vector_ids(*src, width.bytes())?;
                let ids: Vec<Id> = source
                    .iter()
                    .map(|source| self.graph().count_bits(elem.bytes(), *source))
                    .collect();
                self.write_masked(*dst, &ids, *elem, *width, *mask, *zeroing, false)?;
            }
            OpKind::VLeadingZeros {
                dst,
                src,
                mask,
                elem,
                width,
                zeroing,
            } if matches!(elem.bytes(), 4 | 8) => {
                let source = self.vector_ids(*src, width.bytes())?;
                let ids: Vec<Id> = source
                    .iter()
                    .map(|source| self.graph().leading_zeros(elem.bytes(), *source))
                    .collect();
                self.write_masked(*dst, &ids, *elem, *width, *mask, *zeroing, false)?;
            }
            OpKind::VMpsadbw {
                dst,
                src1,
                src2,
                mask,
                width,
                imm,
                zeroing,
            } => {
                let left = self.vector_ids(*src1, width.bytes())?;
                let right = self.vector_ids(*src2, width.bytes())?;
                let ids: Vec<Id> = (0..left.len())
                    .map(|block| {
                        let control = u32::from(if block % 2 == 0 { *imm } else { *imm >> 3 });
                        self.graph()
                            .sliding_differences(control, left[block], right[block])
                    })
                    .collect();
                let elem = VecElementType::I16;
                let legacy = is_legacy(&op.x86_hint);
                self.write_masked(*dst, &ids, elem, *width, *mask, *zeroing, legacy)?;
            }
            OpKind::VSadBytes {
                dst,
                src1,
                src2,
                width,
            } => {
                let registers = (*dst, *src1, *src2);
                self.map2(op, registers, width.bytes(), |graph, left, right| {
                    let mut sum = graph.v3s(UABD, 1, left, right);
                    for lane in [1, 2, 4] {
                        sum = graph.v2s(UADDLP, lane, sum);
                    }
                    sum
                })?;
            }
            OpKind::X86Phminposuw { dst, src } => {
                self.map1(op, (*dst, *src), 16, Graph::minimum_with_index)?;
            }
            _ => return Ok(false),
        }
        Ok(true)
    }

    /// Lane operation that is one instruction with a size field.
    fn lane_word(
        &mut self,
        op: &SmirOp,
        registers: (VReg, VReg, VReg),
        elem: VecElementType,
        lanes: u8,
        word: u32,
    ) -> Inline<()> {
        let lane = elem.bytes();
        let bytes = u32::from(lanes) * lane;
        self.map2(op, registers, bytes, |graph, left, right| {
            graph.v3s(word, lane, left, right)
        })
    }

    /// Combine adjacent lanes of the first source into the low half of each
    /// block and those of the second into the high half.
    fn horizontal(
        &mut self,
        op: &SmirOp,
        (dst, src1, src2): (VReg, VReg, VReg),
        lane: u32,
        bytes: u32,
        is_half: bool,
        word: u32,
    ) -> Inline<()> {
        let mut left = self.vector_ids(src1, bytes)?;
        let mut right = self.vector_ids(src2, bytes)?;
        if is_half {
            let mut both = self.graph().piece(left[0]);
            let upper = self.graph().piece(right[0]);
            both[8..].copy_from_slice(&upper[..8]);
            let both = self.graph().register(&both)?;
            (left, right) = (vec![both], vec![both]);
        }
        let ids: Vec<Id> = left
            .iter()
            .zip(&right)
            .map(|(left, right)| {
                let graph = self.graph();
                if word == ADDP {
                    return graph.v3s(ADDP, lane, *left, *right);
                }
                let even = graph.v3s(UZP1, lane, *left, *right);
                let odd = graph.v3s(UZP2, lane, *left, *right);
                graph.v3s(word, lane, even, odd)
            })
            .collect();
        self.write_ids(dst, &ids, bytes, is_legacy(&op.x86_hint))
    }

    /// Multiply two scalars that are extended 32-bit lanes of vectors with a
    /// vector instruction. Returns the 64-bit product.
    pub(super) fn multiply_vector_lanes(
        &mut self,
        left: &Bits,
        right: &Bits,
    ) -> Inline<Option<Bits>> {
        let (Some(left), Some(right)) = (self.extended_word(left), self.extended_word(right))
        else {
            return Ok(None);
        };
        if left.signed != right.signed || left.lane % 2 != 0 || right.lane % 2 != 0 {
            return Ok(None);
        }
        let pair = |id: Id, lanes: [u8; 2]| {
            let mut piece = ANY_PIECE;
            for (index, byte) in piece[..8].iter_mut().enumerate() {
                *byte = Byte::Of(id, 4 * lanes[index / 4] + (index % 4) as u8);
            }
            piece
        };
        let second = if left.lane == right.lane {
            [0, 2]
        } else {
            [right.lane; 2]
        };
        let first = self.graph().register(&pair(left.id, [0, 2]))?;
        let second = self.graph().register(&pair(right.id, second))?;
        let word = if left.signed { SMULL } else { UMULL };
        let product = self.graph().v3s(word, 4, first, second);
        let piece = self.graph().piece(product);
        Ok(Some(lane_bits(&piece, 4 * usize::from(left.lane), 8)))
    }

    /// The vector lane that `bits` extends from 32 to 64 bits.
    fn extended_word(&mut self, bits: &Bits) -> Option<ExtendedWord> {
        let Bit::Of(id, first) = bits[0] else {
            return None;
        };
        let is_lane = first % 32 == 0
            && self.graph().is_vector(id)
            && (0u8..32).all(|bit| bits[usize::from(bit)] == Bit::Of(id, first + bit));
        let signed = bits[32..].iter().all(|bit| *bit == bits[31]);
        let unsigned = bits[32..].iter().all(|bit| *bit == Bit::Const(false));
        (is_lane && (signed || unsigned)).then_some(ExtendedWord {
            id,
            lane: first / 32,
            signed,
        })
    }

    fn dot_product(
        &mut self,
        shape: DotProduct,
        acc: VReg,
        src1: VReg,
        src2: VReg,
        width: VecWidth,
    ) -> Inline<Vec<Id>> {
        let left = self.vector_ids(src1, width.bytes())?;
        let right = self.vector_ids(src2, width.bytes())?;
        let (dotprod, i8mm) = (self.features.dotprod, self.features.i8mm);
        let zero = self.graph().zero();
        let accumulator = if acc == VReg::Imm(0) {
            vec![zero; left.len()]
        } else {
            self.vector_ids(acc, width.bytes())?
        };
        (0..accumulator.len())
            .map(|piece| {
                let graph = self.graph();
                let (acc, left, right) = (accumulator[piece], left[piece], right[piece]);
                let accumulate = |graph: &mut Graph, sum: Id| {
                    if acc == zero {
                        return sum;
                    }
                    let word = match (shape.saturate, shape.signed1 || shape.signed2) {
                        (false, _) => ADD,
                        (true, true) => SQADD,
                        (true, false) => UQADD,
                    };
                    graph.v3s(word, shape.target, acc, sum)
                };
                match (shape.source, shape.target) {
                    (1, 2) if !shape.signed1 && shape.signed2 => {
                        let (even, odd) = graph.mixed_byte_products(left, right);
                        let word = if shape.saturate { SQADD } else { ADD };
                        let sum = graph.v3s(word, 2, even, odd);
                        if acc == zero {
                            Ok(sum)
                        } else {
                            // The exact sum of three terms needs more bits.
                            Err(NoInline)
                        }
                    }
                    (1, 4) => {
                        let (word, left, right, supported) = match (shape.signed1, shape.signed2) {
                            (true, true) => (SDOT, left, right, dotprod),
                            (false, false) => (UDOT, left, right, dotprod),
                            (false, true) => (USDOT, left, right, i8mm),
                            (true, false) => (USDOT, right, left, i8mm),
                        };
                        if supported {
                            let base = if shape.saturate { zero } else { acc };
                            let sum = graph.tied(word, base, &[left, right]);
                            return Ok(if shape.saturate {
                                accumulate(graph, sum)
                            } else {
                                sum
                            });
                        }
                        if word != USDOT {
                            let (multiply, widen) = if word == SDOT {
                                (SMULL, SADDLP)
                            } else {
                                (UMULL, UADDLP)
                            };
                            let low = graph.v3s(multiply, 1, left, right);
                            let high = graph.v3s(multiply | UPPER, 1, left, right);
                            let low = graph.v2s(widen, 2, low);
                            let high = graph.v2s(widen, 2, high);
                            let sum = graph.v3s(ADDP, 4, low, high);
                            return Ok(accumulate(graph, sum));
                        }
                        let (even, odd) = graph.mixed_byte_products(left, right);
                        let even = graph.v2s(SADDLP, 2, even);
                        let odd = graph.v2s(SADDLP, 2, odd);
                        let sum = graph.sum(4, even, odd);
                        Ok(accumulate(graph, sum))
                    }
                    (2, 4) if shape.signed1 && shape.signed2 => {
                        Ok(graph.signed_word_dot_product(shape.saturate, acc, left, right))
                    }
                    (2, 4) if !shape.signed1 && !shape.signed2 => {
                        let low = graph.v3s(UMULL, 2, left, right);
                        let high = graph.v3s(UMULL | UPPER, 2, left, right);
                        if !shape.saturate {
                            let sum = graph.v3s(ADDP, 4, low, high);
                            return Ok(accumulate(graph, sum));
                        }
                        // Every partial sum is at most the exact sum.
                        let even = graph.v3s(UZP1, 4, low, high);
                        let odd = graph.v3s(UZP2, 4, low, high);
                        let sum = accumulate(graph, even);
                        Ok(graph.v3s(UQADD, 4, sum, odd))
                    }
                    (2, 4) => {
                        let (left, right) = if shape.signed1 {
                            (left, right)
                        } else {
                            (right, left)
                        };
                        Ok(graph.mixed_word_dot_product(shape.saturate, acc, left, right))
                    }
                    _ => Err(NoInline),
                }
            })
            .collect()
    }
}

/// A 32-bit vector lane in a 64-bit scalar.
struct ExtendedWord {
    id: Id,
    lane: u8,
    signed: bool,
}

impl Graph {
    fn has_lane_op(kind: VLaneOp, lane: u32) -> bool {
        match kind {
            VLaneOp::ShiftSigned8 | VLaneOp::ShiftSigned8Rnd => false,
            VLaneOp::Avg | VLaneOp::AvgRnd | VLaneOp::AbsDiff => lane < 8,
            _ => true,
        }
    }

    fn lane_op(&mut self, kind: VLaneOp, signed: bool, lane: u32, n: Id, m: Id) -> Id {
        let word = match (kind, signed) {
            (VLaneOp::Add, _) => ADD,
            (VLaneOp::Sub, _) => SUB,
            (VLaneOp::Mul, _) => return self.multiply_lanes(lane, n, m),
            (VLaneOp::And, _) => return self.and(n, m),
            (VLaneOp::Or, _) => return self.orr(n, m),
            (VLaneOp::Xor, _) => return self.eor(n, m),
            (VLaneOp::AndNot, _) => return self.bitwise(BIC, n, m),
            (VLaneOp::OrNot, _) => return self.bitwise(ORN, n, m),
            (VLaneOp::Not, _) => return self.not(n),
            (VLaneOp::Min | VLaneOp::Max, _) if lane == 8 => {
                let greater = self.v3s(if signed { CMGT } else { CMHI }, 8, n, m);
                return if kind == VLaneOp::Max {
                    self.select(greater, n, m)
                } else {
                    self.select(greater, m, n)
                };
            }
            (VLaneOp::Min, true) => SMIN,
            (VLaneOp::Min, false) => UMIN,
            (VLaneOp::Max, true) => SMAX,
            (VLaneOp::Max, false) => UMAX,
            (VLaneOp::AddSat, true) => SQADD,
            (VLaneOp::AddSat, false) => UQADD,
            (VLaneOp::SubSat, true) => SQSUB,
            (VLaneOp::SubSat, false) => UQSUB,
            (VLaneOp::Avg, true) => UHADD & !(1 << 29),
            (VLaneOp::Avg, false) => UHADD,
            (VLaneOp::AvgRnd, true) => SRHADD,
            (VLaneOp::AvgRnd, false) => URHADD,
            (VLaneOp::AbsDiff, true) => UABD & !(1 << 29),
            (VLaneOp::AbsDiff, false) => UABD,
            (VLaneOp::Sign | VLaneOp::ShiftSigned8 | VLaneOp::ShiftSigned8Rnd, _) => {
                // Negate where m is negative and clear where it is zero.
                let negative = self.sign_mask(lane, m);
                let inverted = self.eor(n, negative);
                let value = self.v3s(SUB, lane, inverted, negative);
                let is_zero = self.v2s(CMEQ_ZERO, lane, m);
                return self.bitwise(BIC, value, is_zero);
            }
        };
        self.v3s(word, lane, n, m)
    }

    /// Low halves of the lane products.
    fn multiply_lanes(&mut self, lane: u32, n: Id, m: Id) -> Id {
        if lane < 8 {
            return self.v3s(MUL, lane, n, m);
        }
        // Cross products of the 32-bit halves, then the low product.
        let swapped = self.v2s(REV64, 4, m);
        let cross = self.v3s(MUL, 4, n, swapped);
        let cross = self.v2s(UADDLP, 4, cross);
        let high = self.shl(SHL, 8, cross, 32);
        let n_low = self.v2s(XTN, 4, n);
        let m_low = self.v2s(XTN, 4, m);
        let low = self.v3s(UMULL, 4, n_low, m_low);
        self.sum(8, high, low)
    }

    pub(super) fn compare_lanes(&mut self, cond: VecCmpCond, lane: u32, n: Id, m: Id) -> Id {
        let (word, n, m) = match cond {
            VecCmpCond::False => return self.zero(),
            VecCmpCond::True => return self.ones(),
            VecCmpCond::Ne => {
                let equal = self.compare_lanes(VecCmpCond::Eq, lane, n, m);
                return self.not(equal);
            }
            VecCmpCond::Eq if n == m => return self.ones(),
            VecCmpCond::Eq => (CMEQ, n, m),
            VecCmpCond::Gt => (CMGT, n, m),
            VecCmpCond::Ge => (CMGE, n, m),
            VecCmpCond::Lt => (CMGT, m, n),
            VecCmpCond::Le => (CMGE, m, n),
            VecCmpCond::Gtu => (CMHI, n, m),
            VecCmpCond::Geu => (CMHS, n, m),
            VecCmpCond::Ltu => (CMHI, m, n),
            VecCmpCond::Leu => (CMHS, m, n),
        };
        if cond == VecCmpCond::Eq {
            let zero = self.zero();
            if m == zero {
                return self.v2s(CMEQ_ZERO, lane, n);
            }
        }
        self.v3s(word, lane, n, m)
    }

    /// Bits `shift..shift + 16` of the products of 16-bit lanes.
    fn multiply_high(
        &mut self,
        multiply: u32,
        round: bool,
        shift: u32,
        is_half: bool,
        n: Id,
        m: Id,
    ) -> Id {
        let low = self.v3s(multiply, 2, n, m);
        let narrow = if round { RSHRN } else { SHRN };
        if is_half {
            return self.shr(narrow, 2, low, shift);
        }
        let high = self.v3s(multiply | UPPER, 2, n, m);
        if shift == 16 && !round {
            return self.v3s(UZP2, 2, low, high);
        }
        let result = self.shr(narrow, 2, low, shift);
        let word = narrow | UPPER | ((32 - shift) << 16);
        self.tied(word, result, &[high])
    }

    /// Products of the unsigned bytes of `n` and the signed bytes of `m` in
    /// even and odd positions.
    fn mixed_byte_products(&mut self, n: Id, m: Id) -> (Id, Id) {
        let low_bytes = self.splat(2, 0xff);
        let n_even = self.and(n, low_bytes);
        let n_odd = self.shr(USHR, 2, n, 8);
        let shifted = self.shl(SHL, 2, m, 8);
        let m_even = self.shr(SSHR, 2, shifted, 8);
        let m_odd = self.shr(SSHR, 2, m, 8);
        let even = self.v3s(MUL, 2, n_even, m_even);
        let odd = self.v3s(MUL, 2, n_odd, m_odd);
        (even, odd)
    }

    /// Dot product of signed 16-bit lanes, added to `acc`.
    pub(super) fn signed_word_dot_product(&mut self, saturate: bool, acc: Id, n: Id, m: Id) -> Id {
        let low = self.v3s(SMULL, 2, n, m);
        let high = self.v3s(SMULL | UPPER, 2, n, m);
        let sum = self.v3s(ADDP, 4, low, high);
        if !saturate {
            let has_accumulator = acc != self.zero();
            return if has_accumulator {
                self.sum(4, acc, sum)
            } else {
                sum
            };
        }
        // Only the sum of two products of -0x8000 needs 33 bits. It is
        // 0x8000_0000, so subtract its negative value.
        let limit = self.splat(4, 0x8000_0000);
        let is_limit = self.v3s(CMEQ, 4, sum, limit);
        let added = self.v3s(SQADD, 4, acc, sum);
        let subtracted = self.v3s(SQSUB, 4, acc, sum);
        self.select(is_limit, subtracted, added)
    }

    /// Dot product of signed 16-bit lanes of `n` and unsigned ones of `m`.
    fn mixed_word_dot_product(&mut self, saturate: bool, acc: Id, n: Id, m: Id) -> Id {
        let [low, high] = [0, UPPER].map(|half| {
            let n = self.shl(SSHLL | half, 2, n, 0);
            let m = self.shl(USHLL | half, 2, m, 0);
            self.v3s(MUL, 4, n, m)
        });
        if !saturate {
            let sum = self.v3s(ADDP, 4, low, high);
            return self.sum(4, acc, sum);
        }
        // Add in 64-bit lanes and narrow the exact sum.
        let [low, high] = [(low, 0), (high, UPPER)].map(|(products, half)| {
            let sum = self.v2s(SADDLP, 4, products);
            let acc = self.shl(SSHLL | half, 4, acc, 0);
            self.sum(8, acc, sum)
        });
        self.narrow_pair(SQXTN | (2 << 22), low, high)
    }

    /// Low or high 52 bits of the 104-bit products of 52-bit lanes.
    fn multiply_52(&mut self, high: bool, n: Id, m: Id) -> Id {
        const LOW_52: u32 = 52;
        let mut result = self.zero();
        for lane in 0..2 {
            let n = self.umov(8, n, lane);
            let m = self.umov(8, m, lane);
            let m = self.ubfx(m, 0, LOW_52);
            let product = if high {
                // UMULH of n << 12 and m is bits 103:52 of the product.
                let n = self.ubfiz(n, 12, LOW_52);
                self.x3(0x9bc0_7c00, n, m)
            } else {
                // The upper bits of the operands do not change the low bits.
                let product = self.x3(0x9b00_7c00, n, m);
                self.ubfx(product, 0, LOW_52)
            };
            result = if lane == 0 {
                self.vector(0x9e67_0000, &[product])
            } else {
                self.insert(8, result, lane, product, 0)
            };
        }
        result
    }

    fn count_bits(&mut self, lane: u32, n: Id) -> Id {
        let mut count = self.v2(CNT, n);
        let mut size = 1;
        while size < lane {
            count = self.v2s(UADDLP, size, count);
            size *= 2;
        }
        count
    }

    fn leading_zeros(&mut self, lane: u32, n: Id) -> Id {
        let words = self.v2s(CLZ, 4, n);
        if lane == 4 {
            return words;
        }
        // Add the count of the low half if the high half is zero.
        let high = self.shr(USHR, 8, words, 32);
        let all = self.splat(8, 32);
        let is_zero = self.v3s(CMEQ, 8, high, all);
        let low_half = self.splat(8, 0xffff_ffff);
        let low = self.and(words, low_half);
        let low = self.and(low, is_zero);
        self.sum(8, high, low)
    }

    /// Sums of absolute differences between four bytes of `m` and the byte
    /// windows of `n`, as `MPSADBW` with the immediate `control` does.
    fn sliding_differences(&mut self, control: u32, n: Id, m: Id) -> Id {
        let (first, second) = ((control >> 2 & 1) * 4, (control & 3) * 4);
        let mut sum = None;
        for tap in 0..4 {
            let start = first + tap;
            let window = if start == 0 {
                n
            } else {
                self.extract(n, n, start)
            };
            let byte = self.duplicate(1, m, second + tap);
            sum = Some(match sum {
                None => self.v3(UABDL, window, byte),
                // UABAL is UABDL with an accumulator.
                Some(sum) => self.tied(UABDL & !(1 << 13), sum, &[window, byte]),
            });
        }
        sum.unwrap_or(n)
    }

    /// The smallest 16-bit lane and its lowest index in bits 31:16.
    pub(super) fn minimum_with_index(&mut self, n: Id) -> Id {
        let indexes = self.constant(std::array::from_fn(|byte| {
            if byte % 2 == 0 { byte as u8 / 2 } else { 0 }
        }));
        // The value is more significant than the index.
        let low = self.v3s(ZIP1, 2, indexes, n);
        let high = self.v3s(ZIP2, 2, indexes, n);
        let minimum = self.v3s(UMIN, 4, low, high);
        let minimum = self.v2s(UMINV, 4, minimum);
        self.set_bytes(minimum, 4);
        let swapped = self.v2s(REV32, 2, minimum);
        self.set_bytes(swapped, 4);
        swapped
    }
}
