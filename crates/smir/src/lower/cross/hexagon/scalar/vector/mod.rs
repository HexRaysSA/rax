//! Inline HVX register operations. Each generated iteration computes a
//! packed 64-bit portion of a value. Scalar guest sources stay invariant.
use super::expression::{Expr, Value};
use super::vectors::{Bins, Shape, Shape::*, Span};
use super::*;
use crate::ir::types::{VLaneOp, VecElementType, VecWidth};
use OpKind as K;
use Value::Chunk;

mod blocks;
mod carry;
mod convert;
mod float;
mod histogram;
mod indexed;
mod lanes;
mod lookup;
mod matrix;
mod narrow;
mod network;
mod permute;
mod predicates;
mod products;
mod reduce;
mod shifts;
mod vmem;
mod widen;
mod windows;

fn lane_bits(elem: VecElementType, lanes: u8) -> Option<u32> {
    let bits = match elem {
        VecElementType::I8 => 8,
        VecElementType::I16 => 16,
        VecElementType::I32 => 32,
        _ => return None,
    };
    (bits * u32::from(lanes) == 1024).then_some(bits)
}

fn mask(bits: u32) -> u64 {
    u64::MAX >> (64 - bits)
}

/// Extract a lane to full precision before any arithmetic or comparison.
fn lane(e: &Expr, input: Value, offset: u32, bits: u32, signed: bool) -> Value {
    if signed {
        let shifted = if offset + bits == 64 {
            input
        } else {
            e.bin(Shl, input, u64::from(64 - offset - bits))
        };
        e.bin(Sar, shifted, u64::from(64 - bits))
    } else {
        let value = if offset == 0 {
            input
        } else {
            e.bin(Shr, input, u64::from(offset))
        };
        e.bin(And, value, mask(bits))
    }
}

/// Pack low bits only, so a wrapping lane cannot carry into its neighbor.
fn pack(e: &Expr, bits: u32, mut value: impl FnMut(u32) -> Option<Value>) -> Option<Value> {
    let mut result = e.bin(And, value(0)?, mask(bits));
    for offset in (bits..64).step_by(bits as usize) {
        let part = e.bin(And, value(offset)?, mask(bits));
        result = e.bin(Or, result, e.bin(Shl, part, u64::from(offset)));
    }
    Some(result)
}

impl<H: Host> Compiler<'_, H> {
    fn bind_vector(&mut self, dst: VReg, span: Span) -> Option<()> {
        if let VReg::Virtual(id) = dst
            && self.defined.get(id.0 as usize).copied().unwrap_or(false)
        {
            return None;
        }
        self.vectors.bind(dst, span)
    }

    fn result_vector(&mut self, dst: VReg, shape: Shape, e: Expr, value: Value) -> Option<()> {
        let result = self.vectors.allocate(shape)?;
        e.emit_chunks(self, &[(result, value)])?;
        self.bind_vector(dst, result)
    }

    fn vector_pair(&mut self, pair: [VReg; 2]) -> Option<[Value; 2]> {
        Some([
            Chunk(self.vectors.read(pair[0], Vector)?),
            Chunk(self.vectors.read(pair[1], Vector)?),
        ])
    }

    fn vector_accumulator(&mut self, dst: VReg, enabled: bool) -> Option<Value> {
        Some(if enabled {
            Chunk(self.vectors.read(dst, Vector)?)
        } else {
            0.into()
        })
    }

    fn result_pair(&mut self, dst: [VReg; 2], e: Expr, values: [Value; 2]) -> Option<()> {
        if dst[0] == dst[1] {
            return None;
        }
        let lo = self.vectors.allocate(Vector)?;
        let hi = self.vectors.allocate(Vector)?;
        e.emit_chunks(self, &[(lo, values[0]), (hi, values[1])])?;
        self.bind_vector(dst[0], lo)?;
        self.bind_vector(dst[1], hi)
    }

    pub(super) fn vector_operation(&mut self, op: &OpKind) -> Option<()> {
        if self.host.vector_machine().is_some() && self.vector_blocks(op).is_some() {
            return Some(());
        }
        match *op {
            K::HvxArithmetic(op) => self.vector_arithmetic(op),
            K::HvxConvert(op) => self.vector_convert(op),
            K::HvxMemory(op) => self.vector_memory(op),
            K::HvxIndexed(op) => self.indexed_memory(op),
            K::VCondMove {
                dst_lo,
                dst_hi,
                src_lo,
                src_hi,
                pred,
                negate,
            } => {
                if !matches!(
                    pred,
                    VReg::Arch(ArchReg::Hexagon(HexagonReg::P(0..=3)))
                        | VReg::Virtual(_)
                        | VReg::Imm(_)
                ) || dst_hi == Some(dst_lo)
                {
                    return None;
                }
                let e = Expr::default();
                let bit = e.bin(And, pred, 1);
                let take = if negate { e.bin(Xor, bit, 1) } else { bit };
                // Resolve both input bindings before publishing either half.
                let mut half = |dst, src| -> Option<_> {
                    let old = Chunk(self.vectors.read(dst, Vector)?);
                    let new = Chunk(self.vectors.read(src, Vector)?);
                    let result = self.vectors.allocate(Vector)?;
                    Some((result, e.select(take, new, old)))
                };
                let low = half(dst_lo, src_lo)?;
                if let Some(hi) = dst_hi {
                    let high = half(hi, src_hi)?;
                    e.emit_chunks(self, &[low, high])?;
                    self.bind_vector(hi, high.0)?;
                } else {
                    e.emit_chunks(self, &[low])?;
                }
                self.bind_vector(dst_lo, low.0)
            }
            K::VMov {
                dst,
                src,
                width: VecWidth::V128,
            } => {
                let input = self.vectors.read(src, Predicate)?;
                self.bind_vector(dst, input)
            }
            K::VBroadcast {
                dst,
                scalar,
                elem,
                lanes,
            } => {
                let bits = lane_bits(elem, lanes)?;
                let e = Expr::default();
                let value = e.bin(Mul, e.bin(And, scalar, mask(bits)), u64::MAX / mask(bits));
                self.result_vector(dst, Vector, e, value)
            }
            K::VLane {
                dst,
                src1,
                src2,
                elem,
                lanes,
                op,
                signed,
                set_ovf: false,
            } => self.vector_binary(dst, src1, src2, elem, lanes, op, signed),
            K::VAdd {
                dst,
                src1,
                src2,
                elem,
                lanes,
            }
            | K::VSub {
                dst,
                src1,
                src2,
                elem,
                lanes,
            }
            | K::VMul {
                dst,
                src1,
                src2,
                elem,
                lanes,
            }
            | K::VMax {
                dst,
                src1,
                src2,
                elem,
                lanes,
            } => {
                let kind = match op {
                    K::VAdd { .. } => VLaneOp::Add,
                    K::VSub { .. } => VLaneOp::Sub,
                    K::VMul { .. } => VLaneOp::Mul,
                    K::VMax { .. } => VLaneOp::Max,
                    _ => return None,
                };
                lane_bits(elem, lanes)?;
                self.vector_binary(dst, src1, src2, elem, lanes, kind, false)
            }
            K::VMin {
                dst,
                src1,
                src2,
                elem,
                lanes,
                signed,
            } => {
                lane_bits(elem, lanes)?;
                self.vector_binary(dst, src1, src2, elem, lanes, VLaneOp::Min, signed)
            }
            K::VNavg {
                dst,
                src1,
                src2,
                elem,
                lanes,
                signed,
            } => {
                let bits = lane_bits(elem, lanes)?;
                let a = Chunk(self.vectors.read(src1, Vector)?);
                let b = Chunk(self.vectors.read(src2, Vector)?);
                let e = Expr::default();
                let value = pack(&e, bits, |offset| {
                    let x = lane(&e, a, offset, bits, signed);
                    let y = lane(&e, b, offset, bits, signed);
                    Some(e.bin(Sar, e.bin(Sub, x, y), 1))
                })?;
                self.result_vector(dst, Vector, e, value)
            }
            K::VLaneUnary {
                dst,
                src,
                elem,
                lanes,
                op,
                signed,
            } => self.vector_unary(dst, src, lane_bits(elem, lanes)?, op, signed),
            K::VWidenAddSub { .. }
            | K::VWidenMul { .. }
            | K::VWidenExt { .. }
            | K::VUnpackOAcc { .. }
            | K::VMulEvenWiden { .. }
            | K::VMpyHsatAcc { .. }
            | K::VMulShiftSat { .. }
            | K::VAddSubMixedSat { .. } => self.widen_operation(op),
            K::VShift { .. } | K::VShiftAcc { .. } | K::VShiftV { .. } | K::VAsrInto { .. } => {
                self.shift_operation(op)
            }
            K::VPack { .. }
            | K::VPackSat { .. }
            | K::VSatDW { .. }
            | K::VNarrowShiftSat { .. }
            | K::VNarrowShiftV { .. } => self.narrow_operation(op),
            K::VMulSubLane { .. }
            | K::VMulSubLaneFrac { .. }
            | K::VMulSubLaneSh { .. }
            | K::VMulWord64Pair { .. }
            | K::VMpaHhSat { .. } => self.word_product(op),
            K::VReduceMul { .. } | K::VPairReduceMul { .. } | K::VPairPairReduceMul { .. } => {
                self.reduce_products(op)
            }
            K::VSlideReduceMul { .. } | K::VRotReduceMulPair { .. } => self.window_products(op),
            K::V6Mpy { .. } => self.matrix_product(op),
            K::VHistReg { .. } => self.vector_histogram(op),
            K::VLut4 { .. } | K::VLut { .. } | K::VLut16 { .. } => self.vector_lookup(op),
            K::VDelta { .. }
            | K::VShuffleDeal { .. }
            | K::VShuffVdd { .. }
            | K::VDealVdd { .. } => self.vector_network(op),
            K::VExtractWord { .. }
            | K::VInsertWordR { .. }
            | K::VRotr { .. }
            | K::VAlign { .. }
            | K::VDealB4W { .. }
            | K::VShuffle2 { .. }
            | K::VShuffleEO { .. }
            | K::VShuffleEOPair { .. }
            | K::VSwap { .. } => self.vector_permutation(op),
            _ => self.predicate_operation(op),
        }
    }
}
