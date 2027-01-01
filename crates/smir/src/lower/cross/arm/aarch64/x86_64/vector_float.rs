//! Floating-point operations on vector elements.
//!
//! [`super::float`] describes when a host result holds. The callback computes
//! all elements again if one of them needs it.

use crate::ir::ops::OpKind;
use crate::ir::types::{VReg, VecCmpCond, VecElementType, VecReduceOp, VecUnaryOp};
use crate::lower::LowerError;
use crate::lower::regalloc::PhysReg;

use super::Aarch64X86_64Lowerer;
use super::asm::{CMP, CMP_EQ, CMP_LE, CMP_LT, PSHUFD, PUNPCKLQDQ, SQRT, X0, X1, X2};
use super::float::{Extent, FloatBinary, FloatShape};
use super::vector::vector_call;

/// The inline code for an operation on floating-point elements.
#[derive(Clone, Copy, Debug)]
enum Inline {
    Binary(FloatBinary, [VReg; 2]),
    Fused {
        factors: [VReg; 2],
        accumulator: VReg,
        negate: [bool; 2],
    },
    SquareRoot(VReg),
    /// Minimum or maximum of all four elements.
    Reduce(FloatBinary, VReg),
    /// `cond` does not hold for NaNs.
    Compare(VecCmpCond, [VReg; 2]),
}

impl Aarch64X86_64Lowerer {
    /// Destination, shape and inline code of `kind`, or `None` if only the
    /// callback computes it.
    fn inline_vector_float(&self, kind: &OpKind) -> Option<(VReg, FloatShape, Inline)> {
        use FloatBinary as Op;
        let (dst, elem, lanes, inline) = match *kind {
            OpKind::VAdd {
                dst,
                src1,
                src2,
                elem,
                lanes,
            } => (dst, elem, lanes, Inline::Binary(Op::Add, [src1, src2])),
            OpKind::VSub {
                dst,
                src1,
                src2,
                elem,
                lanes,
            } => (dst, elem, lanes, Inline::Binary(Op::Subtract, [src1, src2])),
            OpKind::VMul {
                dst,
                src1,
                src2,
                elem,
                lanes,
            } => (dst, elem, lanes, Inline::Binary(Op::Multiply, [src1, src2])),
            OpKind::VDiv {
                dst,
                src1,
                src2,
                elem,
                lanes,
            } => (dst, elem, lanes, Inline::Binary(Op::Divide, [src1, src2])),
            OpKind::VMin {
                dst,
                src1,
                src2,
                elem,
                lanes,
                ..
            } => (dst, elem, lanes, Inline::Binary(Op::Minimum, [src1, src2])),
            OpKind::VMax {
                dst,
                src1,
                src2,
                elem,
                lanes,
            } => (dst, elem, lanes, Inline::Binary(Op::Maximum, [src1, src2])),
            // The two kinds of minimum and maximum differ only for NaNs.
            OpKind::VFMinMaxNm {
                dst,
                src1,
                src2,
                elem,
                lanes,
                min,
            } => {
                let op = if min { Op::Minimum } else { Op::Maximum };
                (dst, elem, lanes, Inline::Binary(op, [src1, src2]))
            }
            OpKind::VFma {
                dst,
                src1,
                src2,
                acc,
                elem,
                lanes,
                negate_product,
                negate_acc,
            } if self.host.has_fused_operations() => {
                let inline = Inline::Fused {
                    factors: [src1, src2],
                    accumulator: acc,
                    negate: [negate_product, negate_acc],
                };
                (dst, elem, lanes, inline)
            }
            OpKind::VUnary {
                dst,
                src,
                elem,
                lanes,
                op: VecUnaryOp::FSqrt,
            } => (dst, elem, lanes, Inline::SquareRoot(src)),
            OpKind::VReduce {
                dst,
                src,
                elem: elem @ VecElementType::F32,
                lanes: lanes @ 4,
                op,
            } => {
                let op = match op {
                    VecReduceOp::FMax | VecReduceOp::FMaxNm => Op::Maximum,
                    VecReduceOp::FMin | VecReduceOp::FMinNm => Op::Minimum,
                    _ => return None,
                };
                (dst, elem, lanes, Inline::Reduce(op, src))
            }
            OpKind::VCmp {
                dst,
                src1,
                src2,
                cond,
                elem,
                lanes,
            } => {
                let (cond, sources) = match cond {
                    VecCmpCond::Eq | VecCmpCond::Lt | VecCmpCond::Le => (cond, [src1, src2]),
                    VecCmpCond::Gt => (VecCmpCond::Lt, [src2, src1]),
                    VecCmpCond::Ge => (VecCmpCond::Le, [src2, src1]),
                    _ => return None,
                };
                (dst, elem, lanes, Inline::Compare(cond, sources))
            }
            _ => return None,
        };
        let shape = FloatShape::vector(elem, lanes)?;
        Some((dst, shape, inline))
    }

    /// Whether the inline code for `kind` computes with host floating-point
    /// instructions.
    pub(super) fn vector_uses_float_environment(&self, kind: &OpKind) -> bool {
        self.inline_vector_float(kind).is_some()
    }

    pub(super) fn lower_vector_float(
        &mut self,
        guest_pc: u64,
        kind: &OpKind,
    ) -> Result<bool, LowerError> {
        let Some((dst, shape, inline)) = self.inline_vector_float(kind) else {
            return Ok(false);
        };
        let call = vector_call(kind)?;
        let mut slow = self.begin_float();
        let mut extent = shape.extent;
        match inline {
            Inline::Binary(op, sources) => {
                let read = if op == FloatBinary::Divide {
                    // Zeros in the upper half would divide zero by zero.
                    Self::read_float_doubled
                } else {
                    Self::read_float
                };
                let first = read(self, sources[0], shape, X0)?;
                let second = read(self, sources[1], shape, X1)?;
                slow.extend(self.emit_float_binary(op, shape, X2, first, second));
            }
            Inline::Fused {
                factors,
                accumulator,
                negate,
            } => {
                let first = self.read_float(factors[0], shape, X0)?;
                let second = self.read_float(factors[1], shape, X1)?;
                let old = self.read_float(accumulator, shape, X2)?;
                self.copy_vector(X2, old);
                slow.extend(self.emit_float_fused(shape, X2, first, second, negate));
            }
            Inline::SquareRoot(src) => {
                let source = self.read_float(src, shape, X0)?;
                // The packed form has no second source, not even in VEX encoding.
                self.sse(SQRT.with_prefix(shape.prefix()), X2, source);
                slow.extend(self.emit_result_checks(shape, X2, false));
            }
            Inline::Reduce(op, src) => {
                let source = self.read_vector(src, X0)?;
                slow.extend(self.emit_float_reduction(op, source));
                extent = Extent::Scalar;
            }
            Inline::Compare(cond, sources) => {
                let first = self.read_float(sources[0], shape, X0)?;
                let second = self.read_float(sources[1], shape, X1)?;
                let predicate = match cond {
                    VecCmpCond::Eq => CMP_EQ,
                    VecCmpCond::Lt => CMP_LT,
                    _ => CMP_LE,
                };
                if predicate != CMP_EQ {
                    // The host signals for quiet NaNs in ordered comparisons.
                    slow.extend(self.emit_unordered_check(shape, first, second));
                } else {
                    self.emit_hidden_subnormal_check(shape, first, second, &mut slow);
                }
                let compare = CMP.with_prefix(shape.prefix());
                self.vector_op_imm(compare, X2, first, second, predicate);
            }
        }
        let result = FloatShape { extent, ..shape };
        self.end_float(&mut slow);
        self.write_extent(dst, X2, result.bytes())?;
        self.emit_float_cold_path(slow, move |s| s.emit_vector_helper(guest_pc, &call));
        Ok(true)
    }

    /// Set the lowest word of `X2` to the minimum or maximum of the four singles in
    /// `source`. Changes `X0` and `X1`. Returns the jumps that need the callback.
    pub(super) fn emit_float_reduction(&mut self, op: FloatBinary, source: PhysReg) -> Vec<usize> {
        let shape = FloatShape {
            double: false,
            extent: Extent::Full,
        };
        // Elements 0 and 1, elements 2 and 3, then both results.
        self.sse_imm(PSHUFD, X1, source, 0b1111_0101);
        let mut slow = self.emit_float_binary(op, shape, X2, source, X1);
        self.sse_imm(PSHUFD, X0, X2, 0b0000_0000);
        self.sse_imm(PSHUFD, X1, X2, 0b1010_1010);
        slow.extend(self.emit_float_binary(op, shape, X2, X0, X1));
        slow
    }

    /// [`Self::read_float`], but with a copy of the low 8 bytes in the upper half.
    pub(super) fn read_float_doubled(
        &mut self,
        vreg: VReg,
        shape: FloatShape,
        scratch: PhysReg,
    ) -> Result<PhysReg, LowerError> {
        let source = self.read_vector(vreg, scratch)?;
        if shape.extent != Extent::Low {
            return Ok(source);
        }
        self.vector_op(PUNPCKLQDQ, scratch, source, source);
        Ok(scratch)
    }
}
