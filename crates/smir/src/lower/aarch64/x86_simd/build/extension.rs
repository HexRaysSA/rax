//! Instructions of smaller AVX-512 extensions: complex and minimum operations of
//! FP16, conversions between BF16, half and single precision, and the bit
//! operations of VBMI, BITALG and CD.

use crate::ir::ops::{OpKind, SmirOp};
use crate::ir::types::{FpRoundMode, VReg, VecElementType, X86FpBinaryOp};

use super::super::encoding::{
    ADD, BIC, CMEQ, CMEQ_ZERO, CMTST, FCMGT, FCVTL_HALF, FMLA, FMUL, NEG, REV32, SHL, SUB, TRN1,
    TRN2, USHL, USHR, UZP1, UZP2, vector_fp,
};
use super::super::graph::{Byte, FpEnv, Graph, Id, Inline, NoInline, Piece, X_AND, ZERO_BITS};
use super::Builder;
use super::fp::{Destination, FpShape};

/// Conversions that never report an exception.
const QUIET: FpEnv = FpEnv {
    rounding: None,
    quiet: true,
    denormals: false,
};

/// `VDPBF16PS` ignores MXCSR. It rounds to nearest and flushes denormal numbers,
/// but only after a result has been rounded.
const DOT_PRODUCT: FpEnv = FpEnv {
    rounding: Some(0),
    quiet: true,
    denormals: true,
};

impl Builder {
    pub(super) fn extension_op(&mut self, op: &SmirOp) -> Inline<bool> {
        match &op.kind {
            OpKind::X86FP16Complex {
                dst,
                src1,
                src2,
                mask,
                width,
                pairs,
                scalar,
                mask_zeroing,
                accumulate,
                conjugate,
                round,
            } => {
                let env = self.fp_env(*round, *round != FpRoundMode::Dynamic)?;
                let to = Destination {
                    dst: *dst,
                    merge: scalar.then_some(*src1),
                    lane: 4,
                    lanes: u32::from(*pairs),
                    bytes: width.bytes(),
                    zero_upper: true,
                    mask: *mask,
                    zeroing: *mask_zeroing,
                };
                let left = self.complex_operand(*src1, &to, env)?;
                let right = self.complex_operand(*src2, &to, env)?;
                let addend = if *accumulate {
                    Some(self.complex_operand(*dst, &to, env)?)
                } else {
                    None
                };
                let results = self.complex_product(env, *conjugate, &left, &right, addend)?;
                let results = self.graph().pieces(&results);
                self.write_destination(&to, &results)?;
            }
            OpKind::X86Convert16ToFp32 {
                dst,
                src,
                width,
                fp16,
                odd,
                broadcast,
            } => {
                let mut source = if *broadcast {
                    let scalar = self.read_scalar(*src)?;
                    let lane = self.lane_bytes(&scalar, 2)?;
                    let piece: Piece = std::array::from_fn(|byte| lane[byte % 2]);
                    vec![self.graph().register(&piece)?; super::pieces(width.bytes())]
                } else {
                    self.vector_ids(*src, width.bytes())?
                };
                for lane in &mut source {
                    let graph = self.graph();
                    *lane = if *fp16 {
                        let gather = if *odd { UZP2 } else { UZP1 };
                        let half = graph.v3s(gather, 2, *lane, *lane);
                        graph.fp(FCVTL_HALF, QUIET, &[half], 16)
                    } else if *odd {
                        let low = graph.splat(4, 0xffff);
                        graph.v3(BIC, *lane, low)
                    } else {
                        graph.shl(SHL, 4, *lane, 16)
                    };
                }
                self.write_ids(*dst, &source, width.bytes(), false)?;
            }
            OpKind::VCvtFP32ToBF16 {
                dst,
                src1,
                src2,
                mask,
                width,
                zeroing,
            } => {
                let mut source = match src2 {
                    Some(src2) => self.vector_ids(*src2, width.bytes())?,
                    None => Vec::new(),
                };
                source.extend(self.vector_ids(*src1, width.bytes())?);
                let rounded: Vec<Id> = source
                    .iter()
                    .map(|source| self.graph().round_to_bfloat(*source))
                    .collect();
                let results: Vec<Id> = rounded
                    .chunks(2)
                    .map(|pair| {
                        let high = pair.get(1).copied().unwrap_or(pair[0]);
                        self.graph().v3s(UZP2, 2, pair[0], high)
                    })
                    .collect();
                let results = self.graph().pieces(&results);
                let lanes = width.bytes() / if src2.is_some() { 2 } else { 4 };
                self.write_destination(
                    &Destination {
                        dst: *dst,
                        merge: None,
                        lane: 2,
                        lanes,
                        bytes: width.bytes(),
                        zero_upper: true,
                        mask: *mask,
                        zeroing: *zeroing,
                    },
                    &results,
                )?;
            }
            OpKind::X86MultiShiftQB {
                dst,
                control,
                source,
                mask,
                width,
                zeroing,
            } => {
                let controls = self.vector_ids(*control, width.bytes())?;
                let source = self.vector_ids(*source, width.bytes())?;
                let results: Vec<Id> = controls
                    .iter()
                    .zip(&source)
                    .map(|(control, source)| self.graph().multishift(*control, *source))
                    .collect();
                let results = self.graph().pieces(&results);
                self.write_destination(
                    &Destination {
                        dst: *dst,
                        merge: None,
                        lane: 1,
                        lanes: width.bytes(),
                        bytes: width.bytes(),
                        zero_upper: true,
                        mask: *mask,
                        zeroing: *zeroing,
                    },
                    &results,
                )?;
            }
            OpKind::VShuffleBitQM {
                dst,
                src,
                indices,
                mask,
                width,
            } => {
                let source = self.vector_ids(*src, width.bytes())?;
                let indices = self.vector_ids(*indices, width.bytes())?;
                let mut value = ZERO_BITS;
                for (piece, (source, index)) in source.iter().zip(&indices).enumerate() {
                    let selected = self.graph().test_indexed_bits(*source, *index);
                    let selected = self.graph().piece(selected);
                    for (lane, byte) in selected.into_iter().enumerate() {
                        value[16 * piece + lane] = Graph::bit_of_byte(byte, 7);
                    }
                }
                let count = width.bytes() as usize;
                if let Some(mask) = mask {
                    let mask = self.read_scalar(*mask)?;
                    value = self.combine(&value, &mask, count, X_AND)?;
                }
                self.write_mask(*dst, &value, count)?;
            }
            OpKind::VConflict {
                dst,
                src,
                mask,
                elem,
                width,
                zeroing,
            } => {
                let lane = elem.bytes();
                let source = self.vector_ids(*src, width.bytes())?;
                let results: Vec<Id> = (0..source.len())
                    .map(|piece| self.graph().conflicts(lane, &source, piece))
                    .collect();
                let results = self.graph().pieces(&results);
                self.write_destination(
                    &Destination {
                        dst: *dst,
                        merge: None,
                        lane,
                        lanes: width.bytes() / lane,
                        bytes: width.bytes(),
                        zero_upper: true,
                        mask: *mask,
                        zeroing: *zeroing,
                    },
                    &results,
                )?;
            }
            OpKind::VDotProductBF16 {
                dst,
                acc,
                src1,
                src2,
                mask,
                width,
                zeroing,
            } => {
                if acc != dst {
                    return Err(NoInline);
                }
                let results = self.half_dot_product(*acc, *src1, *src2, width.bytes())?;
                self.write_masked(
                    *dst,
                    &results,
                    VecElementType::F32,
                    *width,
                    *mask,
                    *zeroing,
                    false,
                )?;
            }
            _ => return Ok(false),
        }
        Ok(true)
    }

    /// Add the products of adjacent BF16 lanes to single-precision lanes.
    fn half_dot_product(
        &mut self,
        acc: VReg,
        src1: VReg,
        src2: VReg,
        bytes: u32,
    ) -> Inline<Vec<Id>> {
        let accumulators = self.vector_ids(acc, bytes)?;
        let left = self.vector_ids(src1, bytes)?;
        let right = self.vector_ids(src2, bytes)?;
        let graph = self.graph();
        let upper = graph.splat(4, 0xffff_0000);
        let (mut results, mut found) = (Vec::new(), Vec::new());
        for ((acc, left), right) in accumulators.iter().zip(&left).zip(&right) {
            // A BF16 number is the upper half of the same number in single
            // precision.
            let odd = [*left, *right].map(|id| graph.and(id, upper));
            let even = [*left, *right].map(|id| graph.shl(SHL, 4, id, 16));
            let mut sum = graph.without_denormals(*acc);
            for factors in [odd, even] {
                let factors = factors.map(|id| graph.without_denormals(id));
                sum = graph.fp_tied(vector_fp(FMLA, 4), DOT_PRODUCT, sum, &factors, 16);
                sum = graph.without_denormals(sum);
            }
            found.push(graph.is_nan(4, sum));
            results.push(sum);
        }
        // The helper selects the NaN operand.
        let shape = FpShape::new(4, bytes / 4, DOT_PRODUCT);
        let any = graph.any_of(shape, &found)?;
        self.helper_if_nonzero(any);
        Ok(results)
    }

    /// Minimum or maximum of half-precision lanes. The helper handles NaNs and
    /// denormal numbers, so the comparison raises no exception.
    pub(super) fn half_min_max(
        &mut self,
        shape: FpShape,
        kind: X86FpBinaryOp,
        lanes: u32,
        (src1, src2): (VReg, VReg),
        mask: Option<VReg>,
    ) -> Inline<Vec<Id>> {
        let mut left = self.vector_ids(src1, 2 * lanes)?;
        let mut right = self.vector_ids(src2, 2 * lanes)?;
        let active = self.active_lanes(mask, 2, lanes)?;
        for operand in [&mut left, &mut right] {
            for (id, active) in operand.iter_mut().zip(&active) {
                if let Some(active) = active {
                    *id = self.graph().and(*id, *active);
                }
            }
        }
        let mut found = Vec::new();
        for id in left.iter().chain(&right) {
            found.push(self.graph().is_nan(2, *id));
            if !shape.env.quiet {
                found.push(self.graph().is_tiny(2, *id, false));
            }
        }
        let any = self.graph().any_of(shape, &found)?;
        self.helper_if_nonzero(any);
        Ok(left
            .iter()
            .zip(&right)
            .map(|(left, right)| {
                let (greater, smaller) = if kind == X86FpBinaryOp::Max {
                    (*left, *right)
                } else {
                    (*right, *left)
                };
                let wins = self.graph().fp_op(shape, FCMGT, &[greater, smaller]);
                self.graph().select(wins, *left, *right)
            })
            .collect())
    }

    /// A vector of complex numbers. Lanes that must not raise an exception are
    /// zero.
    fn complex_operand(&mut self, reg: VReg, to: &Destination, env: FpEnv) -> Inline<Vec<Id>> {
        let mut ids = self.vector_ids(reg, to.lane * to.lanes)?;
        if env.quiet {
            return Ok(ids);
        }
        if to.lanes == 1 {
            let mut piece = self.graph().piece(ids[0]);
            piece[4..].fill(Byte::Const(0));
            ids[0] = self.graph().register(&piece)?;
        }
        let active = self.active_lanes(to.mask, to.lane, to.lanes)?;
        for (id, active) in ids.iter_mut().zip(active) {
            if let Some(active) = active {
                *id = self.graph().and(*id, active);
            }
        }
        Ok(ids)
    }

    /// Multiply complex numbers, with a rounding after the products with the
    /// real part of `right` and after the sums.
    fn complex_product(
        &mut self,
        env: FpEnv,
        conjugate: bool,
        left: &[Id],
        right: &[Id],
        addend: Option<Vec<Id>>,
    ) -> Inline<Vec<Id>> {
        let shape = FpShape::new(2, 8, env);
        self.check_operands(shape, left)?;
        self.check_operands(shape, right)?;
        if let Some(addend) = &addend {
            self.check_operands(shape, addend)?;
        }
        let (mut partial, mut results) = (Vec::new(), Vec::new());
        for (index, (left, right)) in left.iter().zip(right).enumerate() {
            let graph = self.graph();
            let real = graph.v3s(TRN1, 2, *right, *right);
            let imaginary = graph.v3s(TRN2, 2, *right, *right);
            let fused = vector_fp(FMLA, 2);
            let sum = match &addend {
                Some(addend) => graph.fp_tied(fused, env, addend[index], &[*left, real], 16),
                None => graph.fp_op(shape, FMUL, &[*left, real]),
            };
            let swapped = graph.v2s(REV32, 2, *left);
            let rotated = graph.negate_even_lanes(2, swapped, !conjugate);
            let result = graph.fp_tied(fused, env, sum, &[rotated, imaginary], 16);
            partial.push(sum);
            results.push(result);
        }
        // The helper propagates NaNs and reports a denormal intermediate sum.
        let mut found = Vec::new();
        for id in &results {
            found.push(self.graph().is_nan(2, *id));
        }
        if !env.quiet {
            for id in &partial {
                found.push(self.graph().is_tiny(2, *id, false));
            }
        }
        let any = self.graph().any_of(shape, &found)?;
        self.p.result_checks.push(any);
        partial.extend(&results);
        self.check_results(shape, &partial);
        Ok(results)
    }
}

impl Graph {
    /// A scalar that is not zero if any lane of the masks is set.
    fn any_of(&mut self, shape: FpShape, masks: &[Id]) -> Inline<Id> {
        let any = masks
            .iter()
            .copied()
            .reduce(|left, right| self.orr(left, right))
            .ok_or(NoInline)?;
        Ok(self.any_lane(shape, any))
    }

    /// Replace denormal single-precision lanes by zeros with the same sign.
    pub(super) fn without_denormals(&mut self, source: Id) -> Id {
        let exponent = self.splat(4, 0x7f80_0000);
        let exponent = self.and(source, exponent);
        let is_small = self.v2s(CMEQ_ZERO, 4, exponent);
        let magnitude = self.splat(4, 0x7fff_ffff);
        let cleared = self.and(is_small, magnitude);
        self.bitwise(BIC, source, cleared)
    }

    /// Round single-precision lanes to BF16 in their upper halves, with ties to
    /// even. Denormal numbers become zero.
    fn round_to_bfloat(&mut self, source: Id) -> Id {
        let half = self.shr(USHR, 4, source, 16);
        let one = self.splat(4, 1);
        let odd = self.and(half, one);
        let almost_half = self.splat(4, 0x7fff);
        let increment = self.v3s(ADD, 4, odd, almost_half);
        let rounded = self.v3s(ADD, 4, source, increment);
        let quiet = self.splat(4, 0x0040_0000);
        let quieted = self.orr(source, quiet);
        let is_nan = self.is_nan(4, source);
        let rounded = self.select(is_nan, quieted, rounded);
        let magnitude = self.splat(4, 0x7fff_ffff);
        let zero = self.v3(BIC, source, magnitude);
        let is_tiny = self.is_tiny(4, source, false);
        self.select(is_tiny, zero, rounded)
    }

    /// Index of the byte that holds bit `control` of the quadword around each
    /// byte, plus `next` with a wrap at the end of the quadword.
    fn byte_of_quadword(&mut self, control: Id, next: u64) -> Id {
        let mut index = self.shr(USHR, 1, control, 3);
        if next != 0 {
            let next = self.splat(1, next);
            index = self.v3s(ADD, 1, index, next);
        }
        let seven = self.splat(1, 7);
        let index = self.and(index, seven);
        let base = self.constant(std::array::from_fn(|byte| byte as u8 & 8));
        self.orr(index, base)
    }

    /// `VPMULTISHIFTQB`: eight bits of the quadword from bit `control` on.
    fn multishift(&mut self, control: Id, source: Id) -> Id {
        let first = self.byte_of_quadword(control, 0);
        let second = self.byte_of_quadword(control, 1);
        let low = self.table(&[source], first);
        let high = self.table(&[source], second);
        let seven = self.splat(1, 7);
        let amount = self.and(control, seven);
        let right = self.v2s(NEG, 1, amount);
        let eight = self.splat(1, 8);
        let left = self.v3s(SUB, 1, eight, amount);
        let low = self.v3s(USHL, 1, low, right);
        let high = self.v3s(USHL, 1, high, left);
        self.orr(low, high)
    }

    /// Bytes whose bit `index` of the quadword is set.
    fn test_indexed_bits(&mut self, source: Id, index: Id) -> Id {
        let byte = self.byte_of_quadword(index, 0);
        let value = self.table(&[source], byte);
        let seven = self.splat(1, 7);
        let amount = self.and(index, seven);
        let one = self.splat(1, 1);
        let bit = self.v3s(USHL, 1, one, amount);
        let result = self.v3s(CMTST, 1, value, bit);
        self.set_mask_lane(result, 1);
        result
    }

    /// `VPCONFLICTD` or `VPCONFLICTQ` for one piece: bit n of a lane is set if
    /// it equals the preceding lane n.
    fn conflicts(&mut self, lane: u32, source: &[Id], piece: usize) -> Id {
        let per_piece = (16 / lane) as usize;
        let first = piece * per_piece;
        let mut result = None;
        for earlier in 0..first + per_piece - 1 {
            let other = source[earlier / per_piece];
            let copies = self.duplicate(lane, other, (earlier % per_piece) as u32);
            let equal = self.v3s(CMEQ, lane, source[piece], copies);
            let bits = self.constant(std::array::from_fn(|byte| {
                let is_later = first + byte / lane as usize > earlier;
                let bit = 1u64 << earlier;
                if is_later {
                    bit.to_le_bytes()[byte % lane as usize]
                } else {
                    0
                }
            }));
            let bits = self.and(equal, bits);
            result = Some(match result {
                None => bits,
                Some(result) => self.orr(result, bits),
            });
        }
        result.unwrap_or_else(|| self.constant([0; 16]))
    }
}
