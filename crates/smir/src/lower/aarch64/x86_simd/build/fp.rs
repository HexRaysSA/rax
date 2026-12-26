//! Floating-point arithmetic, comparisons and rounding.
//!
//! With FEAT_AFP the host selects NaNs, treats denormal numbers and detects
//! tiny results like an x86 processor, and FPSR collects the status flags of
//! MXCSR. Without it, inline code only handles instructions with normal
//! operands and normal results. A check of the operands before the operation and
//! a check of the results after it select the helper for all other values.
//!
//! An instruction that suppresses all exceptions computes with an unchanged
//! FPSR. The other instructions must not compute with inactive lanes, so those
//! operands become values that cannot raise an exception.

use crate::ir::ops::{OpKind, SmirOp};
use crate::ir::types::{
    Avx10FP16Op, FpRoundMode, VReg, VecElementType, VecWidth, X86FmaKind, X86FmaOrder,
    X86FpBinaryOp,
};

use super::super::emit::FpFlags;
use super::super::encoding::{
    ADD, BIC, CMHI, FADD, FADDP, FCMEQ, FCMGE, FCMGT, FDIV, FMAX, FMIN, FMLA, FMLS, FMUL, FNEG,
    FRINTI, FRINTM, FRINTN, FRINTP, FRINTX, FRINTZ, FSQRT, FSUB, UMAXV, UPPER, UZP1, UZP2, fp_type,
    scalar_fp, vector_fp,
};
use super::super::graph::{Byte, FpEnv, Graph, Id, Inline, NoInline, Piece, ZERO_BITS, ZERO_PIECE};
use super::{Builder, Flags, OpWidth, constant_bits, pieces};

/// Lanes of a floating-point operation.
#[derive(Clone, Copy)]
pub(super) struct FpShape {
    /// Bytes of a lane.
    pub(super) lane: u32,
    /// The operation has a single lane.
    pub(super) scalar: bool,
    /// The operation has several lanes in the low 64 bits.
    pub(super) half: bool,
    pub(super) env: FpEnv,
}

impl FpShape {
    pub(super) fn new(lane: u32, lanes: u32, env: FpEnv) -> Self {
        Self {
            lane,
            scalar: lanes == 1,
            half: lanes != 1 && lanes * lane <= 8,
            env,
        }
    }

    /// Instruction word for the shape. `word` is the form for four
    /// single-precision lanes.
    fn word(self, word: u32) -> u32 {
        if self.scalar {
            scalar_fp(word, self.lane)
        } else if self.half {
            vector_fp(word, self.lane) & !UPPER
        } else {
            vector_fp(word, self.lane)
        }
    }

    fn result_bytes(self) -> u8 {
        if self.scalar {
            self.lane as u8
        } else if self.half {
            8
        } else {
            16
        }
    }
}

/// Vector register that an instruction writes in part.
#[derive(Clone, Copy)]
pub(super) struct Destination {
    pub(super) dst: VReg,
    /// Origin of the lanes that a scalar instruction does not compute. A packed
    /// instruction clears them.
    pub(super) merge: Option<VReg>,
    /// Bytes and number of the lanes that the instruction computes.
    pub(super) lane: u32,
    pub(super) lanes: u32,
    /// Bytes of the operand.
    pub(super) bytes: u32,
    /// Clear the register above the operand.
    pub(super) zero_upper: bool,
    pub(super) mask: Option<VReg>,
    pub(super) zeroing: bool,
}

/// `FPCR.RMode` of a static rounding mode.
pub(super) fn rounding_bits(mode: FpRoundMode) -> Option<u8> {
    match mode {
        FpRoundMode::RoundNearest => Some(0),
        FpRoundMode::RoundUp => Some(1),
        FpRoundMode::RoundDown => Some(2),
        FpRoundMode::RoundTowardZero => Some(3),
        FpRoundMode::Dynamic | FpRoundMode::RoundNearestTiesAway => None,
    }
}

impl Builder {
    pub(super) fn fp_op(&mut self, op: &SmirOp) -> Inline<bool> {
        match &op.kind {
            OpKind::X86FpBinary {
                dst,
                src1,
                src2,
                mask,
                elem,
                lanes,
                op: kind,
                round,
                suppress_exceptions,
            } => {
                let env = self.fp_env(*round, *suppress_exceptions)?;
                let shape = FpShape::new(elem.bytes(), u32::from(*lanes), env);
                let ids = self.fp_binary(shape, *kind, u32::from(*lanes), *src1, *src2, *mask)?;
                self.write_ids(*dst, &ids, u32::from(*lanes) * elem.bytes(), false)?;
            }
            OpKind::VFP16Arith {
                dst,
                src1,
                src2,
                mask,
                op: kind,
                round,
                lanes,
                zeroing,
                ..
            } => {
                let suppress = *round != FpRoundMode::Dynamic;
                let env = self.fp_env(*round, suppress)?;
                let lanes = u32::from(*lanes);
                let shape = FpShape::new(2, lanes, env);
                let kind = match kind {
                    Avx10FP16Op::Add => X86FpBinaryOp::Add,
                    Avx10FP16Op::Sub => X86FpBinaryOp::Sub,
                    Avx10FP16Op::Mul => X86FpBinaryOp::Mul,
                    Avx10FP16Op::Div => X86FpBinaryOp::Div,
                    Avx10FP16Op::Sqrt => {
                        let ids = self.fp_sqrt(shape, lanes, *src2, *mask)?;
                        return self
                            .write_masked_lanes(*dst, &ids, (2, lanes), *mask, *zeroing, false)
                            .map(|()| true);
                    }
                    Avx10FP16Op::Min => X86FpBinaryOp::Min,
                    Avx10FP16Op::Max => X86FpBinaryOp::Max,
                };
                let ids = if matches!(kind, X86FpBinaryOp::Min | X86FpBinaryOp::Max) {
                    self.half_min_max(shape, kind, lanes, (*src1, *src2), *mask)?
                } else {
                    self.fp_binary(shape, kind, lanes, *src1, *src2, *mask)?
                };
                self.write_masked_lanes(*dst, &ids, (2, lanes), *mask, *zeroing, false)?;
            }
            OpKind::X86Sqrt {
                dst,
                src,
                elem,
                lanes,
                round,
                suppress_exceptions,
            } => {
                let env = self.fp_env(*round, *suppress_exceptions)?;
                let lanes = u32::from(*lanes);
                let shape = FpShape::new(elem.bytes(), lanes, env);
                let ids = self.fp_sqrt(shape, lanes, *src, None)?;
                self.write_ids(*dst, &ids, lanes * elem.bytes(), false)?;
            }
            OpKind::X86Fma(fma) => {
                let ids = self.fused_multiply_add(
                    [fma.src1, fma.src2, fma.src3],
                    fma.mask,
                    fma.elem.bytes(),
                    fma.kind,
                    fma.order,
                    fma.round,
                    u32::from(fma.lanes),
                )?;
                let bytes = u32::from(fma.lanes) * fma.elem.bytes();
                self.write_ids(fma.dst, &ids, bytes, false)?;
            }
            OpKind::X86FP16Fma {
                dst,
                src1,
                src2,
                src3,
                mask,
                kind,
                order,
                round,
                lanes,
            } => {
                let sources = [*src1, *src2, *src3];
                let lanes = u32::from(*lanes);
                let ids =
                    self.fused_multiply_add(sources, *mask, 2, *kind, *order, *round, lanes)?;
                self.write_ids(*dst, &ids, 2 * lanes, false)?;
            }
            OpKind::X86FpCompare {
                src1,
                src2,
                elem,
                signaling,
                suppress_exceptions,
            } => {
                let env = self.fp_env(FpRoundMode::Dynamic, *suppress_exceptions)?;
                let left = self.vector_ids(*src1, 16)?[0];
                let right = self.vector_ids(*src2, 16)?[0];
                let shape = FpShape::new(elem.bytes(), 1, env);
                self.check_operands(shape, &[left, right])?;
                self.flags = Flags::Fp(FpFlags {
                    // FCMP or FCMPE.
                    word: 0x1e20_2000 | fp_type(elem.bytes()) | (u32::from(*signaling) << 4),
                    env,
                    left,
                    right,
                    needs_pf: true,
                    needs_af: true,
                });
            }
            OpKind::X86VectorFpCompare { .. } => self.compare_vectors(&op.kind)?,
            OpKind::X86Round {
                dst,
                merge,
                src,
                elem,
                width,
                lanes,
                scalar_source,
                zero_upper,
                mode,
                suppress_precision,
            } => {
                let env = self.fp_env(FpRoundMode::Dynamic, false)?;
                let (lane, lanes) = (elem.bytes(), u32::from(*lanes));
                let is_partial = lanes * lane < width.bytes();
                let source = if *scalar_source && matches!(src, VReg::Virtual(_)) {
                    let scalar = self.read_scalar(*src)?;
                    let bytes = self.lane_bytes(&scalar, 8)?;
                    let mut piece = ZERO_PIECE;
                    piece[..8].copy_from_slice(&bytes);
                    vec![self.graph().register(&piece)?]
                } else {
                    self.vector_ids(*src, lanes * lane)?
                };
                let shape = FpShape::new(lane, lanes, env);
                let ids = self.round_to_integral(shape, *mode, *suppress_precision, &source)?;
                let mut value = self.read_vector(if is_partial { *merge } else { *dst })?;
                if *zero_upper {
                    value[pieces(width.bytes())..].fill(ZERO_PIECE);
                }
                self.replace_lanes(&mut value, &ids, lanes * lane);
                self.write_vector(*dst, &value, false)?;
            }
            OpKind::X86RoundScale {
                dst,
                merge,
                src,
                mask,
                elem,
                width,
                lanes,
                imm,
                scalar,
                mask_zeroing,
                suppress_exceptions,
            } if imm >> 4 == 0 => {
                // The rounding to integers has an instruction.
                let env = self.fp_env(FpRoundMode::Dynamic, *suppress_exceptions)?;
                let (lane, lanes) = (elem.bytes(), u32::from(*lanes));
                let mode = match imm & 7 {
                    0 => FpRoundMode::RoundNearest,
                    1 => FpRoundMode::RoundDown,
                    2 => FpRoundMode::RoundUp,
                    3 => FpRoundMode::RoundTowardZero,
                    _ => FpRoundMode::Dynamic,
                };
                let shape = FpShape::new(lane, lanes, env);
                let mut source = self.vector_ids(*src, lanes * lane)?;
                if !env.quiet {
                    let active = self.active_lanes(*mask, lane, lanes)?;
                    for (source, active) in source.iter_mut().zip(active) {
                        if let Some(active) = active {
                            *source = self.graph().and(*source, active);
                        }
                    }
                }
                let ids = self.round_to_integral(shape, mode, imm & 8 != 0, &source)?;
                let to = Destination {
                    dst: *dst,
                    merge: merge.filter(|_| *scalar),
                    lane,
                    lanes,
                    bytes: width.bytes(),
                    zero_upper: true,
                    mask: *mask,
                    zeroing: *mask_zeroing,
                };
                let results = self.graph().pieces(&ids);
                self.write_destination(&to, &results)?;
            }
            _ => return Ok(false),
        }
        Ok(true)
    }

    // ---------------------------------------------------------------------
    // Environment, operands and results
    // ---------------------------------------------------------------------

    /// The environment for an instruction with a static rounding mode or with
    /// suppressed exceptions.
    pub(super) fn fp_env(&mut self, round: FpRoundMode, suppress: bool) -> Inline<FpEnv> {
        let rounding = rounding_bits(round);
        if round == FpRoundMode::RoundNearestTiesAway {
            return Err(NoInline);
        }
        let quiet = suppress || rounding.is_some();
        if self.exact_fp && !quiet {
            return Err(NoInline);
        }
        Ok(FpEnv {
            rounding,
            quiet,
            ..FpEnv::default()
        })
    }

    /// For each piece a register with all ones in the lanes that `mask`
    /// selects, or `None` if all lanes are active.
    pub(super) fn active_lanes(
        &mut self,
        mask: Option<VReg>,
        lane: u32,
        lanes: u32,
    ) -> Inline<Vec<Option<Id>>> {
        let count = pieces(lane * lanes);
        let Some(mask) = mask else {
            return Ok(vec![None; count]);
        };
        let conditions = self.read_scalar(mask)?;
        let per_piece = (16 / lane) as usize;
        let ones: Piece = [Byte::Const(0xff); 16];
        (0..count)
            .map(|piece| {
                let first = piece * per_piece;
                let conditions = (0..per_piece)
                    .map(|offset| {
                        (first + offset < lanes as usize).then(|| conditions[first + offset])
                    })
                    .collect::<Vec<_>>();
                let active = self.select_lanes(&conditions, lane, &ones, &ZERO_PIECE)?;
                let id = self.graph().register(&active)?;
                let all = self.graph().ones();
                Ok((id != all).then_some(id))
            })
            .collect()
    }

    /// Use the helper if an operand of an instruction is a denormal number and
    /// the host does not treat it like an x86 processor.
    pub(super) fn check_operands(&mut self, shape: FpShape, operands: &[Id]) -> Inline<()> {
        // No host records a denormal half-precision operand in FPSR. MXCSR.DAZ
        // does not apply to those operands.
        let is_exact = if shape.lane == 2 {
            shape.env.quiet
        } else {
            self.features.afp
        };
        if is_exact {
            return Ok(());
        }
        let mut found = None;
        for (index, operand) in operands.iter().enumerate() {
            if operands[..index].contains(operand) {
                continue;
            }
            let is_tiny = self.graph().is_tiny(shape.lane, *operand, false);
            found = Some(match found {
                None => is_tiny,
                Some(found) => self.graph().orr(found, is_tiny),
            });
        }
        if let Some(found) = found {
            let any = self.graph().any_lane(shape, found);
            self.helper_if_nonzero(any);
        }
        Ok(())
    }

    /// Use the helper if a result is a NaN or if it may have underflowed.
    pub(super) fn check_results(&mut self, shape: FpShape, results: &[Id]) {
        if self.features.afp {
            return;
        }
        let mut found = None;
        for result in results {
            let is_tiny = self.graph().is_tiny(shape.lane, *result, true);
            let is_nan = self.graph().is_nan(shape.lane, *result);
            let either = self.graph().orr(is_tiny, is_nan);
            found = Some(match found {
                None => either,
                Some(found) => self.graph().orr(found, either),
            });
        }
        if let Some(found) = found {
            let any = self.graph().any_lane(shape, found);
            self.p.result_checks.push(any);
        }
    }

    /// Replace the first `bytes` bytes of a vector.
    pub(super) fn replace_lanes(&mut self, value: &mut [Piece; 4], ids: &[Id], bytes: u32) {
        for (index, id) in ids.iter().enumerate() {
            let piece = self.graph().piece(*id);
            let count = (bytes as usize - 16 * index).min(16);
            value[index][..count].copy_from_slice(&piece[..count]);
        }
    }

    /// Write the lanes that an instruction has computed.
    pub(super) fn write_destination(&mut self, to: &Destination, results: &[Piece]) -> Inline<()> {
        let old = self.read_vector(to.dst)?;
        let mut value = self.read_vector(to.merge.unwrap_or(to.dst))?;
        let (computed, operand) = ((to.lane * to.lanes) as usize, to.bytes as usize);
        for (index, byte) in value.iter_mut().flatten().enumerate() {
            let is_cleared = if index < operand {
                to.merge.is_none()
            } else {
                to.zero_upper
            };
            if is_cleared {
                *byte = Byte::Const(0);
            }
        }
        let active = match to.mask {
            Some(mask) => self.read_scalar(mask)?,
            None => constant_bits(u64::MAX),
        };
        let per_piece = 16 / to.lane as usize;
        for (index, result) in results.iter().enumerate() {
            let first = index * per_piece;
            let conditions = (first..first + per_piece)
                .map(|lane| (lane < to.lanes as usize).then(|| active[lane]))
                .collect::<Vec<_>>();
            let off = if to.zeroing { ZERO_PIECE } else { old[index] };
            let selected = self.select_lanes(&conditions, to.lane, result, &off)?;
            let count = (computed - 16 * index).min(16);
            value[index][..count].copy_from_slice(&selected[..count]);
        }
        self.write_vector(to.dst, &value, false)
    }

    // ---------------------------------------------------------------------
    // Arithmetic
    // ---------------------------------------------------------------------

    fn fp_binary(
        &mut self,
        shape: FpShape,
        kind: X86FpBinaryOp,
        lanes: u32,
        src1: VReg,
        src2: VReg,
        mask: Option<VReg>,
    ) -> Inline<Vec<Id>> {
        let bytes = lanes * shape.lane;
        let mut left = self.vector_ids(src1, bytes)?;
        let mut right = self.vector_ids(src2, bytes)?;
        let active = self.active_lanes(mask, shape.lane, lanes)?;
        if !shape.env.quiet {
            for (index, active) in active.iter().enumerate() {
                let Some(active) = *active else { continue };
                let graph = self.graph();
                left[index] = graph.and(left[index], active);
                right[index] = if kind == X86FpBinaryOp::Div {
                    let one = graph.fp_one(shape.lane);
                    graph.select(active, right[index], one)
                } else {
                    graph.and(right[index], active)
                };
            }
        }
        let operands: Vec<Id> = left.iter().chain(&right).copied().collect();
        self.check_operands(shape, &operands)?;
        let mut results = Vec::new();
        for index in 0..left.len() {
            let result = self.fp_piece(shape, kind, left[index], right[index])?;
            results.push(match active[index] {
                Some(active) if shape.env.quiet || kind == X86FpBinaryOp::Sub => {
                    self.graph().and(result, active)
                }
                _ => result,
            });
        }
        if !matches!(kind, X86FpBinaryOp::Min | X86FpBinaryOp::Max) {
            self.check_results(shape, &results);
        }
        Ok(results)
    }

    fn fp_piece(&mut self, shape: FpShape, kind: X86FpBinaryOp, left: Id, right: Id) -> Inline<Id> {
        let afp = self.features.afp;
        let graph = self.graph();
        let (word, left, right) = match kind {
            X86FpBinaryOp::Add => (FADD, left, right),
            X86FpBinaryOp::Sub => (FSUB, left, right),
            X86FpBinaryOp::Mul => (FMUL, left, right),
            X86FpBinaryOp::Div => (FDIV, left, right),
            X86FpBinaryOp::Min if afp => (FMIN, left, right),
            X86FpBinaryOp::Max if afp => (FMAX, left, right),
            X86FpBinaryOp::Min | X86FpBinaryOp::Max => {
                // The second operand is the result if the first one is not
                // strictly smaller or larger, also for a NaN.
                let (greater, smaller) = if kind == X86FpBinaryOp::Max {
                    (left, right)
                } else {
                    (right, left)
                };
                let wins = graph.fp_op(shape, FCMGT, &[greater, smaller]);
                return Ok(graph.select(wins, left, right));
            }
            X86FpBinaryOp::HorizontalAdd => (FADDP, left, right),
            X86FpBinaryOp::HorizontalSub => {
                let even = graph.v3s(UZP1, shape.lane, left, right);
                let odd = graph.v3s(UZP2, shape.lane, left, right);
                (FSUB, even, odd)
            }
            X86FpBinaryOp::AddSub => {
                let right = graph.negate_even_lanes(shape.lane, right, true);
                (FADD, left, right)
            }
        };
        Ok(graph.fp_op(shape, word, &[left, right]))
    }

    fn fp_sqrt(
        &mut self,
        shape: FpShape,
        lanes: u32,
        src: VReg,
        mask: Option<VReg>,
    ) -> Inline<Vec<Id>> {
        let mut source = self.vector_ids(src, lanes * shape.lane)?;
        let active = self.active_lanes(mask, shape.lane, lanes)?;
        for (source, active) in source.iter_mut().zip(active) {
            if let (Some(active), false) = (active, shape.env.quiet) {
                *source = self.graph().and(*source, active);
            }
        }
        self.check_operands(shape, &source)?;
        let results: Vec<Id> = source
            .iter()
            .map(|source| self.graph().fp_op(shape, FSQRT, &[*source]))
            .collect();
        self.check_results(shape, &results);
        Ok(results)
    }

    #[allow(clippy::too_many_arguments)]
    fn fused_multiply_add(
        &mut self,
        sources: [VReg; 3],
        mask: Option<VReg>,
        lane: u32,
        kind: X86FmaKind,
        order: X86FmaOrder,
        round: FpRoundMode,
        lanes: u32,
    ) -> Inline<Vec<Id>> {
        let env = self.fp_env(round, false)?;
        let shape = FpShape::new(lane, lanes, env);
        let active = self.active_lanes(mask, lane, lanes)?;
        let mut operands = Vec::new();
        for source in sources {
            let mut ids = self.vector_ids(source, lane * lanes)?;
            for (id, active) in ids.iter_mut().zip(&active) {
                if let (Some(active), false) = (active, env.quiet) {
                    *id = self.graph().and(*id, *active);
                }
            }
            operands.push(ids);
        }
        self.check_operands(shape, &operands.concat())?;
        // The factors and the addend. The host selects NaNs in this order.
        let (x, y, z) = match order {
            X86FmaOrder::Order123 => (0, 1, 2),
            X86FmaOrder::Order132 => (0, 2, 1),
            X86FmaOrder::Order213 => (1, 0, 2),
            X86FmaOrder::Order231 => (1, 2, 0),
        };
        let mut results = Vec::new();
        for index in 0..active.len() {
            let graph = self.graph();
            let (x, y, z) = (operands[x][index], operands[y][index], operands[z][index]);
            let negate_product = matches!(
                kind,
                X86FmaKind::NegativeMultiplyAdd | X86FmaKind::NegativeMultiplySub
            );
            let result = if shape.scalar {
                let negate_addend =
                    matches!(kind, X86FmaKind::Sub | X86FmaKind::NegativeMultiplySub);
                if matches!(kind, X86FmaKind::AddSub | X86FmaKind::SubAdd) {
                    return Err(NoInline);
                }
                // FMADD, FNMSUB, FMSUB and FNMADD.
                let word = match (negate_product, negate_addend) {
                    (false, false) => 0x1f00_0000,
                    (false, true) => 0x1f20_8000,
                    (true, false) => 0x1f00_8000,
                    (true, true) => 0x1f20_0000,
                };
                graph.fp(word | fp_type(lane), env, &[x, y, z], lane as u8)
            } else {
                let addend = match kind {
                    X86FmaKind::Add | X86FmaKind::NegativeMultiplyAdd => z,
                    X86FmaKind::Sub | X86FmaKind::NegativeMultiplySub => {
                        graph.v2(vector_fp(FNEG, lane), z)
                    }
                    X86FmaKind::AddSub => graph.negate_even_lanes(lane, z, true),
                    X86FmaKind::SubAdd => graph.negate_even_lanes(lane, z, false),
                };
                let word = if negate_product { FMLS } else { FMLA };
                graph.fp_tied(vector_fp(word, lane), env, addend, &[x, y], 16)
            };
            results.push(match active[index] {
                // Zero operands can give a negative zero.
                Some(active) => self.graph().and(result, active),
                None => result,
            });
        }
        self.check_results(shape, &results);
        Ok(results)
    }

    pub(super) fn round_to_integral(
        &mut self,
        shape: FpShape,
        mode: FpRoundMode,
        suppress_precision: bool,
        source: &[Id],
    ) -> Inline<Vec<Id>> {
        self.check_operands(shape, source)?;
        self.integral_lanes(shape, mode, suppress_precision, source)
    }

    /// Round to integral values without a check of the operands.
    pub(super) fn integral_lanes(
        &mut self,
        shape: FpShape,
        mode: FpRoundMode,
        suppress_precision: bool,
        source: &[Id],
    ) -> Inline<Vec<Id>> {
        let word = match (mode, suppress_precision) {
            (FpRoundMode::RoundNearest, _) => FRINTN,
            (FpRoundMode::RoundDown, _) => FRINTM,
            (FpRoundMode::RoundUp, _) => FRINTP,
            (FpRoundMode::RoundTowardZero, _) => FRINTZ,
            (FpRoundMode::Dynamic, true) => FRINTI,
            (FpRoundMode::Dynamic, false) => FRINTX,
            (FpRoundMode::RoundNearestTiesAway, _) => return Err(NoInline),
        };
        Ok(source
            .iter()
            .map(|source| {
                if !suppress_precision && word != FRINTX {
                    // Only FRINTX reports an inexact result. Whether a value is
                    // integral does not depend on the rounding mode.
                    self.graph().fp_op(shape, FRINTX, &[*source]);
                }
                self.graph().fp_op(shape, word, &[*source])
            })
            .collect())
    }

    // ---------------------------------------------------------------------
    // Comparisons
    // ---------------------------------------------------------------------

    fn compare_vectors(&mut self, kind: &OpKind) -> Inline<()> {
        let OpKind::X86VectorFpCompare {
            dst,
            src1,
            src2,
            mask,
            elem,
            width,
            lanes,
            predicate,
            scalar,
            mask_destination,
            zero_upper,
            suppress_exceptions,
        } = kind
        else {
            return Err(NoInline);
        };
        if mask.is_some() && !mask_destination {
            return Err(NoInline);
        }
        let env = self.fp_env(FpRoundMode::Dynamic, *suppress_exceptions)?;
        let (lane, lanes) = (elem.bytes(), u32::from(*lanes));
        let shape = FpShape::new(lane, lanes, env);
        let bytes = lane * lanes;
        let mut left = self.vector_ids(*src1, bytes)?;
        let mut right = self.vector_ids(*src2, bytes)?;
        let active = self.active_lanes(*mask, lane, lanes)?;
        for (index, active) in active.iter().enumerate() {
            if let (Some(active), false) = (*active, env.quiet) {
                left[index] = self.graph().and(left[index], active);
                right[index] = self.graph().and(right[index], active);
            }
        }
        let operands: Vec<Id> = left.iter().chain(&right).copied().collect();
        self.check_operands(shape, &operands)?;
        let mut results = Vec::new();
        for index in 0..left.len() {
            let result = self
                .graph()
                .fp_compare(shape, *predicate, left[index], right[index]);
            results.push(match active[index] {
                Some(active) => self.graph().and(result, active),
                None => result,
            });
        }
        if *mask_destination {
            let mut value = ZERO_BITS;
            for (index, bit) in value[..lanes as usize].iter_mut().enumerate() {
                let position = index * lane as usize + lane as usize - 1;
                let piece = self.graph().piece(results[position / 16]);
                *bit = Graph::bit_of_byte(piece[position % 16], 7);
            }
            return self.write_scalar(*dst, &value, OpWidth::W64);
        }
        let mut value = if *scalar {
            self.read_vector(*src1)?
        } else if matches!(dst, VReg::Virtual(_)) {
            [ZERO_PIECE; 4]
        } else {
            self.read_vector(*dst)?
        };
        if *zero_upper {
            value[pieces(width.bytes())..].fill(ZERO_PIECE);
        }
        self.replace_lanes(&mut value, &results, bytes);
        self.write_vector(*dst, &value, false)
    }
}

impl Graph {
    pub(super) fn pieces(&self, ids: &[Id]) -> Vec<Piece> {
        ids.iter().map(|id| self.piece(*id)).collect()
    }

    /// Operation on one piece, which belongs to the guest exceptions unless the
    /// environment is quiet.
    pub(super) fn fp_op(&mut self, shape: FpShape, word: u32, operands: &[Id]) -> Id {
        let id = self.fp(shape.word(word), shape.env, operands, shape.result_bytes());
        if matches!(word, FCMEQ | FCMGE | FCMGT) {
            self.set_mask_lane(id, shape.lane as u8);
        }
        id
    }

    /// One in every lane.
    pub(super) fn fp_one(&mut self, lane: u32) -> Id {
        match lane {
            2 => self.splat(2, 0x3c00),
            4 => self.splat(4, 0x3f80_0000),
            _ => self.splat(8, 0x3ff0_0000_0000_0000),
        }
    }

    /// Change the sign of the even or of the odd lanes. NaNs stay as they are.
    pub(super) fn negate_even_lanes(&mut self, lane: u32, n: Id, even: bool) -> Id {
        let negated = self.v2(vector_fp(FNEG, lane), n);
        let mask = self.constant(std::array::from_fn(|byte| {
            let is_even = byte as u32 / lane % 2 == 0;
            if is_even == even { 0xff } else { 0 }
        }));
        self.select(mask, negated, n)
    }

    /// Lanes whose magnitude is a denormal number or, with `inclusive`, the
    /// smallest normal number.
    pub(super) fn is_tiny(&mut self, lane: u32, n: Id, inclusive: bool) -> Id {
        let normal: u64 = match lane {
            2 => 0x0800,
            4 => 0x0100_0000,
            _ => 0x0020_0000_0000_0000,
        };
        // Without the sign, zero wraps around to the largest value.
        let doubled = self.v3s(ADD, lane, n, n);
        let ones = self.ones();
        let value = self.v3s(ADD, lane, doubled, ones);
        let limit = self.splat(lane, if inclusive { normal } else { normal - 1 });
        self.v3s(CMHI, lane, limit, value)
    }

    pub(super) fn is_nan(&mut self, lane: u32, n: Id) -> Id {
        let doubled = self.v3s(ADD, lane, n, n);
        let infinity = self.splat(
            lane,
            match lane {
                2 => 0xf800,
                4 => 0xff00_0000,
                _ => 0xffe0_0000_0000_0000,
            },
        );
        self.v3s(CMHI, lane, doubled, infinity)
    }

    /// A scalar that is not zero if any lane of a mask is set.
    pub(super) fn any_lane(&mut self, shape: FpShape, mask: Id) -> Id {
        if shape.scalar || shape.half {
            return self.umov(u32::from(shape.result_bytes()), mask, 0);
        }
        let any = self.v2s(UMAXV, 4, mask);
        self.umov(4, any, 0)
    }

    /// Compare with one of the 32 predicates of `VCMPPS`.
    fn fp_compare(&mut self, shape: FpShape, predicate: u8, n: Id, m: Id) -> Id {
        let predicate = predicate & 0x1f;
        let signaling = 0x9999_6666_u32 >> predicate & 1 != 0;
        // Without exceptions the choice of the instruction is free.
        let signaling_form = signaling || shape.env.quiet;
        let (relation, negate) = match predicate & 0xf {
            base @ (0..=2 | 7 | 12..=15) => (base, false),
            3 => (7, true),
            base @ 4..=6 => (base - 4, true),
            8 => (12, true),
            base => (base + 4, true),
        };
        let ge = |graph: &mut Self, n, m| graph.fp_op(shape, FCMGE, &[n, m]);
        let gt = |graph: &mut Self, n, m| graph.fp_op(shape, FCMGT, &[n, m]);
        let result = match relation {
            0 if !signaling => self.fp_op(shape, FCMEQ, &[n, m]),
            0 => {
                let left = ge(self, n, m);
                let right = ge(self, m, n);
                self.and(left, right)
            }
            7 if n == m && !signaling => self.fp_op(shape, FCMEQ, &[n, n]),
            15 => {
                self.fp_op(shape, if signaling { FCMGE } else { FCMEQ }, &[n, m]);
                self.ones()
            }
            _ if signaling_form => match relation {
                1 => gt(self, m, n),
                2 => ge(self, m, n),
                7 => {
                    let left = ge(self, n, m);
                    let right = ge(self, m, n);
                    self.orr(left, right)
                }
                12 => {
                    let left = gt(self, n, m);
                    let right = gt(self, m, n);
                    self.orr(left, right)
                }
                13 => ge(self, n, m),
                _ => gt(self, n, m),
            },
            _ => {
                // A quiet NaN must not raise an exception, so compare without
                // the lanes that contain NaNs.
                let equal = self.fp_op(shape, FCMEQ, &[n, m]);
                let left = self.is_nan(shape.lane, n);
                let right = self.is_nan(shape.lane, m);
                let unordered = self.orr(left, right);
                let n = self.bitwise(BIC, n, unordered);
                let m = self.bitwise(BIC, m, unordered);
                let value = match relation {
                    1 => gt(self, m, n),
                    2 => ge(self, m, n),
                    7 => return self.negate_if(!negate, unordered),
                    12 => {
                        let either = self.orr(equal, unordered);
                        return self.negate_if(!negate, either);
                    }
                    13 => ge(self, n, m),
                    _ => gt(self, n, m),
                };
                self.bitwise(BIC, value, unordered)
            }
        };
        self.negate_if(negate, result)
    }

    fn negate_if(&mut self, negate: bool, n: Id) -> Id {
        if negate { self.not(n) } else { n }
    }
}
