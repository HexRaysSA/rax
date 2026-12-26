//! Floating-point functions that the host has no instruction for.
//!
//! The sequences handle finite normal operands with integer operations or with
//! exact arithmetic, so they leave the status flags alone and do not depend on
//! the floating-point environment. A check of the operands selects the helper
//! for all values that need more.

use crate::ir::ops::{OpKind, SmirOp};
use crate::ir::types::{FpRoundMode, VReg, VecElementType, VecUnaryOp, VecWidth};

use super::super::encoding::{
    ADD, BIC, CMEQ_ZERO, CMHI, CMHS, FADD, FADDP, FCVTL_HALF, FCVTN_HALF, FCVTZS, FDIV, FMUL,
    FRINTM, FSQRT, FSUB, SCVTF, SHL, SSHR, SUB, USHR, vector_fp,
};
use super::super::graph::{Byte, FpEnv, Graph, Id, Inline, NoInline, Piece, ZERO_PIECE};
use super::Builder;
use super::fp::{Destination, FpShape, rounding_bits};

/// Encoding of a floating-point format.
#[derive(Clone, Copy)]
pub(super) struct Format {
    /// Bytes of a value.
    pub(super) lane: u32,
    pub(super) fraction_bits: u32,
    /// Bias of the exponent, which is also the largest exponent.
    pub(super) bias: u64,
}

impl Format {
    pub(super) fn new(lane: u32) -> Self {
        let (fraction_bits, bias) = match lane {
            2 => (10, 15),
            4 => (23, 127),
            _ => (52, 1023),
        };
        Self {
            lane,
            fraction_bits,
            bias,
        }
    }

    /// The encoding of 2^`exponent`.
    pub(super) fn power(self, exponent: i64) -> u64 {
        ((self.bias as i64 + exponent) as u64) << self.fraction_bits
    }

    pub(super) fn smallest_normal(self) -> u64 {
        1 << self.fraction_bits
    }

    pub(super) fn infinity(self) -> u64 {
        self.power(self.bias as i64 + 1)
    }

    pub(super) fn sign(self) -> u64 {
        1 << (8 * self.lane - 1)
    }

    fn fraction(self) -> u64 {
        self.smallest_normal() - 1
    }
}

/// How an instruction treats its lanes.
#[derive(Clone, Copy)]
pub(super) struct Lanes {
    pub(super) elem: VecElementType,
    pub(super) count: u8,
    pub(super) width: VecWidth,
    pub(super) mask: Option<VReg>,
    pub(super) zeroing: bool,
}

impl Lanes {
    fn shape(self, env: FpEnv) -> FpShape {
        FpShape::new(self.elem.bytes(), u32::from(self.count), env)
    }

    pub(super) fn bytes(self) -> u32 {
        self.elem.bytes() * u32::from(self.count)
    }

    pub(super) fn destination(self, dst: VReg, merge: Option<VReg>) -> Destination {
        Destination {
            dst,
            merge,
            lane: self.elem.bytes(),
            lanes: self.count.into(),
            bytes: self.width.bytes(),
            zero_upper: true,
            mask: self.mask,
            zeroing: self.zeroing,
        }
    }
}

/// The environment of the estimates: round to nearest without exceptions.
pub(super) const ESTIMATE: FpEnv = FpEnv {
    rounding: Some(0),
    quiet: true,
    denormals: false,
};

impl Builder {
    pub(super) fn special_op(&mut self, op: &SmirOp) -> Inline<bool> {
        match &op.kind {
            OpKind::X86GetExponent {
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
                let format = Format::new(elem.bytes());
                let source = self.vector_ids(*src, lanes.bytes())?;
                self.check_lanes(lanes, |graph, piece| {
                    graph.is_outside(format, source[piece], format.smallest_normal(), None, false)
                })?;
                let results =
                    self.map_results(&source, |graph, source| graph.exponent(format, source));
                self.write_destination(&lanes.destination(*dst, *merge), &results)?;
            }
            OpKind::X86GetMantissa {
                dst,
                merge,
                src,
                mask,
                elem,
                width,
                lanes,
                imm,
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
                let format = Format::new(elem.bytes());
                let source = self.vector_ids(*src, lanes.bytes())?;
                let rejects_negative = imm & 8 != 0;
                self.check_lanes(lanes, |graph, piece| {
                    let source = source[piece];
                    let outside =
                        graph.is_outside(format, source, format.smallest_normal(), None, false);
                    if rejects_negative {
                        graph.orr(outside, source)
                    } else {
                        outside
                    }
                })?;
                let results = self.map_results(&source, |graph, source| {
                    graph.mantissa(format, source, *imm)
                });
                self.write_destination(&lanes.destination(*dst, *merge), &results)?;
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
                mask_zeroing,
                suppress_exceptions,
                ..
            } => {
                let lanes = Lanes {
                    elem: *elem,
                    count: *lanes,
                    width: *width,
                    mask: *mask,
                    zeroing: *mask_zeroing,
                };
                let env = self.fp_env(FpRoundMode::Dynamic, *suppress_exceptions)?;
                let format = Format::new(elem.bytes());
                let source = self.active_operand(*src, lanes, env)?;
                let results = self.round_to_grid(
                    lanes.shape(env),
                    &source,
                    lanes,
                    format.smallest_normal(),
                    *imm,
                )?;
                let results = self.graph().pieces(&results);
                self.write_destination(&lanes.destination(*dst, *merge), &results)?;
            }
            OpKind::X86Reduce {
                dst,
                merge,
                src,
                mask,
                elem,
                width,
                lanes,
                imm,
                mask_zeroing,
                suppress_exceptions,
                ..
            } => {
                let lanes = Lanes {
                    elem: *elem,
                    count: *lanes,
                    width: *width,
                    mask: *mask,
                    zeroing: *mask_zeroing,
                };
                let quiet = *suppress_exceptions || imm & 8 != 0;
                let env = self.fp_env(FpRoundMode::Dynamic, quiet)?;
                let format = Format::new(elem.bytes());
                let source = self.active_operand(*src, lanes, env)?;
                // The difference is a multiple of the lowest fraction bit of the
                // operand. Flushing must not affect it, so it has to be normal.
                // FP16 results are never flushed.
                let lowest = if format.lane == 2 {
                    format.smallest_normal()
                } else {
                    u64::from(format.fraction_bits + 2) << format.fraction_bits
                };
                let grid = self.round_to_grid(lanes.shape(env), &source, lanes, lowest, imm | 8)?;
                let mode = grid_rounding(*imm);
                let env = FpEnv {
                    rounding: rounding_bits(mode),
                    quiet,
                    ..FpEnv::default()
                };
                let shape = lanes.shape(env);
                let results: Vec<Id> = source
                    .iter()
                    .zip(&grid)
                    .map(|(source, grid)| self.graph().fp_op(shape, FSUB, &[*source, *grid]))
                    .collect();
                let results = self.graph().pieces(&results);
                self.write_destination(&lanes.destination(*dst, *merge), &results)?;
            }
            OpKind::X86ScaleF {
                dst,
                src1,
                src2,
                mask,
                elem,
                width,
                lanes,
                scalar,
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
                let format = Format::new(elem.bytes());
                let values = self.vector_ids(*src1, lanes.bytes())?;
                let scales = self.vector_ids(*src2, lanes.bytes())?;
                let scaled: Vec<(Id, Id)> = values
                    .iter()
                    .zip(&scales)
                    .map(|(value, scale)| self.graph().scale(format, *value, *scale))
                    .collect();
                self.check_lanes(lanes, |_, piece| scaled[piece].1)?;
                let results: Vec<Id> = scaled.iter().map(|(result, _)| *result).collect();
                let results = self.graph().pieces(&results);
                let merge = scalar.then_some(*src1);
                self.write_destination(&lanes.destination(*dst, merge), &results)?;
            }
            OpKind::X86Range {
                dst,
                src1,
                src2,
                mask,
                elem,
                width,
                lanes,
                imm,
                scalar,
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
                // A denormal operand is flushed or raises an exception.
                self.select_ordered(*dst, (*src1, *src2), lanes, *imm, *scalar, true)?;
            }
            OpKind::VMinMax {
                dst,
                src1,
                src2,
                mask,
                elem,
                width,
                imm,
                zeroing,
                scalar,
                ..
            } => {
                let count = if *scalar { 1 } else { width.lanes(*elem) as u8 };
                let lanes = Lanes {
                    elem: *elem,
                    count,
                    width: *width,
                    mask: *mask,
                    zeroing: *zeroing,
                };
                // The first two sign controls are the other way around.
                let imm = if imm & 8 == 0 { imm ^ 4 } else { *imm };
                self.select_ordered(*dst, (*src1, *src2), lanes, imm, *scalar, false)?;
            }
            OpKind::X86DotProduct {
                dst,
                src1,
                src2,
                elem,
                width,
                imm,
            } => self.dot_product_of_floats(*dst, (*src1, *src2), *elem, *width, *imm)?,
            OpKind::VUnary {
                dst,
                src,
                elem: VecElementType::F32,
                lanes,
                op: kind @ (VecUnaryOp::FRecipEstimate | VecUnaryOp::FRsqrtEstimate),
            } => {
                let lanes = Lanes {
                    elem: VecElementType::F32,
                    count: *lanes,
                    width: VecWidth::V128,
                    mask: None,
                    zeroing: false,
                };
                let is_root = *kind == VecUnaryOp::FRsqrtEstimate;
                let source = self.vector_ids(*src, lanes.bytes())?;
                self.check_lanes(lanes, |graph, piece| {
                    graph.lacks_estimate(source[piece], is_root)
                })?;
                let shape = lanes.shape(ESTIMATE);
                let results: Vec<Id> = source
                    .iter()
                    .map(|source| self.graph().reciprocal(shape, *source, is_root))
                    .collect();
                self.write_ids(*dst, &results, lanes.bytes(), false)?;
            }
            OpKind::X86RecipFp16 {
                dst,
                merge,
                src,
                mask,
                width,
                lanes,
                mask_zeroing,
                ..
            }
            | OpKind::X86RsqrtFp16 {
                dst,
                merge,
                src,
                mask,
                width,
                lanes,
                mask_zeroing,
                ..
            } => {
                let is_root = matches!(op.kind, OpKind::X86RsqrtFp16 { .. });
                if is_root && !self.features.afp {
                    // The default NaN is positive.
                    return Err(NoInline);
                }
                let lanes = Lanes {
                    elem: VecElementType::F16,
                    count: *lanes,
                    width: *width,
                    mask: *mask,
                    zeroing: *mask_zeroing,
                };
                let source = self.vector_ids(*src, lanes.bytes())?;
                let shape = FpShape::new(4, u32::from(lanes.count).min(4), ESTIMATE);
                let graph = self.graph();
                let wide: Vec<Id> = graph
                    .widen_fp(FCVTL_HALF, ESTIMATE, &source, 2 * lanes.bytes())
                    .into_iter()
                    .map(|wide| graph.reciprocal(shape, wide, is_root))
                    .collect();
                let results = graph.narrow_fp(FCVTN_HALF, ESTIMATE, &wide);
                self.write_destination(&lanes.destination(*dst, *merge), &results)?;
            }
            _ => return Ok(false),
        }
        Ok(true)
    }

    // ---------------------------------------------------------------------
    // Operands
    // ---------------------------------------------------------------------

    /// Use the helper if `find_special` sets the top bit of an active lane.
    pub(super) fn check_lanes(
        &mut self,
        lanes: Lanes,
        mut find_special: impl FnMut(&mut Graph, usize) -> Id,
    ) -> Inline<()> {
        let active = self.active_lanes(lanes.mask, lanes.elem.bytes(), lanes.count.into())?;
        let shape = lanes.shape(FpEnv::default());
        let graph = self.graph();
        let mut found = None;
        for (piece, active) in active.into_iter().enumerate() {
            let mut special = find_special(graph, piece);
            if let Some(active) = active {
                special = graph.and(special, active);
            }
            found = Some(match found {
                None => special,
                Some(found) => graph.orr(found, special),
            });
        }
        let found = found.ok_or(NoInline)?;
        let signs = graph.sign_mask(lanes.elem.bytes(), found);
        let any = graph.any_lane(shape, signs);
        self.helper_if_nonzero(any);
        Ok(())
    }

    /// The operand with zeros in the inactive lanes if those could raise an
    /// exception.
    fn active_operand(&mut self, src: VReg, lanes: Lanes, env: FpEnv) -> Inline<Vec<Id>> {
        let mut source = self.vector_ids(src, lanes.bytes())?;
        if !env.quiet {
            let active = self.active_lanes(lanes.mask, lanes.elem.bytes(), lanes.count.into())?;
            for (source, active) in source.iter_mut().zip(active) {
                if let Some(active) = active {
                    *source = self.graph().and(*source, active);
                }
            }
        }
        Ok(source)
    }

    fn map_results(
        &mut self,
        source: &[Id],
        mut compute: impl FnMut(&mut Graph, Id) -> Id,
    ) -> Vec<Piece> {
        source
            .iter()
            .map(|source| {
                let result = compute(self.graph(), *source);
                self.graph().piece(result)
            })
            .collect()
    }

    // ---------------------------------------------------------------------
    // Operations
    // ---------------------------------------------------------------------

    /// Round to multiples of 2^-M, where M is `imm[7:4]`. Zeros and magnitudes
    /// from `lowest` on have a result.
    fn round_to_grid(
        &mut self,
        shape: FpShape,
        source: &[Id],
        lanes: Lanes,
        lowest: u64,
        imm: u8,
    ) -> Inline<Vec<Id>> {
        let format = Format::new(shape.lane);
        let scale = i64::from(imm >> 4);
        if format.lane == 2 && scale >= format.bias as i64 {
            // The grid has denormal numbers.
            return Err(NoInline);
        }
        let highest = format.power(format.bias as i64 + 1 - scale);
        self.check_lanes(lanes, |graph, piece| {
            graph.is_outside(format, source[piece], lowest, Some(highest), true)
        })?;
        let up = self.graph().splat(format.lane, format.power(scale));
        let down = self.graph().splat(format.lane, format.power(-scale));
        let mut scaled = source.to_vec();
        if scale != 0 {
            for value in &mut scaled {
                *value = self.graph().fp_op(shape, FMUL, &[*value, up]);
            }
        }
        let mut result = self.integral_lanes(shape, grid_rounding(imm), imm & 8 != 0, &scaled)?;
        if scale != 0 {
            for value in &mut result {
                *value = self.graph().fp_op(shape, FMUL, &[*value, down]);
            }
        }
        Ok(result)
    }

    /// Select the smaller or larger operand by value or by magnitude, and then
    /// the sign of the result, as `VRANGEPS` encodes it.
    fn select_ordered(
        &mut self,
        dst: VReg,
        (src1, src2): (VReg, VReg),
        lanes: Lanes,
        imm: u8,
        scalar: bool,
        has_flushed_operands: bool,
    ) -> Inline<()> {
        let format = Format::new(lanes.elem.bytes());
        let left = self.vector_ids(src1, lanes.bytes())?;
        let right = self.vector_ids(src2, lanes.bytes())?;
        self.check_lanes(lanes, |graph, piece| {
            let [left, right] = [left[piece], right[piece]].map(|operand| {
                let is_nan = graph.is_nan(format.lane, operand);
                if has_flushed_operands {
                    let is_tiny = graph.is_tiny(format.lane, operand, false);
                    graph.orr(is_nan, is_tiny)
                } else {
                    is_nan
                }
            });
            graph.orr(left, right)
        })?;
        let mut results = Vec::new();
        for (left, right) in left.iter().zip(&right) {
            let graph = self.graph();
            let selected = graph.ordered(format, imm & 3, *left, *right);
            let sign = graph.splat(format.lane, format.sign());
            let result = match (imm >> 2) & 3 {
                0 => graph.select(sign, *left, selected),
                1 => selected,
                2 => graph.bitwise(BIC, selected, sign),
                _ => graph.orr(selected, sign),
            };
            results.push(graph.piece(result));
        }
        let merge = scalar.then_some(src1);
        self.write_destination(&lanes.destination(dst, merge), &results)
    }

    /// `DPPS` and `DPPD`.
    fn dot_product_of_floats(
        &mut self,
        dst: VReg,
        (src1, src2): (VReg, VReg),
        elem: VecElementType,
        width: VecWidth,
        imm: u8,
    ) -> Inline<()> {
        let env = self.fp_env(FpRoundMode::Dynamic, false)?;
        let lane = elem.bytes();
        let shape = FpShape::new(lane, 16 / lane, env);
        let select = |bits: u8, lane_index: usize| bits >> (lane_index / lane as usize) & 1 != 0;
        // A lane without a product is positive zero.
        let used: [u8; 16] =
            std::array::from_fn(|index| if select(imm >> 4, index) { 0xff } else { 0 });
        let mut operands = [Vec::new(), Vec::new()];
        for (ids, src) in operands.iter_mut().zip([src1, src2]) {
            *ids = self.vector_ids(src, width.bytes())?;
            for id in ids {
                let used = self.graph().constant(used);
                *id = self.graph().and(*id, used);
            }
        }
        self.check_operands(shape, &operands.concat())?;
        let [left, right] = operands;
        let mut totals = Vec::new();
        let mut results = Vec::new();
        for (left, right) in left.iter().zip(&right) {
            let graph = self.graph();
            let products = graph.fp_op(shape, FMUL, &[*left, *right]);
            let mut total = graph.fp_op(shape, FADDP, &[products, products]);
            totals.extend([products, total]);
            if lane == 4 {
                let low = graph.duplicate(4, total, 0);
                let high = graph.duplicate(4, total, 1);
                total = graph.fp_op(shape, FADD, &[low, high]);
                totals.push(total);
            }
            let total = graph.piece(total);
            results.push(std::array::from_fn(|index| {
                if select(imm, index) {
                    total[index]
                } else {
                    Byte::Const(0)
                }
            }));
        }
        self.check_results(shape, &totals);
        let mut value = [ZERO_PIECE; 4];
        value[..results.len()].copy_from_slice(&results);
        self.write_vector(dst, &value, false)
    }
}

/// The rounding mode in the immediate operand of `VRNDSCALEPS`.
fn grid_rounding(imm: u8) -> FpRoundMode {
    match imm & 7 {
        0 => FpRoundMode::RoundNearest,
        1 => FpRoundMode::RoundDown,
        2 => FpRoundMode::RoundUp,
        3 => FpRoundMode::RoundTowardZero,
        _ => FpRoundMode::Dynamic,
    }
}

impl Graph {
    /// Lanes whose magnitude is below `lowest`, or not below `highest`, which
    /// is infinity by default. With `allow_zero`, zeros are not part of them.
    pub(super) fn is_outside(
        &mut self,
        format: Format,
        n: Id,
        lowest: u64,
        highest: Option<u64>,
        allow_zero: bool,
    ) -> Id {
        let lane = format.lane;
        let highest = highest.unwrap_or(format.infinity());
        // Without the sign, smaller values wrap around.
        let doubled = self.v3s(ADD, lane, n, n);
        let lowest_doubled = self.splat(lane, 2 * lowest);
        let distance = self.v3s(SUB, lane, doubled, lowest_doubled);
        let limit = self.splat(lane, 2 * (highest - lowest));
        let outside = self.v3s(CMHS, lane, distance, limit);
        if !allow_zero {
            return outside;
        }
        let is_zero = self.v2s(CMEQ_ZERO, lane, doubled);
        self.bitwise(BIC, outside, is_zero)
    }

    /// The exponent of a normal number as an integer with the bias.
    fn biased_exponent(&mut self, format: Format, n: Id) -> Id {
        let doubled = self.v3s(ADD, format.lane, n, n);
        self.shr(USHR, format.lane, doubled, format.fraction_bits + 1)
    }

    /// The exponent of a normal number as a floating-point number.
    fn exponent(&mut self, format: Format, n: Id) -> Id {
        let biased = self.biased_exponent(format, n);
        let bias = self.splat(format.lane, format.bias);
        let exponent = self.v3s(SUB, format.lane, biased, bias);
        self.v2(vector_fp(SCVTF, format.lane), exponent)
    }

    /// The significand of a normal number as `VGETMANTPS` normalizes it.
    fn mantissa(&mut self, format: Format, n: Id, imm: u8) -> Id {
        let lowest_exponent_bit = 1u64 << format.fraction_bits;
        // The exponent of 0.5. It differs from that of 1 in the lowest bit.
        let half = format.power(-1);
        let (mut kept, mut exponent) = (format.fraction(), half);
        if imm & 4 == 0 {
            kept |= format.sign();
        }
        match imm & 3 {
            // [1, 2)
            0 => exponent = format.power(0),
            // [0.5, 2): even exponents have the lowest bit set.
            1 => kept |= lowest_exponent_bit,
            // [0.5, 1)
            _ => {}
        }
        let kept = self.splat(format.lane, kept);
        let exponent = self.splat(format.lane, exponent);
        let value = self.and(n, kept);
        let mut value = self.orr(value, exponent);
        if imm & 3 == 3 {
            // [0.75, 1.5): the inverse of the highest fraction bit.
            let doubled = self.v3s(ADD, format.lane, n, n);
            let bit = self.splat(format.lane, lowest_exponent_bit);
            let bit = self.bitwise(BIC, bit, doubled);
            value = self.orr(value, bit);
        }
        value
    }

    /// `value` * 2^floor(`scale`) and the lanes for which the result is wrong.
    /// The result is exact unless it leaves the range of normal numbers.
    fn scale(&mut self, format: Format, value: Id, scale: Id) -> (Id, Id) {
        let lane = format.lane;
        // Larger scales leave the range from every normal number.
        let limit = match lane {
            2 => format.power(6),
            4 => format.power(9),
            _ => format.power(12),
        };
        let wrong_scale =
            self.is_outside(format, scale, format.smallest_normal(), Some(limit), true);
        // The conversion must not raise an exception for those lanes.
        let scale = self.bitwise(BIC, scale, wrong_scale);
        let floor = self.v2(vector_fp(FRINTM, lane), scale);
        let floor = self.v2(vector_fp(FCVTZS, lane), floor);

        let doubled = self.v3s(ADD, lane, value, value);
        let is_zero = self.v2s(CMEQ_ZERO, lane, doubled);
        let wrong_value = self.is_outside(format, value, format.smallest_normal(), None, false);
        let exponent = self.shr(USHR, lane, doubled, format.fraction_bits + 1);
        let exponent = self.sum(lane, exponent, floor);
        let ones = self.ones();
        let exponent = self.v3s(ADD, lane, exponent, ones);
        let count = self.splat(lane, 2 * format.bias);
        let out_of_range = self.v3s(CMHS, lane, exponent, count);
        let wrong_value = self.orr(wrong_value, out_of_range);
        let wrong_value = self.bitwise(BIC, wrong_value, is_zero);
        let wrong = self.orr(wrong_scale, wrong_value);

        let change = self.shl(SHL, lane, floor, format.fraction_bits);
        let change = self.bitwise(BIC, change, is_zero);
        (self.sum(lane, value, change), wrong)
    }

    /// The smaller or larger one of two operands without NaNs, by value or by
    /// magnitude. A negative operand is smaller than a positive one of the same
    /// magnitude.
    fn ordered(&mut self, format: Format, relation: u8, n: Id, m: Id) -> Id {
        let lane = format.lane;
        let [n_key, m_key] = [n, m].map(|operand| {
            let doubled = self.v3s(ADD, lane, operand, operand);
            if relation & 2 != 0 {
                // The magnitude and below it the inverted sign.
                let inverted = self.not(operand);
                let sign = self.shr(USHR, lane, inverted, 8 * lane - 1);
                self.orr(doubled, sign)
            } else {
                // Invert the magnitude of negative numbers and put the inverted
                // sign on top.
                let signs = self.shr(SSHR, lane, operand, 8 * lane - 1);
                let top = self.splat(lane, format.sign());
                let flipped = self.orr(signs, top);
                self.eor(operand, flipped)
            }
        });
        let is_greater = self.v3s(CMHI, lane, n_key, m_key);
        if relation & 1 != 0 {
            self.select(is_greater, n, m)
        } else {
            self.select(is_greater, m, n)
        }
    }

    /// Lanes for which the reciprocal, or that of the square root, is not what
    /// `RCPPS` and `RSQRTPS` return.
    fn lacks_estimate(&mut self, n: Id, is_root: bool) -> Id {
        let format = Format::new(4);
        // Tiny results are zero. No reciprocal of a square root is tiny.
        let highest = if is_root {
            format.infinity()
        } else {
            format.power(126) + 1
        };
        let lowest = format.smallest_normal();
        let outside = self.is_outside(format, n, lowest, Some(highest), true);
        if !is_root {
            return outside;
        }
        // The result for negative numbers is a NaN.
        let doubled = self.v3s(ADD, 4, n, n);
        let is_zero = self.v2s(CMEQ_ZERO, 4, doubled);
        let negative = self.bitwise(BIC, n, is_zero);
        self.orr(outside, negative)
    }

    fn reciprocal(&mut self, shape: FpShape, n: Id, is_root: bool) -> Id {
        let one = self.fp_one(4);
        let divisor = if is_root {
            self.fp_op(shape, FSQRT, &[n])
        } else {
            n
        };
        self.fp_op(shape, FDIV, &[one, divisor])
    }
}
