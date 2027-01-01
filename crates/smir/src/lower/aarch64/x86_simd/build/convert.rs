//! Conversions between integers and floating-point formats.
//!
//! `FRINT32X`, `FRINT32Z` and the 64-bit forms replace a NaN and a value that
//! does not fit into the integer by the smallest integer, which is the x86
//! integer indefinite value, and report an invalid operation. The conversion
//! instruction after them is exact.
//!
//! Unsigned conversions and those that saturate to 8 bits have different results
//! for NaNs and for values out of range. The helper handles these operands.

use crate::ir::ops::{OpKind, SmirOp, X86SatFpFormat};
use crate::ir::types::{FpRoundMode, VReg, VecElementType};

use super::super::emit::StoreAccess;
use super::super::encoding::{
    ADD, CMHI, CMHS, FCVTL, FCVTL_HALF, FCVTN, FCVTN_HALF, FCVTZS, FCVTZU, FRINT32X, FRINT32Z,
    FRINT64X, FRINT64Z, SCVTF, SHL, SSHLL, UCVTF, UPPER, USHLL, fp_type, vector_fp,
};
use super::super::graph::{Bit, Byte, FpEnv, Graph, Id, Inline, NoInline, Piece, ZERO_PIECE};
use super::super::memory::Miss;
use super::fp::{Destination, FpShape, rounding_bits};
use super::{Builder, pieces};

/// Conversion of floating-point lanes to integers.
#[derive(Clone, Copy)]
struct ToInteger {
    /// Bytes of the source and of the result lanes.
    from: u32,
    to: u32,
    signed: bool,
    /// The rounding mode if it does not come from MXCSR.
    round: FpRoundMode,
    env: FpEnv,
}

impl Builder {
    pub(super) fn convert_op(&mut self, op: &SmirOp) -> Inline<bool> {
        match &op.kind {
            OpKind::X86FpToInt {
                dst,
                src,
                elem,
                int_width,
                signed,
                round,
                suppress_exceptions,
                ..
            } => {
                let conversion = ToInteger {
                    from: elem.bytes(),
                    to: int_width.bits() / 8,
                    signed: *signed,
                    round: *round,
                    env: self.conversion_env(FpRoundMode::Dynamic, *suppress_exceptions)?,
                };
                let source = self.scalar_source(*src, conversion.from)?;
                let result = self.scalar_to_integer(conversion, source)?;
                let value = self.graph().bits(result);
                self.write_scalar(*dst, &value, *int_width)?;
            }
            OpKind::X86ScalarFpToIntSat {
                dst,
                src,
                elem,
                int_width,
                signed,
                suppress_exceptions,
            } => {
                let env = self.conversion_env(FpRoundMode::Dynamic, *suppress_exceptions)?;
                let source = self.scalar_source(*src, elem.bytes())?;
                self.check_daz_operands(FpShape::new(elem.bytes(), 1, env), &[source])?;
                let to = int_width.bits() / 8;
                let result =
                    self.graph()
                        .fp_to_x(convert_to_x(elem.bytes(), to, *signed), env, source, to);
                let value = self.graph().bits(result);
                self.write_scalar(*dst, &value, *int_width)?;
            }
            OpKind::X86PackedFpToInt {
                dst,
                src,
                mask,
                fp_elem,
                int_elem,
                signed,
                lanes,
                dst_width,
                mask_zeroing,
                zero_upper,
                round,
                suppress_exceptions,
                ..
            } => {
                let conversion = ToInteger {
                    from: fp_elem.bytes(),
                    to: int_elem.bytes(),
                    signed: *signed,
                    round: *round,
                    env: self.conversion_env(FpRoundMode::Dynamic, *suppress_exceptions)?,
                };
                let to = Destination {
                    dst: *dst,
                    merge: None,
                    lane: int_elem.bytes(),
                    lanes: u32::from(*lanes),
                    bytes: dst_width.bytes(),
                    zero_upper: *zero_upper,
                    mask: *mask,
                    zeroing: *mask_zeroing,
                };
                self.packed_to_integer(conversion, *src, &to)?;
            }
            OpKind::X86PackedFp16ToInt {
                dst,
                src,
                mask,
                int_elem,
                signed,
                lanes,
                dst_width,
                mask_zeroing,
                zero_upper,
                round,
                suppress_exceptions,
                ..
            } => {
                let conversion = ToInteger {
                    from: 2,
                    to: int_elem.bytes(),
                    signed: *signed,
                    round: *round,
                    env: self.conversion_env(FpRoundMode::Dynamic, *suppress_exceptions)?,
                };
                let to = Destination {
                    dst: *dst,
                    merge: None,
                    lane: int_elem.bytes(),
                    lanes: u32::from(*lanes),
                    bytes: dst_width.bytes(),
                    zero_upper: *zero_upper,
                    mask: *mask,
                    zeroing: *mask_zeroing,
                };
                self.packed_to_integer(conversion, *src, &to)?;
            }
            OpKind::VCvtFpToIntSat { .. } => self.saturating_to_integer(&op.kind)?,
            OpKind::X86IntToFp {
                dst,
                merge,
                src,
                elem,
                int_width,
                signed,
                round,
                suppress_exceptions,
                zero_upper,
            } => {
                let env = self.conversion_env(*round, *suppress_exceptions)?;
                let source = self.scalar_id(*src)?;
                let word = convert_from_x(int_width.bits() / 8, elem.bytes(), *signed);
                let result = self.graph().fp(word, env, &[source], elem.bytes() as u8);
                let to = scalar_destination(*dst, *merge, *elem, *zero_upper);
                let result = self.graph().piece(result);
                self.write_destination(&to, &[result])?;
            }
            OpKind::X86PackedIntToFp {
                dst,
                src,
                mask,
                int_elem,
                fp_elem,
                signed,
                lanes,
                dst_width,
                mask_zeroing,
                zero_upper,
                round,
                suppress_exceptions,
                ..
            } => {
                let env = self.conversion_env(*round, *suppress_exceptions)?;
                let to = Destination {
                    dst: *dst,
                    merge: None,
                    lane: fp_elem.bytes(),
                    lanes: u32::from(*lanes),
                    bytes: dst_width.bytes(),
                    zero_upper: *zero_upper,
                    mask: *mask,
                    zeroing: *mask_zeroing,
                };
                self.packed_from_integer(int_elem.bytes(), *signed, env, *src, &to)?;
            }
            OpKind::X86PackedIntToFp16 {
                dst,
                src,
                mask,
                int_elem,
                signed,
                lanes,
                dst_width,
                mask_zeroing,
                zero_upper,
                round,
                suppress_exceptions,
                ..
            } => {
                let env = self.conversion_env(*round, *suppress_exceptions)?;
                let to = Destination {
                    dst: *dst,
                    merge: None,
                    lane: 2,
                    lanes: u32::from(*lanes),
                    bytes: dst_width.bytes(),
                    zero_upper: *zero_upper,
                    mask: *mask,
                    zeroing: *mask_zeroing,
                };
                self.packed_from_integer(int_elem.bytes(), *signed, env, *src, &to)?;
            }
            OpKind::X86FpConvert {
                dst,
                merge,
                src,
                mask,
                from,
                to,
                mask_zeroing,
                round,
                suppress_exceptions,
                zero_upper,
            } => {
                let env = self.conversion_env(*round, *suppress_exceptions)?;
                let (from, target) = (from.bytes(), to.bytes());
                let mut source = self.scalar_source(*src, from)?;
                if let (false, Some(active)) = (env.quiet, self.active_lanes(*mask, from, 1)?[0]) {
                    source = self.graph().and(source, active);
                }
                self.check_operands(FpShape::new(from, 1, env), &[source])?;
                let result = self.graph().convert_scalar(from, target, env, source);
                if target < from {
                    self.check_results(FpShape::new(target, 1, env), &[result]);
                }
                let destination = Destination {
                    mask: *mask,
                    zeroing: *mask_zeroing,
                    ..scalar_destination(*dst, *merge, *to, *zero_upper)
                };
                let result = self.graph().piece(result);
                self.write_destination(&destination, &[result])?;
            }
            OpKind::X86PackedFpConvert {
                dst,
                src,
                mask,
                from,
                to,
                lanes,
                dst_width,
                mask_zeroing,
                zero_upper,
                round,
                suppress_exceptions,
                report_fp16_denormal,
            } => {
                let env = self.conversion_env(*round, *suppress_exceptions)?;
                let to = Destination {
                    dst: *dst,
                    merge: None,
                    lane: to.bytes(),
                    lanes: u32::from(*lanes),
                    bytes: dst_width.bytes(),
                    zero_upper: *zero_upper,
                    mask: *mask,
                    zeroing: *mask_zeroing,
                };
                let results =
                    self.convert_precision(from.bytes(), env, *src, *report_fp16_denormal, &to)?;
                self.write_destination(&to, &results)?;
            }
            OpKind::X86PackedFpConvertStore {
                addr,
                src,
                mask,
                lanes,
                round,
            } => {
                let env = self.conversion_env(*round, false)?;
                let bytes = 2 * u32::from(*lanes);
                // Describes the lanes. Nothing writes to the register.
                let to = Destination {
                    dst: *src,
                    merge: None,
                    lane: 2,
                    lanes: u32::from(*lanes),
                    bytes,
                    zero_upper: false,
                    mask: *mask,
                    zeroing: false,
                };
                let results = self.convert_precision(4, env, *src, false, &to)?;
                let data = results[..pieces(bytes)]
                    .iter()
                    .map(|piece| self.graph().register(piece))
                    .collect::<Inline<Vec<Id>>>()?;
                let mask = match mask {
                    Some(mask) => {
                        let mut conditions = self.read_scalar(*mask)?;
                        conditions[usize::from(*lanes)..].fill(Bit::Const(false));
                        Some((self.graph().scalar(&conditions)?, 2))
                    }
                    None => None,
                };
                let address = self.address(addr)?;
                self.p.stores.push(StoreAccess {
                    address,
                    bytes,
                    miss: Miss::Bytes,
                    data,
                    mask,
                });
            }
            _ => return Ok(false),
        }
        Ok(true)
    }

    // ---------------------------------------------------------------------
    // Operands
    // ---------------------------------------------------------------------

    /// The environment for a conversion. In contrast to arithmetic, a static
    /// rounding mode does not suppress the exceptions.
    fn conversion_env(&mut self, round: FpRoundMode, suppress: bool) -> Inline<FpEnv> {
        if round == FpRoundMode::RoundNearestTiesAway || self.exact_fp && !suppress {
            return Err(NoInline);
        }
        Ok(FpEnv {
            rounding: rounding_bits(round),
            quiet: suppress,
            ..FpEnv::default()
        })
    }

    /// A register with the scalar floating-point operand in its lowest lane.
    fn scalar_source(&mut self, src: VReg, lane: u32) -> Inline<Id> {
        let piece = if matches!(src, VReg::Virtual(_)) {
            let scalar = self.read_scalar(src)?;
            let bytes = self.lane_bytes(&scalar, lane)?;
            let mut piece = ZERO_PIECE;
            piece[..lane as usize].copy_from_slice(&bytes);
            piece
        } else {
            self.read_vector(src)?[0]
        };
        self.graph().register(&piece)
    }

    /// The registers with the lanes of a packed operand. Unless `env` is quiet,
    /// inactive lanes and those after the operand are zero. Only an operand of
    /// exactly 64 bits can have other values in the upper half.
    fn packed_source(
        &mut self,
        src: VReg,
        lane: u32,
        env: FpEnv,
        to: &Destination,
    ) -> Inline<Vec<Id>> {
        let bytes = (lane * to.lanes) as usize;
        let mut vector = self.read_vector(src)?;
        if !env.quiet && bytes % 16 != 0 && bytes != 8 {
            vector[bytes / 16][bytes % 16..].fill(Byte::Const(0));
        }
        let mut ids = vector[..pieces(bytes as u32)]
            .iter()
            .map(|piece| self.graph().register(piece))
            .collect::<Inline<Vec<Id>>>()?;
        if !env.quiet {
            let active = self.active_lanes(to.mask, lane, to.lanes)?;
            for (id, active) in ids.iter_mut().zip(active) {
                if let Some(active) = active {
                    *id = self.graph().and(*id, active);
                }
            }
        }
        Ok(ids)
    }

    /// The same as [`Self::check_operands`] for instructions that do not report
    /// denormal operands. Only MXCSR.DAZ matters to them.
    fn check_daz_operands(&mut self, shape: FpShape, ids: &[Id]) -> Inline<()> {
        if shape.lane == 2 {
            return Ok(());
        }
        self.check_operands(shape, ids)
    }

    /// Use the helper if any lane is greater than `limit` as an unsigned
    /// integer. This includes all negative numbers and NaNs.
    fn check_unsigned_range(&mut self, shape: FpShape, limit: u64, ids: &[Id]) {
        for id in ids {
            let limit = self.graph().splat(shape.lane, limit);
            let above = self.graph().v3s(CMHI, shape.lane, *id, limit);
            let any = self.graph().any_lane(shape, above);
            self.helper_if_nonzero(any);
        }
    }

    /// Use the helper if the magnitude of any lane is at least `limit`.
    fn check_signed_range(&mut self, shape: FpShape, limit: u64, ids: &[Id]) {
        for id in ids {
            let limit = self.graph().splat(shape.lane, limit << 1);
            let magnitude = self.graph().v3s(ADD, shape.lane, *id, *id);
            let above = self.graph().v3s(CMHS, shape.lane, magnitude, limit);
            let any = self.graph().any_lane(shape, above);
            self.helper_if_nonzero(any);
        }
    }

    // ---------------------------------------------------------------------
    // To integers
    // ---------------------------------------------------------------------

    /// Round to an integer that the conversion can represent.
    fn round_for_conversion(
        &mut self,
        c: ToInteger,
        shape: FpShape,
        source: &[Id],
    ) -> Inline<Vec<Id>> {
        self.check_daz_operands(shape, source)?;
        if !c.signed {
            self.check_unsigned_range(shape, unsigned_limit(shape.lane, c.to), source);
            return self.round_to_integral(shape, c.round, false, source);
        }
        if !self.features.frintts {
            self.check_signed_range(shape, signed_limit(shape.lane, c.to), source);
            return self.round_to_integral(shape, c.round, false, source);
        }
        let (current, toward_zero) = if c.to == 4 {
            (FRINT32X, FRINT32Z)
        } else {
            (FRINT64X, FRINT64Z)
        };
        let (word, source) = match c.round {
            FpRoundMode::Dynamic => (current, source.to_vec()),
            FpRoundMode::RoundTowardZero => (toward_zero, source.to_vec()),
            _ if !c.env.quiet => return Err(NoInline),
            mode => (
                toward_zero,
                self.round_to_integral(shape, mode, true, source)?,
            ),
        };
        Ok(source
            .iter()
            .map(|source| self.graph().fp_op(shape, word, &[*source]))
            .collect())
    }

    fn scalar_to_integer(&mut self, c: ToInteger, source: Id) -> Inline<Id> {
        let (mut from, mut source) = (c.from, source);
        if from == 2 {
            source = self.graph().convert_scalar(2, 4, c.env, source);
            from = 4;
        }
        let shape = FpShape::new(from, 1, c.env);
        let rounded = self.round_for_conversion(c, shape, &[source])?[0];
        let word = convert_to_x(from, c.to, c.signed);
        Ok(self.graph().scalar_insn(word, &[rounded], c.to as u8))
    }

    fn packed_to_integer(&mut self, c: ToInteger, src: VReg, to: &Destination) -> Inline<()> {
        let mut source = self.packed_source(src, c.from, c.env, to)?;
        let convert = if c.signed { FCVTZS } else { FCVTZU };
        let mut from = c.from;
        if (c.from, c.to) == (2, 2) {
            // The largest magnitude is 65504, so only signed results overflow.
            let shape = FpShape::new(2, to.lanes, c.env);
            if c.signed {
                self.check_signed_range(shape, 0x7800, &source);
            } else {
                self.check_unsigned_range(shape, 0x7bff, &source);
            }
            let rounded = self.round_to_integral(shape, c.round, false, &source)?;
            let results = self.graph().map_pieces(&rounded, vector_fp(convert, 2));
            return self.write_destination(to, &results);
        }
        if from == 2 {
            source = self
                .graph()
                .widen_fp(FCVTL_HALF, c.env, &source, 4 * to.lanes);
            from = 4;
        }
        let shape = FpShape::new(from, to.lanes, c.env);
        let mut rounded = self.round_for_conversion(c, shape, &source)?;
        if from < c.to {
            rounded = self.graph().widen_fp(FCVTL, c.env, &rounded, 8 * to.lanes);
        }
        let results = self
            .graph()
            .map_pieces(&rounded, vector_fp(convert, from.max(c.to)));
        let results = if from > c.to {
            low_parts(&results, 8, c.to)
        } else {
            results
        };
        self.write_destination(to, &results)
    }

    fn saturating_to_integer(&mut self, kind: &OpKind) -> Inline<()> {
        let OpKind::VCvtFpToIntSat {
            dst,
            src,
            mask,
            fp_elem,
            int_elem,
            width,
            signed,
            round,
            zeroing,
            suppress_exceptions,
            ..
        } = kind
        else {
            return Err(NoInline);
        };
        let is_bfloat = *fp_elem == X86SatFpFormat::BF16;
        let env = self.conversion_env(FpRoundMode::Dynamic, *suppress_exceptions || is_bfloat)?;
        let (from, int) = (fp_elem.bytes(), int_elem.bytes());
        // The narrow results are in lanes as wide as those of the source.
        let lane = if int == 1 { from } else { int };
        let to = Destination {
            dst: *dst,
            merge: None,
            lane,
            lanes: width.bytes() / lane,
            bytes: width.bytes(),
            zero_upper: true,
            mask: *mask,
            zeroing: *zeroing,
        };
        let convert = if *signed { FCVTZS } else { FCVTZU };
        let source = self.packed_source(*src, from, env, &to)?;
        if int != 1 {
            let shape = FpShape::new(from, to.lanes, env);
            self.check_daz_operands(shape, &source)?;
            let results = if from == int {
                let ids: Vec<Id> = source
                    .iter()
                    .map(|source| self.graph().fp_op(shape, convert, &[*source]))
                    .collect();
                self.graph().pieces(&ids)
            } else {
                self.convert_lanes(&source, (from, int), to.lanes, |graph, source| {
                    let result = graph.fp_to_x(convert_to_x(from, int, *signed), env, source, int);
                    graph.bits(result)
                })?
            };
            return self.write_destination(&to, &results);
        }

        // The limits are 127 and 255.
        let (format, source) = if is_bfloat {
            let wide = self.graph().widen_bfloat(&source);
            (4, wide)
        } else {
            (from, source)
        };
        let shape = FpShape::new(format, 16 / format, env);
        self.check_daz_operands(shape, &source)?;
        match (*signed, format) {
            (true, 2) => self.check_signed_range(shape, 0x57f0, &source),
            (true, _) => self.check_signed_range(shape, 0x42fe_0000, &source),
            (false, 2) => self.check_unsigned_range(shape, 0x5bf8, &source),
            (false, _) => self.check_unsigned_range(shape, 0x437f_0000, &source),
        }
        let rounded = self.round_to_integral(shape, *round, false, &source)?;
        let results = self
            .graph()
            .map_pieces(&rounded, vector_fp(convert, format));
        let mut results = if format > from {
            low_parts(&results, format, from)
        } else {
            results
        };
        for piece in &mut results {
            for (index, byte) in piece.iter_mut().enumerate() {
                if index % lane as usize != 0 {
                    *byte = Byte::Const(0);
                }
            }
        }
        self.write_destination(&to, &results)
    }

    /// Convert the lanes one by one. `convert` returns the result as a scalar.
    fn convert_lanes(
        &mut self,
        source: &[Id],
        (from, to): (u32, u32),
        lanes: u32,
        mut convert: impl FnMut(&mut Graph, Id) -> super::Bits,
    ) -> Inline<Vec<Piece>> {
        let mut results = vec![ZERO_PIECE; pieces(to * lanes)];
        for lane in 0..lanes {
            let position = (lane * from) as usize;
            let piece = self.graph().piece(source[position / 16]);
            let mut low = ZERO_PIECE;
            low[..from as usize]
                .copy_from_slice(&piece[position % 16..position % 16 + from as usize]);
            let source = self.graph().register(&low)?;
            let value = convert(self.graph(), source);
            let bytes = self.lane_bytes(&value, to)?;
            let position = (lane * to) as usize;
            results[position / 16][position % 16..position % 16 + to as usize]
                .copy_from_slice(&bytes);
        }
        Ok(results)
    }

    // ---------------------------------------------------------------------
    // From integers
    // ---------------------------------------------------------------------

    fn packed_from_integer(
        &mut self,
        from: u32,
        signed: bool,
        env: FpEnv,
        src: VReg,
        to: &Destination,
    ) -> Inline<()> {
        let source = self.packed_source(src, from, env, to)?;
        let convert = if signed { SCVTF } else { UCVTF };
        let results = match (from, to.lane) {
            (4, 8) => {
                let base = if signed { SSHLL } else { USHLL };
                // The shift amount is zero.
                let word = base | (32 << 16);
                let wide: Vec<Id> = (0..pieces(8 * to.lanes))
                    .map(|index| {
                        let half = if index % 2 == 0 { 0 } else { UPPER };
                        self.graph().v2(word | half, source[index / 2])
                    })
                    .collect();
                self.graph().map_pieces(&wide, vector_fp(convert, 8))
            }
            (8, 4) => self.convert_lanes(&source, (8, 4), to.lanes, |graph, source| {
                let value = graph.umov(8, source, 0);
                let result = graph.fp(convert_from_x(8, 4, signed), env, &[value], 4);
                graph.bits(result)
            })?,
            (from, to_lane) => {
                let shape = FpShape::new(from, to.lanes, env);
                let ids: Vec<Id> = source
                    .iter()
                    .map(|source| self.graph().fp_op(shape, convert, &[*source]))
                    .collect();
                match (from, to_lane) {
                    // An inexact intermediate value is so large that the result
                    // overflows for every rounding mode.
                    (4, 2) => self.graph().narrow_fp(FCVTN_HALF, env, &ids),
                    (8, 2) => self.convert_lanes(&ids, (8, 2), to.lanes, |graph, source| {
                        let result = graph.convert_scalar(8, 2, env, source);
                        graph.bits(result)
                    })?,
                    _ => self.graph().pieces(&ids),
                }
            }
        };
        self.write_destination(to, &results)
    }

    // ---------------------------------------------------------------------
    // Between floating-point formats
    // ---------------------------------------------------------------------

    /// Convert the lanes of `src` to the format of `to`.
    fn convert_precision(
        &mut self,
        from: u32,
        env: FpEnv,
        src: VReg,
        report_half_denormal: bool,
        to: &Destination,
    ) -> Inline<Vec<Piece>> {
        let source = self.packed_source(src, from, env, to)?;
        if from != 2 || report_half_denormal {
            self.check_operands(FpShape::new(from, to.lanes, env), &source)?;
        }
        let graph = self.graph();
        let results = match (from, to.lane) {
            (2, 4) => {
                let ids = graph.widen_fp(FCVTL_HALF, env, &source, 4 * to.lanes);
                graph.pieces(&ids)
            }
            (2, _) => {
                let ids = graph.widen_fp(FCVTL_HALF, env, &source, 4 * to.lanes);
                let ids = graph.widen_fp(FCVTL, env, &ids, 8 * to.lanes);
                graph.pieces(&ids)
            }
            (4, 8) => {
                let ids = graph.widen_fp(FCVTL, env, &source, 8 * to.lanes);
                graph.pieces(&ids)
            }
            (4, _) => graph.narrow_fp(FCVTN_HALF, env, &source),
            (_, 4) => graph.narrow_fp(FCVTN, env, &source),
            _ => self.convert_lanes(&source, (8, 2), to.lanes, |graph, source| {
                let result = graph.convert_scalar(8, 2, env, source);
                graph.bits(result)
            })?,
        };
        if to.lane < from {
            let ids = results
                .iter()
                .map(|piece| self.graph().register(piece))
                .collect::<Inline<Vec<Id>>>()?;
            self.check_results(FpShape::new(to.lane, 16 / to.lane, env), &ids);
        }
        Ok(results)
    }
}

/// The destination of a scalar instruction with an XMM operand.
fn scalar_destination(
    dst: VReg,
    merge: VReg,
    elem: VecElementType,
    zero_upper: bool,
) -> Destination {
    Destination {
        dst,
        merge: Some(merge),
        lane: elem.bytes(),
        lanes: 1,
        bytes: 16,
        zero_upper,
        mask: None,
        zeroing: false,
    }
}

/// The largest number of a format that truncates to an unsigned integer of `to`
/// bytes and does not exceed it with any other rounding mode.
fn unsigned_limit(from: u32, to: u32) -> u64 {
    match (from, to) {
        (4, 4) => 0x4f7f_ffff,
        (4, _) => 0x5f7f_ffff,
        (_, 4) => 0x41ef_ffff_ffe0_0000,
        _ => 0x43ef_ffff_ffff_ffff,
    }
}

/// The smallest positive number that exceeds the signed integers of `to` bytes
/// with any rounding mode. Only doubles have numbers between the largest 32-bit
/// integer and the next one.
fn signed_limit(from: u32, to: u32) -> u64 {
    match (from, to) {
        (4, 4) => 0x4f00_0000,
        (4, _) => 0x5f00_0000,
        (_, 4) => 0x41df_ffff_ffc0_0001,
        _ => 0x43e0_0000_0000_0000,
    }
}

/// `FCVTZS` or `FCVTZU` to a general-purpose register.
fn convert_to_x(from: u32, to: u32, signed: bool) -> u32 {
    let unsigned = u32::from(!signed) << 16;
    0x1e38_0000 | (u32::from(to == 8) << 31) | fp_type(from) | unsigned
}

/// `SCVTF` or `UCVTF` from a general-purpose register.
fn convert_from_x(from: u32, to: u32, signed: bool) -> u32 {
    let unsigned = u32::from(!signed) << 16;
    0x1e22_0000 | (u32::from(from == 8) << 31) | fp_type(to) | unsigned
}

/// The low `to` bytes of every `from`-byte lane, next to each other.
fn low_parts(source: &[Piece], from: u32, to: u32) -> Vec<Piece> {
    let (from, to) = (from as usize, to as usize);
    let bytes: Vec<Byte> = source
        .iter()
        .flat_map(|piece| piece.chunks_exact(from).flat_map(|lane| &lane[..to]))
        .copied()
        .collect();
    bytes
        .chunks(16)
        .map(|chunk| std::array::from_fn(|index| *chunk.get(index).unwrap_or(&Byte::Const(0))))
        .collect()
}

impl Graph {
    /// `FCVTZS` or `FCVTZU` with a general-purpose destination.
    fn fp_to_x(&mut self, word: u32, env: FpEnv, source: Id, bytes: u32) -> Id {
        let op = super::Op::FpInsn {
            word,
            tied: false,
            env,
        };
        self.add(op, &[source], super::File::X, bytes as u8)
    }

    /// `FCVT` between two formats.
    pub(super) fn convert_scalar(&mut self, from: u32, to: u32, env: FpEnv, source: Id) -> Id {
        let opcode = match to {
            2 => 0b11,
            4 => 0b00,
            _ => 0b01,
        };
        let word = 0x1e22_4000 | fp_type(from) | (opcode << 15);
        self.fp(word, env, &[source], to as u8)
    }

    /// Apply an instruction without exceptions to every register.
    fn map_pieces(&mut self, ids: &[Id], word: u32) -> Vec<Piece> {
        ids.iter()
            .map(|id| {
                let result = self.v2(word, *id);
                self.piece(result)
            })
            .collect()
    }

    /// Widen the first lanes to `bytes` bytes with `FCVTL`.
    pub(super) fn widen_fp(&mut self, word: u32, env: FpEnv, source: &[Id], bytes: u32) -> Vec<Id> {
        (0..pieces(bytes))
            .map(|index| {
                let half = if index % 2 == 0 { 0 } else { UPPER };
                self.fp(word | half, env, &[source[index / 2]], 16)
            })
            .collect()
    }

    /// Narrow all lanes with `FCVTN`.
    pub(super) fn narrow_fp(&mut self, word: u32, env: FpEnv, source: &[Id]) -> Vec<Piece> {
        source
            .chunks(2)
            .map(|pair| {
                let mut result = self.fp(word, env, &[pair[0]], 8);
                if let Some(high) = pair.get(1) {
                    result = self.fp_tied(word | UPPER, env, result, &[*high], 16);
                }
                self.piece(result)
            })
            .collect()
    }

    /// Widen BF16 lanes to single precision.
    fn widen_bfloat(&mut self, source: &[Id]) -> Vec<Id> {
        source
            .iter()
            .flat_map(|source| [0, UPPER].map(|half| (*source, half)))
            .map(|(source, half)| {
                let wide = self.v2(USHLL | (16 << 16) | half, source);
                self.shl(SHL, 4, wide, 16)
            })
            .collect()
    }
}
