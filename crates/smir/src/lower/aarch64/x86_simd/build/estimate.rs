//! `VRCP14` and `VRSQRT14`, and `VRCPPH` and `VRSQRTPH`, which round their
//! estimates.
//!
//! Both instructions divide the significand into 64 segments, with 32 of them
//! for each parity of the exponent in the case of the square root, and evaluate
//! a linear function in each. The runtime provides the coefficients in the
//! table that [`X86A64ExtState::estimate_table`] points to. With the distance d
//! of the operand from the center of its segment, the 17-bit significand of the
//! result is (128 * offset - slope * d) >> 9.
//!
//! [`X86A64ExtState::estimate_table`]: crate::abi::aarch64::x86_guest::X86A64ExtState::estimate_table

use crate::abi::aarch64::x86_guest::X86A64ExtState;
use crate::ir::ops::{OpKind, SmirOp};
use crate::ir::types::{VReg, VecElementType};

use super::super::encoding::{ADD, CMEQ, FCVTL_HALF, FCVTN_HALF, MLS, SHL, SUB, USHR};
use super::super::graph::{Byte, Graph, Id, Inline, ZERO_BITS, ZERO_PIECE};
use super::Builder;
use super::special::{ESTIMATE, Format, Lanes};

/// Bits of the operand that select an entry of the table.
const INDEX_BITS: u32 = 6;

/// The function to estimate.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Estimate {
    Reciprocal,
    ReciprocalRoot,
}

impl Estimate {
    /// Number of fraction bits in the index. The index of the square root also
    /// has the lowest bit of the exponent.
    fn segment_bits(self) -> u32 {
        match self {
            Self::Reciprocal => INDEX_BITS,
            Self::ReciprocalRoot => INDEX_BITS - 1,
        }
    }
}

impl Builder {
    pub(super) fn estimate_op(&mut self, op: &SmirOp) -> Inline<bool> {
        let (estimate, dst, merge, src, lanes) = match &op.kind {
            OpKind::X86Recip14 {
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
                (Estimate::Reciprocal, *dst, *merge, *src, lanes)
            }
            OpKind::X86Rsqrt14 {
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
                (Estimate::ReciprocalRoot, *dst, *merge, *src, lanes)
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
                let estimate = match &op.kind {
                    OpKind::X86RecipFp16 { .. } => Estimate::Reciprocal,
                    _ => Estimate::ReciprocalRoot,
                };
                let lanes = Lanes {
                    elem: VecElementType::F16,
                    count: *lanes,
                    width: *width,
                    mask: *mask,
                    zeroing: *mask_zeroing,
                };
                self.estimate_half_lanes(estimate, *dst, *merge, *src, lanes)?;
                return Ok(true);
            }
            _ => return Ok(false),
        };
        self.estimate_lanes(estimate, dst, merge, src, lanes)?;
        Ok(true)
    }

    /// `VRCPPH` and `VRSQRTPH`, which round the FP32 estimate to FP16. The one of
    /// a finite number that is not zero is a normal FP32 number.
    fn estimate_half_lanes(
        &mut self,
        estimate: Estimate,
        dst: VReg,
        merge: Option<VReg>,
        src: VReg,
        lanes: Lanes,
    ) -> Inline<()> {
        let source = self.vector_ids(src, lanes.bytes())?;
        self.check_lanes(lanes, |graph, piece| {
            let half = Format::new(lanes.elem.bytes());
            let outside = graph.is_outside(half, source[piece], 1, None, false);
            match estimate {
                Estimate::Reciprocal => outside,
                Estimate::ReciprocalRoot => graph.orr(outside, source[piece]),
            }
        })?;
        let single = Format::new(4);
        let graph = self.graph();
        let wide = graph.widen_fp(FCVTL_HALF, ESTIMATE, &source, 2 * lanes.bytes());
        let mut estimates = Vec::new();
        for (piece, wide) in (0u32..).zip(wide) {
            let count = (u32::from(lanes.count) - 4 * piece).min(4);
            let result = graph.estimate(estimate, single, wide, count)?;
            // The estimate has 17 significant bits. One more bit behind them only
            // decides ties, which the CPU rounds away from zero.
            let last_bit = graph.splat(single.lane, 1);
            estimates.push(graph.orr(result, last_bit));
        }
        let results = graph.narrow_fp(FCVTN_HALF, ESTIMATE, &estimates);
        self.write_destination(&lanes.destination(dst, merge), &results)
    }

    fn estimate_lanes(
        &mut self,
        estimate: Estimate,
        dst: VReg,
        merge: Option<VReg>,
        src: VReg,
        lanes: Lanes,
    ) -> Inline<()> {
        let format = Format::new(lanes.elem.bytes());
        let source = self.vector_ids(src, lanes.bytes())?;
        // The helper handles special operands and denormal results.
        let lowest = format.smallest_normal();
        self.check_lanes(lanes, |graph, piece| match estimate {
            Estimate::Reciprocal => {
                let highest = format.power(format.bias as i64 - 1);
                graph.is_outside(format, source[piece], lowest, Some(highest), false)
            }
            Estimate::ReciprocalRoot => {
                let outside = graph.is_outside(format, source[piece], lowest, None, false);
                graph.orr(outside, source[piece])
            }
        })?;
        let per_piece = 16 / format.lane;
        let mut results = Vec::new();
        for (piece, source) in (0u32..).zip(&source) {
            let count = (u32::from(lanes.count) - piece * per_piece).min(per_piece);
            results.push(self.graph().estimate(estimate, format, *source, count)?);
        }
        let results = self.graph().pieces(&results);
        self.write_destination(&lanes.destination(dst, merge), &results)
    }
}

impl Graph {
    /// Estimates for the first `count` lanes of `source`, which are normal
    /// numbers with a normal result.
    fn estimate(
        &mut self,
        estimate: Estimate,
        format: Format,
        source: Id,
        count: u32,
    ) -> Inline<Id> {
        let lane = format.lane;
        let entries = self.estimate_entries(estimate, format, source, count)?;
        let low = self.splat(lane, 0x3ff);
        let slope = self.and(entries, low);
        let offset = self.shr(USHR, 4, entries, 10);
        let offset = self.shl(SHL, 4, offset, 7);

        // The ten bits after those of the segment are the position in it.
        let position_bits = estimate.segment_bits() + 10;
        let position = self.shr(USHR, lane, source, format.fraction_bits - position_bits);
        let position = self.and(position, low);
        let center = self.splat(lane, 512);
        let distance = self.v3s(SUB, 4, position, center);
        let sum = self.tied_s(MLS, 4, offset, &[slope, distance]);
        let significand = self.shr(USHR, 4, sum, 9);

        // The result for a power of two, or of four for the square root, is
        // exact. It has the significand two in the segment of the largest
        // results.
        let one = format.smallest_normal();
        let (relevant, exact) = match estimate {
            Estimate::Reciprocal => (one - 1, 0),
            Estimate::ReciprocalRoot => (2 * one - 1, one),
        };
        let relevant = self.splat(lane, relevant);
        let relevant = self.and(source, relevant);
        let exact = self.splat(lane, exact);
        let is_exact = self.v3s(CMEQ, lane, relevant, exact);
        let two = self.splat(lane, 2 << 16);
        let significand = self.select(is_exact, two, significand);
        let hidden = self.splat(lane, 1 << 16);
        let fraction = self.v3s(SUB, lane, significand, hidden);
        let fraction = self.shl(SHL, lane, fraction, format.fraction_bits - 16);

        let exponents = self.splat(lane, format.infinity());
        let bias = format.bias;
        let (exponent, largest) = match estimate {
            Estimate::Reciprocal => (source, 2 * bias - 1),
            Estimate::ReciprocalRoot => {
                let one = self.splat(lane, one);
                let next = self.v3s(ADD, lane, source, one);
                let half = self.shr(USHR, lane, next, 1);
                (half, bias - 1 + bias.div_ceil(2))
            }
        };
        let exponent = self.and(exponent, exponents);
        let largest = self.splat(lane, largest << format.fraction_bits);
        let exponent = self.v3s(SUB, lane, largest, exponent);
        let magnitude = self.v3s(ADD, lane, exponent, fraction);
        if estimate == Estimate::ReciprocalRoot {
            return Ok(magnitude);
        }
        let sign = self.splat(lane, format.sign());
        let sign = self.and(source, sign);
        Ok(self.orr(magnitude, sign))
    }

    /// The table entries for the lanes of `source`, zero-extended.
    fn estimate_entries(
        &mut self,
        estimate: Estimate,
        format: Format,
        source: Id,
        count: u32,
    ) -> Inline<Id> {
        let bytes = self.piece(source);
        let first_entry = match estimate {
            Estimate::Reciprocal => 0,
            Estimate::ReciprocalRoot => X86A64ExtState::ESTIMATE_ROOT_ENTRY,
        };
        let mut entries = ZERO_PIECE;
        for lane in 0..count {
            let start = 8 * format.lane * lane + format.fraction_bits - estimate.segment_bits();
            let mut index = ZERO_BITS;
            for (bit, value) in (start..).zip(&mut index[..INDEX_BITS as usize]) {
                *value = Self::bit_of_byte(bytes[bit as usize / 8], (bit % 8) as u8);
            }
            let index = self.scalar(&index)?;
            let entry = self.linear_estimate(first_entry, index);
            let first = (format.lane * lane) as usize;
            for (from, byte) in (0u8..4).zip(&mut entries[first..]) {
                *byte = Byte::Of(entry, from);
            }
        }
        self.register(&entries)
    }
}
