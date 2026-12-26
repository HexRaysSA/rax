//! `PHMINPOSUW` with a memory operand and the instructions of SSE4a.

use std::ops::Range;

use crate::ir::flags::FlagUpdate;
use crate::ir::ops::{OpKind, SmirOp, X86Sse4aBitfieldKind};
use crate::ir::types::{
    ArchReg, Condition, OpWidth, SignExtend, SrcOperand, VReg, VecElementType, X86Reg,
};

use super::super::graph::{
    Bit, Bits, Graph, Inline, NoInline, X_AND, X_BIC, X_ORR, X_SUB, ZERO_BITS,
};
use super::{Builder, lane_bits};

/// LSLV Xd, Xn, Xm.
const LSLV: u32 = 0x9ac0_2000;
/// LSRV Xd, Xn, Xm.
const LSRV: u32 = 0x9ac0_2400;

/// Lanes of `PHMINPOSUW`.
const WORDS: usize = 8;
/// Operations of the lifter for each lane after the first one.
const LANE_OPERATIONS: usize = 6;

/// `PHMINPOSUW` of a value from memory, which the lifter compares lane by lane.
pub(super) struct WordMinimum {
    /// The operations of the comparisons.
    pub(super) operations: Range<usize>,
    source: VReg,
    /// Scalar register with the minimum and its index.
    dst: VReg,
}

impl WordMinimum {
    pub(super) fn find(ops: &[SmirOp]) -> Option<Self> {
        let start = ops
            .iter()
            .position(|op| matches!(op.kind, OpKind::ReadFlags { .. }))?;
        let operations = start..start + 6 + (WORDS - 1) * LANE_OPERATIONS;
        let [read, first, zero, lanes @ .., write, shift, combine] = ops.get(operations.clone())?
        else {
            return None;
        };
        let (
            &OpKind::ReadFlags { dst: saved },
            &OpKind::VExtractLane {
                dst: mut minimum,
                vec: source,
                lane: 0,
                elem: VecElementType::I16,
                sign: SignExtend::Zero,
            },
            &OpKind::Mov {
                dst: mut index,
                src: SrcOperand::Imm(0),
                ..
            },
            &OpKind::WriteFlags { src: restored },
        ) = (&read.kind, &first.kind, &zero.kind, &write.kind)
        else {
            return None;
        };
        for (lane, ops) in (1u8..).zip(lanes.chunks_exact(LANE_OPERATIONS)) {
            (minimum, index) = next_minimum(ops, source, lane, minimum, index)?;
        }
        let (
            &OpKind::Shl {
                dst: shifted,
                src: last_index,
                amount: SrcOperand::Imm(16),
                width: OpWidth::W64,
                flags: FlagUpdate::None,
            },
            &OpKind::Or {
                dst,
                src1,
                src2: SrcOperand::Reg(src2),
                width: OpWidth::W64,
                flags: FlagUpdate::None,
            },
        ) = (&shift.kind, &combine.kind)
        else {
            return None;
        };
        let is_minimum = restored == saved
            && last_index == index
            && src1 == minimum
            && src2 == shifted
            && matches!(dst, VReg::Virtual(_));
        is_minimum.then_some(Self {
            operations,
            source,
            dst,
        })
    }
}

/// Match the operations that compare lane `lane` of `source` with `minimum`.
/// Returns the registers with the new minimum and its index.
fn next_minimum(
    ops: &[SmirOp],
    source: VReg,
    lane: u8,
    minimum: VReg,
    index: VReg,
) -> Option<(VReg, VReg)> {
    let [extract, compare, set, value, number, position] = ops else {
        return None;
    };
    let (
        &OpKind::VExtractLane {
            dst: candidate,
            vec,
            lane: extracted,
            elem: VecElementType::I16,
            sign: SignExtend::Zero,
        },
        &OpKind::Cmp {
            src1,
            src2: SrcOperand::Reg(src2),
            width: OpWidth::W16,
        },
        &OpKind::SetCC {
            dst: replace,
            cond: Condition::Ult,
            ..
        },
        &OpKind::Mov {
            dst: candidate_index,
            src: SrcOperand::Imm(number),
            ..
        },
    ) = (&extract.kind, &compare.kind, &set.kind, &number.kind)
    else {
        return None;
    };
    // The register with `on` if the candidate is smaller and `off` otherwise.
    let selected = |op: &SmirOp, on: VReg, off: VReg| match op.kind {
        OpKind::Select {
            dst,
            cond,
            src_true,
            src_false,
            width: OpWidth::W64,
        } if cond == replace && src_true == on && src_false == off => Some(dst),
        _ => None,
    };
    let is_lane = vec == source
        && extracted == lane
        && src1 == candidate
        && src2 == minimum
        && number == i64::from(lane);
    if !is_lane {
        return None;
    }
    Some((
        selected(value, candidate, minimum)?,
        selected(position, candidate_index, index)?,
    ))
}

impl Builder {
    pub(super) fn word_minimum(&mut self, minimum: &WordMinimum) -> Inline<()> {
        let source = self.vector_ids(minimum.source, 16)?[0];
        let result = self.graph().minimum_with_index(source);
        let result = self.graph().piece(result);
        self.write_scalar(minimum.dst, &lane_bits(&result, 0, 8), OpWidth::W64)
    }

    pub(super) fn sse4a_op(&mut self, op: &SmirOp) -> Inline<bool> {
        match &op.kind {
            OpKind::X86Sse4aMovntStore { src, addr, width } => {
                let is_xmm = matches!(src, VReg::Arch(ArchReg::X86(X86Reg::Xmm(0..=15))));
                let bytes = width.bytes();
                if !is_xmm || !matches!(bytes, 4 | 8) {
                    return Err(NoInline);
                }
                let value = self.read_scalar(*src)?;
                self.store_scalar(&value, addr, bytes)?;
            }
            OpKind::X86Sse4aBitfield {
                dst,
                source,
                kind,
                length,
                index,
            } => {
                let old = self.read_scalar(*dst)?;
                let source = self.read_vector(*source)?[0];
                let low = lane_bits(&source, 0, 8);
                let result = match (length.map(usize::from), index.map(usize::from)) {
                    (Some(0), Some(index @ 0..=63)) => {
                        constant_bitfield(*kind, &old, &low, 64, index)
                    }
                    (Some(length @ 1..=63), Some(index @ 0..=63)) => {
                        constant_bitfield(*kind, &old, &low, length, index)
                    }
                    (None, None) => {
                        let controls = match kind {
                            X86Sse4aBitfieldKind::Extract => low,
                            X86Sse4aBitfieldKind::Insert => lane_bits(&source, 8, 8),
                        };
                        self.variable_bitfield(*kind, &old, &low, &controls)?
                    }
                    _ => return Err(NoInline),
                };
                let mut value = self.read_vector(*dst)?;
                let bytes = self.lane_bytes(&result, 8)?;
                value[0][..8].copy_from_slice(&bytes);
                self.write_vector(*dst, &value, false)?;
            }
            _ => return Ok(false),
        }
        Ok(true)
    }

    /// `EXTRQ` and `INSERTQ` with the length in bits 5:0 and the index in bits
    /// 13:8 of `controls`.
    fn variable_bitfield(
        &mut self,
        kind: X86Sse4aBitfieldKind,
        old: &Bits,
        source: &Bits,
        controls: &Bits,
    ) -> Inline<Bits> {
        let old = self.graph().scalar(old)?;
        let source = self.graph().scalar(source)?;
        let length = self.graph().scalar(controls)?;
        let graph = self.graph();
        // The shifts use bits 5:0 of their count, so a length of zero selects
        // all 64 bits.
        let index = graph.ubfx(length, 8, 6);
        let zero = graph.imm(0);
        let ones = graph.imm(u64::MAX);
        let unused = graph.x3(X_SUB, zero, length);
        let mask = graph.x3(LSRV, ones, unused);
        let result = match kind {
            X86Sse4aBitfieldKind::Extract => {
                let shifted = graph.x3(LSRV, old, index);
                graph.x3(X_AND, shifted, mask)
            }
            X86Sse4aBitfieldKind::Insert => {
                let field = graph.x3(X_AND, source, mask);
                let field = graph.x3(LSLV, field, index);
                let mask = graph.x3(LSLV, mask, index);
                let kept = graph.x3(X_BIC, old, mask);
                graph.x3(X_ORR, kept, field)
            }
        };
        Ok(Graph::bits(graph, result))
    }
}

/// `EXTRQ` and `INSERTQ` with immediate operands.
fn constant_bitfield(
    kind: X86Sse4aBitfieldKind,
    old: &Bits,
    source: &Bits,
    length: usize,
    index: usize,
) -> Bits {
    let mut result = ZERO_BITS;
    for (bit, result) in result.iter_mut().enumerate() {
        *result = match kind {
            X86Sse4aBitfieldKind::Extract if bit < length => {
                old.get(bit + index).copied().unwrap_or(Bit::Const(false))
            }
            X86Sse4aBitfieldKind::Extract => Bit::Const(false),
            X86Sse4aBitfieldKind::Insert if (index..index + length).contains(&bit) => {
                source[bit - index]
            }
            X86Sse4aBitfieldKind::Insert => old[bit],
        };
    }
    result
}
