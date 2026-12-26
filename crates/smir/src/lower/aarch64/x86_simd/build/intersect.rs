//! `VP2INTERSECT` with 512-bit vectors.
//!
//! The lifter compares each element of the first operand with all elements of
//! the second one and uses the result for both masks. With 512-bit vectors that
//! is more pending results than there are registers. The code here computes each
//! mask on its own, which takes twice the comparisons but few registers.

use std::ops::Range;

use crate::ir::ops::{OpKind, SmirOp};
use crate::ir::types::{OpWidth, SignExtend, SrcOperand, VReg, VecCmpCond};

use super::super::encoding::{CMEQ, UZP1};
use super::super::graph::{Graph, Id, Inline, NoInline, ZERO_BITS};
use super::Builder;

const VECTOR_BYTES: u32 = 64;

/// The comparisons of one instruction.
pub(super) struct PairIntersection {
    /// The operations between the operands and the moves to the mask registers.
    pub(super) operations: Range<usize>,
    /// The operands, and the registers with their masks.
    operands: [VReg; 2],
    masks: [VReg; 2],
    lane: u32,
}

impl PairIntersection {
    pub(super) fn find(ops: &[SmirOp]) -> Option<Self> {
        let start = ops
            .iter()
            .position(|op| matches!(op.kind, OpKind::VExtractLane { .. }))?;
        let end = ops.len().checked_sub(2)?;
        let (
            &OpKind::Mov {
                src: SrcOperand::Reg(first_mask),
                ..
            },
            &OpKind::Mov {
                src: SrcOperand::Reg(second_mask),
                ..
            },
        ) = (&ops[end].kind, &ops[end + 1].kind)
        else {
            return None;
        };
        let OpKind::VExtractLane {
            vec: first, elem, ..
        } = ops[start].kind
        else {
            return None;
        };
        let OpKind::VCmp { src2: second, .. } = ops.get(start + 2)?.kind else {
            return None;
        };
        let lane = elem.bytes();
        let lanes = (VECTOR_BYTES / lane) as usize;
        let comparisons = ops.get(start..end)?;
        if !matches!(lane, 4 | 8) || comparisons.len() % lanes != 0 {
            return None;
        }
        let intersection = Self {
            operations: start..end,
            operands: [first, second],
            masks: [first_mask, second_mask],
            lane,
        };
        comparisons
            .chunks_exact(comparisons.len() / lanes)
            .enumerate()
            .all(|(index, ops)| intersection.has_lane(index, lanes, ops))
            .then_some(intersection)
    }

    /// Whether `ops` compare lane `index` of the first operand.
    fn has_lane(&self, index: usize, lanes: usize, ops: &[SmirOp]) -> bool {
        let [
            extract,
            broadcast,
            compare,
            ..,
            bit,
            select,
            first_or,
            second_or,
        ] = ops
        else {
            return false;
        };
        let (
            &OpKind::VExtractLane {
                dst: element,
                vec,
                lane,
                elem,
                sign: SignExtend::Zero,
            },
            &OpKind::VBroadcast {
                dst: copies,
                scalar,
                lanes: broadcast_lanes,
                ..
            },
            &OpKind::VCmp {
                src1,
                src2,
                cond: VecCmpCond::Eq,
                lanes: compared_lanes,
                ..
            },
            &OpKind::Mov {
                dst: bit,
                src: SrcOperand::Imm(value),
                ..
            },
            &OpKind::Select {
                dst: selected,
                src_true,
                ..
            },
        ) = (
            &extract.kind,
            &broadcast.kind,
            &compare.kind,
            &bit.kind,
            &select.kind,
        )
        else {
            return false;
        };
        let is_union = |op: &SmirOp, mask: VReg| match op.kind {
            OpKind::Or { dst, src1, .. } => dst == mask && src1 == mask,
            _ => false,
        };
        let adds_bit = matches!(
            first_or.kind,
            OpKind::Or { src2: SrcOperand::Reg(added), .. } if added == selected
        );
        vec == self.operands[0]
            && usize::from(lane) == index
            && elem.bytes() == self.lane
            && scalar == element
            && src1 == copies
            && src2 == self.operands[1]
            && [broadcast_lanes, compared_lanes].map(usize::from) == [lanes; 2]
            && value == 1 << index
            && src_true == bit
            && adds_bit
            && is_union(first_or, self.masks[0])
            && is_union(second_or, self.masks[1])
    }
}

impl Builder {
    pub(super) fn pair_intersection(&mut self, pair: &PairIntersection) -> Inline<()> {
        let first = self.vector_ids(pair.operands[0], VECTOR_BYTES)?;
        let second = self.vector_ids(pair.operands[1], VECTOR_BYTES)?;
        for (mask, operands) in pair
            .masks
            .into_iter()
            .zip([(&first, &second), (&second, &first)])
        {
            let found = self
                .graph()
                .found_elements(operands.0, operands.1, pair.lane)
                .ok_or(NoInline)?;
            let found = self.graph().piece(found);
            let step = pair.lane as usize / 4;
            let mut value = ZERO_BITS;
            for (index, bit) in value[..16 / step].iter_mut().enumerate() {
                *bit = Graph::bit_of_byte(found[index * step], 7);
            }
            self.write_scalar(mask, &value, OpWidth::W64)?;
        }
        Ok(())
    }
}

impl Graph {
    /// Whether each element of `values` occurs in `set`, as a mask with lanes of a
    /// quarter of the element size.
    fn found_elements(&mut self, values: &[Id], set: &[Id], lane: u32) -> Option<Id> {
        let mut found = None;
        for index in 0..VECTOR_BYTES / lane {
            let source = set[(index * lane / 16) as usize];
            let member = self.duplicate(lane, source, index % (16 / lane));
            let mut equal: Vec<Id> = values
                .iter()
                .map(|value| self.v3s(CMEQ, lane, *value, member))
                .collect();
            for narrow in [lane / 2, lane / 4] {
                equal = equal
                    .chunks_exact(2)
                    .map(|pair| self.v3s(UZP1, narrow, pair[0], pair[1]))
                    .collect();
            }
            let equal = *equal.first()?;
            self.set_mask_lane(equal, (lane / 4) as u8);
            found = Some(match found {
                None => equal,
                Some(found) => self.orr(found, equal),
            });
        }
        found
    }
}
