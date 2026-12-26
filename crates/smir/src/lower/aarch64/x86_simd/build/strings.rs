//! `PCMPESTRI`, `PCMPESTRM`, `PCMPISTRI` and `PCMPISTRM`.
//!
//! All intermediate results of the comparison are lane masks of the second
//! operand. Elements after the end of a string are described by a mask as well.

use crate::ir::ops::{OpKind, SmirOp, X86PackedStringKind};
use crate::ir::types::{OpWidth, VReg};

use super::super::encoding::{BIC, CMEQ, CMEQ_ZERO, CMGE, CMHS, EOR, UQXTN};
use super::super::graph::{
    Bit, Byte, Graph, Id, Inline, NoInline, X_ADD, X_EOR, X_ORR, X_SUB, ZERO_BITS, ZERO_PIECE,
};
use super::{Builder, Flags};

/// `RBIT Xd, Xn` and `CLZ Xd, Xn`.
const X_RBIT: u32 = 0xdac0_0000;
const X_CLZ: u32 = 0xdac0_1000;
/// Shift field for an operand `Xm, LSR #6`.
const LSR_6: u32 = 1 << 22 | 6 << 10;
/// Shift field for an operand `Xm, ASR #63`.
const ASR_63: u32 = 2 << 22 | 63 << 10;

/// How the elements are compared.
#[derive(Clone, Copy)]
struct Comparison {
    /// Bytes of an element.
    lane: u32,
    is_signed: bool,
    /// The strings end at the first element that is zero.
    is_implicit: bool,
}

impl Comparison {
    fn lanes(self) -> u32 {
        16 / self.lane
    }
}

/// An operand and the mask of the elements after its end.
#[derive(Clone, Copy)]
struct Text {
    value: Id,
    ended: Id,
}

impl Builder {
    pub(super) fn string_op(&mut self, op: &SmirOp) -> Inline<bool> {
        let OpKind::X86PackedStringCompare {
            dst,
            src1,
            src2,
            len1,
            len2,
            length_width,
            kind,
            imm,
            zero_upper,
        } = &op.kind
        else {
            return Ok(false);
        };
        let comparison = Comparison {
            lane: 1 + u32::from(imm & 1),
            is_signed: imm & 2 != 0,
            is_implicit: !kind.is_explicit(),
        };
        let first = self.text(comparison, *src1, *len1, *length_width)?;
        let second = self.text(comparison, *src2, *len2, *length_width)?;
        let graph = self.graph();
        let mut result = match imm >> 2 & 3 {
            0 => graph.equal_any(comparison, first, second),
            1 => graph.in_ranges(comparison, first, second),
            2 => graph.equal_each(comparison, first, second),
            _ => graph.equal_ordered(comparison, first, second),
        };
        result = match imm >> 4 & 3 {
            1 => graph.not(result),
            3 => {
                let difference = graph.bitwise(EOR, result, second.ended);
                graph.not(difference)
            }
            _ => result,
        };
        let mut bits = ZERO_BITS;
        for lane in 0..comparison.lanes() {
            bits[lane as usize] = Bit::Of(result, (8 * comparison.lane * (lane + 1) - 1) as u8);
        }
        let bits = self.graph().scalar(&bits)?;
        self.write_string_result(*dst, *kind, *imm, *zero_upper, result, bits)?;

        let graph = self.graph();
        // Bit 16 of the sum is set unless the result is zero.
        let carry = graph.imm(0xffff);
        let carry = graph.x3(X_ADD, bits, carry);
        self.flags = Flags::Known([
            Bit::Of(carry, 16),
            Bit::Const(false),
            Bit::Const(false),
            Bit::Of(second.ended, 127),
            Bit::Of(first.ended, 127),
            Bit::Of(bits, 0),
        ]);
        Ok(true)
    }

    fn write_string_result(
        &mut self,
        dst: VReg,
        kind: X86PackedStringKind,
        imm: u8,
        zero_upper: bool,
        lanes: Id,
        bits: Id,
    ) -> Inline<()> {
        let selects_last = imm & 0x40 != 0;
        if kind.returns_mask() {
            let mut value = [ZERO_PIECE; 4];
            if selects_last {
                value[0] = self.graph().piece(lanes);
            } else {
                value[0][0] = Byte::Of(bits, 0);
                value[0][1] = Byte::Of(bits, 1);
            }
            return self.write_vector(dst, &value, !zero_upper);
        }
        let lanes = if imm & 1 != 0 { 8 } else { 16 };
        let graph = self.graph();
        let index = if selects_last {
            // CLZ is 64 for zero, which selects the number of lanes.
            let zeros = graph.scalar_insn(X_CLZ, &[bits], 1);
            let highest = graph.imm(63);
            let index = graph.x3(X_SUB, highest, zeros);
            let index = graph.x3(X_ADD | LSR_6, index, zeros);
            let is_zero = graph.ubfx(zeros, 6, 1);
            let shift = u64::from(lanes as u32).trailing_zeros();
            graph.x3(X_ADD | (shift << 10), index, is_zero)
        } else {
            let end = graph.imm(1 << lanes);
            let bits = graph.x3(X_ORR, bits, end);
            let reversed = graph.scalar_insn(X_RBIT, &[bits], 8);
            graph.scalar_insn(X_CLZ, &[reversed], 1)
        };
        let index = self.graph().bits(index);
        self.write_scalar(dst, &index, OpWidth::W64)
    }

    fn text(
        &mut self,
        comparison: Comparison,
        value: VReg,
        length: Option<VReg>,
        width: OpWidth,
    ) -> Inline<Text> {
        let value = self.vector_ids(value, 16)?[0];
        let Some(length) = length else {
            if !comparison.is_implicit {
                return Err(NoInline);
            }
            let ended = self.graph().after_zero(comparison, value);
            return Ok(Text { value, ended });
        };
        let length = self.scalar_id(length)?;
        let graph = self.graph();
        let length = match width {
            OpWidth::W32 => graph.sbfx(length, 0, 32),
            OpWidth::W64 => length,
            _ => return Err(NoInline),
        };
        let signs = graph.x3(X_EOR | ASR_63, length, length);
        let magnitude = graph.x3(X_SUB | ASR_63, signs, length);
        // Saturate to a byte.
        let mut count = graph.duplicate(8, magnitude, 0);
        for size in [2, 1, 0] {
            count = graph.narrow(UQXTN | size << 22, count);
        }
        let count = graph.duplicate(1, count, 0);
        let numbers = graph.constant(std::array::from_fn(|byte| {
            (byte as u32 / comparison.lane) as u8
        }));
        let ended = graph.v3s(CMHS, 1, numbers, count);
        graph.set_mask_lane(ended, comparison.lane as u8);
        Ok(Text { value, ended })
    }
}

impl Graph {
    /// Lanes from the first one that is zero on.
    fn after_zero(&mut self, comparison: Comparison, value: Id) -> Id {
        let lane = comparison.lane;
        let zero = self.zero();
        let mut ended = self.v2s(CMEQ_ZERO, lane, value);
        let mut distance = lane;
        while distance < 16 {
            let below = self.extract(zero, ended, 16 - distance);
            ended = self.orr(ended, below);
            distance *= 2;
        }
        self.set_mask_lane(ended, lane as u8);
        ended
    }

    /// Copies of lane `index` of a mask.
    fn copies_of_mask(&mut self, comparison: Comparison, mask: Id, index: u32) -> Id {
        let copies = self.duplicate(comparison.lane, mask, index);
        self.set_mask_lane(copies, comparison.lane as u8);
        copies
    }

    /// Lanes of `second` that are equal to any lane of `first`.
    fn equal_any(&mut self, comparison: Comparison, first: Text, second: Text) -> Id {
        let lane = comparison.lane;
        // Replace the elements after the end by one that cannot give a wrong
        // result. Zero is not a part of a string with an implicit length.
        let set = if comparison.is_implicit {
            self.bitwise(BIC, first.value, first.ended)
        } else {
            let start = self.duplicate(lane, first.value, 0);
            self.select(first.ended, start, first.value)
        };
        let mut found = None;
        for index in 0..comparison.lanes() {
            let element = self.duplicate(lane, set, index);
            let equal = self.v3s(CMEQ, lane, second.value, element);
            found = Some(match found {
                None => equal,
                Some(found) => self.orr(found, equal),
            });
        }
        let mut found = found.unwrap_or_else(|| self.zero());
        if !comparison.is_implicit {
            let is_empty = self.copies_of_mask(comparison, first.ended, 0);
            found = self.bitwise(BIC, found, is_empty);
        }
        self.bitwise(BIC, found, second.ended)
    }

    /// Lanes of `second` between the lanes of any pair of `first`.
    fn in_ranges(&mut self, comparison: Comparison, first: Text, second: Text) -> Id {
        let lane = comparison.lane;
        let not_below = if comparison.is_signed { CMGE } else { CMHS };
        let mut found = None;
        for index in (0..comparison.lanes()).step_by(2) {
            let lowest = self.duplicate(lane, first.value, index);
            let highest = self.duplicate(lane, first.value, index + 1);
            let above = self.v3s(not_below, lane, second.value, lowest);
            let below = self.v3s(not_below, lane, highest, second.value);
            let inside = self.and(above, below);
            let has_ended = self.copies_of_mask(comparison, first.ended, index + 1);
            let inside = self.bitwise(BIC, inside, has_ended);
            found = Some(match found {
                None => inside,
                Some(found) => self.orr(found, inside),
            });
        }
        let found = found.unwrap_or_else(|| self.zero());
        self.bitwise(BIC, found, second.ended)
    }

    /// Lanes that are equal or after the end of both operands.
    fn equal_each(&mut self, comparison: Comparison, first: Text, second: Text) -> Id {
        let equal = self.v3s(CMEQ, comparison.lane, first.value, second.value);
        let either = self.orr(first.ended, second.ended);
        let equal = self.bitwise(BIC, equal, either);
        let both = self.and(first.ended, second.ended);
        self.orr(equal, both)
    }

    /// Lanes of `second` at which `first` starts. The part of `first` that does
    /// not fit into the register is not compared.
    fn equal_ordered(&mut self, comparison: Comparison, first: Text, second: Text) -> Id {
        let lane = comparison.lane;
        let zero = self.zero();
        let mut matching = None;
        for index in 0..comparison.lanes() {
            let element = self.duplicate(lane, first.value, index);
            let mut candidates = second;
            let mut outside = None;
            if index != 0 {
                let distance = index * lane;
                candidates.value = self.extract(second.value, zero, distance);
                candidates.ended = self.extract(second.ended, zero, distance);
                self.set_mask_lane(candidates.ended, lane as u8);
                let mut lanes = [0; 16];
                lanes[16 - distance as usize..].fill(0xff);
                outside = Some(self.constant(lanes));
            }
            let equal = self.v3s(CMEQ, lane, candidates.value, element);
            let mut passes = self.bitwise(BIC, equal, candidates.ended);
            if let Some(outside) = outside {
                passes = self.orr(passes, outside);
            }
            let has_ended = self.copies_of_mask(comparison, first.ended, index);
            passes = self.orr(passes, has_ended);
            matching = Some(match matching {
                None => passes,
                Some(matching) => self.and(matching, passes),
            });
        }
        matching.unwrap_or_else(|| self.ones())
    }
}
