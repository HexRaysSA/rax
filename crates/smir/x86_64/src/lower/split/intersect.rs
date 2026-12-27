//! `VP2INTERSECTD` and `VP2INTERSECTQ`.
//!
//! Each element of one source is compared with all elements of the other one. A
//! half of the second source takes every order of its elements in turn. The
//! results of a comparison belong to the positions of the first source, and in
//! the inverse order to those of the second one.

use super::emit::{Operand, Split, VPOR, VPXOR, Vex, compare_equal, vex, vex_w1};
use super::encoding::Evex;
use crate::LowerError;

const VPSHUFD: Vex = vex(1, 1, 0x70);
const VPERMQ: Vex = vex_w1(3, 1, 0x00);
/// `VPERMQ` order that exchanges the 128-bit lanes.
const EXCHANGE_LANES: u8 = 0x4E;

#[derive(Clone, Copy, Debug)]
pub(super) struct PairIntersection {
    element: u32,
}

pub(super) fn pair_intersection(insn: &Evex) -> Option<PairIntersection> {
    let element = insn.wide_element();
    ((insn.map, insn.pp, insn.opcode) == (2, 3, 0x68)).then_some(PairIntersection { element })
}

impl PairIntersection {
    /// Bytes of the memory operand.
    pub(super) fn memory_bytes(self, insn: &Evex) -> u32 {
        if insn.b {
            self.element
        } else {
            insn.vector_bytes()
        }
    }

    /// `VPSHUFD` orders that move every element of a 128-bit lane to every
    /// position, each with its inverse.
    fn orders(self) -> impl Iterator<Item = (u8, u8)> {
        let doublewords = self.element as u8 / 4;
        let rotation = |distance: u8| {
            (0..4).fold(0, |order, position| {
                order | ((position + distance) & 3) << (2 * position)
            })
        };
        (0..4)
            .step_by(doublewords.into())
            .map(move |distance| (rotation(distance), rotation(4 - distance)))
    }
}

impl Split<'_> {
    /// Write the masks of both sources to the two opmasks of the pair that
    /// `ModRM.reg` selects. Its lowest bit is ignored.
    pub(super) fn intersect_pair(
        &mut self,
        intersection: PairIntersection,
    ) -> Result<(), LowerError> {
        let element = intersection.element;
        self.scoped(|split| {
            let halves = split.halves();
            let second = split.second(element)?;
            let mut found = [Vec::new(), Vec::new()];
            for source in &mut found {
                for _ in 0..halves {
                    let register = split.temporary()?;
                    let zero = Operand::Register(register);
                    split.half_op(VPXOR, register, register, zero);
                    source.push(register);
                }
            }
            let [in_first, in_second] = &found;
            for half in 0..halves {
                split.scoped(|split| {
                    split.intersect_half(intersection, second[half], in_first, in_second[half])
                })?;
            }
            for (number, lanes) in found.iter().enumerate() {
                split.insn.extension = split.insn.extension & !1 | number as u8;
                split.collect(element, lanes)?;
            }
            Ok(())
        })
    }

    /// Compare half `second` with the first source. Add the matches to
    /// `in_first`, the halves of its mask, and to `in_second`.
    fn intersect_half(
        &mut self,
        intersection: PairIntersection,
        second: Operand,
        in_first: &[u8],
        in_second: u8,
    ) -> Result<(), LowerError> {
        let ordered = self.temporary()?;
        let matches = self.temporary()?;
        let equal = self.temporary()?;
        let lane_orders = if self.long() { 2 } else { 1 };
        for lane_order in 0..lane_orders {
            let (source, collected) = if lane_order == 0 {
                (second, in_second)
            } else {
                let exchanged = self.temporary()?;
                let order = Some(EXCHANGE_LANES);
                self.op(VPERMQ, true, exchanged, 0, second, order);
                let collected = self.temporary()?;
                let zero = Operand::Register(collected);
                self.half_op(VPXOR, collected, collected, zero);
                (Operand::Register(exchanged), collected)
            };
            for (order, inverse) in intersection.orders() {
                self.half_op_imm(VPSHUFD, ordered, 0, source, order);
                self.half_op(VPXOR, matches, matches, Operand::Register(matches));
                for (half, &register) in in_first.iter().enumerate() {
                    let first = self.first(half);
                    self.half_op(compare_equal(intersection.element), equal, ordered, first);
                    self.half_op(VPOR, register, register, Operand::Register(equal));
                    self.half_op(VPOR, matches, matches, Operand::Register(equal));
                }
                self.half_op_imm(VPSHUFD, matches, 0, Operand::Register(matches), inverse);
                self.half_op(VPOR, collected, collected, Operand::Register(matches));
            }
            if lane_order != 0 {
                let source = Operand::Register(collected);
                self.op(VPERMQ, true, collected, 0, source, Some(EXCHANGE_LANES));
                self.half_op(VPOR, in_second, in_second, source);
            }
        }
        Ok(())
    }
}
