//! `VPCOMPRESS*`, `VCOMPRESS*`, `VPEXPAND*` and `VEXPAND*`.

use super::emit::{
    HALF, Operand, Split, VMOVDQU_LOAD, VMOVDQU_STORE, VPAND, VPANDN, VPOR, VPSHUFB, VPXOR, Vex,
    compare_equal, constant, memory_operand, vex,
};
use super::encoding::Evex;
use super::lanes::byte_order;
use crate::LowerError;

const VPADDB: Vex = vex(1, 1, 0xFC);
const VPSUBB: Vex = vex(1, 1, 0xF8);
const VPALIGNR: Vex = vex(3, 1, 0x0F);
const VPERM2I128: Vex = vex(3, 1, 0x46);
/// Shift of 128-bit lanes by bytes.
const SHIFT_LANES: Vex = vex(1, 1, 0x73);
const LEFT: u8 = 7;

/// Bit of a distance that marks a selected element.
const SELECTED: u64 = 0x80;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Compression {
    /// Spread the lowest elements to the selected positions instead of
    /// gathering the selected elements.
    expand: bool,
    /// Bytes per element.
    element: u32,
}

/// Compression of `insn`, whose destination is `ModRM.rm` unless it expands.
pub(super) fn compression(insn: &Evex) -> Option<Compression> {
    if (insn.map, insn.pp) != (2, 1) {
        return None;
    }
    let wide = insn.wide_element();
    let (expand, element) = match insn.opcode {
        0x62 => (true, wide / 4),
        0x63 => (false, wide / 4),
        0x88 | 0x89 => (true, wide),
        0x8A | 0x8B => (false, wide),
        _ => return None,
    };
    Some(Compression { expand, element })
}

impl Compression {
    pub(super) fn writes_operand(self) -> bool {
        !self.expand
    }
}

impl Split<'_> {
    pub(super) fn compress(&mut self, compression: Compression) -> Result<(), LowerError> {
        let Compression { expand, element } = compression;
        if self.insn.mask == 0 {
            return self.copy_vector(expand, element);
        }
        if expand {
            self.expand(element)
        } else {
            self.gather_selected(element)
        }
    }

    /// Without a writemask, both instructions copy the vector.
    fn copy_vector(&mut self, expand: bool, element: u32) -> Result<(), LowerError> {
        if !expand && self.insn.memory {
            return self.stage_register();
        }
        let mut source = self.second(element)?;
        if !expand {
            let register = self.insn.reg;
            source = [self.half(register, 0), self.half(register, 1)];
            self.insn.reg = self.insn.rm;
        }
        self.each_half(element, |split, half| {
            let value = split.temporary()?;
            split.half_op(VMOVDQU_LOAD, value, 0, source[half]);
            Ok(value)
        })
    }

    fn expand(&mut self, element: u32) -> Result<(), LowerError> {
        let source = self.second(element)?;
        let halves = self.halves();
        self.scoped(|split| {
            let mut positions = Vec::with_capacity(halves);
            for half in 0..halves {
                positions.push(split.expand_mask(split.insn.mask, half, element)?);
            }
            split.count_below(element, &positions)?;
            let mut values = Vec::with_capacity(halves);
            for &positions in &positions {
                let value = split.temporary()?;
                split.look_up_elements(element, positions, &source[..halves], value)?;
                values.push(value);
            }
            for (half, value) in values.into_iter().enumerate() {
                split.commit(half, value, element)?;
            }
            Ok(())
        })?;
        self.clear_above(self.insn.reg)
    }

    /// Replace the masks of all halves by the number of selected elements below
    /// every element, in its lowest byte.
    fn count_below(&mut self, element: u32, masks: &[u8]) -> Result<(), LowerError> {
        let register = Operand::Register;
        let last = byte_order(|byte| (16 - element + byte % element) as u8);
        self.scoped(|split| {
            let moved = split.temporary()?;
            let mut previous = None;
            for &counts in masks {
                split.half_op(VPAND, counts, counts, constant(element, |_| 1));
                let sums = split.temporary()?;
                split.half_op(VMOVDQU_LOAD, sums, 0, register(counts));
                let mut distance = element;
                while distance < 16 {
                    let bytes = distance as u8;
                    split.half_op_imm(SHIFT_LANES, LEFT, moved, register(sums), bytes);
                    split.half_op(VPADDB, sums, sums, register(moved));
                    distance *= 2;
                }
                // The totals of the lower lane and of the lower half.
                let long = split.long().then_some((sums, 0x08));
                for (total, lanes) in long.into_iter().chain(previous) {
                    split.op(VPERM2I128, true, moved, total, register(total), Some(lanes));
                    split.op(VPSHUFB, true, moved, moved, last, None);
                    split.op(VPADDB, true, sums, sums, register(moved), None);
                }
                split.half_op(VPSUBB, counts, sums, register(counts));
                previous = Some((sums, 0x11));
            }
            Ok(())
        })
    }

    /// Move every selected element down by the number of unselected elements
    /// below it, one bit of this distance at a time. Elements that take the
    /// lower steps first never meet.
    fn gather_selected(&mut self, element: u32) -> Result<(), LowerError> {
        let register = Operand::Register;
        let halves = self.halves();
        let lanes = HALF as u32 / element;
        let source = self.insn.reg;
        let mut values = Vec::with_capacity(halves);
        let mut distances = Vec::with_capacity(halves);
        self.scoped(|split| {
            // These temporaries come first, so that the scope of the counts can
            // end before the network.
            for _ in 0..halves {
                values.push(split.temporary()?);
                distances.push(split.temporary()?);
            }
            split.scoped(|split| {
                let mut counts = Vec::with_capacity(halves);
                for (half, &value) in values.iter().enumerate() {
                    let mask = split.expand_mask(split.insn.mask, half, element)?;
                    split.half_op(VPAND, value, mask, split.half(source, half));
                    split.half_op(VMOVDQU_LOAD, distances[half], 0, register(mask));
                    counts.push(mask);
                }
                split.count_below(element, &counts)?;
                for (half, &distance) in distances.iter().enumerate() {
                    let first = half as u32 * lanes;
                    let index = constant(element, |lane| u64::from(first + lane));
                    let unselected = split.temporary()?;
                    split.half_op(VMOVDQU_LOAD, unselected, 0, index);
                    split.half_op(VPSUBB, unselected, unselected, register(counts[half]));
                    let selected = constant(element, |_| SELECTED);
                    split.half_op(VPOR, unselected, unselected, selected);
                    split.half_op(VPAND, distance, distance, register(unselected));
                }
                Ok(())
            })?;

            let mut step = element;
            let mut bit = 1;
            while step < split.insn.vector_bytes() {
                split.scoped(|split| {
                    let mut moves = Vec::with_capacity(halves);
                    for &distance in &distances {
                        let bit = constant(element, |_| bit);
                        let moving = split.temporary()?;
                        split.half_op(VPAND, moving, distance, bit);
                        split.half_op(compare_equal(element), moving, moving, bit);
                        moves.push(moving);
                    }
                    split.move_down(&values, &moves, step)?;
                    split.move_down(&distances, &moves, step)
                })?;
                step *= 2;
                bit *= 2;
            }

            if split.insn.memory {
                for (half, &value) in values.iter().enumerate() {
                    let target = memory_operand(half as i32 * HALF);
                    split.half_op(VMOVDQU_STORE, value, 0, target);
                }
                return Ok(());
            }
            let destination = split.insn.rm;
            for (half, (&value, &distance)) in values.iter().zip(&distances).enumerate() {
                // The elements above the selected ones are zero already.
                let target = split.half(destination, half);
                if split.insn.zeroing {
                    split.store_half(target, value)?;
                    continue;
                }
                let selected = constant(element, |_| SELECTED);
                split.half_op(VPAND, distance, distance, selected);
                split.half_op(compare_equal(element), distance, distance, selected);
                split.merge(target, value, target, Some(distance))?;
            }
            split.clear_above(destination)
        })
    }

    /// Move the elements in `moves` down by `distance` bytes. Zeros replace
    /// them.
    fn move_down(&mut self, values: &[u8], moves: &[u8], distance: u32) -> Result<(), LowerError> {
        let register = Operand::Register;
        self.scoped(|split| {
            let mut moving = Vec::with_capacity(values.len());
            for (&value, &moves) in values.iter().zip(moves) {
                let part = split.temporary()?;
                split.half_op(VPAND, part, moves, register(value));
                split.half_op(VPANDN, value, moves, register(value));
                moving.push(part);
            }
            let next = split.temporary()?;
            for (half, &value) in values.iter().enumerate() {
                let part = moving[half];
                let above = moving.get(half + 1).copied();
                if distance == 32 {
                    if let Some(above) = above {
                        split.op(VPOR, true, value, value, register(above), None);
                    }
                    continue;
                }
                // `next` is the vector 16 bytes above `part`.
                match above {
                    Some(above) => {
                        split.op(VPERM2I128, true, next, part, register(above), Some(0x21));
                    }
                    None if split.long() => {
                        split.op(VPERM2I128, true, next, part, register(part), Some(0x81));
                    }
                    None => split.op(VPXOR, false, next, next, register(next), None),
                }
                if distance < 16 {
                    let bytes = distance as u8;
                    split.half_op_imm(VPALIGNR, next, next, register(part), bytes);
                }
                split.half_op(VPOR, value, value, register(next));
            }
            Ok(())
        })
    }
}
