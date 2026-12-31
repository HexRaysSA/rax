//! Instructions whose halves are independent and have a VEX form.

use super::emit::{
    Operand, Split, VMOVDQU_LOAD, VPAND, VPANDN, VPBLENDVB, VPOR, VPXOR, Vex, constant, dwords,
    qwords, vex, vex_w1,
};
use super::encoding::Evex;
use crate::LowerError;

/// Operands of a lane-wise instruction.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Form {
    /// `destination = op(source, r/m)`.
    Two,
    TwoImmediate,
    /// `destination = op(r/m)`.
    One,
    OneImmediate,
    /// `destination = op(source, low quadword of r/m)`.
    SharedCount,
    /// `destination = op(r/m, immediate)` with the operation in `ModRM.reg`.
    /// The destination is the register in `V'vvvv`.
    ImmediateCount,
    /// `destination = r/m`.
    Move,
}

const VMOVDDUP: Vex = vex(1, 3, 0x12);

/// How floating-point elements that the writemask clears are kept from
/// raising exceptions.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Exceptions {
    /// The instruction raises none.
    None,
    /// Zero operands raise none.
    Zero,
    /// As `Zero`, except that the divisor must be one.
    Divide,
    /// The destination is a third operand.
    Fused,
}

#[derive(Clone, Copy, Debug)]
pub(super) struct Lane {
    insn: Vex,
    form: Form,
    exceptions: Exceptions,
    /// Bytes per element of the writemask.
    element: u32,
    /// Bytes per element of a memory broadcast.
    broadcast: u32,
}

impl Lane {
    pub(super) fn is_move(&self) -> bool {
        self.form == Form::Move
    }

    pub(super) fn raises_exceptions(&self) -> bool {
        self.exceptions != Exceptions::None
    }

    /// Bytes of the memory operand.
    pub(super) fn memory_bytes(&self, insn: &Evex) -> u32 {
        if self.form == Form::SharedCount {
            16
        } else if insn.b {
            self.broadcast
        } else if self.insn == VMOVDDUP && insn.length == 0 {
            8
        } else {
            insn.vector_bytes()
        }
    }
}

/// Lane-wise form of `insn`.
pub(super) fn lane(insn: &Evex) -> Option<Lane> {
    use Form::{ImmediateCount, Move, One, OneImmediate, SharedCount, Two, TwoImmediate};

    let wide = insn.wide_element();
    let (form, element, exceptions) = match (insn.map, insn.pp, insn.opcode) {
        // VMOVUPS, VMOVUPD, VMOVAPS, VMOVAPD loads.
        (1, 0 | 1, 0x10 | 0x28) => (Move, wide, Exceptions::None),
        // VMOVDQA32/64 and VMOVDQU32/64, VMOVDQU8/16.
        (1, 1 | 2, 0x6F) => (Move, wide, Exceptions::None),
        (1, 3, 0x6F) => (Move, wide / 4, Exceptions::None),
        // VMOVNTDQA.
        (2, 1, 0x2A) => (Move, wide, Exceptions::None),
        // VUNPCKLPS/PD, VUNPCKHPS/PD and the logic operations.
        (1, 0 | 1, 0x14 | 0x15 | 0x54..=0x57) => (Two, wide, Exceptions::None),
        (1, 0 | 1, 0xC6) => (TwoImmediate, wide, Exceptions::None),
        // VMOVSLDUP, VMOVSHDUP and VMOVDDUP.
        (1, 2, 0x12 | 0x16) => (One, 4, Exceptions::None),
        (1, 3, 0x12) => (One, 8, Exceptions::None),
        (1, 0 | 1, 0x51) => (One, wide, Exceptions::Zero),
        (1, 0 | 1, 0x58 | 0x59 | 0x5C | 0x5D | 0x5F) => (Two, wide, Exceptions::Zero),
        (1, 0 | 1, 0x5E) => (Two, wide, Exceptions::Divide),
        // VCVTDQ2PS, VCVTPS2DQ, VCVTTPS2DQ.
        (1, 0, 0x5B) if !insn.w => (One, 4, Exceptions::Zero),
        (1, 1 | 2, 0x5B) => (One, 4, Exceptions::Zero),
        (1, 1, opcode) => {
            let (form, element) = match opcode {
                0x60 | 0x63 | 0x67 | 0x68 | 0xD8 | 0xDA | 0xDC | 0xDE | 0xE0 | 0xE8 | 0xEC
                | 0xF8 | 0xFC => (Two, 1),
                0x61 | 0x69 | 0x6B | 0xD5 | 0xD9 | 0xDD | 0xE3 | 0xE4 | 0xE5 | 0xE9 | 0xEA
                | 0xED | 0xEE | 0xF9 | 0xFD => (Two, 2),
                0x62 | 0x6A | 0xF5 | 0xFA | 0xFE => (Two, 4),
                0x6C | 0x6D | 0xD4 | 0xF4 | 0xFB => (Two, 8),
                0xDB | 0xDF | 0xEB | 0xEF => (Two, wide),
                // VPSADBW has no writemask.
                0xF6 => (Two, 8),
                0x70 => (OneImmediate, 4),
                0xD1 | 0xE1 | 0xF1 => (SharedCount, 2),
                0xD2 | 0xF2 => (SharedCount, 4),
                0xE2 if !insn.w => (SharedCount, 4),
                0xD3 | 0xF3 => (SharedCount, 8),
                0x71 if matches!(insn.extension, 2 | 4 | 6) => (ImmediateCount, 2),
                0x72 if matches!(insn.extension, 2 | 6) => (ImmediateCount, 4),
                0x72 if insn.extension == 4 && !insn.w => (ImmediateCount, 4),
                0x73 if matches!(insn.extension, 2 | 6) => (ImmediateCount, 8),
                // VPSRLDQ and VPSLLDQ have no writemask.
                0x73 if matches!(insn.extension, 3 | 7) => (ImmediateCount, 8),
                _ => return None,
            };
            (form, element, Exceptions::None)
        }
        // VPSHUFHW, VPSHUFLW.
        (1, 2 | 3, 0x70) => (OneImmediate, 2, Exceptions::None),
        (2, 1, opcode) => {
            let (form, element) = match opcode {
                0x00 | 0x38 | 0x3C => (Two, 1),
                0x04 | 0x0B | 0x2B | 0x3A | 0x3E => (Two, 2),
                0x0C => (Two, 4),
                0x0D | 0x28 => (Two, 8),
                0x39 | 0x3B | 0x3D | 0x3F | 0x40 | 0x46 if !insn.w => (Two, 4),
                0x45 | 0x47 => (Two, wide),
                0x1C => (One, 1),
                0x1D => (One, 2),
                0x1E => (One, 4),
                // Fused multiply-add of vectors.
                0x96..=0x98
                | 0x9A
                | 0x9C
                | 0x9E
                | 0xA6..=0xA8
                | 0xAA
                | 0xAC
                | 0xAE
                | 0xB6..=0xB8
                | 0xBA
                | 0xBC
                | 0xBE => {
                    return Some(Lane {
                        insn: if insn.w {
                            vex_w1(2, 1, opcode)
                        } else {
                            vex(2, 1, opcode)
                        },
                        form: Two,
                        exceptions: Exceptions::Fused,
                        element: wide,
                        broadcast: wide,
                    });
                }
                _ => return None,
            };
            (form, element, Exceptions::None)
        }
        // VPERMILPS, VPERMILPD, VPERMQ, VPERMPD, VPALIGNR.
        (3, 1, 0x04) => (OneImmediate, 4, Exceptions::None),
        (3, 1, 0x05) => (OneImmediate, 8, Exceptions::None),
        (3, 1, 0x00 | 0x01) => (OneImmediate, 8, Exceptions::None),
        (3, 1, 0x0F) => (TwoImmediate, 1, Exceptions::None),
        // VRNDSCALEPS, VRNDSCALEPD without a scale are VROUNDPS, VROUNDPD.
        (3, 1, 0x08 | 0x09) if insn.immediate >> 4 == 0 => (OneImmediate, wide, Exceptions::Zero),
        _ => return None,
    };
    let insn = match (insn.map, insn.pp, insn.opcode) {
        _ if form == Move => VMOVDQU_LOAD,
        // VEX.W is an opcode bit of these instructions.
        (2, 1, 0x45 | 0x47) if insn.w => vex_w1(2, 1, insn.opcode),
        (3, 1, 0x00 | 0x01) => vex_w1(3, 1, insn.opcode),
        (map, pp, opcode) => vex(map, pp, opcode),
    };
    let broadcast = match (insn.map, insn.pp, insn.opcode) {
        // The packs of doublewords mask words.
        (1, 1, 0x6B) | (2, 1, 0x2B) => 4,
        _ => element,
    };
    Some(Lane {
        insn,
        form,
        exceptions,
        element,
        broadcast,
    })
}

impl Split<'_> {
    pub(super) fn lane_operation(&mut self, lane: Lane) -> Result<(), LowerError> {
        let element = lane.element;
        match lane.form {
            Form::Move => {
                let source = self.second(element)?;
                self.each_half(element, |split, half| {
                    let value = split.result(half)?;
                    split.half_op(VMOVDQU_LOAD, value, 0, source[half]);
                    Ok(value)
                })
            }
            Form::SharedCount => {
                let count = self.shared_count()?;
                self.each_half(element, |split, half| {
                    let source = split.first(half);
                    let source = split.load(source)?;
                    let value = split.result(half)?;
                    split.half_op(lane.insn, value, source, count);
                    Ok(value)
                })
            }
            Form::ImmediateCount => self.immediate_count(lane),
            Form::One | Form::OneImmediate if lane.exceptions == Exceptions::None => {
                let source = self.second(lane.broadcast)?;
                self.each_half(element, |split, half| {
                    let value = split.result(half)?;
                    split.lane_instruction(lane, half, value, 0, source[half]);
                    Ok(value)
                })
            }
            Form::Two | Form::TwoImmediate if lane.exceptions == Exceptions::None => {
                let second = self.second(lane.broadcast)?;
                self.each_half(element, |split, half| {
                    let first = split.first(half);
                    let first = split.load(first)?;
                    let value = split.result(half)?;
                    split.lane_instruction(lane, half, value, first, second[half]);
                    Ok(value)
                })
            }
            _ => self.arithmetic(lane),
        }
    }

    fn lane_instruction(&mut self, lane: Lane, half: usize, value: u8, first: u8, second: Operand) {
        let immediate = match lane.form {
            // VSHUFPD and VPERMILPD take one immediate bit per element.
            Form::OneImmediate | Form::TwoImmediate
                if lane.insn == vex(1, 1, 0xC6) || lane.insn == vex(3, 1, 0x05) =>
            {
                Some(self.insn.immediate >> (4 * half))
            }
            Form::OneImmediate | Form::TwoImmediate => Some(self.insn.immediate),
            _ => None,
        };
        self.op(lane.insn, self.long(), value, first, second, immediate);
    }

    /// Shift by an immediate. The VEX forms have no memory operand, and
    /// `ModRM.reg` selects the operation.
    fn immediate_count(&mut self, lane: Lane) -> Result<(), LowerError> {
        let source = self.second(lane.broadcast)?;
        self.insn.reg = self.insn.source;
        self.each_half(lane.element, |split, half| {
            let source = split.load(source[half])?;
            let value = split.result(half)?;
            let (operation, count) = (split.insn.extension, split.insn.immediate);
            split.half_op_imm(
                lane.insn,
                operation,
                value,
                Operand::Register(source),
                count,
            );
            Ok(value)
        })
    }

    /// Floating-point operation. Elements that the writemask clears raise no
    /// exception, so their operands are replaced.
    fn arithmetic(&mut self, lane: Lane) -> Result<(), LowerError> {
        let overrides = self.insn.overrides_mxcsr();
        if overrides {
            self.override_mxcsr(self.static_rounding(lane))?;
        }
        let second = self.second(lane.broadcast)?;
        self.each_half(lane.element, |split, half| {
            let mask = split.writemask(half, lane.element)?;
            let two = lane.form == Form::Two;
            let mut first = split.first(half);
            let mut second = second[half];
            if let Some(mask) = mask {
                if two {
                    first = split.keep_selected(mask, first)?;
                }
                second = if lane.exceptions == Exceptions::Divide {
                    split.select_or_one(mask, second, lane.element)?
                } else {
                    split.keep_selected(mask, second)?
                };
            }
            let first = if two { split.load(first)? } else { 0 };
            if lane.exceptions == Exceptions::Fused {
                // The destination is the first factor or the addend.
                let old = split.half(split.insn.reg, half);
                let value = split.temporary()?;
                match mask {
                    Some(mask) => split.half_op(VPAND, value, mask, old),
                    None => split.half_op(VMOVDQU_LOAD, value, 0, old),
                }
                split.half_op(lane.insn, value, first, second);
                return Ok(value);
            }
            let value = split.result(half)?;
            split.lane_instruction(lane, half, value, first, second);
            Ok(value)
        })?;
        if overrides {
            self.restore_mxcsr();
        }
        Ok(())
    }

    /// Embedded rounding mode. `None` for instructions that only suppress
    /// exceptions.
    fn static_rounding(&self, lane: Lane) -> Option<u8> {
        let suppresses_only = lane.insn.map == 3
            || lane.insn.map == 1
                && (matches!(lane.insn.opcode, 0x5D | 0x5F) || lane.insn == vex(1, 2, 0x5B));
        (!suppresses_only).then_some(self.insn.length)
    }

    /// Replace the elements that `mask` clears by zero.
    pub(super) fn keep_selected(
        &mut self,
        mask: u8,
        operand: Operand,
    ) -> Result<Operand, LowerError> {
        let kept = self.temporary()?;
        self.half_op(VPAND, kept, mask, operand);
        Ok(Operand::Register(kept))
    }

    /// Replace the elements that `mask` clears by one.
    pub(super) fn select_or_one(
        &mut self,
        mask: u8,
        operand: Operand,
        element: u32,
    ) -> Result<Operand, LowerError> {
        let one = if element == 8 {
            qwords(1.0f64.to_bits())
        } else {
            dwords(1.0f32.to_bits())
        };
        let value = self.temporary()?;
        self.half_op(VMOVDQU_LOAD, value, 0, one);
        self.half_op_imm(VPBLENDVB, value, value, operand, Self::field(mask));
        Ok(Operand::Register(value))
    }

    /// `VPBLENDM` and `VBLENDM`: select between the two sources.
    pub(super) fn blend(&mut self, element: u32) -> Result<(), LowerError> {
        let second = self.second(element)?;
        let destination = self.insn.reg;
        for half in 0..self.halves() {
            self.scoped(|split| {
                let value = split.temporary()?;
                split.half_op(VMOVDQU_LOAD, value, 0, second[half]);
                let first = split.first(half);
                split.commit_half(destination, half, value, first, element)
            })?;
        }
        self.clear_above(destination)
    }

    /// `VPTERNLOGD` and `VPTERNLOGQ`: bitwise function of the destination, the
    /// first and the second source, in this order of significance.
    pub(super) fn ternary_logic(&mut self, element: u32) -> Result<(), LowerError> {
        let second = self.second(element)?;
        let table = self.insn.immediate;
        self.each_half(element, |split, half| {
            let old = split.half(split.insn.reg, half);
            let old = split.load(old)?;
            let first = split.first(half);
            let first = split.load(first)?;
            let second = split.load(second[half])?;
            // Bits 4 to 7 of the table apply where the destination is one.
            let set = split.boolean(table >> 4, first, second)?;
            if table >> 4 == table & 15 {
                return Ok(set);
            }
            let clear = split.boolean(table & 15, first, second)?;
            let value = split.temporary()?;
            split.half_op(VPAND, value, old, Operand::Register(set));
            split.half_op(VPANDN, clear, old, Operand::Register(clear));
            split.half_op(VPOR, value, value, Operand::Register(clear));
            Ok(value)
        })
    }

    /// Bitwise function of two registers. Bit `2 * b + c` of `table` is the
    /// result for the bits `b` of `first` and `c` of `second`.
    fn boolean(&mut self, table: u8, first: u8, second: u8) -> Result<u8, LowerError> {
        let ones = dwords(u32::MAX);
        let (b, c) = (Operand::Register(first), Operand::Register(second));
        let value = self.temporary()?;
        // Functions with table bit 3 set are formed as complements.
        let inverted = table & 1 != 0;
        let direct = if inverted { !table & 15 } else { table };
        match direct {
            0b0000 => self.half_op(VPXOR, value, value, Operand::Register(value)),
            0b1100 => self.half_op(VMOVDQU_LOAD, value, 0, b),
            0b1010 => self.half_op(VMOVDQU_LOAD, value, 0, c),
            0b1000 => self.half_op(VPAND, value, first, c),
            0b1110 => self.half_op(VPOR, value, first, c),
            0b0110 => self.half_op(VPXOR, value, first, c),
            0b0010 => self.half_op(VPANDN, value, first, c),
            0b0100 => self.half_op(VPANDN, value, second, b),
            _ => unreachable!("bit 0 of a direct function is clear"),
        }
        if inverted {
            self.half_op(VPXOR, value, value, ones);
        }
        Ok(value)
    }

    /// Arithmetic negation mask: all ones in elements with the sign bit.
    pub(super) fn signs(&mut self, value: Operand, element: u32) -> Result<u8, LowerError> {
        let zero = self.temporary()?;
        self.half_op(VPXOR, zero, zero, Operand::Register(zero));
        let signs = self.temporary()?;
        self.half_op(super::integer::compare_greater(element), signs, zero, value);
        Ok(signs)
    }
}

/// Every byte shuffled within its 128-bit lane.
pub(super) fn byte_order(order: impl Fn(u32) -> u8) -> Operand {
    constant(1, |lane| u64::from(order(lane % 16)))
}
