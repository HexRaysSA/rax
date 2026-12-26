//! Instructions that move elements between 128-bit lanes.

use super::emit::{
    HALF, Operand, Split, VMOVDQU_LOAD, VMOVDQU_STORE, VPAND, VPBLENDVB, VPOR, VPSHUFB, VPXOR,
    broadcast, constant, memory_operand, slot, vex, vex_w1,
};
use super::encoding::Evex;
use super::integer::VBLENDVPS;
use super::lanes::byte_order;
use crate::LowerError;

const VBROADCASTI128: super::emit::Vex = vex(2, 1, 0x5A);
const VPERM2I128: super::emit::Vex = vex(3, 1, 0x46);
const VINSERTI128: super::emit::Vex = vex(3, 1, 0x38);
const VEXTRACTI128: super::emit::Vex = vex(3, 1, 0x39);
const VPERMD: super::emit::Vex = vex(2, 1, 0x36);
const VPERMILPS: super::emit::Vex = vex(2, 1, 0x0C);
const VPSHUFD: super::emit::Vex = vex(1, 1, 0x70);

/// Sources of a permutation with variable indices.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Tables {
    /// `VPERM*`: indices in the first source, table in `r/m`.
    One,
    /// `VPERMI2*`: indices in the destination, tables in the sources.
    TwoIndexed,
    /// `VPERMT2*`: indices in the first source, tables in the destination and
    /// `r/m`.
    TwoOverwritten,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Permute {
    /// Repeat a unit of this many bytes.
    Broadcast(u32),
    BroadcastGeneral,
    /// Insert a vector of this many bytes.
    Insert(u32),
    /// Extract a vector of this many bytes into `r/m`.
    Extract(u32),
    ShuffleLanes,
    Align,
    Lookup(Tables),
}

#[derive(Clone, Copy, Debug)]
pub(super) struct Permutation {
    pub(super) permute: Permute,
    /// Bytes per element of the writemask.
    pub(super) element: u32,
}

/// Permutation that `insn` performs.
pub(super) fn permutation(insn: &Evex) -> Option<Permutation> {
    let wide = insn.wide_element();
    let narrow = wide / 4;
    let (permute, element) = match (insn.map, insn.pp, insn.opcode) {
        (2, 1, 0x18 | 0x58) => (Permute::Broadcast(4), 4),
        (2, 1, 0x19 | 0x59) => (Permute::Broadcast(8), wide),
        (2, 1, 0x1A | 0x5A) => (Permute::Broadcast(16), wide),
        (2, 1, 0x1B | 0x5B) => (Permute::Broadcast(32), wide),
        (2, 1, 0x78) => (Permute::Broadcast(1), 1),
        (2, 1, 0x79) => (Permute::Broadcast(2), 2),
        (2, 1, 0x7A) => (Permute::BroadcastGeneral, 1),
        (2, 1, 0x7B) => (Permute::BroadcastGeneral, 2),
        (2, 1, 0x7C) => (Permute::BroadcastGeneral, wide),
        (3, 1, 0x18 | 0x38) => (Permute::Insert(16), wide),
        (3, 1, 0x1A | 0x3A) => (Permute::Insert(32), wide),
        (3, 1, 0x19 | 0x39) => (Permute::Extract(16), wide),
        (3, 1, 0x1B | 0x3B) => (Permute::Extract(32), wide),
        (3, 1, 0x23 | 0x43) => (Permute::ShuffleLanes, wide),
        (3, 1, 0x03) => (Permute::Align, wide),
        (2, 1, 0x16 | 0x36) => (Permute::Lookup(Tables::One), wide),
        (2, 1, 0x8D) => (Permute::Lookup(Tables::One), narrow),
        (2, 1, 0x75) => (Permute::Lookup(Tables::TwoIndexed), narrow),
        (2, 1, 0x76 | 0x77) => (Permute::Lookup(Tables::TwoIndexed), wide),
        (2, 1, 0x7D) => (Permute::Lookup(Tables::TwoOverwritten), narrow),
        (2, 1, 0x7E | 0x7F) => (Permute::Lookup(Tables::TwoOverwritten), wide),
        _ => return None,
    };
    Some(Permutation { permute, element })
}

impl Permutation {
    /// Bytes of the memory operand.
    pub(super) fn memory_bytes(self, insn: &Evex) -> u32 {
        match self.permute {
            Permute::Broadcast(bytes) | Permute::Insert(bytes) | Permute::Extract(bytes) => bytes,
            _ if insn.b => self.element,
            _ => insn.vector_bytes(),
        }
    }
}

impl Split<'_> {
    pub(super) fn permute_elements(&mut self, permutation: Permutation) -> Result<(), LowerError> {
        let Permutation { permute, element } = permutation;
        match permute {
            Permute::Broadcast(unit) => {
                let source = if self.insn.memory {
                    memory_operand(0)
                } else {
                    self.half(self.insn.rm, 0)
                };
                let repeated = self.temporary()?;
                match unit {
                    16 => self.op(VBROADCASTI128, true, repeated, 0, source, None),
                    32 => self.op(VMOVDQU_LOAD, true, repeated, 0, source, None),
                    _ => self.half_op(broadcast(unit), repeated, 0, source),
                }
                self.each_half(element, |_, _| Ok(repeated))
            }
            Permute::BroadcastGeneral => {
                let repeated = self.temporary()?;
                let source = self.general_operand();
                let insn = if element == 8 {
                    vex_w1(1, 1, 0x6E)
                } else {
                    vex(1, 1, 0x6E)
                };
                self.op(insn, false, repeated, 0, source, None);
                let source = Operand::Register(repeated);
                self.half_op(broadcast(element), repeated, 0, source);
                self.each_half(element, |_, _| Ok(repeated))
            }
            Permute::Insert(unit) => self.insert(unit, element),
            Permute::Extract(unit) => {
                let mut value = self.extract(unit)?;
                if self.insn.memory {
                    if let Some(mask) = self.writemask(0, element)? {
                        let long = unit == 32;
                        let merged = self.temporary()?;
                        self.op(VMOVDQU_LOAD, long, merged, 0, memory_operand(0), None);
                        let extracted = Operand::Register(value);
                        self.op(VPBLENDVB, long, merged, merged, extracted, Some(mask << 4));
                        value = merged;
                    }
                    self.stage_memory(value, unit);
                    return Ok(());
                }
                self.commit_narrow(self.insn.rm, value, unit, element)
            }
            Permute::ShuffleLanes => self.shuffle_lanes(element),
            Permute::Align => self.align_elements(element),
            Permute::Lookup(tables) => self.look_up(tables, element),
        }
    }

    /// Register or stack slot with the general register in `r/m`. Only valid
    /// while nothing else is on the stack.
    pub(super) fn general_operand(&self) -> Operand {
        match self.insn.rm_general {
            0 => Operand::Stack(0),
            register @ (4 | 5 | 16..) => Operand::State(i32::from(register) * 8),
            register => Operand::Register(register),
        }
    }

    fn insert(&mut self, unit: u32, element: u32) -> Result<(), LowerError> {
        let inserted = if self.insn.memory {
            memory_operand(0)
        } else {
            self.half(self.insn.rm, 0)
        };
        let position = u32::from(self.insn.immediate);
        let lanes = self.insn.vector_bytes() / unit;
        let lane = position % lanes;
        let target = (lane * unit / HALF as u32) as usize;
        // The first half of the destination may be the inserted register.
        self.all_halves(element, |split, half| {
            let value = split.temporary()?;
            let first = split.first(half);
            if half != target {
                split.half_op(VMOVDQU_LOAD, value, 0, first);
            } else if unit == 32 {
                split.half_op(VMOVDQU_LOAD, value, 0, inserted);
            } else {
                let first = split.load(first)?;
                let position = Some((lane % 2) as u8);
                split.op(VINSERTI128, true, value, first, inserted, position);
            }
            Ok(value)
        })
    }

    /// Temporary with the extracted vector in its low bytes.
    fn extract(&mut self, unit: u32) -> Result<u8, LowerError> {
        let lanes = self.insn.vector_bytes() / unit;
        let lane = u32::from(self.insn.immediate) % lanes;
        let source = self.half(self.insn.reg, (lane * unit / HALF as u32) as usize);
        let value = self.temporary()?;
        if unit == 16 && lane % 2 == 1 {
            let source = self.load(source)?;
            let value = Operand::Register(value);
            self.op(VEXTRACTI128, true, source, 0, value, Some(1));
        } else {
            self.op(VMOVDQU_LOAD, unit == 32, value, 0, source, None);
        }
        Ok(value)
    }

    /// `VSHUFF32X4`, `VSHUFF64X2`, `VSHUFI32X4`, `VSHUFI64X2`.
    fn shuffle_lanes(&mut self, element: u32) -> Result<(), LowerError> {
        let second = self.second(element)?;
        let immediate = self.insn.immediate;
        if self.halves() == 1 {
            return self.each_half(element, |split, half| {
                let first = split.first(half);
                let first = split.load(first)?;
                let value = split.temporary()?;
                let selection = (immediate & 1) | (2 | (immediate >> 1 & 1)) << 4;
                split.op(VPERM2I128, true, value, first, second[0], Some(selection));
                Ok(value)
            });
        }
        let first = [self.first(0), self.first(1)];
        self.all_halves(element, |split, half| {
            // Each half takes two of the four lanes of one source.
            let source = if half == 0 { first } else { second };
            let selection = immediate >> (4 * half);
            let selection = (selection & 3) | (selection >> 2 & 3) << 4;
            let value = split.temporary()?;
            split.scoped(|split| {
                let low = split.load(source[0])?;
                split.op(VPERM2I128, true, value, low, source[1], Some(selection));
                Ok(())
            })?;
            Ok(value)
        })
    }

    /// `VALIGND`, `VALIGNQ`: elements of the first source above those of the
    /// second one, read at an offset.
    fn align_elements(&mut self, element: u32) -> Result<(), LowerError> {
        const BUFFER: i32 = 128;
        let second = self.second(element)?;
        let vector = self.insn.vector_bytes() as i32;
        let offset = i32::from(self.insn.immediate) * element as i32 % vector;
        let first = [self.first(0), self.first(1)];
        let long = self.long();
        self.stack(-BUFFER);
        let mut position = 0;
        for source in [second, first] {
            for part in source.into_iter().take(self.halves()) {
                self.scoped(|split| {
                    let value = split.load(part)?;
                    let target = Operand::Stack(position);
                    split.op(VMOVDQU_STORE, long, value, 0, target, None);
                    Ok(())
                })?;
                position += vector.min(HALF);
            }
        }
        self.each_half(element, |split, half| {
            let value = split.temporary()?;
            let source = Operand::Stack(offset + half as i32 * HALF);
            split.half_op(VMOVDQU_LOAD, value, 0, source);
            Ok(value)
        })?;
        self.stack(BUFFER);
        Ok(())
    }

    /// Move the stack pointer without an effect on the flags.
    fn stack(&mut self, distance: i32) {
        self.lowerer.code.emit_bytes(&[0x48, 0x8D, 0xA4, 0x24]); // lea rsp, [rsp+disp32]
        self.lowerer.code.emit_i32(distance);
    }

    fn look_up(&mut self, tables: Tables, element: u32) -> Result<(), LowerError> {
        let second = self.second(element)?;
        let insn = self.insn;
        let halves = self.halves();
        let source =
            |split: &Self, register: u8| [split.half(register, 0), split.half(register, 1)];
        let (indices, tables) = match tables {
            Tables::One => (insn.source, second[..halves].to_vec()),
            Tables::TwoIndexed => {
                let first = source(self, insn.source);
                (insn.reg, [&first[..halves], &second[..halves]].concat())
            }
            Tables::TwoOverwritten => {
                let first = source(self, insn.reg);
                (insn.source, [&first[..halves], &second[..halves]].concat())
            }
        };
        self.all_halves(element, |split, half| {
            let indices = split.half(indices, half);
            let value = split.temporary()?;
            split.scoped(|split| {
                let indices = split.load(indices)?;
                if element >= 4 {
                    split.look_up_dwords(element, indices, &tables, value)
                } else {
                    split.look_up_bytes(element, indices, &tables, value)
                }
            })?;
            Ok(value)
        })
    }

    /// Select doublewords or quadwords from up to four tables of a half each.
    fn look_up_dwords(
        &mut self,
        element: u32,
        indices: u8,
        tables: &[Operand],
        value: u8,
    ) -> Result<(), LowerError> {
        let indices = if element == 8 {
            // A quadword is a pair of doublewords.
            let pairs = self.temporary()?;
            let source = Operand::Register(indices);
            self.half_op_imm(vex(1, 1, 0x73), 6, pairs, source, 1); // vpsllq
            self.half_op_imm(VPSHUFD, pairs, 0, Operand::Register(pairs), 0xA0);
            self.half_op(VPOR, pairs, pairs, constant(4, |lane| u64::from(lane & 1)));
            pairs
        } else {
            indices
        };
        let long = self.long();
        let mut selected = Vec::with_capacity(tables.len());
        for &table in tables {
            let part = self.temporary()?;
            if long {
                self.op(VPERMD, true, part, indices, table, None);
            } else {
                let table = self.load(table)?;
                self.op(
                    VPERMILPS,
                    false,
                    part,
                    table,
                    Operand::Register(indices),
                    None,
                );
            }
            selected.push(part);
        }
        // The next index bits choose between the tables.
        let mut bit = if long { 3 } else { 2 };
        while selected.len() > 1 {
            let choice = self.temporary()?;
            let source = Operand::Register(indices);
            self.half_op_imm(vex(1, 1, 0x72), 6, choice, source, 31 - bit); // vpslld
            for pair in 0..selected.len() / 2 {
                let (low, high) = (selected[2 * pair], selected[2 * pair + 1]);
                self.half_op_imm(VBLENDVPS, low, low, Operand::Register(high), choice << 4);
                selected[pair] = low;
            }
            selected.truncate(selected.len() / 2);
            bit += 1;
        }
        self.half_op(VMOVDQU_LOAD, value, 0, Operand::Register(selected[0]));
        Ok(())
    }

    /// Select bytes or words through one byte shuffle per 128-bit lane of the
    /// tables.
    fn look_up_bytes(
        &mut self,
        element: u32,
        indices: u8,
        tables: &[Operand],
        value: u8,
    ) -> Result<(), LowerError> {
        let long = self.long();
        let lanes = tables.len() as u32 * if long { 2 } else { 1 };
        let limit = lanes * 16 / element - 1;
        let positions = self.temporary()?;
        let bound = constant(element, |_| u64::from(limit));
        self.half_op(VPAND, positions, indices, bound);
        if element == 2 {
            // A word is a pair of bytes.
            let source = Operand::Register(positions);
            self.half_op_imm(vex(1, 1, 0x71), 6, positions, source, 1); // vpsllw
            self.half_op(
                VPSHUFB,
                positions,
                positions,
                byte_order(|lane| lane as u8 & !1),
            );
            self.half_op(VPOR, positions, positions, constant(2, |_| 0x0100));
        }
        self.half_op(VPXOR, value, value, Operand::Register(value));
        for lane in 0..lanes {
            self.scoped(|split| {
                let table = tables[lane as usize / if long { 2 } else { 1 }];
                let repeated = split.temporary()?;
                if long {
                    let table = split.load(table)?;
                    let both = if lane % 2 == 0 { 0x00 } else { 0x11 };
                    let source = Operand::Register(table);
                    split.op(VPERM2I128, true, repeated, table, source, Some(both));
                } else {
                    split.half_op(VMOVDQU_LOAD, repeated, 0, table);
                }
                // Positions outside the lane get bit 7, which selects zero.
                let control = split.temporary()?;
                let start = constant(1, |_| u64::from(lane * 16));
                split.half_op(VPXOR, control, positions, start);
                let saturate = constant(1, |_| 0x70);
                split.half_op(vex(1, 1, 0xDC), control, control, saturate); // vpaddusb
                split.half_op(VPSHUFB, repeated, repeated, Operand::Register(control));
                split.half_op(VPOR, value, value, Operand::Register(repeated));
                Ok(())
            })?;
        }
        Ok(())
    }

    /// Copy the first `bytes` of a temporary to the transfer slot.
    pub(super) fn stage_memory(&mut self, value: u8, bytes: u32) {
        self.op(VMOVDQU_STORE, bytes > 16, value, 0, memory_operand(0), None);
    }

    /// Copy the source register of a store to the transfer slot.
    pub(super) fn stage_register(&mut self) -> Result<(), LowerError> {
        for half in 0..self.halves() {
            self.scoped(|split| {
                let source = split.half(split.insn.reg, half);
                let value = split.load(source)?;
                let target = memory_operand(half as i32 * HALF);
                split.half_op(VMOVDQU_STORE, value, 0, target);
                Ok(())
            })?;
        }
        Ok(())
    }

    /// Write a result of at most 32 bytes to register `destination` and clear
    /// the register above it. `value` holds zeros above the result.
    pub(super) fn commit_narrow(
        &mut self,
        destination: u8,
        value: u8,
        bytes: u32,
        element: u32,
    ) -> Result<(), LowerError> {
        // The writemask and the commit follow the length of the result.
        self.insn.b = false;
        self.insn.length = u8::from(bytes > 16);
        let mut old = self.half(destination, 0);
        if bytes < 16 && self.insn.mask != 0 && !self.insn.zeroing {
            let limited = self.temporary()?;
            self.op(VMOVDQU_LOAD, false, limited, 0, old, None);
            let limit = constant(1, |byte| if byte < bytes { 0xFF } else { 0 });
            self.op(VPAND, false, limited, limited, limit, None);
            old = Operand::Register(limited);
        }
        self.commit_half(destination, 0, value, old, element)?;
        self.clear_state(slot(destination) + HALF)
    }
}
