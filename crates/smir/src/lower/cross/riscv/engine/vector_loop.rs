//! Vector instructions as a loop over their elements.
//!
//! The loop works on the state copy of the vector registers and handles every
//! vector length, mask and register group. The other vector modules have faster
//! forms for common configurations.

use rax_model_riscv::{Insn, Op};

use super::analysis::RegSet;
use super::masm::{Alu, Cc, DivResults, Gpr, Label, Masm, Shift, Unary};
use super::values::{csr, vector_offset};
use super::vector::{Facts, effects, element_bits, group_registers, is_legal, maximum_length};
use super::{Engine, frame};
use crate::ir::ops::RvVectorState;
use crate::lower::LowerError;

pub(super) const PAGE: i64 = 4096;

/// Address of an element relative to `rs1`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Position {
    Consecutive,
    /// `rs2` bytes apart.
    Strided,
    /// Offsets of this many bits in `vs2`.
    Indexed(u32),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Access {
    load: bool,
    position: Position,
    /// Elements that belong to one segment, otherwise 1.
    fields: u32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Work {
    Access(Access),
    /// Signed, remainder.
    Divide(bool, bool),
    Compress,
}

/// Instruction that runs as a loop for a known `vtype`.
#[derive(Clone, Copy, Debug)]
pub(super) struct ElementLoop {
    work: Work,
    masked: bool,
    /// Element width in memory or of the operation, in bits.
    bits: u32,
    /// Registers in the group of one field.
    registers: u32,
    /// Elements at the longest vector length.
    most: u32,
}

impl ElementLoop {
    /// `fast_tlb` tells whether memory can be reached without the runtime.
    pub fn new(insn: &Insn, xlen: u8, facts: Facts, fast_tlb: bool) -> Option<Self> {
        let vtype = facts.vtype.filter(|_| facts.vstart_zero)?;
        let most = maximum_length(vtype);
        let work = match insn.op {
            // The runtime ends a fault-only-first load in the element without a
            // translation at which it takes over.
            Op::Vle
            | Op::Vleff
            | Op::Vse
            | Op::Vlse
            | Op::Vsse
            | Op::Vlxei
            | Op::Vsxei
            | Op::Vlseg
            | Op::Vsseg
                if fast_tlb =>
            {
                Work::Access(Access::new(insn)?)
            }
            Op::Vdiv => Work::Divide(true, false),
            Op::Vdivu => Work::Divide(false, false),
            Op::Vrem => Work::Divide(true, true),
            Op::Vremu => Work::Divide(false, true),
            Op::Vcompress => Work::Compress,
            _ => return None,
        };
        let bits = match work {
            Work::Access(access) if !matches!(access.position, Position::Indexed(_)) => {
                encoded_bits(insn)?
            }
            _ => element_bits(vtype),
        };
        is_legal(insn, xlen, vtype).then_some(Self {
            work,
            masked: insn.raw & (1 << 25) == 0,
            bits,
            registers: match work {
                // The group size follows from the element size in memory.
                Work::Access(_) => (most * bits).div_ceil(128),
                _ => group_registers(vtype),
            },
            most,
        })
    }

    fn bytes(&self) -> u32 {
        self.bits / 8
    }

    /// Offset in the state of the registers of `field` when `first` is the
    /// first register of a segment access.
    fn field_offset(&self, first: u8, field: u32) -> i32 {
        vector_offset(usize::from(first) + (field * self.registers) as usize)
    }
}

/// Element width that a memory instruction encodes, in bits.
fn encoded_bits(insn: &Insn) -> Option<u32> {
    match (insn.raw >> 12) & 7 {
        0 => Some(8),
        5 => Some(16),
        6 => Some(32),
        7 => Some(64),
        _ => None,
    }
}

impl Access {
    fn new(insn: &Insn) -> Option<Self> {
        let position = match (insn.raw >> 26) & 3 {
            0 => Position::Consecutive,
            2 => Position::Strided,
            _ => Position::Indexed(encoded_bits(insn)?),
        };
        Some(Self {
            load: insn.raw & 0x20 == 0,
            position,
            fields: ((insn.raw >> 29) & 7) + 1,
        })
    }
}

/// The vector registers in `set`.
pub(super) fn vectors(set: RegSet) -> RegSet {
    RegSet {
        v: set.v,
        ..RegSet::default()
    }
}

impl<'a, M: Masm> Engine<'a, M> {
    /// Move the elements of an access one by one, because they lie in several
    /// pages. The first one is number 0 or the number in `first`, and those
    /// before it have moved.
    pub(super) fn move_elements_from(
        &mut self,
        first: Option<Gpr>,
        insn: Insn,
        xlen: u8,
        state: &'a RvVectorState,
    ) -> Result<(), LowerError> {
        if let Some(elements) = ElementLoop::new(&insn, xlen, self.state.facts, true) {
            return self.lower_element_loop(elements, first, insn, xlen, state);
        }
        if let Some(first) = first {
            self.define(csr(0x008), first)?;
        }
        self.call_vector(&insn, xlen, state)
    }

    /// Run the instruction from the element whose number is in `first`, or from
    /// element 0.
    pub(super) fn lower_element_loop(
        &mut self,
        elements: ElementLoop,
        first: Option<Gpr>,
        insn: Insn,
        xlen: u8,
        state: &'a RvVectorState,
    ) -> Result<(), LowerError> {
        if self.state.facts.vl == Some(0) {
            return self.finish_vector();
        }
        let effects = effects(insn.raw, xlen, self.state.facts);
        // From here on the state copy is current, also after a part of the
        // elements has been written to it.
        self.publish(vectors(effects.uses));
        self.state.dirty = self.state.dirty.minus(vectors(effects.uses));
        let done = self.m.new_label();
        match elements.work {
            Work::Access(access) => {
                let resume = self.cold(move |e| {
                    e.define(csr(0x008), M::T0)?;
                    e.call_vector(&insn, xlen, state)?;
                    e.m.jump(done);
                    Ok(())
                });
                self.each_element(elements.masked, first, |e| {
                    e.move_element(elements, access, &insn, xlen, state, resume)
                })?;
            }
            Work::Divide(signed, remainder) => self.each_element(elements.masked, first, |e| {
                e.divide_element(elements, signed, remainder, &insn, xlen, state)
            })?,
            Work::Compress => self.compress(elements, &insn)?,
        }
        self.reload(vectors(effects.defs));
        self.m.bind(done);
        self.finish_vector()
    }

    /// Run `body` with the number of every active element in `T0`, in order from
    /// the one in `first` or number 0. The code keeps `T0`.
    pub(super) fn each_element(
        &mut self,
        masked: bool,
        first: Option<Gpr>,
        body: impl FnOnce(&mut Self) -> Result<(), LowerError>,
    ) -> Result<(), LowerError> {
        let [head, next, test] = std::array::from_fn(|_| self.m.new_label());
        match first {
            Some(first) => self.m.mov(M::T0, first),
            None => self.m.imm(M::T0, 0),
        }
        self.m.jump(test);
        self.m.bind(head);
        if masked {
            self.m.shift_imm(Shift::Shr, true, M::T1, M::T0, 6);
            self.m.add_shifted(M::T1, M::STATE, M::T1, 3);
            self.m.load(M::T1, M::T1, vector_offset(0), 8, false);
            // The amount counts modulo 64.
            self.m.shift(Shift::Shr, true, M::T1, M::T1, M::T0);
            self.m.test_imm(M::T1, 1);
            self.m.jump_if(Cc::Eq, next);
        }
        body(self)?;
        self.m.bind(next);
        self.m.alu_imm(Alu::Add, true, M::T0, M::T0, 1);
        self.m.bind(test);
        match self.state.facts.vl {
            Some(length) => self.m.cmp_imm(true, M::T0, i64::from(length)),
            None => {
                let vl = self.value(csr(0xc20), M::T1)?;
                self.m.cmp(true, M::T0, vl);
            }
        }
        self.m.jump_if(Cc::Ult, head);
        Ok(())
    }

    /// `dst = STATE + index * size`, to which the offset of a vector register
    /// is added.
    pub(super) fn element_base(&mut self, dst: Gpr, index: Gpr, size: u32) {
        match size.trailing_zeros() {
            0 => self.m.alu(Alu::Add, true, dst, M::STATE, index),
            shift => self.m.add_shifted(dst, M::STATE, index, shift),
        }
    }

    /// Move the segment `T0`. Without a translation the runtime continues at
    /// this element in `resume`.
    fn move_element(
        &mut self,
        elements: ElementLoop,
        access: Access,
        insn: &Insn,
        xlen: u8,
        state: &RvVectorState,
        resume: Label,
    ) -> Result<(), LowerError> {
        let size = elements.bytes();
        let bytes = size * access.fields;
        match access.position {
            Position::Consecutive if bytes == 1 => self.m.mov(M::T2, M::T0),
            Position::Consecutive => {
                self.m.imm(M::T2, u64::from(bytes));
                self.m.mul(true, M::T2, M::T2, M::T0);
            }
            Position::Strided => {
                let source = state.x_srcs[usize::from(insn.rs2)];
                let stride = self.vector_source_in(source, insn.rs2, M::T2)?;
                self.m.mul(true, M::T2, stride, M::T0);
            }
            Position::Indexed(bits) => {
                self.element_base(M::T2, M::T0, bits / 8);
                let offset = vector_offset(usize::from(insn.rs2));
                self.m.load(M::T2, M::T2, offset, bits / 8, false);
            }
        }
        let source = state.x_srcs[usize::from(insn.rs1)];
        let base = self.vector_source_in(source, insn.rs1, M::T1)?;
        self.m.alu(Alu::Add, xlen == 64, M::T2, M::T2, base);

        let moved = self.m.new_label();
        let miss = if bytes == 1 {
            resume
        } else {
            let first = insn.rd;
            self.cold(move |e| {
                if access.fields != 1 {
                    // Aligned fields lie in one page each.
                    let misaligned = e.m.new_label();
                    if size != 1 {
                        e.m.test_imm(M::T2, u64::from(size - 1));
                        e.m.jump_if(Cc::Ne, misaligned);
                    }
                    e.move_fields(elements, access, first, xlen, resume);
                    e.m.jump(moved);
                    e.m.bind(misaligned);
                }
                if size != 1 {
                    e.move_bytes(elements, access, first, xlen, resume);
                    e.m.jump(moved);
                }
                Ok(())
            })
        };
        let table = self.tlb_table(!access.load, M::T1);
        let addend = self.m.probe_tlb(table, M::T2, bytes, miss);
        self.m.alu(Alu::Add, true, M::T2, M::T2, addend);
        self.element_base(M::SPARE, M::T0, size);
        for field in 0..access.fields {
            let offset = elements.field_offset(insn.rd, field);
            let displacement = (field * size) as i32;
            if access.load {
                self.m.load(M::T1, M::T2, displacement, size, false);
                self.m.store(M::T1, M::SPARE, offset, size);
            } else {
                self.m.load(M::T1, M::SPARE, offset, size, false);
                self.m.store(M::T1, M::T2, displacement, size);
            }
        }
        self.m.bind(moved);
        Ok(())
    }

    /// Move the segment `T0` at the guest address `T2` with a lookup for every
    /// field, because its fields may lie in two pages. Without a translation the
    /// runtime repeats the segment in `resume`.
    fn move_fields(
        &mut self,
        elements: ElementLoop,
        access: Access,
        first: u8,
        xlen: u8,
        resume: Label,
    ) {
        let size = elements.bytes();
        for field in 0..access.fields {
            let table = self.tlb_table(!access.load, M::T1);
            let addend = self.m.probe_tlb(table, M::T2, size, resume);
            self.m.alu(Alu::Add, true, M::T1, M::T2, addend);
            self.element_base(M::SPARE, M::T0, size);
            let offset = elements.field_offset(first, field);
            if access.load {
                self.m.load(M::T1, M::T1, 0, size, false);
                self.m.store(M::T1, M::SPARE, offset, size);
            } else {
                self.m.load(M::SPARE, M::SPARE, offset, size, false);
                self.m.store(M::SPARE, M::T1, 0, size);
            }
            self.m
                .alu_imm(Alu::Add, xlen == 64, M::T2, M::T2, size.into());
        }
    }

    /// Move the segment `T0` at the guest address `T2` in single bytes, because
    /// one of its elements lies in two pages. Such an element need not be a
    /// single access. Nothing moves before both pages have a translation, and
    /// without one the runtime continues in `resume`.
    fn move_bytes(
        &mut self,
        elements: ElementLoop,
        access: Access,
        first: u8,
        xlen: u8,
        resume: Label,
    ) {
        const SEGMENT: i32 = frame::OUTGOING;
        let size = elements.bytes();
        let bytes = i64::from(size * access.fields);
        let table = self.tlb_table(!access.load, M::T1);
        let addend = self.m.probe_tlb(table, M::T2, 1, resume);
        self.m.alu(Alu::Add, true, M::T1, M::T2, addend);
        self.m.store(M::T1, M::FRAME, frame::HOST_ADDRESS, 8);
        self.m
            .alu_imm(Alu::Add, xlen == 64, M::T2, M::T2, bytes - 1);
        let table = self.tlb_table(!access.load, M::T1);
        let addend = self.m.probe_tlb(table, M::T2, 1, resume);
        self.m.alu(Alu::Add, true, M::T1, M::T2, addend);
        // The lookup of all bytes failed and that of the first one did not, so
        // the last one lies in the second page.
        self.m.alu_imm(Alu::And, true, M::T2, M::T2, PAGE - 1);
        self.m.alu(Alu::Sub, true, M::T1, M::T1, M::T2);
        self.m.store(M::T1, M::FRAME, frame::NEXT_PAGE, 8);
        self.m.alu_imm(Alu::Add, true, M::T2, M::T2, 1);
        self.m.store(M::T2, M::FRAME, frame::BYTES, 8);

        self.m.store(M::T0, M::FRAME, SEGMENT, 8);
        self.element_base(M::T0, M::T0, size);
        self.m.load(M::T1, M::FRAME, frame::HOST_ADDRESS, 8, false);
        self.m.alu(Alu::Sub, true, M::T2, M::T1, M::T2);
        self.m.alu_imm(Alu::Add, true, M::T2, M::T2, bytes);
        self.copy_bytes(elements, access, first);
        self.m.load(M::T1, M::FRAME, frame::NEXT_PAGE, 8, false);
        self.m.load(M::T2, M::FRAME, frame::BYTES, 8, false);
        self.m.alu(Alu::Add, true, M::T2, M::T2, M::T1);
        self.copy_bytes(elements, access, first);
        self.m.load(M::T0, M::FRAME, SEGMENT, 8, false);
    }

    /// Copy the bytes of a segment at the host addresses from `T1` up to `T2`,
    /// at least one. `T0` is the place of the first one in the group of the
    /// field `first`, relative to its register, and moves on with the fields.
    fn copy_bytes(&mut self, elements: ElementLoop, access: Access, first: u8) {
        let size = elements.bytes();
        let registers = vector_offset(usize::from(first));
        let head = self.m.new_label();
        self.m.bind(head);
        if access.load {
            self.m.load(M::SPARE, M::T1, 0, 1, false);
            self.m.store(M::SPARE, M::T0, registers, 1);
        } else {
            self.m.load(M::SPARE, M::T0, registers, 1, false);
            self.m.store(M::SPARE, M::T1, 0, 1);
        }
        self.m.alu_imm(Alu::Add, true, M::T0, M::T0, 1);
        if access.fields != 1 {
            // The state and its registers are aligned to an element.
            let same_field = self.m.new_label();
            self.m.test_imm(M::T0, u64::from(size - 1));
            self.m.jump_if(Cc::Ne, same_field);
            let to_next = 16 * elements.registers - size;
            self.m.alu_imm(Alu::Add, true, M::T0, M::T0, to_next.into());
            self.m.bind(same_field);
        }
        self.m.alu_imm(Alu::Add, true, M::T1, M::T1, 1);
        self.m.cmp(true, M::T1, M::T2);
        self.m.jump_if(Cc::Ne, head);
    }

    /// Divide element `T0` of `vs2` by `vs1` or `rs1`.
    fn divide_element(
        &mut self,
        elements: ElementLoop,
        signed: bool,
        remainder: bool,
        insn: &Insn,
        xlen: u8,
        state: &RvVectorState,
    ) -> Result<(), LowerError> {
        let size = elements.bytes();
        let wide = size == 8;
        self.m.store(M::T0, M::FRAME, frame::HOST_ADDRESS, 8);
        let has_scalar = (insn.raw >> 12) & 7 == 6;
        if has_scalar {
            let source = state.x_srcs[usize::from(insn.rs1)];
            let value = self.vector_source_in(source, insn.rs1, M::T2)?;
            if elements.bits < u32::from(xlen) {
                self.m.extend(M::T2, value, elements.bits, signed);
            } else if xlen == 32 {
                // The operand is sign-extended to the element width.
                self.m.extend(M::T2, value, 32, wide || signed);
            } else {
                self.m.mov(M::T2, value);
            }
        }
        self.element_base(M::SPARE, M::T0, size);
        if !has_scalar {
            let offset = vector_offset(usize::from(insn.rs1));
            self.m.load(M::T2, M::SPARE, offset, size, signed);
        }
        let offset = vector_offset(usize::from(insn.rs2));
        self.m.load(M::T0, M::SPARE, offset, size, signed);

        // Vector quotients by zero have all bits set like scalar ones.
        if remainder {
            self.m
                .div(signed, wide, DivResults::Remainder, M::T0, M::T2);
            self.m.mov(M::T0, M::T1);
        } else {
            self.m.div(signed, wide, DivResults::Quotient, M::T0, M::T2);
        }
        self.m.load(M::T2, M::FRAME, frame::HOST_ADDRESS, 8, false);
        self.element_base(M::T1, M::T2, size);
        let offset = vector_offset(usize::from(insn.rd));
        self.m.store(M::T0, M::T1, offset, size);
        self.m.mov(M::T0, M::T2);
        Ok(())
    }

    /// Copy the elements of `vs2` that the mask in `vs1` selects to the lowest
    /// elements of `vd`, which overlaps neither.
    fn compress(&mut self, elements: ElementLoop, insn: &Insn) -> Result<(), LowerError> {
        const UPPER_MASK: i32 = frame::OUTGOING;
        let two_words = elements.most > 64;
        self.active_elements(elements.most, false)?;
        let mask = vector_offset(usize::from(insn.rs1));
        if two_words {
            self.m.load(M::T1, M::STATE, mask + 8, 8, false);
            self.m.alu(Alu::And, true, M::T2, M::T2, M::T1);
            self.m.store(M::T2, M::FRAME, UPPER_MASK, 8);
        }
        self.m.load(M::T1, M::STATE, mask, 8, false);
        self.m.alu(Alu::And, true, M::T0, M::T0, M::T1);
        self.m.imm(M::T2, 0);
        self.compress_word(elements, insn, 0);
        if two_words {
            self.m.load(M::T0, M::FRAME, UPPER_MASK, 8, false);
            self.compress_word(elements, insn, 64);
        }
        Ok(())
    }

    /// Append the elements from number `first` on whose bits are set in `T0` to
    /// the `T2` elements that `vd` has already.
    fn compress_word(&mut self, elements: ElementLoop, insn: &Insn, first: i32) {
        let size = elements.bytes();
        let [head, end] = std::array::from_fn(|_| self.m.new_label());
        self.m.cmp_imm(true, M::T0, 0);
        self.m.jump_if(Cc::Eq, end);
        self.m.bind(head);
        self.m.unary(Unary::Ctz, true, M::T1, M::T0);
        self.element_base(M::T1, M::T1, size);
        let source = vector_offset(usize::from(insn.rs2)) + first * size as i32;
        self.m.load(M::T1, M::T1, source, size, false);
        self.element_base(M::SPARE, M::T2, size);
        let target = vector_offset(usize::from(insn.rd));
        self.m.store(M::T1, M::SPARE, target, size);
        self.m.alu_imm(Alu::Add, true, M::T2, M::T2, 1);
        self.m.alu_imm(Alu::Sub, true, M::T1, M::T0, 1);
        self.m.alu(Alu::And, true, M::T0, M::T0, M::T1);
        self.m.cmp_imm(true, M::T0, 0);
        self.m.jump_if(Cc::Ne, head);
        self.m.bind(end);
    }
}
