//! Vector loads and stores.
//!
//! An access whose bytes lie in one page of guest RAM probes the fast TLB once
//! and moves whole registers. Such an access cannot fault, so no element order
//! is observable by the hart. Everything else runs in the runtime.

use rax_model_riscv::{Insn, Op};

use super::masm::{Alu, Cc, Gpr, Label, Masm, Shift, Simd};
use super::values::{csr, vector_offset};
use super::vector::{Facts, effects, element_bits, is_legal, maximum_length};
use super::vector_loop::{ElementLoop, vectors};
use super::{Engine, frame};
use crate::ir::ops::RvVectorState;
use crate::lower::LowerError;

/// Most elements a strided access moves one by one.
const STRIDED_ELEMENTS: u32 = 32;
/// Most elements a masked store tests and moves one by one.
const MASKED_STORE_ELEMENTS: u32 = 16;
/// Most elements in all fields of a segment access.
const SEGMENT_ELEMENTS: u32 = 64;
/// Most elements an indexed access translates and moves one by one.
const INDEXED_ELEMENTS: u32 = 16;
const PAGE: i64 = 4096;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Kind {
    Unit,
    /// Whole registers regardless of `vl` and `vtype`.
    Whole,
    /// `vlm.v` and `vsm.v`: one bit per element.
    Mask,
    /// A strided load that reads one address for every element.
    Broadcast,
    Strided,
    /// Consecutive segments with one element for each register group.
    Segments,
    /// Every element has its own offset, an element of `index_bits`.
    Indexed {
        index_bits: u32,
    },
}

/// Inline implementation of one vector memory instruction.
#[derive(Clone, Copy, Debug)]
pub(super) struct Plan {
    kind: Kind,
    load: bool,
    masked: bool,
    /// Element width in memory, in bits.
    bits: u32,
    /// Elements at the longest vector length.
    most: u32,
    /// Register groups of a segment access, otherwise 1.
    fields: u32,
}

impl Plan {
    pub fn new(insn: &Insn, xlen: u8, facts: Facts) -> Option<Self> {
        if !facts.vstart_zero {
            return None;
        }
        let encoded_bits = match (insn.raw >> 12) & 7 {
            0 => 8,
            5 => 16,
            6 => 32,
            7 => 64,
            _ => return None,
        };
        let masked = insn.raw & (1 << 25) == 0;
        let consecutive = (insn.raw >> 26) & 3 == 0;
        let fields = ((insn.raw >> 29) & 7) + 1;
        let indexed = Kind::Indexed {
            index_bits: encoded_bits,
        };
        let (kind, load) = match insn.op {
            Op::Vle | Op::Vleff => (Kind::Unit, true),
            Op::Vse => (Kind::Unit, false),
            Op::Vlre => (Kind::Whole, true),
            Op::Vsre => (Kind::Whole, false),
            Op::Vlm => (Kind::Mask, true),
            Op::Vsm => (Kind::Mask, false),
            Op::Vlse if insn.rs2 == 0 => (Kind::Broadcast, true),
            Op::Vlse => (Kind::Strided, true),
            Op::Vsse => (Kind::Strided, false),
            Op::Vlseg if consecutive => (Kind::Segments, true),
            Op::Vsseg if consecutive => (Kind::Segments, false),
            Op::Vlxei => (indexed, true),
            Op::Vsxei => (indexed, false),
            _ => return None,
        };
        let (vtype, most) = if kind == Kind::Whole {
            // Legality does not depend on the vector type.
            (0, fields * 128 / encoded_bits)
        } else {
            let vtype = facts.vtype?;
            (vtype, maximum_length(vtype))
        };
        let supported = match kind {
            Kind::Unit if masked => load || most <= MASKED_STORE_ELEMENTS,
            Kind::Strided => !masked && most <= STRIDED_ELEMENTS,
            Kind::Segments => fields * most <= SEGMENT_ELEMENTS,
            Kind::Indexed { .. } => most <= INDEXED_ELEMENTS,
            _ => !masked,
        };
        (supported && is_legal(insn, xlen, vtype)).then_some(Self {
            kind,
            load,
            masked,
            bits: match kind {
                Kind::Indexed { .. } => element_bits(vtype),
                _ => encoded_bits,
            },
            most,
            fields: if kind == Kind::Segments { fields } else { 1 },
        })
    }

    /// Bytes accessed for `elements` elements.
    fn bytes(&self, elements: u32) -> u32 {
        match self.kind {
            Kind::Mask => elements.div_ceil(8),
            _ => elements * self.fields * self.bits / 8,
        }
    }

    /// Registers of one group and the elements in each of them.
    fn group(&self) -> (u32, u32) {
        let lanes = (128 / self.bits).min(self.most);
        (self.most / lanes, lanes)
    }
}

/// Split `bytes` below 16 into naturally aligned pieces of (offset, size).
fn pieces(bytes: u32) -> impl Iterator<Item = (u32, u32)> {
    [8u32, 4, 2, 1]
        .into_iter()
        .filter(move |size| bytes & size != 0)
        .map(move |size| (bytes & !(2 * size - 1) & 15, size))
}

impl<'a, M: Masm> Engine<'a, M> {
    pub(super) fn lower_vector_access(
        &mut self,
        plan: Plan,
        insn: Insn,
        xlen: u8,
        state: &'a RvVectorState,
    ) -> Result<(), LowerError> {
        let known_length = self.state.facts.vl.map(u32::from);
        let elements = match (plan.kind, known_length) {
            (Kind::Whole, _) => plan.most,
            (Kind::Unit | Kind::Mask | Kind::Strided, Some(length)) if !plan.masked => length,
            _ => plan.most,
        };
        if elements == 0 {
            return self.finish_vector();
        }
        let done = self.m.new_label();
        let slow = self.cold(move |e| {
            match plan.kind {
                Kind::Unit | Kind::Whole | Kind::Mask if !plan.masked => {
                    e.cross_page(plan, insn, xlen, state, done)?;
                }
                // The elements lie in several pages.
                Kind::Unit | Kind::Strided | Kind::Segments => {
                    match ElementLoop::new(&insn, xlen, e.state.facts, true) {
                        Some(elements) => e.lower_element_loop(elements, insn, xlen, state)?,
                        None => e.call_vector(&insn, xlen, state)?,
                    }
                }
                _ => e.call_vector(&insn, xlen, state)?,
            }
            e.m.jump(done);
            Ok(())
        });
        if plan.kind != Kind::Whole && !plan.masked && elements == plan.most {
            // The last pass of a loop usually has a shorter vector.
            let partial = if matches!(plan.kind, Kind::Broadcast | Kind::Strided) {
                slow
            } else {
                self.cold(move |e| {
                    match (plan.kind, plan.load) {
                        (Kind::Segments, _) => {
                            e.move_segments(plan, &insn, state, slow, true)?;
                        }
                        (Kind::Indexed { index_bits }, _) => {
                            e.move_indexed(plan, index_bits, insn, xlen, state, done, true)?;
                        }
                        (Kind::Mask, true) => e.load_mask_bytes(plan, &insn, state, slow)?,
                        (_, true) => e.load_active(plan, &insn, state, slow)?,
                        (_, false) => e.store_partial(plan, &insn, state, slow)?,
                    }
                    e.m.jump(done);
                    Ok(())
                })
            };
            self.require_full_length(plan.most, partial)?;
        }
        match plan.kind {
            Kind::Unit if plan.masked && plan.load => {
                self.load_active(plan, &insn, state, slow)?;
            }
            Kind::Unit if plan.masked => self.store_active(plan, &insn, state, slow)?,
            Kind::Unit | Kind::Whole | Kind::Mask => {
                let bytes = plan.bytes(elements);
                self.translate_vector(&insn, state, bytes, slow)?;
                self.move_registers(plan.load, insn.rd, bytes);
            }
            Kind::Broadcast => {
                self.translate_vector(&insn, state, plan.bits / 8, slow)?;
                self.broadcast(plan, insn.rd);
            }
            Kind::Strided => self.move_strided(plan, &insn, xlen, state, elements, slow)?,
            Kind::Segments => self.move_segments(plan, &insn, state, slow, plan.masked)?,
            Kind::Indexed { index_bits } => {
                self.move_indexed(plan, index_bits, insn, xlen, state, done, plan.masked)?;
            }
        }
        self.m.bind(done);
        self.finish_vector()
    }

    /// Host address of the access in `T1`.
    fn translate_vector(
        &mut self,
        insn: &Insn,
        state: &RvVectorState,
        bytes: u32,
        slow: Label,
    ) -> Result<(), LowerError> {
        let source = state.x_srcs[usize::from(insn.rs1)];
        let address = self.vector_source(source, insn.rs1)?;
        let table = self.tlb_table(insn.raw & 0x20 != 0, M::T1);
        let addend = self.m.probe_tlb(table, address, bytes, slow);
        self.m.alu(Alu::Add, true, M::T1, address, addend);
        Ok(())
    }

    /// Move consecutive bytes that lie in two pages. Compilers only align
    /// vectors in memory to their elements, so loops contain such accesses. The
    /// data passes through the state copy of the registers.
    fn cross_page(
        &mut self,
        plan: Plan,
        insn: Insn,
        xlen: u8,
        state: &'a RvVectorState,
        done: Label,
    ) -> Result<(), LowerError> {
        let runtime = self.cold(move |e| {
            e.call_vector(&insn, xlen, state)?;
            e.m.jump(done);
            Ok(())
        });
        let source = state.x_srcs[usize::from(insn.rs1)];
        let address = self.vector_source(source, insn.rs1)?;
        let table = self.tlb_table(!plan.load, M::T1);
        let addend = self.m.probe_tlb(table, address, 1, runtime);
        self.m.alu(Alu::Add, true, M::T1, address, addend);
        self.m.store(M::T1, M::FRAME, frame::HOST_ADDRESS, 8);
        // Bytes up to the end of the first page.
        self.m.alu_imm(Alu::And, true, M::T2, address, PAGE - 1);
        self.m.imm(M::T1, PAGE as u64);
        self.m.alu(Alu::Sub, true, M::T2, M::T1, M::T2);
        self.m.alu(Alu::Add, true, M::T0, address, M::T2);
        self.m.store(M::T0, M::FRAME, frame::NEXT_PAGE, 8);
        match self.state.facts.vl {
            _ if plan.kind == Kind::Whole => self.m.imm(M::T0, u64::from(plan.bytes(plan.most))),
            Some(length) => self.m.imm(M::T0, u64::from(plan.bytes(length.into()))),
            None => self.active_bytes(plan)?,
        }
        self.m.store(M::T0, M::FRAME, frame::BYTES, 8);
        // A short vector can end in the first page, and the second one may not
        // be accessible.
        let found = self.m.new_label();
        self.m.cmp(true, M::T2, M::T0);
        self.m.jump_if(Cc::Uge, found);
        self.m.load(M::T0, M::FRAME, frame::NEXT_PAGE, 8, false);
        let table = self.tlb_table(!plan.load, M::T1);
        let addend = self.m.probe_tlb(table, M::T0, 1, runtime);
        self.m.alu(Alu::Add, true, M::T0, M::T0, addend);
        // Both parts use offsets from the start of the access.
        self.m.alu(Alu::Sub, true, M::T0, M::T0, M::T2);
        self.m.store(M::T0, M::FRAME, frame::NEXT_PAGE, 8);
        self.m.bind(found);

        self.m.load(M::T0, M::FRAME, frame::BYTES, 8, false);
        self.m.cmp(true, M::T2, M::T0);
        self.m.select(Cc::Ult, M::T2, M::T2, M::T0);

        let effects = effects(insn.raw, xlen, self.state.facts);
        self.publish(vectors(effects.uses));
        self.state.dirty = self.state.dirty.minus(vectors(effects.uses));
        let size = plan.bits / 8;
        let copied = self.m.new_label();
        if size > 1 {
            // One of the misaligned elements lies in both pages. Such elements
            // need not be single accesses.
            let bytewise = self.cold(move |e| {
                e.copy_both_parts(plan.load, insn.rd, 1);
                e.m.jump(copied);
                Ok(())
            });
            self.m.test_imm(M::T2, u64::from(size - 1));
            self.m.jump_if(Cc::Ne, bytewise);
        }
        self.copy_both_parts(plan.load, insn.rd, size);
        self.m.bind(copied);
        self.reload(vectors(effects.defs));
        Ok(())
    }

    /// Copy the bytes that [`Self::cross_page`] has looked up, in units of
    /// `size` bytes. `T2` is the number of bytes in the first page.
    fn copy_both_parts(&mut self, load: bool, first: u8, size: u32) {
        self.m.mov(M::T0, M::STATE);
        self.m.alu(Alu::Add, true, M::T2, M::T2, M::STATE);
        self.m.load(M::T1, M::FRAME, frame::HOST_ADDRESS, 8, false);
        self.copy_registers(load, first, size);
        self.m.load(M::T2, M::FRAME, frame::BYTES, 8, false);
        self.m.alu(Alu::Add, true, M::T2, M::T2, M::STATE);
        self.m.load(M::T1, M::FRAME, frame::NEXT_PAGE, 8, false);
        self.copy_registers(load, first, size);
    }

    /// Copy bytes between memory and the state copy of the registers from
    /// `first`, in units of `size` bytes. `T0` minus the state pointer is the
    /// offset of the first byte and `T2` marks the end in the same way. `T1` is
    /// the host address for offset 0. `T0` ends at `T2`.
    fn copy_registers(&mut self, load: bool, first: u8, size: u32) {
        let registers = vector_offset(usize::from(first));
        let [head, tail, end] = std::array::from_fn(|_| self.m.new_label());
        self.m.alu(Alu::Sub, true, M::T1, M::T1, M::STATE);
        self.m.bind(head);
        self.m.alu_imm(Alu::Add, true, M::SPARE, M::T0, 16);
        self.m.cmp(true, M::SPARE, M::T2);
        self.m.jump_if(Cc::Ugt, tail);
        if load {
            self.m.fload_indexed(M::V3, M::T1, M::T0, 16);
            self.m.fstore(M::V3, M::T0, registers, 16);
        } else {
            self.m.fload(M::V3, M::T0, registers, 16);
            self.m.fstore_indexed(M::V3, M::T1, M::T0, 16);
        }
        self.m.alu_imm(Alu::Add, true, M::T0, M::T0, 16);
        self.m.jump(head);
        self.m.bind(tail);
        self.m.cmp(true, M::T0, M::T2);
        self.m.jump_if(Cc::Uge, end);
        if load {
            self.m.load_indexed(M::SPARE, M::T1, M::T0, size, false);
            self.m.store(M::SPARE, M::T0, registers, size);
        } else {
            self.m.load(M::SPARE, M::T0, registers, size, false);
            self.m.store_indexed(M::SPARE, M::T1, M::T0, size);
        }
        self.m.alu_imm(Alu::Add, true, M::T0, M::T0, size.into());
        self.m.jump(tail);
        self.m.bind(end);
    }

    /// Move `bytes` between memory at `T1` and the registers from `first`.
    fn move_registers(&mut self, load: bool, first: u8, bytes: u32) {
        let whole = bytes / 16;
        for i in 0..whole {
            let register = first + i as u8;
            let offset = i as i32 * 16;
            if load {
                let home = self.vector_home(register);
                self.m.fload(home, M::T1, offset, 16);
                self.define_vector(register, home);
            } else {
                let value = self.vector_operand(register, M::V3);
                self.m.fstore(value, M::T1, offset, 16);
            }
        }
        if bytes % 16 == 0 {
            return;
        }
        // Tail bytes of a loaded register keep their value.
        let register = first + whole as u8;
        let value = self.vector_operand(register, M::V3);
        for (offset, size) in pieces(bytes % 16) {
            let address = (whole * 16 + offset) as i32;
            if load {
                self.m.load(M::T2, M::T1, address, size, false);
                self.m.insert_lane(8 * size, value, offset / size, M::T2);
            } else {
                self.m.extract_lane(8 * size, M::T2, value, offset / size);
                self.m.store(M::T2, M::T1, address, size);
            }
        }
        if load {
            self.define_vector(register, value);
        }
    }

    /// Register in which to compute a new value of vector register `n`.
    fn vector_home(&self, n: u8) -> Simd {
        self.regions.vector_pins[usize::from(n & 31)].unwrap_or(M::V3)
    }

    /// Load a whole group and keep the elements that are active. Inactive
    /// elements in guest RAM can be read without an effect.
    fn load_active(
        &mut self,
        plan: Plan,
        insn: &Insn,
        state: &RvVectorState,
        slow: Label,
    ) -> Result<(), LowerError> {
        let bytes = plan.bytes(plan.most);
        self.translate_vector(insn, state, bytes, slow)?;
        self.m.store(M::T1, M::FRAME, frame::HOST_ADDRESS, 8);
        self.active_element_lanes(plan.bits, plan.most, plan.masked)?;
        for i in 0..bytes.div_ceil(16) {
            let register = insn.rd + i as u8;
            self.active_lanes(plan.bits, M::V2, i);
            self.m.load(M::T1, M::FRAME, frame::HOST_ADDRESS, 8, false);
            self.m.fload(M::V3, M::T1, i as i32 * 16, bytes.min(16));
            let old = self.vector_operand(register, M::V0);
            self.m.vselect(M::V3, M::V2, M::V3, old);
            self.define_vector(register, M::V3);
        }
        Ok(())
    }

    /// Bytes accessed below `vl` in `T0`.
    fn active_bytes(&mut self, plan: Plan) -> Result<(), LowerError> {
        let vl = self.value(csr(0xc20), M::T0)?;
        if plan.kind == Kind::Mask {
            self.m.alu_imm(Alu::Add, true, M::T0, vl, 7);
            self.m.shift_imm(Shift::Shr, true, M::T0, M::T0, 3);
        } else {
            let size = (plan.bits / 8).trailing_zeros();
            self.m.shift_imm(Shift::Shl, true, M::T0, vl, size);
        }
        Ok(())
    }

    /// `vlm.v` of fewer bytes than the longest vector has.
    fn load_mask_bytes(
        &mut self,
        plan: Plan,
        insn: &Insn,
        state: &RvVectorState,
        slow: Label,
    ) -> Result<(), LowerError> {
        let bytes = plan.bytes(plan.most);
        self.translate_vector(insn, state, bytes, slow)?;
        if bytes == 1 {
            self.m.load(M::T1, M::T1, 0, 1, false);
            self.m.fmov_from_gpr(true, M::V3, M::T1);
        } else {
            self.m.fload(M::V3, M::T1, 0, bytes);
        }
        self.active_bytes(plan)?;
        self.m.imm(M::T1, 1);
        self.m.shift(Shift::Shl, true, M::T0, M::T1, M::T0);
        self.m.alu_imm(Alu::Sub, true, M::T0, M::T0, 1);
        self.m.lane_mask_from_gpr(8, M::V2, M::T0, 0);
        let old = self.vector_operand(insn.rd, M::V0);
        self.m.vselect(M::V3, M::V2, M::V3, old);
        self.define_vector(insn.rd, M::V3);
        Ok(())
    }

    /// Store the bytes below `vl`: whole registers while enough bytes are left,
    /// then one piece for each set bit of the rest.
    fn store_partial(
        &mut self,
        plan: Plan,
        insn: &Insn,
        state: &RvVectorState,
        slow: Label,
    ) -> Result<(), LowerError> {
        let bytes = plan.bytes(plan.most);
        self.translate_vector(insn, state, bytes, slow)?;
        self.active_bytes(plan)?;
        let rest = self.m.new_label();
        for i in 0..bytes.div_ceil(16) {
            let value = self.vector_operand(insn.rd + i as u8, M::V3);
            self.m.vmov(M::V3, value);
            self.m.cmp_imm(true, M::T0, 16);
            self.m.jump_if(Cc::Ult, rest);
            self.m.fstore(M::V3, M::T1, 0, 16);
            self.m.alu_imm(Alu::Add, true, M::T1, M::T1, 16);
            self.m.alu_imm(Alu::Sub, true, M::T0, M::T0, 16);
        }
        self.m.bind(rest);
        for size in [8, 4, 2, 1] {
            let next = self.m.new_label();
            self.m.test_imm(M::T0, u64::from(size));
            self.m.jump_if(Cc::Eq, next);
            if size == 1 {
                self.m.extract_lane(8, M::T2, M::V3, 0);
                self.m.store(M::T2, M::T1, 0, 1);
            } else {
                self.m.fstore(M::V3, M::T1, 0, size);
                self.m.extract_bytes(M::V3, M::V3, M::V3, size);
                self.m
                    .alu_imm(Alu::Add, true, M::T1, M::T1, i64::from(size));
            }
            self.m.bind(next);
        }
        Ok(())
    }

    /// Store the elements `v0` selects.
    fn store_active(
        &mut self,
        plan: Plan,
        insn: &Insn,
        state: &RvVectorState,
        slow: Label,
    ) -> Result<(), LowerError> {
        let bytes = plan.bytes(plan.most);
        self.translate_vector(insn, state, bytes, slow)?;
        self.m.store(M::T1, M::FRAME, frame::HOST_ADDRESS, 8);
        self.active_element_lanes(plan.bits, plan.most, true)?;
        self.m.load(M::T1, M::FRAME, frame::HOST_ADDRESS, 8, false);
        let size = plan.bits / 8;
        let lanes = 128 / plan.bits;
        for element in 0..plan.most {
            let register = insn.rd + (element / lanes) as u8;
            let next = self.m.new_label();
            self.m.test_imm(M::T0, 1 << element);
            self.m.jump_if(Cc::Eq, next);
            let value = self.vector_operand(register, M::V3);
            self.m
                .extract_lane(plan.bits, M::T2, value, element % lanes);
            self.m.store(M::T2, M::T1, (element * size) as i32, size);
            self.m.bind(next);
        }
        Ok(())
    }

    /// Move the elements of consecutive segments one by one. With `active` only
    /// those that `vl` and the mask select.
    fn move_segments(
        &mut self,
        plan: Plan,
        insn: &Insn,
        state: &RvVectorState,
        slow: Label,
        active: bool,
    ) -> Result<(), LowerError> {
        self.translate_vector(insn, state, plan.bytes(plan.most), slow)?;
        if active {
            self.m.store(M::T1, M::FRAME, frame::HOST_ADDRESS, 8);
            self.active_elements(plan.most, plan.masked)?;
            self.m.load(M::T1, M::FRAME, frame::HOST_ADDRESS, 8, false);
        }
        if plan.load {
            self.load_segments(plan, insn.rd, active);
        } else {
            self.store_segments(plan, insn.rd, active);
        }
        Ok(())
    }

    /// Load the segments at `T1`. Elements that are not in `T0` can be read
    /// without an effect.
    fn load_segments(&mut self, plan: Plan, first: u8, active: bool) {
        let size = plan.bits / 8;
        let (registers, lanes) = plan.group();
        for field in 0..plan.fields {
            for i in 0..registers {
                let register = first + (field * registers + i) as u8;
                let value = if active {
                    M::V3
                } else {
                    self.vector_operand(register, M::V3)
                };
                for lane in 0..lanes {
                    let offset = ((i * lanes + lane) * plan.fields + field) * size;
                    self.m.load(M::T2, M::T1, offset as i32, size, false);
                    self.m.insert_lane(plan.bits, value, lane, M::T2);
                }
                if active {
                    self.active_lanes(plan.bits, M::V2, i);
                    let old = self.vector_operand(register, M::V0);
                    self.m.vselect(M::V3, M::V2, M::V3, old);
                    self.m.load(M::T1, M::FRAME, frame::HOST_ADDRESS, 8, false);
                }
                self.define_vector(register, value);
            }
        }
    }

    /// Store the segments at `T1`, with `active` those selected by `T0`.
    fn store_segments(&mut self, plan: Plan, first: u8, active: bool) {
        let size = plan.bits / 8;
        let (registers, lanes) = plan.group();
        for element in 0..plan.most {
            let next = self.m.new_label();
            if active {
                self.m.test_imm(M::T0, 1 << element);
                self.m.jump_if(Cc::Eq, next);
            }
            for field in 0..plan.fields {
                let register = first + (field * registers + element / lanes) as u8;
                let value = self.vector_operand(register, M::V3);
                self.m
                    .extract_lane(plan.bits, M::T2, value, element % lanes);
                let offset = (element * plan.fields + field) * size;
                self.m.store(M::T2, M::T1, offset as i32, size);
            }
            self.m.bind(next);
        }
    }

    /// Path to `resume` with the number of an element in `T2`.
    fn resume_at(&mut self, element: u32, resume: Label) -> Label {
        self.cold(move |e| {
            e.m.imm(M::T2, u64::from(element));
            e.m.jump(resume);
            Ok(())
        })
    }

    /// Translate and move the elements of an indexed access one by one. With
    /// `active` only those that `vl` and the mask select. When a translation
    /// misses, the runtime continues with the first element that has no effect
    /// yet.
    #[allow(clippy::too_many_arguments)]
    fn move_indexed(
        &mut self,
        plan: Plan,
        index_bits: u32,
        insn: Insn,
        xlen: u8,
        state: &'a RvVectorState,
        done: Label,
        active: bool,
    ) -> Result<(), LowerError> {
        let size = plan.bits / 8;
        let (registers, lanes) = plan.group();
        let index_lanes = 128 / index_bits;
        if active {
            self.active_elements(plan.most, plan.masked)?;
        }
        let mut indices = M::V0;
        for i in 0..registers {
            let register = insn.rd + i as u8;
            let first = i * lanes;
            let resume = self.cold(move |e| {
                e.define(csr(0x008), M::T2)?;
                e.call_vector(&insn, xlen, state)?;
                e.m.jump(done);
                Ok(())
            });
            let mut miss = self.resume_at(first, resume);
            let mut value = self.vector_operand(register, M::V3);
            if plan.load {
                // The runtime reads the register again after a miss.
                self.m.vmov(M::V3, value);
                value = M::V3;
            }
            for lane in 0..lanes {
                let element = first + lane;
                if !plan.load && lane != 0 {
                    miss = self.resume_at(element, resume);
                }
                if element % index_lanes == 0 {
                    let group = insn.rs2 + (element / index_lanes) as u8;
                    indices = self.vector_operand(group, M::V0);
                }
                let next = self.m.new_label();
                if active {
                    self.m.test_imm(M::T0, 1 << element);
                    self.m.jump_if(Cc::Eq, next);
                }
                let base = state.x_srcs[usize::from(insn.rs1)];
                let base = self.vector_source_in(base, insn.rs1, M::T1)?;
                self.m
                    .extract_lane(index_bits, M::T2, indices, element % index_lanes);
                self.m.alu(Alu::Add, xlen == 64, M::T2, M::T2, base);
                let table = self.tlb_table(!plan.load, M::T1);
                let addend = self.m.probe_tlb(table, M::T2, size, miss);
                self.m.alu(Alu::Add, true, M::T2, M::T2, addend);
                if plan.load {
                    self.m.load(M::T1, M::T2, 0, size, false);
                    self.m.insert_lane(plan.bits, value, lane, M::T1);
                } else {
                    self.m.extract_lane(plan.bits, M::T1, value, lane);
                    self.m.store(M::T1, M::T2, 0, size);
                }
                self.m.bind(next);
            }
            if plan.load {
                self.define_vector(register, value);
            }
        }
        Ok(())
    }

    fn broadcast(&mut self, plan: Plan, first: u8) {
        self.m.load(M::T0, M::T1, 0, plan.bits / 8, false);
        self.m.splat_gpr(plan.bits, M::V1, M::T0);
        let bytes = plan.bytes(plan.most);
        if bytes < 16 {
            let value = self.vector_operand(first, M::V3);
            self.m.insert_low(8 * bytes, value, M::V1);
            self.define_vector(first, value);
            return;
        }
        for i in 0..bytes / 16 {
            self.define_vector(first + i as u8, M::V1);
        }
    }

    /// Move the first `elements` one by one after checking that all of them are
    /// in the page of the first one.
    fn move_strided(
        &mut self,
        plan: Plan,
        insn: &Insn,
        xlen: u8,
        state: &RvVectorState,
        elements: u32,
        slow: Label,
    ) -> Result<(), LowerError> {
        let size = plan.bits / 8;
        let stride = self.strided_step(insn, xlen, state)?;
        // With a distance below one page the product below cannot overflow.
        self.m.alu_imm(Alu::Add, true, M::T1, stride, PAGE);
        self.m.cmp_imm(true, M::T1, 2 * PAGE);
        self.m.jump_if(Cc::Uge, slow);
        self.m.imm(M::T1, u64::from(elements - 1));
        self.m.mul(true, M::T1, stride, M::T1);
        let source = state.x_srcs[usize::from(insn.rs1)];
        let address = self.vector_source(source, insn.rs1)?;
        self.m.alu(Alu::Add, true, M::T1, M::T1, address);
        self.m.store(M::T1, M::FRAME, frame::HOST_ADDRESS, 8);
        self.m.alu(Alu::Xor, true, M::T1, M::T1, address);
        self.m
            .shift_imm(Shift::Shr, true, M::T1, M::T1, PAGE.trailing_zeros());
        self.m.cmp_imm(true, M::T1, 0);
        self.m.jump_if(Cc::Ne, slow);
        self.m.load(M::T1, M::FRAME, frame::HOST_ADDRESS, 8, false);
        self.m.alu_imm(Alu::And, true, M::T1, M::T1, PAGE - 1);
        self.m.cmp_imm(true, M::T1, PAGE - i64::from(size));
        self.m.jump_if(Cc::Ugt, slow);

        let table = self.tlb_table(!plan.load, M::T1);
        let addend = self.m.probe_tlb(table, address, size, slow);
        self.m.alu(Alu::Add, true, M::T1, address, addend);
        let lanes = 128 / plan.bits;
        for register in 0..elements.div_ceil(lanes) {
            let number = insn.rd + register as u8;
            let value = self.vector_operand(number, M::V3);
            for lane in 0..lanes.min(elements - register * lanes) {
                if plan.load {
                    self.m.load(M::T0, M::T1, 0, size, false);
                    self.m.insert_lane(plan.bits, value, lane, M::T0);
                } else {
                    self.m.extract_lane(plan.bits, M::T0, value, lane);
                    self.m.store(M::T0, M::T1, 0, size);
                }
                self.m.alu(Alu::Add, true, M::T1, M::T1, stride);
            }
            if plan.load {
                self.define_vector(number, value);
            }
        }
        Ok(())
    }

    /// Signed distance between elements, in a register other than `T0` and
    /// `T1`.
    fn strided_step(
        &mut self,
        insn: &Insn,
        xlen: u8,
        state: &RvVectorState,
    ) -> Result<Gpr, LowerError> {
        let source = state.x_srcs[usize::from(insn.rs2)];
        let stride = self.vector_source(source, insn.rs2)?;
        if xlen == 32 {
            self.m.extend(M::T2, stride, 32, true);
        } else if stride == M::T0 {
            self.m.mov(M::T2, stride);
        } else {
            return Ok(stride);
        }
        Ok(M::T2)
    }
}

#[cfg(test)]
mod tests {
    use super::pieces;

    #[test]
    fn tails_split_into_aligned_pieces() {
        for bytes in 1..16u32 {
            let mut next = 0;
            for (offset, size) in pieces(bytes) {
                assert_eq!(offset, next);
                assert_eq!(offset % size, 0);
                next += size;
            }
            assert_eq!(next, bytes);
        }
    }
}
