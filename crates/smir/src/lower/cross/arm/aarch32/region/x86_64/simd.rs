//! VFP and Advanced SIMD instructions.
//!
//! The extension registers are in memory, because their S, D and Q views
//! overlap, and XMM8-XMM15 have [copies](super::copies) of some. XMM0-XMM7
//! are free within one instruction.

use super::super::FPSCR_MODES;
use super::super::copies::View;
use super::super::emit::HostEmitter;
use super::super::op::{Insn, Op};
use super::super::simd::{LaneTarget, LaneTransfer, SimdOp};
use super::super::vector::Vector;
use super::asm::{Arith, Cond, RAX, RCX, RDX, Reg, Rm, mem};
use super::{
    C, Class, Emitter, Label, N, Strategy, Stub, V, Z, collect_exceptions, guest, product, state,
};
use crate::abi::aarch32::region::A32NativeState;

/// Holds copied data.
const DATA: Reg = 0;

/// Where an operation goes on for the cases that the runtime handles.
#[derive(Clone, Copy, Debug)]
pub(super) struct Special {
    /// Runs the instruction in the runtime, which replaces the native code.
    /// Nothing may have been stored before a branch there. The exceptions
    /// raised until then must be a subset of those of the instruction.
    pub(super) entry: Label,
    /// Follows the instruction.
    resume: Label,
}

/// Whether the code uses floating-point arithmetic. The sums of BF16 products
/// do, although the floating-point control bits do not affect them.
fn computes_with_floats(vector: &Vector) -> bool {
    match *vector {
        Vector::Product { op, .. } => !product::is_integer(op),
        _ => vector.is_floating(),
    }
}

impl Emitter {
    /// How the code for a data-processing operation is built.
    pub(super) fn strategy(&self, op: &SimdOp) -> Strategy {
        match op {
            SimdOp::Scalar(scalar) => self.scalar_strategy(scalar),
            SimdOp::Vector(vector) if computes_with_floats(vector) => self.float_strategy(vector),
            SimdOp::Vector(vector) => self.vector_strategy(vector),
            _ => Strategy::Helper,
        }
    }

    /// Prepares the special cases of an instruction with the given site.
    fn special(&mut self, site: u32) -> Special {
        let resume = self.asm.new_label();
        if let Some(entry) = self.route.retreat {
            return Special { entry, resume };
        }
        let entry = self.asm.new_label();
        self.stubs.push(Stub::Service {
            entry,
            site,
            retry: resume,
            resume,
        });
        Special { entry, resume }
    }

    /// Emits an operation on the extension registers alone. Its code finds
    /// the vector pointer in RCX and may change RAX and RDX.
    fn register_operation(&mut self, op: &SimdOp, site: u32) -> Class {
        let special = match self.strategy(op) {
            Strategy::Helper => {
                self.serve(site);
                return Class::Helper;
            }
            Strategy::Checked => Some(self.special(site)),
            Strategy::Inline => None,
        };
        // An inline operation has no use for the label.
        let entry = special.map_or(self.exit, |special| special.entry);
        self.vector_pointer();
        match op {
            SimdOp::Scalar(scalar) => self.scalar(scalar, entry),
            SimdOp::Vector(vector) if computes_with_floats(vector) => {
                self.vector_float(vector, entry);
            }
            SimdOp::Vector(vector) => self.vector(vector),
            op => unreachable!("{op:?} has the strategy of a helper"),
        }
        if let Some(special) = special {
            self.bind(special.resume);
        }
        Class::Native
    }

    pub(super) fn simd(&mut self, insn: &Insn, site: u32) -> Option<Class> {
        const VALUE: Rm = Rm::Reg(RAX);
        let Op::Simd(op) = insn.op else {
            return None;
        };
        match op {
            SimdOp::Helper | SimdOp::Scalar(_) | SimdOp::Vector(_) => {
                return Some(self.register_operation(&op, site));
            }
            SimdOp::LoadWords {
                first,
                words,
                element,
                address,
            } => {
                let access = self.access(&address, u32::from(words) * 4, false, site);
                self.vector_pointer();
                self.load_words(View { first, words }, element, access.offset);
                self.write_back(&access);
                self.finish_access(&access);
            }
            SimdOp::StoreWords {
                first,
                words,
                element,
                address,
            } => {
                let access = self.access(&address, u32::from(words) * 4, true, site);
                self.vector_pointer();
                self.store_words(View { first, words }, element, access.offset);
                self.write_back(&access);
                self.finish_access(&access);
            }
            SimdOp::CoreToWords { first, rt, rt2 } => {
                self.vector_pointer();
                self.asm.movd_to_xmm(DATA, guest(rt));
                let words = if let Some(rt2) = rt2 {
                    self.asm.insert_doubleword(DATA, guest(rt2), 1);
                    2
                } else {
                    1
                };
                self.store_view(View { first, words }, DATA, true);
            }
            SimdOp::WordsToCore { first, rt, rt2 } => {
                self.vector_pointer();
                for (index, register) in [Some(rt), rt2].into_iter().flatten().enumerate() {
                    self.asm
                        .mov(RAX, mem(RCX, 4 * (u32::from(first) + index as u32)));
                    self.asm.store(guest(register), RAX);
                }
            }
            SimdOp::LoadHalf { first, address } => {
                let access = self.access(&address, 2, false, site);
                self.vector_pointer();
                self.asm.zero_extend_16(RDX, access.host());
                self.order_bytes(RDX, 2);
                self.store_view_from_core(View { first, words: 1 }, RDX);
                self.write_back(&access);
                self.finish_access(&access);
            }
            SimdOp::StoreHalf { first, address } => {
                let access = self.access(&address, 2, true, site);
                self.vector_pointer();
                self.copy_element(RAX, access.offset, RCX, u32::from(first) * 4, 1);
                self.write_back(&access);
                self.finish_access(&access);
            }
            SimdOp::CoreToHalf { first, rt } => {
                self.vector_pointer();
                self.asm.zero_extend_16(RAX, guest(rt));
                self.store_view_from_core(View { first, words: 1 }, RAX);
            }
            SimdOp::LoadStructures { layout, address } => {
                let access = self.access(&address, u32::from(layout.bytes()), false, site);
                self.vector_pointer();
                self.load_structures(layout, access.offset);
                self.write_back(&access);
                self.finish_access(&access);
            }
            SimdOp::StoreStructures { layout, address } => {
                let access = self.access(&address, u32::from(layout.bytes()), true, site);
                self.vector_pointer();
                self.store_structures(layout, access.offset);
                self.write_back(&access);
                self.finish_access(&access);
            }
            SimdOp::LoadLane { lane, address } => {
                let access = self.access(&address, u32::from(lane.bytes()), false, site);
                self.vector_pointer();
                self.load_lanes(&lane, access.offset);
                self.write_back(&access);
                self.finish_access(&access);
            }
            SimdOp::StoreLane { lane, address } => {
                let access = self.access(&address, u32::from(lane.bytes()), true, site);
                self.vector_pointer();
                if let LaneTarget::One(index) = lane.target {
                    for (stream, register) in lane.registers().enumerate() {
                        let byte = u32::from(register) * 8 + (u32::from(index) << lane.size);
                        let offset = access.offset + ((stream as u32) << lane.size);
                        self.copy_element(RAX, offset, RCX, byte, lane.size);
                    }
                }
                self.write_back(&access);
                self.finish_access(&access);
            }
            SimdOp::InsertLane { byte, size, rt } => {
                self.vector_pointer();
                self.asm.mov(RAX, guest(rt));
                self.store_element(byte, size.ilog2() as u8, RAX);
            }
            SimdOp::ExtractLane {
                byte,
                size,
                signed,
                rt,
            } => {
                self.vector_pointer();
                let lane = mem(RCX, u32::from(byte));
                match (size, signed) {
                    (1, false) => self.asm.zero_extend_8(RAX, lane),
                    (1, true) => self.asm.sign_extend_8(RAX, lane),
                    (2, false) => self.asm.zero_extend_16(RAX, lane),
                    (2, true) => self.asm.sign_extend_16(RAX, lane),
                    _ => self.asm.mov(RAX, lane),
                }
                self.asm.store(guest(rt), RAX);
            }
            SimdOp::Duplicate { d, quad, size, rt } => {
                self.duplicate_element(DATA, guest(rt), size.ilog2() as u8);
                self.vector_pointer();
                self.store_vector(d, DATA, quad);
            }
            SimdOp::CopyWords { to, from, words } => {
                self.vector_pointer();
                self.load_low(DATA, View { first: from, words });
                self.store_view(View { first: to, words }, DATA, false);
            }
            SimdOp::FlagsFromFpscr => {
                self.asm.mov(RAX, state(A32NativeState::FPSCR_OFFSET));
                for (flag, bit) in [(N, 31), (Z, 30), (C, 29), (V, 28)] {
                    self.asm.bit_test(VALUE, bit);
                    self.asm.setcc(Cond::Below, flag);
                }
            }
            SimdOp::ReadFpscr { rt } => {
                collect_exceptions(&mut self.asm);
                self.asm.mov(RAX, state(A32NativeState::FPSCR_OFFSET));
                self.asm
                    .arith(Arith::Or, RAX, state(A32NativeState::FP_RAISED_OFFSET));
                self.asm.store(guest(rt), RAX);
            }
            SimdOp::WriteFpscr { rt } => self.write_fpscr(rt, site),
        }
        Some(Class::Native)
    }

    /// Replaces the FPSCR and with it the exceptions raised so far. The
    /// runtime handles a change of the modes.
    fn write_fpscr(&mut self, rt: u8, site: u32) {
        let service = self.service_stub(site);
        self.bind(service.retry);
        self.asm.mov(RDX, guest(rt));
        self.asm
            .arith_imm(Arith::And, Rm::Reg(RDX), self.config.fp.writable);
        self.asm.mov(RAX, Rm::Reg(RDX));
        self.asm
            .arith(Arith::Xor, RAX, state(A32NativeState::FPSCR_OFFSET));
        self.asm.test_imm(Rm::Reg(RAX), FPSCR_MODES);
        self.asm.jcc(Cond::NotEqual, service.slow);
        self.asm.store(state(A32NativeState::FPSCR_OFFSET), RDX);
        self.asm.mov_imm(state(A32NativeState::FP_RAISED_OFFSET), 0);
        // The control word has no exceptions raised.
        self.asm
            .load_mxcsr(state(A32NativeState::FP_CONTROL_OFFSET));
        self.bind(service.resume);
    }

    /// Loads the address of the extension registers into RCX.
    pub(super) fn vector_pointer(&mut self) {
        self.asm.mov_64(RCX, state(A32NativeState::VECTOR_OFFSET));
    }

    /// Copies one element of `1 << size` bytes between memory and the
    /// register file. Uses RDX.
    fn copy_element(&mut self, to: Reg, to_offset: u32, from: Reg, from_offset: u32, size: u8) {
        let source = mem(from, from_offset);
        match size {
            0 => self.asm.zero_extend_8(RDX, source),
            1 => self.asm.zero_extend_16(RDX, source),
            _ => self.asm.mov(RDX, source),
        }
        self.order_bytes(RDX, 1 << size);
        let destination = mem(to, to_offset);
        match size {
            0 => self.asm.store_8(destination, RDX),
            1 => self.asm.store_16(destination, RDX),
            _ => self.asm.store(destination, RDX),
        }
    }

    /// Loads one structure from the host address `start` bytes after RAX into
    /// one lane or all lanes of the registers at RCX.
    fn load_lanes(&mut self, lane: &LaneTransfer, start: u32) {
        for (stream, register) in lane.registers().enumerate() {
            let source = mem(RAX, start + ((stream as u32) << lane.size));
            match lane.size {
                0 => self.asm.zero_extend_8(RDX, source),
                1 => self.asm.zero_extend_16(RDX, source),
                _ => self.asm.mov(RDX, source),
            }
            self.order_bytes(RDX, 1 << lane.size);
            match lane.target {
                LaneTarget::One(index) => {
                    self.store_element(register * 8 + (index << lane.size), lane.size, RDX);
                }
                LaneTarget::All { registers: count } => {
                    self.duplicate_element(DATA, Rm::Reg(RDX), lane.size);
                    for index in 0..count {
                        self.store_vector(register + index, DATA, false);
                    }
                }
            }
        }
    }

    /// Copies an element of `1 << size` bytes to all of an XMM register. Uses
    /// RDX.
    pub(super) fn duplicate_element(&mut self, xmm: Reg, source: Rm, size: u8) {
        const VALUE: Rm = Rm::Reg(RDX);
        match size {
            0 => {
                self.asm.zero_extend_8(RDX, source);
                self.asm.imul_imm(RDX, VALUE, 0x0101_0101);
            }
            1 => {
                self.asm.zero_extend_16(RDX, source);
                self.asm.imul_imm(RDX, VALUE, 0x0001_0001);
            }
            _ => self.asm.mov(RDX, source),
        }
        self.asm.movd_to_xmm(xmm, VALUE);
        self.asm.shuffle_words_32(xmm, xmm, 0);
    }

    /// Loads consecutive words of the register file from the host address
    /// `start` bytes after RAX.
    fn load_words(&mut self, list: View, element: u8, start: u32) {
        if list.words > 8 {
            // The sizes of the registers in a long list are not known.
            let registers = (RCX, u32::from(list.first) * 4);
            self.copy_words(registers, (RAX, start), list.words, element);
            self.written(list);
            return;
        }
        let mut done = 0;
        while done < list.words {
            let source = mem(RAX, start + u32::from(done) * 4);
            let words = match list.words - done {
                4.. => {
                    self.asm.movups_load(DATA, source);
                    4
                }
                2.. => {
                    self.asm.movq_load(DATA, source);
                    2
                }
                _ => {
                    self.asm.movd_to_xmm(DATA, source);
                    1
                }
            };
            self.order_elements(DATA, element);
            let first = list.first + done;
            self.store_view(View { first, words }, DATA, true);
            done += words;
        }
    }

    /// Stores consecutive words of the register file at the host address
    /// `start` bytes after RAX.
    fn store_words(&mut self, list: View, element: u8, start: u32) {
        if !matches!(list.words, 1 | 2 | 4) {
            let registers = (RCX, u32::from(list.first) * 4);
            self.copy_words((RAX, start), registers, list.words, element);
            return;
        }
        self.load_low(DATA, list);
        self.order_elements(DATA, element);
        let destination = mem(RAX, start);
        match list.words {
            1 => self.asm.movd_from_xmm(destination, DATA),
            2 => self.asm.movq_store(destination, DATA),
            _ => self.asm.movups_store(destination, DATA),
        }
    }

    /// Copies up to 32 words between memory and the register file with the
    /// largest transfers that fit. Both places are a register and an offset
    /// from it.
    fn copy_words(&mut self, to: (Reg, u32), from: (Reg, u32), words: u8, element: u8) {
        let total = u32::from(words) * 4;
        let mut offset = 0;
        while offset < total {
            let source = mem(from.0, from.1 + offset);
            let destination = mem(to.0, to.1 + offset);
            let size = match total - offset {
                16.. => 16,
                8.. => 8,
                _ => 4,
            };
            match size {
                16 => self.asm.movups_load(DATA, source),
                8 => self.asm.movq_load(DATA, source),
                _ => self.asm.movd_to_xmm(DATA, source),
            }
            self.order_elements(DATA, element);
            match size {
                16 => self.asm.movups_store(destination, DATA),
                8 => self.asm.movq_store(destination, DATA),
                _ => self.asm.movd_from_xmm(destination, DATA),
            }
            offset += size;
        }
    }
}
