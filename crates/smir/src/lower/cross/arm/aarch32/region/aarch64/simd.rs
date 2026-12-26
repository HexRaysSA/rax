//! VFP and Advanced SIMD instructions.
//!
//! The extension registers are in memory, because their S, D and Q views
//! overlap, and V16-V31 have [copies](super::copies) of some. V0-V7 are free
//! within one instruction.

use super::asm::{AddImmediate, Pair, Reg, Shifted, System, Transfer, ZR, add_immediate};
use super::memory::Access;
use super::{Class, Emitter, STATE, T0, T2, T3, VECTOR, scalar, vfp11};
use crate::abi::aarch32::region::A32NativeState;
use crate::lower::cross::arm::aarch32::region::FPSCR_MODES;
use crate::lower::cross::arm::aarch32::region::copies::{View, registers};
use crate::lower::cross::arm::aarch32::region::emit::HostEmitter;
use crate::lower::cross::arm::aarch32::region::op::{Insn, Op};
use crate::lower::cross::arm::aarch32::region::simd::{
    LaneTarget, LaneTransfer, SimdOp, Structures,
};

impl Emitter {
    pub(super) fn simd(&mut self, insn: &Insn, site: u32, live: u8) -> Option<Class> {
        let Op::Simd(op) = insn.op else {
            return None;
        };
        self.begin_operands();
        match op {
            SimdOp::Scalar(scalar) if self.runs_inline(&op) => self.scalar(&scalar, live, None),
            SimdOp::Scalar(scalar) if self.config.fp.vfp11 && vfp11::is_supported(&scalar) => {
                self.vfp11_scalar(&scalar, site, live);
            }
            SimdOp::Scalar(scalar)
                if scalar.is_halfword_conversion()
                    && !self.config.fp.vfp11
                    && scalar::is_supported(&scalar, &self.features) =>
            {
                self.halfword_conversion(&scalar, site, live);
            }
            SimdOp::Vector(vector) if self.runs_inline(&op) => self.vector(&vector),
            SimdOp::Helper | SimdOp::Scalar(_) | SimdOp::Vector(_) => {
                self.serve(site);
                return Some(Class::Helper);
            }
            SimdOp::LoadWords {
                first,
                words,
                element,
                address,
            } => {
                let access = self.access(&address, u32::from(words) * 4, false, site);
                if let Some((load, _)) = word_transfers(words) {
                    self.transfer_access(load, 0, &access);
                    self.order_elements(0, 0, element);
                    self.result(0, View { first, words });
                } else {
                    self.point_at_access(&access);
                    self.load_words(first, words, element);
                }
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
                if let Some((_, store)) = word_transfers(words) {
                    let value = self.operand_once(0, View { first, words });
                    let stored = self.order_elements(0, value, element);
                    self.transfer_access(store, stored, &access);
                } else {
                    self.point_at_access(&access);
                    self.store_words(first, words, element);
                }
                self.write_back(&access);
                self.finish_access(&access);
            }
            SimdOp::CoreToWords {
                first,
                rt,
                rt2: None,
            } => self.result_from_core(rt, View { first, words: 1 }),
            SimdOp::CoreToWords {
                first,
                rt,
                rt2: Some(rt2),
            } => {
                self.join(T0, rt, rt2);
                self.result_from_core(T0, View { first, words: 2 });
            }
            SimdOp::WordsToCore { first, rt, rt2 } => {
                self.element_to_core(rt, first * 4, 2, false);
                if let Some(rt2) = rt2 {
                    self.element_to_core(rt2, (first + 1) * 4, 2, false);
                }
            }
            SimdOp::LoadHalf { first, address } => {
                let access = self.access(&address, 2, false, site);
                self.transfer_access(Transfer::Ldrh, T0, &access);
                self.order_loaded(T0, 2);
                self.result_from_core(T0, View { first, words: 1 });
                self.write_back(&access);
                self.finish_access(&access);
            }
            SimdOp::StoreHalf { first, address } => {
                let access = self.access(&address, 2, true, site);
                self.element_to_core(T0, first * 4, 1, false);
                let stored = self.order_stored(T0, T0, 2);
                self.transfer_access(Transfer::Strh, stored, &access);
                self.write_back(&access);
                self.finish_access(&access);
            }
            SimdOp::CoreToHalf { first, rt } => {
                self.asm.ubfx(T0, rt, 0, 16);
                self.result_from_core(T0, View { first, words: 1 });
            }
            SimdOp::LoadStructures { layout, address } => {
                let access = self.access(&address, u32::from(layout.bytes()), false, site);
                self.point_at_access(&access);
                const LOAD: u32 = 1 << 22;
                self.asm.word(structures(&layout) | LOAD);
                for stream in 0..layout.streams {
                    self.order_elements(stream, stream, layout.size);
                    self.result(stream, layout.stream(stream));
                }
                self.write_back(&access);
                self.finish_access(&access);
            }
            SimdOp::StoreStructures { layout, address } => {
                let access = self.access(&address, u32::from(layout.bytes()), true, site);
                self.point_at_access(&access);
                for stream in 0..layout.streams {
                    self.load_operand(stream, layout.stream(stream));
                    self.order_elements(stream, stream, layout.size);
                }
                self.asm.word(structures(&layout));
                self.write_back(&access);
                self.finish_access(&access);
            }
            SimdOp::LoadLane { lane, address } => {
                let access = self.access(&address, u32::from(lane.bytes()), false, site);
                self.point_at_access(&access);
                self.load_lanes(&lane);
                self.write_back(&access);
                self.finish_access(&access);
            }
            SimdOp::StoreLane { lane, address } => {
                let access = self.access(&address, u32::from(lane.bytes()), true, site);
                self.point_at_access(&access);
                self.store_lane(&lane);
                self.write_back(&access);
                self.finish_access(&access);
            }
            SimdOp::InsertLane { byte, size, rt } => {
                self.element_from_core(rt, byte, size.ilog2() as u8);
            }
            SimdOp::ExtractLane {
                byte,
                size,
                signed,
                rt,
            } => self.element_to_core(rt, byte, size.ilog2() as u8, signed && size < 4),
            SimdOp::Duplicate { d, quad, size, rt } => {
                self.duplicate_core(rt, size, quad);
                self.result(0, registers(d, quad));
            }
            SimdOp::CopyWords { to, from, words } => {
                let copied = self.operand(View { first: from, words });
                self.result_with_garbage(copied, View { first: to, words });
            }
            SimdOp::FlagsFromFpscr => {
                self.asm
                    .transfer(Transfer::Ldr, T0, STATE, A32NativeState::FPSCR_OFFSET);
                self.asm.msr(System::Nzcv, T0);
            }
            SimdOp::ReadFpscr { rt } => {
                self.asm.mrs(T0, System::Fpsr);
                for offset in [
                    A32NativeState::FP_RAISED_OFFSET,
                    A32NativeState::FPSCR_OFFSET,
                ] {
                    self.asm.transfer(Transfer::Ldr, T2, STATE, offset);
                    self.asm.rrr(Shifted::Orr, T0, T0, T2);
                }
                self.asm.mov(rt, T0);
            }
            SimdOp::WriteFpscr { rt } => self.write_fpscr(rt, site),
        }
        Some(Class::Native)
    }

    /// Replaces the FPSCR and with it the exceptions raised so far. The
    /// runtime handles a change of the modes.
    fn write_fpscr(&mut self, rt: u8, site: u32) {
        let service = self.service_stub(site);
        self.bind_service(service.retry);
        self.asm.constant(T2, self.config.fp.writable);
        self.asm.rrr(Shifted::And, T0, rt, T2);
        self.asm
            .transfer(Transfer::Ldr, T3, STATE, A32NativeState::FPSCR_OFFSET);
        self.asm.rrr(Shifted::Eor, T3, T3, T0);
        self.asm.constant(T2, FPSCR_MODES);
        self.asm.rrr(Shifted::And, T3, T3, T2);
        self.asm.cbnz(T3, service.slow);
        self.asm
            .transfer(Transfer::Str, T0, STATE, A32NativeState::FPSCR_OFFSET);
        self.asm
            .transfer(Transfer::Str, ZR, STATE, A32NativeState::FP_RAISED_OFFSET);
        self.asm.msr(System::Fpsr, ZR);
        self.bind_service(service.resume);
    }

    /// Puts the host address of the access into [`T2`].
    fn point_at_access(&mut self, access: &Access) {
        let (register, offset) = self.host_location(access, 0);
        if register != T2 {
            debug_assert!(offset == 0);
            self.asm.mov_x(T2, register);
        }
    }

    /// Loads more than four consecutive words from [`T2`].
    fn load_words(&mut self, first: u8, words: u8, element: u8) {
        if words > 8 {
            // The sizes of the registers in a long list are not known.
            self.point_at_words(first);
            self.copy_words(T0, T2, words, element);
            self.written(View { first, words });
            return;
        }
        let mut done = 0;
        while done < words {
            let (load, size) = match words - done {
                4.. => (Transfer::LdrQ, 4),
                2.. => (Transfer::LdrD, 2),
                _ => (Transfer::LdrS, 1),
            };
            self.asm.transfer(load, 0, T2, u32::from(done) * 4);
            self.order_elements(0, 0, element);
            let loaded = View {
                first: first + done,
                words: size,
            };
            self.result(0, loaded);
            done += size;
        }
    }

    /// Stores more than four consecutive words at [`T2`].
    fn store_words(&mut self, first: u8, words: u8, element: u8) {
        self.point_at_words(first);
        self.copy_words(T2, T0, words, element);
    }

    /// Puts the address of a word of the register file into [`T0`].
    fn point_at_words(&mut self, first: u8) {
        let field = add_immediate(u32::from(first) * 4).expect("the register file is 256 bytes");
        self.asm
            .add_immediate_x(AddImmediate::Add, T0, VECTOR, field);
    }

    /// Copies up to 32 words between memory and the register file with the
    /// largest transfers that fit.
    fn copy_words(&mut self, to: Reg, from: Reg, words: u8, element: u8) {
        let total = u32::from(words) * 4;
        let mut offset = 0;
        while offset < total {
            let left = total - offset;
            let (load, store, size) = match left {
                32.. => {
                    self.asm.pair(Pair::LdpQ, 0, 1, from, offset as i32);
                    self.order_elements(0, 0, element);
                    self.order_elements(1, 1, element);
                    self.asm.pair(Pair::StpQ, 0, 1, to, offset as i32);
                    offset += 32;
                    continue;
                }
                16.. => (Transfer::LdrQ, Transfer::StrQ, 16),
                8.. => (Transfer::LdrD, Transfer::StrD, 8),
                _ => (Transfer::LdrS, Transfer::StrS, 4),
            };
            self.asm.transfer(load, 0, from, offset);
            self.order_elements(0, 0, element);
            self.asm.transfer(store, 0, to, offset);
            offset += size;
        }
    }

    /// Loads one structure from [`T2`] into one lane or all lanes.
    fn load_lanes(&mut self, lane: &LaneTransfer) {
        let (load, _) = element_transfers(lane.size);
        for (stream, register) in lane.registers().enumerate() {
            self.asm
                .transfer(load, T0, T2, (stream as u32) << lane.size);
            self.order_loaded(T0, 1 << lane.size);
            match lane.target {
                LaneTarget::One(index) => {
                    self.element_from_core(T0, register * 8 + (index << lane.size), lane.size);
                }
                LaneTarget::All { registers: count } => {
                    self.duplicate_core(T0, 1 << lane.size, false);
                    for index in 0..count {
                        self.result(0, registers(register + index, false));
                    }
                }
            }
        }
    }

    /// Stores one lane of each register at [`T2`].
    fn store_lane(&mut self, lane: &LaneTransfer) {
        let LaneTarget::One(index) = lane.target else {
            return;
        };
        let (_, store) = element_transfers(lane.size);
        for (stream, register) in lane.registers().enumerate() {
            let byte = register * 8 + (index << lane.size);
            self.element_to_core(T0, byte, lane.size, false);
            let stored = self.order_stored(T0, T0, 1 << lane.size);
            self.asm
                .transfer(store, stored, T2, (stream as u32) << lane.size);
        }
    }

    /// Copies the low `size` bytes of a core register to each element of V0.
    fn duplicate_core(&mut self, rn: Reg, size: u8, quad: bool) {
        const DUP: u32 = 0x0e00_0c00;
        self.asm
            .word(DUP | u32::from(quad) << 30 | u32::from(size) << 16 | u32::from(rn) << 5);
    }
}

/// The load and the store of consecutive words through one register of the
/// host, if there is one of their size.
fn word_transfers(words: u8) -> Option<(Transfer, Transfer)> {
    match words {
        1 => Some((Transfer::LdrS, Transfer::StrS)),
        2 => Some((Transfer::LdrD, Transfer::StrD)),
        4 => Some((Transfer::LdrQ, Transfer::StrQ)),
        _ => None,
    }
}

/// The load and the store of an element of `1 << size` bytes.
fn element_transfers(size: u8) -> (Transfer, Transfer) {
    match size {
        0 => (Transfer::Ldrb, Transfer::Strb),
        1 => (Transfer::Ldrh, Transfer::Strh),
        _ => (Transfer::Ldr, Transfer::Str),
    }
}

/// ST2, ST3 or ST4 of whole registers from V0 on to the address in [`T2`].
fn structures(layout: &Structures) -> u32 {
    let base = match layout.streams {
        2 => 0x0c00_8000,
        3 => 0x0c00_4000,
        _ => 0x0c00_0000,
    };
    base | u32::from(layout.registers == 2) << 30
        | u32::from(layout.size) << 10
        | u32::from(T2) << 5
}
