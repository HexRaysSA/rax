//! Loads and stores through the inline translation tables.
//!
//! An access that the tables do not cover or that is not aligned as the core
//! requires calls the runtime, which either fills the table and has the access
//! repeated or runs the whole instruction. An access can also
//! [lie in two pages](super::super::crossings).
//! Nothing is written before the check, so the runtime sees the state at the
//! instruction boundary. Most accesses are to the [last page](super::recent_pages) of
//! their base register and need no table. The host order is stronger than the guest's,
//! so no access needs a barrier.
//!
//! An access in a window has no check. The host address of the window is in
//! [`A32NativeState::windows`]. An access of a stream has none either: the guard
//! of the [loop](super::super::page_loops) has put into such a field what turns the
//! guest address into the host address.

use super::super::crossings::Apart;
use super::super::emit::{HostEmitter, Label};
use super::super::op::{
    Address, Dest, Index, Insn, LoadKind, Multiple, Offset, Op, Operand2, PcWrite, Value,
};
use super::super::recent_pages::Lookup;
use super::super::windows::{Window, WindowUse};
use super::alu::Source;
use super::asm::{Arith, Cond, RAX, RCX, RDX, Reg, Rm, ShiftOp, mem};
use super::recent_pages::Span;
use super::{Class, Emitter, Stub, state};
use crate::abi::aarch32::region::{
    A32_PAGE_SHIFT, A32_TLB_ENTRIES, A32NativeState, A32TlbEntry, A32TranslationTable,
};
use rax_model_arm::decoder::Condition;

/// log2 of the size of an entry of a translation table.
pub(super) const ENTRY_SHIFT: u8 = size_of::<A32TlbEntry>().ilog2() as u8;

/// The page of an entry, if RCX has the address of the table plus the offset of the entry
/// from the first one.
pub(super) const ENTRY_PAGE: Rm = mem(RCX, A32TranslationTable::ENTRIES_OFFSET);
/// What the same entry has for the way from a guest to a host address.
pub(super) const ENTRY_ADDEND: Rm = mem(RCX, A32TranslationTable::ENTRIES_OFFSET + 8);

/// An access whose check, if it needs one, has been emitted.
pub(super) struct Access {
    /// Bytes from the host address in RAX to the first byte accessed.
    pub(super) offset: u32,
    resume: Label,
    address: Address,
}

impl Access {
    /// The accessed memory.
    pub(super) fn host(&self) -> Rm {
        mem(RAX, self.offset)
    }
}

/// The labels of the out-of-line service call of an access.
pub(super) struct Service {
    /// Calls the runtime, with the address in EAX.
    pub(super) slow: Label,
    /// Where the access starts over.
    pub(super) retry: Label,
    /// Where the instruction is complete.
    pub(super) resume: Label,
}

/// The state field for the host address of a window.
pub(super) fn window_field(slot: usize) -> Rm {
    state(A32NativeState::WINDOWS_OFFSET + 8 * slot as u32)
}

impl Emitter {
    pub(super) fn memory(&mut self, insn: &Insn, site: u32) -> Option<Class> {
        const HOST: Rm = Rm::Mem { base: RAX, disp: 0 };
        match insn.op {
            Op::Load {
                dest,
                kind,
                ref address,
            } => {
                let access = self.access(address, u32::from(kind.size()), false, site);
                let rd = match dest {
                    Dest::Reg(rd) => match self.guest(rd) {
                        Rm::Reg(host) => host,
                        Rm::Mem { .. } => RDX,
                    },
                    _ => RDX,
                };
                // The loaded value wins over the writeback.
                self.write_back(&access);
                let host = access.host();
                // The sign of a big-endian halfword is in its first byte.
                let extends_later = kind == LoadKind::SignedHalf && self.config.big_endian;
                match kind {
                    LoadKind::Word => self.asm.mov(rd, host),
                    LoadKind::SignedHalf if !extends_later => self.asm.sign_extend_16(rd, host),
                    LoadKind::Half | LoadKind::SignedHalf => self.asm.zero_extend_16(rd, host),
                    LoadKind::Byte => self.asm.zero_extend_8(rd, host),
                    LoadKind::SignedByte => self.asm.sign_extend_8(rd, host),
                }
                self.order_bytes(rd, u32::from(kind.size()));
                if extends_later {
                    self.asm.sign_extend_16(rd, Rm::Reg(rd));
                }
                match dest {
                    Dest::Reg(register) => self.asm.store(self.guest(register), rd),
                    Dest::Pc(write) => {
                        self.asm.mov(RAX, Rm::Reg(RDX));
                        self.leave_to_value(write);
                    }
                    Dest::None => {}
                }
                self.finish_access(&access);
            }
            Op::Store {
                source,
                size,
                ref address,
            } => {
                let access = self.access(address, u32::from(size), true, site);
                let source = match source {
                    Value::Reg(register) => match self.guest(register) {
                        Rm::Reg(host) => host,
                        field => {
                            self.asm.mov(RDX, field);
                            RDX
                        }
                    },
                    Value::Const(constant) => {
                        self.asm.mov_imm(Rm::Reg(RDX), constant);
                        RDX
                    }
                };
                let source = self.order_stored(source, RDX, u32::from(size));
                match size {
                    4 => self.asm.store(access.host(), source),
                    2 => self.asm.store_16(access.host(), source),
                    _ => self.asm.store_8(access.host(), source),
                }
                self.write_back(&access);
                self.finish_access(&access);
            }
            Op::LoadDual {
                rt,
                rt2,
                ref address,
            } => {
                let access = self.access(address, 8, false, site);
                self.write_back(&access);
                self.asm.mov_64(RAX, access.host());
                self.order_bytes(RAX, 8);
                // The writeback wins over the loaded value, unlike in a
                // load of one register.
                let written_back = match (address.base, address.index) {
                    (Value::Reg(base), Index::Pre | Index::Post) => Some(base),
                    _ => None,
                };
                if written_back != Some(rt) {
                    self.asm.store(self.guest(rt), RAX);
                }
                self.asm.shift_imm_64(ShiftOp::Shr, Rm::Reg(RAX), 32);
                if written_back != Some(rt2) {
                    self.asm.store(self.guest(rt2), RAX);
                }
                self.finish_access(&access);
            }
            Op::StoreDual {
                rt,
                rt2,
                ref address,
            } => {
                let access = self.access(address, 8, true, site);
                self.asm.mov(RCX, self.guest(rt2));
                self.asm.shift_imm_64(ShiftOp::Shl, Rm::Reg(RCX), 32);
                self.asm.mov(RDX, self.guest(rt));
                self.asm.arith_64(Arith::Or, RCX, Rm::Reg(RDX));
                self.order_bytes(RCX, 8);
                self.asm.store_64(access.host(), RCX);
                self.write_back(&access);
                self.finish_access(&access);
            }
            Op::LoadMultiple { transfer, pc } => self.load_multiple(&transfer, pc, site),
            Op::StoreMultiple { transfer, pc } => self.store_multiple(&transfer, pc, site),
            Op::TableBranch {
                base,
                rm,
                half,
                origin,
            } => {
                let service = self.service_stub(site);
                self.bind(service.retry);
                self.asm.mov(RAX, self.guest(rm));
                if half {
                    self.asm.arith(Arith::Add, RAX, Rm::Reg(RAX));
                }
                match base {
                    Value::Reg(register) => self.asm.arith(Arith::Add, RAX, self.guest(register)),
                    Value::Const(constant) => {
                        self.asm.arith_imm(Arith::Add, Rm::Reg(RAX), constant);
                    }
                }
                let entry = Span {
                    base,
                    size: 1 << u32::from(half),
                    align_mask: 0,
                    apart: Apart::Load,
                };
                let table = A32NativeState::READ_TABLE_OFFSET;
                self.locate(entry, table, self.route.lookup, service.slow);
                if half {
                    self.asm.zero_extend_16(RAX, HOST);
                } else {
                    self.asm.zero_extend_8(RAX, HOST);
                }
                self.order_bytes(RAX, 1 << u32::from(half));
                self.asm.arith(Arith::Add, RAX, Rm::Reg(RAX));
                self.asm.arith_imm(Arith::Add, Rm::Reg(RAX), origin | 1);
                self.leave_to_register();
                self.bind(service.resume);
            }
            _ => return None,
        }
        Some(Class::Native)
    }

    fn load_multiple(&mut self, transfer: &Multiple, pc: Option<PcWrite>, site: u32) {
        let is_return = pc == Some(PcWrite::Return);
        let table = A32NativeState::READ_TABLE_OFFSET;
        let (start, resume) = self.multiple_access(transfer, table, is_return, site);
        for (index, register) in listed(transfer.list).enumerate() {
            let source = mem(RAX, start + 4 * index as u32);
            if register == 15 {
                self.asm.mov(RDX, source);
                self.order_bytes(RDX, 4);
                continue;
            }
            let destination = self.transferred(transfer, register);
            let loaded = match destination {
                Rm::Reg(host) => host,
                Rm::Mem { .. } => RCX,
            };
            self.asm.mov(loaded, source);
            self.order_bytes(loaded, 4);
            if loaded == RCX {
                self.asm.store(destination, RCX);
            }
        }
        // The base is not in the list when it is written back.
        self.write_back_multiple(transfer);
        if let Some(write) = pc {
            self.asm.mov(RAX, Rm::Reg(RDX));
            if is_return {
                self.finish_return();
            } else {
                self.leave_to_value(write);
            }
        }
        self.bind(resume);
    }

    fn store_multiple(&mut self, transfer: &Multiple, pc: u32, site: u32) {
        let table = A32NativeState::WRITE_TABLE_OFFSET;
        let (start, resume) = self.multiple_access(transfer, table, false, site);
        for (index, register) in listed(transfer.list).enumerate() {
            let destination = mem(RAX, start + 4 * index as u32);
            if register == 15 {
                let pc = if self.config.big_endian {
                    pc.swap_bytes()
                } else {
                    pc
                };
                self.asm.mov_imm(destination, pc);
                continue;
            }
            let stored = match self.transferred(transfer, register) {
                Rm::Reg(host) => host,
                field => {
                    self.asm.mov(RCX, field);
                    RCX
                }
            };
            let stored = self.order_stored(stored, RCX, 4);
            self.asm.store(destination, stored);
        }
        self.write_back_multiple(transfer);
        self.bind(resume);
    }

    /// Where the register `register` of the list of `transfer` is.
    fn transferred(&self, transfer: &Multiple, register: u8) -> Rm {
        match register {
            13 | 14 if transfer.user => {
                state(A32NativeState::USER_STACK_OFFSET + 4 * u32::from(register - 13))
            }
            _ => self.guest(register),
        }
    }

    fn write_back_multiple(&mut self, transfer: &Multiple) {
        if let Some(offset) = transfer.writeback {
            self.asm
                .arith_imm(Arith::Add, self.guest(transfer.rn), offset as u32);
        }
    }

    /// Checks a block transfer. Every core faults on a misaligned address
    /// or, before ARMv6, ignores its low bits; the runtime handles both. It also
    /// runs an exception return that has no link, and such a transfer has no
    /// window. Returns the distance of the first word from the host address in
    /// RAX and the label after the instruction.
    fn multiple_access(
        &mut self,
        transfer: &Multiple,
        table: u32,
        is_return: bool,
        site: u32,
    ) -> (u32, Label) {
        debug_assert!(!is_return || self.route.window.is_none() && self.route.pin.is_none());
        if let Some(window) = self.route.window {
            self.load_window(window);
            return (window.offset, self.asm.new_label());
        }
        let first = Offset::Const(transfer.first as u32);
        if let Some(slot) = self.route.pin {
            self.add_offset(Value::Reg(transfer.rn), first);
            self.asm.arith_64(Arith::Add, RAX, window_field(slot));
            return (0, self.asm.new_label());
        }
        let service = self.service_stub(site);
        self.bind(service.retry);
        self.add_offset(Value::Reg(transfer.rn), first);
        if is_return {
            self.prepare_return(service.slow);
        }
        let size = transfer.size();
        let is_store = table == A32NativeState::WRITE_TABLE_OFFSET;
        let span = Span {
            base: Value::Reg(transfer.rn),
            size,
            align_mask: 3,
            apart: Apart::of(size, is_store, service.resume),
        };
        self.locate(span, table, self.route.lookup, service.slow);
        (0, service.resume)
    }

    /// Loads the host address of a window into RAX.
    fn load_window(&mut self, window: WindowUse) {
        self.asm.mov_64(RAX, window_field(window.slot));
    }

    /// Translates a window and keeps its host address. Goes to `miss` if one
    /// translation does not cover it.
    pub(super) fn translate_window(&mut self, window: &Window, lookup: Lookup, miss: Label) {
        self.load_value(RAX, window.base);
        if window.offset != 0 {
            self.asm.arith_imm(Arith::Add, Rm::Reg(RAX), window.offset);
        }
        let table = self.data_table(window.write, window.as_user, miss);
        let span = Span {
            base: window.base,
            size: window.size,
            align_mask: u32::from(window.align_mask),
            // Several instructions use the host address.
            apart: Apart::Serve,
        };
        self.locate(span, table, lookup, miss);
        self.asm.store_64(window_field(window.slot), RAX);
    }

    /// The offset of the pointer to the table for an access. A store with the
    /// permissions of User mode goes to `slow` while native code has a
    /// reservation, which it can end.
    fn data_table(&mut self, write: bool, as_user: bool, slow: Label) -> u32 {
        if !as_user {
            return if write {
                A32NativeState::WRITE_TABLE_OFFSET
            } else {
                A32NativeState::READ_TABLE_OFFSET
            };
        }
        if write {
            let reserved_size = state(A32NativeState::RESERVATION_OFFSET + 4);
            self.asm.arith_imm(Arith::Cmp, reserved_size, 0);
            self.asm.jcc(Cond::NotEqual, slow);
        }
        A32NativeState::USER_TABLES_OFFSET + 8 * u32::from(write)
    }

    /// Emits the address computation and the translation of an access.
    pub(super) fn access(
        &mut self,
        address: &Address,
        size: u32,
        write: bool,
        site: u32,
    ) -> Access {
        if let Some(window) = self.route.window {
            self.load_window(window);
            return Access {
                offset: window.offset,
                resume: self.asm.new_label(),
                address: *address,
            };
        }
        if let Some(slot) = self.route.pin {
            self.transfer_address(address);
            self.asm.arith_64(Arith::Add, RAX, window_field(slot));
            return Access {
                offset: 0,
                resume: self.asm.new_label(),
                address: *address,
            };
        }
        let service = self.service_stub(site);
        self.bind(service.retry);
        self.transfer_address(address);
        let table = self.data_table(write, address.as_user, service.slow);
        let span = Span {
            base: address.base,
            size,
            align_mask: u32::from(address.align_mask),
            apart: Apart::of(size, write, service.resume),
        };
        self.locate(span, table, self.route.lookup, service.slow);
        Access {
            offset: 0,
            resume: service.resume,
            address: *address,
        }
    }

    /// The labels for an instruction that might need the runtime.
    pub(super) fn service_stub(&mut self, site: u32) -> Service {
        let retry = self.asm.new_label();
        let resume = self.asm.new_label();
        if let Some(retreat) = self.route.retreat {
            return Service {
                slow: self.provide_no_copies(retreat),
                retry,
                resume,
            };
        }
        let slow = self.asm.new_label();
        let stores = self.copies.ahead();
        self.stubs.push(Stub::Service {
            entry: slow,
            stores,
            settled: None,
            flags: self.flags,
            places: self.places,
            site,
            retry,
            resume,
        });
        Service {
            slow,
            retry,
            resume,
        }
    }

    pub(super) fn finish_access(&mut self, access: &Access) {
        self.bind(access.resume);
    }

    /// Adds the offset to the base register if the instruction does. Keeps
    /// RAX.
    pub(super) fn write_back(&mut self, access: &Access) {
        let Address {
            base: Value::Reg(base),
            offset,
            index: Index::Pre | Index::Post,
            ..
        } = access.address
        else {
            return;
        };
        match offset {
            Offset::Const(0) => {}
            Offset::Const(offset) => self.asm.arith_imm(Arith::Add, self.guest(base), offset),
            Offset::Reg { subtract, .. } => {
                // The operand uses RCX and RDX only.
                let source = self.offset_operand(offset);
                let op = if subtract { Arith::Sub } else { Arith::Add };
                if !self.change(op, self.guest(base), source) {
                    self.load_source(RCX, source);
                    self.asm.arith_store(op, self.guest(base), RCX);
                }
            }
        }
    }

    /// Computes the transfer address in EAX.
    fn transfer_address(&mut self, address: &Address) {
        let offset = if address.index == Index::Post {
            Offset::Const(0)
        } else {
            address.offset
        };
        self.add_offset(address.base, offset);
    }

    /// EAX = base + offset. Uses ECX and EDX.
    fn add_offset(&mut self, base: Value, offset: Offset) {
        match offset {
            Offset::Const(offset) => match base {
                Value::Const(base) => {
                    self.asm.mov_imm(Rm::Reg(RAX), base.wrapping_add(offset));
                }
                Value::Reg(base) => match self.guest(base) {
                    Rm::Reg(host) if offset != 0 => {
                        self.asm.lea(RAX, host, offset as i32);
                    }
                    base => {
                        self.asm.mov(RAX, base);
                        if offset != 0 {
                            self.asm.arith_imm(Arith::Add, Rm::Reg(RAX), offset);
                        }
                    }
                },
            },
            Offset::Reg { subtract, .. } => {
                if !subtract
                    && let Value::Reg(base) = base
                    && let Rm::Reg(base) = self.guest(base)
                    && let Some((index, scale)) = self.places.scaled_index(shifted_offset(offset))
                {
                    self.asm.lea_index(RAX, base, index, scale);
                    return;
                }
                let source = self.offset_operand(offset);
                self.load_value(RAX, base);
                let op = if subtract { Arith::Sub } else { Arith::Add };
                self.change(op, Rm::Reg(RAX), source);
            }
        }
    }

    /// The magnitude of an offset, in ECX if it is shifted. Uses EDX.
    fn offset_operand(&mut self, offset: Offset) -> Source {
        self.operand(shifted_offset(offset), false)
    }

    /// Translates the address in EAX to a host address in RAX, or goes to
    /// `slow` with EAX unchanged. The slot is that of the last byte, so the
    /// tag of an access that crosses a page cannot match.
    pub(super) fn probe(&mut self, size: u32, align_mask: u32, table: u32, slow: Label) {
        self.check_alignment(align_mask, slow);
        self.find_page(size, table, slow);
    }

    /// Goes to `slow` if the address in EAX has one of the bits of `align_mask`.
    pub(super) fn check_alignment(&mut self, align_mask: u32, slow: Label) {
        if align_mask != 0 {
            self.asm.test_imm_8(Rm::Reg(RAX), align_mask as u8);
            self.asm.jcc(Cond::NotEqual, slow);
        }
    }

    /// [`Self::probe`] without the check of the alignment. RCX has the place of the entry
    /// afterwards, and RDX the number of the page.
    pub(super) fn find_page(&mut self, size: u32, table: u32, slow: Label) {
        const SLOT: Rm = Rm::Reg(RCX);
        if size > 1 {
            self.asm.lea(RCX, RAX, size as i32 - 1);
        } else {
            self.asm.mov(RCX, Rm::Reg(RAX));
        }
        self.asm
            .shift_imm(ShiftOp::Shr, SLOT, A32_PAGE_SHIFT as u8 - ENTRY_SHIFT);
        let slots = (A32_TLB_ENTRIES as u32 - 1) << ENTRY_SHIFT;
        self.asm.arith_imm(Arith::And, SLOT, slots);
        self.asm.arith_64(Arith::Add, RCX, state(table));
        self.asm.mov(RDX, Rm::Reg(RAX));
        self.asm
            .shift_imm(ShiftOp::Shr, Rm::Reg(RDX), A32_PAGE_SHIFT as u8);
        self.asm.cmp_mem_64(ENTRY_PAGE, RDX);
        self.asm.jcc(Cond::NotEqual, slow);
        self.asm.arith_64(Arith::Add, RAX, ENTRY_ADDEND);
    }
}

/// The magnitude of an offset as the second operand of a data-processing
/// instruction.
fn shifted_offset(offset: Offset) -> Operand2 {
    match offset {
        Offset::Const(value) => Operand2::Const { value, carry: None },
        Offset::Reg { rm, rrx: true, .. } => Operand2::Rrx { rm },
        Offset::Reg {
            rm, shift: None, ..
        } => Operand2::Reg(rm),
        Offset::Reg {
            rm,
            shift: Some((kind, amount)),
            ..
        } => Operand2::Shift { rm, kind, amount },
    }
}

/// The registers of a transfer list, lowest first.
fn listed(list: u16) -> impl Iterator<Item = u8> {
    (0..16).filter(move |register| list >> register & 1 != 0)
}
