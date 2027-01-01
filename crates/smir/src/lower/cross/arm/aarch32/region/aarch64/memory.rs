//! Loads and stores through the inline translation tables.
//!
//! An access that the tables do not cover or that is not aligned as the core
//! requires calls the runtime, which either fills the table and has the access
//! repeated or runs the whole instruction. An access can also
//! [lie in two pages](super::super::crossings).
//! Nothing is written before the check, so the runtime sees the state at the
//! instruction boundary. Most accesses are to the [last page](super::recent_pages) of
//! their base register and need no table.
//!
//! An access in a window has no check. The host address of the window is in
//! one of the [`WINDOWS`] registers. An access of a stream has none either: the
//! guard of the [loop](super::super::page_loops) has put into such a register what
//! turns the guest address into the host address.

use super::super::crossings::Apart;
use super::super::emit::Label;
use super::super::recent_pages::Lookup;
use super::super::windows::Window;
use super::asm::{LogicalImmediate, Pair, Reg, Shift, Shifted, Transfer, ZR};
use super::recent_pages::Span;
use super::{
    AddImmediate, Class, Emitter, READ_TABLE, STATE, Stub, T0, T1, T2, T3, T4, WINDOWS,
    WRITE_TABLE, add_immediate,
};
use crate::abi::aarch32::region::{
    A32_PAGE_SHIFT, A32_TLB_ENTRIES, A32NativeState, A32TranslationTable,
};
use crate::lower::cross::arm::aarch32::region::op::{
    Address, Dest, Index, Insn, LoadKind, Multiple, Offset, Op, Operand2, PcWrite, Value,
};

/// An access whose check, if it needs one, has been emitted.
pub(super) struct Access {
    place: Place,
    resume: Label,
    writeback: Option<(Reg, Writeback)>,
}

/// Where the accessed memory is.
#[derive(Clone, Copy)]
enum Place {
    /// At an offset from the host address in a register.
    Host { register: Reg, offset: u32 },
    /// At the sum of the guest address in `address` and the distance in `distance`.
    Distant { distance: Reg, address: Reg },
}

/// The new value of the base register.
#[derive(Clone, Copy)]
enum Writeback {
    /// The transfer address plus a constant.
    Address(u32),
    /// The old value plus a constant.
    Base(u32),
    /// Computed before the access in [`T4`].
    Computed,
}

impl Access {
    /// Whether the transfer uses the base register, so that its new value has to
    /// wait.
    fn reads_written_base(&self) -> bool {
        match (self.place, self.writeback) {
            (Place::Distant { address, .. }, Some((base, _))) => address == base,
            _ => false,
        }
    }
}

/// The largest offset of the first register of a list from the register with
/// the host address. The offset of a pair is below 256 bytes, and a list has
/// 64 of them.
const LIST_OFFSET: u32 = 256 - 64;

/// Hold SP and LR of User mode during their transfer. The data order is
/// little-endian then, so nothing else needs these registers.
const USER_STACK: [(u8, Reg); 2] = [(13, T3), (14, T4)];

/// The host registers of a transfer list, lowest first. `pc` stands for R15.
fn listed(transfer: &Multiple, pc: Reg) -> Vec<Reg> {
    let host = |register: u8| match register {
        13 | 14 if transfer.user => USER_STACK[usize::from(register) - 13].1,
        15 => pc,
        _ => register,
    };
    (0..16)
        .filter(|register| transfer.list >> register & 1 != 0)
        .map(host)
        .collect()
}

/// The labels of the out-of-line service call of an access.
pub(super) struct Service {
    /// Calls the runtime, with the address in [`T1`].
    pub(super) slow: Label,
    /// Where the access starts over.
    pub(super) retry: Label,
    /// Where the instruction is complete.
    pub(super) resume: Label,
}

impl Emitter {
    pub(super) fn memory(&mut self, insn: &Insn, site: u32) -> Option<Class> {
        match insn.op {
            Op::Load {
                dest,
                kind,
                ref address,
            } => {
                let access = self.access(address, u32::from(kind.size()), false, site);
                // The loaded value wins over the writeback.
                let reads_base = access.reads_written_base();
                if !reads_base {
                    self.write_back(&access);
                }
                let (rd, write) = match dest {
                    Dest::Reg(rd) => (rd, None),
                    Dest::Pc(write) => (T1, Some(write)),
                    Dest::None => (ZR, None),
                };
                // The sign of a big-endian halfword is in its first byte.
                let extends_later = kind == LoadKind::SignedHalf && self.config.big_endian;
                let op = match kind {
                    LoadKind::Word => Transfer::Ldr,
                    LoadKind::SignedHalf if extends_later => Transfer::Ldrh,
                    LoadKind::Half => Transfer::Ldrh,
                    LoadKind::Byte => Transfer::Ldrb,
                    LoadKind::SignedHalf => Transfer::LdrshW,
                    LoadKind::SignedByte => Transfer::LdrsbW,
                };
                self.transfer_access(op, rd, &access);
                if reads_base && address.written_base() != Some(rd) {
                    self.write_back(&access);
                }
                self.order_loaded(rd, u32::from(kind.size()));
                if extends_later && rd != ZR {
                    self.asm.sbfx(rd, rd, 0, 16);
                }
                if let Some(write) = write {
                    self.leave_to_value(write);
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
                    Value::Const(0) => ZR,
                    source => self.read(source, T0),
                };
                let source = self.order_stored(source, T0, u32::from(size));
                let op = match size {
                    4 => Transfer::Str,
                    2 => Transfer::Strh,
                    _ => Transfer::Strb,
                };
                self.transfer_access(op, source, &access);
                self.write_back(&access);
                self.finish_access(&access);
            }
            Op::LoadDual {
                rt,
                rt2,
                ref address,
            } => {
                let access = self.access(address, 8, false, site);
                self.transfer_access(Transfer::LdrX, T0, &access);
                self.order_loaded(T0, 8);
                self.write_back(&access);
                // The writeback wins over the loaded value, unlike in a load of one
                // register.
                let loaded = |register| {
                    if address.written_base() == Some(register) {
                        ZR
                    } else {
                        register
                    }
                };
                self.split(T0, loaded(rt), loaded(rt2));
                self.finish_access(&access);
            }
            Op::StoreDual {
                rt,
                rt2,
                ref address,
            } => {
                let access = self.access(address, 8, true, site);
                self.join(T0, rt, rt2);
                let pair = self.order_stored(T0, T0, 8);
                self.transfer_access(Transfer::StrX, pair, &access);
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
                self.bind_service(service.retry);
                let first = self.read(base, T0);
                self.asm
                    .shifted(Shifted::Add, T1, first, rm, Shift::Lsl, u8::from(half));
                let entry = Span {
                    address: T1,
                    base,
                    size: 1 << u32::from(half),
                    align_mask: 0,
                    apart: Apart::Load,
                };
                let distance = self.locate(entry, READ_TABLE, self.route.lookup, service.slow);
                let op = if half { Transfer::Ldrh } else { Transfer::Ldrb };
                self.asm.transfer_indexed(op, T1, distance, T1);
                self.order_loaded(T1, 1 << u32::from(half));
                self.asm.constant(T0, origin | 1);
                self.asm.shifted(Shifted::Add, T1, T0, T1, Shift::Lsl, 1);
                self.leave_to_target(self.flow);
                self.bind_service(service.resume);
            }
            _ => return None,
        }
        Some(Class::Native)
    }

    fn load_multiple(&mut self, transfer: &Multiple, pc: Option<PcWrite>, site: u32) {
        let is_return = pc == Some(PcWrite::Return);
        let access = self.multiple_access(transfer, READ_TABLE, is_return, site);
        self.load_list(transfer, T1, &access);
        self.transfer_user_stack(transfer, Transfer::Str);
        // `T1` is free unless it holds the PC, and the base is not in the
        // list if it is written back.
        self.write_back(&access);
        match pc {
            Some(PcWrite::Return) => self.finish_return(),
            Some(write) => self.leave_to_value(write),
            None => {}
        }
        self.finish_access(&access);
    }

    fn store_multiple(&mut self, transfer: &Multiple, pc: u32, site: u32) {
        let access = self.multiple_access(transfer, WRITE_TABLE, false, site);
        if transfer.list & 0x8000 != 0 {
            self.asm.constant(T0, pc);
        }
        self.transfer_user_stack(transfer, Transfer::Ldr);
        self.store_list(transfer, T0, &access);
        self.write_back(&access);
        self.finish_access(&access);
    }

    /// Copies the listed SP and LR of User mode between the state and
    /// [`USER_STACK`].
    fn transfer_user_stack(&mut self, multiple: &Multiple, transfer: Transfer) {
        if !multiple.user {
            return;
        }
        for (index, (register, host)) in USER_STACK.into_iter().enumerate() {
            if multiple.list >> register & 1 != 0 {
                let offset = A32NativeState::USER_STACK_OFFSET + 4 * index as u32;
                self.asm.transfer(transfer, host, STATE, offset);
            }
        }
    }

    /// Checks a block transfer. Every core faults on a misaligned address
    /// or, before ARMv6, ignores its low bits; the runtime handles both. It also
    /// runs an exception return that has no link, and such a transfer has no
    /// window.
    fn multiple_access(
        &mut self,
        transfer: &Multiple,
        table: Reg,
        is_return: bool,
        site: u32,
    ) -> Access {
        let writeback = transfer
            .writeback
            .map(|offset| (transfer.rn, Writeback::Base(offset as u32)));
        debug_assert!(!is_return || self.route.window.is_none() && self.route.pin.is_none());
        if let Some(access) = self.window_access(writeback) {
            return access;
        }
        if let Some(slot) = self.route.pin {
            let address = self.add_to_base(transfer.rn, transfer.first as u32);
            return self.pinned_access(slot, address, writeback);
        }
        let service = self.service_stub(site);
        self.bind_service(service.retry);
        let size = transfer.size();
        let mut span = Span {
            address: self.add_to_base(transfer.rn, transfer.first as u32),
            base: Value::Reg(transfer.rn),
            size,
            align_mask: 3,
            apart: Apart::of(size, table == WRITE_TABLE, service.resume),
        };
        if is_return {
            // The runtime needs the address if there is no link.
            self.asm.mov(T1, span.address);
            span.address = T1;
        }
        let distance = self.locate(span, table, self.route.lookup, service.slow);
        if is_return {
            debug_assert_eq!(distance, T2);
            self.prepare_return(service.slow);
        }
        Access {
            place: Place::Distant {
                distance,
                address: span.address,
            },
            resume: service.resume,
            writeback,
        }
    }

    /// The register that holds the sum of a base register and an offset, which is
    /// [`T1`] unless the offset is zero.
    fn add_to_base(&mut self, base: Reg, offset: u32) -> Reg {
        if offset == 0 {
            return base;
        }
        self.add_constant(T1, base, offset);
        T1
    }

    /// Loads the listed registers, two at a time. `pc` stands for R15.
    fn load_list(&mut self, transfer: &Multiple, pc: Reg, access: &Access) {
        let (base, start) = self.host_location(access, LIST_OFFSET);
        for (index, chunk) in listed(transfer, pc).chunks(2).enumerate() {
            let offset = start + index as u32 * 8;
            match *chunk {
                [first, second] => {
                    self.asm.pair(Pair::Ldp, first, second, base, offset as i32);
                }
                [last] => self.asm.transfer(Transfer::Ldr, last, base, offset),
                _ => {}
            }
            for &register in chunk {
                self.order_loaded(register, 4);
            }
        }
    }

    /// Stores the listed registers, two at a time. `pc` stands for R15.
    fn store_list(&mut self, transfer: &Multiple, pc: Reg, access: &Access) {
        let (base, start) = self.host_location(access, LIST_OFFSET);
        for (index, chunk) in listed(transfer, pc).chunks(2).enumerate() {
            let offset = start + index as u32 * 8;
            match *chunk {
                [first, second] => {
                    let first = self.order_stored(first, T3, 4);
                    let second = self.order_stored(second, T4, 4);
                    self.asm.pair(Pair::Stp, first, second, base, offset as i32);
                }
                [last] => {
                    let last = self.order_stored(last, T3, 4);
                    self.asm.transfer(Transfer::Str, last, base, offset);
                }
                _ => {}
            }
        }
    }

    /// Emits the address computation and the translation of an access.
    pub(super) fn access(
        &mut self,
        address: &Address,
        size: u32,
        write: bool,
        site: u32,
    ) -> Access {
        let from_base = match (address.written_base(), address.offset) {
            (Some(base), Offset::Const(offset)) => Some((base, Writeback::Base(offset))),
            _ => None,
        };
        if let Some(access) = self.window_access(from_base) {
            return access;
        }
        if let Some(slot) = self.route.pin {
            let (register, writeback) = self.address_register(address, from_base);
            return self.pinned_access(slot, register, writeback);
        }
        let service = self.service_stub(site);
        self.bind_service(service.retry);
        let (register, writeback) = if address.as_user {
            // The code that finds the table can call the runtime.
            (T1, self.transfer_address(address))
        } else {
            self.address_register(address, from_base)
        };
        let table = self.data_table(write, address.as_user, service.slow);
        let span = Span {
            address: register,
            base: address.base,
            size,
            align_mask: u32::from(address.align_mask),
            apart: Apart::of(size, write, service.resume),
        };
        Access {
            place: Place::Distant {
                distance: self.locate(span, table, self.route.lookup, service.slow),
                address: register,
            },
            resume: service.resume,
            writeback,
        }
    }

    /// The register that holds the transfer address, which is [`T1`] unless it is the
    /// base register. `from_base` is the new value of that register as a sum of the old
    /// one and a constant, if it is one.
    fn address_register(
        &mut self,
        address: &Address,
        from_base: Option<(Reg, Writeback)>,
    ) -> (Reg, Option<(Reg, Writeback)>) {
        let is_at_base = address.index == Index::Post || address.offset == Offset::Const(0);
        match (address.base, address.offset) {
            (Value::Reg(base), Offset::Const(_)) if is_at_base => (base, from_base),
            _ => {
                let writeback = self.transfer_address(address);
                (T1, writeback)
            }
        }
    }

    /// The table for an access, which is in [`T3`] if the access has the
    /// permissions of User mode. Such a store goes to `slow` while native code
    /// has a reservation, which it can end.
    fn data_table(&mut self, write: bool, as_user: bool, slow: Label) -> Reg {
        if !as_user {
            return if write { WRITE_TABLE } else { READ_TABLE };
        }
        if write {
            let reserved_size = A32NativeState::RESERVATION_OFFSET + 4;
            self.asm.transfer(Transfer::Ldr, T3, STATE, reserved_size);
            self.asm.cbnz(T3, slow);
        }
        let table = A32NativeState::USER_TABLES_OFFSET + 8 * u32::from(write);
        self.asm.transfer(Transfer::LdrX, T3, STATE, table);
        T3
    }

    /// The access of an instruction whose route has a window.
    fn window_access(&mut self, writeback: Option<(Reg, Writeback)>) -> Option<Access> {
        let window = self.route.window?;
        Some(Access {
            place: Place::Host {
                register: WINDOWS[window.slot],
                offset: window.offset,
            },
            resume: self.asm.new_label(),
            writeback,
        })
    }

    /// The access at the guest address in a register whose translation is in a
    /// slot.
    fn pinned_access(
        &mut self,
        slot: usize,
        address: Reg,
        writeback: Option<(Reg, Writeback)>,
    ) -> Access {
        Access {
            place: Place::Distant {
                distance: WINDOWS[slot],
                address,
            },
            resume: self.asm.new_label(),
            writeback,
        }
    }

    /// Translates a window and keeps its host address. Goes to `miss` if one
    /// translation does not cover it.
    pub(super) fn translate_window(&mut self, window: &Window, lookup: Lookup, miss: Label) {
        let address = match window.base {
            Value::Reg(base) => self.add_to_base(base, window.offset),
            Value::Const(base) => {
                self.asm.constant(T1, base.wrapping_add(window.offset));
                T1
            }
        };
        let miss = self.expect_control(miss);
        let table = self.data_table(window.write, window.as_user, miss);
        let span = Span {
            address,
            base: window.base,
            size: window.size,
            align_mask: u32::from(window.align_mask),
            // Several instructions use the host address.
            apart: Apart::Serve,
        };
        let distance = self.locate(span, table, lookup, miss);
        let host = WINDOWS[window.slot];
        self.asm
            .shifted_x(Shifted::Add, host, distance, address, Shift::Lsl, 0);
    }

    /// The labels for an instruction that might need the runtime. The code
    /// up to `resume` must not switch FPCR, because the service call returns
    /// with FPCR as it is at this point of the code. The labels are placed
    /// with [`Self::bind_service`].
    pub(super) fn service_stub(&mut self, site: u32) -> Service {
        let retry = self.asm.new_label();
        let resume = self.asm.new_label();
        if let Some(retreat) = self.route.retreat {
            return Service {
                slow: self.expect_control(retreat),
                retry,
                resume,
            };
        }
        let slow = self.asm.new_label();
        let stores = self.copies.ahead();
        self.push_stub(Stub::Service {
            entry: slow,
            site,
            retry,
            resume,
            standard_fp: self.standard_fp,
            stores,
        });
        Service {
            slow,
            retry,
            resume,
        }
    }

    /// A label in reach of TBZ and TBNZ that leads to the `slow` label of a
    /// [`Service`].
    pub(super) fn near_label(&mut self, slow: Label) -> Label {
        if self.route.retreat.is_none() {
            return slow;
        }
        self.jump_stub(slow)
    }

    pub(super) fn write_back(&mut self, access: &Access) {
        match access.writeback {
            Some((base, Writeback::Address(offset))) => self.add_constant(base, T1, offset),
            Some((base, Writeback::Base(offset))) => self.add_constant(base, base, offset),
            Some((base, Writeback::Computed)) => self.asm.mov(base, T4),
            None => {}
        }
    }

    pub(super) fn finish_access(&mut self, access: &Access) {
        self.bind_service(access.resume);
    }

    /// Transfers one register of the access. Uses [`T2`].
    pub(super) fn transfer_access(&mut self, op: Transfer, rt: Reg, access: &Access) {
        match access.place {
            Place::Distant { distance, address } => {
                self.asm.transfer_indexed(op, rt, distance, address);
            }
            Place::Host { register, offset } if op.reaches(offset) => {
                self.asm.transfer_near(op, rt, register, offset);
            }
            Place::Host { .. } => {
                let (base, offset) = self.host_location(access, 0);
                self.asm.transfer(op, rt, base, offset);
            }
        }
    }

    /// The host address of the access as a register and an offset of at most
    /// `limit`. Uses [`T2`].
    pub(super) fn host_location(&mut self, access: &Access, limit: u32) -> (Reg, u32) {
        match access.place {
            Place::Host { register, offset } if offset <= limit => (register, offset),
            Place::Host { register, offset } => {
                let field = add_immediate(offset).expect("a window is below 4 KiB");
                self.asm
                    .add_immediate_x(AddImmediate::Add, T2, register, field);
                (T2, 0)
            }
            Place::Distant { distance, address } => {
                self.asm
                    .shifted_x(Shifted::Add, T2, distance, address, Shift::Lsl, 0);
                (T2, 0)
            }
        }
    }

    /// Computes the transfer address in [`T1`].
    fn transfer_address(&mut self, address: &Address) -> Option<(Reg, Writeback)> {
        let base = match (address.base, address.offset) {
            (Value::Const(base), Offset::Const(offset)) => {
                self.asm.constant(T1, base.wrapping_add(offset));
                return None;
            }
            (Value::Const(base), _) => {
                self.asm.constant(T0, base);
                T0
            }
            (Value::Reg(base), _) => base,
        };
        if address.index == Index::Post {
            self.asm.mov(T1, base);
            let writeback = match address.offset {
                Offset::Const(offset) => Writeback::Address(offset),
                offset => {
                    self.add_offset(T4, base, offset);
                    Writeback::Computed
                }
            };
            return Some((base, writeback));
        }
        self.add_offset(T1, base, address.offset);
        (address.index == Index::Pre).then_some((base, Writeback::Address(0)))
    }

    /// `rd = base + offset`.
    fn add_offset(&mut self, rd: Reg, base: Reg, offset: Offset) {
        match offset {
            Offset::Const(offset) => self.add_constant(rd, base, offset),
            Offset::Reg {
                rm,
                shift,
                rrx,
                subtract,
            } => {
                let operand = match shift {
                    _ if rrx => Operand2::Rrx { rm },
                    None => Operand2::Reg(rm),
                    Some((kind, amount)) => Operand2::Shift { rm, kind, amount },
                };
                let source = self.shifted_source(operand, false);
                let op = if subtract { Shifted::Sub } else { Shifted::Add };
                self.asm
                    .shifted(op, rd, base, source.register, source.shift, source.amount);
            }
        }
    }

    /// Translates the address in [`T1`]. The slot is that of the last byte,
    /// so the tag of an access that crosses a page cannot match. Uses
    /// [`T0`] and [`T2`].
    pub(super) fn probe(&mut self, size: u32, align_mask: u32, table: Reg, slow: Label) {
        self.check_alignment(align_mask, slow);
        self.find_page(size, table, slow);
    }

    /// Goes to `slow` if the address in [`T1`] has one of the bits of
    /// `align_mask`. Uses [`T0`].
    pub(super) fn check_alignment(&mut self, align_mask: u32, slow: Label) {
        if align_mask != 0 {
            self.logical_constant(LogicalImmediate::And, T0, T1, align_mask);
            self.asm.cbnz(T0, slow);
        }
    }

    /// [`Self::probe`] without the check of the alignment.
    pub(super) fn find_page(&mut self, size: u32, table: Reg, slow: Label) {
        let last = if size > 1 {
            let field = add_immediate(size - 1).expect("a transfer is below 4 KiB");
            self.asm.add_immediate(AddImmediate::Add, T2, T1, field);
            T2
        } else {
            T1
        };
        self.asm
            .ubfx(T2, last, A32_PAGE_SHIFT, A32_TLB_ENTRIES.ilog2());
        self.asm
            .shifted_x(Shifted::Add, T2, table, T2, Shift::Lsl, 4);
        let entries = A32TranslationTable::ENTRIES_OFFSET as i32;
        self.asm.pair(Pair::LdpX, T0, T2, T2, entries);
        self.asm
            .shifted_x(Shifted::Eor, T0, T0, T1, Shift::Lsr, A32_PAGE_SHIFT as u8);
        self.asm.cbnz_x(T0, slow);
    }
}
