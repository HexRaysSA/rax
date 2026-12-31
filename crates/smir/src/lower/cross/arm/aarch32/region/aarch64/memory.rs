//! Loads and stores through the inline translation tables.
//!
//! An access that the tables do not cover, that crosses a page or that is
//! not aligned as the core requires calls the runtime, which either fills
//! the table and has the access repeated or runs the whole instruction.
//! Nothing is written before the check, so the runtime sees the state at the
//! instruction boundary.
//!
//! An access in a window has no check. The host address of the window is in
//! one of the [`WINDOWS`] registers.

use super::super::emit::Label;
use super::super::windows::Window;
use super::asm::{LogicalImmediate, Pair, Reg, Shift, Shifted, Transfer, ZR};
use super::{
    AddImmediate, Class, Emitter, READ_TABLE, STATE, Stub, T0, T1, T2, T3, T4, WINDOWS,
    WRITE_TABLE, add_immediate,
};
use crate::abi::aarch32::region::{A32_PAGE_SHIFT, A32_TLB_ENTRIES, A32NativeState};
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
    /// [`T1`] holds the guest address and [`T2`] the value that turns it
    /// into a host address.
    Translated,
    /// At an offset from the host address in a register.
    Host { register: Reg, offset: u32 },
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
                self.write_back(&access);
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
                self.split(T0, rt, rt2);
                self.write_back(&access);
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
                let base = self.read(base, T0);
                self.asm
                    .shifted(Shifted::Add, T1, base, rm, Shift::Lsl, u8::from(half));
                self.probe(1 << u32::from(half), 0, READ_TABLE, service.slow);
                let op = if half { Transfer::Ldrh } else { Transfer::Ldrb };
                self.asm.transfer_indexed(op, T1, T2, T1);
                self.order_loaded(T1, 1 << u32::from(half));
                self.asm.constant(T0, origin | 1);
                self.asm.shifted(Shifted::Add, T1, T0, T1, Shift::Lsl, 1);
                self.leave_to_register();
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
        debug_assert!(!is_return || self.route.window.is_none());
        if let Some(access) = self.window_access(writeback) {
            return access;
        }
        let service = self.service_stub(site);
        self.bind_service(service.retry);
        self.add_constant(T1, transfer.rn, transfer.first as u32);
        self.probe(transfer.size(), 3, table, service.slow);
        if is_return {
            self.prepare_return(service.slow);
        }
        Access {
            place: Place::Translated,
            resume: service.resume,
            writeback,
        }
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
        let service = self.service_stub(site);
        self.bind_service(service.retry);
        let writeback = self.transfer_address(address);
        let table = self.data_table(write, address.as_user, service.slow);
        self.probe(size, u32::from(address.align_mask), table, service.slow);
        Access {
            place: Place::Translated,
            resume: service.resume,
            writeback,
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

    /// Translates a window and keeps its host address. Goes to `miss` if one
    /// translation does not cover it.
    pub(super) fn translate_window(&mut self, window: &Window, miss: Label) {
        match window.base {
            Value::Reg(base) => self.add_constant(T1, base, window.offset),
            Value::Const(base) => self.asm.constant(T1, base.wrapping_add(window.offset)),
        }
        self.expect_control(miss);
        let table = self.data_table(window.write, window.as_user, miss);
        self.probe(window.size, u32::from(window.align_mask), table, miss);
        self.asm
            .shifted_x(Shifted::Add, WINDOWS[window.slot], T2, T1, Shift::Lsl, 0);
    }

    /// The labels for an instruction that might need the runtime. The code
    /// up to `resume` must not switch FPCR, because the service call returns
    /// with FPCR as it is at this point of the code. The labels are placed
    /// with [`Self::bind_service`].
    pub(super) fn service_stub(&mut self, site: u32) -> Service {
        let retry = self.asm.new_label();
        let resume = self.asm.new_label();
        if let Some(retreat) = self.route.retreat {
            self.expect_control(retreat);
            return Service {
                slow: retreat,
                retry,
                resume,
            };
        }
        let slow = self.asm.new_label();
        self.push_stub(Stub::Service {
            entry: slow,
            site,
            retry,
            resume,
            standard_fp: self.standard_fp,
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
        let entry = self.asm.new_label();
        self.push_stub(Stub::Jump {
            entry,
            target: slow,
        });
        entry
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
            Place::Translated => self.asm.transfer_indexed(op, rt, T2, T1),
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
            Place::Translated => {
                self.asm.shifted_x(Shifted::Add, T2, T2, T1, Shift::Lsl, 0);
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
        if align_mask != 0 {
            self.logical_constant(LogicalImmediate::And, T0, T1, align_mask);
            self.asm.cbnz(T0, slow);
        }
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
        self.asm.pair(Pair::LdpX, T0, T2, T2, 0);
        self.asm
            .shifted_x(Shifted::Eor, T0, T0, T1, Shift::Lsr, A32_PAGE_SHIFT as u8);
        self.asm.cbnz_x(T0, slow);
    }
}
