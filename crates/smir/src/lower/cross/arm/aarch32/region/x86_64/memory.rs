//! Loads and stores through the inline translation tables.
//!
//! An access that the tables do not cover, that crosses a page or that is
//! not aligned as the core requires calls the runtime, which either fills
//! the table and has the access repeated or runs the whole instruction.
//! Nothing is written before the check, so the runtime sees the state at the
//! instruction boundary. The host order is stronger than the guest's, so no
//! access needs a barrier.
//!
//! An access in a window has no check. The host address of the window is in
//! [`A32NativeState::windows`].

use super::super::emit::{HostEmitter, Label};
use super::super::op::{
    Address, Dest, Index, Insn, LoadKind, Multiple, Offset, Op, Operand2, PcWrite, Value,
};
use super::super::windows::{Window, WindowUse};
use super::alu::Source;
use super::asm::{Arith, Cond, RAX, RCX, RDX, Reg, Rm, ShiftOp, mem};
use super::{Class, Emitter, Stub, guest, state};
use crate::abi::aarch32::region::{A32_PAGE_SHIFT, A32_TLB_ENTRIES, A32NativeState};
use rax_model_arm::decoder::Condition;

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
fn window_field(slot: usize) -> Rm {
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
                    Dest::Reg(rd) => match guest(rd) {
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
                    Dest::Reg(register) => self.asm.store(guest(register), rd),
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
                    Value::Reg(register) => match guest(register) {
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
                    self.asm.store(guest(rt), RAX);
                }
                self.asm.shift_imm_64(ShiftOp::Shr, Rm::Reg(RAX), 32);
                if written_back != Some(rt2) {
                    self.asm.store(guest(rt2), RAX);
                }
                self.finish_access(&access);
            }
            Op::StoreDual {
                rt,
                rt2,
                ref address,
            } => {
                let access = self.access(address, 8, true, site);
                self.asm.mov(RCX, guest(rt2));
                self.asm.shift_imm_64(ShiftOp::Shl, Rm::Reg(RCX), 32);
                self.asm.mov(RDX, guest(rt));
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
                self.asm.mov(RAX, guest(rm));
                if half {
                    self.asm.arith(Arith::Add, RAX, Rm::Reg(RAX));
                }
                match base {
                    Value::Reg(register) => self.asm.arith(Arith::Add, RAX, guest(register)),
                    Value::Const(constant) => {
                        self.asm.arith_imm(Arith::Add, Rm::Reg(RAX), constant);
                    }
                }
                self.probe(
                    1 << u32::from(half),
                    0,
                    A32NativeState::READ_TABLE_OFFSET,
                    service.slow,
                );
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
            let destination = transferred(transfer, register);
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
            let stored = match transferred(transfer, register) {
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

    fn write_back_multiple(&mut self, transfer: &Multiple) {
        if let Some(offset) = transfer.writeback {
            self.asm
                .arith_imm(Arith::Add, guest(transfer.rn), offset as u32);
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
        debug_assert!(!is_return || self.route.window.is_none());
        if let Some(window) = self.route.window {
            self.load_window(window);
            return (window.offset, self.asm.new_label());
        }
        let service = self.service_stub(site);
        self.bind(service.retry);
        self.asm.mov(RAX, guest(transfer.rn));
        if transfer.first != 0 {
            self.asm
                .arith_imm(Arith::Add, Rm::Reg(RAX), transfer.first as u32);
        }
        if is_return {
            self.prepare_return(service.slow);
        }
        self.probe(transfer.size(), 3, table, service.slow);
        (0, service.resume)
    }

    /// Loads the host address of a window into RAX.
    fn load_window(&mut self, window: WindowUse) {
        self.asm.mov_64(RAX, window_field(window.slot));
    }

    /// Translates a window and keeps its host address. Goes to `miss` if one
    /// translation does not cover it.
    pub(super) fn translate_window(&mut self, window: &Window, miss: Label) {
        self.load_value(RAX, window.base);
        if window.offset != 0 {
            self.asm.arith_imm(Arith::Add, Rm::Reg(RAX), window.offset);
        }
        let table = self.data_table(window.write, window.as_user, miss);
        self.probe(window.size, u32::from(window.align_mask), table, miss);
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
        let service = self.service_stub(site);
        self.bind(service.retry);
        self.transfer_address(address);
        let table = self.data_table(write, address.as_user, service.slow);
        self.probe(size, u32::from(address.align_mask), table, service.slow);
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
                slow: retreat,
                retry,
                resume,
            };
        }
        let slow = self.asm.new_label();
        self.stubs.push(Stub::Service {
            entry: slow,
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
            Offset::Const(offset) => self.asm.arith_imm(Arith::Add, guest(base), offset),
            Offset::Reg { subtract, .. } => {
                // The operand uses RCX and RDX only.
                self.offset_operand(offset, RCX);
                let op = if subtract { Arith::Sub } else { Arith::Add };
                self.asm.arith_store(op, guest(base), RCX);
            }
        }
    }

    /// Computes the transfer address in EAX.
    fn transfer_address(&mut self, address: &Address) {
        let applies = address.index != Index::Post;
        match address.offset {
            Offset::Const(offset) => {
                let offset = if applies { offset } else { 0 };
                match address.base {
                    Value::Const(base) => {
                        self.asm.mov_imm(Rm::Reg(RAX), base.wrapping_add(offset));
                    }
                    Value::Reg(base) => match guest(base) {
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
                }
            }
            Offset::Reg { subtract, .. } => {
                if applies {
                    self.offset_operand(address.offset, RCX);
                }
                self.load_value(RAX, address.base);
                if applies {
                    let op = if subtract { Arith::Sub } else { Arith::Add };
                    self.asm.arith(op, RAX, Rm::Reg(RCX));
                }
            }
        }
    }

    /// Loads the magnitude of a register offset. Uses EDX.
    fn offset_operand(&mut self, offset: Offset, rd: Reg) {
        let Offset::Reg { rm, shift, rrx, .. } = offset else {
            return;
        };
        let operand = match shift {
            _ if rrx => Operand2::Rrx { rm },
            None => Operand2::Reg(rm),
            Some((kind, amount)) => Operand2::Shift { rm, kind, amount },
        };
        let source: Source = self.operand(operand, false);
        self.load_source(rd, source);
    }

    /// Translates the address in EAX to a host address in RAX, or goes to
    /// `slow` with EAX unchanged. The slot is that of the last byte, so the
    /// tag of an access that crosses a page cannot match.
    pub(super) fn probe(&mut self, size: u32, align_mask: u32, table: u32, slow: Label) {
        const SLOT: Rm = Rm::Reg(RCX);
        if align_mask != 0 {
            self.asm.test_imm_8(Rm::Reg(RAX), align_mask as u8);
            self.asm.jcc(Cond::NotEqual, slow);
        }
        if size > 1 {
            self.asm.lea(RCX, RAX, size as i32 - 1);
        } else {
            self.asm.mov(RCX, Rm::Reg(RAX));
        }
        self.asm.shift_imm(ShiftOp::Shr, SLOT, A32_PAGE_SHIFT as u8);
        self.asm
            .arith_imm(Arith::And, SLOT, A32_TLB_ENTRIES as u32 - 1);
        self.asm.shift_imm(ShiftOp::Shl, SLOT, 4);
        self.asm.arith_64(Arith::Add, RCX, state(table));
        self.asm.mov(RDX, Rm::Reg(RAX));
        self.asm
            .shift_imm(ShiftOp::Shr, Rm::Reg(RDX), A32_PAGE_SHIFT as u8);
        self.asm.cmp_mem_64(mem(RCX, 0), RDX);
        self.asm.jcc(Cond::NotEqual, slow);
        self.asm.arith_64(Arith::Add, RAX, mem(RCX, 8));
    }
}

/// The registers of a transfer list, lowest first.
fn listed(list: u16) -> impl Iterator<Item = u8> {
    (0..16).filter(move |register| list >> register & 1 != 0)
}

/// Where the register `register` of the list of `transfer` is.
fn transferred(transfer: &Multiple, register: u8) -> Rm {
    match register {
        13 | 14 if transfer.user => {
            state(A32NativeState::USER_STACK_OFFSET + 4 * u32::from(register - 13))
        }
        _ => guest(register),
    }
}
