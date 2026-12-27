//! Exclusive, acquiring and releasing accesses, and swaps.
//!
//! The native exclusive monitor is [`A32NativeState::reservation`]. A load
//! makes a reservation only in a page that the table for stores covers, and
//! that table covers only pages that no other observer uses. So nothing but
//! this code can end the reservation: it replaces the table for stores with
//! an empty one, and the runtime, which every other store then calls, hands
//! the reservation to the interpreter's monitor first.
//!
//! In shared memory there is no native reservation, and only the pairs of
//! [`pairs`](super::super::pairs) run natively, as well as stores that find
//! no reservation.
//!
//! Loads and stores of the host already acquire and release. A guest load
//! that acquires must also not pass an earlier store that releases, so that
//! store is an exchange.

use super::super::emit::{HostEmitter, Label};
use super::super::op::{Exclusive, Insn, Op};
use super::asm::{Arith, Cond, RAX, RCX, RDX, Reg, Rm, ShiftOp};
use super::memory::Service;
use super::{Class, Emitter, guest, state};
use crate::abi::aarch32::region::A32NativeState;

/// The translated address of an access.
const HOST: Rm = Rm::Mem { base: RAX, disp: 0 };

const RESERVED_ADDRESS: Rm = state(A32NativeState::RESERVATION_OFFSET);
const RESERVED_SIZE: Rm = state(A32NativeState::RESERVATION_OFFSET + 4);
const MONITOR_OPEN: Rm = state(A32NativeState::MONITOR_OPEN_OFFSET);
const PAIRED_LOAD: Rm = state(A32NativeState::PAIRED_LOAD_OFFSET);
const PAIRED_VALUE: Rm = state(A32NativeState::PAIRED_VALUE_OFFSET);

impl Emitter {
    pub(super) fn synchronization(&mut self, insn: &Insn, site: u32) -> Option<Class> {
        if !insn.op.is_synchronization() {
            return None;
        }
        let Service {
            slow,
            retry,
            resume,
        } = self.service_stub(site);
        self.bind(retry);
        match insn.op {
            Op::LoadExclusive(access) => self.load_exclusive(&access, slow),
            Op::StoreExclusive { rd, access } => {
                self.store_exclusive(rd, &access, slow, resume);
            }
            Op::ClearExclusive => self.clear_exclusive(slow, resume),
            Op::LoadAcquire { rt, rn, size } => {
                let size = u32::from(size);
                self.asm.mov(RAX, guest(rn));
                self.probe(size, size - 1, A32NativeState::READ_TABLE_OFFSET, slow);
                self.load_zero_extended(rt, size);
            }
            Op::StoreRelease { rt, rn, size } => {
                self.exchange(rt, rn, size, slow);
            }
            Op::Swap { rt, rm, rn, size } => {
                self.exchange(rm, rn, size, slow);
                if size == 1 {
                    self.asm.zero_extend_8(RDX, Rm::Reg(RDX));
                }
                self.order_bytes(RDX, u32::from(size));
                self.asm.store(guest(rt), RDX);
            }
            _ => {}
        }
        self.bind(resume);
        Some(Class::Native)
    }

    /// Exchanges the low `size` bytes of a guest register with the memory at
    /// `rn`. The old bytes are in EDX in the order of the memory, below bits
    /// that have no meaning.
    fn exchange(&mut self, source: u8, rn: u8, size: u8, slow: Label) {
        let bytes = u32::from(size);
        self.asm.mov(RAX, guest(rn));
        self.probe(bytes, bytes - 1, A32NativeState::WRITE_TABLE_OFFSET, slow);
        self.asm.mov(RDX, guest(source));
        self.order_bytes(RDX, bytes);
        self.asm.exchange(HOST, RDX, size);
    }

    /// Loads 1, 2 or 4 bytes at the translated address into a guest
    /// register.
    fn load_zero_extended(&mut self, rt: u8, size: u32) {
        let rd = match guest(rt) {
            Rm::Reg(host) => host,
            Rm::Mem { .. } => RDX,
        };
        match size {
            1 => self.asm.zero_extend_8(rd, HOST),
            2 => self.asm.zero_extend_16(rd, HOST),
            _ => self.asm.mov(rd, HOST),
        }
        self.order_bytes(rd, size);
        self.asm.store(guest(rt), rd);
    }

    fn exclusive_address(&mut self, rd: Reg, access: &Exclusive) {
        self.asm.mov(rd, guest(access.rn));
        if access.offset != 0 {
            self.asm.arith_imm(Arith::Add, Rm::Reg(rd), access.offset);
        }
    }

    fn load_exclusive(&mut self, access: &Exclusive, slow: Label) {
        let size = u32::from(access.size);
        self.exclusive_address(RAX, access);
        self.probe(size, size - 1, A32NativeState::EXCLUSIVE_TABLE_OFFSET, slow);
        // The translation has replaced the guest address.
        self.exclusive_address(RCX, access);
        self.asm.store(RESERVED_ADDRESS, RCX);
        self.asm.mov_imm(RESERVED_SIZE, size);
        self.use_store_table(A32NativeState::CLOSED_TABLE_OFFSET);
        match access.rt2 {
            Some(rt2) => {
                self.asm.mov_64(RAX, HOST);
                self.order_bytes(RAX, size);
                self.asm.store(guest(access.rt), RAX);
                self.asm.shift_imm_64(ShiftOp::Shr, Rm::Reg(RAX), 32);
                self.asm.store(guest(rt2), RAX);
            }
            None => self.load_zero_extended(access.rt, size),
        }
    }

    /// The runtime ends a reservation of other bytes.
    fn store_exclusive(&mut self, rd: u8, access: &Exclusive, slow: Label, resume: Label) {
        let size = u32::from(access.size);
        let unreserved = self.asm.new_label();
        self.exclusive_address(RAX, access);
        self.asm.arith_imm(Arith::Cmp, RESERVED_SIZE, 0);
        self.asm.jcc(Cond::Equal, unreserved);
        self.asm.arith(Arith::Cmp, RAX, RESERVED_ADDRESS);
        self.asm.jcc(Cond::NotEqual, slow);
        self.asm.arith_imm(Arith::Cmp, RESERVED_SIZE, size);
        self.asm.jcc(Cond::NotEqual, slow);
        self.probe(size, 0, A32NativeState::EXCLUSIVE_TABLE_OFFSET, slow);
        self.asm.mov(RDX, guest(access.rt));
        if access.rt2.is_none() {
            self.order_bytes(RDX, size);
        }
        match (access.rt2, size) {
            (Some(rt2), _) => {
                self.asm.mov(RCX, guest(rt2));
                self.asm.shift_imm_64(ShiftOp::Shl, Rm::Reg(RCX), 32);
                self.asm.arith_64(Arith::Or, RCX, Rm::Reg(RDX));
                self.order_bytes(RCX, size);
                self.asm.store_64(HOST, RCX);
            }
            (None, 1) => self.asm.store_8(HOST, RDX),
            (None, 2) => self.asm.store_16(HOST, RDX),
            (None, _) => self.asm.store(HOST, RDX),
        }
        if access.ordered {
            // A later load that acquires must not pass this store.
            self.asm.mfence();
        }
        self.end_reservation();
        self.asm.mov_imm(guest(rd), 0);
        self.asm.jmp(resume);

        self.asm.bind(unreserved);
        self.fail_store(rd, size, slow);
    }

    /// The store of `size` bytes at EAX without a native reservation. It
    /// fails without an access to the memory if its address is aligned and
    /// the interpreter's monitor is closed as well. Systems execute such a
    /// store to clear the monitor when they return from an exception.
    fn fail_store(&mut self, rd: u8, size: u32, slow: Label) {
        if size > 1 {
            self.asm.test_imm(Rm::Reg(RAX), size - 1);
            self.asm.jcc(Cond::NotEqual, slow);
        }
        self.asm.arith_imm(Arith::Cmp, MONITOR_OPEN, 0);
        self.asm.jcc(Cond::NotEqual, slow);
        // The load of a pair has made no reservation. Its store can be here
        // instead of in the pair.
        self.asm.arith_imm(Arith::Cmp, PAIRED_LOAD, 0);
        self.asm.jcc(Cond::NotEqual, slow);
        self.asm.mov_imm(guest(rd), 1);
    }

    /// An exclusive store in shared memory whose load is not known.
    pub(super) fn store_without_pair(&mut self, rd: u8, access: &Exclusive, site: u32) {
        let Service {
            slow,
            retry,
            resume,
        } = self.service_stub(site);
        self.bind(retry);
        self.exclusive_address(RAX, access);
        self.fail_store(rd, u32::from(access.size), slow);
        self.bind(resume);
    }

    /// Ends the native reservation. The runtime clears an open monitor of the
    /// interpreter.
    fn clear_exclusive(&mut self, slow: Label, resume: Label) {
        self.asm.arith_imm(Arith::Cmp, MONITOR_OPEN, 0);
        self.asm.jcc(Cond::NotEqual, slow);
        self.asm.mov_imm(PAIRED_LOAD, 0);
        self.asm.arith_imm(Arith::Cmp, RESERVED_SIZE, 0);
        self.asm.jcc(Cond::Equal, resume);
        self.end_reservation();
    }

    /// The load of an exclusive pair at the guest address `load`. It keeps
    /// the bytes as they are in memory for the store to compare.
    pub(super) fn load_of_pair(&mut self, access: &Exclusive, load: u32, site: u32) {
        let size = u32::from(access.size);
        let Service {
            slow,
            retry,
            resume,
        } = self.service_stub(site);
        self.bind(retry);
        self.exclusive_address(RAX, access);
        self.asm.arith_imm(Arith::Cmp, MONITOR_OPEN, 0);
        self.asm.jcc(Cond::NotEqual, slow);
        self.probe(size, size - 1, A32NativeState::READ_TABLE_OFFSET, slow);
        match size {
            1 => self.asm.zero_extend_8(RDX, HOST),
            2 => self.asm.zero_extend_16(RDX, HOST),
            4 => self.asm.mov(RDX, HOST),
            _ => self.asm.mov_64(RDX, HOST),
        }
        self.asm.store_64(PAIRED_VALUE, RDX);
        self.asm.mov_imm(PAIRED_LOAD, load);
        self.order_bytes(RDX, size);
        self.asm.store(guest(access.rt), RDX);
        if let Some(rt2) = access.rt2 {
            self.asm.shift_imm_64(ShiftOp::Shr, Rm::Reg(RDX), 32);
            self.asm.store(guest(rt2), RDX);
        }
        self.bind(resume);
    }

    /// The store of an exclusive pair, which compares the memory with the
    /// loaded value.
    pub(super) fn store_of_pair(&mut self, rd: u8, access: &Exclusive, site: u32) {
        const TARGET: Rm = Rm::Mem { base: RCX, disp: 0 };
        let Service {
            slow,
            retry,
            resume,
        } = self.service_stub(site);
        self.bind(retry);
        self.exclusive_address(RAX, access);
        // The load has checked the alignment.
        let size = u32::from(access.size);
        self.probe(size, 0, A32NativeState::WRITE_TABLE_OFFSET, slow);
        self.asm.mov_64(RCX, Rm::Reg(RAX));
        self.asm.mov(RDX, guest(access.rt));
        if let Some(rt2) = access.rt2 {
            self.asm.mov(RAX, guest(rt2));
            self.asm.shift_imm_64(ShiftOp::Shl, Rm::Reg(RAX), 32);
            self.asm.arith_64(Arith::Or, RDX, Rm::Reg(RAX));
        }
        self.order_bytes(RDX, size);
        self.asm.mov_64(RAX, PAIRED_VALUE);
        self.asm.compare_and_exchange(TARGET, RDX, access.size);
        self.asm.setcc(Cond::NotEqual, Rm::Reg(RAX));
        self.asm.zero_extend_8(RAX, Rm::Reg(RAX));
        self.asm.store(guest(rd), RAX);
        self.asm.mov_imm(PAIRED_LOAD, 0);
        self.bind(resume);
    }

    fn end_reservation(&mut self) {
        self.use_store_table(A32NativeState::EXCLUSIVE_TABLE_OFFSET);
        self.asm.mov_imm(RESERVED_SIZE, 0);
    }

    /// Selects the table for stores by the offset of its pointer. Uses RCX.
    fn use_store_table(&mut self, pointer: u32) {
        self.asm.mov_64(RCX, state(pointer));
        self.asm
            .store_64(state(A32NativeState::WRITE_TABLE_OFFSET), RCX);
    }
}
