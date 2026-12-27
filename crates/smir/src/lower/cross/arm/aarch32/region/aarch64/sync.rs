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

use super::super::emit::Label;
use super::super::op::{Exclusive, Insn, Op};
use super::asm::{AddImmediate, Ordered, Pair, Shift, Shifted, StoreExclusive, Transfer, ZR};
use super::memory::Service;
use super::{Class, Emitter, READ_TABLE, STATE, T0, T1, T2, T3, T4, T5, WRITE_TABLE};
use crate::abi::aarch32::region::A32NativeState;

/// The size field of the reservation.
const RESERVED_SIZE: u32 = A32NativeState::RESERVATION_OFFSET + 4;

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
        self.bind_service(retry);
        match insn.op {
            Op::LoadExclusive(access) => self.load_exclusive(&access, slow),
            Op::StoreExclusive { rd, access } => {
                self.store_exclusive(rd, &access, slow, resume);
            }
            Op::ClearExclusive => self.clear_exclusive(slow, resume),
            Op::LoadAcquire { rt, rn, size } => {
                self.asm.mov(T1, rn);
                self.probe(u32::from(size), u32::from(size - 1), READ_TABLE, slow);
                self.host_address();
                let op = match size {
                    1 => Ordered::Ldarb,
                    2 => Ordered::Ldarh,
                    _ => Ordered::Ldar,
                };
                self.asm.ordered(op, rt, T2);
                self.order_loaded(rt, u32::from(size));
            }
            Op::StoreRelease { rt, rn, size } => {
                self.asm.mov(T1, rn);
                self.probe(u32::from(size), u32::from(size - 1), WRITE_TABLE, slow);
                self.host_address();
                let op = match size {
                    1 => Ordered::Stlrb,
                    2 => Ordered::Stlrh,
                    _ => Ordered::Stlr,
                };
                let value = self.order_stored(rt, T0, u32::from(size));
                self.asm.ordered(op, value, T2);
            }
            Op::Swap { rt, rm, rn, size } => {
                self.asm.mov(T1, rn);
                self.probe(u32::from(size), u32::from(size - 1), WRITE_TABLE, slow);
                self.host_address();
                let (load, store) = if size == 1 {
                    (Ordered::Ldaxrb, StoreExclusive::Stlxrb)
                } else {
                    (Ordered::Ldaxr, StoreExclusive::Stlxr)
                };
                let value = self.order_stored(rm, T3, u32::from(size));
                let again = self.asm.new_label();
                self.asm.bind(again);
                self.asm.ordered(load, T0, T2);
                self.asm.store_exclusive(store, T4, value, T2);
                self.asm.cbnz(T4, again);
                self.order_loaded(T0, u32::from(size));
                self.asm.mov(rt, T0);
            }
            _ => {}
        }
        self.bind_service(resume);
        Some(Class::Native)
    }

    /// Adds the guest address in [`T1`] to the value in [`T2`] that
    /// [`probe`](Self::probe) left.
    fn host_address(&mut self) {
        self.asm.shifted_x(Shifted::Add, T2, T2, T1, Shift::Lsl, 0);
    }

    fn load_exclusive(&mut self, access: &Exclusive, slow: Label) {
        let size = u32::from(access.size);
        self.add_constant(T1, access.rn, access.offset);
        self.asm.transfer(
            Transfer::LdrX,
            T4,
            STATE,
            A32NativeState::EXCLUSIVE_TABLE_OFFSET,
        );
        self.probe(size, size - 1, T4, slow);
        self.asm.constant(T3, size);
        self.asm.pair(
            Pair::Stp,
            T1,
            T3,
            STATE,
            A32NativeState::RESERVATION_OFFSET as i32,
        );
        self.use_store_table(A32NativeState::CLOSED_TABLE_OFFSET);
        match access.rt2 {
            Some(rt2) => {
                self.asm.transfer_indexed(Transfer::LdrX, T0, T2, T1);
                self.order_loaded(T0, size);
                self.split(T0, access.rt, rt2);
            }
            None => {
                let op = match size {
                    1 => Transfer::Ldrb,
                    2 => Transfer::Ldrh,
                    _ => Transfer::Ldr,
                };
                self.asm.transfer_indexed(op, access.rt, T2, T1);
                self.order_loaded(access.rt, size);
            }
        }
        if access.ordered {
            self.asm.dmb();
        }
    }

    /// The runtime ends a reservation of other bytes.
    fn store_exclusive(&mut self, rd: u8, access: &Exclusive, slow: Label, resume: Label) {
        let size = u32::from(access.size);
        let unreserved = self.asm.new_label();
        self.add_constant(T1, access.rn, access.offset);
        self.asm.pair(
            Pair::Ldp,
            T0,
            T3,
            STATE,
            A32NativeState::RESERVATION_OFFSET as i32,
        );
        self.asm.cbz(T3, unreserved);
        self.asm.rrr(Shifted::Eor, T0, T0, T1);
        self.asm.add_immediate(AddImmediate::Sub, T3, T3, size);
        self.asm.rrr(Shifted::Orr, T0, T0, T3);
        self.asm.cbnz(T0, slow);
        self.asm.transfer(
            Transfer::LdrX,
            T4,
            STATE,
            A32NativeState::EXCLUSIVE_TABLE_OFFSET,
        );
        self.probe(size, 0, T4, slow);
        if access.ordered {
            self.asm.dmb();
        }
        match access.rt2 {
            Some(rt2) => {
                self.join(T0, access.rt, rt2);
                let pair = self.order_stored(T0, T0, size);
                self.asm.transfer_indexed(Transfer::StrX, pair, T2, T1);
            }
            None => {
                let op = match size {
                    1 => Transfer::Strb,
                    2 => Transfer::Strh,
                    _ => Transfer::Str,
                };
                let value = self.order_stored(access.rt, T0, size);
                self.asm.transfer_indexed(op, value, T2, T1);
            }
        }
        self.end_reservation();
        self.asm.constant(rd, 0);
        self.asm.b(resume);

        self.asm.bind(unreserved);
        self.fail_store(rd, size, slow);
    }

    /// The store of `size` bytes at [`T1`] without a native reservation. It
    /// fails without an access to the memory if its address is aligned and
    /// the interpreter's monitor is closed as well. Systems execute such a
    /// store to clear the monitor when they return from an exception.
    fn fail_store(&mut self, rd: u8, size: u32, slow: Label) {
        if size > 1 {
            self.asm.ubfx(T0, T1, 0, size.trailing_zeros());
            self.asm.cbnz(T0, slow);
        }
        self.branch_if_monitor_open(slow);
        // The load of a pair has made no reservation. Its store can be here
        // instead of in the pair.
        self.asm
            .transfer(Transfer::Ldr, T0, STATE, A32NativeState::PAIRED_LOAD_OFFSET);
        self.asm.cbnz(T0, slow);
        self.asm.constant(rd, 1);
    }

    /// An exclusive store in shared memory whose load is not known.
    pub(super) fn store_without_pair(&mut self, rd: u8, access: &Exclusive, site: u32) {
        let Service {
            slow,
            retry,
            resume,
        } = self.service_stub(site);
        self.bind_service(retry);
        self.add_constant(T1, access.rn, access.offset);
        self.fail_store(rd, u32::from(access.size), slow);
        self.bind_service(resume);
    }

    /// Ends the native reservation. The runtime clears an open monitor of the
    /// interpreter.
    fn clear_exclusive(&mut self, slow: Label, resume: Label) {
        self.branch_if_monitor_open(slow);
        self.asm
            .transfer(Transfer::Str, ZR, STATE, A32NativeState::PAIRED_LOAD_OFFSET);
        self.asm.transfer(Transfer::Ldr, T0, STATE, RESERVED_SIZE);
        self.asm.cbz(T0, resume);
        self.end_reservation();
    }

    fn branch_if_monitor_open(&mut self, label: Label) {
        self.asm.transfer(
            Transfer::Ldr,
            T0,
            STATE,
            A32NativeState::MONITOR_OPEN_OFFSET,
        );
        self.asm.cbnz(T0, label);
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
        self.bind_service(retry);
        self.add_constant(T1, access.rn, access.offset);
        self.branch_if_monitor_open(slow);
        self.probe(size, size - 1, READ_TABLE, slow);
        if access.ordered {
            self.host_address();
            self.asm.load_acquire(size, T0, T2);
        } else {
            let op = match size {
                1 => Transfer::Ldrb,
                2 => Transfer::Ldrh,
                4 => Transfer::Ldr,
                _ => Transfer::LdrX,
            };
            self.asm.transfer_indexed(op, T0, T2, T1);
        }
        self.asm.transfer(
            Transfer::StrX,
            T0,
            STATE,
            A32NativeState::PAIRED_VALUE_OFFSET,
        );
        self.asm.constant(T3, load);
        self.asm
            .transfer(Transfer::Str, T3, STATE, A32NativeState::PAIRED_LOAD_OFFSET);
        self.order_loaded(T0, size);
        match access.rt2 {
            Some(rt2) => self.split(T0, access.rt, rt2),
            None => self.asm.mov(access.rt, T0),
        }
        self.bind_service(resume);
    }

    /// The store of an exclusive pair. The access acquires in every case:
    /// what depends on the loaded value must not see memory from before the
    /// time at which the pair takes effect.
    pub(super) fn store_of_pair(&mut self, rd: u8, access: &Exclusive, site: u32) {
        let size = u32::from(access.size);
        let Service {
            slow,
            retry,
            resume,
        } = self.service_stub(site);
        self.bind_service(retry);
        self.add_constant(T1, access.rn, access.offset);
        // The load has checked the alignment.
        self.probe(size, 0, WRITE_TABLE, slow);
        self.host_address();
        let value = match access.rt2 {
            Some(rt2) => {
                self.join(T0, access.rt, rt2);
                T0
            }
            None => access.rt,
        };
        let value = self.order_stored(value, T0, size);
        self.asm.transfer(
            Transfer::LdrX,
            T3,
            STATE,
            A32NativeState::PAIRED_VALUE_OFFSET,
        );
        if self.features.lse {
            self.asm.mov_x(T4, T3);
            self.asm
                .compare_and_swap(size, access.ordered, T4, value, T2);
            self.asm.shifted_x(Shifted::Eor, T3, T3, T4, Shift::Lsl, 0);
        } else {
            let again = self.asm.new_label();
            let differs = self.asm.new_label();
            self.asm.bind(again);
            self.asm.load_acquire_exclusive(size, T4, T2);
            self.asm.shifted_x(Shifted::Eor, T4, T3, T4, Shift::Lsl, 0);
            self.asm.cbnz_x(T4, differs);
            self.asm.store_release_exclusive(size, T5, value, T2);
            self.asm.cbnz(T5, again);
            self.asm.bind(differs);
            self.asm.mov_x(T3, T4);
        }
        // The sign of `x | -x` tells whether `x`, the difference, is not 0.
        self.asm.shifted_x(Shifted::Sub, T4, ZR, T3, Shift::Lsl, 0);
        self.asm.shifted_x(Shifted::Orr, T3, T3, T4, Shift::Lsl, 0);
        self.asm.lsr_x(rd, T3, 63);
        self.asm
            .transfer(Transfer::Str, ZR, STATE, A32NativeState::PAIRED_LOAD_OFFSET);
        self.bind_service(resume);
    }

    fn end_reservation(&mut self) {
        self.use_store_table(A32NativeState::EXCLUSIVE_TABLE_OFFSET);
        self.asm.transfer(Transfer::Str, ZR, STATE, RESERVED_SIZE);
    }

    /// Selects the table for stores by the offset of its pointer. The state
    /// keeps the choice for the reload after a service call.
    fn use_store_table(&mut self, pointer: u32) {
        self.asm
            .transfer(Transfer::LdrX, WRITE_TABLE, STATE, pointer);
        self.asm.transfer(
            Transfer::StrX,
            WRITE_TABLE,
            STATE,
            A32NativeState::WRITE_TABLE_OFFSET,
        );
    }
}
