//! LDREX, STREX and CLREX, with and without the monitor of the memory.
//!
//! [`Deferrals`](super::super::exclusive::Deferrals) selects the LDREX and STREX
//! instructions that become a load and a compare-and-swap. The others always
//! take the slow path, because of [`EXCLUSIVE_BIT`] in their addresses.

use rax_smir::ir::Terminator;
use rax_smir::ir::ops::OpKind;
use rax_smir::ir::types::{Address, MemoryOrder, ShiftOp};

use super::super::emit::{
    EXPECTED, Emitter, ReservingEdge, SPECIAL, W32, W64, imm, shifted, special, src, x,
};
use super::super::exclusive::Reserved;
use super::super::helpers::EXCLUSIVE_BIT;
use super::memory::{base_offset, width};

const RESERVED: u32 = 1 << special::RESERVED;

impl Emitter<'_> {
    /// The address of `reserved` in a temporary, poisoned if it is not aligned.
    fn aligned_address(&mut self, reserved: Reserved) -> u8 {
        let address = self.temp();
        self.add_offset(address, reserved.n, i32::from(reserved.offset));
        self.require_alignment(address, reserved.size);
        address
    }

    /// Sets [`EXCLUSIVE_BIT`] in `address` if bit 0 of `tag`, whose other bits
    /// are zero, is set.
    fn tag_address(&mut self, address: u8, tag: u8) -> Address {
        let shift = EXCLUSIVE_BIT.trailing_zeros() as u8;
        self.or(address, address, shifted(tag, ShiftOp::Lsl, shift), W64);
        Address::Direct(x(address))
    }

    /// The address with which an access uses the monitor.
    fn exclusive_address(&mut self, reserved: Reserved) -> Address {
        let address = self.aligned_address(reserved);
        let tag = self.temp();
        self.constant(tag, 1);
        self.tag_address(address, tag)
    }

    pub(super) fn load_exclusive(&mut self, t: u8, reserved: Reserved) {
        self.define(t);
        if self.plan.deferrals.defers(self.loc) {
            self.load_expected(reserved);
            self.mov(t, src(EXPECTED));
            return;
        }
        let addr = self.exclusive_address(reserved);
        self.record_exit();
        self.op(OpKind::LoadExclusive {
            dst: x(t),
            addr,
            width: width(reserved.size),
            order: MemoryOrder::Relaxed,
        });
        self.or(SPECIAL, SPECIAL, imm(RESERVED), W32);
    }

    /// Loads [`EXPECTED`] and leaves the monitor clear. If it may hold another
    /// reservation, the tagged address makes the slow path clear it. A signed
    /// load is refused unless it reads plain memory, in which case the
    /// interpreter executes the LDREX.
    fn load_expected(&mut self, reserved: Reserved) {
        let address = self.aligned_address(reserved);
        let tag = self.temp();
        self.extract(tag, SPECIAL, special::RESERVED, 1, false);
        let addr = self.tag_address(address, tag);
        self.record_exit();
        self.load_op(EXPECTED, addr, reserved.size, true);
        if reserved.size < 4 {
            self.extract(EXPECTED, EXPECTED, 0, 8 * reserved.size, false);
        }
        self.and(SPECIAL, SPECIAL, imm(!RESERVED), W32);
    }

    pub(super) fn store_exclusive(&mut self, d: u8, t: u8, reserved: Reserved) {
        self.define(d);
        if self.plan.deferrals.completes(self.loc) {
            self.record_exit();
            let addr = base_offset(reserved.n, i32::from(reserved.offset));
            let stored = self.compare_and_swap(addr, t, reserved.size);
            self.xor(d, stored, imm(1), W32);
            return;
        }
        let addr = self.exclusive_address(reserved);
        self.record_exit();
        self.op(OpKind::StoreExclusive {
            status: x(d),
            src: x(t),
            addr,
            width: width(reserved.size),
            order: MemoryOrder::Relaxed,
        });
        self.and(SPECIAL, SPECIAL, imm(!RESERVED), W32);
    }

    /// CLREX, which does nothing if there cannot be a reservation.
    pub(super) fn clear_exclusive(&mut self) {
        let reserved = self.temp();
        self.extract(reserved, SPECIAL, special::RESERVED, 1, false);
        let clear = self.new_block();
        let next = self.new_block();
        self.end_uncounted(Terminator::CondBranch {
            cond: x(reserved),
            true_target: clear,
            false_target: next,
        });
        self.begin(clear);
        self.op(OpKind::ClearExclusive);
        self.and(SPECIAL, SPECIAL, imm(!RESERVED), W32);
        self.end_uncounted(Terminator::Branch { target: next });
        self.begin(next);
    }

    /// Replaces [`EXPECTED`] at `addr` with `R[new]`. The result is a register
    /// that is 1 if memory held it and 0 otherwise.
    fn compare_and_swap(&mut self, addr: Address, new: u8, size: u8) -> u8 {
        let old = self.temp();
        let success = self.temp();
        self.op(OpKind::Cas {
            dst: x(old),
            success: x(success),
            addr,
            expected: x(EXPECTED),
            new_val: x(new),
            width: width(size),
            order: MemoryOrder::Relaxed,
        });
        success
    }

    /// Makes the deferred reservation. With a tagged address the slow path of
    /// the compare-and-swap sets the monitor if memory still holds
    /// [`EXPECTED`], and stores nothing.
    pub(super) fn reserve(&mut self, reserved: Reserved) {
        let addr = self.exclusive_address(reserved);
        self.compare_and_swap(addr, EXPECTED, reserved.size);
        self.or(SPECIAL, SPECIAL, imm(RESERVED), W32);
        self.reset_temps();
    }

    /// Translates the blocks on the edges of the finished blocks that make a
    /// reservation.
    pub(super) fn finish_edges(&mut self) {
        while let Some(edge) = self.reserving_edges.pop() {
            let ReservingEdge {
                block,
                from,
                to,
                reserved,
            } = edge;
            self.next_instruction(from);
            self.begin(block);
            self.enter_block();
            self.reset_temps();
            self.reserve(reserved);
            let target = self.direct_edge(to);
            self.end(Terminator::Branch { target });
        }
    }
}
