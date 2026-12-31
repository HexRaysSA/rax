//! The budget of guest instructions and requests of others to leave native code.
//!
//! A region has to end in front of a pass that could exceed the budget, and soon
//! after somebody asks for it. To look at both on each edge that can close a loop
//! takes seven instructions and two loads. [`REMAINING`] is therefore what is left
//! of a limit, `Aarch64GuestRegs::retirement_limit`, and not of the budget. The
//! limit is at most [`Aarch64GuestRegs::X86_SLICE`] instructions ahead and never
//! above the budget.
//!
//! A region also takes the longest path between two edges out of [`REMAINING`]
//! where it begins, and gives it back where it ends. [`REMAINING`] is then negative
//! if the limit does not cover another pass, so that an edge tests one bit. Other
//! regions and the runtime expect it without that.
//!
//! An edge that finds a negative number calls a routine at the end of the region.
//! It looks for a request and raises the limit. The region ends if there is a
//! request, or if the budget does not cover its longest pass. A limit below the
//! count makes the next edge call the routine, which the runtime uses for requests
//! that it makes itself.
//!
//! None of this changes a flag of the guest.

use crate::abi::aarch64::Aarch64GuestRegs;
use crate::ir::types::BlockId;
use crate::lower::LowerError;

use super::super::page_loops::COUNT;
use super::asm::{Label, Logic, SP, Shift};
use super::state::{ALL, CF};
use super::{ColdKind, REMAINING, RegionEmitter, S0, S1, S2, STATE, frame};

const BUDGET: usize = Aarch64GuestRegs::RETIREMENT_BUDGET_OFFSET as usize;
const LIMIT: usize = Aarch64GuestRegs::RETIREMENT_LIMIT_OFFSET as usize;
const REQUEST: usize = Aarch64GuestRegs::EXIT_REQUEST_PTR_OFFSET as usize;
/// State offset of the count that the runtime sees.
const COUNT_SLOT: usize = Aarch64GuestRegs::X0_OFFSET as usize + 8 * REMAINING as usize;

/// Reach of TBZ, less a margin for the instructions between the branch and the
/// position that its caller knows.
const NEAR: usize = 32_000;

impl RegionEmitter<'_> {
    /// Leave the region in front of `guest_pc` if another iteration could
    /// exceed the budget or if the vCPU has been asked to stop.
    pub(super) fn emit_safepoint(&mut self, guest_pc: u64) {
        self.flush_retired();
        self.set_reserve(false);
        self.asm.lsr_imm(true, S0, REMAINING, 63);
        let resume = self.asm.label();
        let exhausted = self.cold_stub(ColdKind::Exhausted { guest_pc, resume });
        self.asm.cbnz(true, S0, exhausted);
        self.asm.bind(resume);
    }

    /// Begin the region at `entry`, where another one or the trampoline enters, with
    /// a [`Self::emit_safepoint`] that uses a branch in front of it.
    pub(super) fn emit_entry_safepoint(&mut self, entry: Label, guest_pc: u64) {
        let resume = self.asm.label();
        let exhausted = self.cold_stub(ColdKind::Exhausted { guest_pc, resume });
        let far = self.asm.label();
        self.asm.bind(far);
        self.asm.b(exhausted);
        self.asm.bind(entry);
        self.emit_take_pass();
        self.asm.tbnz_near(REMAINING, 63, far);
        self.asm.bind(resume);
    }

    /// Take the longest pass out of [`REMAINING`] at the begin of the region or
    /// behind a callee.
    pub(super) fn emit_take_pass(&mut self) {
        let pass = i64::from(self.slice);
        self.asm.add_imm(true, REMAINING, REMAINING, -pass, S2);
    }

    /// Reverse of [`Self::emit_take_pass`], for other regions and the exit.
    pub(super) fn emit_give_pass(&mut self) {
        let pass = i64::from(self.slice);
        self.asm.add_imm(true, REMAINING, REMAINING, pass, S0);
    }

    /// Reach the state in which other regions and the exit of this one expect the
    /// guest: the canonical one, and as [`Self::emit_give_pass`] leaves it.
    pub(super) fn settle_for_transfer(&mut self) {
        self.settle_flags(ALL);
        self.set_reserve(false);
        let change = i64::from(self.slice) - i64::from(self.state.retired);
        self.asm.add_imm(true, REMAINING, REMAINING, change, S2);
        self.state.retired = 0;
    }

    /// Where the next iteration of the loop at `target` begins if it is so close
    /// that one instruction can test a bit and branch there. The caller has to emit
    /// this branch.
    pub(super) fn near_head(&mut self, target: BlockId) -> Option<Label> {
        if self.options.exits.contains_key(&target) {
            return None;
        }
        let head = self.head(target);
        let place = self.asm.offset_of(head)?;
        if self.asm.position().abs_diff(place) >= NEAR {
            return None;
        }
        if self.is_vector_loop(target) {
            // It begins behind the head.
            return self.vector_loop_start(target);
        }
        Some(head)
    }

    /// [`Self::emit_safepoint`] and a jump to `target`, whose [`Self::near_head`] is
    /// `head`, outside page loops.
    pub(super) fn emit_closing_edge(
        &mut self,
        target: BlockId,
        head: Label,
    ) -> Result<(), LowerError> {
        let exhausted = ColdKind::Exhausted {
            guest_pc: self.block_pc(target)?,
            resume: head,
        };
        self.flush_retired();
        self.emit_edge_unless(REMAINING, exhausted, target, head);
        Ok(())
    }

    /// Jump to `head` for `target`, or to the cold code `other` if bit 63 of
    /// `register` is set. Cold code can need all flags, the head of a loop only those
    /// that live there.
    pub(super) fn emit_edge_unless(
        &mut self,
        register: u8,
        other: ColdKind,
        target: BlockId,
        head: Label,
    ) {
        // PSTATE.C has one form for both. What the other flags follow from stays.
        if self.live_at(target) & CF != 0 {
            self.want_carry(false);
        }
        let other = self.cold_stub(other);
        self.settle_for(target);
        self.asm.tbz_near(register, 63, head);
        self.asm.b(other);
    }

    /// Branch to `other` if somebody has asked the vCPU to stop. For instructions
    /// that must not wait for the limit.
    pub(super) fn refuse_request(&mut self, other: Label) {
        self.asm.ldr(3, S0, STATE, REQUEST);
        self.asm.ldr(2, S0, S0, 0);
        self.asm.cbnz(true, S0, other);
    }

    /// Raise the limit and go on at `resume`, or leave in front of `guest_pc`.
    pub(super) fn emit_exhausted(&mut self, guest_pc: u64, resume: Label) {
        let refill = self.thunks.refill(&mut self.asm);
        self.asm.bl(refill);
        self.asm.cbz(true, S0, resume);
        self.emit_exit(guest_pc, Aarch64GuestRegs::EXIT_REASON_BUDGET);
    }

    /// Return zero in `S0` if the region can go on, with a higher limit. The count
    /// at which the slow copy of a page loop ends is relative to it.
    pub(super) fn emit_refill_thunk(&mut self) {
        let end = self.asm.label();
        let asm = &mut self.asm;
        asm.ldr(3, S0, STATE, REQUEST);
        asm.ldr(2, S0, S0, 0);
        asm.cbnz(true, S0, end);

        asm.str(3, S2, SP, frame::THUNK_LINK);
        asm.ldr(3, S0, STATE, LIMIT);
        asm.ldr(3, S1, STATE, BUDGET);
        asm.sub(true, S1, S1, S0);
        asm.add(true, S1, S1, REMAINING);
        // S1 is what the budget has left behind a pass. S1 = min(S1, X86_SLICE)
        let slice = Aarch64GuestRegs::X86_SLICE;
        let mut encoded = asm.try_addsub_imm(true, true, false, S1, S1, slice);
        asm.logic(true, Logic::And, false, S1, S1, S1, Shift::Asr, 63);
        encoded &= asm.try_addsub_imm(true, false, false, S1, S1, slice);
        debug_assert!(encoded, "the constant fits an immediate");
        asm.sub(true, S2, S1, REMAINING);
        asm.mov(true, REMAINING, S1);
        asm.add(true, S0, S0, S2);
        asm.str(3, S0, STATE, LIMIT);
        if self.pages.is_some() {
            asm.ldr(3, S0, STATE, COUNT as usize);
            asm.add(true, S0, S0, S2);
            asm.str(3, S0, STATE, COUNT as usize);
        }
        asm.lsr_imm(true, S0, REMAINING, 63);
        asm.ldr(3, S2, SP, frame::THUNK_LINK);
        asm.bind(end);
        asm.ret();
    }

    /// Exchange the count of retired instructions that the runtime uses and what
    /// is left of the limit in [`REMAINING`], where no pass is taken. Their sum is
    /// the limit.
    pub(super) fn emit_convert_count(&mut self, scratch: u8) {
        self.asm.ldr(3, scratch, STATE, LIMIT);
        self.asm.sub(true, REMAINING, scratch, REMAINING);
    }

    /// Write the count of retired instructions to `result`, plus `more`, where a
    /// pass is taken.
    pub(super) fn emit_retired_count(&mut self, result: u8, more: u32) {
        let more = i64::from(more) - i64::from(self.slice);
        self.asm.ldr(3, result, STATE, LIMIT);
        self.asm.sub(true, result, result, REMAINING);
        self.asm.add_imm(true, result, result, more, S2);
    }

    /// Store the count of retired instructions for a runtime function, where a pass
    /// is taken.
    pub(super) fn emit_store_count(&mut self, scratch: u8) {
        self.emit_retired_count(scratch, 0);
        self.asm.str(3, scratch, STATE, COUNT_SLOT);
    }
}
