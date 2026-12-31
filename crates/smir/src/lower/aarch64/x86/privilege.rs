//! Changes of the privilege level within native code: SYSCALL, SYSRET and IRETQ
//! of 64-bit code.
//!
//! The runtime prepares both levels in [`X86A64ExtState::levels`] whenever it
//! runs, and `level_changes` tells which of the instructions can complete here.
//! An instruction that needs anything else, for example because of the trap flag,
//! a target that is not canonical or a descriptor that has changed, goes to the
//! runtime before it has had an effect.
//!
//! Behind the change, the region at the target takes over. The runtime learns
//! about the new level from `X86A64ExtState::entered` when native code calls it
//! or returns to it.

use crate::abi::aarch64::Aarch64GuestRegs;
use crate::abi::aarch64::x86_guest::{X86A64ExtState, X86A64InterruptReturn, X86A64Level};

use super::asm::{Label, Logic, Shift};
use super::entry::extension;
use super::system::{FLAGS_SHADOW, RSP, rflags};
use super::{
    READ_TLB, RegionEmitter, ResolvedTsoStrategy, S0, S1, S2, STATE, TEMPS, WRITE_TLB,
    X86_CALLOUT_IRET, X86_CALLOUT_SYSCALL, X86_CALLOUT_SYSRET,
};

const RCX: u8 = 1;
const R11: u8 = 11;

/// Number of bytes of SYSCALL.
const SYSCALL_LENGTH: u64 = 2;
/// Number of bytes that IRETQ pops: RIP, CS, RFLAGS, RSP and SS.
const INTERRUPT_FRAME: u32 = 40;
/// Bits of a canonical address that are not copies of the highest one.
const CANONICAL_BITS: u32 = 48;

/// Flags that change more than the instructions behind the return: single steps,
/// the rights of the level, and what POPF at the new level leaves to the runtime.
const UNUSUAL_FLAGS: u64 =
    rflags::TF | rflags::IOPL | rflags::NT | rflags::AC | rflags::VIF | rflags::VIP;
/// Flags of the handler that change what IRETQ does or accesses.
const UNUSUAL_HANDLER_FLAGS: u64 = rflags::NT | rflags::AC;

impl RegionEmitter<'_> {
    /// Emit the instruction at `guest_pc` that `name` describes, one of
    /// `X86_CALLOUT_SYSCALL`, `X86_CALLOUT_SYSRET` and `X86_CALLOUT_IRET`, and
    /// continue at its target. The state is canonical.
    pub(super) fn emit_level_change(&mut self, name: u64, guest_pc: u64) {
        let refused = self.cold_callout(None);
        match name {
            X86_CALLOUT_SYSCALL => {
                self.emit_syscall(guest_pc.wrapping_add(SYSCALL_LENGTH), refused);
            }
            X86_CALLOUT_SYSRET => self.emit_sysret(refused),
            _ => {
                debug_assert_eq!(name, X86_CALLOUT_IRET);
                self.emit_interrupt_return(refused);
            }
        }
        self.state.retired += 1;
        self.settle_for_transfer();
        // The target is in `S0`.
        self.emit_transfer(Aarch64GuestRegs::EXIT_REASON_FRONTIER);
    }

    /// SYSCALL in front of `next_pc` (Intel SDM Vol. 2B). Leaves the target in
    /// `S0`, like the other two instructions.
    fn emit_syscall(&mut self, next_pc: u64, refused: Label) {
        let [flags, ..] = TEMPS;
        self.require_level_change(X86A64ExtState::CHANGE_SYSCALL, refused);
        // The handler can keep AC, which selects other translation tables.
        self.asm.ldr(3, S0, STATE, FLAGS_SHADOW);
        self.refuse_flags(S0, rflags::AC, refused);

        self.emit_flags_image(R11);
        self.asm.movi(RCX, next_pc);
        let kept = extension(X86A64ExtState::SYSCALL_FLAGS_OFFSET);
        self.asm.ldr(3, S0, STATE, kept);
        self.asm.and(true, flags, R11, S0);
        self.asm.str(3, flags, STATE, FLAGS_SHADOW);
        self.emit_flags_from_image(flags);

        self.emit_enter_level(X86A64ExtState::SUPERVISOR);
        self.emit_level_selectors(X86A64ExtState::SUPERVISOR);
        self.emit_entered(X86A64ExtState::ENTERED_BY_SYSCALL);
        let entry = extension(X86A64ExtState::SYSCALL_ENTRY_OFFSET);
        self.asm.ldr(3, S0, STATE, entry);
    }

    /// SYSRET to 64-bit code.
    fn emit_sysret(&mut self, refused: Label) {
        /// Flags that SYSRET takes from R11.
        const RETURNED_FLAGS: u64 = 0x3C_7FD7;
        let [flags, ..] = TEMPS;
        self.require_level_change(X86A64ExtState::CHANGE_SYSRET, refused);
        self.refuse_noncanonical(RCX, refused);
        self.refuse_flags(R11, UNUSUAL_FLAGS, refused);

        self.asm
            .logic_imm(true, Logic::And, flags, R11, RETURNED_FLAGS, S0);
        self.asm
            .logic_imm(true, Logic::Orr, flags, flags, rflags::ALWAYS_SET, S0);
        self.asm.str(3, flags, STATE, FLAGS_SHADOW);
        self.emit_flags_from_image(flags);

        self.emit_enter_level(X86A64ExtState::USER);
        self.emit_level_selectors(X86A64ExtState::USER);
        self.emit_entered(X86A64ExtState::ENTERED_BY_SYSRET);
        self.asm.mov(true, S0, RCX);
    }

    /// IRETQ of supervisor code to one of the levels and segments in
    /// [`X86A64ExtState::interrupt_returns`].
    fn emit_interrupt_return(&mut self, refused: Label) {
        let [record, pc, selectors, flags, stack] = TEMPS;
        self.require_level_change(X86A64ExtState::CHANGE_IRET, refused);
        self.asm.ldr(3, S0, STATE, FLAGS_SHADOW);
        self.refuse_flags(S0, UNUSUAL_HANDLER_FLAGS, refused);
        // IRET is a serializing instruction: the code behind it has to contain every
        // store that came before. The runtime asks for an exit when it learns of a
        // store to the code of a region.
        let unconfirmed = extension(X86A64ExtState::UNCONFIRMED_CODE_PTR_OFFSET);
        self.asm.ldr(3, S0, STATE, unconfirmed);
        self.asm.ldr(1, S0, S0, 0);
        self.asm.cbnz(true, S0, refused);
        self.refuse_request(refused);

        self.emit_entry(RSP, false, S2);
        self.asm.add(true, record, S2, RSP);
        self.emit_page_test(RSP, INTERRUPT_FRAME, refused);
        self.asm.ldp(pc, selectors, record, 0);
        self.order_loads();
        self.asm.ldp(flags, stack, record, 16);
        self.order_loads();
        self.asm.ldr(3, S0, record, 32);
        self.order_loads();
        self.asm.zext(selectors, selectors, 16);
        self.asm.bfi(true, selectors, S0, 16, 16);

        self.emit_find_return(record, selectors, refused);
        self.emit_check_descriptors(record, refused);
        self.refuse_flags(flags, UNUSUAL_FLAGS, refused);
        self.refuse_noncanonical(pc, refused);

        self.asm.mov(true, RSP, stack);
        // The reserved bits and VM remain.
        self.asm.ldr(3, S0, STATE, FLAGS_SHADOW);
        self.asm.movi(S1, rflags::WRITTEN_BY_IRET);
        self.asm
            .logic(true, Logic::And, true, S0, S0, S1, Shift::Lsl, 0);
        self.asm.and(true, S1, flags, S1);
        self.asm.orr(true, S0, S0, S1);
        self.asm
            .logic_imm(true, Logic::Orr, S0, S0, rflags::ALWAYS_SET, S1);
        self.asm.str(3, S0, STATE, FLAGS_SHADOW);
        self.emit_flags_from_image(flags);

        let entered = X86A64InterruptReturn::ENTERED_OFFSET;
        self.asm.ldr(3, S0, record, entered);
        self.asm
            .str(3, S0, STATE, extension(X86A64ExtState::ENTERED_OFFSET));
        let same_level = self.asm.label();
        self.asm.tbz_near(selectors, 0, same_level);
        self.emit_enter_level(X86A64ExtState::USER);
        self.asm.bind(same_level);
        self.emit_store_selectors(selectors);
        self.asm.mov(true, S0, pc);
    }

    /// Find the element of [`X86A64ExtState::interrupt_returns`] with the
    /// selectors of a return and leave its address in `record`.
    fn emit_find_return(&mut self, record: u8, selectors: u8, refused: Label) {
        const LAST: usize = X86A64ExtState::INTERRUPT_RETURNS - 1;
        let first = extension(X86A64ExtState::INTERRUPT_RETURNS_OFFSET);
        let found = self.asm.label();
        self.asm.add_imm(true, record, STATE, first as i64, S0);
        for index in 0..=LAST {
            if index != 0 {
                let size = X86A64InterruptReturn::SIZE as i64;
                self.asm.add_imm(true, record, record, size, S0);
            }
            self.asm.ldr(3, S0, record, 0);
            self.asm.eor(true, S0, S0, selectors);
            if index == LAST {
                self.asm.cbnz(true, S0, refused);
            } else {
                self.asm.cbz(true, S0, found);
            }
        }
        self.asm.bind(found);
    }

    /// Repeat the reads of the descriptors for CS and SS, whose values are in
    /// `record`. They have been marked as accessed before.
    fn emit_check_descriptors(&mut self, record: u8, refused: Label) {
        const SIZE: u32 = 8;
        let host = S2;
        self.asm
            .ldr(3, S0, record, X86A64InterruptReturn::CODE_ADDRESS_OFFSET);
        self.emit_entry(S0, false, host);
        self.asm.add(true, host, host, S0);
        self.emit_page_test(S0, SIZE, refused);
        self.asm.ldr(3, S0, host, 0);
        self.order_loads();
        self.refuse_difference(
            S0,
            record,
            X86A64InterruptReturn::CODE_DESCRIPTOR_OFFSET,
            refused,
        );
        let distance = X86A64InterruptReturn::STACK_DISTANCE_OFFSET;
        self.asm.ldr(3, S1, record, distance);
        self.asm.ldr_index(3, false, S0, host, (S1, 0));
        self.order_loads();
        self.refuse_difference(
            S0,
            record,
            X86A64InterruptReturn::STACK_DESCRIPTOR_OFFSET,
            refused,
        );
    }

    /// Branch to `refused` unless `value` is in the field of `record` at
    /// `offset`. Writes `S1`.
    fn refuse_difference(&mut self, value: u8, record: u8, offset: usize, refused: Label) {
        self.asm.ldr(3, S1, record, offset);
        self.asm.eor(true, S1, S1, value);
        self.asm.cbnz(true, S1, refused);
    }

    /// Branch to `refused` unless native code can execute the instruction with
    /// the bit `change`.
    fn require_level_change(&mut self, change: u64, refused: Label) {
        let changes = extension(X86A64ExtState::LEVEL_CHANGES_OFFSET);
        self.asm.ldr(3, S0, STATE, changes);
        self.asm.logic_imm(true, Logic::And, S0, S0, change, S1);
        self.asm.cbz(true, S0, refused);
    }

    /// Branch to `refused` if the RFLAGS image in `flags` has one of `bits`.
    /// Writes `S1`.
    fn refuse_flags(&mut self, flags: u8, bits: u64, refused: Label) {
        self.asm.logic_imm(true, Logic::And, S1, flags, bits, S1);
        self.asm.cbnz(true, S1, refused);
    }

    /// Branch to `refused` if the address in `pc` is not canonical. Writes `S1`.
    fn refuse_noncanonical(&mut self, pc: u8, refused: Label) {
        self.asm.sbfx(true, S1, pc, 0, CANONICAL_BITS);
        self.asm.eor(true, S1, S1, pc);
        self.asm.cbnz(true, S1, refused);
    }

    /// Order a load of the guest before its later accesses if the host does not
    /// do that by itself.
    fn order_loads(&mut self) {
        match self.options.tso {
            ResolvedTsoStrategy::Relaxed | ResolvedTsoStrategy::HardwareAppleTso => {}
            ResolvedTsoStrategy::SoftwareLrcpc | ResolvedTsoStrategy::SoftwareDmb => {
                self.asm.dmb_ishld();
            }
        }
    }

    /// Make a level of [`X86A64ExtState::levels`] the current one. RFLAGS.AC is
    /// clear. Writes the scratch registers.
    fn emit_enter_level(&mut self, level: usize) {
        const FIRST: i32 = X86A64ExtState::JUMP_TABLE_OFFSET;
        /// Distance of a field of the extension state from the first one of the
        /// current level.
        const fn at(offset: i32) -> usize {
            (offset - FIRST) as usize
        }
        let base = S2;
        let record = at(X86A64ExtState::LEVELS_OFFSET) + level * X86A64Level::SIZE;
        let asm = &mut self.asm;
        asm.add_imm(true, base, STATE, extension(FIRST) as i64, S0);

        asm.ldp(S0, S1, base, record + X86A64Level::JUMP_TABLE_OFFSET);
        asm.str(3, S0, base, 0);
        asm.str(3, S1, base, at(X86A64ExtState::RETURN_TABLE_OFFSET));

        let tables = record + X86A64Level::TLBS_BY_AC_OFFSET;
        let current = at(X86A64ExtState::TLBS_BY_AC_OFFSET);
        asm.ldp(READ_TLB, WRITE_TLB, base, tables);
        asm.ldp(S0, S1, base, tables + 16);
        asm.stp(READ_TLB, WRITE_TLB, base, current);
        asm.stp(S0, S1, base, current + 16);

        asm.ldp(S0, S1, base, record + X86A64Level::RIGHTS_OFFSET);
        asm.str(3, S0, base, at(X86A64ExtState::RIGHTS_OFFSET));
        asm.str(3, S1, base, at(X86A64ExtState::LEVEL_CHANGES_OFFSET));

        // Helpers read it.
        let privilege = if level == X86A64ExtState::USER { 3 } else { 0 };
        asm.movi(S0, privilege);
        asm.str(3, S0, STATE, extension(X86A64ExtState::CPL_OFFSET));
        self.emit_store_tables();
    }

    /// Tell the runtime which change was the last one.
    fn emit_entered(&mut self, change: u64) {
        self.asm.movi(S0, change);
        self.asm
            .str(3, S0, STATE, extension(X86A64ExtState::ENTERED_OFFSET));
    }

    /// Select the segments that SYSCALL or SYSRET loads for a level.
    fn emit_level_selectors(&mut self, level: usize) {
        let record = extension(X86A64ExtState::LEVELS_OFFSET) + level * X86A64Level::SIZE;
        self.asm
            .ldr(3, S0, STATE, record + X86A64Level::SELECTORS_OFFSET);
        self.emit_store_selectors(S0);
    }

    /// Store the selectors for CS in bits 15:0 and for SS in bits 31:16 of
    /// `selectors`. Writes `S1`.
    fn emit_store_selectors(&mut self, selectors: u8) {
        const SELECTOR_SIZE: u32 = 1;
        let first = extension(X86A64ExtState::SELECTORS_OFFSET);
        let (code, stack) = (first + 2, first + 4);
        self.asm.str(SELECTOR_SIZE, selectors, STATE, code);
        self.asm.lsr_imm(true, S1, selectors, 16);
        self.asm.str(SELECTOR_SIZE, S1, STATE, stack);
    }
}
