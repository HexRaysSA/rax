//! Changes of the mode and of the address translation.
//!
//! The code of a region has the operands of the instruction. All regions share
//! the code that makes the change with a [link](crate::abi::aarch32::links). If
//! there is none, or if native code or the interpreter has a reservation, the
//! shared code has changed nothing and calls the runtime for the site.
//!
//! The guest registers and NZCV are in their host registers all the time. The
//! host registers of windows are free, because no window is open here.

use super::super::ModeCode;
use super::super::emit::Label;
use super::asm::{LogicalImmediate, Multiply, Pair, Transfer, add_immediate};
use super::jumps::{jump_far, jump_near};
use super::system::{read_status, write_flags};
use super::{
    AddImmediate, Assembler, Emitter, JUMP_TABLE, READ_TABLE, Reg, STATE, Shift, Shifted, T0, T1,
    T2, T3, T4, T5, WRITE_TABLE, ZR,
};
use crate::abi::aarch32::links::{
    A32_CHANGED_EVENT, A32_CHANGED_MODE, A32_CHANGED_TRANSLATION, A32_LINK_FACTOR, A32_LINK_SETS,
    A32_LINK_SHIFT, A32_LINKED_STATUS, A32_NATIVE_STATUS, A32Bank, A32Change, A32StateLink,
};
use crate::abi::aarch32::region::{
    A32_IT_MASK_STATUS, A32_IT_STATUS, A32_SITE_FIND, A32NativeState,
};
use crate::lower::cross::arm::aarch32::region::STATUS_I;

/// The status that a return gives the CPU, or the address of a CP15 register.
const OPERAND: Reg = 28;
/// The address of the link. It is that of the state if a return keeps the state
/// that links lead from, and zero if there is no link.
const LINK: Reg = 29;
/// The registers of Supervisor mode.
const SUPERVISOR_BANK: u32 = bank(3);
/// The bits of a mode that select its bank.
const BANK_BITS: u32 = 0xf;
/// The offset of the handler of supervisor calls from the vector base.
const SUPERVISOR_VECTOR: u32 = 8;

const fn bank(number: u32) -> u32 {
    A32NativeState::BANKS_OFFSET + number * size_of::<A32Bank>() as u32
}

impl Emitter {
    /// SVC in User mode, which returns to the target `link`.
    pub(super) fn supervisor_call(&mut self, link: u64, site: u32) {
        self.asm.constant_x(T1, link);
        self.asm.constant(T2, site);
        self.jump_to_shared(A32NativeState::SUPERVISOR_CALL_OFFSET);
    }

    /// Returns from an exception to the value in [`T1`].
    pub(super) fn exception_return(&mut self) {
        self.asm.constant(T2, self.site);
        self.jump_to_shared(A32NativeState::EXCEPTION_RETURN_OFFSET);
    }

    /// Looks for the link of an exception return, which
    /// [`finish_return`](Self::finish_return) then makes, and jumps to `refused`
    /// without one. Keeps [`T1`] and [`T2`].
    pub(super) fn prepare_return(&mut self, refused: Label) {
        self.call_shared(A32NativeState::PREPARE_RETURN_OFFSET);
        self.asm.cbz_x(LINK, refused);
    }

    /// Returns from an exception to the value in [`T1`]. The registers from
    /// [`prepare_return`](Self::prepare_return) are unchanged.
    pub(super) fn finish_return(&mut self) {
        self.jump_to_shared(A32NativeState::FINISH_RETURN_OFFSET);
    }

    /// Writes the bits of `rt` in `mask` to the register at `offset` in the
    /// CPU, which selects translations. `next` is the target to go on at.
    pub(super) fn select_translation(
        &mut self,
        rt: Reg,
        change: A32Change,
        (offset, mask): (u32, u32),
        next: u64,
        site: u32,
    ) {
        let done = self.asm.new_label();
        self.masked(T0, rt, mask);
        self.asm
            .transfer(Transfer::LdrX, OPERAND, STATE, A32NativeState::CPU_OFFSET);
        for part in [offset & 0xfff, offset & !0xfff] {
            let field = add_immediate(part).expect("the CPU has less than 16 MiB");
            self.asm
                .add_immediate_x(AddImmediate::Add, OPERAND, OPERAND, field);
        }
        let load = if change == A32Change::TranslationTable {
            Transfer::LdrX
        } else {
            Transfer::Ldr
        };
        self.asm.transfer(load, T3, OPERAND, 0);
        self.asm.shifted_x(Shifted::Eor, T3, T3, T0, Shift::Lsl, 0);
        self.asm.cbz_x(T3, done);
        self.asm.constant_x(T1, next);
        self.asm.constant(T2, site);
        self.call_shared(A32NativeState::SELECT_TRANSLATION_OFFSET + 8 * (change as u32 - 1));
        self.asm.bind(done);
        self.standard_fp = false;
        self.lose_copies();
    }

    /// `rd` becomes the bits of `rn` in `mask`.
    pub(super) fn masked(&mut self, rd: Reg, rn: Reg, mask: u32) {
        if mask == u32::MAX {
            self.asm.mov(rd, rn);
        } else {
            self.asm.constant(T3, mask);
            self.asm.rrr(Shifted::And, rd, rn, T3);
        }
    }

    fn jump_to_shared(&mut self, entry: u32) {
        self.asm.transfer(Transfer::LdrX, T0, STATE, entry);
        self.asm.br(T0);
        self.falls_through = false;
    }

    fn call_shared(&mut self, entry: u32) {
        self.asm.transfer(Transfer::LdrX, T3, STATE, entry);
        self.asm.blr(T3);
    }
}

/// Emits the shared code. `service` is the label of the service call, which
/// takes the site in [`T2`].
pub(super) fn compile_modes(asm: &mut Assembler, service: Label) -> ModeCode {
    let miss = asm.new_label();

    let supervisor_call = asm.position();
    emit_supervisor_call(asm, service, miss);

    let exception_return = asm.position();
    find_return(asm, service);
    make_return(asm, miss);

    let prepare_return = asm.position();
    let refused = asm.new_label();
    find_return(asm, refused);
    asm.ret();
    asm.bind(refused);
    asm.mov_x(LINK, ZR);
    asm.ret();

    let finish_return = asm.position();
    make_return(asm, miss);

    let select_translation = [
        A32Change::DomainAccess,
        A32Change::TranslationTable,
        A32Change::ContextId,
    ]
    .map(|change| {
        let start = asm.position();
        emit_selection(asm, change, service, miss);
        start
    });

    asm.bind(miss);
    let unknown = asm.new_label();
    jump_far(asm, unknown);
    asm.bind(unknown);
    asm.constant(T2, A32_SITE_FIND);
    asm.b(service);

    ModeCode {
        supervisor_call,
        exception_return,
        prepare_return,
        finish_return,
        select_translation,
    }
}

/// The target of the return is in [`T1`].
fn emit_supervisor_call(asm: &mut Assembler, service: Label, miss: Label) {
    refuse_reservations(asm, service);
    asm.transfer(
        Transfer::Ldr,
        T0,
        STATE,
        A32NativeState::SUPERVISOR_STATUS_OFFSET,
    );
    find_link(asm, A32Change::Mode, service);

    // The site is not needed any more.
    read_status(asm, OPERAND, [T2, T3, T4]);
    asm.bfi(OPERAND, T1, 5, 1);
    asm.shifted_x(Shifted::Orr, OPERAND, OPERAND, T1, Shift::Lsr, 32);
    asm.transfer(
        Transfer::Str,
        OPERAND,
        STATE,
        A32NativeState::SAVED_STATUS_OFFSET,
    );
    asm.transfer(Transfer::Str, 13, STATE, bank(0));
    asm.transfer(Transfer::Str, 14, STATE, bank(0) + 4);
    asm.transfer(Transfer::Ldr, 13, STATE, SUPERVISOR_BANK);
    asm.logical_constant(LogicalImmediate::And, 14, T1, !1);

    // The mode and the byte order are those in the link.
    asm.transfer(Transfer::Ldr, T3, STATE, A32NativeState::STATUS_OFFSET);
    asm.constant(T4, A32_NATIVE_STATUS & !A32_LINKED_STATUS);
    asm.rrr(Shifted::And, T3, T3, T4);
    asm.rrr(Shifted::Orr, T3, T3, T0);
    asm.logical_constant(LogicalImmediate::Orr, T3, T3, STATUS_I);
    asm.transfer(Transfer::Str, T3, STATE, A32NativeState::STATUS_OFFSET);

    note_change(asm, A32_CHANGED_MODE);
    follow_link(asm);
    asm.transfer(Transfer::Ldr, T1, STATE, A32NativeState::VECTOR_BASE_OFFSET);
    asm.add_immediate(AddImmediate::Add, T1, T1, SUPERVISOR_VECTOR);
    jump_near(asm, miss);
}

/// Loads the status after an exception return into [`OPERAND`] and its link into
/// [`LINK`]. Keeps [`T1`] and [`T2`]. Goes to `refused` without a link, and if
/// the return unmasks an interrupt.
fn find_return(asm: &mut Assembler, refused: Label) {
    let found = asm.new_label();
    refuse_reservations(asm, refused);
    asm.transfer(
        Transfer::Ldr,
        OPERAND,
        STATE,
        A32NativeState::SAVED_STATUS_OFFSET,
    );
    asm.transfer(
        Transfer::Ldr,
        T3,
        STATE,
        A32NativeState::IMPLEMENTED_STATUS_OFFSET,
    );
    asm.rrr(Shifted::And, OPERAND, OPERAND, T3);
    asm.transfer(
        Transfer::Ldr,
        T3,
        STATE,
        A32NativeState::PENDING_INTERRUPTS_OFFSET,
    );
    asm.rrr(Shifted::Bic, T3, T3, OPERAND);
    asm.cbnz(T3, refused);

    asm.constant(T3, A32_LINKED_STATUS);
    asm.rrr(Shifted::And, T0, OPERAND, T3);
    asm.transfer(Transfer::Ldr, T4, STATE, A32NativeState::STATUS_OFFSET);
    asm.rrr(Shifted::And, T4, T4, T3);
    asm.rrr(Shifted::Eor, T4, T4, T0);
    asm.mov_x(LINK, STATE);
    asm.cbz(T4, found);
    find_link(asm, A32Change::Mode, refused);
    asm.bind(found);
}

/// Returns to the value in [`T1`] with the status in [`OPERAND`] and the link in
/// [`LINK`].
fn make_return(asm: &mut Assembler, miss: Label) {
    let same_mode = asm.new_label();
    asm.transfer(Transfer::Ldr, T3, STATE, A32NativeState::STATUS_OFFSET);
    asm.rrr(Shifted::Eor, T4, T3, OPERAND);
    asm.logical_constant(LogicalImmediate::And, T4, T4, BANK_BITS);
    asm.cbz(T4, same_mode);
    exchange_bank(asm, T3, false);
    exchange_bank(asm, OPERAND, true);
    asm.bind(same_mode);

    asm.constant(T3, A32_NATIVE_STATUS);
    asm.rrr(Shifted::And, T3, OPERAND, T3);
    asm.transfer(Transfer::Str, T3, STATE, A32NativeState::STATUS_OFFSET);
    write_flags(asm, OPERAND, [T3, T4], true, true);
    note_change(asm, A32_CHANGED_MODE | A32_CHANGED_EVENT);

    let same_tables = asm.new_label();
    asm.shifted_x(Shifted::Eor, T3, LINK, STATE, Shift::Lsl, 0);
    asm.cbz_x(T3, same_tables);
    follow_link(asm);
    asm.bind(same_tables);

    let thumb = asm.new_label();
    let aligned = asm.new_label();
    asm.tbnz(OPERAND, 5, thumb);
    asm.logical_constant(LogicalImmediate::And, T1, T1, !3);
    asm.b(aligned);
    asm.bind(thumb);
    asm.logical_constant(LogicalImmediate::Orr, T1, T1, 1);
    // The state of an IT block is part of the target. A state without a mask is
    // none, and neither is one for A32 code.
    asm.constant(T3, A32_IT_MASK_STATUS);
    asm.rrr(Shifted::And, T3, OPERAND, T3);
    asm.cbz(T3, aligned);
    asm.constant(T3, A32_IT_STATUS);
    asm.rrr(Shifted::And, T3, OPERAND, T3);
    asm.shifted_x(Shifted::Orr, T1, T1, T3, Shift::Lsl, 32);
    asm.bind(aligned);
    jump_near(asm, miss);
}

/// Copies SP, LR and the SPSR to the bank of the mode in `status`, or from there
/// if `is_new_mode`. Uses [`T4`] and [`T5`].
fn exchange_bank(asm: &mut Assembler, status: Reg, is_new_mode: bool) {
    const STATUS: u32 = bank(0) + A32Bank::STATUS_OFFSET;
    asm.logical_constant(LogicalImmediate::And, T4, status, BANK_BITS);
    let shift = size_of::<A32Bank>().ilog2() as u8;
    asm.shifted_x(Shifted::Add, T4, STATE, T4, Shift::Lsl, shift);
    let transfer = if is_new_mode {
        Transfer::Ldr
    } else {
        Transfer::Str
    };
    asm.transfer(transfer, 13, T4, bank(0));
    asm.transfer(transfer, 14, T4, bank(0) + 4);
    let banked = (T4, STATUS);
    let current = (STATE, A32NativeState::SAVED_STATUS_OFFSET);
    let (from, to) = if is_new_mode {
        (banked, current)
    } else {
        (current, banked)
    };
    asm.transfer(Transfer::Ldr, T5, from.0, from.1);
    asm.transfer(Transfer::Str, T5, to.0, to.1);
}

/// Writes the value in [`T0`] to the register at the host address in
/// [`OPERAND`]. The target to go on at is in [`T1`].
fn emit_selection(asm: &mut Assembler, change: A32Change, service: Label, miss: Label) {
    refuse_reservations(asm, service);
    find_link(asm, change, service);
    let store = if change == A32Change::TranslationTable {
        Transfer::StrX
    } else {
        Transfer::Str
    };
    asm.transfer(store, T0, OPERAND, 0);
    note_change(asm, A32_CHANGED_TRANSLATION);
    follow_link(asm);
    jump_near(asm, miss);
}

/// Goes to `refused` if native code or the interpreter has a reservation. The
/// tables of a link are those without one, and an exception ends it.
fn refuse_reservations(asm: &mut Assembler, refused: Label) {
    let reserved_size = A32NativeState::RESERVATION_OFFSET + 4;
    asm.transfer(Transfer::Ldr, T3, STATE, reserved_size);
    asm.transfer(
        Transfer::Ldr,
        T4,
        STATE,
        A32NativeState::MONITOR_OPEN_OFFSET,
    );
    asm.rrr(Shifted::Orr, T3, T3, T4);
    asm.cbnz(T3, refused);
}

/// Loads the address of the link for `change` to the value in [`T0`] into
/// [`LINK`], or goes to `refused`. Keeps [`T0`] to [`T2`].
fn find_link(asm: &mut Assembler, change: A32Change, refused: Label) {
    asm.transfer(Transfer::Ldr, T3, STATE, A32NativeState::LINK_ORIGIN_OFFSET);
    asm.add_immediate(AddImmediate::Add, T3, T3, change as u32);
    asm.shifted(Shifted::Add, T4, T0, T3, Shift::Lsl, A32_LINK_SHIFT as u8);
    asm.constant(T5, A32_LINK_FACTOR);
    asm.multiply(Multiply::Madd, T4, T4, T5, ZR);
    let index_bits = A32_LINK_SETS.ilog2();
    asm.ubfx(T4, T4, u32::BITS - index_bits, index_bits);
    asm.transfer(Transfer::LdrX, LINK, STATE, A32NativeState::LINKS_OFFSET);
    let shift = size_of::<[A32StateLink; 2]>().ilog2() as u8;
    asm.shifted_x(Shifted::Add, LINK, LINK, T4, Shift::Lsl, shift);

    let found = asm.new_label();
    asm.shifted_x(Shifted::Orr, T5, T0, T3, Shift::Lsl, 32);
    asm.transfer(Transfer::LdrX, T4, LINK, 0);
    asm.shifted_x(Shifted::Eor, T4, T4, T5, Shift::Lsl, 0);
    asm.cbz_x(T4, found);
    let next = AddImmediate::Add;
    asm.add_immediate_x(next, LINK, LINK, size_of::<A32StateLink>() as u32);
    asm.transfer(Transfer::LdrX, T4, LINK, 0);
    asm.shifted_x(Shifted::Eor, T4, T4, T5, Shift::Lsl, 0);
    asm.cbnz_x(T4, refused);
    asm.bind(found);
}

/// Makes the tables in [`LINK`] those of native code. Keeps [`T0`] to [`T2`].
fn follow_link(asm: &mut Assembler) {
    asm.pair(
        Pair::LdpX,
        READ_TABLE,
        WRITE_TABLE,
        LINK,
        A32StateLink::READ_TABLE_OFFSET as i32,
    );
    asm.pair(
        Pair::LdpX,
        JUMP_TABLE,
        T3,
        LINK,
        A32StateLink::JUMP_TABLE_OFFSET as i32,
    );
    // The state has them for the reload after a service call.
    asm.pair(
        Pair::StpX,
        READ_TABLE,
        WRITE_TABLE,
        STATE,
        A32NativeState::READ_TABLE_OFFSET as i32,
    );
    asm.transfer(
        Transfer::StrX,
        JUMP_TABLE,
        STATE,
        A32NativeState::JUMP_TABLE_OFFSET,
    );
    asm.transfer(
        Transfer::StrX,
        T3,
        STATE,
        A32NativeState::EXCLUSIVE_TABLE_OFFSET,
    );
    asm.pair(
        Pair::LdpX,
        T3,
        T4,
        LINK,
        A32StateLink::USER_TABLES_OFFSET as i32,
    );
    asm.pair(
        Pair::StpX,
        T3,
        T4,
        STATE,
        A32NativeState::USER_TABLES_OFFSET as i32,
    );
    asm.transfer(Transfer::Ldr, T3, LINK, A32StateLink::ORIGIN_OFFSET);
    asm.transfer(Transfer::Str, T3, STATE, A32NativeState::LINK_ORIGIN_OFFSET);
}

/// Adds `changes` to those that the runtime has to see.
fn note_change(asm: &mut Assembler, changes: u32) {
    asm.transfer(Transfer::Ldr, T3, STATE, A32NativeState::CHANGES_OFFSET);
    asm.logical_constant(LogicalImmediate::Orr, T3, T3, changes);
    asm.transfer(Transfer::Str, T3, STATE, A32NativeState::CHANGES_OFFSET);
}
