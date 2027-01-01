//! Changes of the mode and of the address translation.
//!
//! The code of a region has the operands of the instruction. All regions share
//! the code that makes the change with a [link](crate::abi::aarch32::links). If
//! there is none, or if native code or the interpreter has a reservation, the
//! shared code has changed nothing and calls the runtime for the site.
//!
//! The shared code keeps R1 and R2, whose host registers are [`VALUE`] and
//! [`LINK`], in their fields of the state.

use super::super::emit::Label;
use super::super::{ModeCode, STATUS_I};
use super::asm::{Arith, Assembler, Cond, R13, R14, RAX, RCX, RDI, RDX, RSI, RSP, Reg, Rm, mem};
use super::jumps::{jump_far, jump_near};
use super::system::{read_status, write_flags};
use super::{Emitter, STATE, ShiftOp, state};
use crate::abi::aarch32::links::{
    A32_CHANGED_EVENT, A32_CHANGED_MODE, A32_CHANGED_TRANSLATION, A32_LINK_FACTOR, A32_LINK_SETS,
    A32_LINK_SHIFT, A32_LINKED_STATUS, A32_NATIVE_STATUS, A32Bank, A32Change, A32StateLink,
};
use crate::abi::aarch32::region::{
    A32_IT_MASK_STATUS, A32_IT_STATUS, A32_SITE_FIND, A32NativeState,
};

/// The value that a link is for, or the status that a return gives the CPU.
const VALUE: Reg = RSI;
/// The address of the link. It is that of the state if a return keeps the state
/// that links lead from.
const LINK: Reg = RDI;
/// The guest registers whose host registers are [`VALUE`] and [`LINK`].
const BORROWED: [(u8, Reg); 2] = [(1, VALUE), (2, LINK)];
/// The low four bits of Supervisor mode.
const SUPERVISOR_BANK: u32 = 3;
/// The bits of a mode that select its bank.
const BANK_BITS: u32 = 0xf;
/// The offset of the handler of supervisor calls from the vector base.
const SUPERVISOR_VECTOR: u32 = 8;

const STATUS: Rm = state(A32NativeState::STATUS_OFFSET);
const SAVED_STATUS: Rm = state(A32NativeState::SAVED_STATUS_OFFSET);
/// The host address of the CP15 register that a write is for.
const FIELD: Rm = state(A32NativeState::SCRATCH_OFFSET);
/// The link of a return that has been prepared, or zero without one.
const RETURN_LINK: Rm = state(A32NativeState::SCRATCH_OFFSET);
/// The status that a prepared return gives the CPU.
const RETURN_STATUS: Rm = state(A32NativeState::SCRATCH_OFFSET + 8);

impl Emitter {
    /// SVC in User mode, which returns to the target `link`.
    pub(super) fn supervisor_call(&mut self, link: u64, site: u32) {
        self.load_target(link);
        self.asm.mov_imm(Rm::Reg(RDX), site);
        self.jump_to_shared(A32NativeState::SUPERVISOR_CALL_OFFSET);
    }

    /// Returns from an exception to the value in EAX.
    pub(super) fn exception_return(&mut self) {
        self.asm.mov_imm(Rm::Reg(RDX), self.site);
        self.jump_to_shared(A32NativeState::EXCEPTION_RETURN_OFFSET);
    }

    /// Looks for the link of an exception return, which
    /// [`finish_return`](Self::finish_return) then makes, and jumps to `refused`
    /// without one. Keeps RAX.
    pub(super) fn prepare_return(&mut self, refused: Label) {
        self.asm
            .call_indirect(state(A32NativeState::PREPARE_RETURN_OFFSET));
        self.asm.arith_imm_64(Arith::Cmp, RETURN_LINK, 0);
        self.asm.jcc(Cond::Equal, refused);
    }

    /// Returns from an exception to the value in EAX.
    pub(super) fn finish_return(&mut self) {
        self.jump_to_shared(A32NativeState::FINISH_RETURN_OFFSET);
    }

    /// Writes the bits of `rt` in `mask` to the register at `offset` in the
    /// CPU, which selects translations. `next` is the target to go on at.
    pub(super) fn select_translation(
        &mut self,
        rt: u8,
        change: A32Change,
        (offset, mask): (u32, u32),
        next: u64,
        site: u32,
    ) {
        let done = self.asm.new_label();
        debug_assert!(self.places.exchanges.is_empty());
        self.asm.mov(RCX, self.guest(rt));
        if mask != u32::MAX {
            self.asm.arith_imm(Arith::And, Rm::Reg(RCX), mask);
        }
        self.asm.mov_64(RAX, state(A32NativeState::CPU_OFFSET));
        self.asm
            .arith_imm_64(Arith::Add, Rm::Reg(RAX), offset as i32);
        if change == A32Change::TranslationTable {
            self.asm.cmp_mem_64(mem(RAX, 0), RCX);
        } else {
            self.asm.arith_store(Arith::Cmp, mem(RAX, 0), RCX);
        }
        self.asm.jcc(Cond::Equal, done);
        self.asm.store_64(FIELD, RAX);
        self.load_target(next);
        self.asm.mov_imm(Rm::Reg(RDX), site);
        let entry = A32NativeState::SELECT_TRANSLATION_OFFSET + 8 * (change as u32 - 1);
        self.asm.call_indirect(state(entry));
        self.asm.bind(done);
        self.lose_copies();
    }

    fn jump_to_shared(&mut self, entry: u32) {
        debug_assert!(self.places.exchanges.is_empty());
        self.asm.jmp_indirect(state(entry));
        self.falls_through = false;
    }
}

/// Emits the shared code. `service` is the label of the service call, which
/// takes the site in EDX.
pub(super) fn compile_modes(asm: &mut Assembler, service: Label) -> ModeCode {
    let miss = asm.new_label();
    let refused = asm.new_label();

    let supervisor_call = asm.position();
    emit_supervisor_call(asm, refused, miss);

    let exception_return = asm.position();
    borrow(asm);
    find_return(asm, refused);
    make_return(asm, miss);

    let prepare_return = asm.position();
    let without_link = asm.new_label();
    borrow(asm);
    find_return(asm, without_link);
    asm.store_64(RETURN_LINK, LINK);
    asm.store(RETURN_STATUS, VALUE);
    give_back(asm);
    asm.ret();
    asm.bind(without_link);
    asm.arith_imm_64(Arith::And, RETURN_LINK, 0);
    give_back(asm);
    asm.ret();

    let finish_return = asm.position();
    borrow(asm);
    asm.mov_64(LINK, RETURN_LINK);
    asm.mov(VALUE, RETURN_STATUS);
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

    // The service call takes the return address of its caller from the stack.
    let call_service = asm.new_label();
    asm.bind(refused);
    give_back(asm);
    asm.bind(call_service);
    asm.arith_imm_64(Arith::Sub, Rm::Reg(RSP), 8);
    asm.jmp(service);

    asm.bind(miss);
    let unknown = asm.new_label();
    jump_far(asm, unknown);
    asm.bind(unknown);
    asm.mov_imm(Rm::Reg(RDX), A32_SITE_FIND);
    asm.jmp(call_service);

    ModeCode {
        supervisor_call,
        exception_return,
        prepare_return,
        finish_return,
        select_translation,
    }
}

/// Stores the guest registers whose host registers the code uses.
fn borrow(asm: &mut Assembler) {
    for (register, host) in BORROWED {
        asm.store(r_field(register), host);
    }
}

/// Loads the guest registers that [`borrow`] has stored.
fn give_back(asm: &mut Assembler) {
    for (register, host) in BORROWED {
        asm.mov(host, r_field(register));
    }
}

fn r_field(register: u8) -> Rm {
    state(A32NativeState::R_OFFSET + 4 * u32::from(register))
}

/// A field of a bank, where `base` is the state plus the offset of the bank in
/// the array.
fn bank_field(base: Reg, offset: u32) -> Rm {
    mem(base, A32NativeState::BANKS_OFFSET + offset)
}

/// The target of the return is in RAX.
fn emit_supervisor_call(asm: &mut Assembler, refused: Label, miss: Label) {
    borrow(asm);
    refuse_reservations(asm, refused);
    asm.mov(VALUE, state(A32NativeState::SUPERVISOR_STATUS_OFFSET));
    find_link(asm, A32Change::Mode, refused);

    // The site is not needed any more.
    read_status(asm, RDX);
    asm.mov(RCX, Rm::Reg(RAX));
    asm.arith_imm(Arith::And, Rm::Reg(RCX), 1);
    asm.shift_imm(ShiftOp::Shl, Rm::Reg(RCX), 5);
    asm.arith(Arith::Or, RDX, Rm::Reg(RCX));
    asm.mov_64(RCX, Rm::Reg(RAX));
    asm.shift_imm_64(ShiftOp::Shr, Rm::Reg(RCX), 32);
    asm.arith(Arith::Or, RDX, Rm::Reg(RCX));
    asm.store(SAVED_STATUS, RDX);
    asm.store(bank_field(STATE, 0), R13);
    asm.store(bank_field(STATE, 4), R14);
    let supervisor = SUPERVISOR_BANK * size_of::<A32Bank>() as u32;
    asm.mov(R13, bank_field(STATE, supervisor));
    asm.mov(R14, Rm::Reg(RAX));
    asm.arith_imm(Arith::And, Rm::Reg(R14), !1);

    // The mode and the byte order are those in the link.
    asm.mov(RCX, STATUS);
    asm.arith_imm(
        Arith::And,
        Rm::Reg(RCX),
        A32_NATIVE_STATUS & !A32_LINKED_STATUS,
    );
    asm.arith(Arith::Or, RCX, Rm::Reg(VALUE));
    asm.arith_imm(Arith::Or, Rm::Reg(RCX), STATUS_I);
    asm.store(STATUS, RCX);

    note_change(asm, A32_CHANGED_MODE);
    follow_link(asm);
    asm.mov(RAX, state(A32NativeState::VECTOR_BASE_OFFSET));
    asm.arith_imm(Arith::Add, Rm::Reg(RAX), SUPERVISOR_VECTOR);
    give_back(asm);
    jump_near(asm, miss);
}

/// Loads the status after an exception return into [`VALUE`] and its link into
/// [`LINK`]. Keeps RAX and RDX. Goes to `refused` without a link, and if the
/// return unmasks an interrupt.
fn find_return(asm: &mut Assembler, refused: Label) {
    let found = asm.new_label();
    refuse_reservations(asm, refused);
    load_returned_status(asm);
    asm.mov(RCX, Rm::Reg(VALUE));
    asm.not(Rm::Reg(RCX));
    asm.test(state(A32NativeState::PENDING_INTERRUPTS_OFFSET), RCX);
    asm.jcc(Cond::NotEqual, refused);

    asm.mov_64(LINK, Rm::Reg(STATE));
    asm.mov(RCX, STATUS);
    asm.arith(Arith::Xor, RCX, Rm::Reg(VALUE));
    asm.test_imm(Rm::Reg(RCX), A32_LINKED_STATUS);
    asm.jcc(Cond::Equal, found);
    asm.arith_imm(Arith::And, Rm::Reg(VALUE), A32_LINKED_STATUS);
    find_link(asm, A32Change::Mode, refused);
    load_returned_status(asm);
    asm.bind(found);
}

/// Loads the SPSR as it becomes the CPSR into [`VALUE`].
fn load_returned_status(asm: &mut Assembler) {
    asm.mov(VALUE, SAVED_STATUS);
    asm.arith(
        Arith::And,
        VALUE,
        state(A32NativeState::IMPLEMENTED_STATUS_OFFSET),
    );
}

/// Returns to the value in EAX with the status in [`VALUE`] and the link in
/// [`LINK`].
fn make_return(asm: &mut Assembler, miss: Label) {
    let same_mode = asm.new_label();
    asm.mov(RCX, STATUS);
    asm.mov(RDX, Rm::Reg(RCX));
    asm.arith(Arith::Xor, RDX, Rm::Reg(VALUE));
    asm.test_imm(Rm::Reg(RDX), BANK_BITS);
    asm.jcc(Cond::Equal, same_mode);
    select_bank(asm);
    asm.store(bank_field(RCX, 0), R13);
    asm.store(bank_field(RCX, 4), R14);
    asm.mov(RDX, SAVED_STATUS);
    asm.store(bank_field(RCX, A32Bank::STATUS_OFFSET), RDX);
    asm.mov(RCX, Rm::Reg(VALUE));
    select_bank(asm);
    asm.mov(R13, bank_field(RCX, 0));
    asm.mov(R14, bank_field(RCX, 4));
    asm.mov(RDX, bank_field(RCX, A32Bank::STATUS_OFFSET));
    asm.store(SAVED_STATUS, RDX);
    asm.bind(same_mode);

    asm.mov(RCX, Rm::Reg(VALUE));
    asm.arith_imm(Arith::And, Rm::Reg(RCX), A32_NATIVE_STATUS);
    asm.store(STATUS, RCX);
    write_flags(asm, VALUE, true, true);
    note_change(asm, A32_CHANGED_MODE | A32_CHANGED_EVENT);

    let same_tables = asm.new_label();
    asm.arith_64(Arith::Cmp, LINK, Rm::Reg(STATE));
    asm.jcc(Cond::Equal, same_tables);
    follow_link(asm);
    asm.bind(same_tables);

    let thumb = asm.new_label();
    let aligned = asm.new_label();
    asm.bit_test(Rm::Reg(VALUE), 5);
    asm.jcc(Cond::Below, thumb);
    asm.arith_imm(Arith::And, Rm::Reg(RAX), !3);
    asm.jmp(aligned);
    asm.bind(thumb);
    asm.arith_imm(Arith::Or, Rm::Reg(RAX), 1);
    // The state of an IT block is part of the target. A state without a mask is
    // none, and neither is one for A32 code.
    asm.test_imm(Rm::Reg(VALUE), A32_IT_MASK_STATUS);
    asm.jcc(Cond::Equal, aligned);
    asm.arith_imm(Arith::And, Rm::Reg(VALUE), A32_IT_STATUS);
    asm.shift_imm_64(ShiftOp::Shl, Rm::Reg(VALUE), 32);
    asm.arith_64(Arith::Or, RAX, Rm::Reg(VALUE));
    asm.bind(aligned);
    give_back(asm);
    jump_near(asm, miss);
}

/// Turns the status in RCX into the state plus the offset of the bank of its
/// mode.
fn select_bank(asm: &mut Assembler) {
    asm.arith_imm(Arith::And, Rm::Reg(RCX), BANK_BITS);
    asm.shift_imm(
        ShiftOp::Shl,
        Rm::Reg(RCX),
        size_of::<A32Bank>().ilog2() as u8,
    );
    asm.arith_64(Arith::Add, RCX, Rm::Reg(STATE));
}

/// Writes the value in ECX to the register whose host address is in [`FIELD`].
/// The target to go on at is in RAX. The region has called this code.
fn emit_selection(asm: &mut Assembler, change: A32Change, service: Label, miss: Label) {
    let refused = asm.new_label();
    borrow(asm);
    asm.mov(VALUE, Rm::Reg(RCX));
    refuse_reservations(asm, refused);
    find_link(asm, change, refused);
    asm.mov_64(RCX, FIELD);
    if change == A32Change::TranslationTable {
        asm.store_64(mem(RCX, 0), VALUE);
    } else {
        asm.store(mem(RCX, 0), VALUE);
    }
    note_change(asm, A32_CHANGED_TRANSLATION);
    follow_link(asm);
    give_back(asm);
    asm.arith_imm_64(Arith::Add, Rm::Reg(RSP), 8);
    jump_near(asm, miss);

    asm.bind(refused);
    give_back(asm);
    asm.jmp(service);
}

/// Goes to `refused` if native code or the interpreter has a reservation. The
/// tables of a link are those without one, and an exception ends it. Uses ECX.
fn refuse_reservations(asm: &mut Assembler, refused: Label) {
    asm.mov(RCX, state(A32NativeState::RESERVATION_OFFSET + 4));
    asm.arith(Arith::Or, RCX, state(A32NativeState::MONITOR_OPEN_OFFSET));
    asm.jcc(Cond::NotEqual, refused);
}

/// Loads the address of the link for `change` to the value in [`VALUE`] into
/// [`LINK`], or goes to `refused`. Uses RCX.
fn find_link(asm: &mut Assembler, change: A32Change, refused: Label) {
    asm.mov(RCX, state(A32NativeState::LINK_ORIGIN_OFFSET));
    asm.arith_imm(Arith::Add, Rm::Reg(RCX), change as u32);
    asm.mov(LINK, Rm::Reg(RCX));
    asm.shift_imm(ShiftOp::Shl, Rm::Reg(LINK), A32_LINK_SHIFT as u8);
    asm.arith(Arith::Add, LINK, Rm::Reg(VALUE));
    asm.imul_imm(LINK, Rm::Reg(LINK), A32_LINK_FACTOR);
    let index_shift = u32::BITS - A32_LINK_SETS.ilog2();
    asm.shift_imm(ShiftOp::Shr, Rm::Reg(LINK), index_shift as u8);
    let set_shift = size_of::<[A32StateLink; 2]>().ilog2();
    asm.shift_imm(ShiftOp::Shl, Rm::Reg(LINK), set_shift as u8);
    asm.arith_64(Arith::Add, LINK, state(A32NativeState::LINKS_OFFSET));

    let found = asm.new_label();
    let second = asm.new_label();
    // The halves of the key.
    asm.arith_store(Arith::Cmp, mem(LINK, 0), VALUE);
    asm.jcc(Cond::NotEqual, second);
    asm.arith_store(Arith::Cmp, mem(LINK, 4), RCX);
    asm.jcc(Cond::Equal, found);
    asm.bind(second);
    asm.arith_imm_64(Arith::Add, Rm::Reg(LINK), size_of::<A32StateLink>() as i32);
    asm.arith_store(Arith::Cmp, mem(LINK, 0), VALUE);
    asm.jcc(Cond::NotEqual, refused);
    asm.arith_store(Arith::Cmp, mem(LINK, 4), RCX);
    asm.jcc(Cond::NotEqual, refused);
    asm.bind(found);
}

/// Makes the tables in [`LINK`] those of native code. Uses RCX.
fn follow_link(asm: &mut Assembler) {
    const READ_TABLE: u32 = A32StateLink::READ_TABLE_OFFSET;
    const JUMP_TABLE: u32 = A32StateLink::JUMP_TABLE_OFFSET;
    const USER_TABLES: u32 = A32StateLink::USER_TABLES_OFFSET;
    let pointers = [
        (READ_TABLE, A32NativeState::READ_TABLE_OFFSET),
        (READ_TABLE + 8, A32NativeState::WRITE_TABLE_OFFSET),
        (JUMP_TABLE, A32NativeState::JUMP_TABLE_OFFSET),
        (JUMP_TABLE + 8, A32NativeState::EXCLUSIVE_TABLE_OFFSET),
        (USER_TABLES, A32NativeState::USER_TABLES_OFFSET),
        (USER_TABLES + 8, A32NativeState::USER_TABLES_OFFSET + 8),
    ];
    for (source, destination) in pointers {
        asm.mov_64(RCX, mem(LINK, source));
        asm.store_64(state(destination), RCX);
    }
    asm.mov(RCX, mem(LINK, A32StateLink::ORIGIN_OFFSET));
    asm.store(state(A32NativeState::LINK_ORIGIN_OFFSET), RCX);
}

/// Adds `changes` to those that the runtime has to see.
fn note_change(asm: &mut Assembler, changes: u32) {
    asm.arith_imm(Arith::Or, state(A32NativeState::CHANGES_OFFSET), changes);
}
