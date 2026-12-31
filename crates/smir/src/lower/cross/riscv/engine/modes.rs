//! Environment calls and trap returns that generated code executes in the hart
//! itself.
//!
//! A change of the mode also changes the fast TLBs, the address space of
//! instructions and the readable counters. The state has those of machine mode,
//! and the address space of the hart those of the other modes. The callout of
//! the same block executes the instruction in every case that is not checked
//! here.

use std::mem::offset_of;

use super::Engine;
use super::csr::{ACCESS_RULES, MODIFY_PRIVILEGE};
use super::masm::{Alu, Cc, Label, Masm, Shift};
use crate::abi::riscv::address_space::{RiscVModeFields, RvAddressSpace};
use crate::abi::riscv::registers::RiscVGuestRegs as Regs;
use crate::lower::LowerError;
use crate::lower::cross::riscv::region::{RiscVCallout, RiscVModeChange, RiscVTrapLayout};

/// TSR in `mstatus`: SRET traps in supervisor mode.
const TRAP_RETURN: u64 = 1 << 22;
/// SPP in `mstatus`.
const SUPERVISOR_PREVIOUS: u64 = 1 << 8;
/// Position of MPP in `mstatus`.
const MACHINE_PREVIOUS_POSITION: u32 = 11;
const MACHINE_PREVIOUS: u64 = 0b11 << MACHINE_PREVIOUS_POSITION;
/// Distance of SPIE from SIE and of MPIE from MIE.
const PREVIOUS_ENABLE_DISTANCE: u32 = 4;
/// Exception code of an environment call from user mode. That of another mode is
/// larger by the number of the mode.
const USER_CALL: u64 = 8;

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum Mode {
    User,
    Supervisor,
    Machine,
}

impl Mode {
    pub fn number(self) -> u64 {
        match self {
            Self::User => 0,
            Self::Supervisor => 1,
            Self::Machine => 3,
        }
    }

    /// Offset of the readable counters of the mode in the state.
    pub fn counters(self) -> i32 {
        Regs::MODE_COUNTERS_OFFSET + 8 * self as i32
    }

    /// Interrupt enable of a mode that takes traps in `mstatus`.
    fn interrupt_enable(self) -> u64 {
        1 << self.number()
    }
}

/// Fields of the current mode, and where a mode has them.
const FIELDS: [(i32, usize); 5] = [
    (
        Regs::READ_TLB_PTR_OFFSET,
        offset_of!(RiscVModeFields, read_tlb_ptr),
    ),
    (
        Regs::WRITE_TLB_PTR_OFFSET,
        offset_of!(RiscVModeFields, write_tlb_ptr),
    ),
    (
        Regs::OTHER_READ_TLB_PTR_OFFSET,
        offset_of!(RiscVModeFields, other_read_tlb_ptr),
    ),
    (
        Regs::OTHER_WRITE_TLB_PTR_OFFSET,
        offset_of!(RiscVModeFields, other_write_tlb_ptr),
    ),
    (
        Regs::CHAIN_CONTEXT_OFFSET,
        offset_of!(RiscVModeFields, chain_context),
    ),
];

impl<'a, M: Masm> Engine<'a, M> {
    /// Execute the instruction of a callout block that changes the mode.
    pub(super) fn emit_mode_change(
        &mut self,
        index: usize,
        callout: RiscVCallout,
        change: RiscVModeChange,
        count: u64,
    ) -> Result<(), LowerError> {
        self.settle_reservation();
        let other = self.m.new_label();
        let state = self.state.clone();
        self.load_hart(M::T1);
        self.m
            .load(M::T0, M::STATE, Regs::CSR_PRIVILEGE_OFFSET, 8, false);
        match change {
            RiscVModeChange::Call => self.emit_call(callout.guest_pc, count, other),
            RiscVModeChange::SupervisorReturn => self.emit_supervisor_return(count, other),
            RiscVModeChange::MachineReturn => self.emit_machine_return(count, other),
        }
        self.state = state;
        self.m.bind(other);
        self.emit_callout(index, callout, count)
    }

    /// ECALL in the mode with the number in `T0`. The address of the hart is in
    /// `T1` here and in the functions below.
    fn emit_call(&mut self, pc: u64, count: u64, other: Label) {
        let layout = self.options.exits.hart;
        let delegated = |from: Mode| 1u64 << (USER_CALL + from.number());
        let machine = self.cold(move |e| {
            e.m.cmp_imm(true, M::T0, Mode::Machine.number() as i64);
            e.m.jump_if(Cc::Ne, other);
            e.require_machine_handler(other);
            e.enter_handler(pc, Mode::Machine, Mode::Machine, count, other);
            Ok(())
        });
        let undelegated = self.cold(move |e| {
            e.enter_handler(pc, Mode::Supervisor, Mode::Machine, count, other);
            Ok(())
        });
        let supervisor = self.cold(move |e| {
            e.m.cmp_imm(true, M::T0, Mode::Supervisor.number() as i64);
            e.m.jump_if(Cc::Ne, machine);
            e.require_machine_handler(other);
            e.m.load(M::T0, M::T1, layout.medeleg, 8, false);
            e.m.test_imm(M::T0, delegated(Mode::Supervisor));
            e.m.jump_if(Cc::Eq, undelegated);
            e.enter_handler(pc, Mode::Supervisor, Mode::Supervisor, count, other);
            Ok(())
        });
        let direct = self.cold(move |e| {
            e.enter_handler(pc, Mode::User, Mode::Machine, count, other);
            Ok(())
        });
        // Without the fields the runtime takes every call. The number is then not
        // always that of the mode. Contexts are not 0.
        let context = offset_of!(RiscVModeFields, chain_context) as i32;
        let context = Regs::MACHINE_FIELDS_OFFSET + context;
        self.m.load(M::T2, M::STATE, context, 8, false);
        self.m.cmp_imm(true, M::T2, 0);
        self.m.jump_if(Cc::Eq, other);
        self.m.cmp_imm(true, M::T0, 0);
        self.m.jump_if(Cc::Ne, supervisor);
        self.m.load(M::T0, M::T1, layout.medeleg, 8, false);
        self.m.test_imm(M::T0, delegated(Mode::User));
        self.m.jump_if(Cc::Eq, direct);
        self.enter_handler(pc, Mode::User, Mode::Supervisor, count, other);
    }

    /// Branch to `other` without a handler of machine mode. The call is then one
    /// for the embedder, or the runtime delivers it. Changes `T2`.
    fn require_machine_handler(&mut self, other: Label) {
        let vector = self.trap_layout(Mode::Machine).vector;
        self.m.load(M::T2, M::T1, vector, 8, false);
        self.m.cmp_imm(true, M::T2, 0);
        self.m.jump_if(Cc::Eq, other);
    }

    /// Take the environment call at `pc` of mode `from` in mode `to`.
    fn enter_handler(&mut self, pc: u64, from: Mode, to: Mode, count: u64, other: Label) {
        let layout = self.options.exits.hart;
        let traps = self.trap_layout(to);
        self.m.load(M::T0, M::T1, layout.mstatus, 8, false);
        let (previous_mask, previous) = match to {
            Mode::Machine => {
                // The previous mode would become the one of loads and stores.
                self.m.test_imm(M::T0, MODIFY_PRIVILEGE);
                self.m.jump_if(Cc::Ne, other);
                (MACHINE_PREVIOUS, from.number() << MACHINE_PREVIOUS_POSITION)
            }
            _ => (SUPERVISOR_PREVIOUS, from.number() * SUPERVISOR_PREVIOUS),
        };
        if (from, to) == (Mode::User, Mode::Supervisor) {
            self.require_fields(other);
        }

        let enable = to.interrupt_enable();
        let previous_enable = enable << PREVIOUS_ENABLE_DISTANCE;
        self.m.alu_imm(Alu::And, true, M::T2, M::T0, enable as i64);
        self.m
            .shift_imm(Shift::Shl, true, M::T2, M::T2, PREVIOUS_ENABLE_DISTANCE);
        let kept = !(enable | previous_enable | previous_mask);
        self.m.alu_imm(Alu::And, true, M::T0, M::T0, kept as i64);
        self.m.alu(Alu::Or, true, M::T0, M::T0, M::T2);
        if previous != 0 {
            self.m.alu_imm(Alu::Or, true, M::T0, M::T0, previous as i64);
        }
        self.m.store(M::T0, M::T1, layout.mstatus, 8);

        let details = [
            (traps.pc, pc),
            (traps.cause, USER_CALL + from.number()),
            (traps.value, 0),
        ];
        for (offset, value) in details {
            self.m.imm(M::T0, value);
            self.m.store(M::T0, M::T1, offset, 8);
        }

        // The instruction trapped and does not count as retired.
        self.m
            .load(M::T0, M::STATE, Regs::INSTRET_BASE_OFFSET, 8, false);
        self.m.alu_imm(Alu::Sub, true, M::T0, M::T0, 1);
        self.m.store(M::T0, M::STATE, Regs::INSTRET_BASE_OFFSET, 8);

        self.m.load(M::T0, M::T1, traps.vector, 8, false);
        self.m.alu_imm(Alu::And, true, M::T0, M::T0, !0b11);
        if from != to {
            self.enter_mode(to);
        }
        self.leave_changed(count);
    }

    /// SRET in the mode with the number in `T0`.
    fn emit_supervisor_return(&mut self, count: u64, other: Label) {
        let layout = self.options.exits.hart;
        let machine = self.cold(move |e| {
            e.m.cmp_imm(true, M::T0, Mode::Machine.number() as i64);
            e.m.jump_if(Cc::Ne, other);
            e.require_no_interrupt(other);
            e.m.load(M::T0, M::T1, layout.mstatus, 8, false);
            e.require_fields(other);
            let user = e.cold(move |e| {
                e.return_to(Mode::Supervisor, Mode::User, count);
                Ok(())
            });
            e.m.test_imm(M::T0, SUPERVISOR_PREVIOUS);
            e.m.jump_if(Cc::Eq, user);
            e.return_to(Mode::Supervisor, Mode::Supervisor, count);
            Ok(())
        });
        self.m
            .cmp_imm(true, M::T0, Mode::Supervisor.number() as i64);
        self.m.jump_if(Cc::Ne, machine);
        self.require_no_interrupt(other);
        self.m.load(M::T0, M::T1, layout.mstatus, 8, false);
        self.m.test_imm(M::T0, TRAP_RETURN);
        self.m.jump_if(Cc::Ne, other);
        let nested = self.cold(move |e| {
            e.return_from(Mode::Supervisor, Mode::Supervisor);
            e.leave_changed(count);
            Ok(())
        });
        self.m.test_imm(M::T0, SUPERVISOR_PREVIOUS);
        self.m.jump_if(Cc::Ne, nested);
        self.require_fields(other);
        self.return_to(Mode::Supervisor, Mode::User, count);
    }

    /// MRET in the mode with the number in `T0`.
    fn emit_machine_return(&mut self, count: u64, other: Label) {
        let layout = self.options.exits.hart;
        self.m.cmp_imm(true, M::T0, Mode::Machine.number() as i64);
        self.m.jump_if(Cc::Ne, other);
        self.require_no_interrupt(other);
        self.m.load(M::T0, M::T1, layout.mstatus, 8, false);
        let user = self.cold(move |e| {
            e.require_fields(other);
            e.return_to(Mode::Machine, Mode::User, count);
            Ok(())
        });
        let nested = self.cold(move |e| {
            e.m.cmp_imm(true, M::T2, Mode::Machine.number() as i64);
            e.m.jump_if(Cc::Ne, other);
            // The new previous mode would become the one of loads and stores.
            e.m.test_imm(M::T0, MODIFY_PRIVILEGE);
            e.m.jump_if(Cc::Ne, other);
            e.return_from(Mode::Machine, Mode::Machine);
            e.leave_changed(count);
            Ok(())
        });
        self.m
            .shift_imm(Shift::Shr, true, M::T2, M::T0, MACHINE_PREVIOUS_POSITION);
        self.m.alu_imm(Alu::And, true, M::T2, M::T2, 0b11);
        self.m.cmp_imm(true, M::T2, 0);
        self.m.jump_if(Cc::Eq, user);
        self.m
            .cmp_imm(true, M::T2, Mode::Supervisor.number() as i64);
        self.m.jump_if(Cc::Ne, nested);
        self.require_fields(other);
        self.return_to(Mode::Machine, Mode::Supervisor, count);
    }

    /// End a trap of mode `trap` and continue in another mode, `to`. `mstatus` is
    /// in `T0`.
    fn return_to(&mut self, trap: Mode, to: Mode, count: u64) {
        self.return_from(trap, to);
        self.enter_mode(to);
        self.leave_changed(count);
    }

    /// Restore `mstatus`, whose value is in `T0`, at the end of a trap of mode
    /// `trap` in mode `to`, and leave the PC of the return in `T0`. Changes `T2`.
    fn return_from(&mut self, trap: Mode, to: Mode) {
        let layout = self.options.exits.hart;
        let mut previous = match trap {
            Mode::Machine => MACHINE_PREVIOUS,
            _ => SUPERVISOR_PREVIOUS,
        };
        if to != Mode::Machine {
            previous |= MODIFY_PRIVILEGE;
        }
        let enable = trap.interrupt_enable();
        let previous_enable = enable << PREVIOUS_ENABLE_DISTANCE;
        self.m
            .alu_imm(Alu::And, true, M::T2, M::T0, previous_enable as i64);
        self.m
            .shift_imm(Shift::Shr, true, M::T2, M::T2, PREVIOUS_ENABLE_DISTANCE);
        let kept = !(enable | previous);
        self.m.alu_imm(Alu::And, true, M::T0, M::T0, kept as i64);
        self.m.alu(Alu::Or, true, M::T0, M::T0, M::T2);
        self.m
            .alu_imm(Alu::Or, true, M::T0, M::T0, previous_enable as i64);
        self.m.store(M::T0, M::T1, layout.mstatus, 8);
        let pc = self.trap_layout(trap).pc;
        self.m.load(M::T0, M::T1, pc, 8, false);
        self.m
            .alu_imm(Alu::And, true, M::T0, M::T0, layout.return_mask as i64);
    }

    fn trap_layout(&self, mode: Mode) -> RiscVTrapLayout {
        match mode {
            Mode::Machine => self.options.exits.hart.machine_traps,
            _ => self.options.exits.hart.supervisor_traps,
        }
    }

    /// Branch to `other` unless the runtime has provided the fields of user and
    /// supervisor mode for `mstatus`, which is in `T0`. Changes `T2` and `SPARE`.
    fn require_fields(&mut self, other: Label) {
        self.m
            .alu_imm(Alu::And, true, M::T2, M::T0, ACCESS_RULES as i64);
        self.m
            .load(M::SPARE, M::STATE, Regs::SPACE_OFFSET, 8, false);
        self.m
            .load(M::SPARE, M::SPARE, RvAddressSpace::ACCESS_OFFSET, 8, false);
        self.m.cmp(true, M::T2, M::SPARE);
        self.m.jump_if(Cc::Ne, other);
    }

    /// Continue in mode `to`. Changes `T1` and `T2`.
    fn enter_mode(&mut self, to: Mode) {
        let layout = self.options.exits.hart;
        self.m.imm(M::T2, to.number());
        self.m.store(M::T2, M::T1, layout.privilege, 1);
        self.m.store(M::T2, M::STATE, Regs::CSR_PRIVILEGE_OFFSET, 8);
        self.m.load(M::T2, M::STATE, to.counters(), 8, false);
        self.m
            .store(M::T2, M::STATE, Regs::READABLE_COUNTERS_OFFSET, 8);
        self.load_fields(to);
    }

    /// Use the fast TLBs and the chain context of `mode`. Changes `T1` and `T2`.
    pub(super) fn load_fields(&mut self, mode: Mode) {
        let (base, fields) = match mode {
            Mode::Machine => (M::STATE, Regs::MACHINE_FIELDS_OFFSET),
            Mode::User => (M::T1, RvAddressSpace::USER_OFFSET),
            Mode::Supervisor => (M::T1, RvAddressSpace::SUPERVISOR_OFFSET),
        };
        if base == M::T1 {
            self.m.load(M::T1, M::STATE, Regs::SPACE_OFFSET, 8, false);
        }
        for (current, field) in FIELDS {
            self.m.load(M::T2, base, fields + field as i32, 8, false);
            self.m.store(M::T2, M::STATE, current, 8);
        }
        self.m.imm(M::T2, 1);
        self.m.store(M::T2, M::STATE, Regs::SUM_CHANGED_OFFSET, 8);
    }

    /// Continue at the PC in `T0` after the instruction.
    pub(super) fn leave_changed(&mut self, count: u64) {
        if self.exact_budget {
            // The block counted the instruction at its entry.
            self.state.counted -= count;
        } else {
            let retired = self.retire_pin();
            self.m.add_keep_flags(retired, retired, count as i32);
        }
        self.emit_exit_tail(Regs::EXIT_RETURN);
    }
}
