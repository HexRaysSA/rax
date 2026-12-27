//! Privileged CSRs that generated code accesses in the hart itself.
//!
//! The access is an alternative to the callout of the same block, which runs
//! for a missing privilege and for writes that change more than the register.

use super::Engine;
use super::analysis::RegSet;
use super::calls::Argument;
use super::masm::{Alu, Cc, Gpr, Label, Masm, Shift};
use super::values::Operand;
use crate::abi::riscv::registers::RiscVGuestRegs as Regs;
use crate::ir::types::{ArchReg, RiscVReg, SrcOperand, VReg};
use crate::lower::LowerError;
use crate::lower::cross::riscv::region::{
    RiscVCallout, RiscVCounter, RiscVCsrAccess, RiscVCsrChange, RiscVCsrOperand, RiscVCsrOperation,
    RiscVHartRegister,
};

/// SIE and MIE in `mstatus`.
const INTERRUPT_ENABLES: u64 = 1 << 1 | 1 << 3;
/// The supervisor software interrupt in `mip` and `mie`.
const SOFTWARE_INTERRUPT: u64 = 1 << 1;
/// Position of the external supervisor interrupt in them.
const EXTERNAL_INTERRUPT_POSITION: u32 = 9;
/// Permission for supervisor accesses to user pages in `mstatus`.
const SUM: u64 = 1 << 18;
/// The low bits of VS, FS and XS in `mstatus`.
const UNIT_STATES: u64 = 1 << 9 | 1 << 13 | 1 << 15;
/// Bits of `mstatus` that nothing but a trap, a trap return and the interrupt
/// check reads: the enables, SPIE, MPIE, SPP and the unit states.
const STORED_STATUS: u64 =
    INTERRUPT_ENABLES | 1 << 5 | 1 << 7 | 1 << 8 | UNIT_STATES | UNIT_STATES << 1;

fn integer(register: u8) -> VReg {
    VReg::Arch(ArchReg::RiscV(RiscVReg::X(register)))
}

/// Registers that `access` reads and writes.
pub(super) fn registers(access: &RiscVCsrAccess) -> (RegSet, RegSet) {
    let set = |register: u8| RegSet {
        g: (1 << register) & !1,
        ..RegSet::default()
    };
    let source = match access.change {
        Some(RiscVCsrChange {
            operand: RiscVCsrOperand::Register(register),
            ..
        }) => register,
        _ => 0,
    };
    (set(source), set(access.rd))
}

impl<'a, M: Masm> Engine<'a, M> {
    /// Execute the CSR instruction of a callout block.
    pub(super) fn emit_csr_access(
        &mut self,
        index: usize,
        callout: RiscVCallout,
        access: RiscVCsrAccess,
        count: u64,
    ) -> Result<(), LowerError> {
        self.settle_reservation();
        let done = self.m.new_label();
        let other = self.cold(move |e| {
            e.emit_callout_between(index, callout, registers(&access).1, count)?;
            e.m.jump(done);
            Ok(())
        });
        if !matches!(access.register, RiscVHartRegister::Counter { .. }) {
            self.m
                .load(M::T0, M::STATE, Regs::CSR_PRIVILEGE_OFFSET, 8, false);
            self.m
                .cmp_imm(true, M::T0, i64::from(access.privilege.max(1)));
            self.m.jump_if(Cc::Ult, other);
        }
        match access.register {
            RiscVHartRegister::Value { offset, mask } => {
                self.access_value(offset, mask, false, &access)?
            }
            RiscVHartRegister::TrapVector { offset, mask } => {
                self.access_value(offset, mask, true, &access)?
            }
            RiscVHartRegister::Delegation { mask } => {
                if access.change.is_some() {
                    self.load_hart(M::T1);
                    self.require_no_interrupt(other);
                }
                self.access_value(self.options.exits.hart.mideleg, mask, false, &access)?
            }
            RiscVHartRegister::Constant { value } => self.m.imm(M::T0, value),
            RiscVHartRegister::PendingInterrupts { delegated } => {
                self.access_pending(delegated, access.change, other)?;
            }
            RiscVHartRegister::Status {
                readable,
                writable,
                summary,
            } => {
                self.change_status(writable, access.change, other)?;
                if access.rd != 0 {
                    self.m
                        .alu_imm(Alu::And, true, M::T0, M::T0, (readable & !summary) as i64);
                    self.summarize_units(summary);
                }
            }
            RiscVHartRegister::InterruptEnables { delegated } => {
                self.access_enables(delegated, access.change, other)?;
            }
            RiscVHartRegister::Counter {
                counter,
                shift,
                mask,
            } => {
                self.read_counter(counter, other);
                if shift != 0 {
                    self.m
                        .shift_imm(Shift::Shr, true, M::T0, M::T0, shift.into());
                }
                self.mask(M::T0, M::T0, mask);
            }
        }
        // The old value is in `T0`.
        if access.rd != 0 {
            self.define(integer(access.rd), M::T0)?;
        }
        if !self.exact_budget {
            let retired = self.retire_pin();
            self.m.add_keep_flags(retired, retired, count as i32);
        }
        self.m.bind(done);
        Ok(())
    }

    /// `T0` = `counter` as the current instruction reads it. Branches to `other`
    /// when the hart may not read it or native code cannot provide it.
    fn read_counter(&mut self, counter: RiscVCounter, other: Label) {
        let permission = match counter {
            RiscVCounter::Cycle => Regs::COUNTER_CYCLE,
            RiscVCounter::Time => Regs::COUNTER_TIME,
            RiscVCounter::Instret => Regs::COUNTER_INSTRET,
        };
        self.m
            .load(M::T0, M::STATE, Regs::READABLE_COUNTERS_OFFSET, 8, false);
        self.m.test_imm(M::T0, permission);
        let base = match counter {
            RiscVCounter::Cycle => Regs::CYCLE_BASE_OFFSET,
            RiscVCounter::Instret => Regs::INSTRET_BASE_OFFSET,
            RiscVCounter::Time => {
                let ready = self.m.new_label();
                let called = self.cold(move |e| {
                    e.call_time(other)?;
                    e.m.jump(ready);
                    Ok(())
                });
                self.m.jump_if(Cc::Eq, called);
                self.load_hart(M::T0);
                self.m
                    .load(M::T0, M::T0, self.options.exits.hart.time, 8, false);
                self.m.bind(ready);
                return;
            }
        };
        self.m.jump_if(Cc::Eq, other);
        let retired = self.retirement(M::T1);
        self.m.load(M::T0, M::STATE, base, 8, false);
        self.m.alu(Alu::Add, true, M::T0, M::T0, retired);
    }

    /// `T0` = `time` from the runtime, for the set of readable counters in `T0`.
    fn call_time(&mut self, other: Label) -> Result<(), LowerError> {
        self.m.test_imm(M::T0, Regs::COUNTER_TIME_CALL);
        self.m.jump_if(Cc::Eq, other);
        let retired = self.retirement(M::T1);
        self.call(
            Regs::TIME_FN_OFFSET,
            &[Argument::Context, Argument::Register(retired)],
        )?;
        self.m.cmp_imm(true, M::T1, 1);
        self.m.jump_if(Cc::Ne, other);
        Ok(())
    }

    /// Load the address of the hart.
    fn load_hart(&mut self, dst: Gpr) {
        self.m.load(dst, M::STATE, Regs::HART_OFFSET, 8, false);
    }

    fn csr_operand(
        &mut self,
        operand: RiscVCsrOperand,
        scratch: Gpr,
    ) -> Result<Operand, LowerError> {
        let source = match operand {
            RiscVCsrOperand::Register(register) => SrcOperand::Reg(integer(register)),
            RiscVCsrOperand::Immediate(value) => SrcOperand::Imm(i64::from(value)),
        };
        self.operand(&source, scratch)
    }

    /// `dst = a op operand`
    fn combine(&mut self, op: Alu, dst: Gpr, a: Gpr, operand: Operand) {
        match operand {
            Operand::Register(b) => self.m.alu(op, true, dst, a, b),
            Operand::Immediate(value) => self.m.alu_imm(op, true, dst, a, value),
        }
    }

    /// `dst = src & mask`
    fn mask(&mut self, dst: Gpr, src: Gpr, mask: u64) {
        if mask != u64::MAX {
            self.m.alu_imm(Alu::And, true, dst, src, mask as i64);
        } else if dst != src {
            self.m.mov(dst, src);
        }
    }

    /// Access a register whose value only an instruction or a trap reads. A
    /// `vector` has a mode in its low two bits.
    fn access_value(
        &mut self,
        offset: i32,
        mask: u64,
        vector: bool,
        access: &RiscVCsrAccess,
    ) -> Result<(), LowerError> {
        self.load_hart(M::T1);
        let is_swap = access
            .change
            .is_some_and(|change| change.operation == RiscVCsrOperation::Swap);
        if access.rd != 0 || !is_swap {
            self.m.load(M::T0, M::T1, offset, 8, false);
            self.mask(M::T0, M::T0, mask);
        }
        let Some(change) = access.change else {
            return Ok(());
        };
        let operand = self.csr_operand(change.operand, M::T2)?;
        // A trap vector still needs its bit 1.
        let kept = if vector { mask | 0b10 } else { mask };
        match change.operation {
            RiscVCsrOperation::Swap => match operand {
                Operand::Register(value) => self.mask(M::T2, value, kept),
                Operand::Immediate(value) => self.m.imm(M::T2, value as u64 & kept),
            },
            operation => {
                let op = if operation == RiscVCsrOperation::Set {
                    Alu::Or
                } else {
                    Alu::AndNot
                };
                self.combine(op, M::T2, M::T0, operand);
                self.mask(M::T2, M::T2, kept);
            }
        }
        if vector {
            // Bit 0 survives only without bit 1.
            self.m.shift_imm(Shift::Shr, true, M::SPARE, M::T2, 1);
            self.m.alu_imm(Alu::And, true, M::SPARE, M::SPARE, 1);
            self.m.alu(Alu::AndNot, true, M::T2, M::T2, M::SPARE);
            self.mask(M::T2, M::T2, mask);
        }
        self.m.store(M::T2, M::T1, offset, 8);
        Ok(())
    }

    /// Branch to `other` if an enabled interrupt is pending, whether or not the
    /// hart can take it now. The address of the hart is in `T1`. Changes `T0`
    /// and `T2`.
    fn require_no_interrupt(&mut self, other: Label) {
        let layout = self.options.exits.hart;
        self.m.load(M::T0, M::T1, layout.mip, 8, false);
        self.m.load(M::T2, M::T1, layout.mie, 8, false);
        self.m.alu(Alu::And, true, M::T0, M::T0, M::T2);
        self.m.load(M::T2, M::T1, layout.external_seip, 1, false);
        self.m.alu(Alu::Or, true, M::T0, M::T0, M::T2);
        self.m.cmp_imm(true, M::T0, 0);
        self.m.jump_if(Cc::Ne, other);
    }

    /// Leave the bits that `change` inverts in the old value `T0` in `T2`.
    /// Bits that the register does not have may be among them.
    fn inverted_bits(&mut self, change: RiscVCsrChange) -> Result<(), LowerError> {
        let operand = self.csr_operand(change.operand, M::T2)?;
        match (change.operation, operand) {
            (RiscVCsrOperation::Swap, operand) => {
                self.combine(Alu::Xor, M::T2, M::T0, operand);
            }
            (RiscVCsrOperation::Clear, operand) => {
                self.combine(Alu::And, M::T2, M::T0, operand);
            }
            (RiscVCsrOperation::Set, Operand::Register(value)) => {
                self.m.alu(Alu::AndNot, true, M::T2, value, M::T0);
            }
            (RiscVCsrOperation::Set, Operand::Immediate(value)) => {
                self.m.imm(M::T2, value as u64);
                self.m.alu(Alu::AndNot, true, M::T2, M::T2, M::T0);
            }
        }
        Ok(())
    }

    /// Change `mstatus` and leave its old value in `T0`. Branches to `other`
    /// when the change affects a translation in another way than through SUM or
    /// can make an interrupt pending.
    fn change_status(
        &mut self,
        writable: u64,
        change: Option<RiscVCsrChange>,
        other: Label,
    ) -> Result<(), LowerError> {
        let layout = self.options.exits.hart;
        self.load_hart(M::T1);
        let Some(change) = change else {
            self.m.load(M::T0, M::T1, layout.mstatus, 8, false);
            return Ok(());
        };
        let possible = match (change.operation, change.operand) {
            (RiscVCsrOperation::Swap, _) | (_, RiscVCsrOperand::Register(_)) => writable,
            (_, RiscVCsrOperand::Immediate(value)) => writable & u64::from(value),
        };
        if possible & INTERRUPT_ENABLES != 0 && change.operation != RiscVCsrOperation::Clear {
            self.require_no_interrupt(other);
        }
        self.m.load(M::T0, M::T1, layout.mstatus, 8, false);
        self.inverted_bits(change)?;
        self.mask(M::T2, M::T2, possible);
        let translating = possible & !STORED_STATUS & !SUM;
        if translating != 0 {
            self.m.test_imm(M::T2, translating);
            self.m.jump_if(Cc::Ne, other);
        }
        if possible & SUM != 0 {
            let changed = self.m.new_label();
            let exchange = self.cold(move |e| {
                e.exchange_tlbs(other);
                e.load_hart(M::T1);
                e.m.load(M::T0, M::T1, layout.mstatus, 8, false);
                e.m.jump(changed);
                Ok(())
            });
            self.m.test_imm(M::T2, SUM);
            self.m.jump_if(Cc::Ne, exchange);
            self.m.bind(changed);
        }
        self.m.alu(Alu::Xor, true, M::T2, M::T2, M::T0);
        self.m.store(M::T2, M::T1, layout.mstatus, 8);
        Ok(())
    }

    /// Continue with the fast TLBs for the other value of SUM. Branches to
    /// `other` when the runtime has not provided them. Changes `T0` and `T1`.
    fn exchange_tlbs(&mut self, other: Label) {
        let tables = [
            (Regs::READ_TLB_PTR_OFFSET, Regs::OTHER_READ_TLB_PTR_OFFSET),
            (Regs::WRITE_TLB_PTR_OFFSET, Regs::OTHER_WRITE_TLB_PTR_OFFSET),
        ];
        for (index, (current, next)) in tables.into_iter().enumerate() {
            self.m.load(M::T0, M::STATE, next, 8, false);
            if index == 0 {
                // The runtime provides both or none.
                self.m.cmp_imm(true, M::T0, 0);
                self.m.jump_if(Cc::Eq, other);
            }
            self.m.load(M::T1, M::STATE, current, 8, false);
            self.m.store(M::T0, M::STATE, current, 8);
            self.m.store(M::T1, M::STATE, next, 8);
        }
        self.m.imm(M::T0, 1);
        self.m.store(M::T0, M::STATE, Regs::SUM_CHANGED_OFFSET, 8);
        self.load_tlb_pins();
    }

    /// Set the bit `summary` in `T0` when a unit state in it is dirty.
    fn summarize_units(&mut self, summary: u64) {
        self.m.shift_imm(Shift::Shr, true, M::T1, M::T0, 1);
        self.m.alu(Alu::And, true, M::T1, M::T1, M::T0);
        self.m.test_imm(M::T1, UNIT_STATES);
        self.m.set(Cc::Ne, M::T1);
        let position = summary.trailing_zeros();
        self.m.shift_imm(Shift::Shl, true, M::T1, M::T1, position);
        self.m.alu(Alu::Or, true, M::T0, M::T0, M::T1);
    }

    /// Access `mie`, or its delegated bits as `sie`, and leave the old value in
    /// `T0`. Branches to `other` when an interrupt can become pending.
    fn access_enables(
        &mut self,
        delegated: bool,
        change: Option<RiscVCsrChange>,
        other: Label,
    ) -> Result<(), LowerError> {
        let layout = self.options.exits.hart;
        self.load_hart(M::T1);
        self.m.load(M::T0, M::T1, layout.mie, 8, false);
        if let Some(change) = change {
            self.inverted_bits(change)?;
            if delegated {
                self.load_delegated(M::SPARE);
                self.m.alu(Alu::And, true, M::T2, M::T2, M::SPARE);
            }
            if change.operation != RiscVCsrOperation::Clear {
                self.m.load(M::SPARE, M::T1, layout.mip, 8, false);
                self.m.alu(Alu::And, true, M::SPARE, M::SPARE, M::T2);
                self.m.cmp_imm(true, M::SPARE, 0);
                self.m.jump_if(Cc::Ne, other);
                self.m.load(M::SPARE, M::T1, layout.external_seip, 1, false);
                self.m.cmp_imm(true, M::SPARE, 0);
                self.m.jump_if(Cc::Ne, other);
            }
            self.m.alu(Alu::Xor, true, M::T2, M::T2, M::T0);
            self.m.store(M::T2, M::T1, layout.mie, 8);
        }
        if delegated {
            self.load_delegated(M::T2);
            self.m.alu(Alu::And, true, M::T0, M::T0, M::T2);
        }
        Ok(())
    }

    /// Access `mip`, or its delegated bits as `sip`, and leave the old value in
    /// `T0`. Branches to `other` when an enabled interrupt becomes pending. The
    /// external supervisor interrupt is pending because of its bit in `mip` or
    /// because of the input of the hart, which no access changes.
    fn access_pending(
        &mut self,
        delegated: bool,
        change: Option<RiscVCsrChange>,
        other: Label,
    ) -> Result<(), LowerError> {
        let layout = self.options.exits.hart;
        self.load_hart(M::T1);
        self.m.load(M::T0, M::T1, layout.mip, 8, false);
        if let Some(change) = change {
            self.inverted_bits(change)?;
            if delegated {
                self.load_delegated(M::SPARE);
                self.m.alu(Alu::And, true, M::T2, M::T2, M::SPARE);
                self.mask(M::T2, M::T2, SOFTWARE_INTERRUPT);
            } else {
                self.mask(M::T2, M::T2, layout.supervisor_interrupts);
            }
            if change.operation != RiscVCsrOperation::Clear {
                self.m.load(M::SPARE, M::T1, layout.mie, 8, false);
                self.m.alu(Alu::And, true, M::SPARE, M::SPARE, M::T2);
                self.m.cmp_imm(true, M::SPARE, 0);
                self.m.jump_if(Cc::Ne, other);
            }
            self.m.alu(Alu::Xor, true, M::T2, M::T2, M::T0);
            self.m.store(M::T2, M::T1, layout.mip, 8);
        }
        self.m.load(M::T2, M::T1, layout.external_seip, 1, false);
        self.m
            .shift_imm(Shift::Shl, true, M::T2, M::T2, EXTERNAL_INTERRUPT_POSITION);
        self.m.alu(Alu::Or, true, M::T0, M::T0, M::T2);
        if delegated {
            self.load_delegated(M::T2);
            self.m.alu(Alu::And, true, M::T0, M::T0, M::T2);
        }
        Ok(())
    }

    /// Load the supervisor interrupts that `mideleg` delegates. The address of
    /// the hart is in `T1`.
    fn load_delegated(&mut self, dst: Gpr) {
        let layout = self.options.exits.hart;
        self.m.load(dst, M::T1, layout.mideleg, 8, false);
        self.mask(dst, dst, layout.supervisor_interrupts);
    }
}
