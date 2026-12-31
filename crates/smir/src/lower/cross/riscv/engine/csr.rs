//! Privileged CSRs, fences and hints that generated code executes in the hart
//! itself.
//!
//! The code is an alternative to the callout of the same block, which runs for a
//! missing privilege and for effects that reach further than the hart.

use super::Engine;
use super::analysis::RegSet;
use super::calls::Argument;
use super::masm::{Alu, Cc, Gpr, Label, Masm, Shift};
use super::modes::Mode;
use super::values::Operand;
use crate::abi::riscv::address_space::{RV_ASID_MASK, RV_ASID_SHIFT, RV_SPACES, RvAddressSpace};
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
/// MXR in `mstatus`: loads may read pages with instructions.
const EXECUTABLE_READABLE: u64 = 1 << 19;
/// Bits of `mstatus` for which an address space has its fast TLBs.
pub(super) const ACCESS_RULES: u64 = SUM | EXECUTABLE_READABLE;
/// Lengths of the instructions that change the address space and of the fences
/// for translations.
const CSR_INSTRUCTION: u64 = 4;
const FENCE: u64 = 4;
/// The low bits of VS, FS and XS in `mstatus`.
const UNIT_STATES: u64 = 1 << 9 | 1 << 13 | 1 << 15;
/// TVM in `mstatus`: supervisor accesses to `satp` trap.
const TRAP_VIRTUAL_MEMORY: u64 = 1 << 20;
/// Bits of `mstatus` that nothing but a trap, a trap return, the interrupt check
/// and the runtime reads: the enables, SPIE, MPIE, SPP, the unit states, TVM, TW
/// and TSR.
const STORED_STATUS: u64 =
    INTERRUPT_ENABLES | 1 << 5 | 1 << 7 | 1 << 8 | UNIT_STATES | UNIT_STATES << 1 | 0b111 << 20;
/// MPP in `mstatus`, whose value `0b10` is reserved.
const PREVIOUS_PRIVILEGE_POSITION: u32 = 11;
const PREVIOUS_PRIVILEGE: u64 = 0b11 << PREVIOUS_PRIVILEGE_POSITION;
/// MPRV in `mstatus`: loads and stores have the privilege of MPP.
pub(super) const MODIFY_PRIVILEGE: u64 = 1 << 17;

fn integer(register: u8) -> VReg {
    VReg::Arch(ArchReg::RiscV(RiscVReg::X(register)))
}

/// Registers that `access` reads and writes.
pub(super) fn registers(access: &RiscVCsrAccess) -> (RegSet, RegSet) {
    let set = |register: u8| RegSet {
        g: (1 << register) & !1,
        ..RegSet::default()
    };
    if let RiscVHartRegister::TranslationFence { address, asid } = access.register {
        return (set(address).union(set(asid)), set(access.rd));
    }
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
        if access.privilege != 0 {
            self.m
                .load(M::T0, M::STATE, Regs::CSR_PRIVILEGE_OFFSET, 8, false);
            self.m.cmp_imm(true, M::T0, i64::from(access.privilege));
            self.m.jump_if(Cc::Ult, other);
        }
        let mut enters_space = false;
        match access.register {
            RiscVHartRegister::Value { offset, mask } => {
                self.access_value(offset, mask, false, &access)?
            }
            RiscVHartRegister::CounterEnables { offset, mask } => {
                self.access_value(offset, mask, false, &access)?;
                if access.change.is_some() {
                    self.publish_counter_enables();
                }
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
            RiscVHartRegister::AddressSpace { translates } => {
                self.require_virtual_memory(other);
                match access.change {
                    Some(change) if translates => {
                        self.change_space(change, other)?;
                        enters_space = true;
                    }
                    _ => {
                        let satp = self.options.exits.hart.satp;
                        self.m.load(M::T0, M::T1, satp, 8, false);
                    }
                }
            }
            RiscVHartRegister::TranslationFence { address, asid } => {
                if access.privilege != 0 {
                    self.require_virtual_memory(other);
                }
                self.fence_translations(address, asid, other)?;
                self.leave_if_changed(callout.guest_pc.wrapping_add(FENCE), count);
            }
            RiscVHartRegister::InstructionFence => self.require_current_code(other),
            RiscVHartRegister::VirtualMemoryPermission => self.require_virtual_memory(other),
            RiscVHartRegister::WaitHint => self.count_hint(other),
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
        if enters_space {
            self.continue_in_space(callout.guest_pc.wrapping_add(CSR_INSTRUCTION), count);
        }
        if !self.exact_budget {
            let retired = self.retire_pin();
            self.m.add_keep_flags(retired, retired, count as i32);
        }
        self.m.bind(done);
        Ok(())
    }

    /// Branch to `other` if TVM takes accesses to the virtual memory system from
    /// supervisor mode. Leaves the address of the hart in `T1` and changes `T0`.
    fn require_virtual_memory(&mut self, other: Label) {
        self.load_hart(M::T1);
        self.m
            .load(M::T0, M::T1, self.options.exits.hart.mstatus, 8, false);
        self.m.test_imm(M::T0, TRAP_VIRTUAL_MEMORY);
        self.m.jump_if(Cc::Ne, other);
    }

    /// Call the runtime for a fence with the registers `address` and `asid`. The
    /// result in `T0` is not 0 if instructions can have other addresses now.
    fn fence_translations(
        &mut self,
        address: u8,
        asid: u8,
        other: Label,
    ) -> Result<(), LowerError> {
        self.m
            .load(M::T0, M::STATE, Regs::FENCE_FN_OFFSET, 8, false);
        self.m.cmp_imm(true, M::T0, 0);
        self.m.jump_if(Cc::Eq, other);
        let mut operands = 0;
        let mut argument = |register, operand| {
            if register == 0 {
                return Argument::Immediate(0);
            }
            operands |= operand;
            Argument::Value(integer(register))
        };
        let arguments = [
            argument(address, Regs::FENCE_ADDRESS),
            argument(asid, Regs::FENCE_ASID),
        ];
        self.call(
            Regs::FENCE_FN_OFFSET,
            &[
                Argument::Context,
                arguments[0],
                arguments[1],
                Argument::Immediate(operands),
            ],
        )
    }

    /// Leave for `pc` if `T0` is not 0.
    fn leave_if_changed(&mut self, pc: u64, count: u64) {
        let changed = self.cold(move |e| {
            e.m.imm(M::T0, pc);
            e.leave_changed(count);
            Ok(())
        });
        self.m.cmp_imm(true, M::T0, 0);
        self.m.jump_if(Cc::Ne, changed);
    }

    /// Branch to `other` if somebody can have written to a page with compiled
    /// instructions, or wants something from the hart, which can be a look at
    /// its code. Changes `T0` and `T1`.
    fn require_current_code(&mut self, other: Label) {
        // What the hart has loaded can tell it that the page is complete.
        self.m.partial_fence(true, false);
        self.m
            .load(M::T0, M::STATE, Regs::EXIT_REQUEST_PTR_OFFSET, 8, false);
        self.m.cmp_imm(true, M::T0, 0);
        self.m.jump_if(Cc::Eq, other);
        self.m.jump_if_word(M::T0, other);
        self.m
            .load(M::T0, M::STATE, Regs::CODE_EPOCH_PTR_OFFSET, 8, false);
        self.m.load(M::T0, M::T0, 0, 8, false);
        self.m
            .load(M::T1, M::STATE, Regs::CODE_EPOCH_OFFSET, 8, false);
        self.m.cmp(true, M::T0, M::T1);
        self.m.jump_if(Cc::Ne, other);
    }

    /// Account for a hint that the hart waits for another one. Branches to
    /// `other` when the wait takes long, so that the runtime can give the host
    /// thread away.
    fn count_hint(&mut self, other: Label) {
        let waits = self.options.exits.hart.waits;
        let retired = self.retirement(M::T0);
        self.m
            .load(M::T1, M::STATE, Regs::INSTRET_BASE_OFFSET, 8, false);
        self.m.alu(Alu::Add, true, M::T0, retired, M::T1);
        self.load_hart(M::T1);
        self.m.load(M::T2, M::T1, waits.last, 8, false);
        self.m.alu(Alu::Sub, true, M::T2, M::T0, M::T2);
        self.m.load(M::SPARE, M::T1, waits.hints, 4, false);
        self.m.cmp_imm(true, M::T2, i64::from(waits.loop_length));
        self.m.imm(M::T2, 0);
        self.m.select(Cc::Ugt, M::SPARE, M::T2, M::SPARE);
        self.m.alu_imm(Alu::Add, true, M::SPARE, M::SPARE, 1);
        self.m.cmp_imm(true, M::SPARE, i64::from(waits.limit));
        self.m.jump_if(Cc::Eq, other);
        self.m.store(M::SPARE, M::T1, waits.hints, 4);
        self.m.store(M::T0, M::T1, waits.last, 8);
        self.m.spin_hint();
    }

    /// Change `satp` and leave its old value in `T0`. The address of the hart is
    /// in `T1`. Branches to `other` unless the table of address spaces has the
    /// new value with the current access rules, or when machine mode uses the
    /// address space for its loads and stores.
    fn change_space(&mut self, change: RiscVCsrChange, other: Label) -> Result<(), LowerError> {
        const ENTRY_SHIFT: u32 = size_of::<RvAddressSpace>().trailing_zeros();
        let layout = self.options.exits.hart;
        if change.operation == RiscVCsrOperation::Swap {
            match self.csr_operand(change.operand, M::T2)? {
                Operand::Register(value) => self.m.mov(M::T2, value),
                Operand::Immediate(value) => self.m.imm(M::T2, value as u64),
            }
        } else {
            self.m.load(M::T0, M::T1, layout.satp, 8, false);
            let operand = self.csr_operand(change.operand, M::T2)?;
            let op = if change.operation == RiscVCsrOperation::Set {
                Alu::Or
            } else {
                Alu::AndNot
            };
            self.combine(op, M::T2, M::T0, operand);
        }

        // `RvAddressSpace::index`
        self.m
            .shift_imm(Shift::Shr, true, M::SPARE, M::T2, RV_ASID_SHIFT);
        self.m
            .alu_imm(Alu::And, true, M::SPARE, M::SPARE, RV_ASID_MASK as i64);
        self.m.cmp_imm(true, M::SPARE, 0);
        self.m.select(Cc::Ne, M::SPARE, M::SPARE, M::T2);
        self.m
            .alu_imm(Alu::And, true, M::SPARE, M::SPARE, RV_SPACES as i64 - 1);
        self.m
            .shift_imm(Shift::Shl, true, M::SPARE, M::SPARE, ENTRY_SHIFT);
        self.m.load(M::T0, M::STATE, Regs::SPACES_OFFSET, 8, false);
        self.m.alu(Alu::Add, true, M::SPARE, M::SPARE, M::T0);
        self.m
            .load(M::T0, M::SPARE, RvAddressSpace::SATP_OFFSET, 8, false);
        self.m.cmp(true, M::T0, M::T2);
        self.m.jump_if(Cc::Ne, other);

        // An entry has no rules with MPRV.
        self.m.load(M::T0, M::T1, layout.mstatus, 8, false);
        self.m.alu_imm(
            Alu::And,
            true,
            M::T0,
            M::T0,
            (ACCESS_RULES | MODIFY_PRIVILEGE) as i64,
        );
        self.m
            .load(M::T1, M::SPARE, RvAddressSpace::ACCESS_OFFSET, 8, false);
        self.m.cmp(true, M::T0, M::T1);
        self.m.jump_if(Cc::Ne, other);

        self.load_hart(M::T1);
        self.m.load(M::T0, M::T1, layout.satp, 8, false);
        self.m.store(M::T2, M::T1, layout.satp, 8);
        self.m.store(M::SPARE, M::STATE, Regs::SPACE_OFFSET, 8);
        Ok(())
    }

    /// Leave for `pc` in the address space at `RiscVGuestRegs::space` if the
    /// hart uses it now. Machine mode translates nothing and stays in the block.
    fn continue_in_space(&mut self, pc: u64, count: u64) {
        let used = self.cold(move |e| {
            e.load_fields(Mode::Supervisor);
            e.m.imm(M::T0, pc);
            e.leave_changed(count);
            Ok(())
        });
        self.m
            .load(M::T0, M::STATE, Regs::CSR_PRIVILEGE_OFFSET, 8, false);
        self.m.cmp_imm(true, M::T0, Mode::Machine.number() as i64);
        self.m.jump_if(Cc::Ne, used);
    }

    /// Set the counters that user and supervisor mode can read after a change of
    /// the counter enables. The address of the hart is in `T1`. Changes `T1`,
    /// `T2` and `SPARE`.
    fn publish_counter_enables(&mut self) {
        let layout = self.options.exits.hart;
        for (mode, restricts) in [(Mode::Supervisor, false), (Mode::User, true)] {
            self.m.load(M::T2, M::T1, layout.mcounteren, 8, false);
            if restricts {
                self.m.load(M::SPARE, M::T1, layout.scounteren, 8, false);
                self.m.alu(Alu::And, true, M::T2, M::T2, M::SPARE);
            }
            // The permission for `time` also admits the call that provides it.
            let distance = (Regs::COUNTER_TIME_CALL / Regs::COUNTER_TIME).trailing_zeros();
            self.m
                .alu_imm(Alu::And, true, M::SPARE, M::T2, Regs::COUNTER_TIME as i64);
            self.m
                .shift_imm(Shift::Shl, true, M::SPARE, M::SPARE, distance);
            self.m.alu(Alu::Or, true, M::T2, M::T2, M::SPARE);
            self.m
                .load(M::SPARE, M::STATE, Regs::PROVIDED_COUNTERS_OFFSET, 8, false);
            self.m.alu(Alu::And, true, M::T2, M::T2, M::SPARE);
            self.m.store(M::T2, M::STATE, mode.counters(), 8);
        }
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
    pub(super) fn load_hart(&mut self, dst: Gpr) {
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
    pub(super) fn require_no_interrupt(&mut self, other: Label) {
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
    /// when the change affects a translation in another way than through SUM, is
    /// not the one that the operand asks for, or can make an interrupt pending.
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
            let changed = self.m.new_label();
            let affected = if translating & PREVIOUS_PRIVILEGE == 0 {
                other
            } else {
                self.cold(move |e| {
                    e.m.test_imm(M::T2, translating & !PREVIOUS_PRIVILEGE);
                    e.m.jump_if(Cc::Ne, other);
                    e.require_stored_privilege(other);
                    e.m.jump(changed);
                    Ok(())
                })
            };
            self.m.test_imm(M::T2, translating);
            self.m.jump_if(Cc::Ne, affected);
            self.m.bind(changed);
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

    /// Branch to `other` unless `mstatus` just stores the new value of MPP, which
    /// is that in `T0` with the bits in `T2` inverted. MPRV is not among these.
    /// Changes `SPARE`.
    fn require_stored_privilege(&mut self, other: Label) {
        self.m.test_imm(M::T0, MODIFY_PRIVILEGE);
        self.m.jump_if(Cc::Ne, other);
        self.m.alu(Alu::Xor, true, M::SPARE, M::T0, M::T2);
        self.m.shift_imm(
            Shift::Shr,
            true,
            M::SPARE,
            M::SPARE,
            PREVIOUS_PRIVILEGE_POSITION,
        );
        self.m.alu_imm(Alu::And, true, M::SPARE, M::SPARE, 0b11);
        self.m.cmp_imm(true, M::SPARE, 0b10);
        self.m.jump_if(Cc::Eq, other);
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
