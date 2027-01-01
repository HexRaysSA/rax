//! Calls, exception returns, faults and accesses of devices within a burst of native
//! code.
//!
//! An instruction that [changes the exception level](changes_level) ends a region,
//! because the level selects the TLBs, the linked regions and the permissions.
//! Native code changes between EL0 and EL1 itself where it can, see
//! [`super::levels`]. The other changes need nothing from the dispatcher either: the
//! general-purpose and vector registers keep their values, and the burst ends at the
//! next timer deadline in any case. So a region lets the CPU change the level
//! ([`AArch64Cpu::jit_change_level_of_region`]), which provides what the regions at
//! the new level use, and branches to the target. If the code at the instruction has
//! no region, the burst does the same without it. A call that the embedder answers,
//! such as one of PSCI or the system call of a process, ends the burst.
//!
//! Native code also leaves at an access that it cannot make, because the page is
//! that of a device or not mapped. The interpreter makes it, and the burst goes
//! on after it or in the handler of its fault.

use super::callout::{CONTINUE, LEAVE};
use super::levels::{changes_level, is_call, is_supervisor_call};
use super::*;
use rax_smir::abi::aarch64::Aarch64GuestRegs;

/// What a burst does with an instruction that native code left to others.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Refusal {
    /// It ends before the instruction, or with its fault.
    EndsBurst,
    /// The interpreter executes the instruction, and the CPU takes the exception
    /// if it faults.
    IsExecuted,
    /// The interpreter executes the instruction. The burst ends with its fault.
    IsExecutedExceptFaults,
}

impl AArch64Cpu {
    /// Execute the instruction `word` at `pc`, which changes the exception level, and
    /// take the exception that it calls for. Of `registers`, it only uses and changes
    /// those that PSTATE selects, the flags and the PC.
    ///
    /// The result is another exit than [`CpuExit::Continue`] if the embedder has to
    /// answer the call. After an error, the state is that before the instruction.
    fn change_level(
        &mut self,
        registers: &mut Aarch64GuestRegs,
        word: u32,
        pc: u64,
    ) -> Result<CpuExit, ArmError> {
        use std::sync::atomic::Ordering;

        self.set_current_sp(registers.sp);
        self.nzcv = (registers.nzcv >> 28 & 0xf) as u8;
        self.pc = pc;
        self.last_instruction_size = 4;
        self.tbi_tag.store(0, Ordering::Relaxed);
        self.last_fault_level.store(0, Ordering::Relaxed);
        self.jit.multi_block_active = false;
        let branch_type = self.btype;
        let executed = self.complete_instruction(|cpu| {
            if is_call(word) {
                cpu.exec_exception_system(word)
            } else {
                cpu.exec_br_reg(word)
            }
        });
        let outcome = if self.jit.multi_block_user_mode {
            executed
        } else {
            executed.and_then(|exit| self.enter_called_level(exit, pc, branch_type))
        };
        self.jit.multi_block_active = true;
        registers.sp = match self.aarch32 {
            // R13 is one of the general-purpose registers, which are current here
            // and not in the CPU.
            Some(state) => registers.x[usize::from(state.sp_register())] & 0xffff_ffff,
            None => self.current_sp(),
        };
        registers.nzcv = u64::from(self.nzcv & 0xf) << 28;
        registers.pc = self.pc;
        outcome
    }

    /// Execute the instruction at the PC of `registers`, which is where native
    /// code stopped, if it changes the exception level. Of those of a process, it only
    /// executes `SVC`, which is an exit for the embedder.
    ///
    /// Returns `None` with nothing changed if the dispatcher has to execute the
    /// instruction. Otherwise it has retired, and the result tells whether the
    /// burst may go on at the new PC. An exit for the embedder is in
    /// `jit.fallback_exit`.
    pub(super) fn jit_change_level(&mut self, registers: &mut Aarch64GuestRegs) -> Option<bool> {
        let pc = registers.pc;
        let is_process = self.jit.multi_block_user_mode;
        let word = self.jit_peek_word(pc).filter(|&word| {
            if is_process {
                is_supervisor_call(word)
            } else {
                changes_level(word)
            }
        })?;
        self.check_instruction_entry(word).ok()?;
        let exit = self.change_level(registers, word, pc).ok()?;
        if !is_process {
            self.jit_want_levels();
        }
        self.jit_count(|stats| stats.level_changes += 1);
        if !matches!(exit, CpuExit::Continue) {
            self.jit.fallback_exit = Some(Ok(exit));
            self.jit.exit_pc = pc;
            return Some(false);
        }
        Some(!self.jit_poll_interrupts() && self.jit_state_allows_entry())
    }

    /// Execute the instruction `word` at `pc`, which changes the exception level, at
    /// the end of a region that has retired `retired` instructions before it.
    ///
    /// Returns what [`super::helper::rax_a64_instruction_helper`] returns. If native
    /// code continues, `registers` has what the regions at the new level use.
    pub(super) fn jit_change_level_of_region(
        &mut self,
        registers: &mut Aarch64GuestRegs,
        word: u32,
        pc: u64,
        retired: u64,
    ) -> u64 {
        // Native code that continues adds the instructions of the block itself.
        let counted = std::mem::replace(&mut registers.retired_count, retired);
        if self.jit.multi_block_user_mode || !self.jit.takes_exceptions {
            // An embedder handles the exceptions of its program. It gets the
            // instruction from the interpreter.
            registers.pc = pc;
            registers.exit_reason = Aarch64GuestRegs::EXIT_REASON_FRONTIER;
            return LEAVE;
        }

        self.jit_count(|stats| stats.count_helped(word));
        // The burst counts the instructions of the region when it ends.
        let counts = (self.insn_count, self.cycle_count);
        let outcome = self.change_level(registers, word, pc);
        (self.insn_count, self.cycle_count) = counts;
        let completes = !matches!(outcome, Err(_) | Ok(CpuExit::Undefined(_)));
        registers.retired_count = retired.saturating_add(u64::from(completes));
        registers.exit_reason = Aarch64GuestRegs::EXIT_REASON_FALLBACK_BAIL;
        if !matches!(outcome, Ok(CpuExit::Continue)) {
            self.jit.fallback_exit = Some(outcome);
            self.jit.exit_pc = pc;
            return LEAVE;
        }

        self.jit_help_level_change();
        if !self.region_may_continue(false) || !self.jit_state_allows_entry() {
            return LEAVE;
        }
        self.jit_provide_for_level(registers);
        self.jit_open_levels();
        if self.btype != 0 {
            // Native code only branches to regions for no branch type here. The burst
            // finds the one for this type.
            registers.exit_reason = Aarch64GuestRegs::EXIT_REASON_FRONTIER;
            return LEAVE;
        }
        let mode = self.jit_mode_tag();
        let (el, with_fp) = (self.current_el, self.jit.native_fp);
        registers.jump_table_ptr = self.jit.links.address(el, with_fp, mode, self.pc_bounds);
        registers.retired_count = counted;
        CONTINUE
    }

    /// Finish the instruction at the PC of `registers`, at which native code
    /// left. It has faulted if `jit.fallback_exit` has a fault. Otherwise native
    /// code has refused it, and the interpreter executes it.
    ///
    /// Returns `None` if the burst ends with the outcome in `jit.fallback_exit`.
    /// Otherwise the instruction was attempted, and the result tells whether the
    /// burst may go on at the new PC. `with_fp` tells whether `registers` has
    /// the vector registers.
    pub(super) fn jit_finish_refused(
        &mut self,
        registers: &mut Aarch64GuestRegs,
        with_fp: bool,
        refusal: Refusal,
    ) -> Option<bool> {
        self.jit_publish_with_fp(registers, with_fp);
        let timers = self.timer_controls();
        let outcome = match self.jit.fallback_exit.take() {
            Some(outcome) => outcome,
            None => {
                let pc = self.pc;
                self.jit.executed.insert(pc);
                self.jit.exit_pc = pc;
                let outcome = self.interpret_callout(0);
                self.tlb_insert_missed_pages();
                if matches!(outcome, Ok(CpuExit::Continue)) {
                    self.insn_count = self.insn_count.wrapping_add(1);
                    self.cycle_count = self.cycle_count.wrapping_add(1);
                }
                outcome
            }
        };
        let outcome = match outcome {
            Err(fault) if refusal == Refusal::IsExecuted => {
                self.jit_count(|stats| stats.level_changes += 1);
                self.deliver_fault(fault)
            }
            outcome => outcome,
        };
        self.load_native_registers(registers, with_fp);
        if !matches!(outcome, Ok(CpuExit::Continue)) {
            self.jit.fallback_exit = Some(outcome);
            return None;
        }
        Some(
            self.timer_controls() == timers
                && self.region_may_continue(false)
                && self.jit_state_allows_entry(),
        )
    }
}
