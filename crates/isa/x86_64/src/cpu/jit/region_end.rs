//! Instructions between two regions of a chain: far transfers, system calls,
//! software interrupts, INS and OUTS, and instructions that native code has
//! refused, most of them because of a fault.
//!
//! No region contains one of the former. The code behind it can be in another
//! segment, at another privilege level and of another default size, or the owner
//! of the CPU has to transfer a string element first. The functions of their
//! [`Operation`] execute them, and the interpreter executes the refused ones. The
//! guest gets the exception of either, and the chain goes on with the regions of
//! the new state.
//!
//! `privilege_transfer` contains the system calls of 64-bit kernels, which are
//! too frequent for this.

use rax_smir::abi::x86_64::GuestRegs;

use super::chain::LoadedState;
use crate::cpu::operation::Operation;
use crate::cpu::{DecodeCacheEntry, X86_64Vcpu};

impl Operation {
    /// Whether the instruction is in no region.
    ///
    /// HLT is none, because its CPU has to wait in the run loop, and regions
    /// contain INTO.
    pub(super) fn runs_between_regions(&self) -> bool {
        self.transfers_string()
            || matches!(
                self,
                Self::TransferFar { .. }
                    | Self::ReturnFar { .. }
                    | Self::ReturnFromInterrupt { .. }
                    | Self::Interrupt { .. }
                    | Self::Breakpoint
                    | Self::DebugTrap
                    | Self::SystemCall
                    | Self::SystemReturn { .. }
                    | Self::SystemEnter
                    | Self::SystemExit { .. }
            )
    }

    /// Whether the instruction is INS or OUTS.
    fn transfers_string(&self) -> bool {
        matches!(self, Self::StringInput(_) | Self::StringOutput(_))
    }
}

/// Whether an instruction can concern vector, mask, MMX or x87 registers. All
/// others are one-byte opcodes.
fn has_extended_operands(instruction: &DecodeCacheEntry) -> bool {
    const ESCAPES: [u8; 6] = [0x0F, 0x62, 0x8F, 0x9B, 0xC4, 0xC5];
    let opcode = instruction.opcode;
    ESCAPES.contains(&opcode) || matches!(opcode, 0xD8..=0xDF)
}

impl X86_64Vcpu {
    /// Execute the instruction at `gr.exit_pc` if no region contains it or if
    /// native code has refused it, and take the guest to the handler of its fault.
    /// Returns false if it is another instruction.
    ///
    /// The chain has to end if the instruction has an exit for the owner of the
    /// CPU, or a fault for the run loop: the embedder of a user process gets its
    /// faults, and the guest can have no handler. Otherwise the regions of the new
    /// state can follow. They load the registers that `loaded` does not name any
    /// more.
    pub(super) fn jit_run_region_end(
        &mut self,
        gr: &mut GuestRegs,
        loaded: &mut LoadedState,
        is_refused: bool,
    ) -> bool {
        let guest_pc = gr.exit_pc;
        self.regs.rip = guest_pc;
        let decoded = self.decode_cached();
        let operation = decoded
            .as_ref()
            .and_then(|instruction| Operation::decode(self, instruction))
            .filter(|(operation, _)| operation.runs_between_regions());
        if operation.is_none() {
            let is_unreadable = decoded.is_none() && self.fetch().is_err();
            // Most of the instructions with which no region can start are
            // undefined. The compiler has tried it already.
            let has_no_region = self.jit_ineligible_unchanged(self.jit_cache_key(guest_pc));
            if !is_refused && !is_unreadable && !has_no_region {
                return false;
            }
        }

        let is_extended = operation.is_none() && decoded.as_ref().is_none_or(has_extended_operands);
        let extended = if is_extended {
            *loaded
        } else {
            LoadedState::default()
        };
        let system = std::mem::take(&mut loaded.system);
        self.store_registers(gr, LoadedState { system, ..extended });
        self.sregs.fs.base = gr.fs_base;
        self.store_chain_state(gr);
        let has_shadow = self.interrupt_inhibit;
        let retired = self.insn_count;

        self.jit_count_callout(guest_pc);
        // This also ends an interrupt shadow.
        let result = match (&operation, &decoded) {
            (Some((operation, length)), _) => self.step_operation(operation, *length),
            (None, Some(instruction)) => self.step_decoded(instruction),
            (None, None) => self.step(),
        };
        let exit = match result {
            Ok(exit) => exit,
            Err(error) => {
                if !self.jit_deliver_fault(&error) {
                    self.jit_fault = Some(error);
                    self.interrupt_inhibit = has_shadow;
                }
                None
            }
        };
        let is_transfer = operation.is_some_and(|(operation, _)| operation.transfers_string());
        if is_transfer && exit.is_some() {
            // The owner of the CPU has to transfer the element, which ends the
            // chain. INS and OUTS have changed only general registers.
            gr.retired_count = self.insn_count;
            gr.exit_pc = self.regs.rip;
            self.load_general_registers(gr);
            self.load_interrupt_shadow(gr);
            self.jit_callout_exit = exit;
            return true;
        }
        self.materialize_flags();
        if self.insn_count == retired && exit.is_none() && !self.jit_has_fault() {
            // The guest has received an exception.
            self.exception_entries = self.exception_entries.wrapping_add(1);
        }
        if is_extended {
            *loaded = LoadedState::default();
        }
        self.load_chain_state(gr);
        gr.exit_pc = self.regs.rip;
        if self.jit_has_fault() {
            // The fault of a user process sets RF, which native code has not.
            gr.stack_flags_rflags = self.regs.rflags;
            gr.stack_flags_rflags_valid = 1;
        }
        self.jit_callout_exit = exit;
        true
    }
}
