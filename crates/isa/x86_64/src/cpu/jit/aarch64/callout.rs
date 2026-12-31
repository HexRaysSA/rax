//! Interpreter call for one instruction in the middle of a native region.

use std::time::Instant;

use rax_core::timing;
use rax_smir::abi::aarch64::Aarch64GuestRegs;
use rax_smir::lower::aarch64::{
    X86_CALLOUT_DECODED, X86_CALLOUT_HAS_ALTERNATIVE, X86_CALLOUT_NO_SUCCESSOR,
    X86_CALLOUT_PLANNED, X86_CALLOUT_READ_MISS, X86_CALLOUT_WRITE_MISS, X86A64Callout,
};

use super::context::{NativeContext, running};
use super::decoded::{DecodedCall, Scope};
use super::jump_cache::ChainEpoch;
use super::stats::CalloutCause;
use crate::cpu::X86_64Vcpu;

/// Results of [`X86A64Callout`].
const LEAVE: u64 = 0;
const NEXT: u64 = 1;
const ALTERNATIVE: u64 = 2;

const _: X86A64Callout = rax_x86_a64_callout;

/// State that native code relies on without checking it. A region ends behind
/// an instruction that changes it.
///
/// A load of a data segment changes it only if the region was compiled for flat
/// segments, or if the size of the stack changes. Native code reads the bases and
/// the selectors where it needs them, and `jit_export_environment` writes them.
#[derive(PartialEq, Eq)]
struct Environment {
    /// Mode, privilege, code segment, address space and code pages.
    epoch: Option<ChainEpoch>,
    control: [u64; 4],
}

impl Environment {
    fn of(cpu: &X86_64Vcpu, epoch: Option<ChainEpoch>) -> Self {
        let sregs = &cpu.sregs;
        Self {
            epoch,
            control: [sregs.cr0, sregs.cr3, sregs.cr4, sregs.efer],
        }
    }
}

/// An instruction that native code hands to the runtime.
struct Callout<'a> {
    guest_pc: u64,
    /// The guest PCs at which the region can go on: the next one, and another
    /// one if the instruction can branch.
    successors: [Option<u64>; 2],
    /// `X86_CALLOUT_*` bits.
    info: u64,
    /// Address of an operand that missed the fast TLB.
    missed: Option<u64>,
    /// The instruction, if it has no native form.
    decoded: Option<&'a DecodedCall>,
}

/// Runs one instruction through the interpreter; see [`X86A64Callout`].
///
/// # Safety
///
/// `state` is the register state in the [`NativeContext`] of a region that this
/// thread is running.
pub(super) unsafe extern "C" fn rax_x86_a64_callout(
    state: *mut Aarch64GuestRegs,
    guest_pc: u64,
    next_pc: u64,
    alternative_pc: u64,
    info: u64,
    address: u64,
) -> u64 {
    // SAFETY: see the function contract.
    let (cpu, context) = unsafe { running(state) };
    let alternative = (info & X86_CALLOUT_HAS_ALTERNATIVE != 0).then_some(alternative_pc);
    let next = (info & X86_CALLOUT_NO_SUCCESSOR == 0).then_some(next_pc);
    let has_missed = info & (X86_CALLOUT_WRITE_MISS | X86_CALLOUT_READ_MISS) != 0;
    let missed = has_missed.then_some(address);
    if !cpu.jit_may_call_interpreter(missed) {
        cpu.jit_count_interpreter_call();
        return cpu.jit_decline_callout(context, guest_pc);
    }
    let callout = Callout {
        guest_pc,
        successors: [next, alternative],
        info,
        missed,
        // SAFETY: the address is that of an instruction which the region with
        // the call owns. The region lives until native code has returned.
        decoded: (info & X86_CALLOUT_DECODED != 0)
            .then(|| unsafe { &*(address as *const DecodedCall) }),
    };
    let result = if cpu.jit_host.stats.is_some() {
        cpu.jit_measure_callout(context, &callout)
    } else {
        cpu.jit_complete_callout(context, &callout).0
    };
    if result != LEAVE
        && let Some(address) = missed
    {
        if info & X86_CALLOUT_WRITE_MISS != 0 {
            cpu.jit_populate_write_tlb(address);
        } else {
            cpu.jit_populate_read_tlb(address);
        }
    }
    result
}

impl X86_64Vcpu {
    /// Count an instruction that native code hands to the interpreter.
    #[inline(always)]
    fn jit_count_interpreter_call(&mut self) {
        #[cfg(test)]
        {
            self.jit_host.interpreter_calls += 1;
        }
    }

    /// Run an instruction through a function of the runtime or the interpreter.
    fn jit_complete_callout(
        &mut self,
        context: &mut NativeContext,
        callout: &Callout<'_>,
    ) -> (u64, CalloutCause) {
        let &Callout { guest_pc, info, .. } = callout;
        if self.jit_transfer(context, guest_pc, info) {
            return (LEAVE, CalloutCause::Runtime);
        }
        if self.jit_copy_block(context, info) || self.jit_read_time_stamp(context, info) {
            return (NEXT, CalloutCause::Runtime);
        }
        let cause = if callout.decoded.is_some() {
            CalloutCause::Runtime
        } else {
            self.jit_count_interpreter_call();
            if info & X86_CALLOUT_PLANNED != 0 {
                CalloutCause::Planned
            } else {
                CalloutCause::Operand
            }
        };
        (self.jit_callout(context, callout), cause)
    }

    /// [`Self::jit_complete_callout`] for a CPU with counters.
    #[cold]
    fn jit_measure_callout(&mut self, context: &mut NativeContext, callout: &Callout<'_>) -> u64 {
        let name = self.jit_name_instruction(callout.guest_pc);
        let started = Instant::now();
        let (result, cause) = self.jit_complete_callout(context, callout);
        if let Some(stats) = &mut self.jit_host.stats {
            stats.count_callout(cause, name, result == LEAVE, started.elapsed());
        }
        result
    }

    /// End the region in front of the instruction at `guest_pc`.
    fn jit_decline_callout(&mut self, context: &mut NativeContext, guest_pc: u64) -> u64 {
        self.jit_import_state(context);
        self.regs.rip = guest_pc;
        self.insn_count = context.regs.x[27];
        self.jit_leave_callout(context, Aarch64GuestRegs::EXIT_REASON_FALLBACK_BAIL)
    }

    /// Run the instruction through the function of its operation, or through the
    /// interpreter, which fetches and decodes it if it is not in `callout`.
    fn jit_callout(&mut self, context: &mut NativeContext, callout: &Callout<'_>) -> u64 {
        let &Callout {
            guest_pc,
            successors: [next_pc, alternative_pc],
            missed,
            decoded,
            ..
        } = callout;
        let scope = decoded.map_or(Scope::Everything, DecodedCall::scope);
        let (has_vectors, has_environment) = match scope {
            Scope::General => (false, false),
            Scope::Extended => (true, false),
            Scope::Environment => (false, true),
            Scope::Everything => (true, true),
        };
        if has_vectors {
            self.jit_import_state(context);
        } else {
            self.jit_import_registers(context);
        }
        self.regs.rip = guest_pc;
        self.insn_count = context.regs.x[27];

        // A store of this region or another CPU may have changed the code.
        let generation = self.jit_host.code_generation;
        self.drain_smc();
        if self.jit_host.code_generation != generation {
            return self.jit_leave_callout(context, Aarch64GuestRegs::EXIT_REASON_FRONTIER);
        }
        if timing::counts_retirement() {
            // The instruction may read the time, directly or from a device.
            self.jit_record_retirement(context);
        }

        // The region was entered in this epoch.
        let entered = context.jumps.epoch();
        let before = has_environment.then(|| Environment::of(self, entered));
        let protection_keys = self.pkru;
        let count = self.insn_count;
        let undo = self.jit_prepare_undo(missed);
        let has_shadow = self.interrupt_inhibit;
        let result = match decoded {
            Some(call) => call.step(self),
            None => self.step(),
        };
        self.materialize_flags();
        match result {
            Ok(None) => {}
            Ok(Some(exit)) => {
                self.jit_callout_exit = Some(exit);
                return self.jit_leave_callout(context, Aarch64GuestRegs::EXIT_REASON_FRONTIER);
            }
            Err(error) => {
                let undelivered = if let Some(undo) = undo {
                    self.jit_undo(undo);
                    true
                } else if self.jit_deliver_fault(&error) {
                    false
                } else {
                    self.jit_fault = Some(error);
                    true
                };
                if undelivered {
                    // The run loop still has to attempt the instruction.
                    self.interrupt_inhibit = has_shadow;
                    return self
                        .jit_leave_callout(context, Aarch64GuestRegs::EXIT_REASON_FALLBACK_BAIL);
                }
            }
        }
        if self.insn_count == count {
            // The guest has received an exception, which uses up the budget of
            // the run like an instruction. The next region reads the budget.
            self.exception_entries = self.exception_entries.wrapping_add(1);
            context.regs.charge_x86_retirement();
        }
        self.drain_smc();

        let successor = if next_pc == Some(self.regs.rip) {
            NEXT
        } else if alternative_pc == Some(self.regs.rip) {
            ALTERNATIVE
        } else {
            LEAVE
        };
        // The epoch includes whether MXCSR masks all exceptions.
        let epoch = self.jit_chain_epoch();
        let unchanged = self.insn_count == count.wrapping_add(1)
            && match before {
                Some(before) => Environment::of(self, epoch) == before,
                None => epoch == entered,
            };
        // For example if the instruction has set TF.
        let must_interpret = self.has_open_interrupt_window()
            || self.jit_disabled_for_debugger()
            || self.must_report();
        if successor == LEAVE || !unchanged || must_interpret {
            self.jit_leave_callout(context, Aarch64GuestRegs::EXIT_REASON_FRONTIER);
            if let Some(epoch) = epoch.filter(|_| !must_interpret) {
                context.ext.continuation = self.jit_continue_natively(context, epoch).unwrap_or(0);
            }
            return LEAVE;
        }
        // Native code counts the instruction.
        context.regs.x[27] = count;
        // Native code loads what it had in host registers. Without `has_vectors`,
        // the vector state is still where it was.
        self.jit_export_registers(context);
        if has_vectors && context.ext.vectors_live != 0 {
            context.ext.vectors_active = 1;
            self.jit_export_vectors(context);
        }
        if has_environment || self.pkru != protection_keys {
            self.jit_export_environment(context);
            self.jit_prepare_levels(context);
        }
        if self.interrupt_inhibit {
            // For example behind MOV SS, for the next instruction.
            context.ext.interrupt_shadow = self.insn_count;
        }
        if self.kick.is_pending() {
            // The instruction can have raised an interrupt.
            context.regs.end_x86_slice();
        }
        successor
    }

    /// End the region with the current state of the vCPU. The vector state stays
    /// in `context` if it is there.
    fn jit_leave_callout(&mut self, context: &mut NativeContext, reason: u64) -> u64 {
        context.regs.pc = self.regs.rip;
        context.regs.exit_reason = reason;
        context.regs.x[27] = self.insn_count;
        context.ext.continuation = 0;
        self.jit_export_registers(context);
        self.jit_export_environment(context);
        LEAVE
    }

    /// Entry of the region at RIP for native code that an instruction has taken
    /// to another mode, privilege level or address, as system calls and returns
    /// from interrupts do. `epoch` is the current environment. `None` if the
    /// dispatcher has something to do first.
    pub(super) fn jit_continue_natively(
        &mut self,
        context: &mut NativeContext,
        epoch: ChainEpoch,
    ) -> Option<u64> {
        let is_verified = self.jit_host.write_log.is_some();
        if self.halted || self.has_open_interrupt_window() || is_verified {
            return None;
        }
        self.jit_continue_at(context, epoch, self.regs.rip)
    }

    /// Advance the retirement clock to the instruction count of the vCPU.
    pub(super) fn jit_record_retirement(&mut self, context: &mut NativeContext) {
        let retired = self.insn_count.wrapping_sub(context.entry_count);
        timing::record_retirement(retired.wrapping_sub(context.recorded));
        context.recorded = retired;
    }
}
