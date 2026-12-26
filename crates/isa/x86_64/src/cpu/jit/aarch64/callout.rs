//! Interpreter call for one instruction in the middle of a native region.

use rax_core::error::Error;
use rax_core::timing;
use rax_smir::abi::aarch64::Aarch64GuestRegs;
use rax_smir::lower::aarch64::{
    X86_CALLOUT_HAS_ALTERNATIVE, X86_CALLOUT_NO_SUCCESSOR, X86_CALLOUT_PLANNED,
    X86_CALLOUT_READ_MISS, X86_CALLOUT_VECTORS, X86_CALLOUT_WRITE_MISS, X86A64Callout,
};

use super::context::{NativeContext, running};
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
#[derive(PartialEq, Eq)]
struct Environment {
    /// Mode, privilege, address space and code pages.
    epoch: Option<ChainEpoch>,
    control: [u64; 4],
    segments: [(u64, u32, u16); 4],
}

impl Environment {
    fn of(cpu: &X86_64Vcpu, epoch: Option<ChainEpoch>) -> Self {
        let sregs = &cpu.sregs;
        let segment =
            |segment: &rax_state::x86_64::Segment| (segment.base, segment.limit, segment.selector);
        Self {
            epoch,
            control: [sregs.cr0, sregs.cr3, sregs.cr4, sregs.efer],
            segments: [
                segment(&sregs.cs),
                segment(&sregs.ss),
                segment(&sregs.ds),
                segment(&sregs.es),
            ],
        }
    }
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
    let measured = cpu
        .jit_timer()
        .map(|_| cpu.jit_name_instruction(guest_pc))
        .zip(cpu.jit_timer());
    let (result, cause) = if cpu.jit_transfer(context, guest_pc, info) {
        (LEAVE, CalloutCause::Runtime)
    } else if cpu.jit_copy_block(context, info) {
        (NEXT, CalloutCause::Runtime)
    } else {
        cpu.jit_count_interpreter_call();
        let vectors = info & X86_CALLOUT_VECTORS != 0;
        let result = cpu.jit_callout(context, guest_pc, [next, alternative], vectors, missed);
        if info & X86_CALLOUT_PLANNED != 0 {
            (result, CalloutCause::Planned)
        } else {
            (result, CalloutCause::Operand)
        }
    };
    if let (Some((insn, started)), Some(stats)) = (measured, &mut cpu.jit_host.stats) {
        stats.count_callout(cause, insn, result == LEAVE, started.elapsed());
    }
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

    /// End the region in front of the instruction at `guest_pc`.
    fn jit_decline_callout(&mut self, context: &mut NativeContext, guest_pc: u64) -> u64 {
        self.jit_import_state(context);
        self.regs.rip = guest_pc;
        self.insn_count = context.regs.x[27];
        self.jit_leave_callout(context, Aarch64GuestRegs::EXIT_REASON_FALLBACK_BAIL)
    }

    /// Run the instruction at `guest_pc`, behind which the region goes on at one
    /// of `successors`. It needs the vector state there if `vectors` is set.
    /// `missed` is the address of an operand that missed the fast TLB.
    fn jit_callout(
        &mut self,
        context: &mut NativeContext,
        guest_pc: u64,
        [next_pc, alternative_pc]: [Option<u64>; 2],
        vectors: bool,
        missed: Option<u64>,
    ) -> u64 {
        self.jit_import_state(context);
        self.regs.rip = guest_pc;
        self.insn_count = context.regs.x[27];

        // A store of this region or another CPU may have changed the code.
        let generation = self.jit_host.code_generation;
        self.drain_smc();
        if self.jit_host.code_generation != generation {
            return self.jit_leave_callout(context, Aarch64GuestRegs::EXIT_REASON_FRONTIER);
        }
        if timing::retired_counter().is_some() {
            // The instruction may read the time, directly or from a device.
            self.jit_record_retirement(context);
        }

        // The region was entered in this epoch.
        let before = Environment::of(self, context.jumps.epoch());
        let count = self.insn_count;
        let undo = self.jit_prepare_undo(missed);
        let result = self.step();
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
                } else if self.jit_deliver_page_fault(&error) {
                    false
                } else {
                    self.jit_host.fault = Some(error);
                    true
                };
                if undelivered {
                    return self
                        .jit_leave_callout(context, Aarch64GuestRegs::EXIT_REASON_FALLBACK_BAIL);
                }
            }
        }
        if self.insn_count == count {
            // The guest has received an exception, which uses up the budget of
            // the run like an instruction. The next region reads the budget.
            self.exception_entries = self.exception_entries.wrapping_add(1);
            let budget = &mut context.regs.retirement_budget;
            *budget = budget.wrapping_sub(1);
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
        let unchanged =
            self.insn_count == count.wrapping_add(1) && Environment::of(self, epoch) == before;
        // For example after MOV SS or if the instruction has set TF.
        let must_interpret = self.interrupt_inhibit
            || self.jit_disabled_for_debugger()
            || self.user_trap_pending().is_some();
        if successor == LEAVE || !unchanged || must_interpret {
            self.jit_leave_callout(context, Aarch64GuestRegs::EXIT_REASON_FRONTIER);
            if let Some(epoch) = epoch.filter(|_| !must_interpret) {
                context.ext.continuation = self.jit_continue_natively(context, epoch).unwrap_or(0);
            }
            return LEAVE;
        }
        // Native code counts the instruction.
        context.regs.x[27] = count;
        self.jit_export_state(context, vectors);
        successor
    }

    /// Take the guest to its page fault handler, as the run loop does. Returns
    /// false if the run loop has to handle `error`, which includes a failed
    /// delivery: another attempt has the same result.
    pub(in crate::cpu::jit) fn jit_deliver_page_fault(&mut self, error: &Error) -> bool {
        let Error::PageFault { vaddr, error_code } = *error else {
            return false;
        };
        if self.user_mode_enabled() {
            // The embedder gets the fault.
            return false;
        }
        let cr2 = self.sregs.cr2;
        let delivered = self.inject_page_fault(vaddr, error_code).is_ok();
        if !delivered {
            self.sregs.cr2 = cr2;
        }
        delivered
    }

    /// End the region with the current state of the vCPU.
    fn jit_leave_callout(&mut self, context: &mut NativeContext, reason: u64) -> u64 {
        context.regs.pc = self.regs.rip;
        context.regs.exit_reason = reason;
        context.regs.x[27] = self.insn_count;
        context.ext.continuation = 0;
        self.jit_export_state(context, false);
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
        if self.halted || self.irq_window_requested || self.jit_host.write_log.is_some() {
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
