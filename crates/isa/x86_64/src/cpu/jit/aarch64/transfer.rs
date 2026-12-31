//! Frequent instructions that the runtime runs without the interpreter: system
//! calls, returns to another privilege level, long copies, and time stamps.
//!
//! They read and change a few registers. Only these pass between native code
//! and the vCPU here. `callout` moves the whole state and decodes the
//! instruction, which takes several times as long.

use rax_core::timing;
use rax_smir::abi::aarch64::Aarch64GuestRegs;
use rax_smir::abi::aarch64::x86_guest::rflags_from_regs;
use rax_smir::lower::aarch64::{
    X86_CALLOUT_ADDRESS_SHIFT, X86_CALLOUT_IRET, X86_CALLOUT_MOVS, X86_CALLOUT_RDTSC,
    X86_CALLOUT_RDTSCP, X86_CALLOUT_SEGMENT_FS, X86_CALLOUT_SEGMENT_GS, X86_CALLOUT_SEGMENT_SHIFT,
    X86_CALLOUT_SIZE_SHIFT, X86_CALLOUT_STOS, X86_CALLOUT_SYSCALL, X86_CALLOUT_SYSRET,
};

use super::context::NativeContext;
use crate::cpu::X86_64Vcpu;
use crate::execute::string::StringAddressSize;
use crate::execute::string::blocks::{RepeatedString, StringRegisters, StringSource};
use crate::execute::{control, system};
use crate::flags;

/// Number of bytes of SYSCALL.
const SYSCALL_LENGTH: u64 = 2;

impl X86_64Vcpu {
    /// Run the instruction at `guest_pc` that `info` names and end the region
    /// behind it, as [`X86A64Callout`] does. Returns false without an effect if
    /// `info` names none or if the instruction needs the interpreter, which
    /// delivers its exceptions.
    ///
    /// [`X86A64Callout`]: rax_smir::lower::aarch64::X86A64Callout
    pub(super) fn jit_transfer(
        &mut self,
        context: &mut NativeContext,
        guest_pc: u64,
        info: u64,
    ) -> bool {
        const NAMES: u64 = X86_CALLOUT_SYSCALL | X86_CALLOUT_SYSRET | X86_CALLOUT_IRET;
        let name = info & NAMES;
        // The embedder of a user process gets its system calls.
        if name == 0 || self.user_mode_enabled() || self.jit_has_requests() {
            return false;
        }
        self.jit_import_system(context);

        let values = &context.regs.x;
        let number = values[0];
        self.regs.rcx = values[1];
        self.regs.rsp = values[4];
        self.regs.r11 = values[11];
        self.regs.rflags = rflags_from_regs(&context.regs, context.regs.x86_flags_shadow);
        let completed = match name {
            X86_CALLOUT_SYSCALL if system::has_syscall(self) => {
                system::trace_process_creation(number, guest_pc);
                system::enter_system_call(self, guest_pc.wrapping_add(SYSCALL_LENGTH));
                true
            }
            X86_CALLOUT_SYSRET if system::has_syscall(self) => {
                system::return_from_system_call(self, true)
            }
            X86_CALLOUT_IRET => {
                self.jit_populate_interrupt_return(values[4]);
                let from_supervisor = self.cpl() == 0;
                let completed = control::try_iretq(self);
                if completed && from_supervisor {
                    self.jit_remember_interrupt_return(context);
                }
                completed
            }
            _ => false,
        };
        if !completed {
            return false;
        }
        #[cfg(test)]
        {
            self.jit_host.level_changes += 1;
        }

        self.attempted_rip = guest_pc;
        self.interrupt_inhibit = false;
        self.insn_count = context.regs.x[27].wrapping_add(1);
        // IRET may have marked a descriptor on a code page as accessed.
        self.drain_smc();
        let regs = &mut context.regs;
        regs.x[1] = self.regs.rcx;
        regs.x[4] = self.regs.rsp;
        regs.x[11] = self.regs.r11;
        regs.x[27] = self.insn_count;
        regs.pc = self.regs.rip;
        regs.exit_reason = Aarch64GuestRegs::EXIT_REASON_FRONTIER;
        self.jit_export_environment(context);

        // The instruction may have set TF.
        let epoch = self
            .jit_chain_epoch_after(context.jumps.epoch())
            .filter(|_| !self.jit_disabled_for_debugger());
        context.ext.continuation = epoch
            .and_then(|epoch| self.jit_continue_natively(context, epoch))
            .unwrap_or(0);
        true
    }

    /// Complete the RDTSC or RDTSCP that `info` names. Returns false if it names
    /// none or if the interpreter has to do more than to read the time.
    ///
    /// Native code cannot read the time itself: the guest clock is the monotonic
    /// clock of the host system, which adjusts its relation to the counter of the
    /// CPU while a guest runs.
    pub(super) fn jit_read_time_stamp(&mut self, context: &mut NativeContext, info: u64) -> bool {
        if info & (X86_CALLOUT_RDTSC | X86_CALLOUT_RDTSCP) == 0
            || !system::may_read_time_stamp(self)
            || self.jit_has_requests()
        {
            return false;
        }
        #[cfg(test)]
        {
            self.jit_host.time_stamps += 1;
        }
        if timing::counts_retirement() {
            self.insn_count = context.regs.x[27];
            self.jit_record_retirement(context);
        }
        let time_stamp = self.tsc();
        let values = &mut context.regs.x;
        values[0] = time_stamp & 0xFFFF_FFFF;
        values[2] = time_stamp >> 32;
        if info & X86_CALLOUT_RDTSCP != 0 {
            values[1] = u64::from(self.tsc_aux);
        }
        true
    }

    /// The REP MOVS or REP STOS that `info` names.
    fn jit_repeated_string(
        &self,
        context: &NativeContext,
        info: u64,
    ) -> Option<(RepeatedString, StringRegisters)> {
        let NativeContext { regs, ext, .. } = context;
        let base_of = |segment: u64| match segment {
            0 => 0,
            X86_CALLOUT_SEGMENT_FS => regs.x86_fs_base,
            X86_CALLOUT_SEGMENT_GS => regs.x86_gs_base,
            other => ext.segment_bases[(other - 1) as usize & 3],
        };
        let source = if info & X86_CALLOUT_MOVS != 0 {
            StringSource::Segment(base_of(info >> X86_CALLOUT_SEGMENT_SHIFT & 7))
        } else if info & X86_CALLOUT_STOS != 0 {
            StringSource::Accumulator(regs.x[0])
        } else {
            return None;
        };
        let string = RepeatedString {
            size: 1 << (info >> X86_CALLOUT_SIZE_SHIFT & 3),
            addresses: match info >> X86_CALLOUT_ADDRESS_SHIFT & 3 {
                0 => StringAddressSize::Addr16,
                1 => StringAddressSize::Addr32,
                _ => StringAddressSize::Addr64,
            },
            is_down: regs.x86_flags_shadow & flags::bits::DF != 0,
            source,
            destination_base: if self.sregs.cs.l {
                0
            } else {
                ext.segment_bases[0]
            },
        };
        let registers = StringRegisters {
            source: regs.x[6],
            destination: regs.x[7],
            count: regs.x[1],
        };
        Some((string, registers))
    }

    /// Complete the REP MOVS or REP STOS that `info` names. Returns false if it
    /// names none or if the interpreter has to go on with the next element,
    /// which faults, is in a device or changes code.
    pub(super) fn jit_copy_block(&mut self, context: &mut NativeContext, info: u64) -> bool {
        let Some((string, first)) = self.jit_repeated_string(context, info) else {
            return false;
        };
        if self.mmu.mem_rec_on() || self.jit_has_requests() {
            return false;
        }
        #[cfg(test)]
        {
            self.jit_host.string_calls += 1;
        }
        let mut registers = first;
        let result = self.run_string_blocks(&string, &mut registers);
        // Elements in front of a fault are complete.
        let values = &mut context.regs.x;
        values[1] = registers.count;
        values[6] = registers.source;
        values[7] = registers.destination;
        // The copy ends in front of the first page with code of this CPU, so the
        // interpreter still decodes the instruction that native code has begun.
        debug_assert!(!self.mmu.has_smc_dirty());
        let completed = result.is_ok() && string.elements_left(&registers) == 0;
        if completed {
            // Native code moves and stores within pages that have an entry. The
            // next call then begins at least one page later.
            for element in [first, string.last_element(&registers)] {
                let (source, destination) = self.string_operands(&string, &element);
                if let Some(source) = source {
                    self.jit_populate_read_tlb(source);
                }
                self.jit_populate_write_tlb(destination);
            }
        }
        completed
    }

    /// Whether another CPU or a store has changed something that `callout`
    /// handles first.
    fn jit_has_requests(&self) -> bool {
        self.kick.is_pending() || self.mmu.has_smc_dirty()
    }
}
