//! Instructions between two regions of a chain: far transfers, system calls,
//! software interrupts, and INS and OUTS.
//!
//! No region contains one of them. The code behind it can be in another segment,
//! at another privilege level and of another default size, or the owner of the
//! CPU has to transfer a string element first. Their handlers in the interpreter
//! execute them, and the chain goes on with the regions of the new state. Of the
//! state that the chain has in [`GuestRegs`], the handlers need only the general
//! registers, the flags and two segment bases.
//!
//! `privilege_transfer` contains the system calls of 64-bit kernels, which are
//! too frequent for this.

use rax_smir::abi::x86_64::GuestRegs;

use super::{load_native_rflags, merge_native_rflags};
use crate::cpu::{DecodeCacheEntry, X86_64Vcpu};

/// Whether the instruction is one of the above.
///
/// HLT is none, because its CPU has to wait in the run loop.
pub(super) fn runs_between_regions(decoded: &DecodeCacheEntry) -> bool {
    let bytes = &decoded.bytes[..decoded.bytes_len];
    match decoded.opcode {
        // INS and OUTS
        0x6C..=0x6F => true,
        // CALL and JMP with an immediate far pointer
        0x9A | 0xEA => true,
        // RETF, INT3, INT and IRET, but not INTO, which regions contain
        0xCA..=0xCD | 0xCF => true,
        // INT1
        0xF1 => true,
        // CALL and JMP with a far pointer in memory
        0xFF => {
            let modrm = bytes.get(decoded.cursor + 1);
            modrm.is_some_and(|modrm| *modrm < 0xC0 && matches!(modrm >> 3 & 7, 3 | 5))
        }
        // SYSCALL, SYSRET, SYSENTER and SYSEXIT. REX2 selects their map without
        // the byte 0Fh.
        0x0F => {
            let has_escape = !decoded.rex2.is_some_and(|rex2| rex2.m);
            let opcode = bytes.get(decoded.cursor + usize::from(has_escape));
            matches!(opcode, Some(0x05 | 0x07 | 0x34 | 0x35))
        }
        _ => false,
    }
}

impl X86_64Vcpu {
    /// Execute the instruction at `gr.exit_pc` if it is one of the above.
    /// Returns false without an effect if it is another instruction, or if it
    /// has a fault that the run loop delivers.
    ///
    /// The chain has to end behind the instruction if there is an exit for the
    /// owner or if `gr` contains RFLAGS for the run loop. Otherwise the regions
    /// of the new code segment and mode can follow.
    pub(super) fn jit_run_region_end(&mut self, gr: &mut GuestRegs) -> bool {
        let guest_pc = gr.exit_pc;
        self.regs.rip = guest_pc;
        let Some(decoded) = self.decode_cached().filter(runs_between_regions) else {
            return false;
        };

        self.store_general_registers(gr);
        self.regs.rflags = merge_native_rflags(
            gr.fixed_rflags,
            gr.rflags,
            gr.ac_flag != 0,
            gr.interrupt_flags,
        );
        self.sregs.fs.base = gr.fs_base;
        self.sregs.gs.base = gr.gs_base;
        self.insn_count = gr.retired_count;
        let task = (self.sregs.tr.selector, self.sregs.cr3);

        self.jit_count_callout(guest_pc);
        // This also ends an interrupt shadow.
        let exit = match self.step_decoded(&decoded) {
            Ok(exit) => exit,
            Err(_) => {
                // The run loop repeats the instruction and reports the fault.
                let _ = self.take_user_trap();
                return false;
            }
        };
        self.materialize_flags();
        let has_retired = self.insn_count != gr.retired_count;
        let is_same_task = task == (self.sregs.tr.selector, self.sregs.cr3);
        gr.retired_count = self.insn_count;
        gr.exit_pc = self.regs.rip;
        self.load_general_registers(gr);
        gr.fs_base = self.sregs.fs.base;
        gr.gs_base = self.sregs.gs.base;
        gr.cr0 = self.sregs.cr0;
        self.load_segment_state(gr);
        load_native_rflags(gr, self.regs.rflags);
        self.load_interrupt_shadow(gr);
        self.mmu.set_data_access_state(self.regs.rflags, self.pkru);
        self.refresh_jit_fast_tlb_ptrs(gr, true);
        if !has_retired || exit.is_some() || !is_same_task {
            if !has_retired && exit.is_none() {
                // The guest has received an exception.
                self.exception_entries = self.exception_entries.wrapping_add(1);
            }
            // The end of the chain stores these registers into the CPU.
            self.load_system_registers(gr);
            gr.stack_flags_rflags = self.regs.rflags;
            gr.stack_flags_rflags_valid = 1;
        }
        self.jit_callout_exit = exit;
        true
    }
}
