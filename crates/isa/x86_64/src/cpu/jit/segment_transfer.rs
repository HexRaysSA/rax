//! Far transfers and software interrupts between two regions of a chain, in
//! 16-bit and 32-bit code.
//!
//! No region contains one of them, because the code behind it can be in another
//! segment, at another privilege level and of another default size. The
//! interpreter executes them. Of the state that the chain has in [`GuestRegs`],
//! it needs only the general registers, the flags and two segment bases.

use rax_smir::abi::x86_64::GuestRegs;

use super::{load_native_rflags, merge_native_rflags};
use crate::cpu::{DecodeCacheEntry, X86_64Vcpu};

/// Whether the instruction is CALL or JMP with a far pointer, RETF, INT or IRET.
fn is_far_transfer(decoded: &DecodeCacheEntry) -> bool {
    match decoded.opcode {
        0x9A | 0xEA | 0xCA | 0xCB | 0xCD | 0xCF => true,
        0xFF => {
            let bytes = &decoded.bytes[..decoded.bytes_len];
            let modrm = bytes.get(decoded.cursor + 1);
            modrm.is_some_and(|modrm| *modrm < 0xC0 && matches!(modrm >> 3 & 7, 3 | 5))
        }
        _ => false,
    }
}

impl X86_64Vcpu {
    /// Execute the instruction at `gr.exit_pc` if it is one of the above and
    /// outside of 64-bit code. Returns false without an effect if it is another
    /// instruction, or if it has a fault that the run loop delivers.
    ///
    /// The chain has to end behind the instruction if there is an exit for the
    /// owner or if `gr` contains RFLAGS for the run loop. Otherwise the regions
    /// of the new code segment and mode can follow.
    pub(super) fn jit_transfer_segment(&mut self, gr: &mut GuestRegs) -> bool {
        // The owner of a user process gets its software interrupts. The
        // interpreter ends an interrupt shadow.
        if self.sregs.cs.l || self.user_mode_enabled() || gr.inhibits_interrupts() {
            return false;
        }
        let guest_pc = gr.exit_pc;
        self.regs.rip = guest_pc;
        let Some(decoded) = self.decode_cached().filter(is_far_transfer) else {
            return false;
        };

        self.regs.rax = gr.gpr[0];
        self.regs.rcx = gr.gpr[1];
        self.regs.rdx = gr.gpr[2];
        self.regs.rbx = gr.gpr[3];
        self.regs.rsp = gr.gpr[4];
        self.regs.rbp = gr.gpr[5];
        self.regs.rsi = gr.gpr[6];
        self.regs.rdi = gr.gpr[7];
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
        let exit = match self.step_decoded(&decoded) {
            Ok(exit) => exit,
            // The run loop repeats the instruction.
            Err(_) => return false,
        };
        self.materialize_flags();
        let has_retired = self.insn_count != gr.retired_count;
        let is_same_task = task == (self.sregs.tr.selector, self.sregs.cr3);
        gr.retired_count = self.insn_count;
        gr.exit_pc = self.regs.rip;
        self.reload_transfer_state(gr);
        if !has_retired || exit.is_some() || !is_same_task || self.sregs.cs.l {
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

    /// Take over the registers that a transfer within the task can change.
    fn reload_transfer_state(&mut self, gr: &mut GuestRegs) {
        gr.gpr[0] = self.regs.rax;
        gr.gpr[1] = self.regs.rcx;
        gr.gpr[2] = self.regs.rdx;
        gr.gpr[3] = self.regs.rbx;
        gr.gpr[4] = self.regs.rsp;
        gr.gpr[5] = self.regs.rbp;
        gr.gpr[6] = self.regs.rsi;
        gr.gpr[7] = self.regs.rdi;
        gr.fs_base = self.sregs.fs.base;
        gr.gs_base = self.sregs.gs.base;
        gr.cs_base = self.sregs.cs.base;
        gr.ds_base = self.sregs.ds.base;
        gr.es_base = self.sregs.es.base;
        gr.ss_base = self.sregs.ss.base;
        gr.near_target_limit = u64::from(self.jit_near_target_limit());
        gr.cr0 = self.sregs.cr0;
        self.load_privilege_level(gr);
        load_native_rflags(gr, self.regs.rflags);
        self.mmu.set_data_access_state(self.regs.rflags, self.pkru);
        self.refresh_jit_fast_tlb_ptrs(gr, true);
    }
}
