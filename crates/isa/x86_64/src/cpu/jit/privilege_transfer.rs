//! SYSCALL, SYSRETQ and IRETQ between two regions of a chain.
//!
//! No region contains one of them, because the code behind it runs at another
//! privilege level. They change a few registers, so the chain executes them with
//! the state that it has in [`GuestRegs`], and goes on with the regions and the
//! inline TLBs of the new level. The run loop does so the first time. Later,
//! native code finds them in the table of the chain. `region_end` executes the
//! other instructions that no region contains.

use rax_smir::abi::x86_64::{GuestRegs, X86LevelChange};

use super::{load_native_rflags, native_rflags};
use crate::cpu::X86_64Vcpu;
use crate::execute::{control, system};

/// The instruction at the start of `code`, which is 64-bit code. The other
/// operand sizes are left to the interpreter.
fn decode_level_change(code: &[u8]) -> Option<X86LevelChange> {
    match *code {
        [0x0F, 0x05, ..] => Some(X86LevelChange::Syscall),
        [0x48, 0x0F, 0x07, ..] => Some(X86LevelChange::Sysret),
        [0x48, 0xCF, ..] => Some(X86LevelChange::Iretq),
        _ => None,
    }
}

impl X86_64Vcpu {
    /// Execute the instruction at `gr.exit_pc` if it is one of the above. `gr`
    /// is the state behind it then. Returns false without an effect if it is
    /// another instruction, or if the function of the interpreter has to execute
    /// it, for example because it faults.
    ///
    /// With `has_table`, native code finds the instruction in the current table
    /// of the chain from now on.
    pub(super) fn jit_transfer_privilege(&mut self, gr: &mut GuestRegs, has_table: bool) -> bool {
        // The owner of a user process gets its system calls.
        if !self.sregs.cs.l || self.user_mode_enabled() {
            return false;
        }
        let guest_pc = gr.exit_pc;
        self.regs.rip = guest_pc;
        let Ok((code, length, ..)) = self.fetch() else {
            return false;
        };
        let code = &code[..length];
        let Some(change) = decode_level_change(code) else {
            return false;
        };
        if has_table {
            let length = match change {
                X86LevelChange::Sysret => 3,
                X86LevelChange::Syscall | X86LevelChange::Iretq => 2,
            };
            self.jit_chain_level_change(guest_pc, change, &code[..length]);
        }
        self.jit_change_level(gr, guest_pc, change)
    }

    /// Execute `change` at `guest_pc`, with the same results as
    /// [`Self::jit_transfer_privilege`]. RBX, RBP and R12 to R15 can still be in
    /// the host registers.
    pub(super) fn jit_change_level(
        &mut self,
        gr: &mut GuestRegs,
        guest_pc: u64,
        change: X86LevelChange,
    ) -> bool {
        self.regs.rip = guest_pc;
        self.regs.rcx = gr.gpr[1];
        self.regs.rsp = gr.gpr[4];
        self.regs.r11 = gr.gpr[11];
        self.regs.rflags = native_rflags(gr);
        // IRETQ reads its frame, and can clear a segment register.
        self.mmu.set_data_access_state(self.regs.rflags, self.pkru);
        self.sregs.fs.base = gr.fs_base;
        self.sregs.gs.base = gr.gs_base;
        let completed = match change {
            X86LevelChange::Syscall if system::has_syscall(self) => {
                system::trace_process_creation(gr.gpr[0], guest_pc);
                system::enter_system_call(self, guest_pc.wrapping_add(2));
                true
            }
            X86LevelChange::Sysret if system::has_syscall(self) => {
                system::return_from_system_call(self, true)
            }
            X86LevelChange::Iretq => control::try_iretq(self),
            X86LevelChange::Syscall | X86LevelChange::Sysret => false,
        };
        if !completed {
            return false;
        }

        self.attempted_rip = guest_pc;
        // This also ends an interrupt shadow.
        gr.retired_count = gr.retired_count.wrapping_add(1);
        gr.exit_pc = self.regs.rip;
        gr.gpr[1] = self.regs.rcx;
        gr.gpr[4] = self.regs.rsp;
        gr.gpr[11] = self.regs.r11;
        gr.fs_base = self.sregs.fs.base;
        gr.gs_base = self.sregs.gs.base;
        // IRETQ can return to 32-bit code.
        self.load_segment_state(gr);
        load_native_rflags(gr, self.regs.rflags);
        self.mmu.set_data_access_state(self.regs.rflags, self.pkru);
        self.refresh_jit_fast_tlb_ptrs(gr, true);
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_the_forms_of_64_bit_kernels_are_decoded() {
        let decoded = decode_level_change;
        assert_eq!(decoded(&[0x0F, 0x05]), Some(X86LevelChange::Syscall));
        assert_eq!(
            decoded(&[0x48, 0x0F, 0x07, 0xCC]),
            Some(X86LevelChange::Sysret)
        );
        assert_eq!(decoded(&[0x48, 0xCF]), Some(X86LevelChange::Iretq));
        // SYSRETL, IRETD, IRETW, LOCK SYSCALL and incomplete instructions.
        for code in [
            &[0x0F, 0x07][..],
            &[0xCF],
            &[0x66, 0xCF],
            &[0xF0, 0x0F, 0x05],
            &[0x48, 0x0F],
            &[0x0F],
            &[],
        ] {
            assert_eq!(decoded(code), None, "{code:02X?}");
        }
    }
}
