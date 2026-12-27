//! SYSCALL, SYSRETQ and IRETQ between two regions of a chain.
//!
//! No region contains one of them, because the code behind it runs at another
//! privilege level. They change a few registers, so the chain executes them with
//! the state that it has in [`GuestRegs`], and goes on with the regions and the
//! inline TLBs of the new level. `region_end` executes the other instructions
//! that no region contains.

use rax_smir::abi::x86_64::GuestRegs;

use super::{load_native_rflags, merge_native_rflags};
use crate::cpu::X86_64Vcpu;
use crate::execute::{control, system};

/// An instruction that changes the privilege level.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum PrivilegeTransfer {
    SystemCall,
    SystemReturn,
    InterruptReturn,
}

impl PrivilegeTransfer {
    /// The instruction at the start of `code`, which is 64-bit code. The other
    /// operand sizes are left to the interpreter.
    fn decode(code: &[u8]) -> Option<Self> {
        match *code {
            [0x0F, 0x05, ..] => Some(Self::SystemCall),
            [0x48, 0x0F, 0x07, ..] => Some(Self::SystemReturn),
            [0x48, 0xCF, ..] => Some(Self::InterruptReturn),
            _ => None,
        }
    }
}

impl X86_64Vcpu {
    /// Execute the instruction at `gr.exit_pc` if it is one of the above. `gr`
    /// is the state behind it then. Returns false without an effect if it is
    /// another instruction, or if its handler in the interpreter has to execute
    /// it, for example because it faults.
    pub(super) fn jit_transfer_privilege(&mut self, gr: &mut GuestRegs) -> bool {
        // The owner of a user process gets its system calls.
        if !self.sregs.cs.l || self.user_mode_enabled() {
            return false;
        }
        let guest_pc = gr.exit_pc;
        self.regs.rip = guest_pc;
        let Ok((code, length, ..)) = self.fetch() else {
            return false;
        };
        let Some(transfer) = PrivilegeTransfer::decode(&code[..length]) else {
            return false;
        };

        self.regs.rcx = gr.gpr[1];
        self.regs.rsp = gr.gpr[4];
        self.regs.r11 = gr.gpr[11];
        self.regs.rflags = merge_native_rflags(
            gr.fixed_rflags,
            gr.rflags,
            gr.ac_flag != 0,
            gr.interrupt_flags,
        );
        // IRETQ reads its frame, and can clear a segment register.
        self.mmu.set_data_access_state(self.regs.rflags, self.pkru);
        self.sregs.fs.base = gr.fs_base;
        self.sregs.gs.base = gr.gs_base;
        let completed = match transfer {
            PrivilegeTransfer::SystemCall if system::has_syscall(self) => {
                system::trace_process_creation(gr.gpr[0], guest_pc);
                system::enter_system_call(self, guest_pc.wrapping_add(2));
                true
            }
            PrivilegeTransfer::SystemReturn if system::has_syscall(self) => {
                system::return_from_system_call(self, true)
            }
            PrivilegeTransfer::InterruptReturn => control::try_iretq(self),
            PrivilegeTransfer::SystemCall | PrivilegeTransfer::SystemReturn => false,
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
    use super::PrivilegeTransfer;

    #[test]
    fn only_the_forms_of_64_bit_kernels_are_decoded() {
        let decoded = |code: &[u8]| PrivilegeTransfer::decode(code);
        assert_eq!(decoded(&[0x0F, 0x05]), Some(PrivilegeTransfer::SystemCall));
        assert_eq!(
            decoded(&[0x48, 0x0F, 0x07, 0xCC]),
            Some(PrivilegeTransfer::SystemReturn)
        );
        assert_eq!(
            decoded(&[0x48, 0xCF]),
            Some(PrivilegeTransfer::InterruptReturn)
        );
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
