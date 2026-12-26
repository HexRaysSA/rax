//! Register- and flag-preserving SERIALIZE lowering.

use super::{X86_64Lowerer, X86Cond, X86Emitter};
use crate::regalloc::PhysReg;
use crate::{LowerError, X86_GUEST_EXIT_REQUEST_PTR_OFFSET, X86_GUEST_SOURCE_CHECKS_OFFSET};
use rax_smir::ir::types::OpWidth;

impl X86_64Lowerer {
    /// CPUID is available on every x86-64 host and is a serializing
    /// instruction. Execute fixed leaf zero only as a barrier, preserving all
    /// four clobbered GPRs and the complete live host flags image.
    pub(crate) fn emit_x86_serialize(&mut self) {
        self.code.emit_bytes(&[
            0x9C, // pushfq
            0x50, // push rax
            0x53, // push rbx
            0x51, // push rcx
            0x52, // push rdx
            0xB8, 0x00, 0x00, 0x00, 0x00, // mov eax,0
            0x0F, 0xA2, // cpuid
            0x5A, // pop rdx
            0x59, // pop rcx
            0x5B, // pop rbx
            0x58, // pop rax
            0x9D, // popfq
        ]);
    }

    /// Leave the region behind the serializing instruction that has just
    /// completed, if the CPU has to compare the code of its regions with the
    /// memory, or if another agent has reported a store to them. The guest
    /// registers and flags are in their places.
    ///
    /// A processor observes a store of another agent to its instructions behind
    /// the next serializing instruction (Intel SDM Vol. 3A, "Handling Self- and
    /// Cross-Modifying Code"). The caller of the region makes the comparison and
    /// takes the report.
    pub(crate) fn emit_x86_source_check(&mut self) -> Result<(), LowerError> {
        let Some(next_pc) = self.instruction_end.filter(|_| self.jit_fault_deopt_guards) else {
            return Ok(());
        };
        X86Emitter::new(&mut self.code).emit_push(PhysReg::Rax);
        self.code.emit_u8(0x9C); // pushfq
        self.emit_load_state_word_rax(X86_GUEST_SOURCE_CHECKS_OFFSET);
        self.code.emit_bytes(&[0x66, 0x83, 0x38, 0x00]); // cmp word [rax],0
        let compares = self.emit_jcc_placeholder(X86Cond::Ne);
        self.emit_load_state_word_rax(X86_GUEST_EXIT_REQUEST_PTR_OFFSET);
        self.code.emit_bytes(&[0x48, 0x85, 0xC0]); // test rax,rax
        let has_no_requests = self.emit_jcc_placeholder(X86Cond::E);
        self.code.emit_bytes(&[0x83, 0x38, 0x00]); // cmp dword [rax],0
        let stay = self.emit_jcc_placeholder(X86Cond::E);
        self.patch_rel32_to_current(compares)?;
        self.emit_flags_and_rax_pop();
        self.emit_x86_retirement();
        self.emit_native_exit(next_pc);
        self.patch_rel32_to_current(has_no_requests)?;
        self.patch_rel32_to_current(stay)?;
        self.emit_flags_and_rax_pop();
        Ok(())
    }

    /// Load the word at `offset` of the state to RAX.
    fn emit_load_state_word_rax(&mut self, offset: i32) {
        self.emit_load_state_ptr_rax();
        X86Emitter::new(&mut self.code).emit_mov_rm(
            PhysReg::Rax,
            PhysReg::Rax,
            offset,
            OpWidth::W64,
        );
    }

    fn emit_flags_and_rax_pop(&mut self) {
        self.code.emit_bytes(&[0x9D, 0x58]); // popfq; pop rax
    }
}
