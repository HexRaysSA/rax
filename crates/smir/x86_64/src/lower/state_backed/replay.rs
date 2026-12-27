//! State-backed wrappers for exact native instructions using a guest register
//! that has no host register: RSP, RBP and R16 to R31.

use crate::{X86_STATE_PTR_AT_RBP, lower::X86_64Lowerer};
use rax_smir::ir::X86InstructionBytes;

/// Whether the general register `index` lives in the guest state.
pub(crate) fn is_state_backed_gpr(index: u8) -> bool {
    matches!(index, 4 | 5 | 16..=31)
}

impl X86_64Lowerer {
    /// Execute an exact vector-to-GPR replay whose architectural destination is
    /// in the guest state, without exposing the host stack/frame register.
    pub(crate) fn emit_state_backed_gpr_replay(
        &mut self,
        rewritten: &X86InstructionBytes,
        destination: u8,
    ) {
        debug_assert!(is_state_backed_gpr(destination));

        self.code.emit_u8(0x50); // push rax
        self.code.emit_u8(0x51); // push rcx
        self.code.emit_bytes(rewritten.as_slice());
        self.code.emit_bytes(&[0x48, 0x8B, 0x4D]);
        self.code.emit_u8(X86_STATE_PTR_AT_RBP as u8); // mov rcx,[rbp+state]
        self.emit_state_gpr_access(&[0x48, 0x89], 1, destination); // mov [rcx+gpr],rax
        if destination == 5 {
            self.code.emit_bytes(&[0x48, 0x89, 0x45, 0x00]); // mov [rbp],rax
        }
        self.code.emit_u8(0x59); // pop rcx
        self.code.emit_u8(0x58); // pop rax
    }

    /// Execute an exact GPR-to-vector replay whose architectural source is in
    /// the guest state, without exposing the host stack/frame register.
    pub(crate) fn emit_state_backed_gpr_source_replay(
        &mut self,
        rewritten: &X86InstructionBytes,
        source: u8,
    ) {
        debug_assert!(is_state_backed_gpr(source));

        self.code.emit_u8(0x50); // push rax
        self.code.emit_bytes(&[0x48, 0x8B, 0x45]);
        self.code.emit_u8(X86_STATE_PTR_AT_RBP as u8); // mov rax,[rbp+state]
        self.emit_state_gpr_access(&[0x48, 0x8B], 0, source); // mov rax,[rax+gpr]
        self.code.emit_bytes(rewritten.as_slice());
        self.code.emit_u8(0x58); // pop rax
    }

    /// Emit `opcode` with RAX and the slot of the general register `index` in
    /// the guest state, to which the host register `base` points.
    fn emit_state_gpr_access(&mut self, opcode: &[u8], base: u8, index: u8) {
        let offset = i32::from(index) * 8;
        self.code.emit_bytes(opcode);
        if let Ok(offset) = i8::try_from(offset) {
            self.code.emit_bytes(&[0x40 | base, offset as u8]);
        } else {
            self.code.emit_u8(0x80 | base);
            self.code.emit_i32(offset);
        }
    }
}
