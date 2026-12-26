//! Scratch registers for an instruction with a memory operand on the host stack.
//!
//! The state block does not hold the guest registers behind such an access. Only
//! a memory helper stores them there, and an access that hits the inline TLB
//! calls none. An instruction that computes in host registers saves them here
//! instead, and every other guest register stays where it is.
//!
//! No function of this module changes the flags.

use super::super::{X86_64Lowerer, X86Emitter};
use super::compact::resident;
use crate::regalloc::PhysReg;
use rax_smir::ir::types::OpWidth;

/// The scratch registers, in the order of their guest numbers 0, 1, 2, 7 and 8.
const SCRATCH: [PhysReg; 5] = [
    PhysReg::Rax,
    PhysReg::Rcx,
    PhysReg::Rdx,
    PhysReg::Rdi,
    PhysReg::R8,
];

/// Bytes between the stack pointer and the word that was at its top before.
pub(super) const SCRATCH_BYTES: i32 = SCRATCH.len() as i32 * 8;

/// Offset of the saved guest register from the stack pointer.
fn saved(register: PhysReg) -> Option<i32> {
    let index = SCRATCH.iter().position(|&scratch| scratch == register)?;
    Some(SCRATCH_BYTES - 8 - index as i32 * 8)
}

impl X86_64Lowerer {
    /// Save the scratch registers and load the state pointer into RAX, where it
    /// has to stay up to the last write.
    pub(super) fn emit_begin_scratch(&mut self) {
        let mut emitter = X86Emitter::new(&mut self.code);
        for register in SCRATCH {
            emitter.emit_push(register);
        }
        self.emit_load_state_ptr_rax();
    }

    /// Load guest register `index`, which has its value from before the
    /// instruction, into the scratch register `to`.
    pub(super) fn emit_scratch_read(&mut self, to: PhysReg, index: u8, width: OpWidth) {
        let mut emitter = X86Emitter::new(&mut self.code);
        match resident(index) {
            None => emitter.emit_mov_rm(to, PhysReg::Rax, i32::from(index) * 8, width),
            Some(register) => match saved(register) {
                Some(offset) => emitter.emit_mov_rm(to, PhysReg::Rsp, offset, width),
                None => emitter.emit_mov_rr(to, register, width),
            },
        }
    }

    /// Give guest register `index` the 64-bit value of the scratch register
    /// `from`. A 32-bit result has cleared the upper half already.
    pub(super) fn emit_scratch_write(&mut self, index: u8, from: PhysReg) {
        let mut emitter = X86Emitter::new(&mut self.code);
        match resident(index) {
            None => {
                emitter.emit_mov_mr(PhysReg::Rax, i32::from(index) * 8, from, OpWidth::W64);
                if index == 5 {
                    // The epilogue returns the word at RBP as guest RBP.
                    emitter.emit_mov_mr(PhysReg::Rbp, 0, from, OpWidth::W64);
                }
            }
            Some(register) => match saved(register) {
                Some(offset) => emitter.emit_mov_mr(PhysReg::Rsp, offset, from, OpWidth::W64),
                None => emitter.emit_mov_rr(register, from, OpWidth::W64),
            },
        }
    }

    /// Return the scratch registers to the guest, with the values written to
    /// them.
    pub(super) fn emit_end_scratch(&mut self) {
        let mut emitter = X86Emitter::new(&mut self.code);
        for register in SCRATCH.into_iter().rev() {
            emitter.emit_pop(register);
        }
    }
}
