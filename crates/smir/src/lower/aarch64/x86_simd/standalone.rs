//! A region of one vector instruction, for tests without a region emitter.

use crate::abi::aarch64::Aarch64GuestRegs;
use crate::ir::flags::FlagSet;
use crate::ir::ops::SmirOp;
use crate::ir::types::OpWidth;
use crate::lower::LowerError;

use super::super::{A64_STATE_REG, Aarch64Lowerer};
use super::{EXT, X86VectorSite};

impl Aarch64Lowerer {
    /// Lower one instruction as a complete region and return its entry offset.
    ///
    /// The region returns to the trampoline after the instruction. If control
    /// leaves the instruction early, the region records a fault exit at its PC.
    /// `live_flags` has the flags that have to be exact behind the instruction.
    pub fn lower_x86_vector_region(
        &mut self,
        ops: &[SmirOp],
        live_flags: FlagSet,
    ) -> Result<usize, LowerError> {
        let entry = self.code.position();
        self.emit_push_scratch(30);
        let site = X86VectorSite {
            live_flags,
            ..X86VectorSite::default()
        };
        self.lower_x86_vector_instruction(ops, site)?;
        self.leave_standalone_region();
        self.emit_x86_vector_tail()?;

        let exits = self.take_x86_vector_exits();
        for exit in &exits {
            self.patch_imm19_to_current(exit.site)?;
        }
        if let (false, Some(op)) = (exits.is_empty(), ops.first()) {
            for (value, offset) in [
                (op.guest_pc, Aarch64GuestRegs::PC_OFFSET),
                (
                    Aarch64GuestRegs::EXIT_VALID,
                    Aarch64GuestRegs::EXIT_FLAGS_OFFSET,
                ),
                (
                    Aarch64GuestRegs::EXIT_REASON_FAULT,
                    Aarch64GuestRegs::EXIT_REASON_OFFSET,
                ),
            ] {
                self.emit_mov_imm(EXT, value as i64, OpWidth::W64)?;
                self.emit_ldst_unsigned(EXT, A64_STATE_REG, 3, 0b00, offset as u32 / 8);
            }
            self.leave_standalone_region();
        }
        Ok(entry)
    }

    fn leave_standalone_region(&mut self) {
        self.emit_pop_scratch(30);
        self.emit(0xd65f_03c0); // ret
    }
}
