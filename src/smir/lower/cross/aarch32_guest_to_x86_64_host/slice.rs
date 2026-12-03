//! Private bounded ARM/Thumb slice ABI.

use std::collections::HashMap;
use std::mem::offset_of;

use crate::smir::ir::types::{BlockId, Condition, DispSize, OpWidth};
use crate::smir::lower::x86_64::{X86Cond, X86Emitter};
use crate::smir::lower::{Aarch64GuestRegs, LowerError};

use super::{ACC, Aarch32X86_64Lowerer, STATE};

#[repr(C)]
pub(crate) struct Aarch32NativeSlice {
    pub(crate) regs: Aarch64GuestRegs,
    pub(crate) remaining: u32,
    pub(crate) last_size: u32,
}

const REMAINING: i32 = offset_of!(Aarch32NativeSlice, remaining) as i32;
const LAST_SIZE: i32 = offset_of!(Aarch32NativeSlice, last_size) as i32;

#[derive(Clone, Copy)]
pub(crate) struct Instruction {
    pub(crate) size: u8,
    pub(crate) predicate: Option<Condition>,
}

impl Aarch32X86_64Lowerer {
    pub(crate) fn set_slice_instructions(&mut self, instructions: HashMap<BlockId, Instruction>) {
        self.slice_instructions = instructions;
    }

    pub(super) fn begin_slice_instruction(
        &mut self,
        pc: u64,
        instruction: Instruction,
    ) -> Result<Option<usize>, LowerError> {
        let mut e = X86Emitter::new(&mut self.code);
        e.emit_alu_mi_disp(7, STATE, REMAINING, DispSize::Disp32, 0, OpWidth::W32); // CMP
        let available = self.emit_jcc_placeholder(X86Cond::Ne);
        self.emit_exit_to_guest_addr(pc);
        self.patch_rel32_to_current(available)?;

        if let Some(predicate) = instruction.predicate {
            self.emit_condition_to_reg(predicate, ACC)?;
            let mut e = X86Emitter::new(&mut self.code);
            e.emit_test_rr(ACC, ACC, OpWidth::W32);
            Ok(Some(self.emit_jcc_placeholder(X86Cond::E)))
        } else {
            Ok(None)
        }
    }

    pub(super) fn finish_slice_instruction(
        &mut self,
        instruction: Instruction,
        skip: Option<usize>,
    ) -> Result<(), LowerError> {
        if let Some(skip) = skip {
            self.patch_rel32_to_current(skip)?;
        }
        let mut e = X86Emitter::new(&mut self.code);
        e.emit_alu_mi_disp(5, STATE, REMAINING, DispSize::Disp32, 1, OpWidth::W32); // SUB
        e.emit_mov_mi_disp(
            STATE,
            LAST_SIZE,
            DispSize::Disp32,
            i64::from(instruction.size),
            OpWidth::W32,
        );
        Ok(())
    }
}
