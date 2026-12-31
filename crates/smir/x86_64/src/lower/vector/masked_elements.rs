//! Elements of a masked move between memory and a stack frame, which has the
//! mask and the loaded or stored vector.

use super::{X86_64Lowerer, X86Cond, X86Emitter};
use crate::LowerError;
use crate::regalloc::PhysReg;
use rax_smir::ir::types::{Address, DispSize, MemWidth, OpWidth, SignExtend};

/// Stack slots of the mask and of the loaded or stored vector.
pub(in crate::lower) const MASK_OFFSET: i32 = 0;
pub(in crate::lower) const VALUE_OFFSET: i32 = 32;
pub(in crate::lower) const FRAME_SIZE: i32 = 96;

impl X86_64Lowerer {
    /// Access element `lane` if its mask in the stack frame is set.
    pub(in crate::lower) fn emit_vex_masked_lane_helper(
        &mut self,
        guest_pc: u64,
        address: &Address,
        lane: usize,
        element_bytes: i32,
        memory_width: MemWidth,
        load: bool,
    ) -> Result<(), LowerError> {
        self.code.emit_u8(0x9C); // pushfq
        {
            // Test only the element MSB. The outer frame moved by 8 bytes
            // after PUSHFQ; TEST is bracketed by POPFQ on both paths.
            let mut emitter = X86Emitter::new(&mut self.code);
            emitter.emit_test_mi_disp(
                PhysReg::Rsp,
                8 + MASK_OFFSET + lane as i32 * element_bytes + element_bytes - 1,
                DispSize::Auto,
                0x80,
                OpWidth::W8,
            );
        }
        let inactive = self.emit_jcc_placeholder(X86Cond::E);
        self.code.emit_u8(0x9D); // popfq before the helper

        let outer_value_offset = VALUE_OFFSET + lane as i32 * element_bytes;
        self.emit_jit_mem_op_linear_offset(
            guest_pc,
            load,
            None,
            load.then_some(16 + outer_value_offset),
            None,
            None,
            (!load).then_some(16 + outer_value_offset),
            address,
            memory_width,
            SignExtend::Zero,
            FRAME_SIZE,
            lane as i32 * element_bytes,
        )?;
        self.code.emit_u8(0xE9);
        let done = self.code.position();
        self.code.emit_u32(0);

        self.patch_rel32_to_current(inactive)?;
        self.code.emit_u8(0x9D); // popfq on the inactive path
        self.patch_rel32_to_current(done)?;
        Ok(())
    }
}
