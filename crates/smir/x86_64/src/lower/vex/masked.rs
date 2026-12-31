//! Helper-backed VEX masked-memory load/store lowering.

use std::collections::HashMap;

use super::{X86_64Lowerer, X86Emitter};
use crate::LowerError;
use crate::lower::vector::masked_elements::{FRAME_SIZE, MASK_OFFSET, VALUE_OFFSET};
use crate::regalloc::PhysReg;
use rax_smir::ir::SmirBlock;
use rax_smir::ir::ops::{OpKind, X86SsePrefix, X86VecMap};
use rax_smir::ir::types::{DispSize, OpWidth, VReg, VecWidth};

impl X86_64Lowerer {
    fn emit_vex_masked_stack_vector(
        &mut self,
        register: PhysReg,
        width: VecWidth,
        displacement: i32,
        load: bool,
    ) {
        let mut emitter = X86Emitter::new(&mut self.code);
        emitter.emit_vex_prefix(
            X86VecMap::Map0F,
            X86SsePrefix::Rep,
            width,
            false,
            register.vec_ext(),
            0,
            PhysReg::Rsp.vec_ext(),
            0,
        );
        emitter.code.emit_u8(if load { 0x6F } else { 0x7F });
        emitter.emit_modrm_mem_disp(register, PhysReg::Rsp, displacement, DispSize::Auto);
    }

    fn emit_vex_masked_operand_snapshot(
        &mut self,
        mask: u8,
        vector: u8,
        width: VecWidth,
        load: bool,
    ) {
        let mask = match width {
            VecWidth::V128 => PhysReg::Xmm(mask),
            VecWidth::V256 => PhysReg::Ymm(mask),
            _ => unreachable!("validated VEX masked-memory width"),
        };
        self.emit_vex_masked_stack_vector(mask, width, MASK_OFFSET, false);
        if load {
            let mut emitter = X86Emitter::new(&mut self.code);
            for offset in (VALUE_OFFSET..VALUE_OFFSET + 32).step_by(8) {
                emitter.emit_mov_mi_disp(PhysReg::Rsp, offset, DispSize::Auto, 0, OpWidth::W64);
            }
        } else {
            let data = match width {
                VecWidth::V128 => PhysReg::Xmm(vector),
                VecWidth::V256 => PhysReg::Ymm(vector),
                _ => unreachable!("validated VEX masked-memory width"),
            };
            self.emit_vex_masked_stack_vector(data, width, VALUE_OFFSET, false);
        }
    }

    /// Fuse one exact `VMASKMOVPS/PD` or `VPMASKMOVD/Q` expansion.
    ///
    /// Mask and store data are snapshotted before the first possible access.
    /// A load accumulates into nonarchitectural stack state and commits its
    /// vector destination only after every active lane succeeds. Stores call
    /// helpers in ascending lane order, retaining completed active lanes if a
    /// later active lane faults. Inactive lanes invoke no memory helper.
    pub(crate) fn try_lower_jit_vex_masked_memory(
        &mut self,
        block: &SmirBlock,
        index: usize,
        virtual_definitions: &HashMap<VReg, usize>,
        virtual_uses: &HashMap<VReg, usize>,
    ) -> Result<Option<usize>, LowerError> {
        let Some(sequence) = crate::admission::x86_jit_vex_masked_memory_sequence(
            block,
            index,
            true,
            &self.x86_instruction_bytes,
            virtual_definitions,
            virtual_uses,
        ) else {
            return Ok(None);
        };
        let address = match &block.ops[index].kind {
            OpKind::Lea { addr, .. } => addr,
            _ => unreachable!("validated VEX masked-memory sequence starts with LEA"),
        };
        let encoding = sequence.encoding;
        {
            let mut emitter = X86Emitter::new(&mut self.code);
            emitter.emit_lea(PhysReg::Rsp, PhysReg::Rsp, -FRAME_SIZE);
        }
        self.emit_vex_masked_operand_snapshot(
            encoding.mask,
            encoding.vector,
            encoding.width,
            encoding.load,
        );

        let lanes = encoding.width.lanes(encoding.elem) as usize;
        let element_bytes = encoding.elem.bytes() as i32;
        for lane in 0..lanes {
            self.emit_vex_masked_lane_helper(
                block.ops[index].guest_pc,
                address,
                lane,
                element_bytes,
                encoding.memory_width,
                encoding.load,
            )?;
        }

        if encoding.load {
            let destination = match encoding.width {
                VecWidth::V128 => PhysReg::Xmm(encoding.vector),
                VecWidth::V256 => PhysReg::Ymm(encoding.vector),
                _ => unreachable!("validated VEX masked-memory width"),
            };
            self.emit_vex_masked_stack_vector(destination, encoding.width, VALUE_OFFSET, true);
            if self.avx_ymm16_vector_state {
                self.emit_avx_ymm16_state_backed_upper_clear(encoding.vector);
            }
        }
        {
            let mut emitter = X86Emitter::new(&mut self.code);
            emitter.emit_lea(PhysReg::Rsp, PhysReg::Rsp, FRAME_SIZE);
        }
        Ok(Some(sequence.consumed))
    }
}
