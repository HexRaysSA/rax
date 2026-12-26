//! Helper-backed x86 scalar multiply lowering.

use std::collections::HashMap;

use super::super::*;
use super::scratch::SCRATCH_BYTES;

impl X86_64Lowerer {
    /// Fuse the x86 lifter's exact implicit widening `MUL/IMUL r/m` pair. The
    /// helper stages the source in a 16-byte aligned caller frame and restores
    /// the original architectural `RAX:RDX` before the native group-3
    /// instruction commits either result register.
    pub(crate) fn try_lower_jit_mem_widening_mul_source(
        &mut self,
        block: &SmirBlock,
        idx: usize,
        virtual_definitions: &HashMap<VReg, usize>,
        virtual_uses: &HashMap<VReg, usize>,
    ) -> Result<Option<usize>, LowerError> {
        let Some(consumed) = crate::admission::x86_jit_mem_widening_mul_source_sequence_len(
            block,
            idx,
            true,
            virtual_definitions,
            virtual_uses,
        ) else {
            return Ok(None);
        };

        let load = &block.ops[idx];
        let (addr, mem_width) = match &load.kind {
            OpKind::Load {
                addr,
                width,
                sign: SignExtend::Zero,
                ..
            } => (addr, *width),
            _ => unreachable!("validated widening multiply starts with Load"),
        };
        let width = mem_width
            .to_op_width()
            .expect("validated widening multiply has an integer width");
        let (digit, flags) = match &block.ops[idx + 1].kind {
            OpKind::MulU { flags, .. } => (4, *flags),
            OpKind::MulS { flags, .. } => (5, *flags),
            _ => unreachable!("validated widening multiply consumer"),
        };

        {
            let mut emitter = X86Emitter::new(&mut self.code);
            emitter.emit_lea(PhysReg::Rsp, PhysReg::Rsp, -16);
        }
        self.emit_jit_mem_op(
            load.guest_pc,
            true,
            None,
            Some(16),
            None,
            None,
            None,
            addr,
            mem_width,
            SignExtend::Zero,
            16,
        )?;

        let preserve_flags = flags == FlagUpdate::None;
        if preserve_flags {
            self.code.emit_u8(0x9C); // pushfq
        }
        {
            let mut emitter = X86Emitter::new(&mut self.code);
            emitter.emit_group3_m_disp(
                digit,
                PhysReg::Rsp,
                if preserve_flags { 8 } else { 0 },
                DispSize::Auto,
                width,
            );
        }
        if preserve_flags {
            self.code.emit_u8(0x9D); // popfq
        }
        {
            let mut emitter = X86Emitter::new(&mut self.code);
            emitter.emit_lea(PhysReg::Rsp, PhysReg::Rsp, 16);
        }
        Ok(Some(consumed))
    }

    /// Fuse a VEX/APX memory-source `MULX`. The helper performs the complete
    /// architectural read before either destination changes. On success, safe
    /// legacy destinations use the original VEX memory form directly; guest
    /// RSP/RBP and APX EGPR destinations commit from saved scratch registers in
    /// architectural low-then-high assignment order.
    pub(crate) fn try_lower_jit_mem_mulx_source(
        &mut self,
        block: &SmirBlock,
        idx: usize,
        virtual_definitions: &HashMap<VReg, usize>,
        virtual_uses: &HashMap<VReg, usize>,
    ) -> Result<Option<usize>, LowerError> {
        let Some(consumed) = crate::admission::x86_jit_mem_mulx_source_sequence_len(
            block,
            idx,
            true,
            virtual_definitions,
            virtual_uses,
        ) else {
            return Ok(None);
        };

        let load = &block.ops[idx];
        let (addr, mem_width) = match &load.kind {
            OpKind::Load {
                addr,
                width,
                sign: SignExtend::Zero,
                ..
            } => (addr, *width),
            _ => unreachable!("validated MULX pair starts with Load"),
        };
        let (dst_lo, dst_hi, width) = match &block.ops[idx + 1].kind {
            OpKind::MulU {
                dst_lo,
                dst_hi: Some(dst_hi),
                width,
                ..
            } => (*dst_lo, *dst_hi, *width),
            _ => unreachable!("validated MULX pair has exact consumer"),
        };
        let dst_lo_index =
            Self::x86_gpr_index(dst_lo).expect("validated MULX low destination is a GPR");
        let dst_hi_index =
            Self::x86_gpr_index(dst_hi).expect("validated MULX high destination is a GPR");

        {
            let mut emitter = X86Emitter::new(&mut self.code);
            emitter.emit_lea(PhysReg::Rsp, PhysReg::Rsp, -16);
        }
        self.emit_jit_mem_op(
            load.guest_pc,
            true,
            None,
            Some(16),
            None,
            None,
            None,
            addr,
            mem_width,
            SignExtend::Zero,
            16,
        )?;

        let direct_destination = |index: u8| index < 16 && !matches!(index, 4 | 5);
        if self.host_scalar_caps.bmi2
            && direct_destination(dst_lo_index)
            && direct_destination(dst_hi_index)
        {
            let dst_lo_reg = self.get_dst_reg(dst_lo)?;
            let dst_hi_reg = self.get_dst_reg(dst_hi)?;
            let mut emitter = X86Emitter::new(&mut self.code);
            emitter.emit_vex_bmi_rm_disp_pp(
                0xF6,
                X86SsePrefix::Repne,
                dst_hi_reg,
                PhysReg::Rsp,
                0,
                dst_lo_reg,
                width,
            );
        } else {
            // Guest RDX, the implicit source, stays in host RDX.
            self.emit_begin_scratch();
            X86Emitter::new(&mut self.code).emit_mov_rm(
                PhysReg::R8,
                PhysReg::Rsp,
                SCRATCH_BYTES,
                width,
            );
            if !self.host_scalar_caps.bmi2 {
                self.emit_sw_mulx(PhysReg::Rcx, PhysReg::Rdi, PhysReg::R8, width);
            } else {
                let mut emitter = X86Emitter::new(&mut self.code);
                emitter.emit_vex_bmi_rr_pp(
                    0xF6,
                    X86SsePrefix::Repne,
                    PhysReg::Rdi,
                    PhysReg::R8,
                    PhysReg::Rcx,
                    width,
                );
            }

            self.emit_scratch_write(dst_lo_index, PhysReg::Rcx);
            self.emit_scratch_write(dst_hi_index, PhysReg::Rdi);
            self.emit_end_scratch();
        }

        {
            let mut emitter = X86Emitter::new(&mut self.code);
            emitter.emit_lea(PhysReg::Rsp, PhysReg::Rsp, 16);
        }
        Ok(Some(consumed))
    }
}
