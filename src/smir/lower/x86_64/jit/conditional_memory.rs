use std::collections::HashMap;

use super::super::*;

impl X86_64Lowerer {
    /// Fuse `Load virtual; CMove architectural_dst,virtual` into an
    /// unconditional fault-precise helper load followed by a native conditional
    /// move from caller-owned stack storage. The helper must run even when the
    /// condition is false. State-backed destinations seed a scratch with their
    /// complete old value before native CMOV applies its destination width.
    #[cfg(feature = "smir-jit")]
    pub(crate) fn try_lower_jit_mem_cmove(
        &mut self,
        block: &SmirBlock,
        idx: usize,
        virtual_definitions: &HashMap<VReg, usize>,
        virtual_uses: &HashMap<VReg, usize>,
    ) -> Result<Option<usize>, LowerError> {
        let Some(consumed) = crate::smir::lower::runtime::x86_jit_mem_cmove_source_sequence_len(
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
            _ => unreachable!("validated memory CMOV starts with Load"),
        };
        let (dst, cond, width) = match &block.ops[idx + 1].kind {
            OpKind::CMove {
                dst, cond, width, ..
            } => (*dst, *cond, *width),
            _ => unreachable!("validated memory CMOV consumer"),
        };
        let dst_index = self.jit_arch_enc(dst)?;
        let x86_cond = X86Cond::from_condition(cond);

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

        if dst_index <= 15 && !matches!(dst_index, 4 | 5) {
            let dst_reg = self.get_dst_reg(dst)?;
            let mut emitter = X86Emitter::new(&mut self.code);
            emitter.emit_cmovcc_rm_disp(x86_cond, dst_reg, PhysReg::Rsp, 0, DispSize::Auto, width);
        } else {
            {
                let mut emitter = X86Emitter::new(&mut self.code);
                emitter.emit_push(PhysReg::Rax);
                emitter.emit_push(PhysReg::Rdx);
            }
            self.emit_load_state_ptr_rax();
            self.emit_struct_mov(
                PhysReg::Rax,
                PhysReg::Rdx.encoding(),
                i32::from(dst_index) * 8,
                false,
            );
            {
                let mut emitter = X86Emitter::new(&mut self.code);
                emitter.emit_cmovcc_rm_disp(
                    x86_cond,
                    PhysReg::Rdx,
                    PhysReg::Rsp,
                    16,
                    DispSize::Auto,
                    width,
                );
            }
            self.emit_store_gpr_slot_from_reg(dst_index, PhysReg::Rdx, width)?;
            if dst_index == 5 {
                let commit_width = if width == OpWidth::W16 {
                    OpWidth::W16
                } else {
                    OpWidth::W64
                };
                let mut emitter = X86Emitter::new(&mut self.code);
                emitter.emit_mov_mr(PhysReg::Rbp, 0, PhysReg::Rdx, commit_width);
            }
            {
                let mut emitter = X86Emitter::new(&mut self.code);
                emitter.emit_pop(PhysReg::Rdx);
                emitter.emit_pop(PhysReg::Rax);
            }
        }

        {
            let mut emitter = X86Emitter::new(&mut self.code);
            emitter.emit_lea(PhysReg::Rsp, PhysReg::Rsp, 16);
        }
        Ok(Some(consumed))
    }

    /// Fuse `Load virtual; ZeroExtend/SignExtend architectural_dst,virtual`
    /// into a fault-precise MMU helper load followed by a native extension from
    /// caller-owned stack storage. Identity-mapped destinations use their host
    /// register directly. Guest RSP/RBP and APX EGPR destinations commit only
    /// after a successful helper return through their canonical state slots.
    #[cfg(feature = "smir-jit")]
    pub(crate) fn try_lower_jit_mem_extend(
        &mut self,
        block: &SmirBlock,
        idx: usize,
        virtual_definitions: &HashMap<VReg, usize>,
        virtual_uses: &HashMap<VReg, usize>,
    ) -> Result<Option<usize>, LowerError> {
        let Some(consumed) = crate::smir::lower::runtime::x86_jit_mem_extend_source_sequence_len(
            block,
            idx,
            true,
            virtual_definitions,
            virtual_uses,
        ) else {
            return Ok(None);
        };

        let load = &block.ops[idx];
        let (addr, mem_width, sign) = match &load.kind {
            OpKind::Load {
                addr, width, sign, ..
            } => (addr, *width, *sign),
            _ => unreachable!("validated memory extension starts with Load"),
        };
        let (dst, from_width, to_width, signed) = match &block.ops[idx + 1].kind {
            OpKind::ZeroExtend {
                dst,
                from_width,
                to_width,
                ..
            } => (*dst, *from_width, *to_width, false),
            OpKind::SignExtend {
                dst,
                from_width,
                to_width,
                ..
            } => (*dst, *from_width, *to_width, true),
            _ => unreachable!("validated memory-extension consumer"),
        };
        let dst_index = self.jit_arch_enc(dst)?;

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
            sign,
            16,
        )?;

        if dst_index <= 15 && !matches!(dst_index, 4 | 5) {
            let dst_reg = self.get_dst_reg(dst)?;
            let mut emitter = X86Emitter::new(&mut self.code);
            if signed {
                emitter.emit_movsx_rm_disp(
                    dst_reg,
                    PhysReg::Rsp,
                    0,
                    DispSize::Auto,
                    from_width,
                    to_width,
                );
            } else {
                emitter.emit_movzx_rm_disp(
                    dst_reg,
                    PhysReg::Rsp,
                    0,
                    DispSize::Auto,
                    from_width,
                    to_width,
                );
            }
        } else {
            {
                let mut emitter = X86Emitter::new(&mut self.code);
                emitter.emit_push(PhysReg::Rax);
                emitter.emit_push(PhysReg::Rdx);
            }
            self.emit_load_state_ptr_rax();
            self.emit_struct_mov(
                PhysReg::Rax,
                PhysReg::Rdx.encoding(),
                i32::from(dst_index) * 8,
                false,
            );
            {
                let mut emitter = X86Emitter::new(&mut self.code);
                if signed {
                    emitter.emit_movsx_rm_disp(
                        PhysReg::Rdx,
                        PhysReg::Rsp,
                        16,
                        DispSize::Auto,
                        from_width,
                        to_width,
                    );
                } else {
                    emitter.emit_movzx_rm_disp(
                        PhysReg::Rdx,
                        PhysReg::Rsp,
                        16,
                        DispSize::Auto,
                        from_width,
                        to_width,
                    );
                }
            }
            self.emit_store_gpr_slot_from_reg(dst_index, PhysReg::Rdx, to_width)?;
            if dst_index == 5 {
                let commit_width = if to_width == OpWidth::W16 {
                    OpWidth::W16
                } else {
                    OpWidth::W64
                };
                let mut emitter = X86Emitter::new(&mut self.code);
                emitter.emit_mov_mr(PhysReg::Rbp, 0, PhysReg::Rdx, commit_width);
            }
            {
                let mut emitter = X86Emitter::new(&mut self.code);
                emitter.emit_pop(PhysReg::Rdx);
                emitter.emit_pop(PhysReg::Rax);
            }
        }

        {
            let mut emitter = X86Emitter::new(&mut self.code);
            emitter.emit_lea(PhysReg::Rsp, PhysReg::Rsp, 16);
        }
        Ok(Some(consumed))
    }
}
