use std::collections::HashMap;

use super::super::*;

impl X86_64Lowerer {
    /// Fuse the x86 lifter's exact non-locked immediate memory BTS/BTR/BTC
    /// sequence. The original and updated operands remain in caller-owned
    /// stack words across the MMU helpers. Speculative native modification is
    /// flag-neutralized; only a successful store reaches the BT replay that
    /// commits CF while retaining every other incoming status flag.
    #[cfg(feature = "smir-jit")]
    pub(crate) fn try_lower_jit_mem_bit_update_rmw(
        &mut self,
        block: &SmirBlock,
        idx: usize,
        virtual_definitions: &HashMap<VReg, usize>,
        virtual_uses: &HashMap<VReg, usize>,
    ) -> Result<Option<usize>, LowerError> {
        let Some(consumed) = crate::smir::lower::runtime::x86_jit_mem_bit_update_rmw_sequence_len(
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
            _ => unreachable!("validated memory bit update starts with Load"),
        };
        let action_index = if consumed == 4 { idx + 1 } else { idx + 3 };
        let kind = match &block.ops[action_index].kind {
            OpKind::Or { .. } => BitTestRegOp::Set,
            OpKind::And { .. } | OpKind::Not { .. } => BitTestRegOp::Reset,
            OpKind::Xor { .. } => BitTestRegOp::Complement,
            _ => unreachable!("validated immediate memory bit-update action"),
        };
        let (index, width) = match &block.ops[idx + consumed - 1].kind {
            OpKind::Bt {
                index: SrcOperand::Imm(index),
                width,
                ..
            } => (*index as u8, *width),
            _ => unreachable!("validated immediate memory bit-update replay"),
        };

        // Caller-frame layout:
        //   [rsp+0]  original zero-extended memory value
        //   [rsp+8]  updated store value
        //   [rsp+16] alignment word
        //   [rsp+24] complete architectural RAX
        {
            let mut emitter = X86Emitter::new(&mut self.code);
            emitter.emit_lea(PhysReg::Rsp, PhysReg::Rsp, -32);
            emitter.emit_mov_mr(PhysReg::Rsp, 24, PhysReg::Rax, OpWidth::W64);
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
            32,
        )?;

        // Copy the complete staged load, then modify only the encoded operand
        // width. PUSHFQ/POPFQ prevents the speculative CF from becoming guest
        // state if the following helper-backed store faults.
        {
            let mut emitter = X86Emitter::new(&mut self.code);
            emitter.emit_mov_rm(PhysReg::Rax, PhysReg::Rsp, 0, OpWidth::W64);
            emitter.emit_mov_mr(PhysReg::Rsp, 8, PhysReg::Rax, OpWidth::W64);
            emitter.emit_mov_rm(PhysReg::Rax, PhysReg::Rsp, 24, OpWidth::W64);
        }
        self.code.emit_u8(0x9C); // pushfq (incoming)
        {
            let mut emitter = X86Emitter::new(&mut self.code);
            emitter.emit_bit_test_mi_disp(kind, PhysReg::Rsp, 16, index, width);
        }
        self.code.emit_u8(0x9D); // popfq (incoming)

        // The store helper's 16-byte internal spill shifts caller [rsp+8] to
        // active [rsp+24]. A fault removes the entire caller frame and restarts
        // the instruction with memory, registers, and flags uncommitted.
        self.emit_jit_mem_op(
            load.guest_pc,
            false,
            None,
            None,
            None,
            None,
            Some(24),
            addr,
            mem_width,
            SignExtend::Zero,
            32,
        )?;

        // Replay non-modifying BT on the original word only after the store
        // succeeds. `finish_bmi_flags` merges native CF into incoming RFLAGS.
        self.code.emit_u8(0x9C); // pushfq (incoming)
        {
            let mut emitter = X86Emitter::new(&mut self.code);
            emitter.emit_bit_test_mi_disp(BitTestRegOp::Test, PhysReg::Rsp, 8, index, width);
        }
        self.finish_bmi_flags(PhysReg::Rax, Some(1 << 0));
        {
            let mut emitter = X86Emitter::new(&mut self.code);
            emitter.emit_mov_rm(PhysReg::Rax, PhysReg::Rsp, 24, OpWidth::W64);
            emitter.emit_lea(PhysReg::Rsp, PhysReg::Rsp, 32);
        }
        Ok(Some(consumed))
    }

    /// Fuse the x86 lifter's exact non-modifying immediate memory bit test:
    /// `Load virtual; Bt virtual,imm`. The helper stages the operand in a
    /// caller-owned word; native BT then supplies CF, which is the only status
    /// bit merged into the saved guest RFLAGS image.
    #[cfg(feature = "smir-jit")]
    pub(crate) fn try_lower_jit_mem_bit_test_source(
        &mut self,
        block: &SmirBlock,
        idx: usize,
        virtual_definitions: &HashMap<VReg, usize>,
        virtual_uses: &HashMap<VReg, usize>,
    ) -> Result<Option<usize>, LowerError> {
        let Some(consumed) = crate::smir::lower::runtime::x86_jit_mem_bit_test_source_sequence_len(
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
            _ => unreachable!("validated memory bit test starts with Load"),
        };
        let (index, width) = match block.ops[idx + 1].kind {
            OpKind::Bt {
                index: SrcOperand::Imm(index),
                width,
                ..
            } => (index as u8, width),
            _ => unreachable!("validated immediate memory bit-test consumer"),
        };

        // Keep a 16-byte aligned caller frame. The top word receives the
        // helper result, while RAX remains available as the flag-merge scratch
        // and is preserved by `finish_bmi_flags`.
        {
            let mut emitter = X86Emitter::new(&mut self.code);
            emitter.emit_push(PhysReg::Rax);
            emitter.emit_push(PhysReg::Rax);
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

        self.code.emit_u8(0x9C); // pushfq (old)
        {
            let mut emitter = X86Emitter::new(&mut self.code);
            emitter.emit_bit_test_mi_disp(BitTestRegOp::Test, PhysReg::Rsp, 8, index, width);
        }
        self.finish_bmi_flags(PhysReg::Rax, Some(1 << 0));
        {
            let mut emitter = X86Emitter::new(&mut self.code);
            emitter.emit_lea(PhysReg::Rsp, PhysReg::Rsp, 16);
        }
        Ok(Some(consumed))
    }

    /// Fuse the x86 lifter's exact `Load virtual; Bsf/Bsr dst,virtual` pair.
    /// The helper stages the load in caller-owned stack storage, leaving the
    /// architectural destination intact until the native scan executes. Only
    /// ZF is merged back into the pre-instruction RFLAGS image; the remaining
    /// status flags retain the emulator's deterministic undefined values.
    #[cfg(feature = "smir-jit")]
    pub(crate) fn try_lower_jit_mem_bit_scan_source(
        &mut self,
        block: &SmirBlock,
        idx: usize,
        virtual_definitions: &HashMap<VReg, usize>,
        virtual_uses: &HashMap<VReg, usize>,
    ) -> Result<Option<usize>, LowerError> {
        let Some(consumed) = crate::smir::lower::runtime::x86_jit_mem_bit_scan_source_sequence_len(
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
            _ => unreachable!("validated bit-scan memory source starts with Load"),
        };
        let (dst, width, reverse) = match block.ops[idx + 1].kind {
            OpKind::Bsf { dst, width, .. } => (dst, width, false),
            OpKind::Bsr { dst, width, .. } => (dst, width, true),
            _ => unreachable!("validated bit-scan memory-source consumer"),
        };
        let dst_reg = self.get_dst_reg(dst)?;
        Self::ensure_flag_stack_operands_safe("bit-scan memory-source", &[dst_reg])?;

        // One word receives the helper result and one preserves the complete
        // pre-instruction destination for partial-width/zero-source behavior.
        // Keeping two words also retains the helper call's stack alignment.
        {
            let mut emitter = X86Emitter::new(&mut self.code);
            emitter.emit_push(dst_reg);
            emitter.emit_push(dst_reg);
        }
        self.emit_jit_mem_op(
            load.guest_pc,
            true,
            None,
            // The helper has pushed RAX and RFLAGS while writing the result,
            // placing the caller-owned result word at its [rsp+16].
            Some(16),
            None,
            None,
            None,
            addr,
            mem_width,
            SignExtend::Zero,
            16,
        )?;

        // After saving old RFLAGS the staged source is at [rsp+8] and the
        // complete pre-instruction destination is at [rsp+16]. For a zero
        // source the ISA leaves the result undefined; restore Rax's retained-
        // destination interpreter policy explicitly rather than depending on
        // host-microarchitecture behavior. Jcc and Mov preserve native ZF.
        self.code.emit_u8(0x9C); // pushfq (old)
        {
            let mut emitter = X86Emitter::new(&mut self.code);
            emitter.emit_bit_scan_rm(reverse, dst_reg, PhysReg::Rsp, 8, width);
        }
        let nonzero = self.emit_jcc_placeholder(X86Cond::Ne);
        {
            let mut emitter = X86Emitter::new(&mut self.code);
            emitter.emit_mov_rm(dst_reg, PhysReg::Rsp, 16, OpWidth::W64);
        }
        self.patch_rel32_to_current(nonzero)?;
        {
            let mut emitter = X86Emitter::new(&mut self.code);
            emitter.emit_push(dst_reg);
        }
        self.code.emit_u8(0x9C); // pushfq (new)
        {
            let mut emitter = X86Emitter::new(&mut self.code);
            emitter.emit_alu_mi_disp(4, PhysReg::Rsp, 0, DispSize::Auto, 1 << 6, OpWidth::W64);
            emitter.emit_pop(dst_reg); // masked new ZF
            emitter.emit_alu_mi_disp(
                4,
                PhysReg::Rsp,
                8,
                DispSize::Auto,
                !(1i64 << 6),
                OpWidth::W64,
            );
            emitter.emit_alu_mem_disp(
                0x08,
                dst_reg,
                PhysReg::Rsp,
                8,
                DispSize::Auto,
                OpWidth::W64,
                X86AluEncoding::RmReg,
            );
            emitter.emit_pop(dst_reg); // restore scan result
        }
        self.code.emit_u8(0x9D); // popfq (merged)
        {
            let mut emitter = X86Emitter::new(&mut self.code);
            emitter.emit_lea(PhysReg::Rsp, PhysReg::Rsp, 16);
        }
        Ok(Some(consumed))
    }

    /// Fuse the x86 lifter's exact `Load virtual; X86Count dst,virtual` pair.
    /// The MMU helper writes the zero-extended load into caller-owned stack
    /// space, leaving every architectural GPR unchanged until the count
    /// instruction executes. The 16-byte reservation retains call alignment;
    /// helper reload restores the destination's pre-instruction value before
    /// x86 16-bit partial-register semantics apply.
    #[cfg(feature = "smir-jit")]
    pub(crate) fn try_lower_jit_mem_count_source(
        &mut self,
        block: &SmirBlock,
        idx: usize,
        virtual_definitions: &HashMap<VReg, usize>,
        virtual_uses: &HashMap<VReg, usize>,
    ) -> Result<Option<usize>, LowerError> {
        let Some(consumed) = crate::smir::lower::runtime::x86_jit_mem_count_source_sequence_len(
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
            _ => unreachable!("validated scalar count memory source starts with Load"),
        };
        let (dst, width, kind, flags) = match block.ops[idx + 1].kind {
            OpKind::X86Count {
                dst,
                width,
                kind,
                flags,
                ..
            } => (dst, width, kind, flags),
            _ => unreachable!("validated scalar count memory-source consumer"),
        };
        let dst_reg = self.get_dst_reg(dst)?;
        Self::ensure_flag_stack_operands_safe("scalar count memory-source", &[dst_reg])?;

        // Reserve a helper-result word plus alignment padding. The fault path
        // removes both words before returning to the trampoline.
        {
            let mut emitter = X86Emitter::new(&mut self.code);
            emitter.emit_push(dst_reg);
            emitter.emit_push(dst_reg);
        }
        self.emit_jit_mem_op(
            load.guest_pc,
            true,
            None,
            // `emit_jit_mem_op` has pushed RAX and RFLAGS while it stages the
            // return value, so the caller-owned top word is at [rsp+16].
            Some(16),
            None,
            None,
            None,
            addr,
            mem_width,
            SignExtend::Zero,
            16,
        )?;

        let host_has_count = match kind {
            X86CountKind::Popcnt => self.host_scalar_caps.popcnt,
            X86CountKind::Tzcnt => self.host_scalar_caps.bmi1,
            X86CountKind::Lzcnt => self.host_scalar_caps.lzcnt,
        };
        if !host_has_count {
            {
                let mut emitter = X86Emitter::new(&mut self.code);
                emitter.emit_mov_rm(dst_reg, PhysReg::Rsp, 0, width);
                emitter.emit_lea(PhysReg::Rsp, PhysReg::Rsp, 16);
            }
            self.emit_sw_x86_count(dst_reg, dst_reg, width, kind, flags)?;
            return Ok(Some(consumed));
        }

        let requested = flags.as_set();
        if requested.is_empty() {
            self.code.emit_u8(0x9C); // pushfq: APX NF/preserved status
            {
                let mut emitter = X86Emitter::new(&mut self.code);
                emitter.emit_x86_count_rm(kind, dst_reg, PhysReg::Rsp, 8, width);
            }
            self.code.emit_u8(0x9D); // popfq
            let mut emitter = X86Emitter::new(&mut self.code);
            emitter.emit_lea(PhysReg::Rsp, PhysReg::Rsp, 16);
            return Ok(Some(consumed));
        }

        if kind == X86CountKind::Popcnt && requested == FlagSet::ALL_X86 {
            let mut emitter = X86Emitter::new(&mut self.code);
            emitter.emit_x86_count_rm(kind, dst_reg, PhysReg::Rsp, 0, width);
            emitter.emit_lea(PhysReg::Rsp, PhysReg::Rsp, 16);
            return Ok(Some(consumed));
        }

        // Merge only the requested, architecturally defined status bits. After
        // saving old RFLAGS the staged memory source is at [rsp+8]. The result
        // and flag-stack layout then matches `lower_x86_count` exactly.
        let rflags_mask = Self::x86_status_rflags_mask(requested);
        self.code.emit_u8(0x9C); // pushfq (old)
        {
            let mut emitter = X86Emitter::new(&mut self.code);
            emitter.emit_x86_count_rm(kind, dst_reg, PhysReg::Rsp, 8, width);
            emitter.emit_push(dst_reg);
        }
        self.code.emit_u8(0x9C); // pushfq (new)
        {
            let mut emitter = X86Emitter::new(&mut self.code);
            emitter.emit_alu_mi_disp(
                4,
                PhysReg::Rsp,
                0,
                DispSize::Auto,
                rflags_mask,
                OpWidth::W64,
            );
            emitter.emit_pop(dst_reg);
            emitter.emit_alu_mi_disp(
                4,
                PhysReg::Rsp,
                8,
                DispSize::Auto,
                !rflags_mask,
                OpWidth::W64,
            );
            emitter.emit_alu_mem_disp(
                0x08,
                dst_reg,
                PhysReg::Rsp,
                8,
                DispSize::Auto,
                OpWidth::W64,
                X86AluEncoding::RmReg,
            );
            emitter.emit_pop(dst_reg);
        }
        self.code.emit_u8(0x9D); // popfq (merged)
        {
            let mut emitter = X86Emitter::new(&mut self.code);
            emitter.emit_lea(PhysReg::Rsp, PhysReg::Rsp, 16);
        }
        Ok(Some(consumed))
    }
}
