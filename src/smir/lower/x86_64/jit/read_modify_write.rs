use std::collections::HashMap;

use super::super::*;

impl X86_64Lowerer {
    /// Fuse the exact fault-precise memory-destination unary sequence emitted
    /// by the x86 lifter. The helper-backed load and store surround a native
    /// scratch-RAX computation. Flag-writing operations preserve the incoming
    /// flags for the speculative compute and replay them only after a
    /// successful store; `NOT` is intrinsically flag-neutral and has no replay.
    #[cfg(feature = "smir-jit")]
    pub(crate) fn try_lower_jit_mem_unary_rmw(
        &mut self,
        block: &SmirBlock,
        idx: usize,
        virtual_definitions: &HashMap<VReg, usize>,
        virtual_uses: &HashMap<VReg, usize>,
    ) -> Result<Option<usize>, LowerError> {
        let Some(consumed) = crate::smir::lower::runtime::x86_jit_mem_unary_rmw_sequence_len(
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
            _ => unreachable!("validated scalar unary RMW starts with Load"),
        };
        let width = mem_width
            .to_op_width()
            .expect("validated scalar unary RMW width has an integer width");
        let tag = match &block.ops[idx + 1].kind {
            OpKind::Not { .. } => 0,
            OpKind::Neg { .. } => 1,
            OpKind::Inc { .. } => 2,
            OpKind::Dec { .. } => 3,
            _ => unreachable!("validated scalar unary RMW consumer"),
        };

        // Four 8-byte caller slots retain the original memory value, computed
        // store value, one alignment word, and complete architectural RAX.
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

        // Compute the value to store. NEG/INC/DEC are wrapped so a later store
        // fault observes the complete incoming flags; NOT does not alter flags.
        {
            let mut emitter = X86Emitter::new(&mut self.code);
            emitter.emit_mov_rm(PhysReg::Rax, PhysReg::Rsp, 0, width);
        }
        if tag != 0 {
            self.code.emit_u8(0x9C); // pushfq
        }
        {
            let mut emitter = X86Emitter::new(&mut self.code);
            match tag {
                0 => emitter.emit_not(PhysReg::Rax, width),
                1 => emitter.emit_neg(PhysReg::Rax, width),
                2 => emitter.emit_inc(PhysReg::Rax, width),
                3 => emitter.emit_dec(PhysReg::Rax, width),
                _ => unreachable!("validated scalar unary RMW tag"),
            }
        }
        if tag != 0 {
            self.code.emit_u8(0x9D); // popfq
        }
        {
            let mut emitter = X86Emitter::new(&mut self.code);
            emitter.emit_mov_mr(PhysReg::Rsp, 8, PhysReg::Rax, OpWidth::W64);
            emitter.emit_mov_rm(PhysReg::Rax, PhysReg::Rsp, 24, OpWidth::W64);
        }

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

        // A successful flagged operation replays on the original operand.
        // INC/DEC naturally retain the incoming CF; MOV/LEA cleanup is neutral.
        // The three-operation form publishes no architectural flags at all
        // (optimization proved them dead) and therefore has no replay.
        {
            let mut emitter = X86Emitter::new(&mut self.code);
            if tag != 0 && consumed == 4 {
                emitter.emit_mov_rm(PhysReg::Rax, PhysReg::Rsp, 0, width);
                match tag {
                    1 => emitter.emit_neg(PhysReg::Rax, width),
                    2 => emitter.emit_inc(PhysReg::Rax, width),
                    3 => emitter.emit_dec(PhysReg::Rax, width),
                    _ => unreachable!("validated flagged scalar unary RMW tag"),
                }
            }
            emitter.emit_mov_rm(PhysReg::Rax, PhysReg::Rsp, 24, OpWidth::W64);
            emitter.emit_lea(PhysReg::Rsp, PhysReg::Rsp, 32);
        }
        Ok(Some(consumed))
    }

    /// Merge selected incoming status bits into a native replay image at
    /// `[rsp]`, optionally clearing deterministic undefined outputs. The caller
    /// has already pushed the native RFLAGS image, so its saved incoming image
    /// is at caller-frame offset 16 + the active 8-byte stack slot = 24.
    #[cfg(feature = "smir-jit")]
    pub(crate) fn emit_merge_jit_shift_status(&mut self, preserve_rflags: i64, clear_rflags: i64) {
        let mut emitter = X86Emitter::new(&mut self.code);
        if preserve_rflags != 0 {
            emitter.emit_mov_rm(PhysReg::Rax, PhysReg::Rsp, 24, OpWidth::W64);
            emitter.emit_and_ri(PhysReg::Rax, preserve_rflags, OpWidth::W64);
            emitter.emit_alu_mi_disp(
                4,
                PhysReg::Rsp,
                0,
                DispSize::Auto,
                !preserve_rflags,
                OpWidth::W64,
            );
            emitter.emit_alu_mem_disp(
                0x08,
                PhysReg::Rax,
                PhysReg::Rsp,
                0,
                DispSize::Auto,
                OpWidth::W64,
                X86AluEncoding::RmReg,
            );
        }
        if clear_rflags != 0 {
            emitter.emit_alu_mi_disp(
                4,
                PhysReg::Rsp,
                0,
                DispSize::Auto,
                !clear_rflags,
                OpWidth::W64,
            );
        }
    }

    /// Merge the deterministic count-equals-width SHL/SHR status image. The
    /// final PUSHFQ places native replay flags at [RSP], the original
    /// zero-extended memory operand at [RSP+8], and incoming flags at [RSP+24].
    /// AF is preserved, OF is cleared, and CF is reconstructed from the last
    /// original bit shifted out instead of relying on an architecturally
    /// undefined native CF result.
    #[cfg(feature = "smir-jit")]
    pub(crate) fn emit_merge_jit_shift_boundary_cf(&mut self, kind: ShiftRegOp, width: OpWidth) {
        self.emit_merge_jit_shift_status(1 << 4, 1 << 11);

        let boundary_bit = match kind {
            ShiftRegOp::Shl => 0,
            ShiftRegOp::Shr => width.bits() - 1,
            _ => unreachable!("boundary CF reconstruction is only valid for SHL/SHR"),
        };
        let mut emitter = X86Emitter::new(&mut self.code);
        emitter.emit_alu_mi_disp(4, PhysReg::Rsp, 0, DispSize::Auto, !1, OpWidth::W64);
        emitter.emit_mov_rm(PhysReg::Rax, PhysReg::Rsp, 8, OpWidth::W64);
        if boundary_bit != 0 {
            emitter.emit_shr_ri(PhysReg::Rax, boundary_bit as u8, OpWidth::W64);
        }
        emitter.emit_and_ri(PhysReg::Rax, 1, OpWidth::W64);
        emitter.emit_alu_mem_disp(
            0x08,
            PhysReg::Rax,
            PhysReg::Rsp,
            0,
            DispSize::Auto,
            OpWidth::W64,
            X86AluEncoding::RmReg,
        );
    }

    /// Fuse an exact fault-precise memory-destination shift/rotate sequence.
    /// The speculative scratch-RAX operation is wrapped by PUSHFQ/POPFQ, so
    /// store faults retain every incoming flag; only a successful store reaches
    /// the native replay. A masked RFLAGS merge then implements the interpreter's
    /// deterministic policy for architecturally undefined status outputs.
    #[cfg(feature = "smir-jit")]
    pub(crate) fn try_lower_jit_mem_shift_rmw(
        &mut self,
        block: &SmirBlock,
        idx: usize,
        virtual_definitions: &HashMap<VReg, usize>,
        virtual_uses: &HashMap<VReg, usize>,
    ) -> Result<Option<usize>, LowerError> {
        let Some(consumed) = crate::smir::lower::runtime::x86_jit_mem_shift_rmw_sequence_len(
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
            _ => unreachable!("validated scalar shift RMW starts with Load"),
        };
        let width = mem_width
            .to_op_width()
            .expect("validated scalar shift RMW width has an integer width");
        let (kind, amount) = match &block.ops[idx + 1].kind {
            OpKind::Rol { amount, .. } => (ShiftRegOp::Rol, amount),
            OpKind::Ror { amount, .. } => (ShiftRegOp::Ror, amount),
            OpKind::Rcl { amount, .. } => (ShiftRegOp::Rcl, amount),
            OpKind::Rcr { amount, .. } => (ShiftRegOp::Rcr, amount),
            OpKind::Shl { amount, .. } => (ShiftRegOp::Shl, amount),
            OpKind::Shr { amount, .. } => (ShiftRegOp::Shr, amount),
            OpKind::Sar { amount, .. } => (ShiftRegOp::Sar, amount),
            _ => unreachable!("validated scalar shift RMW consumer"),
        };
        let raw_count = match amount {
            SrcOperand::Imm(value) => Some(*value as u8),
            SrcOperand::Reg(VReg::Arch(ArchReg::X86(X86Reg::Rcx))) => None,
            _ => unreachable!("validated scalar shift RMW count"),
        };
        let count_mask = if width == OpWidth::W64 { 0x3f } else { 0x1f };
        const X86_STATUS_RFLAGS: i64 = 0x08D5;
        const ROTATE_UNCHANGED_RFLAGS: i64 = 0x00D4;
        enum StatusMerge {
            Static {
                preserve_rflags: i64,
                clear_rflags: i64,
            },
            BoundaryCf,
            Dynamic,
        }
        let status_merge = match raw_count {
            None => StatusMerge::Dynamic,
            Some(raw_count) => {
                let count = raw_count & count_mask;
                if count == 0 {
                    StatusMerge::Static {
                        preserve_rflags: X86_STATUS_RFLAGS,
                        clear_rflags: 0,
                    }
                } else {
                    match kind {
                        ShiftRegOp::Rol | ShiftRegOp::Ror | ShiftRegOp::Rcl | ShiftRegOp::Rcr => {
                            StatusMerge::Static {
                                preserve_rflags: ROTATE_UNCHANGED_RFLAGS
                                    | if count == 1 { 0 } else { 1 << 11 },
                                clear_rflags: 0,
                            }
                        }
                        ShiftRegOp::Shl | ShiftRegOp::Shr if u32::from(count) == width.bits() => {
                            StatusMerge::BoundaryCf
                        }
                        ShiftRegOp::Shl | ShiftRegOp::Shr if u32::from(count) > width.bits() => {
                            StatusMerge::Static {
                                preserve_rflags: 1 << 4,
                                clear_rflags: 1 | (1 << 11),
                            }
                        }
                        ShiftRegOp::Shl | ShiftRegOp::Shr | ShiftRegOp::Sar => {
                            StatusMerge::Static {
                                preserve_rflags: 1 << 4,
                                clear_rflags: if count == 1 { 0 } else { 1 << 11 },
                            }
                        }
                    }
                }
            }
        };

        {
            let mut emitter = X86Emitter::new(&mut self.code);
            emitter.emit_lea(PhysReg::Rsp, PhysReg::Rsp, -32);
            emitter.emit_mov_mr(PhysReg::Rsp, 24, PhysReg::Rax, OpWidth::W64);
            // Capture the incoming status image before either helper. RAX is
            // restored before its coherent GuestRegs snapshot is published.
            emitter.code.emit_u8(0x9C); // pushfq
            emitter.emit_pop(PhysReg::Rax);
            emitter.emit_mov_mr(PhysReg::Rsp, 16, PhysReg::Rax, OpWidth::W64);
            emitter.emit_mov_rm(PhysReg::Rax, PhysReg::Rsp, 24, OpWidth::W64);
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

        {
            let mut emitter = X86Emitter::new(&mut self.code);
            emitter.emit_mov_rm(PhysReg::Rax, PhysReg::Rsp, 0, width);
        }
        self.code.emit_u8(0x9C); // pushfq
        if let Some(raw_count) = raw_count {
            self.emit_shift_reg_imm(kind, PhysReg::Rax, raw_count, width);
        } else {
            self.emit_shift_reg_cl(kind, PhysReg::Rax, width);
        }
        self.code.emit_u8(0x9D); // popfq
        {
            let mut emitter = X86Emitter::new(&mut self.code);
            emitter.emit_mov_mr(PhysReg::Rsp, 8, PhysReg::Rax, OpWidth::W64);
            emitter.emit_mov_rm(PhysReg::Rax, PhysReg::Rsp, 24, OpWidth::W64);
        }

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

        {
            let mut emitter = X86Emitter::new(&mut self.code);
            emitter.emit_mov_rm(PhysReg::Rax, PhysReg::Rsp, 0, width);
        }
        if let Some(raw_count) = raw_count {
            self.emit_shift_reg_imm(kind, PhysReg::Rax, raw_count, width);
        } else {
            self.emit_shift_reg_cl(kind, PhysReg::Rax, width);
        }

        // Keep the native replay image on the stack while scratch RAX selects
        // the exact incoming-bit policy. The branch tests may change live host
        // flags, but every path edits the saved image and converges at POPFQ.
        self.code.emit_u8(0x9C); // pushfq: native replay flags
        match status_merge {
            StatusMerge::Static {
                preserve_rflags,
                clear_rflags,
            } => self.emit_merge_jit_shift_status(preserve_rflags, clear_rflags),
            StatusMerge::BoundaryCf => self.emit_merge_jit_shift_boundary_cf(kind, width),
            StatusMerge::Dynamic => {
                {
                    let mut emitter = X86Emitter::new(&mut self.code);
                    emitter.emit_mov_rr(PhysReg::Rax, PhysReg::Rcx, OpWidth::W64);
                    emitter.emit_and_ri(PhysReg::Rax, i64::from(count_mask), OpWidth::W64);
                    emitter.emit_test_rr(PhysReg::Rax, PhysReg::Rax, OpWidth::W64);
                }
                let count_zero = self.emit_jcc_placeholder(X86Cond::E);
                {
                    let mut emitter = X86Emitter::new(&mut self.code);
                    emitter.emit_cmp_ri(PhysReg::Rax, 1, OpWidth::W64);
                }
                let count_one = self.emit_jcc_placeholder(X86Cond::E);
                let subword_logical_shift = matches!(kind, ShiftRegOp::Shl | ShiftRegOp::Shr)
                    && matches!(width, OpWidth::W8 | OpWidth::W16);
                let (count_boundary, count_oversized) = if subword_logical_shift {
                    {
                        let mut emitter = X86Emitter::new(&mut self.code);
                        emitter.emit_cmp_ri(PhysReg::Rax, i64::from(width.bits()), OpWidth::W64);
                    }
                    (
                        Some(self.emit_jcc_placeholder(X86Cond::E)),
                        Some(self.emit_jcc_placeholder(X86Cond::A)),
                    )
                } else {
                    (None, None)
                };

                let (one_preserve, multi_preserve, multi_clear) = match kind {
                    ShiftRegOp::Rol | ShiftRegOp::Ror | ShiftRegOp::Rcl | ShiftRegOp::Rcr => (
                        ROTATE_UNCHANGED_RFLAGS,
                        ROTATE_UNCHANGED_RFLAGS | (1 << 11),
                        0,
                    ),
                    ShiftRegOp::Shl | ShiftRegOp::Shr | ShiftRegOp::Sar => {
                        (1 << 4, 1 << 4, 1 << 11)
                    }
                };
                self.emit_merge_jit_shift_status(multi_preserve, multi_clear);
                self.code.emit_u8(0xE9);
                let multi_done = self.code.position();
                self.code.emit_u32(0);

                self.patch_rel32_to_current(count_one)?;
                self.emit_merge_jit_shift_status(one_preserve, 0);
                self.code.emit_u8(0xE9);
                let one_done = self.code.position();
                self.code.emit_u32(0);

                self.patch_rel32_to_current(count_zero)?;
                self.emit_merge_jit_shift_status(X86_STATUS_RFLAGS, 0);
                if let (Some(count_boundary), Some(count_oversized)) =
                    (count_boundary, count_oversized)
                {
                    self.code.emit_u8(0xE9);
                    let zero_done = self.code.position();
                    self.code.emit_u32(0);

                    self.patch_rel32_to_current(count_boundary)?;
                    self.emit_merge_jit_shift_boundary_cf(kind, width);
                    self.code.emit_u8(0xE9);
                    let boundary_done = self.code.position();
                    self.code.emit_u32(0);

                    self.patch_rel32_to_current(count_oversized)?;
                    self.emit_merge_jit_shift_status(1 << 4, 1 | (1 << 11));
                    self.patch_rel32_to_current(zero_done)?;
                    self.patch_rel32_to_current(boundary_done)?;
                }
                self.patch_rel32_to_current(multi_done)?;
                self.patch_rel32_to_current(one_done)?;
            }
        }
        self.code.emit_u8(0x9D); // popfq: merged guest flags
        {
            let mut emitter = X86Emitter::new(&mut self.code);
            emitter.emit_mov_rm(PhysReg::Rax, PhysReg::Rsp, 24, OpWidth::W64);
            emitter.emit_lea(PhysReg::Rsp, PhysReg::Rsp, 32);
        }
        Ok(Some(consumed))
    }
}
