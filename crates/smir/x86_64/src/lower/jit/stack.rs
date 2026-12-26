use std::collections::HashMap;

use super::super::*;

impl X86_64Lowerer {
    /// Emit one fault-precise APX paired-stack helper call. The helper consumes
    /// the coherent GuestRegs snapshot and performs the complete architectural
    /// POP2/PUSH2 commit; native code only restores the snapshot or exits to the
    /// interpreter at the original instruction PC.
    pub(crate) fn emit_jit_pair_op(
        &mut self,
        guest_pc: u64,
        is_load: bool,
        low: VReg,
        high: VReg,
    ) -> Result<(), LowerError> {
        let low_enc = self.jit_arch_enc(low)?;
        let high_enc = self.jit_arch_enc(high)?;
        if low_enc == 4 || high_enc == 4 || (is_load && low_enc == high_enc) {
            return Err(LowerError::InvalidOperand {
                op: if is_load { "APX POP2" } else { "APX PUSH2" }.to_string(),
                operand: "RSP operands and duplicate POP2 destinations are invalid".to_string(),
            });
        }

        // The operations of the pair look like accesses that know the slot of
        // parked flags. This code takes the flags from the host.
        self.emit_unpark_flags();
        self.code.emit_u8(0x50); // push guest RAX
        self.emit_load_state_ptr_rax();
        self.code.emit_u8(0x9C); // pushfq; keep the helper call 16-byte aligned
        self.emit_spill_legacy_gprs_to_state_from_rax(8);
        self.emit_helper_call_state(PhysReg::Rax, true, self.preserve_vector_mem_helpers);

        self.code.emit_u8(0x48);
        self.code.emit_u8(0x89);
        self.code.emit_u8(0xC7); // mov rdi,rax (GuestRegs state)
        self.code.emit_u8(0xBE); // mov esi, low register encoding
        self.code.emit_u32(u32::from(low_enc));
        self.code.emit_u8(0xBA); // mov edx, high register encoding
        self.code.emit_u32(u32::from(high_enc));
        self.emit_host_c_helper_call(if is_load {
            X86_GUEST_PAIR_LOAD_FN_OFFSET as u32
        } else {
            X86_GUEST_PAIR_STORE_FN_OFFSET as u32
        });

        self.code.emit_u8(0x48);
        self.code.emit_u8(0x8B);
        self.code.emit_u8(0x4D);
        self.code.emit_u8(X86_STATE_PTR_AT_RBP as u8); // mov rcx,[rbp+state_ptr]
        self.code.emit_u8(0x48);
        self.code.emit_u8(0x85);
        self.code.emit_u8(0xC0); // test rax,rax
        let fault = self.emit_jcc_placeholder(X86Cond::E);

        self.emit_helper_call_state(PhysReg::Rcx, false, self.preserve_vector_mem_helpers);
        if is_load && (low_enc == 5 || high_enc == 5) {
            self.emit_sync_saved_rbp_from_state(PhysReg::Rcx);
        }
        self.emit_reload_all(PhysReg::Rcx);
        self.code.emit_u8(0x9D); // popfq
        self.emit_flag_preserving_stack_pop8();
        self.code.emit_u8(0xE9);
        let done = self.code.position();
        self.code.emit_u32(0);

        self.patch_rel32_to_current(fault)?;
        self.emit_helper_call_state(PhysReg::Rcx, false, self.preserve_vector_mem_helpers);
        self.emit_reload_all(PhysReg::Rcx);
        self.code.emit_u8(0x9D);
        self.emit_flag_preserving_stack_pop8();
        self.emit_native_exit(guest_pc);

        self.patch_rel32_to_current(done)?;
        Ok(())
    }

    /// Fuse the exact five-op APX PUSH2 shape emitted by the x86 lifter.
    pub(crate) fn try_lower_jit_push2(
        &mut self,
        ops: &[rax_smir::ir::ops::SmirOp],
        idx: usize,
        virtual_definitions: &HashMap<VReg, usize>,
        virtual_uses: &HashMap<VReg, usize>,
    ) -> Result<Option<usize>, LowerError> {
        let rsp = VReg::Arch(ArchReg::X86(X86Reg::Rsp));
        let Some(first) = ops.get(idx) else {
            return Ok(None);
        };
        let (tmp_low, src_low) = match first.kind {
            OpKind::Mov {
                dst: temporary @ VReg::Virtual(_),
                src: SrcOperand::Reg(source @ VReg::Arch(ArchReg::X86(reg))),
                width: OpWidth::W64,
            } if reg.gpr_index().is_some() && source != rsp => (temporary, source),
            _ => return Ok(None),
        };
        let second = match ops.get(idx + 1) {
            Some(op) if op.guest_pc == first.guest_pc => op,
            _ => return Ok(None),
        };
        let (tmp_high, src_high) = match second.kind {
            OpKind::Mov {
                dst: temporary @ VReg::Virtual(_),
                src: SrcOperand::Reg(source @ VReg::Arch(ArchReg::X86(reg))),
                width: OpWidth::W64,
            } if reg.gpr_index().is_some() && source != rsp => (temporary, source),
            _ => return Ok(None),
        };
        let Some(sub) = ops.get(idx + 2).filter(|op| op.guest_pc == first.guest_pc) else {
            return Ok(None);
        };
        let Some(store_low) = ops.get(idx + 3).filter(|op| op.guest_pc == first.guest_pc) else {
            return Ok(None);
        };
        let Some(store_high) = ops.get(idx + 4).filter(|op| op.guest_pc == first.guest_pc) else {
            return Ok(None);
        };
        if !matches!(
            sub.kind,
            OpKind::Sub {
                dst,
                src1,
                src2: SrcOperand::Imm(16),
                width: OpWidth::W64,
                flags: FlagUpdate::None,
            } if dst == rsp && src1 == rsp
        ) || !matches!(
            store_low.kind,
            OpKind::Store {
                src,
                addr: Address::Direct(base),
                width: MemWidth::B8,
            } if src == tmp_low && base == rsp
        ) || !matches!(
            &store_high.kind,
            OpKind::Store {
                src,
                addr,
                width: MemWidth::B8,
            } if *src == tmp_high && *addr == Address::base_off(rsp, 8)
        ) || virtual_definitions.get(&tmp_low) != Some(&1)
            || virtual_uses.get(&tmp_low) != Some(&1)
            || virtual_definitions.get(&tmp_high) != Some(&1)
            || virtual_uses.get(&tmp_high) != Some(&1)
        {
            return Ok(None);
        }

        self.emit_jit_pair_op(first.guest_pc, false, src_low, src_high)?;
        Ok(Some(5))
    }

    /// Fuse the exact five-op APX POP2 shape emitted by the x86 lifter.
    pub(crate) fn try_lower_jit_pop2(
        &mut self,
        ops: &[rax_smir::ir::ops::SmirOp],
        idx: usize,
        virtual_definitions: &HashMap<VReg, usize>,
        virtual_uses: &HashMap<VReg, usize>,
    ) -> Result<Option<usize>, LowerError> {
        let rsp = VReg::Arch(ArchReg::X86(X86Reg::Rsp));
        let Some(first) = ops.get(idx) else {
            return Ok(None);
        };
        let tmp_low = match first.kind {
            OpKind::Load {
                dst: temporary @ VReg::Virtual(_),
                addr: Address::Direct(base),
                width: MemWidth::B8,
                sign: SignExtend::Zero,
            } if base == rsp => temporary,
            _ => return Ok(None),
        };
        let second = match ops.get(idx + 1) {
            Some(op) if op.guest_pc == first.guest_pc => op,
            _ => return Ok(None),
        };
        let tmp_high = match &second.kind {
            OpKind::Load {
                dst: temporary @ VReg::Virtual(_),
                addr,
                width: MemWidth::B8,
                sign: SignExtend::Zero,
            } if *addr == Address::base_off(rsp, 8) => *temporary,
            _ => return Ok(None),
        };
        let Some(add) = ops.get(idx + 2).filter(|op| op.guest_pc == first.guest_pc) else {
            return Ok(None);
        };
        let Some(low_commit) = ops.get(idx + 3).filter(|op| op.guest_pc == first.guest_pc) else {
            return Ok(None);
        };
        let Some(high_commit) = ops.get(idx + 4).filter(|op| op.guest_pc == first.guest_pc) else {
            return Ok(None);
        };
        let dst_low = match low_commit.kind {
            OpKind::Mov {
                dst: destination @ VReg::Arch(ArchReg::X86(reg)),
                src: SrcOperand::Reg(source),
                width: OpWidth::W64,
            } if reg.gpr_index().is_some() && destination != rsp && source == tmp_low => {
                destination
            }
            _ => return Ok(None),
        };
        let dst_high = match high_commit.kind {
            OpKind::Mov {
                dst: destination @ VReg::Arch(ArchReg::X86(reg)),
                src: SrcOperand::Reg(source),
                width: OpWidth::W64,
            } if reg.gpr_index().is_some() && destination != rsp && source == tmp_high => {
                destination
            }
            _ => return Ok(None),
        };
        if dst_low == dst_high
            || !matches!(
                add.kind,
                OpKind::Add {
                    dst,
                    src1,
                    src2: SrcOperand::Imm(16),
                    width: OpWidth::W64,
                    flags: FlagUpdate::None,
                } if dst == rsp && src1 == rsp
            )
            || virtual_definitions.get(&tmp_low) != Some(&1)
            || virtual_uses.get(&tmp_low) != Some(&1)
            || virtual_definitions.get(&tmp_high) != Some(&1)
            || virtual_uses.get(&tmp_high) != Some(&1)
        {
            return Ok(None);
        }

        self.emit_jit_pair_op(first.guest_pc, true, dst_low, dst_high)?;
        Ok(Some(5))
    }

    /// Fuse the exact POP shapes emitted by the x86 lifter. The memory helper
    /// runs against the pre-increment RSP snapshot and exits before any state
    /// commit on fault. Ordinary destinations then increment RSP; POP RSP uses
    /// the loaded value directly; POP SP stages the value on the host stack so
    /// full-width increment carries are retained before the low-16-bit merge.
    pub(crate) fn try_lower_jit_pop(
        &mut self,
        ops: &[rax_smir::ir::ops::SmirOp],
        idx: usize,
        virtual_definitions: &HashMap<VReg, usize>,
        virtual_uses: &HashMap<VReg, usize>,
    ) -> Result<Option<usize>, LowerError> {
        let rsp = VReg::Arch(ArchReg::X86(X86Reg::Rsp));
        let load = match ops.get(idx) {
            Some(op) => op,
            None => return Ok(None),
        };
        let (popped, mem_width, delta, stack_width, segmented) = match &load.kind {
            OpKind::Load {
                dst,
                addr,
                width,
                sign: SignExtend::Zero,
            } => {
                let Some((stack_width, segmented)) = match_x86_stack_address(addr) else {
                    return Ok(None);
                };
                let valid_width = match stack_width {
                    OpWidth::W64 => matches!(width, MemWidth::B2 | MemWidth::B8),
                    OpWidth::W32 | OpWidth::W16 => matches!(width, MemWidth::B2 | MemWidth::B4),
                    _ => false,
                };
                if !valid_width {
                    return Ok(None);
                }
                (
                    *dst,
                    *width,
                    i64::from(width.bytes()),
                    stack_width,
                    segmented,
                )
            }
            _ => return Ok(None),
        };
        let stack_addr = make_x86_stack_address(stack_width, segmented, 0);

        if let VReg::Arch(ArchReg::X86(reg)) = popped {
            if reg.gpr_index().is_none() || popped == rsp {
                return Ok(None);
            }
            let increment = match ops.get(idx + 1) {
                Some(op) if op.guest_pc == load.guest_pc => op,
                _ => return Ok(None),
            };
            if !matches!(
                increment.kind,
                OpKind::Add {
                    dst,
                    src1,
                    src2: SrcOperand::Imm(amount),
                    width,
                    flags: FlagUpdate::None,
                } if dst == rsp && src1 == rsp && amount == delta && width == stack_width
            ) {
                return Ok(None);
            }

            self.emit_jit_mem_op(
                load.guest_pc,
                true,
                Some(popped),
                None,
                None,
                None,
                None,
                &stack_addr,
                mem_width,
                SignExtend::Zero,
                0,
            )?;
            self.lower_state_backed_stack_gpr_alu(
                false,
                rsp,
                rsp,
                &SrcOperand::Imm(delta),
                stack_width,
                FlagUpdate::None,
            )?;
            return Ok(Some(2));
        }

        let VReg::Virtual(_) = popped else {
            return Ok(None);
        };
        if virtual_definitions.get(&popped) != Some(&1) || virtual_uses.get(&popped) != Some(&1) {
            return Ok(None);
        }

        if (stack_width == OpWidth::W64 && mem_width == MemWidth::B8)
            || (matches!(stack_width, OpWidth::W32 | OpWidth::W16) && mem_width == MemWidth::B4)
        {
            let expected_mov_w = if mem_width == MemWidth::B8 {
                OpWidth::W64
            } else {
                OpWidth::W32
            };
            let commit = match ops.get(idx + 1) {
                Some(op) if op.guest_pc == load.guest_pc => op,
                _ => return Ok(None),
            };
            if !matches!(
                commit.kind,
                OpKind::Mov {
                    dst,
                    src: SrcOperand::Reg(src),
                    width,
                } if dst == rsp && src == popped && width == expected_mov_w
            ) {
                return Ok(None);
            }
            self.emit_jit_mem_op(
                load.guest_pc,
                true,
                Some(rsp),
                None,
                None,
                None,
                None,
                &stack_addr,
                mem_width,
                SignExtend::Zero,
                0,
            )?;
            return Ok(Some(2));
        }

        let increment = match ops.get(idx + 1) {
            Some(op) if op.guest_pc == load.guest_pc => op,
            _ => return Ok(None),
        };
        let incremented = match increment.kind {
            OpKind::Add {
                dst: temporary @ VReg::Virtual(_),
                src1,
                src2: SrcOperand::Imm(2),
                width,
                flags: FlagUpdate::None,
            } if src1 == rsp && width == stack_width => temporary,
            _ => return Ok(None),
        };
        if virtual_definitions.get(&incremented) != Some(&1)
            || virtual_uses.get(&incremented) != Some(&1)
        {
            return Ok(None);
        }
        let increment_commit = match ops.get(idx + 2) {
            Some(op) if op.guest_pc == load.guest_pc => op,
            _ => return Ok(None),
        };
        let low_commit = match ops.get(idx + 3) {
            Some(op) if op.guest_pc == load.guest_pc => op,
            _ => return Ok(None),
        };
        if !matches!(
            increment_commit.kind,
            OpKind::Mov {
                dst,
                src: SrcOperand::Reg(src),
                width,
            } if dst == rsp && src == incremented && width == stack_width
        ) || !matches!(
            low_commit.kind,
            OpKind::Mov {
                dst,
                src: SrcOperand::Reg(src),
                width: OpWidth::W16,
            } if dst == rsp && src == popped
        ) {
            return Ok(None);
        }

        // Reserve 16 bytes without changing flags. The helper stores its
        // zero-extended return value at the caller-owned top slot. Its fault
        // path removes this reservation before returning to the trampoline.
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
            &stack_addr,
            MemWidth::B2,
            SignExtend::Zero,
            16,
        )?;
        self.lower_state_backed_stack_gpr_alu(
            false,
            rsp,
            rsp,
            &SrcOperand::Imm(2),
            stack_width,
            FlagUpdate::None,
        )?;

        // At this point GuestRegs.gpr[RSP] contains old_rsp + 2. Merge the
        // staged POP value into only its low 16 bits, preserving the carry into
        // bit 16 and every live guest register and flag.
        {
            let mut emitter = X86Emitter::new(&mut self.code);
            emitter.emit_push(PhysReg::Rax);
            emitter.emit_push(PhysReg::Rcx);
        }
        self.emit_load_state_ptr_rax();
        {
            let mut emitter = X86Emitter::new(&mut self.code);
            emitter.emit_mov_rm(PhysReg::Rcx, PhysReg::Rsp, 16, OpWidth::W16);
            emitter.emit_mov_mr(PhysReg::Rax, 4 * 8, PhysReg::Rcx, OpWidth::W16);
            emitter.emit_pop(PhysReg::Rcx);
            emitter.emit_pop(PhysReg::Rax);
            emitter.emit_lea(PhysReg::Rsp, PhysReg::Rsp, 16);
        }
        Ok(Some(4))
    }

    /// Fuse a lifted PUSH into one fault-precise helper store followed by the
    /// state-backed RSP commit. The helper observes the old state snapshot and
    /// stores at `old_rsp - width`; only its success path performs the SUB.
    pub(crate) fn try_lower_jit_push(
        &mut self,
        ops: &[rax_smir::ir::ops::SmirOp],
        idx: usize,
        virtual_definitions: &HashMap<VReg, usize>,
        virtual_uses: &HashMap<VReg, usize>,
    ) -> Result<Option<usize>, LowerError> {
        let rsp = VReg::Arch(ArchReg::X86(X86Reg::Rsp));
        let (sub_index, store_index, snapshot) = match ops.get(idx).map(|op| &op.kind) {
            Some(OpKind::Mov {
                dst: temporary @ VReg::Virtual(_),
                src: SrcOperand::Reg(source),
                width: OpWidth::W16 | OpWidth::W32 | OpWidth::W64,
            }) if *source == rsp => (idx + 1, idx + 2, Some(*temporary)),
            _ => (idx, idx + 1, None),
        };
        let sub = match ops.get(sub_index) {
            Some(op) => op,
            None => return Ok(None),
        };
        let (delta, stack_width) = match sub.kind {
            OpKind::Sub {
                dst,
                src1,
                src2: SrcOperand::Imm(delta @ (2 | 8)),
                width: OpWidth::W64,
                flags: FlagUpdate::None,
            } if dst == rsp && src1 == rsp => (delta, OpWidth::W64),
            OpKind::Sub {
                dst,
                src1,
                src2: SrcOperand::Imm(delta @ (2 | 4)),
                width: stack_width @ (OpWidth::W32 | OpWidth::W16),
                flags: FlagUpdate::None,
            } if dst == rsp && src1 == rsp => (delta, stack_width),
            _ => return Ok(None),
        };
        let store = match ops.get(store_index) {
            Some(op) if op.guest_pc == sub.guest_pc => op,
            _ => return Ok(None),
        };
        if snapshot.is_some_and(|_| ops[idx].guest_pc != sub.guest_pc) {
            return Ok(None);
        }
        let expected_width = match delta {
            2 => MemWidth::B2,
            4 => MemWidth::B4,
            _ => MemWidth::B8,
        };
        let OpKind::Store { src, addr, width } = &store.kind else {
            return Ok(None);
        };
        let Some((addr_stack_width, segmented)) = match_x86_stack_address(addr) else {
            return Ok(None);
        };
        if addr_stack_width != stack_width || *width != expected_width {
            return Ok(None);
        }
        let store_source = *src;
        let (source, consumed) = if let Some(temporary) = snapshot {
            let expected_snapshot_width = match delta {
                2 => OpWidth::W16,
                4 => OpWidth::W32,
                _ => OpWidth::W64,
            };
            if store_source != temporary
                || !matches!(ops[idx].kind, OpKind::Mov { width, .. } if width == expected_snapshot_width)
                || virtual_definitions.get(&temporary) != Some(&1)
                || virtual_uses.get(&temporary) != Some(&1)
            {
                return Ok(None);
            }
            (rsp, 3)
        } else {
            let source_valid = matches!(store_source, VReg::Imm(_))
                || matches!(store_source, VReg::Arch(ArchReg::X86(reg)) if reg.gpr_index().is_some());
            if store_source == rsp || !source_valid {
                return Ok(None);
            }
            (store_source, 2)
        };

        let address = make_x86_stack_address(stack_width, segmented, -delta);
        let (source_reg, source_imm) = match source {
            VReg::Imm(value) => (None, Some(value)),
            register => (Some(register), None),
        };
        self.emit_jit_mem_op(
            store.guest_pc,
            false,
            None,
            None,
            source_reg,
            source_imm,
            None,
            &address,
            expected_width,
            SignExtend::Zero,
            0,
        )?;
        self.lower_state_backed_stack_gpr_alu(
            true,
            rsp,
            rsp,
            &SrcOperand::Imm(delta),
            stack_width,
            FlagUpdate::None,
        )?;
        Ok(Some(consumed))
    }
}
