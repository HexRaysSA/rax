//! Exact instruction retirement across native fallthroughs, branches, and loop exits.

use super::*;

impl X86_64Lowerer {
    pub(super) fn lower_blocks_in_layout(
        &mut self,
        func: &SmirFunction,
        analyses: &mut X86BlockAnalyses,
    ) -> Result<(), LowerError> {
        let mut blocks = func
            .get_block(func.entry)
            .into_iter()
            .chain(func.blocks.iter().filter(|b| b.id != func.entry))
            .peekable();
        let batch = self.x86_instruction_retirement
            && self.jit_fault_deopt_guards
            && self.block_phis.is_empty();
        let mut incoming = crate::smir::FastHashMap::default();
        if batch {
            for b in &func.blocks {
                let mut add = |target| *incoming.entry(target).or_insert(0usize) += 1;
                match b.terminator {
                    Terminator::Branch { target } => add(target),
                    Terminator::CondBranch {
                        true_target,
                        false_target,
                        ..
                    } => {
                        add(true_target);
                        add(false_target);
                    }
                    _ => b.terminator.successors().into_iter().for_each(add),
                }
            }
        }
        self.retirement_edge_stubs.clear();
        let mut count = 1i32;
        while let Some(block) = blocks.next() {
            let next = blocks.peek().copied();
            self.next_layout_block = next.filter(|_| batch).map(|b| b.id);
            // Only cross an ordinary edge into a single-entry, infallible
            // scalar instruction. Helper-owned retirement (CALL, fallback,
            // etc.) must never participate at either end of a batch.
            let combine = batch
                && next.is_some_and(|next| {
                    let continues = match block.terminator {
                        Terminator::Branch { target } => target == next.id,
                        Terminator::CondBranch {
                            true_target,
                            false_target,
                            ..
                        } => {
                            true_target != false_target
                                && (true_target == next.id || false_target == next.id)
                        }
                        _ => false,
                    };
                    continues
                        && incoming.get(&next.id) == Some(&1)
                        && !self.native_exit_edges.contains_key(&(block.id, next.id))
                        && self.can_batch_retirement(block)
                        && self.can_batch_retirement(next)
                });
            self.block_retirement_count = if combine { 0 } else { count };
            self.fallthrough_retirement_count = if combine { count } else { 0 };
            self.lower_block(block, analyses.remove(&block.id))?;
            count = self.fallthrough_retirement_count + 1;
        }
        self.next_layout_block = None;
        self.block_retirement_count = 1;
        self.fallthrough_retirement_count = 0;
        // Checked retirement graphs have no phi nodes. Each side exit
        // publishes its own completed prefix before budget or exit logic.
        for (patch, source, target, count) in std::mem::take(&mut self.retirement_edge_stubs) {
            self.patch_rel32_to_current(patch)?;
            self.emit_x86_retirement_count(count);
            self.emit_branch_edge(source, target)?;
        }
        Ok(())
    }

    pub(super) fn can_keep_retirement_in_frame(&self, func: &SmirFunction) -> bool {
        self.x86_instruction_retirement
            && self.jit_fault_deopt_guards
            && self.budgeted_native_exit_edges
            && !self.native_exit_edges.is_empty()
            && func.blocks.iter().all(|block| {
                self.native_exits.contains_key(&block.id)
                    || (block.phis.is_empty() && self.can_batch_retirement(block))
            })
    }

    fn can_batch_retirement(&self, block: &SmirBlock) -> bool {
        if self.native_exits.contains_key(&block.id) || self.fallback_blocks.contains_key(&block.id)
        {
            return false;
        }
        // Restrict to decoded legacy scalar register/immediate forms. This
        // excludes byte-driven replay and helper/fault paths even when O2
        // removes all semantic ops at a guest instruction boundary.
        let Some(insn) = self.x86_instruction_bytes.get(&(block.id, block.guest_pc)) else {
            return false;
        };
        let mut bytes = insn.as_slice();
        if self.x86_lift_mode() == crate::smir::lift::x86_64::X86LiftMode::Mode64
            && matches!(bytes.first(), Some(0x40..=0x4f))
        {
            bytes = &bytes[1..];
        }
        if !block.ops.iter().all(|op| {
            matches!(
                op.kind,
                OpKind::Nop
                    | OpKind::Mov { .. }
                    | OpKind::Add { .. }
                    | OpKind::Adc { .. }
                    | OpKind::Sub { .. }
                    | OpKind::Sbb { .. }
                    | OpKind::Inc { .. }
                    | OpKind::Dec { .. }
                    | OpKind::And { .. }
                    | OpKind::Or { .. }
                    | OpKind::Xor { .. }
                    | OpKind::Cmp { .. }
                    | OpKind::Test { .. }
                    | OpKind::TestCondition { .. }
            )
        }) {
            return false;
        }
        if let Terminator::CondBranch { true_target, .. } = block.terminator {
            return self.native_exits.get(&true_target) != Some(&block.guest_pc)
                && matches!(bytes, [0x70..=0x7f, _] | [0x0f, 0x80..=0x8f, ..]);
        }
        if !matches!(block.terminator, Terminator::Branch { .. }) {
            return false;
        }
        match bytes {
            [0x90] | [0x3c | 0x3d | 0xa8 | 0xa9 | 0xb0..=0xbf, ..] => true,
            [0xfe | 0xff, modrm] => *modrm >= 0xc0 && (*modrm >> 3) & 7 <= 1,
            [op, modrm, ..] if *modrm >= 0xc0 => matches!(op,
                0x00..=0x03 | 0x08..=0x0b | 0x10..=0x13 | 0x18..=0x1b |
                0x20..=0x23 | 0x28..=0x2b | 0x30..=0x33 | 0x38..=0x3b |
                0x80 | 0x81 | 0x83..=0x85 | 0x88..=0x8b),
            _ => false,
        }
    }

    /// Commit one completed guest instruction without changing guest registers
    /// or flags. The state pointer is an aligned live GuestRegs for this call.
    pub(crate) fn emit_x86_retirement(&mut self) {
        self.emit_x86_retirement_count(1);
    }

    pub(super) fn emit_x86_retirement_count(&mut self, count: i32) {
        if !self.x86_instruction_retirement || count == 0 {
            return;
        }
        let offset = crate::smir::lower::X86_GUEST_RETIRED_COUNT_OFFSET;
        let mut e = X86Emitter::new(&mut self.code);
        e.emit_push(PhysReg::Rax);
        if let Some((retired, _)) = self.local_retirement {
            e.emit_mov_rm(PhysReg::Rax, PhysReg::Rbp, retired, OpWidth::W64);
            e.emit_lea(PhysReg::Rax, PhysReg::Rax, count);
            e.emit_mov_mr(PhysReg::Rbp, retired, PhysReg::Rax, OpWidth::W64);
            e.emit_pop(PhysReg::Rax);
            return;
        }
        e.emit_push(PhysReg::Rcx);
        e.emit_mov_rm(
            PhysReg::Rax,
            PhysReg::Rbp,
            X86_STATE_PTR_AT_RBP,
            OpWidth::W64,
        );
        e.emit_mov_rm(PhysReg::Rcx, PhysReg::Rax, offset, OpWidth::W64);
        e.emit_lea(PhysReg::Rcx, PhysReg::Rcx, count);
        e.emit_mov_mr(PhysReg::Rax, offset, PhysReg::Rcx, OpWidth::W64);
        e.emit_pop(PhysReg::Rcx);
        e.emit_pop(PhysReg::Rax);
    }

    pub(super) fn initialize_frame_retirement(&mut self) {
        let Some((retired, budget)) = self.local_retirement else {
            return;
        };
        let mut e = X86Emitter::new(&mut self.code);
        e.emit_mov_mi_disp(PhysReg::Rbp, retired, DispSize::Auto, 0, OpWidth::W64);
        e.emit_push(PhysReg::Rax);
        e.emit_mov_rm(
            PhysReg::Rax,
            PhysReg::Rbp,
            X86_STATE_PTR_AT_RBP,
            OpWidth::W64,
        );
        e.emit_mov_rm(
            PhysReg::Rax,
            PhysReg::Rax,
            crate::smir::lower::X86_GUEST_LOOP_BUDGET_OFFSET,
            OpWidth::W64,
        );
        e.emit_mov_mr(PhysReg::Rbp, budget, PhysReg::Rax, OpWidth::W64);
        e.emit_pop(PhysReg::Rax);
    }

    pub(super) fn publish_frame_retirement(&mut self) {
        let Some((retired, budget)) = self.local_retirement else {
            return;
        };
        let mut e = X86Emitter::new(&mut self.code);
        e.emit_push(PhysReg::Rax);
        e.emit_push(PhysReg::Rcx);
        self.code.emit_u8(0x9c); // pushfq
        let mut e = X86Emitter::new(&mut self.code);
        e.emit_mov_rm(
            PhysReg::Rax,
            PhysReg::Rbp,
            X86_STATE_PTR_AT_RBP,
            OpWidth::W64,
        );
        e.emit_mov_rm(PhysReg::Rcx, PhysReg::Rbp, retired, OpWidth::W64);
        e.emit_alu_mem_disp(
            0x00,
            PhysReg::Rcx,
            PhysReg::Rax,
            crate::smir::lower::X86_GUEST_RETIRED_COUNT_OFFSET,
            DispSize::Auto,
            OpWidth::W64,
            X86AluEncoding::RmReg,
        );
        e.emit_mov_rm(PhysReg::Rcx, PhysReg::Rbp, budget, OpWidth::W64);
        e.emit_mov_mr(
            PhysReg::Rax,
            crate::smir::lower::X86_GUEST_LOOP_BUDGET_OFFSET,
            PhysReg::Rcx,
            OpWidth::W64,
        );
        self.code.emit_u8(0x9d); // popfq
        let mut e = X86Emitter::new(&mut self.code);
        e.emit_pop(PhysReg::Rcx);
        e.emit_pop(PhysReg::Rax);
    }

    /// Lower a `GuestRegs::loop_budget`-guarded backward edge `(source -> target)`.
    ///
    /// Preserves all guest GPRs and `RFLAGS`. When `loop_budget <= 1` (including
    /// `0` for standalone frames and `1` for verify/single-slice runs), exits at
    /// `resume_pc`. Otherwise decrements `loop_budget` and branches natively to
    /// `target`.
    pub(crate) fn emit_budgeted_backedge_exit(
        &mut self,
        source: BlockId,
        target: BlockId,
        resume_pc: u64,
    ) -> Result<(), LowerError> {
        let budget_off = crate::smir::lower::X86_GUEST_LOOP_BUDGET_OFFSET;
        let mut e = X86Emitter::new(&mut self.code);
        let local = self.local_retirement.map(|(_, budget)| budget);
        if local.is_none() {
            e.emit_push(PhysReg::Rax);
        }
        e.emit_push(PhysReg::Rcx);
        // Flag-neutral asynchronous safepoint: check `*exit_request_ptr != 0`.
        // Uses only RCX + JRCXZ + MOV so guest RFLAGS stay completely intact.
        e.emit_mov_rm(
            PhysReg::Rcx,
            PhysReg::Rbp,
            X86_STATE_PTR_AT_RBP,
            OpWidth::W64,
        );
        e.emit_mov_rm(
            PhysReg::Rcx,
            PhysReg::Rcx,
            crate::smir::lower::X86_GUEST_EXIT_REQUEST_PTR_OFFSET,
            OpWidth::W64,
        );
        drop(e);
        self.code.emit_bytes(&[0xe3, 0]); // jrcxz skip_kick (null ptr)
        let kick_null = self.code.position() - 1;
        X86Emitter::new(&mut self.code).emit_mov_rm(PhysReg::Rcx, PhysReg::Rcx, 0, OpWidth::W32);
        self.code.emit_bytes(&[0xe3, 0]); // jrcxz skip_kick (*ptr == 0)
        let kick_zero = self.code.position() - 1;
        let kick_jump = self.code.position();
        X86Emitter::new(&mut self.code).emit_jmp_rel32(0);
        let skip_kick = self.code.position();
        for patch in [kick_null, kick_zero] {
            let displacement = i8::try_from(skip_kick - (patch + 1)).map_err(|_| {
                LowerError::RelocationOutOfRange {
                    offset: patch,
                    target: skip_kick,
                }
            })? as u8;
            self.code.patch_u8(patch, displacement);
        }
        let mut e = X86Emitter::new(&mut self.code);
        let (base, budget) = if let Some(budget) = local {
            (PhysReg::Rbp, budget)
        } else {
            e.emit_mov_rm(
                PhysReg::Rax,
                PhysReg::Rbp,
                X86_STATE_PTR_AT_RBP,
                OpWidth::W64,
            );
            (PhysReg::Rax, budget_off)
        };
        e.emit_mov_rm(PhysReg::Rcx, base, budget, OpWidth::W64);
        // Both zero (standalone) and one (last iteration) exit without
        // updating the budget. JRCXZ and LEA leave guest flags live.
        self.code.emit_bytes(&[0xe3, 0]);
        let zero = self.code.position() - 1;
        X86Emitter::new(&mut self.code).emit_lea(PhysReg::Rcx, PhysReg::Rcx, -1);
        self.code.emit_bytes(&[0xe3, 0]);
        let one = self.code.position() - 1;
        let mut e = X86Emitter::new(&mut self.code);
        e.emit_mov_mr(base, budget, PhysReg::Rcx, OpWidth::W64);
        e.emit_pop(PhysReg::Rcx);
        if local.is_none() {
            e.emit_pop(PhysReg::Rax);
        }
        // Stage potentially large phi copies beyond both short branches.
        let jump_offset = self.code.position();
        X86Emitter::new(&mut self.code).emit_jmp_rel32(0);
        let cold = self.code.position();
        self.patch_rel32_to_current(kick_jump + 1)?;
        for patch in [zero, one] {
            let displacement =
                i8::try_from(cold - (patch + 1)).map_err(|_| LowerError::RelocationOutOfRange {
                    offset: patch,
                    target: cold,
                })? as u8;
            self.code.patch_u8(patch, displacement);
        }
        self.code.emit_u8(0x59); // pop rcx
        if local.is_none() {
            self.code.emit_u8(0x58); // pop rax
        }
        self.emit_native_exit(resume_pc);
        if self.target_has_phis(target) {
            self.patch_rel32_to_current(jump_offset + 1)?;
            self.emit_phi_edge_copies(source, target)?;
            let off = self.code.position();
            X86Emitter::new(&mut self.code).emit_jmp_rel32(0);
            self.pending_jumps
                .push((off + 1, target, RelocKind::PcRel32));
        } else {
            self.pending_jumps
                .push((jump_offset + 1, target, RelocKind::PcRel32));
        }
        Ok(())
    }
}
