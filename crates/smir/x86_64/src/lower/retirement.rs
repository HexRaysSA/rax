//! Exact instruction retirement across native fallthroughs, branches, and loop exits.

use super::*;

/// Whether code of the operation leaves the region only through an exit that
/// adds the pending count, and calls no helper that depends on it.
fn leaves_only_through_counting_exits(kind: &OpKind) -> bool {
    matches!(
        kind,
        OpKind::Nop
            | OpKind::Mov { .. }
            | OpKind::Add { .. }
            | OpKind::Adc { .. }
            | OpKind::Sub { .. }
            | OpKind::Sbb { .. }
            | OpKind::Neg { .. }
            | OpKind::Inc { .. }
            | OpKind::Dec { .. }
            | OpKind::MulU { .. }
            | OpKind::MulS { .. }
            | OpKind::DivU { .. }
            | OpKind::DivS { .. }
            | OpKind::And { .. }
            | OpKind::AndNot { .. }
            | OpKind::Or { .. }
            | OpKind::Xor { .. }
            | OpKind::Not { .. }
            | OpKind::Cmp { .. }
            | OpKind::Test { .. }
            | OpKind::TestCondition { .. }
            | OpKind::SetCC { .. }
            | OpKind::CMove { .. }
            | OpKind::Select { .. }
            | OpKind::Shl { .. }
            | OpKind::Shr { .. }
            | OpKind::Sar { .. }
            | OpKind::Shld { .. }
            | OpKind::Shrd { .. }
            | OpKind::Rol { .. }
            | OpKind::Ror { .. }
            | OpKind::Rcl { .. }
            | OpKind::Rcr { .. }
            | OpKind::Bt { .. }
            | OpKind::Bts { .. }
            | OpKind::Btr { .. }
            | OpKind::Btc { .. }
            | OpKind::Bsf { .. }
            | OpKind::Bsr { .. }
            | OpKind::Bswap { .. }
            | OpKind::ZeroExtend { .. }
            | OpKind::SignExtend { .. }
            | OpKind::Truncate { .. }
            | OpKind::Cwd { .. }
            | OpKind::Lea { .. }
            | OpKind::X86Lea { .. }
            | OpKind::Xchg { .. }
            | OpKind::Load { .. }
            | OpKind::Store { .. }
            | OpKind::X86String { .. }
            | OpKind::SetAC { .. }
            | OpKind::X86SwapGs { .. }
            | OpKind::X86X87Control { .. }
            | OpKind::X86X87Data { .. }
            | OpKind::VLoad { .. }
            | OpKind::VStore { .. }
            | OpKind::VMov { .. }
            | OpKind::VAnd { .. }
            | OpKind::VAndNot { .. }
            | OpKind::VOr { .. }
            | OpKind::VXor { .. }
            | OpKind::VAdd { .. }
            | OpKind::VSub { .. }
            | OpKind::VInterleave { .. }
            | OpKind::VShuffle { .. }
            | OpKind::VBroadcast { .. }
            | OpKind::VInsertLane { .. }
            | OpKind::VExtractLane { .. }
    )
}

impl X86_64Lowerer {
    pub(super) fn lower_blocks_in_layout(
        &mut self,
        func: &SmirFunction,
        analyses: &mut X86BlockAnalyses,
    ) -> Result<(), LowerError> {
        let blocks: Vec<&SmirBlock> = func
            .get_block(func.entry)
            .into_iter()
            .chain(func.blocks.iter().filter(|b| b.id != func.entry))
            .collect();
        let batch = self.x86_instruction_retirement
            && self.jit_fault_deopt_guards
            && self.block_phis.is_empty();
        let combined = if batch {
            self.combined_blocks(func, &blocks)
        } else {
            vec![false; blocks.len()]
        };
        let flag_uses: Vec<_> = blocks.iter().map(|block| self.flag_use(block)).collect();
        let parks = jit::parking_blocks(&flag_uses, &combined);
        self.begin_parked_flags(&parks);
        self.retirement_edge_stubs.clear();
        self.helper_blocks.clear();
        let cyclic = jit::blocks_in_cycles(func);
        let has_compact_blocks = self.has_compact_blocks();
        let executes_once = |block: &BlockId| has_compact_blocks && !cyclic.contains(block);
        self.pending_counts.clear();
        if batch {
            self.assign_pending_counts(&blocks, &combined, &cyclic);
        }
        let mut runs = if self.has_access_runs() {
            jit::access_runs(&blocks, &flag_uses, &combined)
        } else {
            Vec::new()
        };
        let mut missed_runs = Vec::new();
        let mut host_misses = Vec::new();
        let mut index = 0;
        while index < blocks.len() {
            let block = blocks[index];
            self.compact_block = executes_once(&block.id);
            if let Some(run) = runs.get_mut(index).and_then(Option::take) {
                let last = index + run.len() - 1;
                self.block_offsets.insert(block.id, self.code.position());
                self.begin_block_flags(flag_uses[last], parks[last]);
                missed_runs.push(self.emit_access_run(&run, index)?);
                self.end_block_flags(flag_uses[last])?;
                index = last + 1;
                continue;
            }
            let next = blocks.get(index + 1).filter(|_| batch);
            self.next_layout_block = next.map(|b| b.id);
            let helper_calls = self.helper_call_count;
            let analysis = analyses.remove(&block.id);
            self.begin_block_flags(flag_uses[index], parks[index]);
            if let Some(access) = self.host_operands.get(block.id).cloned() {
                self.block_offsets.insert(block.id, self.code.position());
                self.unpublished_retirement = self.pending_count(block.id);
                host_misses.extend(self.emit_host_access(&access)?);
                self.end_block_flags(flag_uses[index])?;
                self.finish_block(block)?;
                index += 1;
                continue;
            }
            self.lower_counted_block(block, analysis, flag_uses[index])?;
            if self.helper_call_count != helper_calls {
                self.helper_blocks.insert(block.id);
            }
            index += 1;
        }
        // The edges from and to an instruction of a missed run do not count, as
        // in the hot code.
        for missed in missed_runs {
            let head = blocks[missed.first].id;
            let hot_code = self.block_offsets.get(&head).copied();
            self.begin_missed_run(&missed)?;
            self.compact_block = true;
            for index in missed.first..=missed.last {
                self.next_layout_block = blocks.get(index + 1).map(|next| next.id);
                self.begin_block_flags(flag_uses[index], parks[index]);
                self.lower_counted_block(blocks[index], None, flag_uses[index])?;
            }
            self.end_missed_run(&missed);
            // Jumps lead to the hot code. No jump leads into the run.
            self.block_offsets
                .extend(hot_code.map(|position| (head, position)));
        }
        for miss in &host_misses {
            self.emit_host_miss(miss)?;
        }
        self.next_layout_block = None;
        // Checked retirement graphs have no phi nodes. The edge counts before
        // budget or exit logic.
        for (patch, source, target, count) in std::mem::take(&mut self.retirement_edge_stubs) {
            self.patch_rel32_to_current(patch)?;
            self.compact_block = executes_once(&source) || executes_once(&target);
            self.emit_x86_retirement_count(count);
            self.emit_branch_edge(source, target)?;
        }
        self.unpublished_retirement = 0;
        self.compact_block = false;
        Ok(())
    }

    /// Lower the block with its pending count.
    fn lower_counted_block(
        &mut self,
        block: &SmirBlock,
        analysis: Option<X86BlockAnalysis>,
        flag_use: jit::FlagUse,
    ) -> Result<(), LowerError> {
        self.unpublished_retirement = self.pending_count(block.id);
        self.instruction_end = self.end_of_instruction(block);
        let lowered = if self.staged_blocks.contains(&block.id) {
            self.lower_staged_block(block)
        } else if self.split_blocks.contains(&block.id) {
            self.lower_split_block(block)
        } else {
            self.lower_block(block, analysis)
        };
        let lowered = lowered.and_then(|()| self.end_block_flags(flag_use));
        let hidden = std::mem::take(&mut self.retirement_hidden_from_helper);
        let error = match lowered {
            Ok(()) if !hidden => return Ok(()),
            Ok(()) => LowerError::UnsupportedOp {
                op: "helper call with instructions that are not counted".to_string(),
            },
            Err(error) => error,
        };
        self.refused_block = Some(block.id);
        self.unpublished_retirement = 0;
        self.compact_block = false;
        Err(error)
    }

    /// Continue behind the block, and count its instruction there.
    pub(super) fn finish_block(&mut self, block: &SmirBlock) -> Result<(), LowerError> {
        let count = match block.terminator {
            Terminator::Branch { target } => self.edge_count(target, 1),
            // Each edge has its own count.
            Terminator::CondBranch { .. } => 0,
            // CALL retires in its helper only after the return-address push.
            Terminator::Call { .. } => 0,
            // JIT near indirect JMPs (`FF /4`) retire only after target load and
            // canonicality checks succeed inside `lower_terminator`.
            Terminator::IndirectBranch { .. } | Terminator::IndirectBranchMem { .. }
                if self.jit_fault_deopt_guards =>
            {
                0
            }
            _ => std::mem::take(&mut self.unpublished_retirement) + 1,
        };
        self.emit_x86_retirement_count(count);
        self.lower_terminator(block.id, &block.terminator)
    }

    /// Guest PC behind the only instruction of the block.
    fn end_of_instruction(&self, block: &SmirBlock) -> Option<u64> {
        let key = (block.id, block.guest_pc);
        let length = self.x86_instruction_bytes.get(&key)?.guest_len() as u64;
        let end = block.guest_pc.wrapping_add(length);
        let mode32 = self.x86_mode32 || self.x86_mode16;
        Some(if mode32 { end & 0xFFFF_FFFF } else { end })
    }

    /// For each block of the layout, whether it leaves its count to the next
    /// one. That is so on an ordinary edge into an instruction without another
    /// predecessor whose exits and helpers know the instructions that are not
    /// counted yet.
    fn combined_blocks(&self, func: &SmirFunction, blocks: &[&SmirBlock]) -> Vec<bool> {
        let mut incoming = rax_smir::hash::FastHashMap::default();
        for block in &func.blocks {
            let mut add = |target| *incoming.entry(target).or_insert(0usize) += 1;
            match block.terminator {
                Terminator::Branch { target } => add(target),
                Terminator::CondBranch {
                    true_target,
                    false_target,
                    ..
                } => {
                    add(true_target);
                    add(false_target);
                }
                _ => block.terminator.successors().into_iter().for_each(add),
            }
        }
        let combines = |block: &SmirBlock, next: &SmirBlock| {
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
                && (self.can_batch_retirement(next) || self.can_end_retirement_batch(next))
        };
        let mut combined: Vec<bool> = blocks
            .windows(2)
            .map(|pair| combines(pair[0], pair[1]))
            .collect();
        combined.resize(blocks.len(), false);
        combined
    }

    /// What the code of the block does with the status flags. Code that is not
    /// made from the operations of the block counts as a reader.
    fn flag_use(&self, block: &SmirBlock) -> jit::FlagUse {
        if !self.lowers_operations(block.id) {
            return jit::FlagUse::Reads;
        }
        match self.host_operands.get(block.id) {
            Some(access) => access.flag_use(),
            None => jit::FlagUse::of(block),
        }
    }

    /// Whether the code of a block is made from its operations.
    pub(super) fn lowers_operations(&self, block: BlockId) -> bool {
        !self.native_exits.contains_key(&block)
            && !self.fallback_blocks.contains_key(&block)
            && !self.staged_blocks.contains(&block)
            && !self.split_blocks.contains(&block)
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

    /// Whether the block can start with completed instructions that are not
    /// counted.
    pub(super) fn accepts_pending_count(&self, block: &SmirBlock) -> bool {
        self.native_exits.contains_key(&block.id)
            || self.can_batch_retirement(block)
            || self.can_end_retirement_batch(block)
    }

    /// Whether the block can execute with completed instructions in front of it
    /// that are not counted, and leave its own to its successor.
    ///
    /// Every exit of such a block goes through [`Self::emit_native_exit`] or the
    /// fault exit of a memory helper, which add the pending count. No helper
    /// that it calls reads the count, which [`Self::note_helper_retirement`]
    /// verifies.
    fn can_batch_retirement(&self, block: &SmirBlock) -> bool {
        if self.native_exits.contains_key(&block.id)
            || self.fallback_blocks.contains_key(&block.id)
            || self.staged_blocks.contains(&block.id)
            || self.split_blocks.contains(&block.id)
            || !self
                .x86_instruction_bytes
                .contains_key(&(block.id, block.guest_pc))
            || !block
                .ops
                .iter()
                .all(|op| leaves_only_through_counting_exits(&op.kind))
        {
            return false;
        }
        match block.terminator {
            Terminator::Branch { .. } => true,
            // An exit at the instruction itself is a trap. Such a branch counts
            // only on its other edge.
            Terminator::CondBranch { true_target, .. } => {
                self.native_exits.get(&true_target) != Some(&block.guest_pc)
            }
            _ => false,
        }
    }

    /// Whether the block counts itself and the instructions in front of it
    /// where it publishes the guest state.
    fn can_end_retirement_batch(&self, block: &SmirBlock) -> bool {
        if self.native_exits.contains_key(&block.id)
            || self.staged_blocks.contains(&block.id)
            || self.split_blocks.contains(&block.id)
        {
            return false;
        }
        if self.fallback_blocks.contains_key(&block.id) {
            return true;
        }
        let neutral = || {
            block
                .ops
                .iter()
                .all(|op| leaves_only_through_counting_exits(&op.kind))
        };
        match block.terminator {
            Terminator::Call { .. } => self.call_helpers && neutral(),
            Terminator::IndirectBranch { .. } | Terminator::IndirectBranchMem { .. } => {
                self.jit_fault_deopt_guards && neutral()
            }
            Terminator::Return { .. } => {
                self.jit_fault_deopt_guards
                    && self.mem_helpers
                    && x86_near_return_terminal_shape_valid(
                        block,
                        &self.x86_instruction_bytes,
                        self.x86_lift_mode(),
                    )
                    .is_some()
            }
            _ => false,
        }
    }

    /// Count the instructions that are pending, for a helper that reads or
    /// publishes the count. `state` holds the state pointer, and the guest
    /// flags are on the stack.
    pub(super) fn publish_retirement_for_helper(&mut self, state: PhysReg) {
        let count = std::mem::take(&mut self.unpublished_retirement);
        self.emit_add_retired_count(state, count);
    }

    /// `state.retired_count += count`. Changes the flags.
    pub(super) fn emit_add_retired_count(&mut self, state: PhysReg, count: i32) {
        if count != 0 {
            X86Emitter::new(&mut self.code).emit_alu_mi_disp(
                0,
                state,
                crate::X86_GUEST_RETIRED_COUNT_OFFSET,
                DispSize::Auto,
                i64::from(count),
                OpWidth::W64,
            );
        }
    }

    /// Record the call of a helper that must not run with pending instructions.
    pub(super) fn note_helper_retirement(&mut self, offset: i32) {
        self.retirement_hidden_from_helper |= self.unpublished_retirement != 0
            && !matches!(
                offset,
                crate::X86_GUEST_LOAD_FN_OFFSET
                    | crate::X86_GUEST_STORE_FN_OFFSET
                    | crate::X86_GUEST_VEC_LOAD_FN_OFFSET
                    | crate::X86_GUEST_VEC_STORE_FN_OFFSET
                    | crate::X86_GUEST_PAIR_LOAD_FN_OFFSET
                    | crate::X86_GUEST_PAIR_STORE_FN_OFFSET
                    | crate::X86_GUEST_ENTER_FN_OFFSET
                    | crate::X86_GUEST_STRING_OP_FN_OFFSET
                    | crate::X86_GUEST_X87_OP_FN_OFFSET
            );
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
        if self.compact_block {
            self.emit_shared_call(jit::SharedCode::Retire { count });
        } else {
            self.emit_retirement_update(count);
        }
    }

    /// Add to the count of completed instructions. No register and no flag
    /// changes.
    pub(super) fn emit_retirement_update(&mut self, count: i32) {
        let offset = crate::X86_GUEST_RETIRED_COUNT_OFFSET;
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

    /// Registers for the transfer between the frame and the state, and whether
    /// they have a guest value.
    fn frame_transfer_registers(&self) -> ([PhysReg; 3], bool) {
        match self.lent_registers() {
            &[first, second, third, ..] => ([first, second, third], false),
            _ => ([PhysReg::Rax, PhysReg::Rcx, PhysReg::Rdx], true),
        }
    }

    /// Start to count in the frame. No flag changes.
    pub(super) fn initialize_frame_retirement(&mut self) {
        let Some((retired, budget)) = self.local_retirement else {
            return;
        };
        let ([value, ..], saves) = self.frame_transfer_registers();
        let (rbp, width) = (PhysReg::Rbp, OpWidth::W64);
        let mut e = X86Emitter::new(&mut self.code);
        e.emit_mov_mi_disp(rbp, retired, DispSize::Auto, 0, width);
        if saves {
            e.emit_push(value);
        }
        e.emit_mov_rm(value, rbp, X86_STATE_PTR_AT_RBP, width);
        e.emit_mov_rm(value, value, crate::X86_GUEST_LOOP_BUDGET_OFFSET, width);
        e.emit_mov_mr(rbp, budget, value, width);
        if saves {
            e.emit_pop(value);
        }
    }

    /// Add the count of the frame to the state and store the budget. No flag
    /// changes. The registers that the region has borrowed are not returned yet.
    pub(super) fn publish_frame_retirement(&mut self) {
        let Some((retired, budget)) = self.local_retirement else {
            return;
        };
        let (registers, saves) = self.frame_transfer_registers();
        let [state, value, total] = registers;
        let (rbp, width) = (PhysReg::Rbp, OpWidth::W64);
        let (count_at, budget_at) = (
            crate::X86_GUEST_RETIRED_COUNT_OFFSET,
            crate::X86_GUEST_LOOP_BUDGET_OFFSET,
        );
        let mut e = X86Emitter::new(&mut self.code);
        if saves {
            registers.map(|register| e.emit_push(register));
        }
        e.emit_mov_rm(state, rbp, X86_STATE_PTR_AT_RBP, width);
        e.emit_mov_rm(value, rbp, retired, width);
        e.emit_mov_rm(total, state, count_at, width);
        e.emit_lea_sib(value, Some(value), total, 1, 0);
        e.emit_mov_mr(state, count_at, value, width);
        e.emit_mov_rm(value, rbp, budget, width);
        e.emit_mov_mr(state, budget_at, value, width);
        if saves {
            e.emit_pop(total);
            e.emit_pop(value);
            e.emit_pop(state);
        }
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
        let budget_off = crate::X86_GUEST_LOOP_BUDGET_OFFSET;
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
            crate::X86_GUEST_EXIT_REQUEST_PTR_OFFSET,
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
