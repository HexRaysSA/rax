//! Exact instruction retirement across native fallthroughs, branches, and loop exits.

use super::*;
use rax_smir::hash::FastHashMap;
use rax_smir::lower::positions;

/// Whether code of the operation leaves the region only through an exit that
/// adds the pending count, and calls no helper that depends on it.
pub(super) fn leaves_only_through_counting_exits(kind: &OpKind) -> bool {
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
            | OpKind::SetCF { .. }
            | OpKind::SetDF { .. }
            | OpKind::CmcCF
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
    ) || computes_registers(kind)
}

/// Whether the operation computes registers from registers, in most forms with
/// one instruction of the host. A failed alignment check is such an exit too.
fn computes_registers(kind: &OpKind) -> bool {
    matches!(
        kind,
        OpKind::X86CheckAlignment { .. }
            | OpKind::X86MovMask { .. }
            | OpKind::X86MovdQ { .. }
            | OpKind::X86PackedShift { .. }
            | OpKind::X86PackedShiftImm { .. }
            | OpKind::X86PackedShuffleImm { .. }
            | OpKind::X86PackedAlignRight { .. }
            | OpKind::X86FpCompare { .. }
            | OpKind::X86FpConvert { .. }
            | OpKind::X86FpBinary { .. }
            | OpKind::X86IntToFp { .. }
            | OpKind::X86FpToInt { .. }
            | OpKind::X86PackedFpConvert { .. }
            | OpKind::X86PackedIntToFp { .. }
            | OpKind::X86PackedFpToInt { .. }
            | OpKind::X86Sqrt { .. }
            | OpKind::X86Round { .. }
            | OpKind::X86Fma(..)
            | OpKind::X86Count { .. }
            | OpKind::X86Bls { .. }
            | OpKind::Bextr { .. }
            | OpKind::Bzhi { .. }
            | OpKind::Pdep { .. }
            | OpKind::Pext { .. }
            | OpKind::Popcnt { .. }
            | OpKind::Crc32C { .. }
            | OpKind::ClMul { .. }
            | OpKind::VMul { .. }
            | OpKind::VWidenMul { .. }
            | OpKind::VDiv { .. }
            | OpKind::VMax { .. }
            | OpKind::VMin { .. }
            | OpKind::VX86MinMax { .. }
            | OpKind::VFma { .. }
            | OpKind::VUnary { .. }
            | OpKind::VCmp { .. }
            | OpKind::VShift { .. }
            | OpKind::VByteShuffle { .. }
            | OpKind::VPermute { .. }
            | OpKind::VPermute2 { .. }
            | OpKind::VBlend { .. }
            | OpKind::VAddSubSat { .. }
            | OpKind::VPack { .. }
            | OpKind::VPackSat { .. }
            | OpKind::VWidenExt { .. }
            | OpKind::VSadBytes { .. }
    )
}

/// Whether this is so for every operation of the block.
fn has_only_counting_exits(block: &SmirBlock) -> bool {
    let mut ops = block.ops.iter();
    ops.all(|op| leaves_only_through_counting_exits(&op.kind))
}

/// How many edges of the function lead to each block.
fn incoming_edges(func: &SmirFunction) -> FastHashMap<BlockId, usize> {
    let mut incoming = FastHashMap::default();
    for block in &func.blocks {
        let mut add = |target| *incoming.entry(target).or_insert(0) += 1;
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
    incoming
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
        let incoming = incoming_edges(func);
        let combined = if batch {
            self.combined_blocks(&incoming, &blocks)
        } else {
            vec![false; blocks.len()]
        };
        // Shared lookups take some probes away. The second copies of their paths
        // have all of them.
        self.forget_shared_pages();
        let own_uses: Vec<_> = blocks.iter().map(|block| self.flag_use(block)).collect();
        let mut runs = if self.has_access_runs() {
            let lends = self.lends_state_pointer();
            jit::access_runs(&blocks, &own_uses, &combined, lends)
        } else {
            Vec::new()
        };
        self.find_shared_pages(&blocks, &own_uses, &combined, &runs);
        let flag_uses: Vec<_> = blocks.iter().map(|block| self.flag_use(block)).collect();
        self.find_flag_setters(func, &blocks, &flag_uses);
        let places = self.find_flag_places(&blocks, &flag_uses, &combined);
        self.blocks_without_flags = std::iter::zip(&blocks, &places)
            .filter(|(_, place)| place.ignores)
            .map(|(block, _)| block.id)
            .collect();
        self.begin_parked_flags(&places);
        self.find_parked_entries(func, &incoming, &blocks, &flag_uses, &places);
        self.retirement_edge_stubs.clear();
        self.helper_blocks.clear();
        let cyclic = jit::blocks_in_cycles(func, &self.local_calls);
        let has_compact_blocks = self.has_compact_blocks();
        let executes_once = |block: &BlockId| has_compact_blocks && !cyclic.contains(block);
        self.pending_counts.clear();
        if batch {
            self.assign_pending_counts(&blocks, &combined, &cyclic);
        }
        let mut missed_runs = Vec::new();
        let mut host_misses = Vec::new();
        let mut index = 0;
        while index < blocks.len() {
            let block = blocks[index];
            let position = positions::Position::Instruction(block.guest_pc);
            positions::note(self.code.position(), position);
            self.compact_block = executes_once(&block.id);
            if index == 0 || !combined[index - 1] {
                self.begin_joined_code();
            }
            self.begin_entry_flags(func, block.id);
            if let Some(run) = runs.get_mut(index).and_then(Option::take) {
                let last = index + run.len() - 1;
                self.block_offsets.insert(block.id, self.code.position());
                self.begin_run_flags(block, blocks[last], places[last]);
                self.begin_stack_home(&blocks[index..=last]);
                let role = self.access_role(block.id);
                missed_runs.extend(self.emit_access_run(&run, index, role)?);
                self.end_stack_home();
                self.end_block_flags(flag_uses[last])?;
                self.end_shared_blocks(index, last);
                index = last + 1;
                continue;
            }
            let next = blocks.get(index + 1).filter(|_| batch);
            self.next_layout_block = next.map(|b| b.id);
            let helper_calls = self.helper_call_count;
            let analysis = analyses.remove(&block.id);
            self.begin_block_flags(block, flag_uses[index], places[index]);
            self.begin_stack_home(&blocks[index..=index]);
            if let Some(role) = self.page_role(block.id) {
                // The code has its own ways to keep the flags.
                self.begin_known_flags(None, None);
                self.block_offsets.insert(block.id, self.code.position());
                self.lower_page_role(block.id, role)?;
                index += 1;
                continue;
            }
            self.lower_instruction(block, analysis, flag_uses[index], &mut host_misses)?;
            if self.helper_call_count != helper_calls {
                self.helper_blocks.insert(block.id);
            }
            self.end_shared_blocks(index, index);
            index += 1;
        }
        positions::note(self.code.position(), positions::Position::Cold);
        self.emit_paths_apart(&blocks, &combined, |lowerer, index| {
            let (block, flag_use) = (blocks[index], own_uses[index]);
            lowerer.begin_block_flags(block, flag_use, jit::FLAGS_APART);
            lowerer.begin_stack_home(&blocks[index..=index]);
            lowerer.lower_instruction(block, None, flag_use, &mut host_misses)
        })?;
        // The edges from and to an instruction of a missed run do not count, as
        // in the hot code.
        for missed in missed_runs {
            let head = blocks[missed.first].id;
            let hot_code = self.block_offsets.get(&head).copied();
            self.begin_missed_run(&missed)?;
            self.compact_block = true;
            for index in missed.first..=missed.last {
                self.next_layout_block = blocks.get(index + 1).map(|next| next.id);
                self.begin_block_flags(blocks[index], flag_uses[index], places[index]);
                self.begin_stack_home(&blocks[index..=index]);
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
            self.emit_counted_edge(source, target, count)?;
        }
        self.unpublished_retirement = 0;
        self.compact_block = false;
        if self.has_lost_flags() {
            return Err(LowerError::UnsupportedOp {
                op: "status flags that no code has stored".to_string(),
            });
        }
        Ok(())
    }

    /// Find where the flags are in the blocks of the layout.
    fn find_flag_places(
        &self,
        blocks: &[&SmirBlock],
        flag_uses: &[jit::FlagUse],
        combined: &[bool],
    ) -> Vec<jit::FlagPlace> {
        let leaves = |from, to| self.native_exit_edges.contains_key(&(from, to));
        let unused = jit::unused_flags(blocks, flag_uses, leaves);
        let flags: Vec<jit::BlockFlags> = blocks
            .iter()
            .enumerate()
            .map(|(index, block)| {
                let flag_use = flag_uses[index];
                let (repeats, repeats_behind) = self.repeats_flags(block, flag_use);
                jit::BlockFlags {
                    flag_use,
                    continues: combined[index],
                    unused: unused[index],
                    repeats,
                    repeats_behind,
                }
            })
            .collect();
        jit::parking_blocks(&flags)
    }

    /// Lower the block, whose flags have begun, with the instruction on the host
    /// address of its operand if it has this form. `misses` gets what the end of
    /// the region needs then.
    fn lower_instruction(
        &mut self,
        block: &SmirBlock,
        analysis: Option<X86BlockAnalysis>,
        flag_use: jit::FlagUse,
        misses: &mut Vec<jit::HostMiss>,
    ) -> Result<(), LowerError> {
        let Some(access) = self.host_operands.get(block.id).cloned() else {
            return self.lower_counted_block(block, analysis, flag_use);
        };
        self.block_offsets.insert(block.id, self.code.position());
        self.unpublished_retirement = self.pending_count(block.id);
        let role = self.access_role(block.id);
        misses.extend(self.emit_host_access(&access, role)?);
        self.end_block_flags(flag_use)?;
        self.finish_block(block)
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
        self.begin_operand_role(self.access_role(block.id));
        let lowered = if self.staged_blocks.contains(&block.id) {
            self.lower_staged_block(block)
        } else if self.split_blocks.contains(&block.id) {
            self.lower_split_block(block)
        } else {
            self.lower_block(block, analysis)
        };
        let lowered = lowered
            .and_then(|()| self.end_operand_role(block.id))
            .and_then(|()| self.end_block_flags(flag_use));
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
        self.end_stack_home();
        self.begin_terminator_flags(block);
        let count = match block.terminator {
            // Each edge has its own count.
            Terminator::Branch { .. } | Terminator::CondBranch { .. } => 0,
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
        self.lower_terminator(block.id, &block.terminator)?;
        self.begin_known_flags(None, None);
        Ok(())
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
    fn combined_blocks(
        &self,
        incoming: &FastHashMap<BlockId, usize>,
        blocks: &[&SmirBlock],
    ) -> Vec<bool> {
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

    /// Find the entries of the region whose block starts with the flags in the
    /// slot, where a linked transfer leaves them. No edge of the region leads to
    /// such a block, because the flags are in the host there, unless no code
    /// needs them.
    fn find_parked_entries(
        &mut self,
        func: &SmirFunction,
        incoming: &FastHashMap<BlockId, usize>,
        blocks: &[&SmirBlock],
        flag_uses: &[jit::FlagUse],
        places: &[jit::FlagPlace],
    ) {
        self.parked_entries.clear();
        if !self.has_links() {
            return;
        }
        // The callee continues behind a CALL through an entry.
        let mut entries = FastHashMap::default();
        entries.insert(func.entry, 0);
        for (block, &flag_use) in blocks.iter().zip(flag_uses) {
            if flag_use == jit::FlagUse::Leaves
                && let Terminator::Call { continuation, .. } = block.terminator
            {
                *entries.entry(continuation).or_insert(0) += 1;
            }
        }
        for (block, place) in blocks.iter().zip(places).filter(|(_, place)| place.accepts) {
            let edges = incoming.get(&block.id).copied().unwrap_or(0);
            let only_entries = entries.get(&block.id) == Some(&edges);
            if only_entries || place.ignores && entries.contains_key(&block.id) {
                self.parked_entries.insert(block.id);
            }
        }
    }

    /// Start with the flags where the entry leaves them, if `block` has one. The
    /// code of the first block follows directly behind its entry.
    fn begin_entry_flags(&mut self, func: &SmirFunction, block: BlockId) {
        if self.parked_entries.contains(&block) {
            self.begin_parked_code();
        } else if block == func.entry && self.has_links() {
            self.begin_parked_code();
            self.emit_unpark_flags();
        }
    }

    /// What the code of the block does with the status flags. Code that is not
    /// made from the operations of the block counts as a reader.
    pub(super) fn flag_use(&self, block: &SmirBlock) -> jit::FlagUse {
        if self.is_link_exit(block.id) {
            return jit::FlagUse::Leaves;
        }
        if !self.lowers_operations(block.id) || self.page_role(block.id).is_some() {
            return jit::FlagUse::Reads;
        }
        if self.leaves_through_link(block) {
            return jit::FlagUse::Leaves;
        }
        match self.host_operands.get(block.id) {
            Some(access) if self.operand_pin(block.id).is_some() => {
                access.flag_use().without_probe()
            }
            Some(access) => access.flag_use(),
            None if self.operand_pin(block.id).is_some() => jit::FlagUse::of(block).without_probe(),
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

    /// Whether every instruction counts through an exit, an edge or a link. A
    /// local CALL and its RET count in the state.
    pub(super) fn can_keep_retirement_in_frame(&self, func: &SmirFunction) -> bool {
        let start = func.get_block(func.entry).map(|entry| entry.guest_pc);
        let calls_itself = |block: &SmirBlock| match block.terminator {
            Terminator::Call {
                target: CallTarget::GuestAddr(target),
                ..
            } => start == Some(target),
            _ => false,
        };
        self.has_loop_limits()
            && self.jit_fault_deopt_guards
            && func.blocks.iter().all(|block| {
                self.native_exits.contains_key(&block.id)
                    || (block.phis.is_empty() && self.can_batch_retirement(block))
                    || (self.leaves_through_link(block) && !calls_itself(block))
                    || (self.staged_blocks.contains(&block.id) && has_only_counting_exits(block))
            })
    }

    /// Whether the block can start with completed instructions that are not
    /// counted.
    pub(super) fn accepts_pending_count(&self, block: &SmirBlock) -> bool {
        self.native_exits.contains_key(&block.id)
            || self.is_page_step(block.id)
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
            || !self
                .x86_instruction_bytes
                .contains_key(&(block.id, block.guest_pc))
        {
            return false;
        }
        // The code of a split block is not made from its operations. It leaves
        // the region only at the guard for APX and at a memory access.
        if !self.split_blocks.contains(&block.id) && !has_only_counting_exits(block) {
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
        match block.terminator {
            Terminator::Call { .. } => self.call_helpers && has_only_counting_exits(block),
            Terminator::IndirectBranch { .. } | Terminator::IndirectBranchMem { .. } => {
                self.jit_fault_deopt_guards && has_only_counting_exits(block)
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
}
