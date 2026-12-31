//! Loops that translate their addresses in front of a page.
//!
//! [`rax_smir::optimize::page_loops`] gives such a loop a second copy, whose
//! accesses use translations, called pins, that a guard in front of the loop has
//! looked up. A pin is the distance between guest and host addresses, in a slot
//! of the frame. An access of the fast copy adds it to its address and changes no
//! flag. Only system instructions and changes of EFLAGS.AC invalidate a
//! translation that native code uses, so a loop with one of them has one copy.
//!
//! The guard also finds out how many iterations stay in the pages. An iteration
//! completes at least the instructions of its shortest path, so the guard sets
//! `GuestRegs::loop_limit` that many times these ahead of the count. The edge at
//! the end of an iteration is then like every guarded edge (see `edges.rs`): one
//! comparison counts the instructions and the iterations, and respects the end of
//! the loops. An edge that reaches the limit looks for a request of the runtime
//! and returns to the guard. One that leaves the copies has nothing to correct,
//! because the next guarded edge can raise the limit again.

use std::sync::Arc;

use super::jit::host_supports_lahf_lm;
use super::*;
use rax_smir::hash::{FastHashMap, FastHashSet};
use rax_smir::optimize::page_loops::{
    Alignment, PageLoop, PageLoopRules, PageLoops, Role, Stream, single_operand,
};

/// Most translations that the fast copy of a loop keeps.
const MAX_PINS: usize = 5;
const PAGE_BYTES: i64 = 4096;
/// Largest table that is looked up like one access. Few of them lie in two
/// pages.
const MIN_SPLIT_SPAN: u32 = 64;
/// Most iterations of the fast copy after one guard. The CPU does not see
/// requests of others while they run.
const MOST_ITERATIONS: u32 = 1024;
/// Iterations of the slow copy after a guard found that a translation is missing
/// or that a page ends.
const ITERATIONS_AFTER_MISS: u32 = 2;
/// The same when the last page of a table has no translation. The loop may
/// hardly ever use it.
const ITERATIONS_AFTER_UNUSED: u32 = 32;

/// Opcodes of the 8-bit forms with a register as the source.
const ADD: u8 = 0x00;
const CMP: u8 = 0x38;

/// The loops of a region that have a second copy.
pub(super) struct LoopCopies {
    pages: Arc<PageLoops>,
    /// Where the region leaves at the end of an iteration of each loop.
    resume_pcs: Vec<u64>,
    /// The blocks of the slow copies.
    slow: FastHashSet<BlockId>,
    /// The pin of the memory operand of each block that has one.
    operands: FastHashMap<BlockId, usize>,
    /// Slots of the frame with the pins.
    pins: [i32; MAX_PINS],
    /// Maps of the function without copies.
    exit_edges: HashMap<(BlockId, BlockId), u64>,
    fallback_blocks: HashMap<BlockId, X86FallbackBlock>,
}

/// The registers of a guard. RAX has the flags.
struct GuardRegisters {
    /// Iterations of the fast copy.
    count: PhysReg,
    address: PhysReg,
    entry: PhysReg,
    value: PhysReg,
    state: PhysReg,
    /// The ones with a guest value on the stack.
    saved: Vec<PhysReg>,
}

/// Whether native code of an operation that completes keeps the translations and
/// access rights of all pages.
pub(super) fn keeps_translations(kind: &OpKind) -> bool {
    match kind {
        OpKind::SetAC { .. } | OpKind::WriteFlags { .. } | OpKind::X86SwapGs { .. } => false,
        kind => retirement::leaves_only_through_counting_exits(kind),
    }
}

impl X86_64Lowerer {
    /// Give loops over memory a second copy, which is the default.
    pub fn set_page_loops(&mut self, on: bool) {
        self.page_loops_disabled = !on;
    }

    /// Give the suitable loops of the function a second copy. The maps of the
    /// lowerer then name the blocks of the returned function until
    /// [`Self::end_page_loops`].
    pub(super) fn begin_page_loops(&mut self, func: &SmirFunction) -> Option<Arc<PageLoops>> {
        self.copies = None;
        if self.page_loops_disabled
            || !self.mem_helpers
            || !self.x86_instruction_retirement
            || !self.jit_fault_deopt_guards
            || !self.budgeted_native_exit_edges
            || self.native_exit_edges.is_empty()
            || !self.lowers_mode64()
            || !host_supports_lahf_lm()
        {
            return None;
        }
        let operands: FastHashSet<BlockId> = func
            .blocks
            .iter()
            .filter(|block| self.lowers_operations(block.id))
            .filter(|block| single_operand(block).is_some() && self.can_use_pin(block))
            .map(|block| block.id)
            .collect();
        let rules = PageLoopRules {
            streams: MAX_PINS,
            blocks: 96,
            operations: 512,
            added_operations: 1024,
            span: 512,
            fixed_span: 4096,
            step: 256,
            enters_slowly: false,
            checks_alignment: true,
            first_id: 0,
            is_suitable: &|block| {
                let is_split = self.split_blocks.contains(&block.id);
                (is_split || self.lowers_operations(block.id))
                    && matches!(
                        block.terminator,
                        Terminator::Branch { .. } | Terminator::CondBranch { .. }
                    )
                    && block.ops.iter().all(|op| keeps_translations(&op.kind))
            },
            can_use: &|block, _| operands.contains(&block),
            weight: &|_| 1,
        };
        let pages = PageLoops::new(func, &rules)?;
        let (exit_edges, resume_pcs) = self.edges_of_copies(&pages)?;

        let mut pinned = FastHashMap::default();
        for block in &pages.func.blocks {
            let stream = pages.stream_of_block(block);
            pinned.extend(stream.map(|stream| (block.id, stream)));
            let Some(original) = pages.original(block.id) else {
                continue;
            };
            if self.split_blocks.contains(&original) {
                self.split_blocks.insert(block.id);
            }
            let instructions = block.ops.iter().map(|op| op.guest_pc);
            for pc in instructions.chain([block.guest_pc]) {
                if let Some(&bytes) = self.x86_instruction_bytes.get(&(original, pc)) {
                    self.x86_instruction_bytes.insert((block.id, pc), bytes);
                }
            }
        }
        let fallback_blocks = self.fallback_blocks.clone();
        for callout in self.fallback_blocks.values_mut() {
            callout.next_target = pages.entry_of(callout.next_target);
            if let Some((_, target)) = &mut callout.alt_target {
                *target = pages.entry_of(*target);
            }
        }
        let pages = Arc::new(pages);
        self.copies = Some(LoopCopies {
            slow: pages.loops.iter().flat_map(PageLoop::blocks).collect(),
            pages: pages.clone(),
            resume_pcs,
            operands: pinned,
            pins: [(); MAX_PINS].map(|()| self.regalloc.alloc_stack_slot()),
            exit_edges: std::mem::replace(&mut self.native_exit_edges, exit_edges),
            fallback_blocks,
        });
        Some(pages)
    }

    /// The exit edges of the function with copies, without the ends of the
    /// iterations, and where the region leaves at those. `None` if an edge at the
    /// end of an iteration has no guard, or if another one in a fast copy has.
    #[allow(clippy::type_complexity)]
    fn edges_of_copies(
        &self,
        pages: &PageLoops,
    ) -> Option<(HashMap<(BlockId, BlockId), u64>, Vec<u64>)> {
        let mut edges = pages.map_edges(&self.native_exit_edges);
        let mut resume_pcs = vec![None; pages.loops.len()];
        for block in &pages.func.blocks {
            if pages.role(block.id).is_some() {
                continue;
            }
            for next in block.terminator.successors() {
                if let Some(Role::Step(index) | Role::Wait(index)) = pages.role(next) {
                    let pc = edges.remove(&(block.id, next))?;
                    let known = resume_pcs[index].replace(pc);
                    if known.is_some_and(|known| known != pc) {
                        return None;
                    }
                }
            }
        }
        let is_fast = |block: BlockId| pages.original(block).is_some();
        if edges.keys().any(|&(from, to)| is_fast(from) && is_fast(to)) {
            return None;
        }
        Some((edges, resume_pcs.into_iter().collect::<Option<_>>()?))
    }

    /// Let the maps of the lowerer name the blocks of the original function.
    pub(super) fn end_page_loops(&mut self) {
        if let Some(copies) = self.copies.take() {
            self.native_exit_edges = copies.exit_edges;
            self.fallback_blocks = copies.fallback_blocks;
            let pages = &copies.pages;
            let is_new =
                |block: &BlockId| pages.original(*block).is_some() || pages.role(*block).is_some();
            self.split_blocks.retain(|block| !is_new(block));
            self.helper_blocks = std::mem::take(&mut self.helper_blocks)
                .into_iter()
                .map(|block| pages.original(block).unwrap_or(block))
                .collect();
        }
    }

    /// What the block without instructions `block` does for a loop.
    pub(super) fn page_role(&self, block: BlockId) -> Option<Role> {
        self.copies.as_ref()?.pages.role(block)
    }

    /// Whether `block` stands for the end of an iteration, whose code can count
    /// instructions in front of it.
    pub(super) fn is_page_step(&self, block: BlockId) -> bool {
        matches!(self.page_role(block), Some(Role::Step(_) | Role::Wait(_)))
    }

    /// Whether `block` is in a slow copy, which runs where a translation is missing
    /// or a page ends.
    pub(super) fn is_in_slow_copy(&self, block: BlockId) -> bool {
        let copies = self.copies.as_ref();
        copies.is_some_and(|copies| copies.slow.contains(&block))
    }

    /// Block of the function without copies that `block` stands for.
    pub(super) fn original_block(&self, block: BlockId) -> BlockId {
        let copies = self.copies.as_ref();
        copies
            .and_then(|copies| copies.pages.original(block))
            .unwrap_or(block)
    }

    /// Slot of the frame with the translation for the memory operand of `block`,
    /// from the guard of its loop or from another access of its path.
    pub(super) fn operand_pin(&self, block: BlockId) -> Option<i32> {
        let pin = self.copies.as_ref().and_then(|copies| {
            let pin = copies.operands.get(&block)?;
            Some(copies.pins[*pin])
        });
        pin.or_else(|| self.shared_pages.pin(block))
    }

    /// Emit the code of a block without instructions.
    pub(super) fn lower_page_role(&mut self, block: BlockId, role: Role) -> Result<(), LowerError> {
        self.unpublished_retirement = self.pending_count(block);
        let (pages, resume_pc) = self.page_loop(role)?;
        let result = match role {
            Role::Guard(index) => self.lower_page_guard(&pages, index),
            Role::Step(index) => {
                let PageLoop { fast, guard, .. } = pages.loops[index];
                self.lower_step(block, fast, guard, resume_pc)
            }
            Role::Wait(index) => {
                let PageLoop { slow, guard, .. } = pages.loops[index];
                self.lower_step(block, slow, guard, resume_pc)
            }
            Role::Enter(_) => Err(LowerError::Internal("page loop that enters slowly".into())),
        };
        self.unpublished_retirement = 0;
        result
    }

    /// The loops, and where the region leaves at the end of an iteration of the
    /// one with this role.
    fn page_loop(&self, role: Role) -> Result<(Arc<PageLoops>, u64), LowerError> {
        let (Role::Enter(index) | Role::Guard(index) | Role::Step(index) | Role::Wait(index)) =
            role;
        let copies = self
            .copies
            .as_ref()
            .ok_or_else(|| LowerError::Internal("page loop without copies".into()))?;
        Ok((copies.pages.clone(), copies.resume_pcs[index]))
    }

    /// `jmp target`, with the instructions counted that `target` expects.
    fn emit_counted_jump(&mut self, target: BlockId) {
        let count = self.edge_count(target, 0);
        self.emit_x86_retirement_count(count);
        self.emit_jump_to_block(target);
    }

    /// The end of an iteration of the copy that starts at `head`, which `block`
    /// stands for. The iterations of a guard end where the count reaches the
    /// limit.
    fn lower_step(
        &mut self,
        block: BlockId,
        head: BlockId,
        guard: BlockId,
        resume_pc: u64,
    ) -> Result<(), LowerError> {
        debug_assert!(!self.target_has_phis(head));
        let count = self.edge_count(head, 0);
        let pending = self.pending_count(head);
        let setter = self.flag_setters.before(block);
        let setter = setter.filter(|setter| self.can_repeat_with_carry(setter));
        let setter = setter.as_ref();
        let ignores_flags =
            setter.is_some_and(|setter| self.emit_jump_without_flags(head, count, pending, setter));
        if !ignores_flags {
            let check = self.emit_limit_check(count, pending, setter)?;
            self.emit_jump_to_block(head);
            self.patch_rel32_to_current(check.refused)?;
        }

        // The guard sets the next limit.
        self.unpublished_retirement = pending;
        if let Some(setter) = setter.filter(|setter| !setter.keeps_carry())
            && let Some(refused) = self.emit_end_check(pending)
        {
            self.emit_flags_again(setter);
            self.emit_counted_jump(guard);
            for jump in refused {
                self.patch_rel32_to_current(jump)?;
            }
            self.emit_flags_again(setter);
            self.unpublished_retirement = pending;
            self.emit_native_exit(resume_pc);
            return Ok(());
        }
        self.emit_raised_limit(pending, setter, resume_pc)?;
        if let Some(setter) = setter {
            self.emit_flags_again(setter);
        }
        self.emit_counted_jump(guard);
        Ok(())
    }

    /// Registers for the guard of a loop with these streams.
    fn guard_registers(&self, streams: &[Stream]) -> Result<GuardRegisters, LowerError> {
        const COUNT: usize = 5;
        const CANDIDATES: [PhysReg; 13] = [
            PhysReg::Rsi,
            PhysReg::Rdi,
            PhysReg::Rdx,
            PhysReg::Rbx,
            PhysReg::Rcx,
            PhysReg::R8,
            PhysReg::R9,
            PhysReg::R10,
            PhysReg::R11,
            PhysReg::R14,
            PhysReg::R15,
            PhysReg::R13,
            PhysReg::R12,
        ];
        let lent = self.lent_registers();
        let named: Vec<PhysReg> = streams
            .iter()
            .flat_map(|stream| &stream.terms)
            .filter_map(|&(register, _)| resident_register(register))
            .collect();
        let state = lent.get(3).copied();
        let mut registers: Vec<PhysReg> = lent.iter().copied().take(3).collect();
        let needed = COUNT - usize::from(state.is_some());
        let mut saved = Vec::new();
        for register in CANDIDATES {
            if registers.len() == needed {
                break;
            }
            if !lent.contains(&register) && !named.contains(&register) {
                registers.push(register);
                saved.push(register);
            }
        }
        registers.extend(state);
        let &[count, address, entry, value, state] = registers.as_slice() else {
            return Err(LowerError::UnsupportedOp {
                op: "page loop without registers for its guard".to_string(),
            });
        };
        Ok(GuardRegisters {
            count,
            address,
            entry,
            value,
            state,
            saved,
        })
    }

    /// The block in front of a loop: look up the streams, and set the limit to the
    /// iterations in which they stay in their pages.
    fn lower_page_guard(&mut self, pages: &PageLoops, index: usize) -> Result<(), LowerError> {
        let found = &pages.loops[index];
        let lengths = iteration_lengths(pages, found);
        let r = self.guard_registers(&found.streams)?;
        let (rax, rbp, width) = (PhysReg::Rax, PhysReg::Rbp, OpWidth::W64);
        let mut e = X86Emitter::new(&mut self.code);
        for &register in &r.saved {
            e.emit_push(register);
        }
        e.emit_mov_rr(r.entry, rax, width);
        self.code.emit_u8(0x9F); // lahf        (AH = SF:ZF:0:AF:0:PF:1:CF)
        self.code.emit_bytes(&[0x0F, 0x90, 0xC0]); // seto al  (AL = OF)
        let mut e = X86Emitter::new(&mut self.code);
        e.emit_push(rax);
        e.emit_mov_rr(rax, r.entry, width);
        if !self.lent_registers().contains(&r.state) {
            X86Emitter::new(&mut self.code).emit_mov_rm(r.state, rbp, X86_STATE_PTR_AT_RBP, width);
        }

        let mut failures = Vec::new();
        // Iterations behind the next one.
        let most = i64::from(MOST_ITERATIONS) - 1;
        X86Emitter::new(&mut self.code).emit_mov_ri(r.count, most, OpWidth::W32);
        let pins = self.copies.as_ref().map_or([0; MAX_PINS], |c| c.pins);
        for (stream, pin) in found.streams.iter().zip(pins) {
            self.emit_stream_guard(&r, stream, pin, &mut failures)?;
        }

        // The instructions of these iterations and of the next one.
        let mut e = X86Emitter::new(&mut self.code);
        if lengths.shortest != 1 {
            e.emit_imul_rri(r.count, r.count, lengths.shortest as i32, OpWidth::W32);
        }
        e.emit_add_ri(r.count, lengths.shortest.into(), OpWidth::W32);
        let mut exhausted = vec![self.emit_loop_window(r.count, r.value, r.state)];
        self.emit_guard_end(&r);
        self.emit_counted_jump(found.fast);

        let mut ways = Vec::new();
        for number in [
            ITERATIONS_AFTER_MISS,
            ITERATIONS_AFTER_UNUSED,
            MOST_ITERATIONS,
        ] {
            let jumps = failures.iter().filter(|&&(_, count)| count == number);
            let jumps: Vec<usize> = jumps.map(|&(jump, _)| jump).collect();
            if jumps.is_empty() {
                continue;
            }
            for jump in jumps {
                self.patch_rel32_to_current(jump)?;
            }
            let window = i64::from(number * lengths.longest);
            X86Emitter::new(&mut self.code).emit_mov_ri(r.count, window, OpWidth::W32);
            ways.push(self.emit_jump_placeholder());
        }
        for way in ways {
            self.patch_rel32_to_current(way)?;
        }
        exhausted.push(self.emit_loop_window(r.count, r.value, r.state));
        // The first iteration of a region runs in any case, and its end leaves.
        for jump in exhausted {
            self.patch_rel32_to_current(jump)?;
        }
        self.emit_guard_end(&r);
        self.emit_counted_jump(found.slow);
        Ok(())
    }

    /// Return the flags and the registers of the guard to the guest.
    fn emit_guard_end(&mut self, r: &GuardRegisters) {
        let (rax, width) = (PhysReg::Rax, OpWidth::W64);
        let mut e = X86Emitter::new(&mut self.code);
        e.emit_mov_rr(r.entry, rax, width);
        e.emit_pop(rax);
        self.code.emit_bytes(&[0x04, 0x7F]); // add al, 0x7F
        self.code.emit_u8(0x9E); // sahf
        let mut e = X86Emitter::new(&mut self.code);
        e.emit_mov_rr(rax, r.entry, width);
        for &register in r.saved.iter().rev() {
            e.emit_pop(register);
        }
    }

    /// Translate the bytes of a stream in the next iteration, set its pin, and
    /// lower the count to the iterations behind it in which they stay in their
    /// page. `failures` gets jumps to the slow copy with the number of its
    /// iterations.
    fn emit_stream_guard(
        &mut self,
        r: &GuardRegisters,
        stream: &Stream,
        pin: i32,
        failures: &mut Vec<(usize, u32)>,
    ) -> Result<(), LowerError> {
        let address = self.emit_stream_address(r, stream)?;
        if let Some(Alignment { bytes, distance }) = stream.alignment {
            // An address without it stays without it in every iteration.
            let mask = i64::from(bytes) - 1;
            let offset = distance.wrapping_sub(stream.low) & mask;
            let mut e = X86Emitter::new(&mut self.code);
            e.emit_lea(r.value, address, offset as i32);
            e.emit_test_ri(r.value, mask, OpWidth::W32);
            failures.push((self.emit_jcc_placeholder(X86Cond::Ne), MOST_ITERATIONS));
        }
        let (least, most) = stream.step;
        let span = i64::from(stream.span);
        let is_fixed = least == 0 && most == 0;
        let looked_up = if is_fixed { 1 } else { span as i32 };
        let miss = self.emit_guard_lookup(r, address, looked_up, stream.writes);
        failures.push((miss, ITERATIONS_AFTER_MISS));
        let (rbp, near) = (PhysReg::Rbp, DispSize::Auto);
        X86Emitter::new(&mut self.code).emit_mov_mr(rbp, pin, r.value, OpWidth::W64);
        if is_fixed && span == 1 {
            return Ok(());
        }
        if is_fixed && stream.span > MIN_SPLIT_SPAN {
            // The last byte can be in another page. Both have the same distance
            // if they follow each other in host memory.
            X86Emitter::new(&mut self.code).emit_lea(r.address, address, span as i32 - 1);
            let unused = self.emit_guard_lookup(r, r.address, 1, stream.writes);
            failures.push((unused, ITERATIONS_AFTER_UNUSED));
            let (width, encoding) = (OpWidth::W64, X86AluEncoding::RegRm);
            X86Emitter::new(&mut self.code)
                .emit_alu_mem_disp(CMP, r.value, rbp, pin, near, width, encoding);
            let split = self.emit_jcc_placeholder(X86Cond::Ne);
            failures.push((split, MOST_ITERATIONS));
            return Ok(());
        }

        // Bytes of the page in front of the stream.
        let width = OpWidth::W32;
        let mut e = X86Emitter::new(&mut self.code);
        e.emit_mov_rr(r.value, address, width);
        e.emit_and_ri(r.value, PAGE_BYTES - 1, width);
        if is_fixed {
            e.emit_cmp_ri(r.value, PAGE_BYTES - span, width);
            let split = self.emit_jcc_placeholder(X86Cond::A);
            failures.push((split, MOST_ITERATIONS));
            return Ok(());
        }
        let mut distance = r.value;
        if most > 0 {
            e.emit_mov_ri(r.entry, PAGE_BYTES - span, width);
            e.emit_sub_rr(r.entry, r.value, width);
            distance = r.entry;
        }
        // A step is at most the next power of two.
        let step = least.unsigned_abs().max(most.unsigned_abs());
        let shift = step.next_power_of_two().trailing_zeros() as u8;
        if shift != 0 {
            e.emit_shr_ri(distance, shift, width);
        }
        e.emit_cmp_rr(r.count, distance, width);
        e.emit_cmovcc(X86Cond::A, r.count, distance, width);
        Ok(())
    }

    /// The lowest address of a stream in the next iteration, in the register for
    /// the address or in the one of a guest register. Uses the one of the entry.
    fn emit_stream_address(
        &mut self,
        r: &GuardRegisters,
        stream: &Stream,
    ) -> Result<PhysReg, LowerError> {
        /// Largest shift of an index in an address.
        const LONGEST_SCALE: u32 = 3;
        let width = OpWidth::W64;
        let mut sum = None;
        for &(register, shift) in &stream.terms {
            let scratch = if sum.is_none() { r.address } else { r.entry };
            let mut e = X86Emitter::new(&mut self.code);
            let mut value = match resident_register(register) {
                Some(value) => value,
                None => {
                    let number = guest_register(register).ok_or_else(|| {
                        LowerError::Internal("page loop with an address in no register".into())
                    })?;
                    e.emit_mov_rm(scratch, r.state, i32::from(number) * 8, width);
                    scratch
                }
            };
            let mut scale = shift;
            if shift > LONGEST_SCALE {
                if value != scratch {
                    e.emit_mov_rr(scratch, value, width);
                }
                e.emit_shl_ri(scratch, shift as u8, width);
                (value, scale) = (scratch, 0);
            }
            sum = Some(if sum.is_none() && scale == 0 {
                value
            } else {
                e.emit_lea_sib(r.address, sum, value, 1 << scale, 0);
                r.address
            });
        }
        let Some(sum) = sum else {
            self.emit_movabs(r.address.encoding(), stream.low as u64);
            return Ok(r.address);
        };
        if stream.low == 0 {
            return Ok(sum);
        }
        if let Ok(low) = i32::try_from(stream.low) {
            X86Emitter::new(&mut self.code).emit_lea(r.address, sum, low);
        } else {
            self.emit_movabs(r.entry.encoding(), stream.low as u64);
            X86Emitter::new(&mut self.code).emit_lea_sib(r.address, Some(sum), r.entry, 1, 0);
        }
        Ok(r.address)
    }

    /// Load the distance from guest to host memory for `size` bytes at `address`.
    /// Returns the `rel32` field of the jump of a miss. `emit_tlb_lookup`
    /// explains the comparison.
    fn emit_guard_lookup(
        &mut self,
        r: &GuardRegisters,
        address: PhysReg,
        size: i32,
        writes: bool,
    ) -> usize {
        let table = if writes {
            crate::X86_GUEST_WRITE_TLB_OFFSET
        } else {
            crate::X86_GUEST_READ_TLB_OFFSET
        };
        let (near, width, encoding) = (DispSize::Auto, OpWidth::W64, X86AluEncoding::RegRm);
        let mut e = X86Emitter::new(&mut self.code);
        e.emit_mov_rr(r.entry, address, OpWidth::W32);
        e.emit_shr_ri(r.entry, 8, OpWidth::W32);
        e.emit_and_ri(r.entry, 0x3FF0, OpWidth::W32);
        e.emit_alu_mem_disp(ADD, r.entry, r.state, table, near, width, encoding);
        e.emit_lea(r.value, address, size - 1);
        e.emit_and_ri(r.value, -PAGE_BYTES, width);
        e.emit_alu_mem_disp(CMP, r.value, r.entry, 0, near, width, encoding);
        let miss = self.emit_jcc_placeholder(X86Cond::Ne);
        X86Emitter::new(&mut self.code).emit_mov_rm(r.value, r.entry, 8, width);
        miss
    }
}

/// Instructions that an iteration of a loop completes, unless it leaves the loop.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct IterationLengths {
    shortest: u32,
    /// An upper bound for the longest path.
    longest: u32,
}

/// Every block of the fast copy completes one instruction.
fn iteration_lengths(pages: &PageLoops, found: &PageLoop) -> IterationLengths {
    let mut seen = FastHashSet::default();
    seen.insert(found.fast);
    let mut level = vec![found.fast];
    let mut shortest = None;
    let mut depth = 0;
    while !level.is_empty() {
        depth += 1;
        let mut next = Vec::new();
        for block in level.into_iter().filter_map(|id| pages.func.get_block(id)) {
            for target in block.terminator.successors() {
                if matches!(pages.role(target), Some(Role::Step(_))) {
                    shortest.get_or_insert(depth);
                } else if pages.original(target).is_some() && seen.insert(target) {
                    next.push(target);
                }
            }
        }
        level = next;
    }
    IterationLengths {
        shortest: shortest.unwrap_or(1),
        longest: seen.len() as u32,
    }
}

/// Number of a guest register.
fn guest_register(register: VReg) -> Option<u8> {
    match register {
        VReg::Arch(ArchReg::X86(register)) => register.gpr_index(),
        _ => None,
    }
}

/// Host register of a guest register that is in one.
fn resident_register(register: VReg) -> Option<PhysReg> {
    guest_register(register).and_then(jit::resident)
}
