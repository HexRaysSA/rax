//! Loops of linked regions that translate their addresses in front of a page.
//!
//! [`crate::optimize::page_loops`] gives such a loop a second copy, whose accesses
//! use translations, called pins, that a guard in front of the loop has looked up.
//! A pin is the distance between guest and host addresses. The guard stores the
//! pins in `Aarch64GuestRegs::page_loop`, and the busiest ones also have a host
//! register, see [`StateWord`]. A callback for an ordinary access does not change
//! a translation that native code uses. A loop with another callback has one copy
//! only.
//!
//! The retirement count also counts the iterations. The guard computes the limit
//! that it reaches when a page ends, or when the budget does not cover another
//! iteration. Below the limit, an iteration of the fast copy ends with one
//! comparison. At the limit it looks at the budget and at requests of others like
//! the slow copy, so that the region stops at the same instruction.
//!
//! The code here runs between blocks, where RFLAGS is free. NZCV is in its slot if a
//! later block needs it there.

use std::sync::Arc;

use crate::abi::aarch64::Aarch64GuestRegs;
use crate::hash::{FastHashMap, FastHashSet};
use crate::ir::ops::X86AluEncoding;
use crate::ir::types::{BlockId, DispSize, OpWidth};
use crate::ir::{SmirBlock, SmirFunction};
use crate::lower::LowerError;
use crate::lower::aarch64::page_loops::selection::{BlockMaps, inline_bytes};
use crate::lower::regalloc::PhysReg;
use crate::lower::x86_64::X86Cond;
use crate::optimize::page_loops::{PageLoop, PageLoopRules, PageLoops, Role, Stream};

use super::homes::StateWord;
use super::region::block_weights;
use super::{ACC, ADDR, Aarch64X86_64Lowerer, B0, HI, RHS, STATE};

/// Most translations that the fast copy of a loop keeps.
pub(super) const MAX_PINS: usize = 5;
/// Offset of the limit in the guest state. The pins follow.
const LIMIT: i32 = Aarch64GuestRegs::PAGE_LOOP_OFFSET;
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
/// Opcode of the 8-bit form of CMP.
const CMP_OPCODE: u8 = 0x38;

/// Offset of a pin in the guest state.
pub(super) const fn pin_slot(pin: usize) -> i32 {
    LIMIT + 8 * (pin as i32 + 1)
}

/// The loops of a region that have a fast copy.
pub(super) struct LoopCopies {
    pages: Arc<PageLoops>,
    /// Fewest instructions of an iteration of each loop.
    lengths: Vec<u32>,
    /// Pin and size of each access that uses one, by block and operation.
    accesses: FastHashMap<(BlockId, usize), (usize, i64)>,
    /// The maps of the lowerer for the function without copies.
    originals: BlockMaps,
}

/// An edge at the end of an iteration.
#[derive(Clone, Copy)]
pub(super) struct PageEdge {
    /// First block of the copy.
    pub(super) head: BlockId,
    pub(super) guard: BlockId,
    pub(super) is_fast: bool,
}

/// Fewest instructions of an iteration of `found`, whose blocks have `counts`
/// instructions. O(B^2) for `B` blocks.
fn shortest_iteration(func: &SmirFunction, found: &PageLoop, maps: &BlockMaps) -> u32 {
    let count = |block: BlockId| maps.instruction_counts.get(&block).copied().unwrap_or(0);
    let blocks: Vec<BlockId> = found.blocks().collect();
    // Instructions before each block.
    let mut distances = FastHashMap::default();
    distances.insert(found.slow, 0_u64);
    let mut shortest = u64::MAX;
    for _ in &blocks {
        for &id in &blocks {
            let (Some(block), Some(&distance)) = (func.get_block(id), distances.get(&id)) else {
                continue;
            };
            let end = distance + count(id);
            for next in block.terminator.successors() {
                if next == found.slow {
                    shortest = shortest.min(end);
                } else if blocks.contains(&next) {
                    let known = distances.entry(next).or_insert(end);
                    *known = end.min(*known);
                }
            }
        }
    }
    // The same bound as that of the operations of a loop, and at least 1.
    u32::try_from(shortest).map_or(1, |shortest| shortest.clamp(1, 1 << 12))
}

impl Aarch64X86_64Lowerer {
    /// Give the suitable loops of a linked region a second copy. The maps of the
    /// lowerer then name the blocks of the returned function until
    /// [`Self::end_page_loops`].
    pub(super) fn begin_page_loops(&mut self, func: &SmirFunction) -> Option<Arc<PageLoops>> {
        self.copies = None;
        let region = &self.linked.as_ref()?.region;
        if !self.fast_tlb_enabled
            || self.tagged_memory.is_some()
            || !self.budgeted_native_exit_edges
            || self.native_exit_edges.is_empty()
            || i32::try_from(region.longest_pass).is_err()
        {
            return None;
        }
        let maps = BlockMaps {
            instruction_counts: self.block_insn_counts.clone(),
            exit_edges: self.native_exit_edges.clone(),
            branch_types: region.branch_types.clone(),
            fallback_blocks: self.fallback_blocks.clone(),
        };
        let exits = self.exits();
        let inline: FastHashSet<(BlockId, usize)> = func
            .blocks
            .iter()
            .filter(|block| exits.has_operations(block.id))
            .flat_map(|block| {
                let operations = block.ops.iter().enumerate();
                let inline = operations.filter(|(_, op)| inline_bytes(&op.kind).is_some());
                inline.map(|(position, _)| (block.id, position))
            })
            .collect();
        let weights = block_weights(func);
        let rules = PageLoopRules {
            streams: MAX_PINS,
            blocks: 16,
            operations: 192,
            added_operations: 768,
            span: 512,
            fixed_span: 4096,
            step: 256,
            enters_slowly: false,
            checks_alignment: false,
            first_id: 0,
            is_suitable: &|block: &SmirBlock| {
                exits.has_operations(block.id)
                    && maps.can_copy(block, region)
                    && !block.ops.iter().any(|op| self.ends_runs(&op.kind))
            },
            can_use: &|block, position| inline.contains(&(block, position)),
            weight: &|block| weights.get(&block).copied().unwrap_or(1).into(),
        };
        let pages = PageLoops::new(func, &rules)?;
        let copies = maps.for_copies(&pages);
        if !copies.count_iterations(&pages) {
            return None;
        }

        let mut accesses = FastHashMap::default();
        for block in &pages.func.blocks {
            for (position, op) in block.ops.iter().enumerate() {
                if let Some(pin) = pages.stream(block.id, position)
                    && let Some(bytes) = inline_bytes(&op.kind)
                {
                    accesses.insert((block.id, position), (pin, i64::from(bytes)));
                }
            }
        }
        let loops = pages.loops.iter();
        let lengths = loops
            .map(|found| shortest_iteration(func, found, &maps))
            .collect();
        self.set_block_maps(copies);
        let pages = Arc::new(pages);
        self.copies = Some(LoopCopies {
            pages: pages.clone(),
            lengths,
            accesses,
            originals: maps,
        });
        Some(pages)
    }

    fn set_block_maps(&mut self, maps: BlockMaps) {
        if let Some(linked) = &mut self.linked {
            linked.region.branch_types = maps.branch_types;
        }
        self.block_insn_counts = maps.instruction_counts;
        self.native_exit_edges = maps.exit_edges;
        self.fallback_blocks = maps.fallback_blocks;
    }

    /// Let the maps of the lowerer name the blocks of the original function.
    pub(super) fn end_page_loops(&mut self) {
        if let Some(copies) = self.copies.take() {
            self.set_block_maps(copies.originals);
        }
    }

    /// What the block without instructions `block` does for a loop.
    pub(super) fn page_role(&self, block: BlockId) -> Option<Role> {
        self.copies.as_ref()?.pages.role(block)
    }

    /// Whether the edges to `block` contain its code.
    pub(super) fn is_counted_edge(&self, block: BlockId) -> bool {
        matches!(self.page_role(block), Some(Role::Step(_) | Role::Wait(_)))
    }

    /// The end of an iteration that an edge to `target` is.
    pub(super) fn page_edge(&self, target: BlockId) -> Option<PageEdge> {
        let pages = &self.copies.as_ref()?.pages;
        let (index, is_fast) = match pages.role(target)? {
            Role::Step(index) => (index, true),
            Role::Wait(index) => (index, false),
            Role::Enter(_) | Role::Guard(_) => return None,
        };
        let found = &pages.loops[index];
        Some(PageEdge {
            head: if is_fast { found.fast } else { found.slow },
            guard: found.guard,
            is_fast,
        })
    }

    /// The pin of operation `index` of `block`, if the operation makes one access
    /// of `bytes` bytes that has one.
    pub(super) fn page_pin(&self, block: BlockId, index: usize, bytes: i64) -> Option<usize> {
        let accesses = &self.copies.as_ref()?.accesses;
        let &(pin, size) = accesses.get(&(block, index))?;
        (size == bytes).then_some(pin)
    }

    /// The pin of the access that operation `index` of `block` makes.
    pub(super) fn operation_pin(&self, block: BlockId, index: usize) -> Option<usize> {
        let accesses = &self.copies.as_ref()?.accesses;
        accesses.get(&(block, index)).map(|&(pin, _)| pin)
    }

    /// The register with the distance between guest and host addresses, which is
    /// `scratch` if the pin has none.
    pub(super) fn emit_page_pin(&mut self, pin: usize, scratch: PhysReg) -> PhysReg {
        if let Some(host) = self.homes.word(StateWord::Pin(pin as u8)) {
            return host;
        }
        self.asm()
            .emit_mov_rm(scratch, STATE, pin_slot(pin), OpWidth::W64);
        scratch
    }

    /// The end of an iteration, whose instructions have been counted. The way to the
    /// guard stores NZCV if `stores_nzcv` is set, for which it compares again. `leave`
    /// returns to the runtime. Uses `RHS`, and `ACC` to compare.
    pub(super) fn emit_page_edge(
        &mut self,
        edge: PageEdge,
        stores_nzcv: bool,
        leave: impl FnOnce(&mut Self) -> Result<(), LowerError> + Send + 'static,
    ) -> Result<(), LowerError> {
        if edge.is_fast {
            // Below the limit, the budget covers the iteration.
            self.emit_limit_check(edge.head);
        }
        let covered = self.emit_limit_comparison();
        let exceeded = self.emit_jcc_placeholder(covered.invert());
        self.emit_cold_path(vec![exceeded], |s| s.emit_raise_or_leave(None, leave));
        if !edge.is_fast {
            self.emit_limit_check(edge.head);
        }
        if stores_nzcv {
            self.complete_stored_nzcv()?;
            self.forget_host_nzcv();
        }
        self.emit_jump_to_block(edge.guard, None);
        Ok(())
    }

    /// Continue at `head` while the retirement count is below the limit. Uses
    /// `RHS`.
    fn emit_limit_check(&mut self, head: BlockId) {
        let count = self.emit_retired_count(RHS);
        self.asm().emit_alu_mem_disp(
            CMP_OPCODE,
            count,
            STATE,
            LIMIT,
            DispSize::Auto,
            OpWidth::W64,
            X86AluEncoding::RegRm,
        );
        let jump = self.emit_jcc_placeholder(X86Cond::L);
        self.pending_jumps.push((jump, head));
    }

    /// The register with the retirement count, which is `scratch` if the count is
    /// in the guest state.
    pub(super) fn emit_retired_count(&mut self, scratch: PhysReg) -> PhysReg {
        if let Some(host) = self.homes.word(StateWord::RetiredCount) {
            return host;
        }
        let slot = Aarch64GuestRegs::RETIRED_COUNT_OFFSET;
        self.asm().emit_mov_rm(scratch, STATE, slot, OpWidth::W64);
        scratch
    }

    /// The block in front of loop `index`: look up the streams, and set the limit
    /// for the iterations in which they stay in their pages. `next` is the block
    /// behind it.
    pub(super) fn lower_page_guard(
        &mut self,
        index: usize,
        next: Option<BlockId>,
    ) -> Result<(), LowerError> {
        let Some(copies) = &self.copies else {
            return Err(LowerError::Internal("page loop without copies".into()));
        };
        let pages = copies.pages.clone();
        let length = copies.lengths[index];
        let found = &pages.loops[index];
        let mut failures = Vec::new();
        // Iterations behind the next one.
        self.emit_mov_imm(HI, i64::from(MOST_ITERATIONS) - 1, OpWidth::W32);
        for (pin, stream) in found.streams.iter().enumerate() {
            self.emit_stream_guard(pin, stream, &mut failures)?;
        }

        // limit = min(count + iterations * length, budget - pass + 1)
        let linked = self.linked.as_ref();
        let pass = linked.map_or(0, |linked| linked.region.longest_pass) as i64;
        self.asm().emit_add_ri(HI, 1, OpWidth::W32);
        self.asm()
            .emit_imul_rri(HI, HI, length as i32, OpWidth::W32);
        let count = self.emit_retired_count(RHS);
        let mut e = self.asm();
        e.emit_add_rr(HI, count, OpWidth::W64);
        let budget = Aarch64GuestRegs::RETIREMENT_BUDGET_OFFSET;
        e.emit_mov_rm(ACC, STATE, budget, OpWidth::W64);
        e.emit_sub_ri(ACC, pass - 1, OpWidth::W64);
        e.emit_cmp_rr(HI, ACC, OpWidth::W64);
        e.emit_cmovcc(X86Cond::G, HI, ACC, OpWidth::W64);
        e.emit_mov_mr(STATE, LIMIT, HI, OpWidth::W64);

        for (jump, iterations) in failures {
            let slow = found.slow;
            self.emit_cold_path(vec![jump], move |s| {
                s.emit_slow_entry(slow, iterations * length);
                Ok(())
            });
        }
        self.emit_jump_to_block(found.fast, next);
        Ok(())
    }

    /// Let the slow copy at `head` run for `distance` instructions.
    fn emit_slow_entry(&mut self, head: BlockId, distance: u32) {
        let count = self.emit_retired_count(ACC);
        let mut e = self.asm();
        e.emit_lea_disp(ACC, count, distance as i32, DispSize::Auto);
        e.emit_mov_mr(STATE, LIMIT, ACC, OpWidth::W64);
        let jump = self.emit_jmp_placeholder();
        self.pending_jumps.push((jump, head));
    }

    /// Translate the bytes of a stream in the next iteration, set its pin, and
    /// lower `HI` to the iterations behind it in which they stay in their page.
    /// `failures` gets jumps to the slow copy with the number of its iterations.
    fn emit_stream_guard(
        &mut self,
        pin: usize,
        stream: &Stream,
        failures: &mut Vec<(usize, u32)>,
    ) -> Result<(), LowerError> {
        let address = self.emit_stream_address(stream)?;
        let (least, most) = stream.step;
        let span = i64::from(stream.span);
        let is_fixed = least == 0 && most == 0;
        let looked_up = if is_fixed { 1 } else { span };
        let guest_pc = self.block_pc;
        let (_, miss) = self.emit_tlb_lookup(guest_pc, address, looked_up, stream.writes)?;
        failures.push((miss, ITERATIONS_AFTER_MISS));
        self.asm()
            .emit_mov_mr(STATE, pin_slot(pin), ACC, OpWidth::W64);
        if let Some(host) = self.homes.word(StateWord::Pin(pin as u8)) {
            self.asm().emit_mov_rr(host, ACC, OpWidth::W64);
        }
        if is_fixed && span == 1 {
            return Ok(());
        }
        if is_fixed && stream.span > MIN_SPLIT_SPAN {
            // The last byte can be in another page. Both have the same distance
            // if they follow each other in host memory.
            self.asm()
                .emit_lea_disp(B0, address, span as i32 - 1, DispSize::Auto);
            let (_, unused) = self.emit_tlb_lookup(guest_pc, B0, 1, stream.writes)?;
            failures.push((unused, ITERATIONS_AFTER_UNUSED));
            self.asm().emit_alu_mem_disp(
                CMP_OPCODE,
                ACC,
                STATE,
                pin_slot(pin),
                DispSize::Auto,
                OpWidth::W64,
                X86AluEncoding::RegRm,
            );
            let split = self.emit_jcc_placeholder(X86Cond::Ne);
            failures.push((split, MOST_ITERATIONS));
            return Ok(());
        }

        // Bytes of the page in front of the stream.
        let mut e = self.asm();
        e.emit_mov_rr(ACC, address, OpWidth::W32);
        e.emit_and_ri(ACC, PAGE_BYTES - 1, OpWidth::W32);
        if is_fixed {
            e.emit_cmp_ri(ACC, PAGE_BYTES - span, OpWidth::W32);
            let split = self.emit_jcc_placeholder(X86Cond::A);
            failures.push((split, MOST_ITERATIONS));
            return Ok(());
        }
        let mut distance = ACC;
        if most > 0 {
            e.emit_mov_ri(RHS, PAGE_BYTES - span, OpWidth::W32);
            e.emit_sub_rr(RHS, ACC, OpWidth::W32);
            distance = RHS;
        }
        // A step is at most the next power of two.
        let step = least.unsigned_abs().max(most.unsigned_abs());
        let shift = step.next_power_of_two().trailing_zeros() as u8;
        if shift != 0 {
            e.emit_shr_ri(distance, shift, OpWidth::W32);
        }
        e.emit_cmp_rr(HI, distance, OpWidth::W32);
        e.emit_cmovcc(X86Cond::A, HI, distance, OpWidth::W32);
        Ok(())
    }

    /// The lowest address of a stream in the next iteration, in `ADDR` or in the
    /// register of a guest register. Uses `ACC`.
    fn emit_stream_address(&mut self, stream: &Stream) -> Result<PhysReg, LowerError> {
        /// Largest shift of an index in an address.
        const LONGEST_SCALE: u32 = 3;
        let mut sum = None;
        for &(register, shift) in &stream.terms {
            let scratch = if sum.is_none() { ADDR } else { ACC };
            let mut value = self.read_gpr(register, scratch)?;
            let mut scale = shift;
            if shift > LONGEST_SCALE {
                self.emit_copy(scratch, value, OpWidth::W64);
                self.asm().emit_shl_ri(scratch, shift as u8, OpWidth::W64);
                (value, scale) = (scratch, 0);
            }
            sum = Some(if sum.is_none() && scale == 0 {
                value
            } else {
                self.asm().emit_lea_sib(ADDR, sum, value, 1 << scale, 0);
                ADDR
            });
        }
        let Some(sum) = sum else {
            self.emit_mov_imm(ADDR, stream.low, OpWidth::W64);
            return Ok(ADDR);
        };
        if stream.low == 0 {
            return Ok(sum);
        }
        self.emit_displaced(sum, stream.low);
        Ok(ADDR)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ir::flags::FlagUpdate;
    use crate::ir::ops::{ArmHostAccess, ArmRuntimeOp, ArmWriteback, OpKind, SmirOp};
    use crate::ir::types::{
        Address, ArchReg, ArmReg, FunctionId, MemWidth, OpId, SignExtend, SrcOperand, VReg,
    };
    use crate::ir::{SmirFunction, Terminator};
    use crate::lower::SmirLowerer;
    use crate::lower::aarch64::A64LinkedRegion;

    const START: BlockId = BlockId(0);
    const EXIT: BlockId = BlockId(1);
    /// The mask for the offset of an entry of the fast TLB.
    const LOOKUP: [u8; 4] = [0xf0, 0x3f, 0, 0];

    fn x(number: u8) -> VReg {
        VReg::Arch(ArchReg::Arm(ArmReg::X(number)))
    }

    fn load(dst: VReg, addr: Address, width: MemWidth) -> OpKind {
        OpKind::Load {
            dst,
            addr,
            width,
            sign: SignExtend::Zero,
        }
    }

    fn add(register: u8, value: i64) -> OpKind {
        OpKind::Add {
            dst: x(register),
            src1: x(register),
            src2: SrcOperand::Imm(value),
            width: OpWidth::W64,
            flags: FlagUpdate::None,
        }
    }

    fn at(base: u8, offset: i64) -> Address {
        Address::BaseOffset {
            base: x(base),
            offset,
            disp_size: DispSize::Auto,
        }
    }

    fn indexed(scale: u8) -> Address {
        Address::BaseIndexScale {
            base: Some(x(1)),
            index: x(2),
            scale,
            disp: 0,
            disp_size: DispSize::Auto,
        }
    }

    /// The code of a loop.
    struct Lowered {
        guard: Vec<u8>,
        fast: Vec<u8>,
        slow: Vec<u8>,
        frame_slots: usize,
    }

    fn count(code: &[u8], bytes: [u8; 4]) -> usize {
        code.windows(4).filter(|window| *window == bytes).count()
    }

    impl Lowered {
        /// Lookups in the guard, the fast copy and the slow one.
        fn lookups(&self) -> [usize; 3] {
            [&self.guard, &self.fast, &self.slow].map(|code| count(code, LOOKUP))
        }
    }

    /// Lower a loop with these operations that ends when X9 is 0.
    fn lower(operations: &[OpKind]) -> Lowered {
        let mut block = SmirBlock::new(START, 0x1000);
        for (index, kind) in operations.iter().enumerate() {
            let pc = 0x1000 + 4 * index as u64;
            block.push_op(SmirOp::new(OpId(index as u16), pc, kind.clone()));
        }
        block.set_terminator(Terminator::CondBranch {
            cond: x(9),
            true_target: START,
            false_target: EXIT,
        });
        let mut function = SmirFunction::new(FunctionId(0), START, 0x1000);
        function.blocks = vec![block, SmirBlock::new(EXIT, 0x2000)];

        let mut lowerer = Aarch64X86_64Lowerer::new();
        lowerer.set_fast_tlb(true);
        lowerer.set_atomic_pair_helpers(true);
        lowerer.set_budgeted_native_exit_edges(true);
        lowerer.set_native_exits([(EXIT, 0x2000)].into());
        lowerer.set_native_exit_edges([((START, START), 0x1000)].into());
        lowerer.set_block_insn_counts([(START, 3)].into());
        lowerer.set_linked_region(A64LinkedRegion {
            entry_pc: 0x1000,
            longest_pass: 3,
            ..Default::default()
        });
        let result = lowerer.lower_function(&function).expect("lower the loop");
        // The maps name the blocks of the function again.
        assert_eq!(lowerer.block_insn_counts, [(START, 3)].into());
        assert_eq!(lowerer.native_exit_edges.len(), 1);

        let code = lowerer.finalize().expect("finalize the code");
        let mut starts: Vec<(usize, BlockId)> = result
            .block_offsets
            .iter()
            .map(|(&block, &offset)| (offset, block))
            .collect();
        starts.sort_by_key(|&(offset, _)| offset);
        let part = |found: &dyn Fn(BlockId) -> bool| {
            let index = starts.iter().position(|&(_, block)| found(block));
            index.map_or(Vec::new(), |index| {
                code[starts[index].0..starts[index + 1].0].to_vec()
            })
        };
        // The guard has the lowest of the new numbers, and the copy the highest.
        let highest = starts.iter().map(|&(_, block)| block.0).max();
        Lowered {
            guard: part(&|block| block == BlockId(2)),
            fast: part(&|block| Some(block.0) == highest && block != EXIT),
            slow: part(&|block| block == START),
            frame_slots: lowerer.virtual_slots.len(),
        }
    }

    #[test]
    fn accesses_of_the_fast_copy_have_no_lookup() {
        let access = |host, address, writeback: Option<i64>| {
            OpKind::ArmHostAccess(ArmHostAccess {
                host,
                address,
                writeback: writeback.map(|bytes| ArmWriteback {
                    register: x(1),
                    amount: SrcOperand::Imm(bytes),
                }),
                unprivileged: false,
            })
        };
        let pair = OpKind::LoadPair {
            dst1: x(3),
            dst2: x(4),
            addr: at(1, -16),
            width: MemWidth::B8,
        };
        for operations in [
            vec![load(x(0), Address::Direct(x(1)), MemWidth::B8), add(1, 8)],
            vec![load(x(0), indexed(8), MemWidth::B8), add(2, 1)],
            vec![load(x(0), at(1, 9), MemWidth::B1)],
            vec![pair],
            // ldr s0 and str h3
            vec![access(0xbd40_0000, indexed(4), None), add(2, 1)],
            vec![access(0x7d00_0003, at(1, 6), None)],
            // ld1 {v0.16b}, after which X1 grows
            vec![access(0x4c40_7000, Address::Direct(x(1)), Some(16))],
        ] {
            assert_eq!(lower(&operations).lookups(), [1, 0, 1], "{operations:?}");
        }
    }

    #[test]
    fn a_table_in_two_pages_needs_both_translations() {
        let lookup = |mask| {
            lower(&[
                OpKind::And {
                    dst: x(2),
                    src1: x(3),
                    src2: SrcOperand::Imm(mask),
                    width: OpWidth::W64,
                    flags: FlagUpdate::None,
                },
                load(x(0), indexed(4), MemWidth::B4),
            ])
        };
        assert_eq!(lookup(0xff).lookups(), [2, 0, 1]);
        assert_eq!(lookup(0xf).lookups(), [1, 0, 1]);
        // Without a bound there is no fast copy.
        assert_eq!(lookup(0xffff).lookups(), [0, 0, 1]);
    }

    #[test]
    fn a_pass_of_the_fast_copy_compares_with_the_limit() {
        let operations = [load(x(0), Address::Direct(x(1)), MemWidth::B8), add(1, 8)];
        let Lowered { fast, slow, .. } = lower(&operations);
        let limit = count(&fast, LIMIT.to_le_bytes());
        assert_eq!(limit, 1);
        assert_eq!(count(&slow, LIMIT.to_le_bytes()), 1);
        // The jump back, JL, follows the comparison and precedes the one with the
        // limit of the budget, whose jump is JG.
        let position = |opcode: u8| {
            let jump = [0x0F, opcode];
            fast.windows(2).position(|window| *window == jump)
        };
        let jumps = [position(0x8C), position(0x8F)];
        assert!(jumps.iter().all(Option::is_some), "{fast:x?}");
        assert!(jumps.is_sorted(), "{fast:x?}");
    }

    #[test]
    fn temporaries_of_both_copies_have_registers() {
        let operations = [
            load(VReg::virt(0), Address::Direct(x(1)), MemWidth::B8),
            OpKind::Add {
                dst: x(0),
                src1: x(0),
                src2: SrcOperand::Reg(VReg::virt(0)),
                width: OpWidth::W64,
                flags: FlagUpdate::None,
            },
            add(1, 8),
        ];
        let lowered = lower(&operations);
        assert_eq!(lowered.lookups(), [1, 0, 1]);
        assert_eq!(lowered.frame_slots, 0);
    }

    #[test]
    fn an_interpreted_instruction_keeps_the_loop_as_it_is() {
        let execute = OpKind::ArmRuntime(ArmRuntimeOp::Execute {
            raw: 0xd503_201f,
            target: None,
        });
        let access = load(x(0), Address::Direct(x(1)), MemWidth::B8);
        let lowered = lower(&[access, add(1, 8), execute]);
        assert_eq!(lowered.lookups(), [0, 0, 1]);
    }

    #[test]
    fn an_iteration_has_at_least_the_instructions_of_its_shortest_path() {
        // 0 -> 1 or 2, 1 -> 2, 2 -> 0 or 3
        let branch = |true_target, false_target| Terminator::CondBranch {
            cond: x(9),
            true_target: BlockId(true_target),
            false_target: BlockId(false_target),
        };
        let mut function = SmirFunction::new(FunctionId(0), START, 0x1000);
        let ends = [
            branch(1, 2),
            Terminator::Branch { target: BlockId(2) },
            branch(0, 3),
            Terminator::Return { values: vec![] },
        ];
        let access = load(x(0), Address::Direct(x(1)), MemWidth::B8);
        for (number, end) in ends.into_iter().enumerate() {
            let pc = 0x1000 + 0x10 * number as u64;
            let mut block = SmirBlock::new(BlockId(number as u32), pc);
            block.push_op(SmirOp::new(OpId(0), pc, access.clone()));
            block.set_terminator(end);
            function.blocks.push(block);
        }
        let rules = PageLoopRules {
            streams: 1,
            blocks: 16,
            operations: 16,
            added_operations: 16,
            span: 64,
            fixed_span: 64,
            step: 64,
            enters_slowly: false,
            checks_alignment: false,
            first_id: 0,
            is_suitable: &|_| true,
            can_use: &|_, _| true,
            weight: &|_| 1,
        };
        let pages = PageLoops::new(&function, &rules).expect("a loop");
        let maps = BlockMaps {
            instruction_counts: [2, 100, 5, 1]
                .into_iter()
                .enumerate()
                .map(|(number, count)| (BlockId(number as u32), count))
                .collect(),
            ..Default::default()
        };
        assert_eq!(shortest_iteration(&function, &pages.loops[0], &maps), 7);
    }
}
