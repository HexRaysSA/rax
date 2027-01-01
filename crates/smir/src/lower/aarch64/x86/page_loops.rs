//! Loops that translate their addresses in front of a page.
//!
//! [`crate::optimize::page_loops`] gives such a loop a second copy, whose accesses
//! use translations, called pins, that a guard in front of the loop has looked up.
//! The region has no registers left for all of them, so they are in
//! `Aarch64GuestRegs::page_loop`: an access of the fast copy loads its pin and
//! needs neither a lookup nor a test.
//!
//! Few instructions need all [`TEMPS`]. The guard loads the pins with the most
//! accesses into those that no instruction of the fast copy uses, up to two. Only the
//! code shows which ones are free, so the region is emitted once more if it has written
//! one of them.
//!
//! [`REMAINING`] also counts the iterations. The guard computes the limit below
//! which it falls when a page ends, or when the region has to look at its
//! [`budget`](super::budget). It stores the limit and takes it out of
//! [`REMAINING`], so that the fast copy only tests the sign at the end of each
//! iteration. This reserve ([`StaticState::has_reserve`](super::state::StaticState))
//! goes back into [`REMAINING`] on every edge out of the fast copy and in front of
//! the interpreter. Below the limit the fast copy does what the slow copy does at
//! each edge, so that it stops at the same instruction.
//!
//! Only the interpreter and changes of EFLAGS.AC invalidate translations. An
//! instruction of the fast copy that the interpreter has executed therefore
//! continues in the slow copy, and a loop with an instruction that always needs
//! the interpreter or changes EFLAGS.AC has one copy only.
//!
//! None of this changes a flag of the guest.

use std::collections::{HashMap, HashSet};

use crate::ir::ops::OpKind;
use crate::ir::types::{Address, BlockId, OpWidth, VReg};
use crate::ir::{SmirBlock, SmirFunction, Terminator};
use crate::lower::LowerError;
use crate::optimize::page_loops::{
    PageLoop, PageLoopRules, PageLoops, Role, Stream, single_operand,
};

use super::super::page_loops::stream_guard::{
    GuardRegisters, ITERATIONS_AFTER_MISS, MOST_ITERATIONS, StreamGuard,
};
use super::super::page_loops::{COUNT, MAX_PINS, pin_slot};
use super::super::x86_simd::{Pin, RESIDENT_REGISTERS, ResidentPin, ResidentPins};
use super::asm::{Label, Logic, Shift};
use super::control::region_successors;
use super::liveness::may_exit;
use super::state::{MAPPED_GPRS, guest_gpr};
use super::vector::is_vector_instruction;
use super::windows::Windows;
use super::{
    Aarch64Lowerer, ColdKind, MAX_REGION_INSTRUCTIONS, READ_TLB, REMAINING, RegionEmitter, S0, S1,
    S2, STATE, TEMPS, WRITE_TLB, X86A64RegionOptions, unsupported,
};

/// Most instructions of an iteration that has the limit taken out of [`REMAINING`].
const LONGEST_WITH_RESERVE: u32 = 32;

/// What a pin contains besides the distance between guest and host addresses.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct Origin {
    /// A guest register that is the base of every access and that no instruction
    /// of the loop changes.
    base: Option<u8>,
    /// A part of each displacement.
    displacement: i64,
}

impl Origin {
    /// `base` for all accesses, whose addresses are `addresses`, and the
    /// displacement with which they need the fewest instructions.
    fn new(base: Option<u8>, addresses: &[&Address]) -> Self {
        let displacements = || addresses.iter().map(|address| displacement_of(address));
        let has_register = |address: &&Address| base.is_none() && has_base(address);
        let has_index = |address: &&Address| matches!(address, Address::BaseIndexScale { .. });
        let needs_register = addresses.iter().any(|it| has_register(it) || has_index(it));
        let chosen = if needs_register {
            // A host address has a register or a displacement. Let most accesses
            // have the register. The first of several candidates is the last one
            // with the highest count here.
            let count = |value: &i64| displacements().filter(|other| other == value).count();
            let mut candidates: Vec<i64> = displacements().collect();
            candidates.reverse();
            candidates.into_iter().max_by_key(count)
        } else {
            // Displacements of host instructions have more bits if they are
            // positive.
            displacements().min()
        };
        Self {
            base,
            displacement: chosen.unwrap_or(0),
        }
    }
}

/// The constant part of an address.
fn displacement_of(address: &Address) -> i64 {
    match address {
        Address::BaseOffset { offset, .. } => *offset,
        Address::BaseIndexScale { disp, .. } => (*disp).into(),
        Address::Absolute(address) => *address as i64,
        Address::PcRel {
            offset,
            base: Some(base),
            ..
        } => base.wrapping_add_signed(*offset) as i64,
        _ => 0,
    }
}

/// The loops of a region that have a second copy.
pub(super) struct PageCopies {
    pages: PageLoops,
    /// Fewest instructions of an iteration of each loop.
    lengths: Vec<u32>,
    /// What the pins of each loop contain.
    origins: Vec<Vec<Origin>>,
    /// The pin of the memory operand of each block that uses one.
    pins: HashMap<BlockId, Pin>,
    /// The pins that have a register in each fast copy.
    residents: Vec<ResidentPins>,
    /// Blocks that are copies of others with the same code.
    peeled: HashMap<BlockId, BlockId>,
}

fn has_base(address: &Address) -> bool {
    match address {
        Address::Direct(_) | Address::BaseOffset { .. } => true,
        Address::BaseIndexScale { base, .. } => base.is_some(),
        _ => false,
    }
}

/// Whether each check of the alignment in an instruction is one of its memory
/// operand in front of all accesses, so that the guard can replace it.
fn checks_operand_first(block: &SmirBlock) -> bool {
    let mut is_accessed = false;
    block.ops.iter().all(|op| match &op.kind {
        OpKind::X86CheckAlignment { addr, .. } => {
            !is_accessed && single_operand(block) == Some(addr)
        }
        kind => {
            is_accessed |= kind.reads_memory() || kind.writes_memory();
            true
        }
    })
}

/// Whether the native code of an operation that completes keeps the translations
/// and access rights of all pages.
fn keeps_translations(kind: &OpKind) -> bool {
    match kind {
        // It can change EFLAGS.AC.
        OpKind::WriteFlags { .. } => false,
        OpKind::Load { .. }
        | OpKind::Store { .. }
        | OpKind::PredLoad { .. }
        | OpKind::PredStore { .. }
        | OpKind::AtomicRmw { .. }
        | OpKind::Cas { .. }
        | OpKind::DivU { .. }
        | OpKind::DivS { .. }
        | OpKind::X86CheckAlignment { .. } => true,
        kind => !may_exit(kind),
    }
}

impl PageCopies {
    /// The region with a second copy of its suitable loops, or `None` if it has
    /// none. The interpreter runs the instructions of the blocks in `callouts`.
    /// `occupied` has registers that loops need for temporary values, with the blocks
    /// at which the loops begin.
    pub(super) fn new(
        function: &SmirFunction,
        options: &X86A64RegionOptions,
        callouts: &HashSet<BlockId>,
        occupied: &HashSet<(BlockId, u8)>,
    ) -> Option<Self> {
        // Linear addresses outside 64-bit mode wrap at 32 bits.
        if options.mode32 || options.no_memory {
            return None;
        }
        let with_pins: HashSet<BlockId> = function
            .blocks
            .iter()
            .filter(|block| single_operand(block).is_some() && checks_operand_first(block))
            .map(|block| block.id)
            .collect();
        let exits = options.exits.keys().map(|id| id.0 + 1);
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
            first_id: exits.fold(0, u32::max),
            is_suitable: &|block| {
                let has_vectors = is_vector_instruction(&block.ops);
                !options.exits.contains_key(&block.id)
                    && !callouts.contains(&block.id)
                    && matches!(
                        block.terminator,
                        Terminator::Branch { .. } | Terminator::CondBranch { .. }
                    )
                    && block.ops.iter().all(|op| {
                        has_vectors && !matches!(op.kind, OpKind::WriteFlags { .. })
                            || keeps_translations(&op.kind)
                    })
            },
            can_use: &|block, _| with_pins.contains(&block),
            weight: &|_| 1,
        };
        let pages = PageLoops::new(function, &rules)?;
        if pages.func.blocks.len() > MAX_REGION_INSTRUCTIONS {
            return None;
        }
        let mut copies = Self {
            lengths: pages
                .loops
                .iter()
                .map(|found| shortest_iteration(&pages, found.slow))
                .collect(),
            origins: Vec::new(),
            pins: HashMap::new(),
            residents: Vec::new(),
            peeled: HashMap::new(),
            pages,
        };
        copies.choose_origins();
        let loops = copies.pages.loops.iter();
        copies.residents = loops
            .map(|found| {
                let is_free = |register: &u8| !occupied.contains(&(found.slow, *register));
                let registers = RESIDENT_REGISTERS.into_iter().filter(is_free);
                let mut pins = registers
                    .zip(copies.busiest_pins(found))
                    .map(|(register, slot)| ResidentPin { register, slot });
                std::array::from_fn(|_| pins.next())
            })
            .collect();
        Some(copies)
    }

    /// The pins of a fast copy, those with the most accesses first.
    fn busiest_pins(&self, found: &PageLoop) -> Vec<usize> {
        let copies = found.blocks().filter_map(|id| found.fast_copy(id));
        let accesses: Vec<usize> = copies
            .filter_map(|id| self.pins.get(&id))
            .map(|pin| pin.slot)
            .collect();
        let count = |slot: &usize| accesses.iter().filter(|other| *other == slot).count();
        let mut slots = accesses.clone();
        slots.sort_unstable_by_key(|slot| (std::cmp::Reverse(count(slot)), *slot));
        slots.dedup();
        slots
    }

    /// The pins that have a register at `block`.
    pub(super) fn resident_pins(&self, block: BlockId) -> ResidentPins {
        let index = self.fast_loop(block);
        index.map_or_else(ResidentPins::default, |index| self.residents[index])
    }

    /// Where the loop begins whose fast copy contains `block`.
    pub(super) fn head_of_fast(&self, block: BlockId) -> Option<BlockId> {
        let index = self.fast_loop(block)?;
        Some(self.pages.loops[index].slow)
    }

    /// Decide what the pins contain, and assign them to their accesses.
    fn choose_origins(&mut self) {
        for found in &self.pages.loops {
            let accesses: Vec<(BlockId, &SmirBlock, usize)> = found
                .blocks()
                .filter_map(|id| {
                    let id = found.fast_copy(id)?;
                    let block = self.pages.func.get_block(id)?;
                    Some((id, block, self.pages.stream_of_block(block)?))
                })
                .collect();
            let origin = |(number, stream): (usize, &Stream)| {
                let addresses: Vec<&Address> = accesses
                    .iter()
                    .filter(|(_, _, other)| *other == number)
                    .filter_map(|(_, block, _)| single_operand(block))
                    .collect();
                let base = stream.base.and_then(guest_gpr);
                Origin::new(base.filter(|base| *base < MAPPED_GPRS), &addresses)
            };
            let origins: Vec<Origin> = found.streams.iter().enumerate().map(origin).collect();
            for (id, _, stream) in accesses {
                let pin = Pin {
                    slot: pin_slot(stream) as usize,
                    has_base: origins[stream].base.is_some(),
                    displacement: origins[stream].displacement,
                };
                self.pins.insert(id, pin);
            }
            self.origins.push(origins);
        }
    }

    pub(super) fn function(&self) -> &SmirFunction {
        &self.pages.func
    }

    /// Let each block of `copies` do the same as the one with which it comes.
    pub(super) fn add_peeled(&mut self, copies: HashMap<BlockId, BlockId>) {
        self.peeled = copies;
    }

    fn name(&self, block: BlockId) -> BlockId {
        self.peeled.get(&block).copied().unwrap_or(block)
    }

    pub(super) fn role(&self, block: BlockId) -> Option<Role> {
        self.pages.role(self.name(block))
    }

    /// Whether the region without copies does not have the block.
    pub(super) fn is_new(&self, block: BlockId) -> bool {
        self.role(block).is_some() || self.pages.original(self.name(block)).is_some()
    }

    /// The block of the region without copies that `block` stands for.
    pub(super) fn original(&self, block: BlockId) -> BlockId {
        let block = self.name(block);
        self.pages.original(block).unwrap_or(block)
    }

    /// Whether `block` belongs to a loop that has two copies.
    pub(super) fn has_copies(&self, block: BlockId) -> bool {
        let original = self.original(block);
        let mut loops = self.pages.loops.iter();
        loops.any(|found| found.fast_copy(original).is_some())
    }

    /// Where the slow copy continues behind `block` of a fast copy, if that is
    /// always the same place.
    pub(super) fn slow_successor(&self, block: BlockId) -> Option<BlockId> {
        self.pages.slow_successor(self.name(block))
    }

    /// The loop whose fast copy contains `block` or ends an iteration with it.
    pub(super) fn fast_loop(&self, block: BlockId) -> Option<usize> {
        let block = self.name(block);
        if let Some(Role::Step(index)) = self.pages.role(block) {
            return Some(index);
        }
        let original = self.pages.original(block)?;
        let mut loops = self.pages.loops.iter();
        loops.position(|found| found.fast_copy(original) == Some(block))
    }

    /// The vector instructions of the fast copies that cannot miss the inline TLB.
    pub(super) fn vectors_without_misses(&self) -> HashSet<BlockId> {
        let has_access = |block: &SmirBlock| {
            let mut kinds = block.ops.iter().map(|op| &op.kind);
            kinds.any(|kind| kind.reads_memory() || kind.writes_memory())
        };
        let blocks = self.pages.func.blocks.iter();
        blocks
            .filter(|block| self.fast_loop(block.id).is_some())
            .filter(|block| is_vector_instruction(&block.ops))
            .filter(|block| self.pin(block.id).is_some() || !has_access(block))
            .map(|block| block.id)
            .collect()
    }

    /// Whether the fast copy of a loop has the limit of its iterations taken out of
    /// [`REMAINING`], which saves two instructions in each iteration and costs three
    /// for each guard and exit.
    fn uses_reserve(&self, index: usize) -> bool {
        self.lengths[index] <= LONGEST_WITH_RESERVE
    }

    pub(super) fn pin(&self, block: BlockId) -> Option<Pin> {
        self.pins.get(&self.name(block)).copied()
    }
}

/// Instructions on the shortest path through the slow copy at `head`.
fn shortest_iteration(pages: &PageLoops, head: BlockId) -> u32 {
    let mut reached = HashSet::from([head]);
    let mut current = vec![head];
    let mut length = 1;
    while !current.is_empty() {
        let mut next = Vec::new();
        for block in current.iter().filter_map(|id| pages.func.get_block(*id)) {
            for target in region_successors(&block.terminator) {
                if matches!(pages.role(target), Some(Role::Wait(_))) {
                    return length;
                }
                if reached.insert(target) {
                    next.push(target);
                }
            }
        }
        current = next;
        length += 1;
    }
    1
}

/// Translates the streams of one loop.
struct Guard<'e, 'f> {
    emitter: &'e mut RegionEmitter<'f>,
    slow: BlockId,
    /// Fewest instructions of an iteration.
    length: u32,
    origins: &'e [Origin],
    /// Cold code that enters the slow copy, by the number of iterations.
    failures: Vec<(u32, Label)>,
}

impl StreamGuard for Guard<'_, '_> {
    fn lowerer(&mut self) -> &mut Aarch64Lowerer {
        &mut self.emitter.asm.lowerer
    }

    fn emit_term(&mut self, register: VReg, scratch: u8) -> Result<u8, LowerError> {
        let guest = guest_gpr(register)
            .ok_or_else(|| unsupported("address of a loop without general registers"))?;
        if guest >= MAPPED_GPRS {
            self.emitter.emit_extended_load(guest, scratch);
            return Ok(scratch);
        }
        Ok(guest)
    }

    fn emit_table(&mut self, writes: bool, _scratch: u8) -> u8 {
        if writes { WRITE_TLB } else { READ_TLB }
    }

    fn emit_pin(
        &mut self,
        pin: usize,
        _stream: &Stream,
        _address: u8,
        distance: u8,
    ) -> Result<(), LowerError> {
        let asm = &mut self.emitter.asm;
        let Origin { base, displacement } = self.origins[pin];
        if let Some(base) = base {
            asm.add(true, distance, distance, base);
        }
        if displacement != 0 {
            asm.add_imm(true, distance, distance, displacement, S0);
        }
        asm.str(3, distance, STATE, pin_slot(pin) as usize);
        Ok(())
    }

    fn emit_pinned_distance(
        &mut self,
        pin: usize,
        _stream: &Stream,
        result: u8,
        scratch: u8,
    ) -> Result<(), LowerError> {
        let asm = &mut self.emitter.asm;
        asm.ldr(3, result, STATE, pin_slot(pin) as usize);
        let Origin { base, displacement } = self.origins[pin];
        if let Some(base) = base {
            asm.sub(true, result, result, base);
        }
        if displacement != 0 {
            let displacement = displacement.wrapping_neg();
            asm.add_imm(true, result, result, displacement, scratch);
        }
        Ok(())
    }

    fn emit_failure(&mut self, register: u8, iterations: u32) {
        let known = self.failures.iter().find(|(other, _)| *other == iterations);
        let label = match known {
            Some((_, label)) => *label,
            None => {
                let label = self.emitter.cold_stub(ColdKind::SlowCopy {
                    head: self.slow,
                    distance: iterations * self.length,
                });
                self.failures.push((iterations, label));
                label
            }
        };
        self.emitter.asm.cbnz(true, register, label);
    }
}

impl RegionEmitter<'_> {
    pub(super) fn page_role(&self, block: BlockId) -> Option<Role> {
        self.pages?.role(block)
    }

    /// The translation for the memory operand of an instruction.
    pub(super) fn page_pin(&self, block: BlockId) -> Option<Pin> {
        self.pages?.pin(block)
    }

    /// Emit a block without instructions, which enters or continues a copy of a
    /// loop. Returns whether control reaches the code that is emitted next.
    pub(super) fn emit_page_block(
        &mut self,
        block: &SmirBlock,
        role: Role,
        next: Option<BlockId>,
    ) -> Result<bool, LowerError> {
        let Terminator::CondBranch {
            true_target,
            false_target,
            ..
        } = block.terminator
        else {
            return Err(LowerError::Internal("page loop without a guard".into()));
        };
        self.state.windows = Windows::NONE;
        if !matches!(role, Role::Step(_)) {
            self.settle_for(block.id);
        }
        match role {
            Role::Enter(_) => Err(LowerError::Internal(
                "page loop that begins with its slow copy".into(),
            )),
            Role::Guard(index) => {
                self.emit_guard(index, false_target)?;
                self.emit_edge(block, true_target, next)
            }
            Role::Step(_) => self.emit_iteration_end(block, true_target, false_target, true, next),
            Role::Wait(_) => {
                self.emit_safepoint(block.guest_pc);
                self.emit_iteration_end(block, true_target, false_target, false, next)
            }
        }
    }

    /// Set the pins and the limit for the next iterations of a loop, or go to its
    /// slow copy.
    fn emit_guard(&mut self, index: usize, slow: BlockId) -> Result<(), LowerError> {
        let Some(copies) = self.pages else {
            return Ok(());
        };
        let length = copies.lengths[index];
        let [count, first, second, third, _] = TEMPS;
        let registers = GuardRegisters {
            count,
            scratches: [first, second, third],
        };
        self.asm.movi(count, MOST_ITERATIONS.into());
        let mut guard = Guard {
            emitter: self,
            slow,
            length,
            origins: &copies.origins[index],
            failures: Vec::new(),
        };
        for (pin, stream) in copies.pages.loops[index].streams.iter().enumerate() {
            guard.emit_stream_guard(pin, stream, registers)?;
        }
        let code = guard.lowerer();
        code.emit_bitfield(first, count, 0b10, 63, 63, OpWidth::W64)?; // lsr #63
        guard.emit_failure(first, ITERATIONS_AFTER_MISS);

        // limit = max(REMAINING - count * length, 0)
        let asm = &mut self.asm;
        asm.movi(first, length.into());
        asm.msub(true, first, count, first, REMAINING);
        let (and, sign) = (Logic::And, Shift::Asr);
        asm.logic(true, and, true, first, first, first, sign, 63);
        asm.str(3, first, STATE, COUNT as usize);
        if copies.uses_reserve(index) {
            asm.sub(true, REMAINING, REMAINING, first);
            self.state.has_reserve = true;
        }
        for pin in copies.residents[index].into_iter().flatten() {
            asm.lowerer.load_resident_pin(pin);
        }
        Ok(())
    }

    /// Whether [`REMAINING`] lacks the limit of a page loop at the head of `block`,
    /// one of its fast copy.
    pub(super) fn needs_reserve(&self, block: BlockId) -> bool {
        self.pages.is_some_and(|pages| {
            let found = pages.fast_loop(block);
            found.is_some_and(|index| pages.uses_reserve(index))
        })
    }

    /// Take the limit of a page loop out of [`REMAINING`], or put it back, if the
    /// state is not as wanted.
    pub(super) fn set_reserve(&mut self, wanted: bool) {
        if self.state.has_reserve == wanted {
            return;
        }
        self.asm.ldr(3, S2, STATE, COUNT as usize);
        let asm = &mut self.asm;
        asm.addsub(true, wanted, false, REMAINING, REMAINING, S2, 0);
        self.state.has_reserve = wanted;
    }

    /// Let the slow copy at `head` run until [`REMAINING`] has decreased by more
    /// than `distance`.
    pub(super) fn emit_slow_entry(
        &mut self,
        head: BlockId,
        distance: u32,
    ) -> Result<(), LowerError> {
        let asm = &mut self.asm;
        asm.add_imm(true, S0, REMAINING, -i64::from(distance), S2);
        asm.str(3, S0, STATE, COUNT as usize);
        self.emit_edge_transfer(head)
    }

    /// Continue at `head`, or at `guard` below the limit. The fast copy has not
    /// looked at the budget before and `checks` it then.
    fn emit_iteration_end(
        &mut self,
        block: &SmirBlock,
        guard: BlockId,
        head: BlockId,
        checks: bool,
        next: Option<BlockId>,
    ) -> Result<bool, LowerError> {
        self.flush_retired();
        let mut rest = REMAINING;
        if !self.state.has_reserve {
            rest = S0;
            self.asm.ldr(3, S1, STATE, COUNT as usize);
            self.asm.sub(true, rest, REMAINING, S1);
        }
        let leave = ColdKind::NextGuard {
            guest_pc: checks.then_some(block.guest_pc),
            guard,
        };
        if let Some(start) = self.near_head(head) {
            self.emit_edge_unless(rest, leave, head, start);
            return Ok(false);
        }
        self.asm.lsr_imm(true, S0, rest, 63);
        let leave = self.cold_stub(leave);
        self.asm.cbnz(true, S0, leave);
        if next == Some(head) && self.is_pending(head) {
            return self.emit_edge(block, head, next);
        }
        if !self.emit_vector_loop_edge(head) {
            self.emit_edge_transfer(head)?;
        }
        Ok(false)
    }

    /// Continue at the guard of a loop. With a guest address, look at the budget
    /// before.
    pub(super) fn emit_next_guard(
        &mut self,
        guest_pc: Option<u64>,
        guard: BlockId,
    ) -> Result<(), LowerError> {
        if let Some(guest_pc) = guest_pc {
            self.emit_safepoint(guest_pc);
        }
        self.emit_edge_transfer(guard)
    }
}
