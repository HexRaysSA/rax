//! Linked regions: AArch64 guest regions that branch to each other, and that
//! work with the host registers their guest code leaves free.
//!
//! Without [`Aarch64Lowerer::set_linked_region`], a region returns to the
//! runtime at every exit, accesses guest `SP`, `X18`, `X28` and `X30` in the
//! register file, and saves a host register on the stack for every temporary
//! value.
//!
//! # Between two regions
//!
//! The guest registers that have a host register of the same name, NZCV and, in
//! FP regions, V0-V31, FPCR and FPSR are live in the host. Everything else is
//! in the register file. The return address of the entry trampoline is on top
//! of the host stack, and host `X30` is free.
//!
//! # Inside a region
//!
//! A region *takes* the host registers of guest registers that it never names.
//! It stores their guest values in the register file when it starts and loads
//! them again when it ends, so the slot of a taken register always holds the
//! guest value. A taken register is one of
//!
//! - a scratch register, which holds nothing between two operations,
//! - the home of a register file slot that the region uses often,
//! - the home of temporary values that one guest instruction uses,
//! - the host address of memory that several instructions of a block access; see
//!   `shared_probes`, or
//! - the count of a loop or a translation from in front of it; see `page_loops`.
//!
//! Compiled functions often name all registers, but many of them only to save and
//! restore them. A region that has better uses for their host registers leaves
//! these guest registers in the register file too, and takes the host registers.
//! Instructions that name them access the file, like those with X18.
//!
//! Callbacks may use and change every guest register, so the homes are stored
//! before a call and loaded after it like the other live registers. They may
//! also change the translations of guest addresses, so no host address of a block
//! is used after a call. Loops whose callbacks do not change translations keep
//! theirs.

use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use crate::abi::aarch64::Aarch64GuestRegs;
use crate::abi::aarch64::jump_table::{
    A64_JUMP_ENTRY_BYTES, A64_JUMP_TABLE_BITS, A64_JUMP_TABLE_BYTES,
};
use crate::hash::FastHashMap;
use crate::ir::ops::{ArmCpuField, ArmRuntimeOp, OpKind, SmirOp};
use crate::ir::types::{ArchReg, ArmReg, BlockId, OpWidth, VReg, VirtualId};
use crate::ir::{SmirBlock, SmirFunction, Terminator};
use crate::lower::LowerError;
use crate::optimize::page_loops::PageLoops;

use super::calls::{A64Call, A64Return, LinkedCalls};
use super::kept_values::KeptValues;
use super::loop_edges::{LIMIT, LoopLeave, RETIRED};
use super::operand_table::{OperandTable, operands};
use super::page_loops::LinkedPages;
use super::shared_probes::{MAX_HOST_ADDRESSES, SharedProbes};
use super::state_regs::A64OperandBacking;
use super::{A64_GUEST_CTX_OFFSET, A64_GUEST_SP_OFFSET, A64_STATE_REG, Aarch64Lowerer};

/// Host register of the return address, which a linked region keeps on the
/// stack. Operands cannot name it, but addresses and the exits use it.
pub(super) const LINK: u8 = 30;
/// XZR as the register that a store reads.
pub(super) const ZERO: u8 = 31;
/// Scratch registers of a region with enough free registers. The exits need two.
const SCRATCHES: usize = 2;
/// Most temporary values of one guest instruction that have a home.
const TEMPORARY_HOMES: usize = 3;
/// Uses of a register file slot that pay for its home: storing and loading the
/// taken register, and loading and storing the slot.
const HOME_COST: u64 = 4;
/// Instructions of a probe that an access with a known host address saves,
/// compared with the one that a home saves for each use.
const PROBE_COST: u64 = 7;
/// The same for a translation from in front of a loop. It can stay in the state.
const PIN_COST: u64 = 1;
/// How much more often a block is assumed to run for each loop around it.
const LOOP_WEIGHT: u64 = 8;

/// What the lowerer has to know about a linked region.
///
/// The runtime must supply `exit_request_ptr`, `jump_table_ptr` and the TLB
/// pointers in the register file. None of them may be zero. It calls
/// [`Aarch64GuestRegs::allow_retirement`] before it enters a region.
///
/// The region uses the host address from a TLB entry until the end of a block or
/// the next callback. With loop edges that look at a budget, some loops use it for
/// up to 1,024 iterations and across callbacks for ordinary loads and stores. These
/// callbacks must not change the use of memory that has an entry. Whoever
/// invalidates an entry from another thread has to wait until native code has ended
/// before the memory gets another use. Entries for writes must belong to pages that
/// can also be read.
#[derive(Clone, Debug, Default)]
pub struct A64LinkedRegion {
    /// Guest address of the entry block.
    pub entry_pc: u64,
    /// The most instructions between the entry or a loop edge and the next loop
    /// edge or exit. The region stops at the entry or a loop edge unless
    /// `retirement_budget` covers them. It looks for a request in
    /// `exit_request_ptr` only when `retirement_limit` does not.
    pub longest_pass: u64,
    /// The region must not start with a misaligned guest SP.
    pub needs_aligned_sp: bool,
    /// Exits before an instruction that native code cannot run now, not even in
    /// the region that starts with it. They return to the runtime.
    pub returning_exits: HashSet<BlockId>,
    /// Blocks behind which the next loop edge or region looks for a request of the
    /// runtime, even if `retirement_limit` covers a pass.
    pub request_checks: HashSet<BlockId>,
    /// The PSTATE.BTYPE that the indirect branch at the end of a block sets, if
    /// it is not 0. The operations of the block store it. For a block that ends
    /// with a direct branch, the type of the indirect branch that led to it from
    /// inside the region; the operations of that block clear PSTATE.BTYPE.
    pub branch_types: HashMap<BlockId, u8>,
    /// PSTATE.BTYPE in the CPU. The first instruction of the region clears it.
    pub branch_type_field: Option<ArmCpuField>,
    /// The calls of functions that return to several places in the region. Each
    /// block ends with a branch to the function.
    pub calls: HashMap<BlockId, A64Call>,
    /// The returns of these functions. Each block ends with a branch to code that
    /// compares the target with the places to return to. This code may only define
    /// temporary values that no other code uses. A block to return to closes a loop
    /// if its number is not larger.
    pub returns: HashMap<BlockId, A64Return>,
}

/// A register file slot that stays in a host register.
#[derive(Clone, Copy, Debug)]
struct Home {
    /// Byte offset of the slot.
    slot: u32,
    register: u8,
    /// Whether the region changes the value.
    written: bool,
}

/// A temporary value of the current guest instruction that is in a register.
#[derive(Clone, Copy, Debug)]
pub(super) struct TemporaryHome {
    register: u8,
    /// Its stack slot, which holds the value during a callback.
    slot: u32,
}

/// How native code continues at an exit.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ExitRoutine {
    /// In the region for the guest PC in host `X30` if the jump table has one for
    /// a branch that sets this PSTATE.BTYPE, otherwise like `Return`.
    Link(u8),
    /// In the runtime, with the guest PC in host `X30`.
    Return,
    /// In the runtime, after a callback has stored everything but the registers
    /// that are live between regions.
    Leave,
}

/// A linked region that is being lowered.
#[derive(Default)]
pub(super) struct LinkedState {
    pub(super) region: A64LinkedRegion,
    /// Bit `n` is set if the region names `Xn`, but leaves it in the register file
    /// and takes the host register.
    in_file: u32,
    /// Operands name host registers, see [`Aarch64Lowerer::with_host_names`].
    names_host: bool,
    /// No guest register may stay in the file that has a host register.
    keeps_names: bool,
    scratches: Vec<u8>,
    /// Scratch registers that an operation is using.
    busy: Vec<u8>,
    /// What the others hold, if `in_file` is not empty.
    kept: KeptValues,
    homes: Vec<Home>,
    /// Homes of the temporary values of one instruction, by their number in it.
    temporaries: Vec<u8>,
    /// The number of each temporary value that has a home.
    temporary_numbers: FastHashMap<VirtualId, usize>,
    /// The temporary values of the current instruction.
    current: Vec<TemporaryHome>,
    pub(super) probes: SharedProbes,
    pub(super) pages: LinkedPages,
    pub(super) calls: LinkedCalls,
    entry_offset: usize,
    /// Branches to the exit routines, which follow the blocks.
    exits: Vec<(usize, ExitRoutine)>,
    /// The parts of the loop edges that follow the blocks.
    loop_leaves: Vec<LoopLeave>,
    /// The PSTATE.BTYPE that the current block ends with.
    branch_type: u8,
    /// The current block is one of `returning_exits`.
    returns: bool,
    /// See [`Aarch64Lowerer::has_distant_leaves`].
    is_distant: bool,
}

impl LinkedState {
    /// The taken registers in ascending order.
    fn taken(&self) -> Vec<u8> {
        let homes = self.homes.iter().map(|home| home.register);
        let mut taken: Vec<u8> = homes
            .chain(self.scratches.iter().copied())
            .chain(self.temporaries.iter().copied())
            .chain(self.probes.registers.iter().copied())
            .chain(self.pages.registers())
            .chain(guest_registers().filter(|register| self.in_file >> register & 1 != 0))
            .collect();
        taken.sort_unstable();
        taken.dedup();
        taken
    }

    /// Whether `count` registers hold nothing between two operations.
    pub(super) fn has_scratches(&self, count: usize) -> bool {
        self.scratches.len() >= count
    }

    fn home(&self, slot: u32) -> Option<u8> {
        self.homes
            .iter()
            .find(|home| home.slot == slot)
            .map(|home| home.register)
    }
}

/// Registers that an operation may change until it releases them.
#[derive(Clone, Debug)]
pub(super) struct Scratches {
    pub(super) registers: Vec<u8>,
    /// Those whose values are on the host stack, in the order they were saved.
    saved: Vec<u8>,
}

impl Scratches {
    /// Bytes that the saved values occupy on the host stack.
    pub(super) fn stack_bytes(&self) -> u32 {
        self.saved.len().div_ceil(2) as u32 * 16
    }
}

/// How a function uses registers and register file slots.
#[derive(Default)]
struct Uses {
    /// Bit `n` is set if an operation names `Xn`.
    named: u32,
    /// Weighted number of times that operations name `Xn`.
    names: [u64; 31],
    /// The same for temporary values.
    temporaries: u64,
    /// Weighted number of accesses to memory that need scratch registers.
    accesses: u64,
    /// Weighted number of accesses to each slot, and whether one is a write.
    slots: FastHashMap<u32, (u64, bool)>,
    /// Weighted number of probes that each further register for host addresses
    /// saves.
    saved_probes: [u64; MAX_HOST_ADDRESSES],
}

/// What a taken register holds for the whole region or for several instructions.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
enum Content {
    Slot {
        slot: u32,
        written: bool,
    },
    HostAddress,
    /// A translation from in front of a loop.
    Pin(usize),
}

impl Uses {
    fn slot(&mut self, slot: u32, weight: u64, written: bool) {
        let (total, any_written) = self.slots.entry(slot).or_default();
        *total += weight;
        *any_written |= written;
    }

    fn register(&mut self, register: VReg, weight: u64, written: bool) {
        if let Some(slot) = state_slot(register) {
            self.slot(slot, weight, written);
        } else if let VReg::Arch(ArchReg::Arm(ArmReg::X(number))) = register {
            self.named |= 1 << number;
            self.names[usize::from(number)] += weight;
        } else if let VReg::Virtual(_) = register {
            self.temporaries += weight;
        }
    }

    /// What can be in a register, by its use in descending order.
    fn contents(&self, pins: impl Iterator<Item = (usize, u64)>) -> Vec<(u64, Content)> {
        let pins = pins.map(|(pin, weight)| (weight * PIN_COST, Content::Pin(pin)));
        let slots = self
            .slots
            .iter()
            .map(|(&slot, &(weight, written))| (weight, Content::Slot { slot, written }));
        let host_addresses = self
            .saved_probes
            .iter()
            .map(|&saved| (saved * PROBE_COST, Content::HostAddress));
        let mut contents: Vec<(u64, Content)> = slots
            .chain(host_addresses)
            .chain(pins)
            .filter(|&(weight, _)| weight > HOME_COST)
            .collect();
        contents.sort_unstable_by_key(|&(weight, content)| (std::cmp::Reverse(weight), content));
        contents
    }

    /// The registers that should stay in the file, because their host registers
    /// have a better use. The region has up to `temporaries` temporary values for
    /// one instruction.
    fn registers_in_file(&self, temporaries: usize) -> u32 {
        // Without a scratch register, an operation saves one around its use.
        let scratches = std::iter::repeat_n(2 * self.accesses, SCRATCHES);
        let share = self.temporaries / temporaries.max(1) as u64;
        let contents = self.contents(std::iter::empty());
        let mut wanted: Vec<u64> = scratches
            .chain(std::iter::repeat_n(share, temporaries))
            .chain(contents.iter().map(|&(weight, _)| weight))
            .collect();
        wanted.sort_unstable_by_key(|&weight| std::cmp::Reverse(weight));

        let is_named = |register: &u8| self.named >> register & 1 != 0;
        let free = guest_registers().filter(|register| !is_named(register));
        let mut named: Vec<(u64, u8)> = guest_registers()
            .filter(is_named)
            .map(|register| (self.names[usize::from(register)], register))
            .collect();
        named.sort_unstable();
        wanted
            .into_iter()
            .skip(free.count())
            .zip(named)
            .take_while(|&(gain, (loss, _))| gain > loss + HOME_COST)
            .fold(0, |registers, (_, (_, register))| registers | 1 << register)
    }
}

/// Offset of a guest register that has no host register of the same name.
fn state_slot(register: VReg) -> Option<u32> {
    match register {
        VReg::Arch(ArchReg::Arm(ArmReg::Sp)) => Some(A64_GUEST_SP_OFFSET),
        VReg::Arch(ArchReg::Arm(ArmReg::X(number @ (18 | 28 | 30)))) => Some(u32::from(number) * 8),
        _ => None,
    }
}

/// Host registers that hold the guest register of the same name, in the order in
/// which a region takes them.
fn guest_registers() -> impl Iterator<Item = u8> {
    (0..=17).rev().chain(19..=27).chain([29])
}

/// The registers that a terminator reads.
fn terminator_operands(terminator: &Terminator) -> Vec<VReg> {
    match terminator {
        Terminator::CondBranch { cond, .. } => vec![*cond],
        Terminator::IndirectBranch { target, .. } | Terminator::Switch { index: target, .. } => {
            vec![*target]
        }
        Terminator::Call { target, .. } | Terminator::TailCall { target, .. } => {
            target.regs().into_iter().collect()
        }
        _ => Vec::new(),
    }
}

impl Aarch64Lowerer {
    /// Lower the function as a linked region. Requires hybrid state registers.
    pub fn set_linked_region(&mut self, region: A64LinkedRegion) {
        self.linked = Some(LinkedState {
            region,
            ..Default::default()
        });
    }

    /// Whether the function that was lowered last needs the FP/SIMD trampoline,
    /// for itself or for its callbacks.
    pub fn uses_fp_state(&self) -> bool {
        self.uses_fp_state
    }

    /// Where another region enters the function that was lowered last. The
    /// trampoline enters it at `LowerResult::entry_offset`.
    pub fn linked_entry_offset(&self) -> Option<usize> {
        self.linked.as_ref().map(|linked| linked.entry_offset)
    }

    /// Whether operands with the name of guest `Xn` are in the register file although
    /// there is a host register of this name.
    pub(super) fn is_left_in_file(&self, number: u8) -> bool {
        let linked = self.linked.as_ref();
        linked.is_some_and(|linked| !linked.names_host && linked.in_file >> number & 1 != 0)
    }

    /// Emit operations whose operands are host registers and temporary values. The
    /// host register can have the name of a guest register that is in the file.
    pub(super) fn with_host_names<T>(&mut self, emit: impl FnOnce(&mut Self) -> T) -> T {
        let mut set = |this: &mut Self, value| {
            let linked = this.linked.as_mut();
            linked.is_some_and(|linked| std::mem::replace(&mut linked.names_host, value))
        };
        let before = set(self, true);
        let result = emit(self);
        set(self, before);
        result
    }

    /// Whether to lower the region again after an error, without guest registers
    /// in the file that have a host register.
    pub(super) fn try_named_registers(&mut self) -> bool {
        match &mut self.linked {
            Some(linked) if linked.in_file != 0 => {
                linked.keeps_names = true;
                true
            }
            _ => false,
        }
    }

    /// The host register that holds the register file slot at `slot`.
    pub(super) fn slot_home(&self, slot: u32) -> Option<u8> {
        self.linked.as_ref()?.home(slot)
    }

    /// The host register that holds `register`, which has none of its own.
    pub(super) fn register_home(&self, register: VReg) -> Option<u8> {
        let linked = self.linked.as_ref()?;
        match register {
            VReg::Virtual(id) => {
                let number = *linked.temporary_numbers.get(&id)?;
                linked.temporaries.get(number).copied()
            }
            _ => linked.home(state_slot(register)?),
        }
    }

    /// The stack slot number of a temporary value that has a home. Values of
    /// different instructions share them.
    pub(super) fn temporary_number(&self, id: VirtualId) -> Option<usize> {
        let linked = self.linked.as_ref()?;
        linked.temporary_numbers.get(&id).copied()
    }

    /// The number of stack slots for [`Self::temporary_number`].
    pub(super) fn temporary_homes(&self) -> usize {
        let linked = self.linked.as_ref();
        linked.map_or(0, |linked| linked.temporaries.len())
    }

    /// Whether the block is lowered from its operations.
    pub(super) fn has_body(&self, block: &SmirBlock) -> bool {
        !self.native_exits.contains_key(&block.id) && !self.fallback_blocks.contains_key(&block.id)
    }

    /// Choose what the host registers of a linked region hold that `func` does not
    /// name. Returns the function to lower instead if some loops get a second
    /// copy, see [`Self::begin_page_loops`].
    pub(super) fn assign_linked_registers(
        &mut self,
        func: &SmirFunction,
        operands: &OperandTable,
    ) -> Option<Arc<PageLoops>> {
        let linked = self.linked.as_mut()?;
        linked.in_file = 0;
        linked.names_host = false;
        let keeps_names = linked.keeps_names;
        let numbers = self.number_temporaries(func, operands);
        let temporaries = numbers.values().max().map_or(0, |highest| highest + 1);
        let mut named = self.named_registers(func, operands);
        if !keeps_names {
            let probes = self.find_shared_probes(func, None);
            let uses = self.count_uses(func, operands, &probes, None);
            let in_file = uses.registers_in_file(temporaries);
            named &= !in_file;
            self.linked.as_mut()?.in_file = in_file;
        }
        let free = guest_registers().filter(|register| named >> register & 1 == 0);
        let free = free.count().saturating_sub(SCRATCHES + temporaries);
        let pages = self.begin_page_loops(func, free);
        match &pages {
            Some(pages) => {
                let operands = OperandTable::of(&pages.func);
                self.assign_registers(&pages.func, &operands, numbers, Some(pages));
            }
            None => self.assign_registers(func, operands, numbers, None),
        }
        pages
    }

    fn assign_registers(
        &mut self,
        func: &SmirFunction,
        operands: &OperandTable,
        numbers: FastHashMap<VirtualId, usize>,
        pages: Option<&PageLoops>,
    ) {
        let probes = self.find_shared_probes(func, pages);
        let uses = self.count_uses(func, operands, &probes, pages);
        let Some(linked) = &mut self.linked else {
            return;
        };

        let named = uses.named & !linked.in_file;
        let mut free = guest_registers().filter(|register| named >> register & 1 == 0);
        linked.scratches = free.by_ref().take(SCRATCHES).collect();
        let temporaries = numbers.values().max().map_or(0, |highest| highest + 1);
        linked.temporaries = free.by_ref().take(temporaries).collect();
        let homes = linked.temporaries.len();
        linked.temporary_numbers = numbers;
        linked.temporary_numbers.retain(|_, number| *number < homes);
        linked.pages.assign(pages.and_then(|_| free.next()));

        let contents = uses.contents(linked.pages.pin_uses().into_iter().enumerate());
        linked.homes.clear();
        linked.probes = probes;
        for ((_, content), register) in contents.into_iter().zip(free) {
            match content {
                Content::Slot { slot, written } => linked.homes.push(Home {
                    slot,
                    register,
                    written,
                }),
                Content::HostAddress => linked.probes.registers.push(register),
                Content::Pin(pin) => linked.pages.pins[pin] = Some(register),
            }
        }
        linked.busy.clear();
        linked.current.clear();
        linked.exits.clear();
        linked.loop_leaves.clear();
        linked.calls = LinkedCalls::default();
    }

    /// The accesses of `func` that can share a TLB probe.
    fn find_shared_probes(&self, func: &SmirFunction, pages: Option<&PageLoops>) -> SharedProbes {
        if !self.fast_tlb_enabled
            || self.mem_helper_addr_width != OpWidth::W64
            || self.has_tagged_memory()
        {
            return SharedProbes::default();
        }
        let blocks = func.blocks.iter().filter(|block| self.has_body(block));
        // An access with a translation from in front of its loop needs no other.
        SharedProbes::new(blocks, |block, position| {
            pages.is_none_or(|pages| pages.stream(block, position).is_none())
        })
    }

    /// How often a block of the original function runs in relation to the others.
    /// The blocks have such numbers that a loop contains the blocks between its
    /// first and its last one.
    pub(super) fn block_weight(&self, block: BlockId) -> u64 {
        let edges = self.native_exit_edges.keys();
        let loops = edges.filter(|(last, first)| (first.0..=last.0).contains(&block.0));
        LOOP_WEIGHT.pow(loops.count().min(3) as u32)
    }

    /// A number whose bit `n` is set if `func` names `Xn`.
    fn named_registers(&self, func: &SmirFunction, operands: &OperandTable) -> u32 {
        let mut uses = Uses::default();
        for (index, block) in func.blocks.iter().enumerate() {
            if self.has_body(block) {
                for position in 0..block.ops.len() {
                    for &(register, written) in operands.get(index, position) {
                        uses.register(register, 0, written);
                    }
                }
                for register in terminator_operands(&block.terminator) {
                    uses.register(register, 0, false);
                }
            }
        }
        uses.named
    }

    /// Count the accesses to registers and register file slots.
    fn count_uses(
        &self,
        func: &SmirFunction,
        operands: &OperandTable,
        probes: &SharedProbes,
        pages: Option<&PageLoops>,
    ) -> Uses {
        let mut uses = Uses::default();
        for (index, block) in func.blocks.iter().enumerate() {
            if !self.has_body(block) {
                continue;
            }
            let weight = pages.map_or_else(
                || self.block_weight(block.id),
                |pages| pages.weight(block.id),
            );
            let pin = |position| pages.and_then(|pages| pages.stream(block.id, position));
            for (position, op) in block.ops.iter().enumerate() {
                for &(register, written) in operands.get(index, position) {
                    uses.register(register, weight, written);
                }
                if self.probed_table(&op.kind).is_some() {
                    uses.accesses += weight;
                }
                if pin(position).is_none()
                    && let Some(own) = self.probed_table(&op.kind)
                    && let Some(table) = probes.probed_table(block.id, position, own)
                {
                    uses.slot(table as u32, weight, false);
                }
            }
            let saved_probes = probes.saved_probes(block.id);
            for (total, saved) in uses.saved_probes.iter_mut().zip(saved_probes) {
                *total += saved * weight;
            }
            for register in terminator_operands(&block.terminator) {
                uses.register(register, weight, false);
            }
            if self.block_insn_counts.contains_key(&block.id) {
                uses.slot(RETIRED, 2 * weight, true);
            }
            let loop_edges = self
                .native_exit_edges
                .keys()
                .filter(|(source, _)| *source == block.id)
                .count() as u64;
            // The fast copy of a loop only looks at the budget out of line.
            let is_fast = pages.is_some_and(|pages| pages.original(block.id).is_some());
            if loop_edges != 0 && !is_fast {
                uses.slot(RETIRED, loop_edges * weight, true);
                uses.slot(LIMIT, 2 * loop_edges * weight, false);
            }
        }
        uses
    }

    /// Offset of the TLB pointer that `kind` uses for an inline access.
    fn probed_table(&self, kind: &OpKind) -> Option<i32> {
        if !self.fast_tlb_enabled {
            return None;
        }
        match kind {
            OpKind::Load { .. } | OpKind::LoadPair { .. } | OpKind::VLoad { .. } => {
                Some(Aarch64GuestRegs::READ_TLB_PTR_OFFSET)
            }
            OpKind::Store { .. } | OpKind::StorePair { .. } | OpKind::VStore { .. } => {
                Some(Aarch64GuestRegs::WRITE_TLB_PTR_OFFSET)
            }
            OpKind::ArmHostAccess(access) => Some(Self::host_access_table(access)),
            _ => None,
        }
    }

    /// Number the temporary values that only one guest instruction uses, the
    /// terminator belonging to the last one. Others stay on the stack.
    fn number_temporaries(
        &self,
        func: &SmirFunction,
        operands: &OperandTable,
    ) -> FastHashMap<VirtualId, usize> {
        // The instruction of each value, or `None` if there are several.
        let mut owners: FastHashMap<VirtualId, Option<(BlockId, u64)>> = FastHashMap::default();
        let mut order = Vec::new();
        for (block_index, block) in func.blocks.iter().enumerate() {
            if !self.has_body(block) {
                continue;
            }
            let (folded, _) = Self::folded_branch_condition(block);
            let mut note = |register: VReg, pc: u64| {
                let VReg::Virtual(id) = register else {
                    return;
                };
                let instruction = (block.id, pc);
                let owner = owners.entry(id).or_insert_with(|| {
                    order.push((id, instruction));
                    Some(instruction)
                });
                if *owner != Some(instruction) {
                    *owner = None;
                }
            };
            for (index, op) in block.ops.iter().enumerate() {
                if Some(index) != folded {
                    let unread = self.unread_product(&op.kind);
                    for &(register, _) in operands.get(block_index, index) {
                        if Some(register) != unread {
                            note(register, op.guest_pc);
                        }
                    }
                }
            }
            if folded.is_none()
                && let Some(last) = block.ops.last()
            {
                for register in terminator_operands(&block.terminator) {
                    note(register, last.guest_pc);
                }
            }
        }

        let mut counts: FastHashMap<(BlockId, u64), usize> = FastHashMap::default();
        let mut numbers = FastHashMap::default();
        for (id, instruction) in order {
            if owners[&id].is_none() {
                continue;
            }
            let count = counts.entry(instruction).or_default();
            if *count < TEMPORARY_HOMES {
                numbers.insert(id, *count);
                *count += 1;
            }
        }
        numbers
    }

    /// Note that the next operations are those of the instruction `ops`.
    pub(super) fn begin_linked_instruction(&mut self, ops: &[SmirOp]) {
        if self.linked.is_none() {
            return;
        }
        let mut current: Vec<TemporaryHome> = Vec::new();
        for (register, _) in ops.iter().flat_map(operands) {
            if let VReg::Virtual(id) = register
                && let Some(home) = self.register_home(register)
                && let Some(&slot) = self.virtual_slots.get(&id)
                && !current.iter().any(|other| other.register == home)
            {
                current.push(TemporaryHome {
                    register: home,
                    slot,
                });
            }
        }
        self.set_current_temporaries(current);
    }

    /// The temporary values that a slow path of the current instruction needs.
    pub(super) fn current_temporaries(&self) -> Vec<TemporaryHome> {
        let linked = self.linked.as_ref();
        linked.map_or_else(Vec::new, |linked| linked.current.clone())
    }

    pub(super) fn set_current_temporaries(&mut self, current: Vec<TemporaryHome>) {
        if let Some(linked) = &mut self.linked {
            linked.current = current;
        }
    }

    /// Store the temporary values of the current instruction in their stack
    /// slots, or load them. Nothing else may be on the stack.
    pub(super) fn emit_current_temporaries(&mut self, load: bool) -> Result<(), LowerError> {
        for home in self.current_temporaries() {
            let slot = A64OperandBacking::VirtualSlot(home.slot);
            if load {
                self.emit_load_backing(home.register, slot, 0)?;
            } else {
                self.emit_store_backing(home.register, slot, 0)?;
            }
        }
        Ok(())
    }

    /// Whether `op` with its registers replaced by their homes, or `None` if the
    /// operands of `op` cannot be replaced.
    pub(super) fn with_register_homes(&self, op: &SmirOp) -> Option<SmirOp> {
        let homed = |register: VReg| match register {
            VReg::Virtual(_) => register,
            _ => self
                .register_home(register)
                .map_or(register, |home| VReg::Arch(ArchReg::Arm(ArmReg::X(home)))),
        };
        if operands(op)
            .iter()
            .all(|&(register, _)| homed(register) == register)
        {
            return Some(op.clone());
        }
        let mut rewritten = op.clone();
        super::state_regs::rewrite_a64_scalar_op_vregs(&mut rewritten.kind, &homed)
            .then_some(rewritten)
    }

    /// Registers for `count` temporary values of one operation, none of them in
    /// `avoid`. A linked region has some that hold nothing. The others are saved
    /// on the host stack until [`Self::release_scratches`]. Unless `for_addresses`,
    /// operands can name all of them.
    pub(super) fn take_scratches(
        &mut self,
        avoid: &[u8],
        count: usize,
        for_addresses: bool,
    ) -> Result<Scratches, LowerError> {
        let mut registers = Vec::with_capacity(count);
        let mut unusable = avoid.to_vec();
        if let Some(linked) = &self.linked {
            let is_free =
                |register: &u8| !avoid.contains(register) && !linked.busy.contains(register);
            let link = for_addresses.then_some(LINK).filter(is_free);
            registers.extend(
                link.into_iter()
                    .chain(self.free_scratches(avoid))
                    .take(count),
            );
            unusable.extend(linked.taken());
        }
        let mut saved = Vec::new();
        if registers.len() < count {
            saved = Self::scratch_regs(&unusable, count - registers.len())?;
        }
        self.hold_scratches(&registers);
        if let Some(kept) = self.kept_values_mut() {
            kept.drop_registers(&registers);
        }
        for pair in saved.chunks(2) {
            match *pair {
                [first, second] => self.emit_push_pair(first, second),
                [single] => self.emit_push_scratch(single),
                _ => {}
            }
        }
        registers.extend(&saved);
        Ok(Scratches { registers, saved })
    }

    /// The registers outside of `avoid` that hold nothing or a kept value, and that no
    /// operation uses. The value of the first one is read last.
    pub(super) fn free_scratches(&self, avoid: &[u8]) -> Vec<u8> {
        let Some(linked) = &self.linked else {
            return Vec::new();
        };
        let scratches = linked.scratches.iter().copied();
        let mut free: Vec<u8> = scratches
            .filter(|register| !avoid.contains(register) && !linked.busy.contains(register))
            .collect();
        free.sort_by_key(|&register| std::cmp::Reverse(linked.kept.next_read_of(register)));
        free
    }

    /// Note that an operation uses `registers`, until it releases them.
    pub(super) fn hold_scratches(&mut self, registers: &[u8]) {
        if let Some(linked) = &mut self.linked {
            linked.busy.extend(registers);
        }
    }

    /// Note that the code of an operation has been removed again, before which the scratch
    /// registers held `kept`.
    pub(super) fn abandon_operation(&mut self, kept: Option<KeptValues>) {
        if let Some(linked) = &mut self.linked {
            linked.busy.clear();
            linked.kept = kept.unwrap_or_default();
        }
    }

    /// Whether `register` is a scratch register that no operation has to restore.
    pub(super) fn is_lasting_scratch(&self, register: u8) -> bool {
        let linked = self.linked.as_ref();
        linked.is_some_and(|linked| linked.scratches.contains(&register))
    }

    /// What the scratch registers hold between the operations of a region that leaves
    /// guest registers in the file.
    pub(super) fn kept_values(&self) -> Option<&KeptValues> {
        let linked = self.linked.as_ref().filter(|linked| linked.in_file != 0)?;
        Some(&linked.kept)
    }

    pub(super) fn kept_values_mut(&mut self) -> Option<&mut KeptValues> {
        let linked = self.linked.as_mut().filter(|linked| linked.in_file != 0)?;
        Some(&mut linked.kept)
    }

    /// End the use of `scratches`. Every path from [`Self::take_scratches`] has
    /// to do this.
    pub(super) fn release_scratches(&mut self, scratches: &Scratches) {
        self.emit_saved_scratches(scratches);
        if let Some(linked) = &mut self.linked {
            linked
                .busy
                .retain(|register| !scratches.registers.contains(register));
        }
    }

    /// Restore the registers of `scratches` that were saved.
    pub(super) fn emit_saved_scratches(&mut self, scratches: &Scratches) {
        for pair in scratches.saved.chunks(2).rev() {
            match *pair {
                [first, second] => self.emit_pop_pair(first, second),
                [single] => self.emit_pop_scratch(single),
                _ => {}
            }
        }
    }

    /// Load or store general-purpose registers in their register file slots.
    /// `registers` is in ascending order.
    fn emit_guest_registers(&mut self, registers: &[u8], load: bool) {
        let mut rest = registers;
        while let [first, tail @ ..] = rest {
            let (first, slot) = (u32::from(*first), u32::from(*first));
            if let [second, after @ ..] = tail
                && u32::from(*second) == first + 1
            {
                // LDP/STP (signed offset) of X registers.
                let opcode: u32 = if load { 0xa940_0000 } else { 0xa900_0000 };
                let second = u32::from(*second);
                self.emit(
                    opcode | slot << 15 | second << 10 | u32::from(A64_STATE_REG) << 5 | first,
                );
                rest = after;
            } else {
                self.emit_state_access(first as u8, slot * 8, load);
                rest = tail;
            }
        }
    }

    pub(super) fn emit_state_access(&mut self, register: u8, slot: u32, load: bool) {
        self.emit_ldst_unsigned(register, A64_STATE_REG, 3, u32::from(load), slot / 8);
    }

    /// Load the homes from their slots, or store those that the region writes. The
    /// home of the retirement limit gets what the longest pass leaves of it.
    fn emit_homes(&mut self, load: bool) {
        let (homes, pass) = match &self.linked {
            Some(linked) => (linked.homes.clone(), linked.region.longest_pass),
            None => return,
        };
        for home in homes {
            if load || home.written {
                self.emit_state_access(home.register, home.slot, load);
            }
            if load && home.slot == LIMIT {
                // sub home, home, #pass, which `emit_linked_entry` has checked
                let register = u32::from(home.register);
                self.emit(0xd100_0000 | (pass as u32) << 10 | register << 5 | register);
            }
        }
    }

    /// Transfer the general-purpose registers of a linked region between the
    /// host and the register file for a callback. Returns `false` in an ordinary
    /// region.
    pub(super) fn emit_linked_state(&mut self, load: bool) -> bool {
        let Some(linked) = &self.linked else {
            return false;
        };
        let taken = linked.taken();
        let mut live: Vec<u8> = guest_registers()
            .filter(|register| !taken.contains(register))
            .collect();
        live.sort_unstable();
        self.emit_guest_registers(&live, load);
        self.emit_homes(load);
        self.emit_page_state(load);
        true
    }

    /// Two registers for the exit routines after the homes were stored, and the
    /// registers whose values are in their slots while they are used.
    fn exit_registers(&self) -> ([u8; 2], Vec<u8>) {
        let mut restored = self
            .linked
            .as_ref()
            .map_or_else(Vec::new, LinkedState::taken);
        let borrowed: Vec<u8> = guest_registers()
            .filter(|register| !restored.contains(register))
            .take(2usize.saturating_sub(restored.len()))
            .collect();
        restored.extend(borrowed);
        restored.sort_unstable();
        ([restored[0], restored[1]], restored)
    }

    /// Emit both entries of the region, up to its entry block. Returns the offset
    /// of the one for the trampoline.
    pub(super) fn emit_linked_entry(&mut self) -> Result<usize, LowerError> {
        let linked = self
            .linked
            .as_ref()
            .filter(|linked| self.hybrid_state_regs && linked.region.longest_pass <= 0xfff);
        let Some(linked) = linked else {
            return Err(LowerError::UnsupportedOp {
                op: "AArch64 linked region without its requirements".into(),
            });
        };
        let region = linked.region.clone();
        let ([scratch, second], saved) = self.exit_registers();
        let borrowed: Vec<u8> = {
            let taken = linked.taken();
            let not_taken = saved.iter().filter(|register| !taken.contains(register));
            not_taken.copied().collect()
        };

        // The region does not start. It has not changed anything yet.
        let refuse = self.code.position();
        self.emit_store_state_value(
            Aarch64GuestRegs::EXIT_REASON_OFFSET,
            Aarch64GuestRegs::EXIT_REASON_BUDGET,
        )?;
        self.emit_store_state_value(Aarch64GuestRegs::PC_OFFSET, region.entry_pc)?;
        self.emit_guest_registers(&saved, true);
        self.emit_return_to_trampoline();

        // The limit does not cover a pass.
        let raise = self.code.position();
        let failures = self.emit_raise_limit([LINK, scratch, second], None)?;
        let raised = self.code.position();
        self.emit(0x1400_0000); // b <start>
        for failure in failures {
            self.patch_compare_branch_to_current(failure, scratch, true)?;
        }
        let distance = Self::branch_scaled_imm(self.code.position(), refuse, 26)?;
        self.emit(0x1400_0000 | distance); // b <refuse>

        let trampoline_entry = self.code.position();
        self.emit_push_scratch(LINK);
        let entry_offset = self.code.position();
        self.emit_guest_registers(&saved, false);
        self.emit_state_access(LINK, LIMIT, true);
        self.emit_state_access(scratch, RETIRED, true);
        self.emit_addsub_reg(LINK, LINK, scratch, true, false, OpWidth::W64)?;
        let pass = region.longest_pass as i64;
        self.emit_addsub_imm(LINK, LINK, pass, true, false, OpWidth::W64)?;
        let distance = raise as i32 - self.code.position() as i32;
        self.emit_test_branch(LINK, 63, true, distance)?;
        self.patch_branch_to_current(raised)?;
        if region.needs_aligned_sp {
            self.emit_state_access(LINK, A64_GUEST_SP_OFFSET, true);
            self.emit_logic_imm_mask(LINK, LINK, 0b00, 0xf, OpWidth::W64)?;
            self.emit_compare_branch_to_offset(LINK, true, refuse)?;
        }
        if let Some(field) = region.branch_type_field {
            self.emit_state_access(LINK, A64_GUEST_CTX_OFFSET, true);
            self.emit_cpu_field_access(ZERO, LINK, field, false)?;
        }
        self.emit_guest_registers(&borrowed, true);
        self.emit_virtual_frame_prologue()?;
        self.emit_homes(true);

        if let Some(linked) = &mut self.linked {
            linked.entry_offset = entry_offset;
        }
        Ok(trampoline_entry)
    }

    /// Store `value` in the register file slot at `offset` through host `X30`.
    fn emit_store_state_value(&mut self, offset: i32, value: u64) -> Result<(), LowerError> {
        self.emit_mov_imm(LINK, value as i64, OpWidth::W64)?;
        self.emit_state_access(LINK, offset as u32, false);
        Ok(())
    }

    /// `ldr x30, [sp], #16; ret`
    fn emit_return_to_trampoline(&mut self) {
        self.emit_pop_scratch(LINK);
        self.emit(0xd65f_03c0);
    }

    /// Note that the next operations are those of `block`.
    pub(super) fn begin_linked_block(&mut self, block: BlockId) {
        if let Some(linked) = &mut self.linked {
            let branch_type = linked.region.branch_types.get(&block);
            linked.branch_type = branch_type.copied().unwrap_or(0);
            linked.returns = linked.region.returning_exits.contains(&block);
            linked.kept = KeptValues::default();
            linked.current.clear();
            linked.probes.begin_block(Some(block));
            linked.pages.begin_block(Some(block));
        }
    }

    /// Note that the next operations belong to no block.
    pub(super) fn end_linked_blocks(&mut self) {
        if let Some(linked) = &mut self.linked {
            linked.kept = KeptValues::default();
            linked.probes.begin_block(None);
            linked.pages.begin_block(None);
        }
    }

    fn emit_exit_branch(&mut self, routine: ExitRoutine) {
        let offset = self.code.position();
        self.emit(0x1400_0000); // b <routine>
        if let Some(linked) = &mut self.linked {
            linked.exits.push((offset, routine));
        }
    }

    /// Leave the region at `resume_pc`, for the reason `EXIT_REASON_*` if it is
    /// one that ends native execution. Returns `false` in an ordinary region.
    pub(super) fn emit_linked_exit(
        &mut self,
        resume_pc: u64,
        reason: u64,
    ) -> Result<bool, LowerError> {
        let Some(linked) = &self.linked else {
            return Ok(false);
        };
        let returns = linked.returns;
        let ends = matches!(
            reason,
            Aarch64GuestRegs::EXIT_REASON_BUDGET
                | Aarch64GuestRegs::EXIT_REASON_FAULT
                | Aarch64GuestRegs::EXIT_REASON_FALLBACK_BAIL
        );
        if ends {
            self.emit_store_state_value(Aarch64GuestRegs::EXIT_REASON_OFFSET, reason)?;
        }
        self.emit_mov_imm(LINK, resume_pc as i64, OpWidth::W64)?;
        self.emit_exit_branch(if ends || returns {
            ExitRoutine::Return
        } else {
            ExitRoutine::Link(0)
        });
        Ok(true)
    }

    /// Leave the region at the guest address in `target`. Returns `false` in an
    /// ordinary region.
    pub(super) fn emit_linked_dynamic_exit(&mut self, target: VReg) -> Result<bool, LowerError> {
        let Some(linked) = &self.linked else {
            return Ok(false);
        };
        let branch_type = linked.branch_type;
        match (target, self.resolve_hybrid_backing(target)) {
            (_, Some(backing)) => self.emit_load_backing(LINK, backing, 0)?,
            (VReg::Imm(address), None) => self.emit_mov_imm(LINK, address, OpWidth::W64)?,
            (other, None) => {
                let register = Self::gpr_arm_or_x86(other)?;
                self.emit_mov_reg(LINK, register, OpWidth::W64)?;
            }
        }
        self.emit_exit_branch(ExitRoutine::Link(branch_type));
        Ok(true)
    }

    /// Return to the runtime after a callback that ended the region and stored
    /// the PC and the instruction count, with the registers reloaded.
    pub(super) fn emit_leave_after_callback(&mut self) -> Result<(), LowerError> {
        if self.linked.is_some() {
            self.emit_exit_branch(ExitRoutine::Leave);
            return Ok(());
        }
        self.emit_virtual_frame_epilogue()?;
        self.emit(0xd65f_03c0); // ret
        Ok(())
    }

    /// Add `count` instructions to the retirement count. Returns `false` in an
    /// ordinary region.
    pub(super) fn emit_linked_retirement(&mut self, count: u64) -> Result<bool, LowerError> {
        if self.linked.is_none() {
            return Ok(false);
        }
        if count > 0xfff {
            return Err(LowerError::UnsupportedOp {
                op: format!("AArch64 linked block of {count} instructions"),
            });
        }
        if count == 0 {
            return Ok(true);
        }
        let amount = count as i64;
        if let Some(home) = self.slot_home(RETIRED) {
            self.emit_addsub_imm(home, home, amount, false, false, OpWidth::W64)?;
            return Ok(true);
        }
        let scratches = self.take_scratches(&[], 1, true)?;
        let total = scratches.registers[0];
        self.emit_state_access(total, RETIRED, true);
        self.emit_addsub_imm(total, total, amount, false, false, OpWidth::W64)?;
        self.emit_state_access(total, RETIRED, false);
        self.release_scratches(&scratches);
        Ok(true)
    }

    /// Record the type of the branch that the current block completes, for an
    /// instruction at the target that does not complete.
    pub(super) fn emit_typed_link(&mut self) -> Result<(), LowerError> {
        const TYPED_LINK: u32 = Aarch64GuestRegs::TYPED_LINK_OFFSET as u32;
        let branch_type = self.linked.as_ref().map_or(0, |linked| linked.branch_type);
        if branch_type == 0 {
            return Ok(());
        }
        let scratches = self.take_scratches(&[], 1, true)?;
        let link = scratches.registers[0];
        let retired = self.emit_slot_value(RETIRED, link);
        self.emit_bitfield(link, retired, 0b10, 62, 61, OpWidth::W64)?; // lsl #2
        self.emit_addsub_imm(link, link, branch_type.into(), false, false, OpWidth::W64)?;
        self.emit_state_access(link, TYPED_LINK, false);
        self.release_scratches(&scratches);
        Ok(())
    }

    /// The most instructions between a loop edge and the next one or an exit, if
    /// this is a linked region.
    pub(super) fn longest_pass(&self) -> Option<u64> {
        self.linked
            .as_ref()
            .map(|linked| linked.region.longest_pass)
    }

    /// Whether the parts of the loop edges out of line can be further away than a
    /// branch on a bit reaches.
    pub(super) fn has_distant_leaves(&self) -> bool {
        self.linked.as_ref().is_some_and(|linked| linked.is_distant)
    }

    /// Whether to lower the region again because of `error`: a branch does not
    /// reach the parts of the loop edges out of line.
    pub(super) fn try_distant_leaves(&mut self, error: &LowerError) -> bool {
        let is_range = matches!(error, LowerError::RelocationOutOfRange { .. });
        match &mut self.linked {
            Some(linked) if is_range && !linked.is_distant => {
                linked.is_distant = true;
                true
            }
            _ => false,
        }
    }

    /// Queue the part of a loop edge that leaves the region.
    pub(super) fn defer_loop_leave(&mut self, leave: LoopLeave) {
        if let Some(linked) = &mut self.linked {
            linked.loop_leaves.push(leave);
        }
    }

    pub(super) fn take_loop_leaves(&mut self) -> Vec<LoopLeave> {
        self.linked
            .as_mut()
            .map_or_else(Vec::new, |linked| std::mem::take(&mut linked.loop_leaves))
    }

    /// Branch on the value in `condition`, which operands cannot name.
    pub(super) fn lower_linked_cond_branch(
        &mut self,
        source: BlockId,
        condition: A64OperandBacking,
        true_target: BlockId,
        false_target: BlockId,
    ) -> Result<(), LowerError> {
        // No other value is in X30 at the end of a block.
        let register = match condition {
            A64OperandBacking::Phys(register) => register,
            _ => {
                self.emit_load_backing(LINK, condition, 0)?;
                LINK
            }
        };
        if self.branches_around(source, true_target, false_target) {
            self.emit_compare_branch_placeholder(register, false, false_target);
            return self.lower_branch_edge(source, true_target);
        }
        if !self.native_exit_edges.contains_key(&(source, true_target)) {
            self.emit_compare_branch_placeholder(register, true, true_target);
            return self.lower_branch_edge(source, false_target);
        }
        let taken = self.code.position();
        self.emit(0xb500_0000 | u32::from(register)); // cbnz register, <taken>
        self.lower_branch_edge(source, false_target)?;
        self.patch_compare_branch_to_current(taken, register, true)?;
        self.lower_branch_edge(source, true_target)
    }

    /// The register that holds the value of the slot at `slot`: its home, or
    /// `scratch`.
    pub(super) fn emit_slot_value(&mut self, slot: u32, scratch: u8) -> u8 {
        if let Some(home) = self.slot_home(slot) {
            return home;
        }
        self.emit_state_access(scratch, slot, true);
        scratch
    }

    /// Emit the exit routines that the region uses.
    pub(super) fn emit_exit_routines(&mut self) -> Result<(), LowerError> {
        self.emit_page_leaves()?;
        self.emit_loop_leaves()?;
        let exits = match &mut self.linked {
            Some(linked) => std::mem::take(&mut linked.exits),
            None => return Ok(()),
        };
        let routines = (0..4)
            .map(ExitRoutine::Link)
            .chain([ExitRoutine::Return, ExitRoutine::Leave]);
        for routine in routines {
            let mut sites = exits
                .iter()
                .filter(|(_, wanted)| *wanted == routine)
                .peekable();
            if sites.peek().is_none() {
                continue;
            }
            let start = self.code.position();
            for &(site, _) in sites {
                let imm26 = Self::branch_scaled_imm(site, start, 26)?;
                self.code.patch_i32(site, (0x1400_0000 | imm26) as i32);
            }
            self.emit_exit_routine(routine)?;
        }
        Ok(())
    }

    fn emit_exit_routine(&mut self, routine: ExitRoutine) -> Result<(), LowerError> {
        const PC: u32 = Aarch64GuestRegs::PC_OFFSET as u32;
        let taken = self
            .linked
            .as_ref()
            .map_or_else(Vec::new, LinkedState::taken);
        if routine != ExitRoutine::Leave {
            self.emit_homes(false);
        }
        let mut restored = taken.clone();
        if let ExitRoutine::Link(branch_type) = routine {
            let ([entry, value], saved) = self.exit_registers();
            let borrowed: Vec<u8> = saved
                .iter()
                .copied()
                .filter(|register| !taken.contains(register))
                .collect();
            restored = saved;
            self.emit_guest_registers(&borrowed, false);

            // The address of the entry `A64JumpTables::slot`.
            let tables = Aarch64GuestRegs::JUMP_TABLE_PTR_OFFSET as u32;
            self.emit_state_access(entry, tables, true);
            if branch_type != 0 {
                const { assert!(A64_JUMP_TABLE_BYTES % 4096 == 0) };
                let pages = u32::from(branch_type) * (A64_JUMP_TABLE_BYTES / 4096) as u32;
                // add entry, entry, #pages, lsl #12
                self.emit(0x9140_0000 | pages << 10 | u32::from(entry) << 5 | u32::from(entry));
            }
            let last_bit = 2 + A64_JUMP_TABLE_BITS - 1;
            self.emit_bitfield(value, LINK, 0b10, 2, last_bit, OpWidth::W64)?;
            let shift = A64_JUMP_ENTRY_BYTES.trailing_zeros();
            self.emit_addsub_shifted(entry, entry, value, false, false, 0, shift, OpWidth::W64)?;
            // ldp value, entry, [entry]
            let [rt, rt2] = [u32::from(value), u32::from(entry)];
            self.emit(0xa940_0000 | rt2 << 10 | rt2 << 5 | rt);
            self.emit_logic_reg_n(value, value, LINK, 0b10, false, OpWidth::W64)?; // eor
            let missing = self.code.position();
            self.emit(0xb500_0000 | rt); // cbnz value, <missing>
            if branch_type != 0 {
                // The region at the target clears PSTATE.BTYPE before it executes
                // an instruction.
                let retired = Aarch64GuestRegs::RETIRED_COUNT_OFFSET as u32;
                self.emit_state_access(value, retired, true);
                self.emit_bitfield(value, value, 0b10, 62, 61, OpWidth::W64)?; // lsl #2
                let branch_type = i64::from(branch_type);
                self.emit_addsub_imm(value, value, branch_type, false, false, OpWidth::W64)?;
                let link = Aarch64GuestRegs::TYPED_LINK_OFFSET as u32;
                self.emit_state_access(value, link, false);
            }
            self.emit_mov_reg(LINK, entry, OpWidth::W64)?;
            self.emit_guest_registers(&restored, true);
            self.emit_virtual_frame_epilogue()?;
            self.emit(0xd61f_0000 | u32::from(LINK) << 5); // br x30
            self.patch_compare_branch_to_current(missing, value, true)?;
        }
        if routine != ExitRoutine::Leave {
            self.emit_state_access(LINK, PC, false);
        }
        self.emit_guest_registers(&restored, true);
        self.emit_virtual_frame_epilogue()?;
        self.emit_return_to_trampoline();
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn x(number: u8) -> VReg {
        VReg::Arch(ArchReg::Arm(ArmReg::X(number)))
    }

    /// The uses of a function that names every register, `Xn` with the weight
    /// `100 + n`, and loads through X30 in a loop.
    fn crowded_function(accesses: u64) -> Uses {
        let mut uses = Uses::default();
        for number in 0..=30 {
            uses.register(x(number), 100 + u64::from(number), true);
        }
        uses.accesses = accesses;
        uses
    }

    #[test]
    fn registers_that_are_named_least_stay_in_the_file() {
        // Two scratch registers save 200 instructions each, the homes of X30, X28 and
        // X18 save 130, 128 and 118, and that of SP none.
        let uses = crowded_function(100);
        assert_eq!(uses.registers_in_file(0), 0b1_1111);
        // Temporary values add two wishes, which gain more than the names of X5 and X6.
        let mut uses = crowded_function(100);
        uses.temporaries = 400;
        assert_eq!(uses.registers_in_file(2), 0b111_1111);
    }

    #[test]
    fn a_register_stays_in_the_host_unless_another_use_gains_more() {
        // X30, X28 and X18 are used more often than X0 to X2, but the transfers cost
        // `HOME_COST`, so only a difference above it counts.
        let mut uses = crowded_function(0);
        assert_eq!(uses.registers_in_file(0), 0b111);
        // Now X19 and X20 are named least, 119 and 120 times. The home of X18 does not
        // gain more than the 121 names of X21.
        for number in 0..=17 {
            uses.register(x(number), 30, false);
        }
        assert_eq!(uses.registers_in_file(0), 0b11 << 19);
    }

    #[test]
    fn free_registers_are_taken_before_named_ones() {
        // X0 to X4 are free, and there are five wishes.
        let mut uses = Uses::default();
        for number in 5..=30 {
            uses.register(x(number), 100 + u64::from(number), true);
        }
        uses.accesses = 100;
        assert_eq!(uses.registers_in_file(0), 0);
        uses.temporaries = 1_000;
        assert_eq!(uses.registers_in_file(1), 0b10_0000);
    }
}
