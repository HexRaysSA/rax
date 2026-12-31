//! Host registers that hold guest registers and temporaries.
//!
//! The busiest guest registers of a function stay in host registers from its
//! entry to its exits. [`Aarch64GuestRegs`] keeps a slot for each of them, which
//! is current only after a spill. Temporaries that live inside one block use the
//! registers that remain, and a stack slot when none is free.
//!
//! | Registers | Use |
//! |---|---|
//! | `RAX`, `RCX`, `RDX`, `RSI`, `R8`, `XMM0`–`XMM5` | scratch of one operation |
//! | `RDI` | guest state |
//! | `RBX`, `R12`–`R15`, `R9`–`R11` | guest X registers and SP, words of the guest state, temporaries |
//! | `XMM8`–`XMM15` | guest V registers, temporaries |
//! | `XMM6`, `XMM7` | temporaries |
//!
//! Callbacks preserve only `RBX` and `R12`–`R15`. The code around a call spills
//! the other registers to the guest state and to stack slots, and loads them
//! again afterwards.

use crate::abi::aarch64::Aarch64GuestRegs;
use crate::abi::aarch64::pauth_results::A64PauthLookup;
use crate::ir::SmirFunction;
use crate::ir::ops::{ArmRuntimeOp, OpKind};
use crate::ir::types::{ArchReg, ArmReg, OpWidth, VReg, VirtualId};
use crate::lower::LowerError;
use crate::lower::regalloc::PhysReg;

use super::asm::Mem;
use super::page_loops::{MAX_PINS, pin_slot};
use super::region::{Class, Temporary};
use super::stubs::Stub;
use super::tlb::TlbTable;
use super::{A64_SP_OFFSET, A64_V_OFFSET, A64_X0_OFFSET, Aarch64X86_64Lowerer, STATE};

const CALLEE_SAVED: [PhysReg; 5] = [
    PhysReg::Rbx,
    PhysReg::R12,
    PhysReg::R13,
    PhysReg::R14,
    PhysReg::R15,
];
const CALLER_SAVED: [PhysReg; 3] = [PhysReg::R9, PhysReg::R10, PhysReg::R11];
const VECTORS: [PhysReg; 8] = [
    PhysReg::Xmm(8),
    PhysReg::Xmm(9),
    PhysReg::Xmm(10),
    PhysReg::Xmm(11),
    PhysReg::Xmm(12),
    PhysReg::Xmm(13),
    PhysReg::Xmm(14),
    PhysReg::Xmm(15),
];
const VECTOR_TEMPORARIES: [PhysReg; 2] = [PhysReg::Xmm(6), PhysReg::Xmm(7)];
/// General registers left to temporaries when guest registers could use all.
const RESERVED_FOR_TEMPORARIES: usize = 2;

/// Slot number of SP among the general guest registers.
const SP_SLOT: usize = 31;
/// Slot number of the first [`StateWord`], after those of guest registers.
const FIRST_WORD_SLOT: usize = 32;

/// A word of the guest state that is no guest register. The code of a linked
/// region uses it so often that it deserves a host register.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum StateWord {
    /// The slot is old while a register has the count.
    RetiredCount,
    /// The pointers to the tables for ordinary accesses.
    ReadTable,
    WriteTable,
    /// A translation for the fast copy of a loop, which its guard sets.
    Pin(u8),
}

impl StateWord {
    const ALL: [Self; 3 + MAX_PINS] = [
        Self::RetiredCount,
        Self::ReadTable,
        Self::WriteTable,
        Self::Pin(0),
        Self::Pin(1),
        Self::Pin(2),
        Self::Pin(3),
        Self::Pin(4),
    ];

    /// Position in [`Self::ALL`].
    const fn index(self) -> usize {
        match self {
            Self::RetiredCount => 0,
            Self::ReadTable => 1,
            Self::WriteTable => 2,
            Self::Pin(pin) => 3 + pin as usize,
        }
    }

    const fn offset(self) -> i32 {
        match self {
            Self::RetiredCount => Aarch64GuestRegs::RETIRED_COUNT_OFFSET,
            Self::ReadTable => TlbTable::Read.pointer(),
            Self::WriteTable => TlbTable::Write.pointer(),
            Self::Pin(pin) => pin_slot(pin as usize),
        }
    }
}

/// Number of the general guest register `reg`: 0 to 30 for X0 to X30, 31 for SP.
fn general_slot(reg: ArmReg) -> Option<usize> {
    match reg {
        ArmReg::X(n) if n < 31 => Some(usize::from(n)),
        ArmReg::Sp => Some(SP_SLOT),
        _ => None,
    }
}

/// A guest register or a [`StateWord`] that a host register holds for the whole
/// function.
#[derive(Clone, Copy, Debug)]
struct Pinned {
    /// Offset of the register's slot in the guest state.
    offset: i32,
    host: PhysReg,
    /// Whether any operation writes the register, so that the slot can be old.
    written: bool,
}

/// A temporary in a host register.
#[derive(Clone, Copy, Debug)]
pub(super) struct LiveTemporary {
    pub(super) id: VirtualId,
    host: PhysReg,
    /// `None` for a value that only the current operation uses.
    range: Option<Temporary>,
}

/// Register assignment of one function.
#[derive(Default)]
pub(super) struct Homes {
    general: Vec<Pinned>,
    vectors: Vec<Pinned>,
    general_of: [Option<PhysReg>; 32],
    vector_of: [Option<PhysReg>; 32],
    /// In the order of [`StateWord::ALL`].
    words: [Option<PhysReg>; StateWord::ALL.len()],
    /// Callee-saved registers in use and the frame slots with their old values.
    saved: Vec<(PhysReg, i32)>,
    temporaries: Vec<LiveTemporary>,
    free_general: Vec<PhysReg>,
    free_vectors: Vec<PhysReg>,
}

impl Homes {
    /// The register with `word` between the entry and the exits.
    pub(super) fn word(&self, word: StateWord) -> Option<PhysReg> {
        self.words[word.index()]
    }

    /// Temporaries that have a register during the current operation.
    pub(super) fn temporaries(&self) -> Vec<LiveTemporary> {
        self.temporaries.clone()
    }

    pub(super) fn set_temporaries(&mut self, temporaries: Vec<LiveTemporary>) {
        self.temporaries = temporaries;
    }

    /// A general register that is free from now on. Callbacks may destroy it.
    pub(super) fn take_general(&mut self) -> Option<PhysReg> {
        self.free_general.pop()
    }

    /// Give back a register from [`Self::take_general`].
    pub(super) fn return_general(&mut self, host: PhysReg) {
        self.free_general.push(host);
    }

    /// Give a register of its class, if one is free, to a value that only the
    /// current operation uses.
    pub(super) fn lend(&mut self, id: VirtualId, class: Class) {
        let free = match class {
            Class::General => &mut self.free_general,
            Class::Vector => &mut self.free_vectors,
        };
        if let Some(host) = free.pop() {
            self.temporaries.push(LiveTemporary {
                id,
                host,
                range: None,
            });
        }
    }

    /// Take back the registers that [`Self::lend`] gave away.
    pub(super) fn reclaim(&mut self) {
        while let Some(index) = self.temporaries.iter().rposition(|t| t.range.is_none()) {
            let host = self.temporaries.remove(index).host;
            if host.is_xmm() {
                self.free_vectors.push(host);
            } else {
                self.free_general.push(host);
            }
        }
    }

    /// Temporaries that hold values from before operation `index`, or from an
    /// earlier step of it.
    pub(super) fn live_temporaries(&self, index: usize) -> Vec<LiveTemporary> {
        self.temporaries
            .iter()
            .copied()
            .filter(|temporary| temporary.range.is_none_or(|range| range.defined < index))
            .collect()
    }
}

/// Uses of one guest register.
#[derive(Clone, Copy, Debug, Default)]
struct Uses {
    accesses: u32,
    written: bool,
}

/// What an operation calls on its ordinary path.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Callback {
    None,
    /// A callback that gets its operands and returns its results.
    Operation,
    /// A callback that uses the registers in the guest state.
    GuestState,
}

/// Weights of the operations that call a callback on their ordinary path.
#[derive(Clone, Copy, Debug, Default)]
struct Calls {
    all: u32,
    guest_state: u32,
}

struct RegisterUses {
    general: [Uses; 32],
    vectors: [Uses; 32],
    calls: Calls,
    /// Largest number of general temporaries that live at the same time.
    temporaries: usize,
}

impl Aarch64X86_64Lowerer {
    /// Enable or disable keeping guest registers in host registers.
    pub fn set_hot_gpr_cache(&mut self, enable: bool) {
        self.hot_gpr_cache_enabled = enable;
    }

    /// The callback on the ordinary path of `kind`. `probe` compiles the
    /// operations for which only the generated code tells.
    fn callback(&self, kind: &OpKind, probe: &mut Self) -> Callback {
        let inline = match kind {
            // The CPU computes a result that native code does not find.
            OpKind::ArmRuntime(ArmRuntimeOp::Execute { raw, .. })
                if A64PauthLookup::of(*raw).is_some() =>
            {
                true
            }
            OpKind::ArmRuntime(ArmRuntimeOp::Sequence(sequence)) => {
                return if self.has_inline_sequence(sequence) {
                    Callback::None
                } else {
                    Callback::GuestState
                };
            }
            OpKind::ArmInstructionBegin { .. }
            | OpKind::ArmInstructionCommit { .. }
            | OpKind::ArmPauth(..)
            | OpKind::ArmRuntime(ArmRuntimeOp::Execute { .. }) => return Callback::GuestState,
            OpKind::ArmHostAccess(access) => {
                return if self.accesses_inline(access) {
                    Callback::None
                } else {
                    Callback::GuestState
                };
            }
            OpKind::ArmHost(operation) => {
                return if self.has_inline_instruction(operation.raw) {
                    Callback::None
                } else {
                    Callback::GuestState
                };
            }
            kind if kind.reads_memory() || kind.writes_memory() => self.fast_tlb_enabled,
            kind if Self::is_scalar_float(kind) || Self::is_vector(kind) => {
                probe.code.clear();
                probe.constants.clear();
                probe.cold_paths.clear();
                probe.hot_helper_calls = 0;
                let lowered = if Self::is_vector(kind) {
                    probe.lower_vector(0, kind)
                } else {
                    probe.lower_float(0, kind)
                };
                lowered.is_err() || probe.hot_helper_calls == 0
            }
            _ => true,
        };
        if inline {
            Callback::None
        } else {
            Callback::Operation
        }
    }

    fn weigh_calls(&mut self, func: &SmirFunction) -> Calls {
        let mut probe = Self::new();
        probe.host = self.host;
        probe.controls = self.controls;
        probe.region = std::mem::take(&mut self.region);
        let mut calls = Calls {
            all: probe.region.interpreted,
            guest_state: probe.region.interpreted,
        };
        for block in &func.blocks {
            let Some(weight) = probe.region.blocks.get(&block.id).map(|plan| plan.weight) else {
                continue;
            };
            probe.block = block.id;
            for op in &block.ops {
                let callback = self.callback(&op.kind, &mut probe);
                if callback != Callback::None {
                    calls.all = calls.all.saturating_add(weight);
                }
                if callback == Callback::GuestState {
                    calls.guest_state = calls.guest_state.saturating_add(weight);
                }
            }
        }
        self.region = probe.region;
        calls
    }

    fn count_uses(&mut self, func: &SmirFunction) -> RegisterUses {
        let mut uses = RegisterUses {
            general: [Uses::default(); 32],
            vectors: [Uses::default(); 32],
            calls: self.weigh_calls(func),
            temporaries: 0,
        };
        for block in &func.blocks {
            let Some(block_plan) = self.region.blocks.get(&block.id) else {
                continue;
            };
            let weight = block_plan.weight;
            let mut count = |vreg: VReg, write: bool| {
                let VReg::Arch(ArchReg::Arm(reg)) = vreg else {
                    return;
                };
                let entry = match reg {
                    ArmReg::V(n) if n < 32 => &mut uses.vectors[usize::from(n)],
                    _ => match general_slot(reg) {
                        Some(slot) => &mut uses.general[slot],
                        None => return,
                    },
                };
                entry.accesses = entry.accesses.saturating_add(weight);
                entry.written |= write;
            };
            let registers = &block_plan.registers;
            for (index, op) in block.ops.iter().enumerate() {
                // The runtime uses the slots, whichever registers it needs.
                if let OpKind::ArmRuntime(ArmRuntimeOp::Execute { raw, .. }) = op.kind
                    && A64PauthLookup::of(raw).is_none()
                {
                    continue;
                }
                registers.dests(index).iter().for_each(|r| count(*r, true));
                registers
                    .sources(index)
                    .iter()
                    .for_each(|r| count(*r, false));
            }
            registers.terminator.iter().for_each(|r| count(*r, false));

            // How many temporaries become live after each operation, and how many
            // it is the last to use.
            let mut starts = vec![0_usize; block.ops.len() + 1];
            let mut ends = starts.clone();
            let ranges = block_plan.temporaries.iter().filter(|(id, range)| {
                range.class == Class::General && !block_plan.fused.contains_key(id)
            });
            for (_, range) in ranges {
                starts[range.defined] += 1;
                ends[range.last_use] += 1;
            }
            let mut live = 0;
            for (starts, ends) in starts.into_iter().zip(ends) {
                uses.temporaries = uses.temporaries.max(live);
                live = live + starts - ends;
            }
        }
        uses
    }

    /// Uses of the [`StateWord`]s. Only a linked region has registers for them.
    fn count_word_uses(&self, func: &SmirFunction) -> [Uses; StateWord::ALL.len()] {
        let mut uses = [Uses::default(); StateWord::ALL.len()];
        if self.linked.is_none() {
            return uses;
        }
        uses[StateWord::RetiredCount.index()] = Uses {
            accesses: self.retirement_accesses(func),
            written: true,
        };
        if !self.fast_tlb_enabled {
            return uses;
        }
        for block in &func.blocks {
            let Some(plan) = self.region.blocks.get(&block.id) else {
                continue;
            };
            for (index, op) in block.ops.iter().enumerate() {
                if let Some(pin) = self.operation_pin(block.id, index) {
                    // The guard changes the slot together with the register.
                    let accesses = &mut uses[StateWord::Pin(pin as u8).index()].accesses;
                    *accesses = accesses.saturating_add(plan.weight);
                    continue;
                }
                // The first access of a run looks up the address for all.
                if plan.runs.follows(index) {
                    continue;
                }
                for (word, table) in [
                    (StateWord::ReadTable, TlbTable::Read),
                    (StateWord::WriteTable, TlbTable::Write),
                ] {
                    if table.used_by(&op.kind) {
                        let lookups = &mut uses[word.index()].accesses;
                        *lookups = lookups.saturating_add(plan.weight);
                    }
                }
            }
        }
        uses
    }

    /// Assign host registers to the guest registers and the [`StateWord`]s for
    /// which that saves more memory accesses than it adds at the entry, the exits
    /// and helper calls.
    pub(super) fn assign_homes(&mut self, func: &SmirFunction) {
        self.homes = Homes::default();
        if self.omit_frame {
            return;
        }
        // The first slots of the frame, so that all linked regions have them at
        // the same places.
        if self.linked.is_some() {
            CALLEE_SAVED
                .into_iter()
                .for_each(|host| self.reserve_save_slot(host));
        }
        if !self.hot_gpr_cache_enabled {
            return;
        }
        let uses = self.count_uses(func);
        let calls_everywhere = self.calls_between_blocks();
        // Loads and stores that a register costs: one load at the entry, one
        // store at the exit if it changes, and as much again for each hot call
        // that does not preserve the register or uses the guest state.
        let transfers = |written: bool, calls: u32| {
            (1 + u32::from(written)).saturating_mul(calls.saturating_add(1))
        };
        // The entry of a linked region saves every callee-saved register anyway.
        let saving = if self.linked.is_some() { 0 } else { 2 };
        let caller_saved_cost = |written: bool| transfers(written, uses.calls.all);
        let callee_saved_cost =
            |written: bool| transfers(written, uses.calls.guest_state).saturating_add(saving);

        let mut callee_saved: Vec<PhysReg> = CALLEE_SAVED.into_iter().rev().collect();
        let mut caller_saved: Vec<PhysReg> = if calls_everywhere {
            Vec::new()
        } else {
            CALLER_SAVED.into_iter().rev().collect()
        };
        let words = self.count_word_uses(func);
        let mut ranked: Vec<(usize, Uses)> =
            uses.general.into_iter().chain(words).enumerate().collect();
        ranked.sort_by_key(|(slot, uses)| (std::cmp::Reverse(uses.accesses), *slot));
        let reserved = uses.temporaries.min(RESERVED_FOR_TEMPORARIES);
        let available = callee_saved.len() + caller_saved.len() - reserved;
        for (slot, uses) in ranked.into_iter().take(available) {
            let costs = [
                caller_saved_cost(uses.written),
                callee_saved_cost(uses.written),
            ];
            let takes_caller_saved =
                callee_saved.is_empty() || !caller_saved.is_empty() && costs[0] < costs[1];
            let (pool, cost) = if takes_caller_saved {
                (&mut caller_saved, costs[0])
            } else {
                (&mut callee_saved, costs[1])
            };
            if uses.accesses <= cost {
                continue;
            }
            let Some(host) = pool.pop() else { break };
            let offset = if let Some(index) = slot.checked_sub(FIRST_WORD_SLOT) {
                self.homes.words[index] = Some(host);
                StateWord::ALL[index].offset()
            } else {
                self.homes.general_of[slot] = Some(host);
                if slot == SP_SLOT {
                    A64_SP_OFFSET
                } else {
                    A64_X0_OFFSET + slot as i32 * 8
                }
            };
            self.homes.general.push(Pinned {
                offset,
                host,
                written: uses.written,
            });
            if CALLEE_SAVED.contains(&host) {
                self.reserve_save_slot(host);
            }
        }
        // Temporaries take registers whose old values need no saving.
        self.homes.free_general = caller_saved;
        while self.homes.free_general.len() < reserved {
            let Some(host) = callee_saved.pop() else {
                break;
            };
            self.reserve_save_slot(host);
            self.homes.free_general.push(host);
        }
        if !calls_everywhere {
            self.assign_vector_homes(&uses, caller_saved_cost);
        }
        // Temporaries take the registers with the shorter encodings first.
        self.homes.free_vectors = VECTORS
            .into_iter()
            .filter(|host| self.homes.vectors.iter().all(|pinned| pinned.host != *host))
            .rev()
            .chain(VECTOR_TEMPORARIES)
            .collect();
    }

    /// Let the entry save the callee-saved register `host`.
    fn reserve_save_slot(&mut self, host: PhysReg) {
        if self.homes.saved.iter().all(|&(saved, _)| saved != host) {
            let slot = self.frame_slot(8);
            self.homes.saved.push((host, slot));
        }
    }

    fn assign_vector_homes(&mut self, uses: &RegisterUses, cost: impl Fn(bool) -> u32) {
        let mut ranked: Vec<(usize, Uses)> = uses.vectors.iter().copied().enumerate().collect();
        ranked.sort_by_key(|(index, uses)| (std::cmp::Reverse(uses.accesses), *index));
        let worthwhile = ranked
            .into_iter()
            .filter(|(_, uses)| uses.accesses > cost(uses.written));
        for ((index, uses), host) in worthwhile.zip(VECTORS) {
            self.homes.vectors.push(Pinned {
                offset: A64_V_OFFSET + index as i32 * 16,
                host,
                written: uses.written,
            });
            self.homes.vector_of[index] = Some(host);
        }
    }

    /// The host register that holds `vreg`, if any. General guest registers and
    /// temporaries have general registers, V registers vector registers.
    pub(super) fn home(&self, vreg: VReg) -> Option<PhysReg> {
        match self.renamed(vreg) {
            VReg::Virtual(id) => self
                .homes
                .temporaries
                .iter()
                .rev()
                .find(|temporary| temporary.id == id)
                .map(|temporary| temporary.host),
            VReg::Arch(ArchReg::Arm(ArmReg::V(n))) if n < 32 => {
                self.homes.vector_of[usize::from(n)]
            }
            VReg::Arch(ArchReg::Arm(reg)) => {
                general_slot(reg).and_then(|slot| self.homes.general_of[slot])
            }
            _ => None,
        }
    }

    /// Give the temporaries that operation `index` defines a register. It may be
    /// one of a source that the operation reads last, so a lowering reads all
    /// sources before it writes a result.
    pub(super) fn assign_temporaries(&mut self, defined: &[(VirtualId, Temporary)], index: usize) {
        let expiring: Vec<PhysReg> = self
            .homes
            .temporaries
            .iter()
            .filter(|temporary| temporary.range.is_some_and(|range| range.last_use == index))
            .map(|temporary| temporary.host)
            .collect();
        let mut reused = Vec::new();
        for &(id, range) in defined {
            let free = match range.class {
                Class::General => &mut self.homes.free_general,
                Class::Vector => &mut self.homes.free_vectors,
            };
            let host = free.pop().or_else(|| {
                expiring.iter().copied().find(|host| {
                    host.is_xmm() == (range.class == Class::Vector) && !reused.contains(host)
                })
            });
            if let Some(host) = host {
                reused.push(host);
                self.homes.temporaries.push(LiveTemporary {
                    id,
                    host,
                    range: Some(range),
                });
            }
        }
    }

    /// Release the registers of temporaries that operation `index` read last.
    pub(super) fn release_temporaries(&mut self, index: usize) {
        let homes = &mut self.homes;
        let mut released = Vec::new();
        homes.temporaries.retain(|temporary| {
            let live = temporary.range.is_none_or(|range| range.last_use > index);
            if !live {
                released.push(temporary.host);
            }
            live
        });
        for host in released {
            let reused = homes.temporaries.iter().any(|live| live.host == host);
            let free = if host.is_xmm() {
                &mut homes.free_vectors
            } else {
                &mut homes.free_general
            };
            if !reused && !free.contains(&host) {
                free.push(host);
            }
        }
    }

    fn general_mem(offset: i32) -> Mem {
        Mem::at(STATE, offset)
    }

    /// Store the changed guest registers to their slots. With `all`, include
    /// those in registers that a callback preserves.
    pub(super) fn emit_store_guest_registers(&mut self, all: bool) {
        for pinned in self.homes.general.clone() {
            if pinned.written && (all || CALLER_SAVED.contains(&pinned.host)) {
                self.asm()
                    .emit_mov_mr(STATE, pinned.offset, pinned.host, OpWidth::W64);
            }
        }
        for pinned in self.homes.vectors.clone() {
            if pinned.written {
                self.store_vector128(Self::general_mem(pinned.offset), pinned.host);
            }
        }
    }

    /// Load the guest registers from their slots. With `all`, include those in
    /// registers that a callback preserves.
    pub(super) fn emit_load_guest_registers(&mut self, all: bool) {
        for pinned in self.homes.general.clone() {
            if all || CALLER_SAVED.contains(&pinned.host) {
                self.asm()
                    .emit_mov_rm(pinned.host, STATE, pinned.offset, OpWidth::W64);
            }
        }
        for pinned in self.homes.vectors.clone() {
            self.load_vector128(pinned.host, Self::general_mem(pinned.offset));
        }
    }

    pub(super) fn emit_save_host_registers(&mut self) {
        for (host, slot) in self.homes.saved.clone() {
            self.asm()
                .emit_mov_mr(PhysReg::Rbp, slot, host, OpWidth::W64);
        }
    }

    pub(super) fn emit_restore_host_registers(&mut self) {
        for (host, slot) in self.homes.saved.clone() {
            self.asm()
                .emit_mov_rm(host, PhysReg::Rbp, slot, OpWidth::W64);
        }
    }

    /// Whether the code around a callback has anything to store and load in
    /// guest registers or in the floating-point environment.
    pub(super) fn spills_for_calls(&self) -> bool {
        self.uses_host_fp
            || !self.homes.vectors.is_empty()
            || self
                .homes
                .general
                .iter()
                .any(|pinned| CALLER_SAVED.contains(&pinned.host))
    }

    /// Store everything a callback may destroy. Every scratch register keeps its
    /// value, but the registers of guest registers and temporaries do not.
    pub(super) fn emit_spill(&mut self, temporaries: &[LiveTemporary]) -> Result<(), LowerError> {
        self.emit_spill_temporaries(temporaries)?;
        if self.spills_for_calls() {
            self.emit_stub_call(Stub::Spill);
        }
        Ok(())
    }

    pub(super) fn emit_spill_temporaries(
        &mut self,
        temporaries: &[LiveTemporary],
    ) -> Result<(), LowerError> {
        for temporary in temporaries {
            let slot = self.virtual_slot(temporary.id)?;
            let mem = Mem::at(PhysReg::Rbp, slot);
            if temporary.host.is_xmm() {
                self.store_vector128(mem, temporary.host);
            } else {
                self.asm()
                    .emit_mov_mr(mem.base, slot, temporary.host, OpWidth::W64);
            }
        }
        Ok(())
    }

    /// Undo [`Self::emit_spill`] after the callback. Every scratch register
    /// keeps its value. A linked region also looks for a request, even if it has
    /// no register to load.
    pub(super) fn emit_reload(&mut self, temporaries: &[LiveTemporary]) -> Result<(), LowerError> {
        if self.spills_for_calls() || self.linked.is_some() {
            self.emit_stub_call(Stub::Reload);
        }
        self.emit_forget_translations();
        self.emit_reload_temporaries(temporaries)
    }

    pub(super) fn emit_reload_temporaries(
        &mut self,
        temporaries: &[LiveTemporary],
    ) -> Result<(), LowerError> {
        for temporary in temporaries {
            let slot = self.virtual_slot(temporary.id)?;
            let mem = Mem::at(PhysReg::Rbp, slot);
            if temporary.host.is_xmm() {
                self.load_vector128(temporary.host, mem);
            } else {
                self.asm()
                    .emit_mov_rm(temporary.host, mem.base, slot, OpWidth::W64);
            }
        }
        Ok(())
    }
}
