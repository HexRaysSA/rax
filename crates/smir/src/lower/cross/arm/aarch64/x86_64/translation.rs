//! Host addresses of ordinary loads and stores, which a run of accesses shares.
//!
//! The first access of a run looks up all bytes that the run touches and keeps
//! the host address of the lowest one. The accesses behind it only compare this
//! address with 0, which stands for a missing translation: the range crosses a
//! page, the page has no entry, or a callback has run since the lookup. Such an
//! access looks up its own address out of line. If that misses as well, it looks
//! for two pages, see [`page_crossings`](super::page_crossings), and then calls its
//! callback.

use crate::ir::SmirFunction;
use crate::ir::ops::{ArmRuntimeOp, OpKind};
use crate::ir::types::{Address, ArchReg, ArmReg, DispSize, OpWidth, VReg};
use crate::lower::LowerError;
use crate::lower::regalloc::PhysReg;
use crate::lower::runs::{BlockRuns, Member, lowest_address};
use crate::lower::x86_64::X86Cond;

use super::asm::Mem;
use super::{ACC, ADDR, Aarch64X86_64Lowerer};

/// Where the host address of a run is.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Place {
    Register(PhysReg),
    /// Offset of a frame slot.
    Slot(i32),
}

/// A run whose first access has been emitted.
#[derive(Clone, Copy, Debug)]
pub(super) struct ActiveRun {
    run: usize,
    /// Position of its last access.
    last: usize,
    place: Place,
}

/// The guest address of an access for the code behind a miss.
#[derive(Clone, Debug)]
enum GuestAddress {
    Register(PhysReg),
    /// To be computed. The access is the first of a run if `starts` has a place.
    Of {
        address: Address,
        starts: Option<Place>,
    },
}

/// An access whose host address is known unless `miss` jumps.
pub(super) struct Translation {
    pub(super) mem: Mem,
    miss: Option<usize>,
    guest: GuestAddress,
    bytes: i64,
    writes: bool,
}

/// Number of the guest register that `address` starts from, with SP as 31. An
/// access with an index has none, because it reaches other pages more often.
fn base_number(address: &Address) -> Option<u8> {
    let base = match address {
        Address::Direct(base) | Address::BaseOffset { base, .. } => base,
        _ => return None,
    };
    match base {
        VReg::Arch(ArchReg::Arm(ArmReg::X(number))) if *number < 31 => Some(*number),
        VReg::Arch(ArchReg::Arm(ArmReg::Sp)) => Some(31),
        _ => None,
    }
}

impl Aarch64X86_64Lowerer {
    /// Whether no run has accesses on both sides of `kind`. Other operations
    /// write only registers that they name, and call no callback on their
    /// ordinary path that changes a translation.
    pub(super) fn ends_runs(&self, kind: &OpKind) -> bool {
        match kind {
            OpKind::Load { .. }
            | OpKind::LoadPair { .. }
            | OpKind::VLoad { .. }
            | OpKind::Store { .. }
            | OpKind::StorePair { .. }
            | OpKind::VStore { .. }
            | OpKind::ArmRuntime(ArmRuntimeOp::Load { .. })
            | OpKind::DivU { .. }
            | OpKind::DivS { .. } => false,
            OpKind::ArmHost(operation) => !self.has_inline_instruction(operation.raw),
            // Only the callbacks of the exclusive monitor drop translations.
            OpKind::ArmHostAccess(access) => access.is_exclusive(),
            _ => {
                kind.reads_memory()
                    || kind.writes_memory()
                    || kind.has_side_effects() && !kind.has_fp_status_side_effects()
            }
        }
    }

    /// Find the runs of every block that is lowered from its operations.
    pub(super) fn find_runs(&mut self, func: &SmirFunction) {
        if !self.fast_tlb_enabled || self.omit_frame || self.tagged_memory.is_some() {
            return;
        }
        for block in &func.blocks {
            if !self.region.blocks.contains_key(&block.id) {
                continue;
            }
            let runs = BlockRuns::new(block, |kind| self.ends_runs(kind));
            if let Some(plan) = self.region.blocks.get_mut(&block.id) {
                plan.runs = runs;
            }
        }
    }

    /// The place of the current operation in its run, if it accesses `bytes`
    /// bytes as part of one.
    fn run_member(&self, bytes: i64) -> Option<Member> {
        if self.emitting_cold_path {
            return None;
        }
        let member = self.block_plan()?.runs.member(self.operation)?;
        (i64::from(member.bytes) == bytes).then_some(member)
    }

    /// Find the host address of an access of `bytes` bytes. Uses `ADDR`, `ACC`
    /// and `RHS`. The operand is valid until `ACC` changes.
    pub(super) fn begin_access(
        &mut self,
        guest_pc: u64,
        address: &Address,
        bytes: i64,
        writes: bool,
    ) -> Result<Translation, LowerError> {
        if !self.emitting_cold_path
            && let Some(pin) = self.page_pin(self.block, self.operation, bytes)
        {
            let (register, disp) = self.pinned_address(address, guest_pc)?;
            return Ok(Translation {
                mem: Mem {
                    base: self.emit_page_pin(pin, ACC),
                    index: Some(register),
                    disp,
                },
                miss: None,
                guest: GuestAddress::Register(register),
                bytes,
                writes,
            });
        }
        let base = base_number(address);
        if let Some(member) = self.run_member(bytes) {
            let guest = |starts: Option<Place>| GuestAddress::Of {
                address: address.clone(),
                starts,
            };
            let active = self.active_runs.iter().find(|run| run.run == member.run);
            if let Some(&ActiveRun { place, .. }) = active {
                let (base, miss) = self.emit_held_address(place);
                return Ok(Translation {
                    mem: Mem::at(base, member.offset as i32),
                    miss: Some(miss),
                    guest: guest(None),
                    bytes,
                    writes,
                });
            }
            let run = self.block_plan().map(|plan| plan.runs.run(&member));
            if let Some(run) = run
                && run.last != member.position
                && let Some(lowest) = lowest_address(address, &member)
            {
                let lowest = self.guest_address(&lowest, guest_pc)?;
                let span = i64::from(run.span);
                let (mem, miss) =
                    self.emit_based_lookup(guest_pc, lowest, span, run.writes, base)?;
                let place = self.start_run(member.run, run.last);
                let host = match place {
                    Place::Register(host) => host,
                    Place::Slot(_) => ACC,
                };
                self.asm().emit_lea_sib(host, Some(mem.base), lowest, 1, 0);
                if let Place::Slot(slot) = place {
                    self.asm()
                        .emit_mov_mr(PhysReg::Rbp, slot, host, OpWidth::W64);
                }
                return Ok(Translation {
                    mem: Mem::at(host, member.offset as i32),
                    miss: Some(miss),
                    guest: guest(Some(place)),
                    bytes,
                    writes,
                });
            }
        }
        let register = self.guest_address(address, guest_pc)?;
        let (mem, miss) = self.emit_based_lookup(guest_pc, register, bytes, writes, base)?;
        Ok(Translation {
            mem,
            miss: Some(miss),
            guest: GuestAddress::Register(register),
            bytes,
            writes,
        })
    }

    /// A register and a distance from it that together are the guest address of an
    /// access. The register is `ADDR` or the home of a guest register. Uses `ACC`.
    fn pinned_address(
        &mut self,
        address: &Address,
        guest_pc: u64,
    ) -> Result<(PhysReg, i32), LowerError> {
        if let Address::BaseOffset { base, offset, .. } = *address
            && let Ok(offset) = i32::try_from(offset)
        {
            return Ok((self.read_gpr(base, ADDR)?, offset));
        }
        Ok((self.guest_address(address, guest_pc)?, 0))
    }

    /// Complete an access whose ordinary code ends here. `callback` makes the
    /// access at the guest address in a register. `inline` is the ordinary code
    /// for another operand.
    pub(super) fn finish_access(
        &mut self,
        guest_pc: u64,
        translation: Translation,
        inline: impl Fn(&mut Self, Mem) -> Result<(), LowerError> + Send + 'static,
        callback: impl FnOnce(&mut Self, PhysReg) -> Result<(), LowerError> + Send + 'static,
    ) {
        let Translation {
            miss,
            guest,
            bytes,
            writes,
            ..
        } = translation;
        let Some(miss) = miss else { return };
        match guest {
            GuestAddress::Register(register) => self.emit_cold_path(vec![miss], move |s| {
                s.emit_missed_access(register, bytes, writes, &inline, callback)
            }),
            GuestAddress::Of { address, starts } => self.emit_cold_path(vec![miss], move |s| {
                if let Some(place) = starts {
                    s.emit_forget(place);
                }
                let register = s.guest_address(&address, guest_pc)?;
                let (mem, miss) = s.emit_tlb_lookup(guest_pc, register, bytes, writes)?;
                inline(s, mem)?;
                s.emit_cold_path(vec![miss], move |s| {
                    s.emit_missed_access(register, bytes, writes, &inline, callback)
                });
                Ok(())
            }),
        }
    }

    /// Load the host address at `place`, and jump if there is none. Returns the
    /// register with the address and the jump.
    fn emit_held_address(&mut self, place: Place) -> (PhysReg, usize) {
        let base = match place {
            Place::Register(host) => host,
            Place::Slot(slot) => {
                self.asm()
                    .emit_mov_rm(ACC, PhysReg::Rbp, slot, OpWidth::W64);
                ACC
            }
        };
        self.asm().emit_test_rr(base, base, OpWidth::W64);
        (base, self.emit_jcc_placeholder(X86Cond::E))
    }

    /// Take a place for the host address of `run` until the operation `last`.
    fn start_run(&mut self, run: usize, last: usize) -> Place {
        let place = match self.homes.take_general() {
            Some(host) => Place::Register(host),
            None => Place::Slot(
                self.free_address_slots
                    .pop()
                    .unwrap_or_else(|| self.frame_slot(8)),
            ),
        };
        self.active_runs.push(ActiveRun { run, last, place });
        place
    }

    /// Release the places of the runs that end with operation `index` or before
    /// it.
    pub(super) fn release_runs(&mut self, index: usize) {
        if self.active_runs.is_empty() {
            return;
        }
        let (ended, active) = std::mem::take(&mut self.active_runs)
            .into_iter()
            .partition(|run: &ActiveRun| run.last <= index);
        self.active_runs = active;
        for run in ended {
            match run.place {
                Place::Register(host) => self.homes.return_general(host),
                Place::Slot(slot) => self.free_address_slots.push(slot),
            }
        }
    }

    /// Leave no host address, because a callback may have destroyed it or
    /// changed the translations. Keeps every scratch register and RFLAGS.
    pub(super) fn emit_forget_translations(&mut self) {
        for run in self.active_runs.clone() {
            self.emit_forget(run.place);
        }
    }

    fn emit_forget(&mut self, place: Place) {
        match place {
            Place::Register(host) => self.asm().emit_mov_ri(host, 0, OpWidth::W32),
            Place::Slot(slot) => {
                self.asm()
                    .emit_mov_mi_disp(PhysReg::Rbp, slot, DispSize::Auto, 0, OpWidth::W64)
            }
        }
    }
}
