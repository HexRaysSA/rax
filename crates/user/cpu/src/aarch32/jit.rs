//! Native execution of user-mode A32 and T32 code.
//!
//! [`rax_isa_arm::aarch32::jit`] compiles the code and runs it. [`UserEnv`]
//! describes the user-mode CPU to it: where instructions and data are, which
//! code changed, and how the interpreter runs an instruction that native code
//! leaves to it.
//!
//! A page is identified by its guest address. Host addresses of data pages
//! are used while the space reports no change of its mappings, or within one
//! [`A32UserCpu::run`] if it does not report them. Threads in parallel store
//! through them under the rules of [`Monitor::begin_direct_stores`].
//!
//! [`Monitor::begin_direct_stores`]: rax_memory::reservations::Monitor::begin_direct_stores

use std::collections::HashSet;

use rax_isa_arm::aarch32::cpu::{ArmMemory, Armv7Cpu};
use rax_isa_arm::aarch32::jit::system::Outcome;
use rax_isa_arm::aarch32::jit::{
    CodeChanges, DataUse, PAGE_SIZE, RegionEnv, RegionJit, RegionStats, RunExit, StaleAddresses,
    Step, system,
};
use rax_model_arm::decoder::{DecodedInsn, Mnemonic};
use rax_user_core::mm;

use super::{A32AddressSpace, A32Exit, A32Steps, A32UserCpu, UserA32Memory};
use crate::is_called;

/// The native code of one user-mode CPU.
pub(super) struct A32UserJit {
    /// Absent while it runs the CPU.
    regions: Option<Box<RegionJit>>,
    enabled: bool,
    /// Whether `RAX_NO_JIT` allows native code.
    allowed: bool,
    /// The address where the last run had to stop. No region contains it.
    excluded: Option<u32>,
    /// The [`A32AddressSpace::a32_mapping_epoch`] of the host addresses that
    /// native code has.
    mapping_epoch: Option<u64>,
    /// Whether the owner of a space that does not report changes can have made
    /// some since native code was compared with it.
    pub(super) has_owner_changes: bool,
}

impl A32UserJit {
    pub(super) fn new() -> Self {
        let regions = RegionJit::new();
        A32UserJit {
            allowed: regions.enabled(),
            enabled: RegionJit::supported(),
            regions: Some(Box::new(regions)),
            excluded: None,
            mapping_epoch: None,
            has_owner_changes: true,
        }
    }

    pub(super) fn enabled(&self) -> bool {
        self.enabled
    }

    pub(super) fn is_active(&self) -> bool {
        self.enabled && self.allowed
    }

    pub(super) fn set_enabled(&mut self, enabled: bool) {
        self.enabled = enabled;
        if !enabled {
            self.clear_all();
        }
    }

    /// Entries into native code so far.
    pub(super) fn native_executions(&self) -> u64 {
        self.regions
            .as_ref()
            .map_or(0, |regions| regions.stats().entries)
    }

    pub(super) fn stats(&self) -> Option<RegionStats> {
        self.regions.as_ref().map(|regions| regions.stats())
    }

    pub(super) fn cache_entries(&self) -> usize {
        self.regions.as_ref().map_or(0, |regions| regions.regions())
    }

    /// Checks the mapping of each page again before native code uses it.
    pub(super) fn flush_translations(&mut self) {
        if let Some(regions) = &mut self.regions {
            regions.flush_translations();
        }
    }

    pub(super) fn clear_all(&mut self) {
        if let Some(regions) = &mut self.regions {
            regions.clear();
        }
    }
}

/// Code pages that native code depends on in a space that does not report
/// changes of them itself.
#[derive(Debug, Default)]
pub(super) struct WatchedCode {
    pages: HashSet<u64>,
    written: Vec<(u64, u64)>,
    /// The CPU has to see what others wrote before it goes on.
    is_synchronizing: bool,
}

impl WatchedCode {
    /// Records an instruction of this CPU.
    pub(super) fn note_instruction(&mut self, insn: &DecodedInsn) {
        // MCR p15, 0, Rt, c7, c5, 4
        let is_cp15_isb = insn.mnemonic == Mnemonic::MCR && insn.raw & 0x00ff_0fff == 0x0007_0f95;
        self.is_synchronizing |= is_cp15_isb || insn.mnemonic == Mnemonic::ISB;
    }

    /// Records a store of this CPU.
    pub(super) fn note_store(&mut self, address: u32, length: usize) {
        if self.pages.is_empty() {
            return;
        }
        let start = u64::from(address);
        let end = start + length as u64;
        let page_mask = !(PAGE_SIZE as u64 - 1);
        let mut page = start & page_mask;
        while page < end {
            if self.pages.contains(&page) {
                self.written.push((start, length as u64));
                return;
            }
            page += PAGE_SIZE as u64;
        }
    }
}

impl<M: A32AddressSpace> A32UserCpu<M> {
    /// Whether other CPUs have monitors for the same memory.
    pub(super) fn has_peers(&self) -> bool {
        let monitor = self.mem.exclusive.as_ref();
        monitor.is_some_and(|monitor| !monitor.domain().has_single_monitor())
    }

    /// Runs at most `budget` instructions, natively where that is possible,
    /// and stops in front of the one at `until`.
    pub(super) fn run_native(&mut self, budget: u64, until: Option<u32>) -> A32Steps {
        let Some(mut regions) = self.jit.regions.take() else {
            let error = "a native run is already active".into();
            return A32Steps {
                completed: 0,
                exit: Some(A32Exit::Internal(error)),
            };
        };
        let has_owner_changes = std::mem::take(&mut self.jit.has_owner_changes);
        // `begin_access` compares the number that other spaces report.
        if has_owner_changes && self.mem.space.a32_mapping_epoch().is_none() {
            regions.flush_data();
        }
        self.mem.is_shared = self.has_peers();
        if self.jit.excluded != until {
            if let Some(address) = until {
                regions.exclude(address);
            }
            self.jit.excluded = until;
        }
        // Stores of others to a space that does not report them are found
        // by comparing all code with memory.
        let recheck = has_owner_changes && !self.mem.space.a32_reports_code_changes();
        let mut env = UserEnv {
            user: self,
            until,
            steps: A32Steps::default(),
            recheck,
        };
        let mut remaining = budget;
        while remaining > 0 {
            let slice = u32::try_from(remaining).unwrap_or(u32::MAX).min(1 << 30);
            if regions.run(&mut env, slice) == RunExit::Stop {
                break;
            }
            remaining -= u64::from(slice);
        }
        let steps = env.steps;
        self.jit.regions = Some(regions);
        steps
    }
}

/// A user-mode CPU as native regions see it.
struct UserEnv<'a, M: A32AddressSpace> {
    user: &'a mut A32UserCpu<M>,
    /// The run ends in front of the instruction at this address.
    until: Option<u32>,
    /// The instructions so far, and the event that ended the run.
    steps: A32Steps,
    /// Whether all code has to be compared with memory.
    recheck: bool,
}

impl<M: A32AddressSpace> UserEnv<'_, M> {
    fn finish(&mut self, exit: Option<A32Exit>) -> Step {
        if self.steps.record(exit) && !is_called(&self.user.kick) {
            Step::Continue
        } else {
            Step::Stop
        }
    }

    fn memory(&mut self) -> &mut UserA32Memory<M> {
        &mut self.user.mem
    }
}

impl<M: A32AddressSpace> RegionEnv for UserEnv<'_, M> {
    fn cpu(&mut self) -> &mut Armv7Cpu {
        &mut self.user.cpu
    }

    fn step(&mut self) -> Step {
        let is_first = self.steps.completed == 0;
        if self.user.stops_at(self.until, is_first) {
            return Step::Stop;
        }
        let exit = self.user.step();
        self.finish(exit)
    }

    fn step_decoded(&mut self, insn: &DecodedInsn) -> Step {
        let exit = self.user.execute(insn);
        self.finish(exit)
    }

    fn execute_system(&mut self, insn: &DecodedInsn) -> Outcome {
        let user = &mut *self.user;
        match insn.mnemonic {
            Mnemonic::SVC => {
                self.steps.exit = Some(user.call_system(insn));
                return Outcome::Ended;
            }
            // These end the run and do not complete.
            Mnemonic::HVC | Mnemonic::BKPT => return Outcome::Incomplete,
            _ => {}
        }
        let outcome = system::execute(&mut user.cpu, &mut user.mem, &mut user.monitor, insn);
        // CPSR.E is RES0 without big-endian data.
        user.cpu.cpsr.e = false;
        if outcome == Outcome::Complete {
            user.mem.watched.note_instruction(insn);
        }
        outcome
    }

    fn retire(&mut self, instructions: u32) {
        self.steps.completed += u64::from(instructions);
    }

    fn code_identity(&mut self, page: u32) -> Option<u64> {
        let page = u64::from(page);
        let mut byte = [0];
        self.memory().space.fetch(page, &mut byte).ok()?;
        Some(page)
    }

    fn code_page(&mut self, page: u32, bytes: &mut [u8; PAGE_SIZE]) -> Option<u64> {
        let page = u64::from(page);
        self.memory().space.fetch(page, bytes).ok()?;
        Some(page)
    }

    fn loads_code(&mut self, page: u32) -> bool {
        // Nothing reports the stores that the owner of another kind of space
        // makes during a run.
        let space = &self.memory().space;
        space.a32_reports_code_changes()
            && space
                .a32_jit_ram_page_host_ptr(u64::from(page), false)
                .is_some()
    }

    // A process runs in User mode, so all of its accesses have the same
    // permissions.
    fn ram_page(&mut self, page: u32, usage: DataUse) -> Option<*mut u8> {
        let memory = self.memory();
        let page = u64::from(page);
        if usage.is_store && memory.watched.pages.contains(&page) {
            return None;
        }
        match &memory.exclusive {
            Some(monitor) if usage.is_store => memory.space.a32_direct_store_page(page, monitor),
            _ => memory.space.a32_jit_ram_page_host_ptr(page, usage.is_store),
        }
    }

    fn is_ram(&mut self, page: u32, usage: DataUse) -> bool {
        self.ram_page(page, usage).is_some()
            || self
                .memory()
                .space
                .a32_is_ram(u64::from(page), usage.is_store)
    }

    fn is_interrupted(&mut self) -> bool {
        is_called(&self.user.kick)
    }

    fn code_changes(&mut self) -> CodeChanges {
        // No native code runs. The next one starts after `begin_access`.
        self.user.answer_memory_changes();
        let memory = self.memory();
        let has_unreported_changes = std::mem::take(&mut memory.watched.is_synchronizing)
            && !memory.space.a32_reports_code_changes();
        if std::mem::take(&mut self.recheck) || has_unreported_changes {
            self.memory().watched.written.clear();
            return CodeChanges::Ranges(vec![(0, 1 << 32)]);
        }
        let written = std::mem::take(&mut self.memory().watched.written);
        if !written.is_empty() {
            return CodeChanges::Ranges(written);
        }
        let user = &mut *self.user;
        let space = &user.mem.space;
        if space.a32_code_epoch() == user.code_epoch {
            return CodeChanges::None;
        }
        let (changes, epoch) = space.a32_code_changes_since(user.code_epoch);
        user.code_epoch = epoch;
        match changes {
            mm::CodeChanges::None => CodeChanges::None,
            mm::CodeChanges::All => CodeChanges::All,
            mm::CodeChanges::Ranges(ranges) => CodeChanges::Ranges(ranges),
        }
    }

    fn track_code(&mut self, identity: u64) {
        let memory = self.memory();
        if !memory.space.a32_reports_code_changes() {
            memory.watched.pages.insert(identity);
        }
    }

    fn untrack_code(&mut self, identity: u64) {
        self.memory().watched.pages.remove(&identity);
    }

    fn has_instruction(&mut self, insn: &DecodedInsn) -> bool {
        self.user.missing_instruction(insn).is_none()
    }

    fn exclusive_address(&mut self) -> Option<u32> {
        self.user.monitor.address
    }

    fn open_exclusive(&mut self, address: u32, size: u8) {
        let user = &mut *self.user;
        // A space without shared monitors has only the local one.
        if let None | Some(Ok(_)) = user.mem.reserve(address, size) {
            user.monitor.mark_exclusive(address, size);
        }
    }

    fn close_exclusive(&mut self) {
        self.user.monitor.clear();
        self.user.mem.clear_exclusive();
    }

    fn is_shared(&self) -> bool {
        self.user.mem.is_shared
    }

    /// A program whose code comes from the kernel makes a system call before
    /// it runs the code, which ends the native run.
    fn has_foreign_stores(&self) -> bool {
        self.user.mem.is_shared
    }

    fn store_if_unchanged(
        &mut self,
        address: u32,
        size: u8,
        expected: u64,
        value: u64,
    ) -> Option<bool> {
        let user = &mut *self.user;
        let stored = user.mem.store_if_unchanged(address, size, expected, value);
        if stored.is_none() {
            // The reservation starts now instead of with the load. Nothing
            // happened in between if the value is still the same.
            match user.mem.reserve(address, size) {
                Some(Ok(current)) if current == expected => {
                    user.monitor.mark_exclusive(address, size);
                }
                _ => {
                    // The exclusive store reports its own fault.
                    user.mem.take_fault();
                    self.close_exclusive();
                }
            }
        }
        stored
    }

    fn begin_access(&mut self) -> StaleAddresses {
        let memory = &self.user.mem;
        // A page is removed only after the number has changed, and its RAM is
        // not used again before this CPU has left the guest.
        let is_revoked = memory
            .exclusive
            .as_ref()
            .is_some_and(|monitor| monitor.begin_direct_stores());
        let epoch = memory.space.a32_mapping_epoch();
        let is_same = epoch == self.user.jit.mapping_epoch;
        self.user.jit.mapping_epoch = epoch;
        if !is_same {
            // The caller uses no address of an earlier access again.
            memory.space.a32_forget_held_pages();
        }
        match (is_same, is_revoked) {
            (false, _) => StaleAddresses::All,
            (true, true) => StaleAddresses::Writes,
            (true, false) => StaleAddresses::None,
        }
    }

    fn end_access(&mut self) {
        if let Some(monitor) = &self.user.mem.exclusive {
            monitor.end_direct_stores();
        }
    }

    fn unaligned_fixup(&self) -> bool {
        true
    }

    fn is_hooked(&self, address: u32) -> bool {
        self.until == Some(address) || self.user.stop_ranges.contains(address.into())
    }
}
