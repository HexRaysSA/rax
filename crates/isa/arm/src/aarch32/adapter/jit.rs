//! Native execution for [`Aarch32Vcpu`].
//!
//! [`VCpu::run`](rax_contracts::VCpu::run) and
//! [`VCpu::step_insns`](rax_contracts::VCpu::step_insns) compile and run whole
//! regions with [`RegionJit`]. [`EmbedEnv`] describes the vCPU to it.
//! [`VCpu::step_insn`](rax_contracts::VCpu::step_insn) always interprets.
//!
//! The embedder owns guest memory and can write it between runs without
//! telling anyone. Each run therefore starts without translations and
//! compares all compiled code with memory, except for
//! [`VCpu::continue_insns`](rax_contracts::VCpu::continue_insns).

use std::sync::Arc;

use rax_contracts::{OwnerChanges, StopRanges, VcpuExit};
use rax_core::error::{Error, MemoryAccessKind, Result};
use rax_memory::reservations::Monitor;
use rax_model_arm::decoder::{DecodedInsn, Mnemonic};
use vm_memory::GuestMemoryMmap;

use super::Aarch32Vcpu;
use crate::aarch32::cpu::{ArmMemory, Armv7Cpu};
use crate::aarch32::jit::physical::{Backing, PhysicalPages, PrivatePage};
use crate::aarch32::jit::system::Outcome;
use crate::aarch32::jit::{
    CodeChanges, DataUse, PAGE_SIZE, RegionEnv, RegionJit, RegionStats, StaleAddresses, Step,
    system,
};

/// Most instructions of one [`RegionJit::run`].
const SLICE: u32 = 1 << 30;

/// The interpreter executes a shorter run in less time than native code needs to
/// start.
const NATIVE_MINIMUM: u64 = 8;

/// The same if the compiled code has to be compared with the memory before every
/// run.
const COMPARED_MINIMUM: u64 = 24;

/// The smallest unit with its own translation and permissions: a tiny page
/// or a subpage of a small page (ARM DDI 0198E, 3.2).
const SUBPAGE_SIZE: usize = 0x400;

/// The native code of one vCPU and the pages it depends on.
pub(super) struct NativeExecution {
    /// Absent while it runs the vCPU.
    regions: Option<Box<RegionJit>>,
    pages: PhysicalPages,
    /// The address where the last run had to stop. No region contains it.
    excluded: Option<u32>,
    /// The addresses where every run stops. No region contains one of them.
    stop_ranges: Arc<StopRanges>,
    /// The [`Monitor::translation_changes`] that native code has followed.
    translation_changes: u64,
    /// Whether the embedder can have changed the memory since native code was
    /// compared with it.
    has_owner_changes: bool,
}

impl NativeExecution {
    pub(super) fn new(memory: Arc<GuestMemoryMmap>, monitor: Monitor) -> Self {
        NativeExecution {
            regions: Some(Box::default()),
            pages: PhysicalPages::for_monitor(memory, monitor),
            excluded: None,
            stop_ranges: Arc::default(),
            translation_changes: 0,
            has_owner_changes: true,
        }
    }

    pub(super) fn set_stop_ranges(&mut self, stops: &Arc<StopRanges>) {
        if self.stop_ranges != *stops {
            self.stop_ranges = Arc::clone(stops);
            self.clear();
        }
    }

    pub(super) fn enabled(&self) -> bool {
        self.regions
            .as_ref()
            .is_some_and(|regions| regions.enabled())
    }

    pub(super) fn set_enabled(&mut self, enabled: bool) {
        if let Some(regions) = &mut self.regions {
            regions.set_enabled(enabled);
        }
    }

    /// Compares native code with the interpreter from now on.
    #[cfg(test)]
    pub(super) fn verify(&mut self) {
        if let Some(regions) = &mut self.regions {
            regions.set_verify(true);
        }
    }

    /// Compiles code from now on when it runs for the first time.
    #[cfg(test)]
    pub(super) fn compile_at_once(&mut self) {
        if let Some(regions) = &mut self.regions {
            regions.set_threshold(1);
        }
    }

    pub(super) fn clear(&mut self) {
        if let Some(regions) = &mut self.regions {
            regions.clear();
        }
    }

    pub(super) fn stats(&self) -> RegionStats {
        self.regions
            .as_ref()
            .map_or_else(RegionStats::default, |regions| regions.stats())
    }
}

impl Aarch32Vcpu {
    /// Runs until an instruction exits or fails.
    pub(super) fn run_to_exit(&mut self) -> Result<VcpuExit> {
        let mut attempted = 0;
        loop {
            let changes = OwnerChanges::Possible;
            if let Some(exit) = self.advance(SLICE.into(), None, &mut attempted, changes)? {
                return Ok(exit);
            }
        }
    }

    /// Does what [`VCpu::step_insns`](rax_contracts::VCpu::step_insns)
    /// describes, natively where that is possible.
    pub(super) fn advance(
        &mut self,
        budget: u64,
        until: Option<u64>,
        attempted: &mut u64,
        changes: OwnerChanges,
    ) -> Result<Option<VcpuExit>> {
        // The PC has 32 bits, so a larger address is never reached.
        let until = until.and_then(|address| u32::try_from(address).ok());
        let is_shared = self.native.pages.is_shared();
        let minimum = match changes {
            OwnerChanges::Possible => COMPARED_MINIMUM,
            OwnerChanges::None => NATIVE_MINIMUM,
        };
        self.native.has_owner_changes |= changes == OwnerChanges::Possible;
        if budget < minimum || !self.native.enabled() {
            return self.interpret(budget, until, attempted);
        }
        self.check_publication()?;
        self.checkpoint_publication = None;
        let Some(mut regions) = self.native.regions.take() else {
            return Err(Error::Emulator("the vCPU is already running".into()));
        };
        if std::mem::take(&mut self.native.has_owner_changes) {
            regions.flush_translations();
            self.native.pages.recheck();
        }
        if self.native.excluded != until {
            if let Some(address) = until {
                regions.exclude(address);
            }
            self.native.excluded = until;
        }
        let mut env = EmbedEnv {
            until,
            stops: Arc::clone(&self.native.stop_ranges),
            is_first: true,
            is_shared,
            attempted: self.cpu.regs[15],
            vcpu: self,
            outcome: Ok(None),
        };
        let slice = u32::try_from(budget).unwrap_or(SLICE).min(SLICE);
        regions.run(&mut env, slice);
        *attempted = u64::from(env.attempted);
        let outcome = env.outcome;
        self.native.regions = Some(regions);
        outcome
    }

    /// Ends the translations that native code of the other vCPUs keeps, if
    /// `insn` was an inner shareable TLB invalidation (ARM DDI 0406C.d,
    /// B3.10.5). The interpreter walks the tables for every access.
    pub(super) fn follow_tlb_maintenance(&mut self, insn: &DecodedInsn) {
        // MCR p15, <opc1>, <Rt>, c8, c3, <opc2>. Both instruction sets have
        // the fields at the same positions.
        if insn.raw & 0x0f1f_0f1f == 0x0e08_0f13 {
            self.bridge.exclusive.end_translations();
        }
    }

    fn interpret(
        &mut self,
        budget: u64,
        until: Option<u32>,
        attempted: &mut u64,
    ) -> Result<Option<VcpuExit>> {
        for step in 0..budget {
            let pc = self.cpu.regs[15];
            *attempted = u64::from(pc);
            let is_stop = step != 0 && self.native.stop_ranges.contains(*attempted);
            if is_stop || until == Some(pc) {
                break;
            }
            if let Some(exit) = self.step_one()? {
                return Ok(Some(exit));
            }
        }
        Ok(None)
    }
}

/// The vCPU as native regions see it.
struct EmbedEnv<'a> {
    vcpu: &'a mut Aarch32Vcpu,
    /// The run ends in front of the instruction at this address.
    until: Option<u32>,
    /// The run also ends in front of these, except for its first instruction.
    stops: Arc<StopRanges>,
    /// Whether no instruction of the run has been executed yet.
    is_first: bool,
    /// Whether another vCPU can access the memory during the run. An embedder
    /// adds vCPUs only between runs.
    is_shared: bool,
    /// The address of the last interpreted instruction.
    attempted: u32,
    /// The exit or error that ended the run.
    outcome: Result<Option<VcpuExit>>,
}

impl EmbedEnv<'_> {
    fn finish(&mut self, result: Result<Option<VcpuExit>>) -> Step {
        if matches!(result, Ok(None)) {
            return Step::Continue;
        }
        self.outcome = result;
        Step::Stop
    }

    /// Drops the fault of an access that the guest did not make.
    fn forget_fault(&mut self) {
        let mut state = self.vcpu.bridge.state.borrow_mut();
        state.fault = None;
        state.v5_fault = None;
    }

    /// The memory behind the guest page at `page`, if instruction fetches may
    /// access all of it.
    fn code(&mut self, page: u32) -> Option<Backing> {
        self.vcpu.sync_mmu();
        self.backing(page, MemoryAccessKind::Fetch)
    }

    /// The memory behind the guest page at `page`, if data accesses with
    /// `usage` may reach all of it.
    fn data(&mut self, page: u32, usage: DataUse) -> Option<Backing> {
        self.vcpu.sync_mmu();
        let access = if usage.is_store {
            MemoryAccessKind::Write
        } else {
            MemoryAccessKind::Read
        };
        if !usage.as_user {
            return self.backing(page, access);
        }
        self.vcpu.bridge.set_user_access(true);
        let backing = self.backing(page, access);
        self.vcpu.bridge.set_user_access(false);
        backing
    }

    /// The memory behind the guest page at `page` with the permissions that
    /// the bridge has now.
    fn backing(&mut self, page: u32, access: MemoryAccessKind) -> Option<Backing> {
        let mut first = None;
        let mut is_contiguous = true;
        for offset in (0..PAGE_SIZE as u32).step_by(SUBPAGE_SIZE) {
            let address = page.wrapping_add(offset);
            let Ok((modified, physical)) = self.vcpu.bridge.translate_mva_pa(address, access)
            else {
                self.forget_fault();
                return None;
            };
            let (_, base) = *first.get_or_insert((modified, physical));
            is_contiguous &= physical == base.wrapping_add(offset);
        }
        let (modified, physical) = first?;
        // A TCM covers whole pages, whatever their translation is.
        let is_fetch = access == MemoryAccessKind::Fetch;
        if let Some(page) = PrivatePage::of_tcm(&mut self.vcpu.cpu.tcm, modified, is_fetch) {
            return Some(Backing::Private(page));
        }
        let is_page = is_contiguous && physical % PAGE_SIZE as u32 == 0;
        is_page.then(|| Backing::Ram(u64::from(physical)))
    }
}

impl RegionEnv for EmbedEnv<'_> {
    fn cpu(&mut self) -> &mut Armv7Cpu {
        &mut self.vcpu.cpu
    }

    fn step(&mut self) -> Step {
        self.attempted = self.vcpu.cpu.regs[15];
        let is_stop = !self.is_first && self.stops.contains(self.attempted.into());
        if is_stop || self.until == Some(self.attempted) {
            return Step::Stop;
        }
        self.is_first = false;
        let result = self.vcpu.step_one();
        self.finish(result)
    }

    fn step_decoded(&mut self, insn: &DecodedInsn) -> Step {
        self.attempted = self.vcpu.cpu.regs[15];
        self.is_first = false;
        self.vcpu.sync_mmu();
        let result = self.vcpu.execute(insn);
        self.finish(result)
    }

    fn execute_system(&mut self, insn: &DecodedInsn) -> Outcome {
        let vcpu = &mut *self.vcpu;
        vcpu.sync_mmu();
        // The bridge serves the TCMs. Transfers of coprocessor registers are
        // those of the CPU, which has them for that.
        let is_transfer = matches!(insn.mnemonic, Mnemonic::MCR | Mnemonic::MRC);
        let lends_tcm = !is_transfer && vcpu.cpu.core_profile().has_tcm();
        if lends_tcm {
            std::mem::swap(&mut vcpu.cpu.tcm, &mut *vcpu.bridge.tcm.borrow_mut());
        }
        let outcome = system::execute(&mut vcpu.cpu, &mut vcpu.bridge, &mut vcpu.excl, insn);
        if lends_tcm {
            std::mem::swap(&mut vcpu.cpu.tcm, &mut *vcpu.bridge.tcm.borrow_mut());
        }
        if outcome == Outcome::Complete {
            vcpu.follow_tlb_maintenance(insn);
        } else {
            // The interpreter reports the fault of the access.
            self.forget_fault();
        }
        outcome
    }

    fn allows_native_state_changes(&self) -> bool {
        true
    }

    fn retire(&mut self, instructions: u32) {
        self.is_first &= instructions == 0;
        self.vcpu.insn_count = self.vcpu.insn_count.wrapping_add(u64::from(instructions));
    }

    fn code_identity(&mut self, page: u32) -> Option<u64> {
        let page = self.code(page)?;
        self.vcpu.native.pages.host(page, false)?;
        Some(page.identity())
    }

    fn code_page(&mut self, page: u32, bytes: &mut [u8; PAGE_SIZE]) -> Option<u64> {
        let page = self.code(page)?;
        let is_read = self.vcpu.native.pages.read(page, bytes);
        is_read.then_some(page.identity())
    }

    fn ram_page(&mut self, page: u32, usage: DataUse) -> Option<*mut u8> {
        let page = self.data(page, usage)?;
        self.vcpu.native.pages.host(page, usage.is_store)
    }

    fn is_ram(&mut self, page: u32, usage: DataUse) -> bool {
        self.data(page, usage)
            .is_some_and(|page| self.vcpu.native.pages.is_ram(page, usage.is_store))
    }

    fn code_changes(&mut self) -> CodeChanges {
        let writes = self.vcpu.cpu.tcm.writes();
        let pages = &mut self.vcpu.native.pages;
        pages.follow_private_writes(writes);
        pages.changes()
    }

    fn track_code(&mut self, identity: u64) {
        self.vcpu.native.pages.track(identity);
    }

    fn untrack_code(&mut self, identity: u64) {
        self.vcpu.native.pages.untrack(identity);
    }

    fn exclusive_address(&mut self) -> Option<u32> {
        self.vcpu.excl.address
    }

    fn open_exclusive(&mut self, address: u32, size: u8) {
        self.vcpu.sync_mmu();
        if let Some(Ok(_)) = self.vcpu.bridge.load_exclusive(address, size) {
            self.vcpu.excl.mark_exclusive(address, size);
        }
    }

    fn close_exclusive(&mut self) {
        self.vcpu.excl.clear();
        self.vcpu.bridge.clear_exclusive();
    }

    fn begin_access(&mut self) -> StaleAddresses {
        let vcpu = &mut *self.vcpu;
        let are_writes_stale = vcpu.bridge.exclusive.begin_direct_stores();
        let changes = vcpu.bridge.exclusive.translation_changes();
        if vcpu.native.translation_changes != changes {
            vcpu.native.translation_changes = changes;
            StaleAddresses::Translations
        } else if are_writes_stale {
            StaleAddresses::Writes
        } else {
            StaleAddresses::None
        }
    }

    fn end_access(&mut self) {
        self.vcpu.bridge.exclusive.end_direct_stores();
    }

    fn is_hooked(&self, address: u32) -> bool {
        self.until == Some(address) || self.stops.contains(address.into())
    }

    fn is_shared(&self) -> bool {
        self.is_shared
    }

    fn store_if_unchanged(
        &mut self,
        address: u32,
        size: u8,
        expected: u64,
        value: u64,
    ) -> Option<bool> {
        self.vcpu.sync_mmu();
        // The reservation starts now instead of with the load. Nothing
        // happened in between if the value is still the same.
        let bridge = &mut self.vcpu.bridge;
        match bridge.load_exclusive(address, size) {
            Some(Ok(current)) if current == expected => {}
            Some(Ok(_)) => {
                self.close_exclusive();
                return Some(false);
            }
            _ => {
                self.forget_fault();
                self.close_exclusive();
                return None;
            }
        }
        if let Some(Ok(is_stored)) = bridge.store_exclusive(address, size, value) {
            return Some(is_stored);
        }
        // The interpreter reports the fault of the store.
        self.forget_fault();
        self.open_exclusive(address, size);
        None
    }
}
