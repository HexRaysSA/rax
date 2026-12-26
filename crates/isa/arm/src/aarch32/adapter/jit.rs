//! Native execution for [`Aarch32Vcpu`].
//!
//! [`VCpu::run`](rax_contracts::VCpu::run) and
//! [`VCpu::step_insns`](rax_contracts::VCpu::step_insns) compile and run whole
//! regions with [`RegionJit`]. [`EmbedEnv`] describes the vCPU to it.
//! [`VCpu::step_insn`](rax_contracts::VCpu::step_insn) always interprets.
//!
//! The embedder owns guest memory and can write it between runs without
//! telling anyone. Each run therefore starts without translations and
//! compares all compiled code with memory.

use std::sync::Arc;

use rax_contracts::VcpuExit;
use rax_core::error::{Error, MemoryAccessKind, Result};
use rax_memory::reservations::Monitor;
use rax_model_arm::decoder::DecodedInsn;
use vm_memory::GuestMemoryMmap;

use super::Aarch32Vcpu;
use crate::aarch32::cpu::{ArmMemory, Armv7Cpu};
use crate::aarch32::jit::physical::PhysicalPages;
use crate::aarch32::jit::{
    CodeChanges, PAGE_SIZE, RegionEnv, RegionJit, RegionStats, StaleAddresses, Step,
};

/// Most instructions of one [`RegionJit::run`].
const SLICE: u32 = 1 << 30;

/// A shorter run is not worth the comparison of the compiled code with
/// memory.
const NATIVE_MINIMUM: u64 = 64;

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
    /// The [`Monitor::translation_changes`] that native code has followed.
    translation_changes: u64,
}

impl NativeExecution {
    pub(super) fn new(memory: Arc<GuestMemoryMmap>, monitor: Monitor) -> Self {
        NativeExecution {
            regions: Some(Box::default()),
            pages: PhysicalPages::for_monitor(memory, monitor),
            excluded: None,
            translation_changes: 0,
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
            if let Some(exit) = self.advance(u64::from(SLICE), None, &mut attempted)? {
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
    ) -> Result<Option<VcpuExit>> {
        // The PC has 32 bits, so a larger address is never reached.
        let until = until.and_then(|address| u32::try_from(address).ok());
        let is_shared = self.native.pages.is_shared();
        if budget < NATIVE_MINIMUM || !self.native.enabled() {
            return self.interpret(budget, until, attempted);
        }
        self.check_publication()?;
        self.checkpoint_publication = None;
        let Some(mut regions) = self.native.regions.take() else {
            return Err(Error::Emulator("the vCPU is already running".into()));
        };
        regions.flush_translations();
        self.native.pages.recheck();
        if self.native.excluded != until {
            if let Some(address) = until {
                regions.exclude(address);
            }
            self.native.excluded = until;
        }
        let mut env = EmbedEnv {
            until,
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
        for _ in 0..budget {
            let pc = self.cpu.regs[15];
            *attempted = u64::from(pc);
            if until == Some(pc) {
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

    /// The physical page behind the guest page at `page`, if the current
    /// mode may access all of it and no TCM covers it.
    fn physical_page(&mut self, page: u32, access: MemoryAccessKind) -> Option<u64> {
        self.vcpu.sync_mmu();
        let mut first = None;
        for offset in (0..PAGE_SIZE as u32).step_by(SUBPAGE_SIZE) {
            let address = page.wrapping_add(offset);
            let Ok((modified, physical)) = self.vcpu.bridge.translate_mva_pa(address, access)
            else {
                self.forget_fault();
                return None;
            };
            let tcm = &self.vcpu.cpu.tcm;
            let is_tightly_coupled = match access {
                MemoryAccessKind::Fetch => tcm.itcm.offset_of(modified, 1).is_some(),
                MemoryAccessKind::Read | MemoryAccessKind::Write => tcm.contains_data(modified, 1),
            };
            let base = *first.get_or_insert(physical);
            if is_tightly_coupled || physical != base.wrapping_add(offset) {
                return None;
            }
        }
        first
            .filter(|physical| physical % PAGE_SIZE as u32 == 0)
            .map(u64::from)
    }
}

impl RegionEnv for EmbedEnv<'_> {
    fn cpu(&mut self) -> &mut Armv7Cpu {
        &mut self.vcpu.cpu
    }

    fn step(&mut self) -> Step {
        self.attempted = self.vcpu.cpu.regs[15];
        if self.until == Some(self.attempted) {
            return Step::Stop;
        }
        let result = self.vcpu.step_one();
        self.finish(result)
    }

    fn step_decoded(&mut self, insn: &DecodedInsn) -> Step {
        self.attempted = self.vcpu.cpu.regs[15];
        self.vcpu.sync_mmu();
        let result = self.vcpu.execute(insn);
        self.finish(result)
    }

    fn retire(&mut self, instructions: u32) {
        self.vcpu.insn_count = self.vcpu.insn_count.wrapping_add(u64::from(instructions));
    }

    fn code_identity(&mut self, page: u32) -> Option<u64> {
        let physical = self.physical_page(page, MemoryAccessKind::Fetch)?;
        self.vcpu.native.pages.readable(physical)?;
        Some(physical)
    }

    fn code_page(&mut self, page: u32, bytes: &mut [u8; PAGE_SIZE]) -> Option<u64> {
        let physical = self.physical_page(page, MemoryAccessKind::Fetch)?;
        self.vcpu
            .native
            .pages
            .read(physical, bytes)
            .then_some(physical)
    }

    fn ram_page(&mut self, page: u32, write: bool) -> Option<*mut u8> {
        if write {
            let physical = self.physical_page(page, MemoryAccessKind::Write)?;
            self.vcpu.native.pages.writable(physical)
        } else {
            let physical = self.physical_page(page, MemoryAccessKind::Read)?;
            self.vcpu.native.pages.readable(physical)
        }
    }

    fn code_changes(&mut self) -> CodeChanges {
        self.vcpu.native.pages.changes()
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
        self.until == Some(address)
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
