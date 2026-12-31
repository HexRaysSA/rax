//! What native helpers need while a region runs, and the memory accesses they
//! perform with the hart's translation.

use rax_model_riscv::vector::VectorMemory;
use rax_model_riscv::{Priv, Trap};
use rax_smir::abi::riscv::address_space::{NO_ADDRESS_SPACES, RiscVModeFields};
use rax_smir::abi::riscv::registers::{NO_EPOCH, RiscVGuestRegs};
use rax_smir::optimize::OptLevel;

use super::devices::Accessor;
use super::helpers::jit_fence;
use super::runtime::{Deliver, TimeSource};
use super::tlb::{MappedPage, PAGE_OFFSET, PAGE_SIZE};
use crate::cpu::{RiscVCpu, RiscVExit};
use crate::memory::{ACCESS_RULES, Access, Mapped, Memory, Sv39};

/// Bytes that one guest store replaced, for undoing it.
#[derive(Clone, Copy)]
pub(super) struct Overwritten {
    pub physical: u64,
    pub size: u8,
    pub bytes: [u8; 64],
}

/// Runtime side of one native burst. Generated code passes its address to
/// every helper as `RiscVGuestRegs::ctx`.
pub(super) struct JitContext {
    /// The hart that owns the burst. Its register file is stale: the live
    /// values are in `state`.
    pub cpu: *mut RiscVCpu,
    pub state: *mut RiscVGuestRegs,
    /// Load and store translation in force.
    pub data: Option<Sv39>,
    /// Whether successful accesses may fill the fast TLB.
    pub fast_tlb: bool,
    /// Optimization of the regions that chained exits enter.
    pub level: OptLevel,
    pub time: TimeSource,
    /// The hart delivers traps, and environment calls that are not the
    /// embedder's, and goes on in the handler.
    pub continues_in_handlers: bool,
    pub deliver: Deliver,
    /// Cycles before the entry, to which `retired_count` is relative. That of
    /// `instret` is in the state, where generated code changes it.
    pub base_cycle: u64,
    /// Synchronous exception of the instruction at `state.pc`.
    pub fault: Option<Trap>,
    /// Architectural exit of the instruction at `state.pc`, or of the one
    /// before it for WFI.
    pub exit: Option<RiscVExit>,
    /// The instruction at `state.pc` has no effect yet, and the runtime executes
    /// it after native code has returned.
    pub replay: bool,
    /// The access of a device has completed the load or store that called the
    /// runtime, and native code may not execute the next instruction.
    pub ends_slice: bool,
    /// Instructions that the runtime executed for callout blocks.
    pub callouts: u64,
    /// Log of overwritten bytes while a region is verified. Accesses that the
    /// log cannot undo are replayed instead.
    pub undo: Option<Vec<Overwritten>>,
}

impl JitContext {
    /// Borrow the context that generated code passes to a helper.
    ///
    /// # Safety
    /// `ctx` is zero or the address stored in `RiscVGuestRegs::ctx` for the
    /// burst that is running on this thread, and no other reference to that
    /// context is live.
    pub unsafe fn from_abi<'a>(ctx: u64) -> Option<&'a mut Self> {
        // SAFETY: The caller guarantees provenance, lifetime and exclusivity.
        let context = unsafe { (ctx as usize as *mut Self).as_mut()? };
        context.follow_status();
        Some(context)
    }

    /// Account for the changes of SUM and the mode that generated code made
    /// itself.
    fn follow_status(&mut self) {
        // SAFETY: `state` points to the register file of this burst.
        if unsafe { (*self.state).sum_changed } != 0 {
            self.publish_data_translation();
        }
    }

    /// The hart. Native code never holds a reference into it, and
    /// `RiscVCpu::enter_native` does not use its own borrow during the call.
    pub fn cpu(&mut self) -> &mut RiscVCpu {
        // SAFETY: `enter_native` stores a pointer derived from its exclusive
        // borrow, which outlives the synchronous native call.
        unsafe { &mut *self.cpu }
    }

    pub fn address_mask(&mut self) -> u64 {
        self.cpu().xmask()
    }

    /// Value of `instret` after `started` instructions of this burst. Those that
    /// trapped are not among them.
    pub fn instret(&self, started: u64) -> u64 {
        // SAFETY: `state` points to the register file of this burst.
        let base = unsafe { (*self.state).instret_base };
        base.wrapping_add(started)
    }

    /// Set the hart's `time` for an instruction that reads it after `started`
    /// instructions of this burst. Returns whether that is possible.
    pub fn update_time(&mut self, started: u64) -> bool {
        match self.time {
            TimeSource::Hart => true,
            TimeSource::Memory { slice_start } => {
                let retired = self.instret(started).wrapping_sub(slice_start);
                let time = self.cpu().mem.time_after(retired);
                if let Some(time) = time {
                    self.cpu().time = time;
                }
                time.is_some()
            }
            TimeSource::Embedder => false,
        }
    }

    /// Classify a failed access: a device access that has to wait for the
    /// region's retirement is replayed, everything else is the fault itself.
    pub fn record_failure(&mut self, trap: Trap) {
        if self.cpu().mem.take_deferred_access() {
            self.replay = true;
        } else if self.fault.is_none() {
            self.fault = Some(trap);
        }
    }

    pub fn record_fault(&mut self, cause: u64, tval: u64) {
        self.record_failure(Trap { cause, tval });
    }

    /// Whether an instruction that the undo log cannot revert must be replayed.
    pub fn replays_unlogged_access(&mut self) -> bool {
        if self.undo.is_some() {
            self.replay = true;
        }
        self.undo.is_some()
    }

    /// Length of the undo log before an instruction, for
    /// [`Self::revert_replayed`].
    pub fn undo_mark(&self) -> usize {
        self.undo.as_ref().map_or(0, Vec::len)
    }

    /// Undo the stores that an instruction completed before it turned out that
    /// the interpreter has to repeat it. `mark` is the log's length before it.
    pub fn revert_replayed(&mut self, mark: usize) {
        if !self.replay {
            return;
        }
        let Some(log) = &mut self.undo else {
            return;
        };
        for entry in log.split_off(mark).iter().rev() {
            // The bytes were read from this location, so it is writable RAM.
            let bytes = &entry.bytes[..usize::from(entry.size)];
            let _ = self.cpu().mem.write(entry.physical, bytes);
        }
    }

    /// Translate one access that stays within a page.
    pub fn translate(&mut self, address: u64, access: Access) -> Result<Mapped, Trap> {
        match self.data {
            Some(state) => {
                let cpu = self.cpu();
                state.map(cpu.mem.as_mut(), &mut cpu.access_log, address, access)
            }
            None => Ok(Mapped::untranslated(address)),
        }
    }

    /// Load `data.len()` bytes with the partial-completion order of
    /// `crate::memory::DataMemory`. `accessor` can load from a device.
    pub fn load(
        &mut self,
        address: u64,
        data: &mut [u8],
        accessor: Option<Accessor>,
    ) -> Result<(), Trap> {
        let in_page = data.len() as u64 <= PAGE_SIZE - (address & PAGE_OFFSET);
        if self.data.is_none() && !in_page {
            self.cpu()
                .mem
                .read(address, data)
                .map_err(|_| Access::Load.access_fault(address))?;
            self.fill_untranslated_pages(address, data.len(), false);
            return Ok(());
        }
        let mut next = address;
        let mut rest = data;
        while !rest.is_empty() {
            let size = page_extent(next, rest.len());
            let (chunk, tail) = rest.split_at_mut(size);
            let mapped = self.translate(next, Access::Load)?;
            if self.cpu().mem.read(mapped.physical, chunk).is_err() {
                let accessor = accessor.filter(|_| in_page);
                let read = |memory: &mut dyn Memory| memory.read(mapped.physical, chunk);
                if self.access_device(accessor, read) {
                    return Ok(());
                }
                return Err(Access::Load.access_fault(next));
            }
            self.fill_fast_tlb(next, mapped, false);
            next = next.wrapping_add(size as u64);
            rest = tail;
        }
        Ok(())
    }

    /// Store `data` with the partial-completion order of
    /// `crate::memory::DataMemory`. `accessor` can store to a device.
    pub fn store(
        &mut self,
        address: u64,
        data: &[u8],
        accessor: Option<Accessor>,
    ) -> Result<(), Trap> {
        let in_page = data.len() as u64 <= PAGE_SIZE - (address & PAGE_OFFSET);
        let accessor = accessor.filter(|_| in_page);
        if self.data.is_none() && !in_page {
            self.store_physical(address, address, data, None)?;
            self.fill_untranslated_pages(address, data.len(), true);
            return Ok(());
        }
        let mut next = address;
        let mut rest = data;
        while !rest.is_empty() {
            let size = page_extent(next, rest.len());
            let (chunk, tail) = rest.split_at(size);
            let mapped = self.translate(next, Access::Store)?;
            self.store_physical(next, mapped.physical, chunk, accessor)?;
            self.fill_fast_tlb(next, mapped, true);
            next = next.wrapping_add(size as u64);
            rest = tail;
        }
        Ok(())
    }

    fn store_physical(
        &mut self,
        address: u64,
        physical: u64,
        data: &[u8],
        accessor: Option<Accessor>,
    ) -> Result<(), Trap> {
        if self.replays_code_store(physical, data.len()) {
            return Err(Access::Store.access_fault(address));
        }
        self.log_overwritten(physical, data.len());
        if self.cpu().mem.write(physical, data).is_ok() {
            self.note_store(physical);
            return Ok(());
        }
        if self.access_device(accessor, |memory| memory.write(physical, data)) {
            return Ok(());
        }
        Err(Access::Store.access_fault(address))
    }

    /// Zero the cache block of `address` as `RiscVCpu::zero_cache_block` does.
    /// A translated fault reports the operand, a direct one the block.
    pub fn zero_cache_block(&mut self, address: u64) -> Result<(), Trap> {
        const BLOCK_SIZE: usize = 64;
        const BLOCK_MASK: u64 = !(BLOCK_SIZE as u64 - 1);
        if self.data.is_none() {
            return self.store(address & BLOCK_MASK, &[0; BLOCK_SIZE], None);
        }
        let block = self.translate(address, Access::Store)?.physical & BLOCK_MASK;
        if self.replays_code_store(block, BLOCK_SIZE) {
            return Err(Access::Store.access_fault(address));
        }
        self.log_overwritten(block, BLOCK_SIZE);
        let memory = &mut self.cpu().mem;
        memory
            .probe_cache_block(block, BLOCK_SIZE, true)
            .and_then(|()| memory.write(block, &[0; BLOCK_SIZE]))
            .map_err(|_| Access::Store.access_fault(address))?;
        self.note_store(block);
        Ok(())
    }

    /// Record what a store of `size` bytes at `physical` is about to replace.
    fn log_overwritten(&mut self, physical: u64, size: usize) {
        if self.undo.is_none() {
            return;
        }
        let mut offset = 0;
        while offset < size {
            let count = (size - offset).min(64);
            let mut entry = Overwritten {
                physical: physical.wrapping_add(offset as u64),
                size: count as u8,
                bytes: [0; 64],
            };
            let memory = &self.cpu().mem;
            // The store itself reports a location that it cannot change. A
            // read can populate the page there, which the store does not do.
            if memory.probe(entry.physical, count, true).is_ok()
                && memory
                    .read(entry.physical, &mut entry.bytes[..count])
                    .is_ok()
                && let Some(log) = &mut self.undo
            {
                log.push(entry);
            }
            offset += count;
        }
    }

    /// Whether a store would change compiled instructions. It must not be
    /// performed then: the interpreter executes the instruction, and no region
    /// is entered again before its source is compared with memory. The next
    /// instruction is therefore the stored one, as in direct execution.
    pub fn replays_code_store(&mut self, physical: u64, size: usize) -> bool {
        let jit = &mut self.cpu().jit;
        let reaches = jit.store_reaches_code(physical, size);
        if reaches {
            jit.invalidate_code();
            self.replay = true;
        }
        reaches
    }

    /// Account for a completed store that changed no compiled instruction,
    /// although the memory reports the page.
    pub fn note_store(&mut self, physical: u64) {
        let cpu = self.cpu();
        if !cpu.jit.is_code_page(physical & !PAGE_OFFSET) {
            return;
        }
        let epoch = cpu.mem.code_epoch();
        // After more than this store, the next FENCE.I has to find the change of
        // another writer.
        if epoch == cpu.jit.code_epoch.wrapping_add(1) {
            cpu.jit.code_epoch = epoch;
            // SAFETY: `state` points to the register file of this burst. No
            // reference to it is live in the caller.
            unsafe { (*self.state).code_epoch = epoch };
        }
    }

    /// Let generated code find out whether compiled instructions can have changed
    /// since the hart compared them with memory.
    fn publish_code_epoch(&mut self) {
        let is_observed = self.is_observed();
        let cpu = self.cpu();
        let is_complete = !is_observed && !cpu.jit.has_unwatched_code();
        let counter = cpu.mem.code_epoch_counter().filter(|_| is_complete);
        // Only the thread of the hart takes the memory away, after the burst.
        let (address, epoch) = match counter {
            Some(counter) => (counter.as_ptr().cast_const(), cpu.jit.code_epoch),
            None => (&raw const NO_EPOCH, 0),
        };
        // SAFETY: As in `note_store`.
        let state = unsafe { &mut *self.state };
        state.code_epoch_ptr = address as usize as u64;
        state.code_epoch = epoch;
    }

    /// Whether the runtime has to execute every instruction that changes the
    /// translation or the mode. The undo log does not cover CSRs, and callouts are
    /// replayed with it. The log of accesses has the fences.
    fn is_observed(&mut self) -> bool {
        self.undo.is_some() || self.cpu().access_log.is_on()
    }

    /// Let generated code access the page of `address` directly after a
    /// successful access of the same kind.
    pub fn fill_fast_tlb(&mut self, address: u64, mapped: Mapped, write: bool) {
        if !self.fast_tlb {
            return;
        }
        let physical_page = mapped.physical & !PAGE_OFFSET;
        let cpu = self.cpu();
        if write && cpu.jit.is_code_page(physical_page) {
            return;
        }
        if let Some(host_page) = cpu.mem.jit_ram_page_host_ptr(physical_page, write) {
            let page = MappedPage {
                address: address & !PAGE_OFFSET,
                size_log2: mapped.size_log2,
                is_global: mapped.is_global,
            };
            cpu.jit.tlbs.insert(page, host_page, write);
        }
    }

    /// [`Self::fill_fast_tlb`] for both pages of a successful access of `size`
    /// bytes at a physical address.
    fn fill_untranslated_pages(&mut self, address: u64, size: usize, write: bool) {
        for address in [address, address.wrapping_add(size as u64 - 1)] {
            self.fill_fast_tlb(address, Mapped::untranslated(address), write);
        }
    }

    /// Forget store pointers that the memory took back. Reservations and
    /// interpreted instructions can cause that while native code runs.
    pub fn drop_revoked_pointers(&mut self) {
        let cpu = self.cpu();
        if cpu.mem.take_store_revocation() {
            cpu.jit.tlbs.flush_writes();
        }
    }

    /// Set the state of the reservation that generated code sees, and return the
    /// one before.
    fn replace_reservation(&mut self, next: u64) -> u64 {
        // SAFETY: `state` points to the register file of this burst. The field
        // is accessed without a reference to the rest of it.
        unsafe { std::mem::replace(&mut (*self.state).reservation, next) }
    }

    /// Whether generated code executed an LR and keeps its reservation as the
    /// address and the loaded value.
    pub fn has_open_reservation(&self) -> bool {
        // SAFETY: As in `replace_reservation`.
        matches!(unsafe { (*self.state).reservation }, 4 | 8)
    }

    /// Tell generated code whether the hart has a reservation, which may be one
    /// that the interpreter made. An open one ends.
    pub fn publish_reservation(&mut self) {
        let cpu = self.cpu();
        if let Some(physical) = cpu.reservation {
            // The memory does not take back the pointers of a lone hart, whose
            // own stores to the page have to reach the monitor as well.
            let page = physical & !PAGE_OFFSET;
            match cpu.mem.jit_ram_page_host_ptr(page, false) {
                Some(host_page) => cpu.jit.tlbs.evict_writes(host_page),
                None => cpu.jit.tlbs.flush_writes(),
            }
        }
        let state = cpu.reservation_state();
        self.replace_reservation(state);
    }

    /// End the reservation of the hart or of generated code.
    pub fn clear_reservation(&mut self) {
        self.cpu().clear_reservation();
        self.replace_reservation(0);
    }

    /// Execute the LR of generated code again without its reservation leaving
    /// the runtime. No access of the hart followed the LR, so nothing shows that
    /// it happens only now. A changed value means that another store came
    /// between, which ends the reservation.
    pub fn settle_reservation(&mut self) {
        if !self.has_open_reservation() {
            return;
        }
        // The burst can have ended without a helper call after the change.
        self.follow_status();
        let size = self.replace_reservation(0) as usize;
        // SAFETY: As in `replace_reservation`.
        let (address, value) = unsafe {
            (
                (*self.state).reservation_address,
                (*self.state).reservation_value,
            )
        };
        let address = address & self.address_mask();
        let Ok(mapped) = self.translate(address, Access::Load) else {
            return;
        };
        let mut bytes = [0; 8];
        let memory = &mut self.cpu().mem;
        let read = memory.load_reserved(mapped.physical, &mut bytes[..size]);
        self.drop_revoked_pointers();
        if read.is_err() || u64::from_le_bytes(bytes) != value {
            self.clear_reservation();
            return;
        }
        self.hold_reservation(mapped.physical);
    }

    /// Record a reservation that the memory accepted.
    pub fn hold_reservation(&mut self, physical: u64) {
        self.cpu().reservation = Some(physical);
        self.publish_reservation();
    }

    /// Execute an LR for generated code that can keep the reservation open.
    /// Returns `None` when the runtime has to reserve the address: only RAM that
    /// generated code reads itself holds a value until the SC.
    pub fn open_reservation(&mut self, address: u64, mapped: Mapped, size: usize) -> Option<u64> {
        let page = mapped.physical & !PAGE_OFFSET;
        if !self.fast_tlb || self.cpu().mem.jit_ram_page_host_ptr(page, false).is_none() {
            return None;
        }
        let mut bytes = [0; 8];
        let memory = &self.cpu().mem;
        memory.read(mapped.physical, &mut bytes[..size]).ok()?;
        self.fill_fast_tlb(address, mapped, false);
        if self.cpu().reservation.is_some() {
            self.cpu().clear_reservation();
        }
        let value = u64::from_le_bytes(bytes);
        self.replace_reservation(size as u64);
        // SAFETY: As in `replace_reservation`.
        unsafe {
            (*self.state).reservation_address = address;
            (*self.state).reservation_value = value;
        }
        Some(value)
    }

    /// Publish the translation and privilege of the hart to generated code, and
    /// its address, through which that code accesses privileged CSRs.
    /// Returns whether instruction fetch changed, so that the code after the
    /// current instruction must be looked up again.
    pub fn publish_translation(&mut self) -> bool {
        self.publish_data_translation();
        self.publish_code_epoch();
        let is_observed = self.is_observed();
        let provided_counters = self.provided_counters();
        let changes_modes = self.fast_tlb && !is_observed;
        let takes_calls = changes_modes && self.continues_in_handlers;
        let cpu = self.cpu();
        let context = cpu.fetch_context();
        let privilege = cpu.priv_;
        let counters = |mode| provide_counters(cpu.readable_counters(mode), provided_counters);
        let mode_counters = [
            counters(Priv::User),
            counters(Priv::Supervisor),
            counters(Priv::Machine),
        ];
        // SAFETY: `state` points to the register file of this burst. No
        // reference to it is live in the caller.
        let state = unsafe { &mut *self.state };
        state.hart = self.cpu as usize as u64;
        (state.csr_privilege, state.readable_counters) = if is_observed {
            (0, 0)
        } else {
            (privilege as u64, mode_counters[mode_index(privilege)])
        };
        state.mode_counters = mode_counters;
        state.provided_counters = provided_counters;
        let changed = state.chain_context != context;
        state.chain_context = context;

        let cpu = self.cpu();
        let (satp, rules) = (cpu.satp, cpu.mstatus & ACCESS_RULES);
        let jit = &mut cpu.jit;
        if changes_modes {
            state.space = &raw const *jit.address_space(satp, rules) as usize as u64;
            state.spaces = jit.spaces.table();
        } else {
            let nowhere = &raw const NO_ADDRESS_SPACES as usize as u64;
            (state.space, state.spaces) = (nowhere, nowhere);
        }
        state.machine_fields = if takes_calls {
            jit.spaces.machine_fields(satp, &mut jit.tlbs)
        } else {
            // Every environment call is one for the runtime.
            RiscVModeFields::default()
        };
        state.global_context = jit.spaces.global_context();
        state.fence_fn = if is_observed {
            0
        } else {
            jit_fence as *const () as usize as u64
        };
        changed
    }

    /// Execute an SFENCE.VMA with the operands `address` and `asid`, of which
    /// `None` stands for all. Returns whether the region after it must be looked
    /// up again.
    pub fn fence_translations(&mut self, address: Option<u64>, asid: Option<u16>) -> bool {
        let cpu = self.cpu();
        cpu.jit.fence_translations(address, asid);
        let context = cpu.fetch_context();
        let global_context = cpu.jit.spaces.global_context();
        // SAFETY: As in `note_store`.
        let state = unsafe { &mut *self.state };
        state.global_context = global_context;
        let changed = state.chain_context != context;
        state.chain_context = context;
        changed
    }

    /// Find the region at the PC in the state for a chained exit that the chain
    /// table does not serve. Returns the address of its entry, or 0.
    pub fn resolve_chain(&mut self) -> u64 {
        // SAFETY: `state` points to the register file of this burst. No
        // reference to it is live in the caller.
        let state = unsafe { &mut *self.state };
        if state.retired_count >= state.chain_budget.min(state.retirement_budget) {
            return 0;
        }
        let (pc, vtype, level) = (state.pc, state.vtype, self.level);
        let cpu = self.cpu();
        let context = cpu.fetch_context();
        let entry = cpu.resolve_chain(pc, vtype, context, level);
        // The entry can be the first of a context that the code got with it.
        state.chain_context = cpu.fetch_context();
        state.global_context = cpu.jit.spaces.global_context();
        entry.unwrap_or(0)
    }

    /// Value of `RiscVGuestRegs::provided_counters`.
    fn provided_counters(&self) -> u64 {
        let time = match self.time {
            TimeSource::Hart => RiscVGuestRegs::COUNTER_TIME,
            TimeSource::Memory { .. } => RiscVGuestRegs::COUNTER_TIME_CALL,
            TimeSource::Embedder => 0,
        };
        RiscVGuestRegs::COUNTER_CYCLE | RiscVGuestRegs::COUNTER_INSTRET | time
    }

    /// Account for an instruction in `retired_count` that trapped.
    pub fn note_trapped(&mut self) {
        // SAFETY: `state` points to the register file of this burst. No
        // reference to it is live in the caller.
        let base = unsafe { &mut (*self.state).instret_base };
        *base = base.wrapping_sub(1);
    }

    /// Set the values from which generated code computes the counters. An
    /// instruction reads a cycle count that includes itself.
    pub fn publish_counters(&mut self, instret: u64) {
        let cycle_base = self.base_cycle.wrapping_add(1);
        // SAFETY: `state` points to the register file of this burst. No
        // reference to it is live in the caller.
        let state = unsafe { &mut *self.state };
        state.cycle_base = cycle_base;
        state.instret_base = instret;
    }

    /// Publish the translation of loads and stores. Generated code can change
    /// SUM itself once accesses with the other value have used the fast TLB.
    fn publish_data_translation(&mut self) {
        self.data = self.cpu().active_translation(Access::Load);
        let data = self.data;
        let fields = if self.fast_tlb {
            let cpu = self.cpu();
            let (satp, rules) = (cpu.satp, cpu.mstatus & ACCESS_RULES);
            let jit = &mut cpu.jit;
            jit.spaces.select(data, satp, rules, &mut jit.tlbs)
        } else {
            RiscVModeFields::default()
        };
        // SAFETY: `state` points to the register file of this burst. No
        // reference to it is live in the caller.
        let state = unsafe { &mut *self.state };
        state.read_tlb_ptr = fields.read_tlb_ptr;
        state.write_tlb_ptr = fields.write_tlb_ptr;
        state.other_read_tlb_ptr = fields.other_read_tlb_ptr;
        state.other_write_tlb_ptr = fields.other_write_tlb_ptr;
        state.sum_changed = 0;
    }
}

/// Value of `RiscVGuestRegs::readable_counters` in a mode that may read
/// `counters`, a set of the bits of `mcounteren`. Generated code computes the
/// same after it has changed a counter enable.
fn provide_counters(counters: u64, provided: u64) -> u64 {
    let time = if counters & RiscVGuestRegs::COUNTER_TIME != 0 {
        RiscVGuestRegs::COUNTER_TIME_CALL
    } else {
        0
    };
    (counters | time) & provided
}

/// Position of a mode in `RiscVGuestRegs::mode_counters`.
fn mode_index(mode: Priv) -> usize {
    match mode {
        Priv::User => 0,
        Priv::Supervisor => 1,
        Priv::Machine => 2,
    }
}

/// [`VectorMemory`] over the accesses of [`JitContext`].
pub(super) struct ContextMemory<'a>(pub &'a mut JitContext);

impl VectorMemory for ContextMemory<'_> {
    fn load(&mut self, address: u64, data: &mut [u8]) -> Result<(), Trap> {
        self.0.load(address, data, None)
    }

    fn store(&mut self, address: u64, data: &[u8]) -> Result<(), Trap> {
        self.0.store(address, data, None)
    }
}

fn page_extent(address: u64, remaining: usize) -> usize {
    remaining.min((PAGE_SIZE - (address & PAGE_OFFSET)) as usize)
}
