//! An AArch64 CPU at EL0 in AArch32 state as native code sees it.
//!
//! The registers are those of an [`Armv7Cpu`] that lives as long as the stay in
//! native code. Everything else belongs to the [`AArch64Cpu`]: the translation of
//! EL0, the memory with its monitors, the timers and the exceptions.

use std::sync::atomic::Ordering;

use rax_core::sync::kick_bits;
use rax_model_arm::common::cpu::{ArmError, CpuExit};
use rax_model_arm::decoder::{Condition, DecodedInsn, Mnemonic};

use crate::aarch32::cpu::Armv7Cpu;
use crate::aarch32::jit::system::Outcome;
use crate::aarch32::jit::{
    CodeChanges, DataUse, PAGE_SIZE, RegionEnv, StaleAddresses, Step, TranslationScope,
};
use crate::aarch64::cpu::AArch64Cpu;
use crate::aarch64::memory::mmu::{AddressDescriptor, MemoryType};

/// The offset of an address in its page.
const PAGE_OFFSET: u64 = PAGE_SIZE as u64 - 1;

/// What an instruction left for the exception that it causes.
pub(super) struct CompatExit {
    pub(super) result: Result<CpuExit, ArmError>,
    /// The level at which a translation failed.
    fault_level: u8,
}

/// See the module documentation.
pub(super) struct CompatEnv<'a> {
    cpu: &'a mut AArch64Cpu,
    state: &'a mut Armv7Cpu,
    /// How the last instruction ended the stay, if it did.
    exit: Option<CompatExit>,
    /// Whether the instruction behind `exit` has been accounted for as if it had
    /// completed.
    is_overcounted: bool,
    /// Whether other CPUs or threads can access the memory.
    is_shared: bool,
    /// Whether native code may use the pointers for stores now.
    stores_directly: bool,
    /// The deadlines that the length of the stay was computed from.
    timers: [u64; 5],
    scope: TranslationScope,
}

impl<'a> CompatEnv<'a> {
    pub(super) fn new(cpu: &'a mut AArch64Cpu, state: &'a mut Armv7Cpu) -> Self {
        CompatEnv {
            exit: None,
            is_overcounted: false,
            is_shared: cpu.jit_has_peers(),
            stores_directly: false,
            timers: cpu.timer_controls(),
            scope: TranslationScope::default(),
            cpu,
            state,
        }
    }

    /// The exit or the error of the last instruction, if it had one. The CPU has
    /// the fault level for it.
    pub(super) fn take_exit(&mut self) -> Option<Result<CpuExit, ArmError>> {
        let exit = self.exit.take()?;
        self.cpu
            .last_fault_level
            .store(exit.fault_level, Ordering::Relaxed);
        Some(exit.result)
    }

    /// Account for instructions that have completed.
    fn count(&mut self, instructions: u64) {
        let cpu = &mut *self.cpu;
        cpu.insn_count = cpu.insn_count.wrapping_add(instructions);
        cpu.cycle_count = cpu.cycle_count.wrapping_add(instructions);
        if let Some(clock) = &mut cpu.jit.burst_clock {
            clock.attempts += instructions;
        }
    }

    /// Execute the instruction at the PC, whose decoding is `insn` if it is known,
    /// without accounting for it.
    fn execute(&mut self, insn: Option<&DecodedInsn>) -> Result<CpuExit, ArmError> {
        let cpu = &mut *self.cpu;
        let (pc, thumb) = (self.state.regs[15], self.state.cpsr.t);
        // The translation and the exception depend on these.
        cpu.commit_aarch32_status(self.state);
        cpu.jit.exit_pc = u64::from(pc);
        cpu.begin_aarch32_instruction();
        let fetched;
        let insn = match insn {
            Some(insn) => {
                cpu.last_instruction_size = insn.size;
                insn
            }
            None => {
                fetched = cpu.decode_aarch32_instruction(pc, thumb)?;
                &fetched
            }
        };
        cpu.jit_count(|stats| stats.count_compat_word(thumb, insn.raw));
        if AArch64Cpu::lacks_aarch32_instruction(insn) {
            return Err(ArmError::UndefinedInstruction(insn.raw));
        }
        cpu.execute_aarch32_in_place(self.state, insn)
    }

    /// End the stay with the call of the instruction at the PC if that is an SVC without
    /// a condition. It reads no timer and changes nothing but the PC.
    fn call_supervisor(&mut self, insn: &DecodedInsn) -> bool {
        let status = &self.state.cpsr;
        let is_conditional = status.t && status.in_it_block()
            || insn
                .cond
                .is_some_and(|condition| condition != Condition::AL);
        if insn.mnemonic != Mnemonic::SVC || is_conditional {
            return false;
        }
        let immediate = if status.t {
            insn.raw & 0xff
        } else {
            insn.raw & 0x00ff_ffff
        };
        let (cpu, state) = (&mut *self.cpu, &mut *self.state);
        cpu.jit_count(|stats| stats.count_compat_word(state.cpsr.t, insn.raw));
        cpu.jit.exit_pc = u64::from(state.regs[15]);
        cpu.begin_aarch32_instruction();
        cpu.last_instruction_size = insn.size;
        state.regs[15] = state.regs[15].wrapping_add(u32::from(insn.size));
        let _ = self.leave(Ok(CpuExit::Svc(immediate)));
        true
    }

    /// End the stay with `result`.
    fn leave(&mut self, result: Result<CpuExit, ArmError>) -> Step {
        self.exit = Some(CompatExit {
            result,
            fault_level: self.cpu.last_fault_level.load(Ordering::Relaxed),
        });
        Step::Stop
    }

    /// Interpret the instruction at the PC at its time.
    fn interpret(&mut self, insn: Option<&DecodedInsn>) -> Step {
        if let Err(error) = self.cpu.synchronize_burst_clock(0) {
            return self.leave(Err(error));
        }
        let result = self.execute(insn);
        match result {
            Ok(CpuExit::Continue) => {
                self.count(1);
                self.cpu.tlb_insert_missed_pages();
                self.step_after_effects()
            }
            Ok(exit) => {
                self.count(1);
                self.leave(Ok(exit))
            }
            Err(error) => self.leave(Err(error)),
        }
    }

    /// Whether native code can go on after an instruction that can have reached a
    /// device, a timer or the event register.
    fn step_after_effects(&mut self) -> Step {
        let cpu = &mut *self.cpu;
        let waits = cpu.wfi || cpu.wfe || cpu.halted;
        if waits || cpu.timer_controls() != self.timers || cpu.jit_poll_interrupts() {
            Step::Stop
        } else {
            Step::Continue
        }
    }

    /// The mapping of the guest page at `page`, whose identity has no offset. The
    /// query leaves nothing behind for an exception.
    fn translate(
        &mut self,
        page: u32,
        is_write: bool,
        is_execute: bool,
    ) -> Option<AddressDescriptor> {
        let cpu = &mut *self.cpu;
        if !cpu.may_use_caches() {
            return None;
        }
        let level = cpu.last_fault_level.load(Ordering::Relaxed);
        let tag = cpu.tbi_tag.load(Ordering::Relaxed);
        let is_privileged = cpu.current_el > 0;
        let mapping = cpu.translate_address_span(page.into(), is_write, is_execute, is_privileged);
        cpu.last_fault_level.store(level, Ordering::Relaxed);
        cpu.tbi_tag.store(tag, Ordering::Relaxed);
        let (mapping, size) = mapping.ok()?;
        cpu.jit.compat_notes.note_block(size);
        self.scope = TranslationScope {
            is_page: size == PAGE_SIZE as u64,
            global_domain: None,
        };
        (mapping.pa & PAGE_OFFSET == 0).then_some(mapping)
    }

    /// The physical address of the guest page at `page`, if accesses with `usage`
    /// can reach it and it is Normal memory.
    fn data(&mut self, page: u32, usage: DataUse) -> Option<u64> {
        let mapping = self.translate(page, usage.is_store, false)?;
        let is_device = matches!(mapping.attributes.mem_type, MemoryType::Device(_));
        (!is_device).then_some(mapping.pa)
    }

    /// Whether stores to the physical page `pa`, which is at `page`, have to reach
    /// the memory system. Every few questions try to end that.
    fn observes_stores(&mut self, page: u32, pa: u64) -> bool {
        const QUESTIONS_PER_PAGE: u32 = 64;

        if self.cpu.observes_stores(pa) {
            self.cpu.jit.repeated_misses += 1;
            if self.cpu.jit.repeated_misses >= QUESTIONS_PER_PAGE {
                self.cpu.jit.repeated_misses = 0;
                self.cpu.jit_readmit_stores(page.into());
            }
        }
        self.cpu.observes_stores(pa)
    }

    /// The `size` bytes of `value` as they are in the memory, where eight bytes are
    /// two words and the one at the lower address is in the lower half.
    fn bytes_of(&self, value: u64, size: u8) -> [u8; 8] {
        if !self.state.has_big_endian_data() {
            return value.to_le_bytes();
        }
        match size {
            1 => value.to_le_bytes(),
            2 => u64::from((value as u16).swap_bytes()).to_le_bytes(),
            4 => u64::from((value as u32).swap_bytes()).to_le_bytes(),
            _ => value.rotate_left(32).to_be_bytes(),
        }
    }

    /// Store `value` exclusively if the memory still holds `expected`, see
    /// [`RegionEnv::store_if_unchanged`].
    fn compare_and_store(
        &mut self,
        address: u32,
        size: u8,
        expected: u64,
        value: u64,
    ) -> Result<bool, ArmError> {
        let length = usize::from(size);
        let expected = self.bytes_of(expected, size);
        let value = self.bytes_of(value, size);
        // The reservation starts now instead of with the load. Nothing happened in
        // between if the value is still the same.
        let current = self.cpu.read_exclusive(address.into(), length)?;
        if current != expected[..length] {
            return Ok(false);
        }
        let pa = self.cpu.translate_address(address.into(), true, false)?;
        let is_stored = self.cpu.memory.write_exclusive(pa, &value[..length])?;
        if is_stored {
            self.cpu.note_physical_write(pa, length);
        }
        Ok(is_stored)
    }
}

impl Drop for CompatEnv<'_> {
    fn drop(&mut self) {
        self.end_access();
    }
}

impl RegionEnv for CompatEnv<'_> {
    fn cpu(&mut self) -> &mut Armv7Cpu {
        self.state
    }

    fn step(&mut self) -> Step {
        self.interpret(None)
    }

    fn step_decoded(&mut self, insn: &DecodedInsn) -> Step {
        self.interpret(Some(insn))
    }

    /// Executes what depends on no time and calls no other exception level. The
    /// fault of an access ends the stay here, because a second attempt of an
    /// exclusive store would find no reservation.
    fn execute_system(&mut self, insn: &DecodedInsn) -> Outcome {
        if self.call_supervisor(insn) {
            return Outcome::Ended;
        }
        if has_outside_effects(insn) {
            return Outcome::Incomplete;
        }
        match self.execute(Some(insn)) {
            Ok(CpuExit::Continue) => {
                self.cpu.tlb_insert_missed_pages();
                Outcome::Complete
            }
            result => {
                self.is_overcounted = result.is_err();
                let _ = self.leave(result);
                Outcome::Ended
            }
        }
    }

    fn retire(&mut self, instructions: u32) {
        let overcounted = u32::from(std::mem::take(&mut self.is_overcounted));
        self.count(u64::from(instructions - overcounted));
    }

    fn code_identity(&mut self, page: u32) -> Option<u64> {
        let pa = self.translate(page, false, true)?.pa;
        let mut byte = [0];
        let is_ram = self.cpu.memory.jit_ram_snapshot(pa, &mut byte);
        is_ram.then_some(pa)
    }

    fn code_page(&mut self, page: u32, bytes: &mut [u8; PAGE_SIZE]) -> Option<u64> {
        let pa = self.translate(page, false, true)?.pa;
        self.cpu.memory.jit_ram_snapshot(pa, bytes).then_some(pa)
    }

    fn ram_page(&mut self, page: u32, usage: DataUse) -> Option<*mut u8> {
        let pa = self.data(page, usage)?;
        if !self.cpu.jit_compat_tlb_allowed() {
            return None;
        }
        let is_refused =
            usage.is_store && (self.cpu.jit_has_code_of(pa) || self.observes_stores(page, pa));
        if is_refused {
            return None;
        }
        // Atomic operations need the alignment that the guest address has.
        self.cpu
            .memory
            .jit_ram_page_host_ptr(pa, usage.is_store)
            .filter(|host| host.addr() as u64 & PAGE_OFFSET == 0)
    }

    fn is_ram(&mut self, page: u32, usage: DataUse) -> bool {
        self.data(page, usage)
            .is_some_and(|pa| self.cpu.memory.jit_ram_page_host_ptr(pa, false).is_some())
    }

    fn last_translation(&self) -> TranslationScope {
        self.scope
    }

    fn code_changes(&mut self) -> CodeChanges {
        let (changes, is_watch_new) = self.cpu.jit.compat_notes.take_changes();
        if is_watch_new {
            self.cpu.jit.forget_stores();
        }
        changes
    }

    fn track_code(&mut self, identity: u64) {
        if self.cpu.jit.compat_notes.watch(identity) {
            self.cpu.jit.forget_stores();
        }
    }

    fn untrack_code(&mut self, identity: u64) {
        self.cpu.jit.compat_notes.forget_page(identity);
    }

    fn is_interrupted(&mut self) -> bool {
        self.cpu.kick.is_pending()
    }

    fn has_instruction(&mut self, insn: &DecodedInsn) -> bool {
        !AArch64Cpu::lacks_aarch32_instruction(insn)
    }

    fn exclusive_address(&mut self) -> Option<u32> {
        self.cpu.aarch32_monitor.address
    }

    fn open_exclusive(&mut self, address: u32, size: u8) {
        let loaded = self.cpu.read_exclusive(address.into(), size.into());
        if loaded.is_ok() {
            self.cpu.aarch32_monitor.mark_exclusive(address, size);
        }
        self.cpu.jit_drop_revoked_stores();
    }

    fn close_exclusive(&mut self) {
        self.cpu.clear_exclusive_monitor();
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
        let level = self.cpu.last_fault_level.load(Ordering::Relaxed);
        let result = self.compare_and_store(address, size, expected, value);
        self.cpu.last_fault_level.store(level, Ordering::Relaxed);
        self.close_exclusive();
        if result.is_err() {
            // The interpreter reports the fault of the store.
            self.open_exclusive(address, size);
        }
        result.ok()
    }

    fn begin_access(&mut self) -> StaleAddresses {
        let cpu = &mut *self.cpu;
        if !self.stores_directly {
            self.stores_directly = true;
            // The start obeys every request so far.
            cpu.kick.take(kick_bits::STORES);
            if cpu.memory.begin_direct_stores(&cpu.kick) {
                cpu.jit.forget_stores();
            }
        }
        cpu.jit_drop_revoked_stores();
        let notes = &mut cpu.jit.compat_notes;
        let stale = notes.take_stale_pointers();
        if notes.has_ended() {
            // Another CPU has ended them while this one waited for it. That includes
            // the pointers.
            let _ = notes.take_ended();
            return StaleAddresses::Translations;
        }
        stale
    }

    fn end_access(&mut self) {
        if std::mem::take(&mut self.stores_directly) {
            self.cpu.memory.end_direct_stores();
        }
    }
}

/// Whether the instruction can do more than change registers and access memory:
/// call another exception level, wait, or use a register outside of the core.
fn has_outside_effects(insn: &DecodedInsn) -> bool {
    matches!(
        insn.mnemonic,
        Mnemonic::SVC
            | Mnemonic::HVC
            | Mnemonic::SMC
            | Mnemonic::BKPT
            | Mnemonic::WFI
            | Mnemonic::WFE
            | Mnemonic::SEV
            | Mnemonic::SEVL
            | Mnemonic::MRC
            | Mnemonic::MCR
            | Mnemonic::MRC2
            | Mnemonic::MCR2
            | Mnemonic::MRRC
            | Mnemonic::MCRR
            | Mnemonic::LDC
            | Mnemonic::STC
    )
}
