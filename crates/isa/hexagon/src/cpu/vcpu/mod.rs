//! The architecture-neutral [`VCpu`] interface of the Hexagon vCPU.

use super::*;
use crate::fp::programmed_enables;
use rax_contracts::retirement::ErrorRetirement;
use rax_contracts::{RetirementRun, RetirementStop, budget};
use rax_core::sync::kick_bits;
use rax_core::timing;

/// Packets per `run` batch before the vCPU yields to its caller.
const RUN_BATCH_PACKETS: u64 = 100_000;

/// The same for a thread whose peers can wait for the same host thread.
const THREAD_BATCH_PACKETS: u64 = 4096;

/// Smaller budgets step single packets. The preparation of a run with native
/// regions costs more than it saves them.
const REGION_BUDGET: u64 = 4;

/// Packets of `step_insns` before the vCPU looks for requests of other
/// threads.
const KICK_PACKETS: u64 = 1 << 14;

impl HexagonVcpu {
    fn require_hvm_context(&self, present: bool) -> Result<()> {
        if self.hardware.is_some() && !present {
            return Err(Error::InvalidConfig(
                "Hexagon hardware checkpoint lacks its system registers".into(),
            ));
        }
        if self.hvm.is_some() && !present {
            return Err(Error::InvalidConfig(
                "Hexagon HVM checkpoint lacks its address space".into(),
            ));
        }
        Ok(())
    }

    /// Executes (or resumes) one packet, counting it once it commits. A packet
    /// suspended at an MMIO exit commits when it is resumed and completes.
    pub(crate) fn step_counted(&mut self) -> Result<Option<VcpuExit>> {
        #[cfg(feature = "debug")]
        if self.effects.initial.is_none()
            && self.hardware.is_none()
            && self.debugger.breakpoints.contains(&self.regs.pc())
        {
            return Ok(Some(VcpuExit::GdbBreakpoint {
                addr: u64::from(self.regs.pc()),
            }));
        }
        #[cfg(feature = "debug")]
        let previous = self.packets;
        let exit = if self.hardware.is_some() {
            self.step_hardware()
        } else if self.hvm.is_some() {
            self.step_hvm()
        } else {
            self.step_packet_atomic()
        }?;
        #[cfg(feature = "debug")]
        if exit.is_none() && self.debugger.stepping && previous != self.packets {
            return Ok(Some(VcpuExit::GdbStep));
        }
        Ok(exit)
    }

    /// Prepare for `advance`, which stops in front of the packets in the stop
    /// ranges and of the one at `until`. Memory and state may have changed
    /// since the last call.
    fn begin_run(&mut self, until: Option<u64>) {
        #[cfg(all(
            feature = "smir-jit",
            any(target_arch = "x86_64", target_arch = "aarch64")
        ))]
        {
            self.begin_regions();
            let until = until.and_then(|pc| u32::try_from(pc).ok());
            let ranges = Arc::clone(&self.stop_ranges);
            self.stop_regions_at(&ranges, until);
        }
        #[cfg(not(all(
            feature = "smir-jit",
            any(target_arch = "x86_64", target_arch = "aarch64")
        )))]
        let _ = until;
    }

    /// Attempt between one and `limit` packets. Returns their number, which
    /// includes packets that entered an exception instead of retiring.
    fn advance(&mut self, limit: u64) -> Result<(u64, Option<VcpuExit>)> {
        #[cfg(all(
            feature = "smir-jit",
            any(target_arch = "x86_64", target_arch = "aarch64")
        ))]
        return self.step_regions(limit);
        #[cfg(not(all(
            feature = "smir-jit",
            any(target_arch = "x86_64", target_arch = "aarch64")
        )))]
        {
            let _ = limit;
            Ok((1, self.step_counted()?))
        }
    }

    /// The part of `step_insns` that can use regions. The packet at the
    /// current address executes unless it is the one at `until`.
    fn step_batch(
        &mut self,
        budget: u64,
        until: Option<u64>,
        attempted: &mut u64,
    ) -> Result<Option<VcpuExit>> {
        let mut left = budget;
        while left != 0 {
            *attempted = self.current_pc();
            let is_stop = left != budget && self.stop_ranges.contains(*attempted);
            if is_stop || until == Some(*attempted) {
                break;
            }
            // The regions look for changed code and translations themselves.
            // All other requests end the batch.
            if left != budget && self.kick.peek() & !kick_bits::RUN_NOTIFICATIONS != 0 {
                break;
            }
            let result = self.advance(left.min(KICK_PACKETS));
            #[cfg(all(
                feature = "smir-jit",
                any(target_arch = "x86_64", target_arch = "aarch64")
            ))]
            {
                *attempted = self.attempted_pc().into();
            }
            let (packets, exit) = result?;
            if exit.is_some() {
                return Ok(exit);
            }
            left -= packets;
        }
        Ok(None)
    }
}

impl VCpu for HexagonVcpu {
    fn kick_handle(&self) -> Option<std::sync::Arc<rax_core::sync::VcpuKick>> {
        Some(self.kick_handle())
    }

    #[cfg(feature = "debug")]
    fn set_single_step(&mut self, enabled: bool) {
        self.debugger.stepping = enabled;
    }
    #[cfg(feature = "debug")]
    fn is_single_step(&self) -> bool {
        self.debugger.stepping
    }
    #[cfg(feature = "debug")]
    fn set_debugger_active(&mut self, active: bool) {
        self.debugger.attached = active;
    }
    #[cfg(feature = "debug")]
    fn debugger_controls(&self) -> Option<rax_contracts::DebuggerControls> {
        Some(self.debugger.controls())
    }
    #[cfg(feature = "debug")]
    fn bind_debugger_controls(&mut self, controls: &rax_contracts::DebuggerControls) -> Result<()> {
        self.debugger.bind(controls)
    }
    #[cfg(feature = "debug")]
    fn supports_debug_breakpoints(&self) -> bool {
        true
    }
    #[cfg(feature = "debug")]
    fn set_debug_breakpoint(&mut self, addr: u64) -> Result<()> {
        self.debugger
            .breakpoints
            .insert(debugger::DebugState::address(addr)?);
        Ok(())
    }
    #[cfg(feature = "debug")]
    fn clear_debug_breakpoint(&mut self, addr: u64) -> Result<()> {
        self.debugger
            .breakpoints
            .remove(&debugger::DebugState::address(addr)?);
        Ok(())
    }

    fn can_inject_interrupt(&self) -> bool {
        self.hvm_interrupt_window() | self.hardware_interrupt_window() != 0
    }

    fn inject_interrupt(&mut self, vector: u8) -> Result<bool> {
        let mask = 1u32.checked_shl(u32::from(vector)).unwrap_or(0);
        if self.hardware.is_some() {
            return Ok(self.hardware_interrupt_window() & mask != 0
                && self.post_hardware_interrupt(vector));
        }
        Ok(self.hvm_interrupt_window() & mask != 0 && self.post_hvm_interrupt(vector))
    }

    fn required_private_checkpoint_kind(&self) -> Option<u32> {
        Some(rax_contracts::backend_context::HEXAGON_CONTEXT)
    }
    fn capture_backend_context(
        &self,
    ) -> Result<Option<rax_contracts::backend_context::BackendContext>> {
        self.capture_private(false).map(Some)
    }
    fn capture_backend_context_in_scope(
        &self,
        scope: &rax_checkpoint::CheckpointPublication<'_>,
    ) -> Result<Option<rax_contracts::backend_context::BackendContext>> {
        self.capture_with_reservation(scope.capture_reservation(&self.monitor)?)
            .map(Some)
    }
    fn capture_backend_context_for_remap(
        &self,
    ) -> Result<Option<rax_contracts::backend_context::BackendContext>> {
        self.capture_private(true).map(Some)
    }
    fn capture_backend_context_for_mapping(
        &self,
        memory: &GuestMemoryMmap,
    ) -> Result<Option<rax_contracts::backend_context::BackendContext>> {
        let right = self
            .monitor
            .get()
            .filter(|&r| self.monitor.same_backing(memory, r));
        self.capture_with_reservation(right).map(Some)
    }

    fn mapping_reservation(&self) -> Option<rax_memory::reservations::MappingReservation> {
        Some(self.monitor.mapping_witness())
    }

    fn reconcile_mapping_reservation(
        &mut self,
        source: &rax_memory::reservations::MappingReservation,
    ) -> Result<()> {
        // A store between capture and reconstruction invalidates the source.
        // Rechecking under the allocation locks prevents resurrecting its LL.
        self.monitor.retain_from(source);
        Ok(())
    }

    fn validate_checkpoint_context(
        &self,
        state: &CpuState,
        emulator: &rax_state::x86_64::emulator::EmulatorState,
        context: Option<&rax_contracts::backend_context::BackendContext>,
    ) -> Result<()> {
        self.validate_checkpoint_state(state, emulator)?;
        self.require_hvm_context(context.is_some())?;
        if let Some(raw) = context {
            self.prepare_private(state, emulator, raw)?;
        }
        Ok(())
    }
    fn prepare_checkpoint_replacement(
        &self,
        state: &CpuState,
        emulator: &rax_state::x86_64::emulator::EmulatorState,
        context: Option<&rax_contracts::backend_context::BackendContext>,
        _resources: &rax_checkpoint::resources::PreparedResources,
    ) -> Result<Option<Box<dyn VCpu>>> {
        self.validate_checkpoint_state(state, emulator)?;
        self.require_hvm_context(context.is_some())?;
        context
            .map(|raw| {
                self.prepare_private(state, emulator, raw)
                    .map(|c| Box::new(c) as Box<dyn VCpu>)
            })
            .transpose()
    }
    fn prepare_checkpoint_publication<'scope, 'bindings>(
        &mut self,
        scope: &'scope rax_checkpoint::CheckpointPublication<'bindings>,
    ) -> Result<rax_checkpoint::CpuPublication<'scope, 'bindings>> {
        if let Some(core) = &self.core {
            let shared = scope.hexagon_core(core);
            if !shared.matches(self.hardware().expect("Monitor thread"))? {
                return Err(Error::InvalidConfig(
                    "inconsistent Hexagon shared core records".into(),
                ));
            }
            self.core = Some(shared.clone().into());
        }
        self.publication(scope)
    }
    fn restore_checkpoint_context(
        &mut self,
        state: &CpuState,
        emulator: &rax_state::x86_64::emulator::EmulatorState,
        context: Option<&rax_contracts::backend_context::BackendContext>,
    ) -> Result<()> {
        self.validate_checkpoint_state(state, emulator)?;
        self.require_hvm_context(context.is_some())?;
        match context {
            Some(raw) => self.restore_private(state, emulator, raw),
            None => {
                self.set_state(state)?;
                self.set_emulator_state(emulator)
            }
        }
    }
    fn run(&mut self) -> Result<VcpuExit> {
        self.finish_publication()?;
        if self.halted {
            return Ok(VcpuExit::Hlt);
        }
        // A short time slice lets a polling coordinator yield to workers.
        let batch = if self.core.is_some() {
            THREAD_BATCH_PACKETS
        } else {
            RUN_BATCH_PACKETS
        };
        self.begin_run(None);
        let mut left = batch;
        while left != 0 {
            let (packets, exit) = self.advance(left)?;
            if let Some(exit) = exit {
                return Ok(exit);
            }
            left -= packets;
        }
        // The end of a batch: yield as the other software vCPUs do. The VMM
        // loop treats `Hlt` as an idle point and runs the vCPU again.
        Ok(VcpuExit::Hlt)
    }

    /// Exceptions count as attempts, so a packet that faults forever cannot
    /// keep the caller waiting. The clock of the VM has the time of all
    /// earlier packets when an access to a device returns to the caller.
    fn run_retirement_budget(&mut self, budget: u64) -> Result<RetirementRun> {
        if budget < REGION_BUDGET {
            return budget::run(self, budget, ErrorRetirement::NoRetirement);
        }
        let stopped = |retired, stop| Ok(RetirementRun { retired, stop });
        if let Err(error) = self.finish_publication() {
            return stopped(0, RetirementStop::Fault(error));
        }
        if self.halted {
            return stopped(0, RetirementStop::Exit(VcpuExit::Hlt));
        }
        self.begin_run(None);
        let mut attempts = 0;
        let mut retired = 0;
        while attempts < budget {
            let before = self.packets;
            let result = self.advance(budget - attempts);
            let completed = self.packets.wrapping_sub(before);
            timing::record_retirement(completed);
            retired += completed;
            match result {
                Err(error) => return stopped(retired, RetirementStop::Fault(error)),
                Ok((_, Some(exit))) => return stopped(retired, RetirementStop::Exit(exit)),
                Ok((packets, None)) => attempts += packets,
            }
        }
        if retired < budget {
            stopped(retired, RetirementStop::StateChange)
        } else {
            stopped(retired, RetirementStop::BudgetExhausted)
        }
    }

    fn step_insn(&mut self) -> Result<Option<VcpuExit>> {
        self.finish_publication()?;
        if self.halted {
            return Ok(Some(VcpuExit::Hlt));
        }
        self.step_counted()
    }

    fn step_insns(
        &mut self,
        budget: u64,
        until: Option<u64>,
        attempted: &mut u64,
    ) -> Result<Option<VcpuExit>> {
        *attempted = self.current_pc();
        if budget == 0 || until == Some(*attempted) {
            return Ok(None);
        }
        self.finish_publication()?;
        if self.halted {
            return Ok(Some(VcpuExit::Hlt));
        }
        if budget < REGION_BUDGET {
            for step in 0..budget {
                *attempted = self.current_pc();
                let is_stop = step != 0 && self.stop_ranges.contains(*attempted);
                if is_stop || until == Some(*attempted) {
                    break;
                }
                if let Some(exit) = self.step_counted()? {
                    return Ok(Some(exit));
                }
            }
            return Ok(None);
        }
        self.begin_run(until);
        self.step_batch(budget, until, attempted)
    }

    fn set_stop_ranges(&mut self, stops: &Arc<StopRanges>) -> bool {
        self.stop_ranges = Arc::clone(stops);
        true
    }

    /// One step is one VLIW packet.
    fn supports_stepping(&self) -> bool {
        true
    }

    fn attempt_log(&mut self) -> Option<&mut AttemptLog> {
        Some(&mut self.attempts)
    }

    fn current_pc(&self) -> u64 {
        u64::from(self.old_regs().pc())
    }

    fn set_current_pc(&mut self, pc: u64) -> Result<()> {
        let pc = pc as u32;
        if self.effects.initial.is_some() {
            if self.old_regs().pc() != pc {
                return Err(Error::InvalidConfig(
                    "Hexagon PC changes require a packet boundary".into(),
                ));
            }
            return Ok(());
        }
        self.set_pc(pc);
        Ok(())
    }

    fn wake(&mut self) {
        self.halted = false;
        if self.hardware.is_some() && self.effects.initial.is_none() {
            let _ = self.at_core_boundary(|cpu| {
                cpu.hardware
                    .as_deref_mut()
                    .expect("hardware wake")
                    .resume_thread();
            });
        }
        if let Some(vm) = &mut self.hvm {
            // An explicit monitor restart does not claim an interrupt.
            vm.interrupts.waiting = false;
        }
    }

    /// Packets committed.
    fn instruction_count(&self) -> u64 {
        self.packets
    }

    fn get_state(&self) -> Result<CpuState> {
        let mut registers = self.old_regs().clone();
        if let Some(core) = &self.core
            && self.effects.initial.is_none()
        {
            let shared = core.try_lock()?;
            shared.project_clocks(&mut registers.c);
            let index = self.hardware().expect("Monitor thread").vector_index();
            shared.select_vectors(index, &mut registers);
        }
        Ok(CpuState::hexagon(registers))
    }

    fn set_state(&mut self, state: &CpuState) -> Result<()> {
        let state = match state {
            CpuState::Hexagon(state) => state,
            _ => {
                return Err(Error::Emulator(
                    "expected hexagon state for hexagon vCPU".to_string(),
                ));
            }
        };
        self.seed_hardware_state(&state.regs)?;
        self.discard_packet();
        self.monitor.clear();
        self.fp_trap_enables = None;
        self.clocks.reseed();
        self.regs = state.regs.clone();
        Ok(())
    }

    fn update_state(&mut self, state: &CpuState) -> Result<()> {
        let CpuState::Hexagon(state) = state else {
            return Err(Error::Emulator(
                "expected hexagon state for hexagon vCPU".into(),
            ));
        };
        if self.effects.initial.is_some() {
            let encode = |value: &HexagonRegisters| {
                rax_core::codec::serialize(value)
                    .map_err(|e| Error::InvalidConfig(format!("Hexagon register overlay: {e}")))
            };
            if encode(self.old_regs())? != encode(&state.regs)? {
                return Err(Error::InvalidConfig(
                    "Hexagon register changes require a packet boundary".into(),
                ));
            }
            return Ok(());
        }
        self.seed_hardware_state(&state.regs)?;
        if self.regs.c[14..16] != state.regs.c[14..16] {
            self.clocks.reseed();
        }
        // Public register edits retain counters and a still-live reservation.
        // An external edit to the enable mask takes effect immediately.
        // Leave an outstanding guest write alone on unrelated overlays.
        if programmed_enables(self.regs.usr()) != programmed_enables(state.regs.usr()) {
            self.fp_trap_enables = None;
        }
        self.regs = state.regs.clone();
        Ok(())
    }

    fn complete_io_in(&mut self, data: &[u8]) {
        if let Some(pending) = self.pending_mmio.as_ref() {
            let val = match pending.size {
                1 if data.len() >= 1 => {
                    let raw = data[0] as u32;
                    if pending.signed {
                        (raw as i8 as i32) as u32
                    } else {
                        raw
                    }
                }
                2 if data.len() >= 2 => {
                    let raw = match self.endian {
                        Endianness::Little => u16::from_le_bytes([data[0], data[1]]) as u32,
                        Endianness::Big => u16::from_be_bytes([data[0], data[1]]) as u32,
                    };
                    if pending.signed {
                        (raw as i16 as i32) as u32
                    } else {
                        raw
                    }
                }
                4 if data.len() >= 4 => match self.endian {
                    Endianness::Little => u32::from_le_bytes([data[0], data[1], data[2], data[3]]),
                    Endianness::Big => u32::from_be_bytes([data[0], data[1], data[2], data[3]]),
                },
                _ => return,
            };

            let pending = self.pending_mmio.take().unwrap();
            if let Some(packet) = self.pending_packet.as_mut() {
                packet.new_r[pending.dst as usize] = Some(val);
            } else {
                self.regs.r[pending.dst as usize] = val;
            }
        }
    }

    fn id(&self) -> u32 {
        self.id
    }
}

#[cfg(test)]
mod tests;
