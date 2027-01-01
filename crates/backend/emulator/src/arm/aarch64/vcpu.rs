//! Architecture-neutral vCPU operations over the AArch64 software adapter.

use super::*;
use rax_contracts::CpuPowerRequest;
use rax_core::attempt::{Domain, Frame};
use rax_model_arm::common::features::ArmFeatures;

impl Aarch64Vcpu {
    /// Fast wall-clock system path: sync PL011->GIC once per quantum instead
    /// of once per instruction, and unlock `step_system_accelerated` for both
    /// UP and SMP clusters (a `DSB` waits until the peers have applied the
    /// `TLBI` and `IC` operations before it). Retired-clock, user-mode, fault-exit,
    /// and memory-recording paths retain exact instruction-granular stepping.
    fn runs_fast_slices(&self, budget: u64) -> bool {
        budget > 1
            && self.user.is_none()
            && !self.fault_exits
            && !self.recorder.enabled.load(Ordering::Relaxed)
            && trace_reg().is_none()
            && watch_addr().is_none()
            && self
                .cpu
                .system_counter_state()
                .is_none_or(|state| state.mode == rax_core::timing::ClockMode::Wall)
    }

    pub(super) fn stopped_exit(&self) -> Option<VcpuExit> {
        if self
            .cluster
            .as_ref()
            .is_some_and(|cluster| cluster.shutdown())
        {
            return Some(VcpuExit::Shutdown);
        }
        if self.powered_off {
            return Some(VcpuExit::Hlt);
        }
        self.shutdown.then_some(VcpuExit::Shutdown)
    }

    /// Record all accesses, those in `watch`, or none.
    fn observe_memory(&mut self, enabled: bool, watch: Option<Arc<MemWatch>>) {
        if self.recorder.watch().is_some() {
            self.cpu.kick().take(WATCHED_ACCESS);
        }
        if self.recorder.set(enabled, watch) {
            // Accesses through a cached translation do not reach the recorder.
            self.cpu.invalidate_cached_translations();
        }
    }

    pub(super) fn publish_terminal_exit(&mut self) -> Result<()> {
        if let Some(cluster) = &self.cluster {
            cluster.set_shutdown(true)?;
        } else {
            self.shutdown = true;
        }
        Ok(())
    }

    fn psci_suspended(&self) -> bool {
        self.cluster
            .as_ref()
            .is_some_and(|cluster| cluster.cpu_suspended(self.id))
    }

    pub fn resume_psci_if_ready(&mut self) -> Result<bool> {
        let Some(cluster) = &self.cluster else {
            return Ok(true);
        };
        let cpu = &mut self.cpu;
        cluster.resume_cpu_if_ready(self.id, |resume| {
            let emulation = |error: ArmError| Error::Emulator(error.to_string());
            if !cpu.poll_psci_powerdown_wakeup().map_err(emulation)? {
                return Ok(false);
            }
            cpu.resume_psci_powerdown(
                resume.entry,
                resume.context,
                resume.pstate,
                resume.big_endian,
            )
            .map_err(emulation)?;
            Ok(true)
        })
    }

    fn install_psci_entry(
        &mut self,
        entry: u64,
        context: u64,
        pstate: u64,
        acknowledge: bool,
    ) -> Result<()> {
        let cluster = self.cluster.clone();
        let request = acknowledge.then_some(CpuPowerRequest::Start {
            cpu_id: self.id,
            entry,
            context,
            pstate,
        });
        let mut install = || {
            self.cpu
                .enter_psci(entry, context, pstate)
                .map_err(|e| Error::Emulator(e.to_string()))?;
            self.powered_off = false;
            self.shutdown = false;
            self.insn_count.store(0, Ordering::Relaxed);
            Ok(())
        };
        match cluster {
            Some(cluster) => cluster.install_cpu_start(request, install),
            None if acknowledge => Err(Error::InvalidConfig(
                "coordinated PSCI startup requires an AArch64 cluster".into(),
            )),
            None => install(),
        }
    }
}

impl VCpu for Aarch64Vcpu {
    fn kick_handle(&self) -> Option<std::sync::Arc<rax_core::sync::VcpuKick>> {
        Some(self.cpu.kick().clone())
    }

    fn poll_vm_clock(&mut self) -> Result<()> {
        self.ensure_checkpoint_active()?;
        self.cpu
            .poll_system_counter()
            .map_err(|error| Error::Emulator(error.to_string()))
    }

    fn clock_idle(&self) -> Result<rax_contracts::ClockIdle> {
        if self.stopped_exit().is_some() || self.user.is_some() {
            return Ok(rax_contracts::ClockIdle::Runnable);
        }
        self.cpu
            .clock_idle(self.psci_suspended())
            .map_err(|error| Error::Emulator(error.to_string()))
    }

    fn required_private_checkpoint_kind(&self) -> Option<u32> {
        Some(rax_contracts::backend_context::AARCH64_CONTEXT)
    }

    fn validate_legacy_checkpoint_frontier(&self) -> Result<()> {
        if self.cpu.has_wait_or_event_state() || self.psci_suspended() {
            return Err(Error::InvalidConfig(format!(
                "AArch64 wait or event state on vCPU {} requires a complete checkpoint",
                self.id
            )));
        }
        Ok(())
    }

    /// The pages are guest virtual addresses, but compiled code is tracked by
    /// physical page, so a debugger write discards all of it.
    #[cfg(feature = "debug")]
    fn debug_memory_changed(&mut self, _pages: &[u64]) -> Result<()> {
        self.cpu.clear_jit_cache();
        Ok(())
    }

    #[cfg(all(
        any(test, feature = "test-instrumentation"),
        feature = "smir-jit",
        any(target_arch = "aarch64", target_arch = "x86_64")
    ))]
    fn bounded_native_test_count(&self) -> u64 {
        self.cpu.bounded_native_runs()
    }
    fn checkpoint_powered_off(&self) -> Option<bool> {
        Some(self.powered_off)
    }

    fn take_legacy_aarch64_shutdown(&mut self) -> bool {
        self.cluster.is_some() && std::mem::take(&mut self.shutdown)
    }

    fn checkpoint_owned_gics(&self) -> Vec<Arc<Mutex<Gic>>> {
        self.cpu.owned_checkpoint_gic().into_iter().collect()
    }

    fn capture_backend_context(
        &self,
    ) -> Result<Option<rax_contracts::backend_context::BackendContext>> {
        self.checkpoint_without_scope().map(Some)
    }

    fn capture_backend_context_for_remap(
        &self,
    ) -> Result<Option<rax_contracts::backend_context::BackendContext>> {
        self.checkpoint_for_remap().map(Some)
    }

    fn capture_backend_context_in_scope(
        &self,
        scope: &rax_checkpoint::CheckpointPublication<'_>,
    ) -> Result<Option<rax_contracts::backend_context::BackendContext>> {
        self.checkpoint_in_scope(scope).map(Some)
    }

    fn prepare_checkpoint_publication<'scope, 'bindings>(
        &mut self,
        scope: &'scope rax_checkpoint::CheckpointPublication<'bindings>,
    ) -> Result<rax_checkpoint::CpuPublication<'scope, 'bindings>> {
        self.publication(scope)
    }

    fn validate_checkpoint_context(
        &self,
        state: &CpuState,
        emulator: &rax_state::x86_64::emulator::EmulatorState,
        context: Option<&rax_contracts::backend_context::BackendContext>,
    ) -> Result<()> {
        if let Some(context) = context {
            if rax_core::codec::serialize(emulator).map_err(|e| Error::Emulator(e.to_string()))?
                != rax_core::codec::serialize(&rax_state::x86_64::emulator::EmulatorState::default())
                    .map_err(|e| Error::Emulator(e.to_string()))?
            {
                return Err(Error::InvalidConfig(
                    "unexpected AArch64 generic emulator projection".into(),
                ));
            }
            self.prepare_private_checkpoint(state, context)?;
            Ok(())
        } else {
            self.validate_checkpoint_state(state, emulator)
        }
    }

    fn prepare_checkpoint_replacement(
        &self,
        state: &CpuState,
        emulator: &rax_state::x86_64::emulator::EmulatorState,
        context: Option<&rax_contracts::backend_context::BackendContext>,
        _resources: &rax_checkpoint::resources::PreparedResources,
    ) -> Result<Option<Box<dyn VCpu>>> {
        self.validate_checkpoint_context(state, emulator, context)?;
        context
            .map(|raw| {
                self.prepare_private_checkpoint(state, raw)
                    .map(|cpu| Box::new(cpu) as Box<dyn VCpu>)
            })
            .transpose()
    }

    fn restore_checkpoint_context(
        &mut self,
        state: &CpuState,
        emulator: &rax_state::x86_64::emulator::EmulatorState,
        context: Option<&rax_contracts::backend_context::BackendContext>,
    ) -> Result<()> {
        self.validate_checkpoint_context(state, emulator, context)?;
        let Some(context) = context else {
            return self.set_state(state);
        };
        let mut prepared = self.prepare_private_checkpoint(state, context)?;
        let bindings = rax_checkpoint::CheckpointBindings::new(
            &prepared.physical_memory,
            prepared.checkpoint_owned_gics(),
        );
        let scope = bindings.enter()?;
        prepared.publication(&scope)?.commit();
        *self = prepared;
        Ok(())
    }

    fn run(&mut self) -> Result<VcpuExit> {
        self.ensure_checkpoint_active()?;
        if let Some(exit) = self.stopped_exit() {
            return Ok(exit);
        }

        if self.user.is_some() {
            for _ in 0..BATCH {
                if let Some(exit) = self.step_user()? {
                    return Ok(exit);
                }
            }
            // The end of a batch. User mode completes WFI/WFE as hints, so
            // `Hlt` here never reports a halted core.
            return Ok(VcpuExit::Hlt);
        }

        if self.fault_exits {
            for _ in 0..BATCH {
                if let Some(exit) = self.stopped_exit() {
                    return Ok(exit);
                }
                if let Some(exit) = self.step_micro()? {
                    return Ok(exit);
                }
            }
            return Ok(VcpuExit::Debug);
        }

        // Pick up console input the VMM queued since the last batch.
        self.sync_uart_irq();
        if !self.resume_psci_if_ready()? {
            self.heartbeat();
            return Ok(VcpuExit::Hlt);
        }

        let mut remaining = u64::from(BATCH);
        #[cfg(all(
            feature = "smir-jit",
            any(target_arch = "x86_64", target_arch = "aarch64")
        ))]
        let use_jit_burst = rax_isa_arm::aarch64::AArch64Cpu::jit_burst_globally_enabled()
            && !self.recorder.enabled.load(Ordering::Relaxed)
            && trace_reg().is_none()
            && watch_addr().is_none()
            && self
                .cpu
                .system_counter_state()
                .is_none_or(|state| state.mode == rax_core::timing::ClockMode::Wall);
        while remaining != 0 {
            if let Some(exit) = self.stopped_exit() {
                return Ok(exit);
            }
            #[cfg(all(
                feature = "smir-jit",
                any(target_arch = "x86_64", target_arch = "aarch64")
            ))]
            let (step, attempts) = if use_jit_burst {
                self.step_system_accelerated(remaining)
            } else {
                (self.step_system_cpu(false), 1)
            };
            #[cfg(not(all(
                feature = "smir-jit",
                any(target_arch = "x86_64", target_arch = "aarch64")
            )))]
            let (step, attempts) = (self.step_system_cpu(false), 1);
            remaining -= attempts;
            match step {
                Ok(CpuExit::Continue) => {
                    if let Some((reg, start, end)) = trace_reg() {
                        let n = self.cpu.instruction_count();
                        if n >= start && n <= end {
                            let v = self.cpu.get_gpr(reg);
                            if v != self.trace_reg_last {
                                let regs: Vec<String> = (0..31)
                                    .map(|i| format!("{:#x}", self.cpu.get_gpr(i)))
                                    .collect();
                                debug!(
                                    insns = n,
                                    pc = format!("{:#x}", self.cpu.get_pc()),
                                    value = format!("{v:#x}"),
                                    regs = regs.join(","),
                                    "trace: register changed"
                                );
                                self.trace_reg_last = v;
                            }
                        }
                    }
                    if watch_addr().is_some() && WATCH_HIT.swap(false, Ordering::Relaxed) {
                        let trail: Vec<String> = self
                            .cpu
                            .recent_pcs()
                            .iter()
                            .map(|p| format!("{p:#x}"))
                            .collect();
                        let regs: Vec<String> = (0..31)
                            .map(|i| format!("{:#x}", self.cpu.get_gpr(i)))
                            .collect();
                        debug!(
                            pc = format!("{:#x}", self.cpu.get_pc()),
                            insns = self.cpu.instruction_count(),
                            trail = trail.join(","),
                            regs = regs.join(","),
                            "watch: store attributed (pc is the NEXT instruction)"
                        );
                    }
                }
                Ok(CpuExit::Wfi) | Ok(CpuExit::Wfe) => {
                    // Idle: give the VMM loop a turn (console, checkpoints).
                    self.heartbeat();
                    return Ok(VcpuExit::Hlt);
                }
                Ok(CpuExit::Hvc(immediate)) | Ok(CpuExit::Smc(immediate)) => {
                    if let Some(exit) = self.handle_psci(immediate)? {
                        return Ok(exit);
                    }
                }
                Ok(CpuExit::Halt) | Ok(CpuExit::Shutdown) => {
                    self.publish_terminal_exit()?;
                    return Ok(VcpuExit::Shutdown);
                }
                Ok(other) => {
                    return Ok(VcpuExit::Unknown(format!(
                        "aarch64 exit {:?} at pc={:#x}",
                        other,
                        self.cpu.get_pc()
                    )));
                }
                Err(e) => {
                    return Ok(VcpuExit::Unknown(format!(
                        "aarch64 emulation error at pc={:#x}: {e}",
                        self.cpu.get_pc()
                    )));
                }
            }
        }
        self.heartbeat();
        Ok(VcpuExit::Hlt)
    }

    fn get_state(&self) -> Result<CpuState> {
        use rax_state::snapshot::Aarch64Registers;
        let mut regs = Aarch64Registers::default();
        for i in 0..31 {
            regs.x[i] = self.cpu.get_gpr(i as u8);
        }
        for i in 0..32 {
            let value = self.cpu.get_simd(i as u8);
            regs.v[i] = [value as u64, (value >> 64) as u64];
        }
        regs.pc = self.cpu.get_pc();
        regs.sp = self.cpu.get_sp();
        regs.pstate = self.cpu.pstate_bits();
        regs.fpcr = self.cpu.fpcr_value();
        regs.fpsr = self.cpu.fpsr_value();
        Ok(CpuState::aarch64(regs, self.cpu.export_sregs()))
    }

    fn validate_checkpoint_state(
        &self,
        state: &CpuState,
        _emulator: &rax_state::x86_64::emulator::EmulatorState,
    ) -> Result<()> {
        let CpuState::Aarch64(state) = state else {
            return Err(Error::Emulator(
                "expected aarch64 state for aarch64 vCPU".to_string(),
            ));
        };
        AArch64Cpu::validate_saved_state(state.regs.pstate, &state.sregs)
            .map_err(|error| Error::Emulator(error.to_string()))?;
        self.cpu
            .validate_sregs(&state.sregs)
            .map_err(|error| Error::Emulator(error.to_string()))
    }

    fn set_state(&mut self, state: &CpuState) -> Result<()> {
        let state = match state {
            CpuState::Aarch64(s) => s,
            _ => {
                return Err(Error::Emulator(
                    "expected aarch64 state for aarch64 vCPU".to_string(),
                ));
            }
        };
        AArch64Cpu::validate_saved_state(state.regs.pstate, &state.sregs)
            .map_err(|error| Error::Emulator(error.to_string()))?;
        self.cpu
            .validate_sregs(&state.sregs)
            .map_err(|error| Error::Emulator(error.to_string()))?;
        self.cpu.reset();
        self.cpu
            .import_sregs(&state.sregs)
            .map_err(|error| Error::Emulator(error.to_string()))?;
        self.cpu
            .set_pstate_bits(state.regs.pstate)
            .map_err(|error| Error::Emulator(error.to_string()))?;
        for i in 0..31 {
            self.cpu.set_gpr(i as u8, state.regs.x[i]);
        }
        for i in 0..32 {
            let [low, high] = state.regs.v[i];
            self.cpu
                .set_simd(i as u8, (low as u128) | ((high as u128) << 64));
        }
        self.cpu.set_fpcr_value(state.regs.fpcr);
        self.cpu.set_fpsr_value(state.regs.fpsr);
        self.cpu.set_pc(state.regs.pc);
        // `regs.sp` is the canonical current SP. The banked SPs in `sregs`
        // are restored first so non-current SPs survive, then current SP is
        // overlaid for compatibility with existing initial-state callers.
        self.cpu.set_sp(state.regs.sp);
        self.shutdown = false;
        self.powered_off = false;
        if let Some(user) = self.user.as_mut() {
            // `reset` restarted the core's instruction count.
            user.trap = None;
            user.not_retired = 0;
            self.insn_count
                .store(self.cpu.instruction_count(), Ordering::Relaxed);
        }
        Ok(())
    }

    fn update_state(&mut self, state: &CpuState) -> Result<()> {
        let state = match state {
            CpuState::Aarch64(s) => s,
            _ => {
                return Err(Error::Emulator(
                    "expected aarch64 state for aarch64 vCPU".to_string(),
                ));
            }
        };

        // This is deliberately an overlay, not `set_state`: C API register
        // writes must preserve instruction/cycle counters, device state,
        // pending exceptions, break/watchpoints, and implementation-private
        // execution state.  `state` originated from get_state(), so overlaying
        // every exported field also preserves unrelated architectural values.
        AArch64Cpu::validate_saved_state(state.regs.pstate, &state.sregs)
            .map_err(|error| Error::Emulator(error.to_string()))?;
        self.cpu
            .validate_sregs(&state.sregs)
            .map_err(|error| Error::Emulator(error.to_string()))?;
        self.cpu
            .overlay_system_state(state.regs.pstate, &state.sregs)
            .map_err(|error| Error::Emulator(error.to_string()))?;
        for i in 0..31 {
            self.cpu.set_gpr(i as u8, state.regs.x[i]);
        }
        for i in 0..32 {
            let [low, high] = state.regs.v[i];
            self.cpu
                .set_simd(i as u8, (low as u128) | ((high as u128) << 64));
        }
        self.cpu.set_fpcr_value(state.regs.fpcr);
        self.cpu.set_fpsr_value(state.regs.fpsr);
        self.cpu.set_pc(state.regs.pc);
        self.cpu.set_sp(state.regs.sp);
        Ok(())
    }

    fn aarch64_fp_features(&self) -> Option<u64> {
        Some(self.cpu.selected_fp_features().bits())
    }

    fn set_aarch64_fp_features(&mut self, features: u64) -> Result<()> {
        let features = ArmFeatures::from_bits(features)
            .ok_or_else(|| Error::InvalidConfig("unknown AArch64 feature bits".into()))?;
        self.cpu
            .select_fp_features(features)
            .map_err(|error| Error::InvalidConfig(error.to_string()))
    }

    fn start_aarch64_cpu(&mut self, entry: u64, context: u64, pstate: u64) -> Result<()> {
        self.install_psci_entry(entry, context, pstate, false)
    }

    fn start_coordinated_aarch64_cpu(
        &mut self,
        _vm: &dyn rax_contracts::Vm,
        entry: u64,
        context: u64,
        pstate: u64,
    ) -> Result<()> {
        self.install_psci_entry(entry, context, pstate, true)
    }

    fn complete_io_in(&mut self, _data: &[u8]) {
        // Device reads are serviced synchronously inside the bridge.
    }

    fn attach_pl011(&mut self, _base: u64, uart: Arc<Mutex<Pl011>>) {
        let _ = self.late.uart.set(uart);
    }

    fn id(&self) -> u32 {
        self.id
    }

    fn instruction_count(&self) -> u64 {
        self.insn_count.load(Ordering::Relaxed)
    }

    fn exception_entries(&self) -> u64 {
        self.exception_entries
    }

    fn run_retirement_budget(&mut self, budget: u64) -> Result<rax_contracts::RetirementRun> {
        use rax_contracts::budget::{self, ErrorRetirement};
        use rax_contracts::{RetirementRun, RetirementStop};

        if budget == 0 {
            return Ok(RetirementRun {
                retired: 0,
                stop: RetirementStop::BudgetExhausted,
            });
        }
        if self.runs_fast_slices(budget) {
            self.ensure_checkpoint_active()?;
            if let Some(exit) = self.stopped_exit() {
                return Ok(RetirementRun {
                    retired: 0,
                    stop: RetirementStop::Exit(exit),
                });
            }
            self.sync_uart_irq();
            if !self.resume_psci_if_ready()? {
                return Ok(RetirementRun {
                    retired: 0,
                    stop: RetirementStop::Exit(VcpuExit::Hlt),
                });
            }
            // Drain transient run-notification kick bits at slice entry so
            // single-vCPU / deterministic coordinator turns (which do not run
            // `parallel.rs`'s drain loop) do not immediately break after 1 insn.
            self.cpu
                .kick()
                .take(rax_core::sync::kick_bits::RUN_NOTIFICATIONS);
            let slice_start = self.cpu.instruction_count();
            let mut remaining = budget;
            #[cfg(all(
                feature = "smir-jit",
                any(target_arch = "x86_64", target_arch = "aarch64")
            ))]
            let use_jit_burst = rax_isa_arm::aarch64::AArch64Cpu::jit_burst_globally_enabled();
            // Without the clock of the host, the length of a turn is part of the
            // behavior of the machine.
            #[cfg(all(
                feature = "smir-jit",
                any(target_arch = "x86_64", target_arch = "aarch64")
            ))]
            let may_end_early = use_jit_burst
                && self.cpu.pc_bounds().is_none()
                && self.cpu.system_counter_state().is_some();

            let is_within = |cpu: &AArch64Cpu| {
                let pc = cpu.get_pc();
                cpu.pc_bounds()
                    .is_none_or(|(low, high)| low <= pc && pc < high)
            };
            while remaining > 0 && is_within(&self.cpu) {
                if let Some(exit) = self.stopped_exit() {
                    let retired = self.cpu.instruction_count().wrapping_sub(slice_start);
                    return Ok(RetirementRun {
                        retired,
                        stop: RetirementStop::Exit(exit),
                    });
                }
                // The interpreter would execute the rest of the turn, and in the next
                // turn the rest of a pass through the region. Every turn uses at least
                // half of its budget, so that a small one makes progress.
                #[cfg(all(
                    feature = "smir-jit",
                    any(target_arch = "x86_64", target_arch = "aarch64")
                ))]
                if may_end_early && remaining <= budget / 2 && self.cpu.jit_turn_is_short(remaining)
                {
                    return Ok(RetirementRun {
                        retired: self.cpu.instruction_count().wrapping_sub(slice_start),
                        stop: RetirementStop::StateChange,
                    });
                }
                #[cfg(all(
                    feature = "smir-jit",
                    any(target_arch = "x86_64", target_arch = "aarch64")
                ))]
                let (step, attempts) = if use_jit_burst {
                    self.step_system_accelerated(remaining)
                } else {
                    (self.step_system_cpu(false), 1)
                };
                #[cfg(not(all(
                    feature = "smir-jit",
                    any(target_arch = "x86_64", target_arch = "aarch64")
                )))]
                let (step, attempts) = (self.step_system_cpu(false), 1);

                remaining = remaining.saturating_sub(attempts.max(1));
                match step {
                    Ok(CpuExit::Continue) => {
                        // Exception and interrupt entry can consume an attempt
                        // without retiring. Yield before executing the handler,
                        // including when earlier steps in this batch retired.
                        let retired = self.cpu.instruction_count().wrapping_sub(slice_start);
                        if retired < budget - remaining || self.cpu.kick().is_pending() {
                            return Ok(RetirementRun {
                                retired,
                                stop: RetirementStop::StateChange,
                            });
                        }
                    }
                    Ok(CpuExit::Wfi) | Ok(CpuExit::Wfe) => {
                        let retired = self.cpu.instruction_count().wrapping_sub(slice_start);
                        return Ok(RetirementRun {
                            retired,
                            stop: RetirementStop::Exit(VcpuExit::Hlt),
                        });
                    }
                    Ok(CpuExit::Hvc(immediate)) | Ok(CpuExit::Smc(immediate)) => {
                        let exit = self.handle_psci(immediate)?;
                        let retired = self.cpu.instruction_count().wrapping_sub(slice_start);
                        if let Some(exit) = exit {
                            return Ok(RetirementRun {
                                retired,
                                stop: RetirementStop::Exit(exit),
                            });
                        }
                        if self
                            .cluster
                            .as_ref()
                            .is_some_and(|cluster| cluster.has_pending_requests())
                        {
                            return Ok(RetirementRun {
                                retired,
                                stop: RetirementStop::StateChange,
                            });
                        }
                    }
                    Ok(CpuExit::Halt) | Ok(CpuExit::Shutdown) => {
                        self.publish_terminal_exit()?;
                        let retired = self.cpu.instruction_count().wrapping_sub(slice_start);
                        return Ok(RetirementRun {
                            retired,
                            stop: RetirementStop::Exit(VcpuExit::Shutdown),
                        });
                    }
                    Ok(other) => {
                        let retired = self.cpu.instruction_count().wrapping_sub(slice_start);
                        return Ok(RetirementRun {
                            retired,
                            stop: RetirementStop::Exit(VcpuExit::Unknown(format!(
                                "aarch64 exit {:?} at pc={:#x}",
                                other,
                                self.cpu.get_pc()
                            ))),
                        });
                    }
                    Err(e) => {
                        let retired = self.cpu.instruction_count().wrapping_sub(slice_start);
                        return Ok(RetirementRun {
                            retired,
                            stop: RetirementStop::Exit(VcpuExit::Unknown(format!(
                                "aarch64 emulation error at pc={:#x}: {e}",
                                self.cpu.get_pc()
                            ))),
                        });
                    }
                }
            }
            let retired = self.cpu.instruction_count().wrapping_sub(slice_start);
            return Ok(RetirementRun {
                retired,
                stop: RetirementStop::BudgetExhausted,
            });
        }

        let policy = if self.user.is_some() {
            ErrorRetirement::NoRetirement
        } else {
            // System stepping publishes only completed CPU retirement before
            // firmware completion can fail. Preserve that work and its clock.
            ErrorRetirement::CounterDelta
        };
        budget::run(self, budget, policy)
    }

    fn run_retirement_budget_until(
        &mut self,
        budget: u64,
        stops: &Arc<StopRanges>,
    ) -> Result<rax_contracts::RetirementRun> {
        if stops.is_empty() {
            return self.run_retirement_budget(budget);
        }
        let is_native = self.runs_fast_slices(budget) && self.cpu.pc_bounds().is_none();
        let gap = stops.gap_around(self.cpu.get_pc());
        let Some(gap) = gap.filter(|_| is_native) else {
            return rax_contracts::budget::run_until(self, budget, stops);
        };
        // The run does not leave the addresses between two stops.
        self.cpu.set_pc_bounds(Some(gap));
        let run = self.run_retirement_budget(budget);
        self.cpu.set_pc_bounds(None);
        run
    }

    fn supports_stepping(&self) -> bool {
        true
    }

    fn attempt_log(&mut self) -> Option<&mut AttemptLog> {
        Some(self.cpu.attempt_log())
    }

    fn access_log(&mut self) -> Option<&mut AccessLog> {
        Some(self.cpu.access_log())
    }

    fn read_registers(&self, cells: &mut [u64]) -> bool {
        self.cpu.copy_registers(cells);
        true
    }

    fn domain(&self) -> Option<Domain> {
        Some(self.cpu.domain())
    }

    fn find_frame(&self, address: u64) -> Option<Frame> {
        // User mode has no physical addresses.
        self.user.is_none().then(|| self.cpu.find_frame(address))?
    }

    fn supports_mem_hooks(&self) -> bool {
        true
    }

    fn set_mem_recording(&mut self, on: bool) {
        self.observe_memory(on, None);
    }

    fn set_mem_watch(&mut self, watch: &Arc<MemWatch>) -> bool {
        self.observe_memory(true, Some(Arc::clone(watch)));
        true
    }

    fn drain_mem_records(&mut self, out: &mut Vec<MemRecord>) {
        self.recorder.drain(out);
        // Otherwise the request belongs to a debugger.
        if self.recorder.watch().is_some() {
            self.cpu.kick().take(WATCHED_ACCESS);
        }
    }

    fn current_pc(&self) -> u64 {
        self.cpu.get_pc()
    }

    fn set_current_pc(&mut self, pc: u64) -> Result<()> {
        self.cpu.set_pc(pc);
        Ok(())
    }

    fn wake(&mut self) {
        if let Some(cluster) = &self.cluster {
            let _ = cluster.set_shutdown(false);
        }
        self.cpu.clear_wait();
        self.cpu.clear_halt();
        self.shutdown = false;
    }

    fn translate_addr(&mut self, vaddr: u64, access: MemAccess) -> Result<u64> {
        let Some(user) = self.user.as_ref() else {
            return Ok(vaddr);
        };
        let access = match access {
            MemAccess::Read => MemoryAccessKind::Read,
            MemAccess::Write => MemoryAccessKind::Write,
            MemAccess::Exec => MemoryAccessKind::Fetch,
        };
        user.translation
            .translate(vaddr, access)
            .map_err(Error::from)
    }

    fn step_insn(&mut self) -> Result<Option<VcpuExit>> {
        self.ensure_checkpoint_active()?;
        self.step_instruction()
    }

    fn step_insns(
        &mut self,
        budget: u64,
        until: Option<u64>,
        attempted: &mut u64,
    ) -> Result<Option<VcpuExit>> {
        self.ensure_checkpoint_active()?;
        self.step_batch(budget, until, attempted, OwnerChanges::Possible)
    }

    fn continue_insns(
        &mut self,
        budget: u64,
        until: Option<u64>,
        attempted: &mut u64,
    ) -> Result<Option<VcpuExit>> {
        self.ensure_checkpoint_active()?;
        self.step_batch(budget, until, attempted, OwnerChanges::None)
    }

    fn set_stop_ranges(&mut self, stops: &Arc<StopRanges>) -> bool {
        self.stop_ranges = Arc::clone(stops);
        true
    }
}
