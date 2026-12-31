//! Public stepping, legacy batches and stable register projections.
use super::*;
use rax_checkpoint::capture::PreparedCheckpointCapture;
use rax_checkpoint::resources::{CheckpointResource, PreparedResources, ResourceKey};
use rax_checkpoint::{CheckpointPublication, CpuPublication};
use rax_contracts::backend_context::{BackendContext, S5L8900_CONTEXT};
use rax_contracts::{CheckpointBoundary, RetirementRun, StopRanges};
use rax_core::attempt::{AttemptLog, Domain, Frame};
use rax_isa_arm::aarch32::adapter::{
    apply_public_state, public_state, validate_platform_checkpoint_state,
};
use rax_state::snapshot::CpuSnapshot;
use rax_state::x86_64::emulator::EmulatorState;

impl S5L8900Vcpu {
    /// One platform attempt; do not run another guest instruction after a state-only transition.
    pub(super) fn step_platform(&mut self) -> Result<Option<VcpuExit>> {
        self.finish_publication()?;
        if self.shutdown {
            return Ok(Some(VcpuExit::Shutdown));
        }
        let outcome = self.step();
        self.settle(outcome)
    }

    /// The result of a step for the owner of the CPU.
    pub(super) fn settle(&self, outcome: StepOutcome) -> Result<Option<VcpuExit>> {
        if self.shutdown {
            return Ok(Some(VcpuExit::Shutdown));
        }
        match outcome {
            StepOutcome::Progress => Ok(None),
            StepOutcome::Idle => Ok(Some(VcpuExit::Hlt)),
            StepOutcome::Fault(error) => Err(error),
        }
    }
}

impl VCpu for S5L8900Vcpu {
    #[cfg(any(test, feature = "test-instrumentation"))]
    fn bounded_native_test_count(&self) -> u64 {
        self.native.native_instructions()
    }

    #[cfg(feature = "debug")]
    fn debug_memory_changed(&mut self, _pages: &[u64]) -> Result<()> {
        self.native.forget_memory();
        Ok(())
    }

    fn run_retirement_budget(&mut self, budget: u64) -> Result<RetirementRun> {
        self.run_budget(budget, None)
    }

    fn run_retirement_budget_until(
        &mut self,
        budget: u64,
        stops: &Arc<StopRanges>,
    ) -> Result<RetirementRun> {
        self.run_budget(budget, Some(stops))
    }

    fn required_private_checkpoint_kind(&self) -> Option<u32> {
        Some(S5L8900_CONTEXT)
    }

    fn validate_legacy_checkpoint_frontier(&self) -> Result<()> {
        self.cpu.validate_legacy_event_checkpoint(self.id)
    }

    fn capture_backend_context(&self) -> Result<Option<BackendContext>> {
        Ok(Some(self.capture_parts(None, None)?.0))
    }
    fn capture_backend_context_in_scope(
        &self,
        scope: &CheckpointPublication<'_>,
    ) -> Result<Option<BackendContext>> {
        Ok(Some(self.capture_parts(Some(scope), None)?.0))
    }
    fn prepare_checkpoint_capture(&self) -> Result<Option<PreparedCheckpointCapture>> {
        Ok(Some(self.prepare_source()?))
    }
    fn capture_prepared_checkpoint_record(
        &self,
        _boundary: &CheckpointBoundary<'_>,
        scope: Option<&CheckpointPublication<'_>>,
        prepared: Option<&PreparedCheckpointCapture>,
    ) -> Result<(CpuSnapshot, Option<BackendContext>, Vec<CheckpointResource>)> {
        let (private, resources) = self.capture_parts(scope, prepared)?;
        Ok((
            CpuSnapshot {
                state: self.get_state()?,
                emulator: self.get_emulator_state().unwrap_or_default(),
            },
            Some(private),
            resources,
        ))
    }
    fn capture_checkpoint_resources(&self) -> Result<Vec<CheckpointResource>> {
        Ok(self.capture_parts(None, None)?.1)
    }
    fn checkpoint_resource_references(
        &self,
        context: Option<&BackendContext>,
    ) -> Result<Vec<ResourceKey>> {
        self.resource_references(context)
    }
    fn checkpoint_owned_s3c_uarts(&self) -> Vec<Arc<Mutex<S3cUart>>> {
        self.uart.get().cloned().into_iter().collect()
    }
    fn prepare_checkpoint_replacement(
        &self,
        state: &CpuState,
        emulator: &EmulatorState,
        context: Option<&BackendContext>,
        resources: &PreparedResources,
    ) -> Result<Option<Box<dyn VCpu>>> {
        match context {
            Some(context) => Ok(Some(Box::new(
                self.prepare_private(state, emulator, context, resources)?,
            ))),
            None => Ok(None),
        }
    }
    fn prepare_checkpoint_publication<'scope, 'bindings>(
        &mut self,
        scope: &'scope CheckpointPublication<'bindings>,
    ) -> Result<CpuPublication<'scope, 'bindings>> {
        self.publication(scope)
    }
    fn validate_checkpoint_context(
        &self,
        state: &CpuState,
        emulator: &EmulatorState,
        context: Option<&BackendContext>,
    ) -> Result<()> {
        self.validate_checkpoint_state(state, emulator)?;
        match context {
            Some(raw) => self.admit_descriptor(state, emulator, raw),
            None => Ok(()),
        }
    }
    fn validate_checkpoint_state(&self, state: &CpuState, _emulator: &EmulatorState) -> Result<()> {
        validate_platform_checkpoint_state(&self.cpu, state)
    }
    fn restore_checkpoint_context(
        &mut self,
        state: &CpuState,
        emulator: &EmulatorState,
        context: Option<&BackendContext>,
    ) -> Result<()> {
        self.validate_checkpoint_context(state, emulator, context)?;
        if context.is_some() {
            return Err(Error::InvalidConfig(
                "S5L descriptor import requires prepared resources and matching RAM publication"
                    .into(),
            ));
        }
        self.set_state(state)?;
        self.set_emulator_state(emulator)
    }
    fn finish_checkpoint_restore(
        &mut self,
        _boundary: &CheckpointBoundary<'_>,
        _context: Option<&BackendContext>,
    ) -> Result<()> {
        self.finish_publication()
    }

    fn supports_stepping(&self) -> bool {
        true
    }

    fn attempt_log(&mut self) -> Option<&mut AttemptLog> {
        Some(&mut self.cpu.attempts)
    }

    fn access_log(&mut self) -> Option<&mut AccessLog> {
        Some(&mut self.bridge.log)
    }

    fn domain(&self) -> Option<Domain> {
        Some(self.cpu.domain())
    }

    fn find_frame(&self, address: u64) -> Option<Frame> {
        let read = |address: u32| read_descriptor(&self.bridge.mem, u64::from(address));
        frames::find_v6(&self.cpu.cp15, address, read, |physical| {
            !is_memory(physical) || is_nor_range(physical, 1)
        })
    }

    fn read_registers(&self, cells: &mut [u64]) -> bool {
        self.cpu.copy_registers(cells);
        true
    }

    fn step_insn(&mut self) -> Result<Option<VcpuExit>> {
        self.finish_publication()?;
        if self.shutdown {
            return Ok(Some(VcpuExit::Shutdown));
        }
        let result = self.step_platform()?;
        self.heartbeat();
        Ok(result)
    }

    fn wake(&mut self) {
        self.cpu.wake();
        self.shutdown = false;
    }

    fn run(&mut self) -> Result<VcpuExit> {
        self.finish_publication()?;
        if self.shutdown {
            return Ok(VcpuExit::Shutdown);
        }
        for _ in 0..BATCH {
            if let Some(exit) = self.step_platform()? {
                self.heartbeat();
                return Ok(exit);
            }
        }
        self.heartbeat();
        Ok(VcpuExit::Hlt)
    }

    fn get_state(&self) -> Result<CpuState> {
        Ok(public_state(&self.cpu))
    }

    fn get_emulator_state(&self) -> Option<EmulatorState> {
        self.cpu.is_halted.then(|| EmulatorState {
            halted: true,
            ..Default::default()
        })
    }

    fn set_emulator_state(&mut self, state: &EmulatorState) -> Result<()> {
        self.cpu.restore_public_halt(state.halted);
        // The legacy projection cannot transfer exclusive reservations.
        self.excl = Default::default();
        self.bridge.exclusive.clear();
        Ok(())
    }

    fn set_state(&mut self, state: &CpuState) -> Result<()> {
        let state = match state {
            CpuState::Aarch32(s) => s,
            _ => {
                return Err(Error::Emulator(
                    "expected aarch32 state for s5l8900 vCPU".to_string(),
                ));
            }
        };
        self.cpu
            .validate_configured_mode((state.regs.cpsr & 31) as u8)?;
        apply_public_state(&mut self.cpu, state);
        // The owner can have changed RAM together with the state.
        self.native.forget_memory();
        Ok(())
    }

    fn complete_io_in(&mut self, _data: &[u8]) {}

    fn attach_s3c_uart(&mut self, uart: Arc<Mutex<S3cUart>>) {
        // The S5L8900 UART is register-compatible with the Samsung s3c UART,
        // so it reuses the VMM's console plumbing (host stdin → guest serial).
        let _ = self.uart.set(uart);
    }

    fn id(&self) -> u32 {
        self.id
    }

    fn instruction_count(&self) -> u64 {
        self.insn_count
    }
}
