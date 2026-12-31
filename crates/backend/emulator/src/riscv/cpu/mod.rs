//! RISC-V vCPU: drives the [`rax_isa_riscv::RiscVCpu`] interpreter over guest
//! memory and maps its exits onto [`VcpuExit`].
//!
//! Guest memory is bridged through [`GuestBridge`], a [`Memory`] implementation
//! over the VMM's [`GuestMemoryMmap`]. UART reads are synchronous. The shared
//! virt board reads the 16550 and updates its PLIC input, while the standalone
//! and legacy paths provide a synthetic ready status. UART writes enter an
//! ordered sink as [`VcpuExit::MmioWrite`]. The VMM dispatches them after the
//! instruction and publishes the UART interrupt before the next hart turn.
//!
//! [`RiscVVcpu::new_user`] builds a process-level (user-mode) hart for
//! embedders that implement the operating system themselves: it runs in
//! U-mode without device windows, translates every access through a
//! [`FlatTranslation`] that enforces page permissions, and reports `ECALL` as
//! [`VcpuExit::SystemCall`] and other synchronous exceptions as
//! [`Error::GuestEvent`] instead of entering the M-mode trap vector (see
//! [`RvUserTrap`]).

#[cfg(test)]
mod atomic_tests;
mod bridge;
mod context;
pub(super) mod execution;
pub(super) mod native_memory;
mod reservations;

use std::collections::VecDeque;
use std::sync::{Arc, Mutex};

use rax_contracts::{
    ClockIdle, MemAccess, OwnerChanges, RetirementRun, RetirementStop, StopRanges, VCpu, VcpuExit,
};
use rax_core::attempt::{AttemptLog, Change, Domain, Flush, Frame};
use rax_core::error::{Error, GuestMemoryFault, MemoryAccessKind, Result};
use rax_isa_riscv::cpu::{Priv, cause};
use rax_isa_riscv::{RiscVConfig, RiscVCpu};
use rax_memory::FlatTranslation;
use rax_memory::log::AccessLog;
use rax_memory::reservations::{MemoryDomain, Monitor};
use rax_state::snapshot::CpuState;
use vm_memory::GuestMemoryMmap;

use bridge::{GuestBridge, UserBridge, in_uart};
use execution::Caller;

pub use context::project_checkpoint_signals;

/// Bound on instructions executed per `run()` call (keeps the loop responsive).
const MAX_ITERS: u64 = 2_000_000;

/// Events remain ordered across a multi-access instruction and its terminal
/// result. They are drained before the next instruction executes.
#[derive(Clone, Debug, serde::Serialize, serde::Deserialize)]
enum PendingEvent {
    MmioWrite { addr: u64, data: Vec<u8> },
    Shutdown,
    Failure { reason: String, halt: bool },
    Debug,
}
type EventSink = Arc<Mutex<VecDeque<PendingEvent>>>;

/// A U-mode event a user-mode hart ([`RiscVVcpu::new_user`]) reported to its
/// embedder instead of entering the M-mode trap vector.
#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub enum RvUserTrap {
    /// `ECALL` at `pc`. The vCPU completed it for the embedder: the PC is
    /// `pc + 4`, where the supervisor's `sret` would resume.
    Ecall { pc: u64 },
    /// A synchronous exception raised by the instruction at `pc`, which did
    /// not retire: the PC is `pc`. `cause` and `tval` are the `mcause` and
    /// `mtval` values the trap would have written (for example
    /// [`cause::BREAKPOINT`] or [`cause::ILLEGAL_INSTR`]).
    Exception { cause: u64, tval: u64, pc: u64 },
}

/// Per-vCPU user-mode state.
struct RvUser {
    translation: Arc<dyn FlatTranslation>,
    last_fault: Arc<Mutex<Option<GuestMemoryFault>>>,
    trap: Option<RvUserTrap>,
    /// `ECALL`s completed for the embedder. The hart does not retire an
    /// exception-raising instruction, but the embedder-visible instruction
    /// count includes each completed system call.
    ecalls: u64,
}

/// RISC-V vCPU backed by the software interpreter.
pub struct RiscVVcpu {
    id: u32,
    cpu: RiscVCpu,
    pending: EventSink,
    uart_write_issued: bool,
    tohost_addr: Arc<Mutex<Option<u64>>>,
    halted: bool,
    waiting_for_interrupt: bool,
    devices_enabled: bool,
    platform: Option<Arc<super::platform::Platform>>,
    /// Process-level execution in U-mode ([`RiscVVcpu::new_user`]).
    user: Option<RvUser>,
    physical_memory: Arc<GuestMemoryMmap>,
    exclusive: Monitor,
    checkpoint_activation: Option<context::PendingActivation>,
    /// Derived host JIT execution switch (not part of architectural checkpoints).
    #[cfg(all(
        feature = "smir-jit",
        any(target_arch = "x86_64", target_arch = "aarch64")
    ))]
    jit_enabled: bool,
    /// Last observed remote TLB shootdown epoch from SBI RFENCE.
    last_remote_tlb_epoch: u64,
    /// Last observed remote I-cache/JIT shootdown epoch from SBI RFENCE.
    last_remote_icache_epoch: u64,
    /// Address of the last instruction of the last step.
    attempted: u64,
    /// Addresses in front of which [`VCpu::step_insns`] stops.
    stop_ranges: Arc<StopRanges>,
    /// Whether the owner can have changed the memory since [`VCpu::step_insns`]
    /// compared native code with it.
    has_owner_changes: bool,
    /// Whether native code has the stops of
    /// [`VCpu::run_retirement_budget_until`].
    has_run_stops: bool,
}

impl RiscVVcpu {
    fn apply_public_state(&mut self, state: &CpuState) -> Result<()> {
        self.validate_checkpoint_state(state, &Default::default())?;

        let state = match state {
            CpuState::RiscV(s) => s,
            _ => {
                return Err(Error::Emulator(
                    "expected riscv state for riscv vCPU".to_string(),
                ));
            }
        };
        let mut tohost = self.tohost_addr.lock().map_err(|_| {
            Error::Emulator("RISC-V tohost lock poisoned during restore".to_string())
        })?;
        for i in 0..32u8 {
            self.cpu.set_x(i, state.regs.x[i as usize]);
            self.cpu.set_f(i, state.regs.f[i as usize]);
        }
        self.cpu.set_pc(state.regs.pc);
        self.cpu.set_fcsr(state.regs.fcsr);
        *tohost = state.regs.tohost_addr;
        if let Some(level) = state.regs.privilege {
            let privilege = RiscVCpu::privilege_from_level(level).ok_or_else(|| {
                Error::Emulator(format!("invalid RISC-V privilege level {level}"))
            })?;
            // A user-mode hart stays in U-mode.
            if self.user.is_none() {
                self.cpu.set_privilege(privilege);
            }
        }
        self.cpu.import_csrs(&state.regs.csrs);
        if let Some(vector) = &state.regs.vector {
            self.cpu.import_vector(vector).map_err(Error::Emulator)?;
        }
        drop(tohost);
        // Stores to the new `tohost` page must reach the bridge.
        self.refresh_address_space();
        Ok(())
    }
}

impl RiscVVcpu {
    pub fn new(id: u32, mem: Arc<GuestMemoryMmap>) -> Self {
        Self::new_with_config(id, mem, RiscVConfig::rv64gc())
    }

    pub fn new_with_config(id: u32, mem: Arc<GuestMemoryMmap>, cfg: RiscVConfig) -> Self {
        Self::build(id, mem, cfg, true, None)
    }

    /// Instruction-level hart for embedders that own the complete address
    /// space: every address is guest memory (no UART window or HTIF `tohost`
    /// port). Execution otherwise matches [`RiscVVcpu::new_with_config`].
    pub fn new_embedded(id: u32, mem: Arc<GuestMemoryMmap>, cfg: RiscVConfig) -> Self {
        Self::build(id, mem, cfg, false, None)
    }

    pub fn new_in_platform(
        id: u32,
        mem: Arc<GuestMemoryMmap>,
        cfg: RiscVConfig,
        platform: Arc<super::platform::Platform>,
    ) -> Result<Self> {
        if cfg.xlen != rax_isa_riscv::Xlen::Rv64 || !platform.contains_hart(id) {
            return Err(Error::InvalidConfig(
                "RISC-V hart outside configured topology".into(),
            ));
        }
        Ok(Self::build(id, mem, cfg, true, Some(platform)))
    }

    fn build(
        id: u32,
        mem: Arc<GuestMemoryMmap>,
        cfg: RiscVConfig,
        devices_enabled: bool,
        platform: Option<Arc<super::platform::Platform>>,
    ) -> Self {
        let pending: EventSink = Arc::new(Mutex::new(VecDeque::new()));
        let tohost_addr = Arc::new(Mutex::new(None));
        let exclusive = MemoryDomain::for_memory(&mem).register();
        let bridge = GuestBridge::new(
            mem.clone(),
            exclusive.clone(),
            pending.clone(),
            tohost_addr.clone(),
            devices_enabled,
            platform.clone(),
            id,
        );
        let cpu = RiscVCpu::new_with_hart_id(cfg, Box::new(bridge), u64::from(id));
        if let Some(ref plat) = platform {
            plat.register_kick(id, cpu.kick().clone());
        }
        RiscVVcpu {
            id,
            cpu,
            pending,
            uart_write_issued: false,
            tohost_addr,
            halted: false,
            waiting_for_interrupt: false,
            devices_enabled,
            platform,
            user: None,
            physical_memory: mem,
            exclusive,
            checkpoint_activation: None,
            #[cfg(all(
                feature = "smir-jit",
                any(target_arch = "x86_64", target_arch = "aarch64")
            ))]
            jit_enabled: std::env::var_os("RAX_NO_JIT").is_none(),
            last_remote_tlb_epoch: 0,
            last_remote_icache_epoch: 0,
            attempted: 0,
            stop_ranges: Arc::default(),
            has_owner_changes: true,
            has_run_stops: false,
        }
    }

    /// Process-level (user-mode) hart: it executes in U-mode, and every load,
    /// store, and instruction fetch is translated and permission-checked by
    /// `translation`, whose results index `mem`. There is no UART window and
    /// no HTIF `tohost` handling. `ECALL` returns [`VcpuExit::SystemCall`]
    /// with the PC past it; `EBREAK`, illegal instructions, and misaligned
    /// accesses return [`Error::GuestEvent`] without retiring; a translation
    /// fault returns [`Error::GuestAccess`] with the first inaccessible byte.
    /// Each (except the memory fault) records an [`RvUserTrap`] for
    /// [`RiscVVcpu::take_user_trap`]. The counter CSRs keep their reset
    /// `mcounteren` of zero, so U-mode reads of `cycle`, `time`, and
    /// `instret` raise an illegal-instruction exception.
    pub fn new_user(
        id: u32,
        mem: Arc<GuestMemoryMmap>,
        cfg: RiscVConfig,
        translation: Arc<dyn FlatTranslation>,
    ) -> Self {
        let last_fault = Arc::new(Mutex::new(None));
        let exclusive = MemoryDomain::for_memory(&mem).register();
        let bridge = UserBridge::new(
            mem.clone(),
            exclusive.clone(),
            translation.clone(),
            last_fault.clone(),
        );
        let mut cpu = RiscVCpu::new_with_hart_id(cfg, Box::new(bridge), u64::from(id));
        cpu.set_privilege(Priv::User);
        RiscVVcpu {
            id,
            cpu,
            pending: Arc::new(Mutex::new(VecDeque::new())),
            uart_write_issued: false,
            tohost_addr: Arc::new(Mutex::new(None)),
            halted: false,
            waiting_for_interrupt: false,
            devices_enabled: false,
            platform: None,
            physical_memory: mem,
            exclusive,
            checkpoint_activation: None,
            #[cfg(all(
                feature = "smir-jit",
                any(target_arch = "x86_64", target_arch = "aarch64")
            ))]
            jit_enabled: std::env::var_os("RAX_NO_JIT").is_none(),
            last_remote_tlb_epoch: 0,
            last_remote_icache_epoch: 0,
            attempted: 0,
            stop_ranges: Arc::default(),
            has_owner_changes: true,
            has_run_stops: false,
            user: Some(RvUser {
                translation,
                last_fault,
                trap: None,
                ecalls: 0,
            }),
        }
    }

    /// Enable or disable host-native SMIR JIT execution on this vCPU.
    pub fn set_jit_enabled(&mut self, enabled: bool) {
        #[cfg(all(
            feature = "smir-jit",
            any(target_arch = "x86_64", target_arch = "aarch64")
        ))]
        {
            self.jit_enabled = enabled;
        }
        #[cfg(not(all(
            feature = "smir-jit",
            any(target_arch = "x86_64", target_arch = "aarch64")
        )))]
        {
            let _ = enabled;
        }
    }

    /// Whether host-native SMIR JIT execution is currently enabled on this vCPU.
    pub fn jit_enabled(&self) -> bool {
        #[cfg(all(
            feature = "smir-jit",
            any(target_arch = "x86_64", target_arch = "aarch64")
        ))]
        {
            self.jit_enabled
        }
        #[cfg(not(all(
            feature = "smir-jit",
            any(target_arch = "x86_64", target_arch = "aarch64")
        )))]
        {
            false
        }
    }

    /// Current host-native SMIR JIT cache and execution counters.
    #[cfg(all(
        feature = "smir-jit",
        any(target_arch = "x86_64", target_arch = "aarch64")
    ))]
    pub fn jit_stats(&self) -> rax_isa_riscv::RiscVJitStats {
        self.cpu.jit_stats()
    }

    /// Whether this hart executes in U-mode for a user-mode embedder.
    pub fn user_mode_enabled(&self) -> bool {
        self.user.is_some()
    }

    /// Removes and returns the event that ended the last user-mode step.
    pub fn take_user_trap(&mut self) -> Option<RvUserTrap> {
        self.user.as_mut().and_then(|user| user.trap.take())
    }
}

pub fn checkpoint_profiles(raw: &[u8]) -> Result<([bool; 3], bool)> {
    context::checkpoint_profiles(raw)
}

impl VCpu for RiscVVcpu {
    #[cfg(all(
        any(test, feature = "test-instrumentation"),
        feature = "smir-jit",
        any(target_arch = "x86_64", target_arch = "aarch64")
    ))]
    fn bounded_native_test_count(&self) -> u64 {
        self.jit_stats().native_executions
    }

    fn kick_handle(&self) -> Option<std::sync::Arc<rax_core::sync::VcpuKick>> {
        Some(self.cpu.kick().clone())
    }

    fn clock_idle(&self) -> Result<ClockIdle> {
        if !self.waiting_for_interrupt || self.cpu.locally_enabled_interrupt_pending() {
            return Ok(ClockIdle::Runnable);
        }
        let timer_delay_quanta = match &self.platform {
            Some(platform) if self.cpu.machine_timer_interrupt_enabled() => {
                platform.next_timer_assertion(self.id)?
            }
            _ => None,
        };
        Ok(ClockIdle::Waiting { timer_delay_quanta })
    }

    fn poll_vm_clock(&mut self) -> Result<()> {
        if let Some(platform) = &self.platform {
            // Apply any remote SBI RFENCE TLB / I-cache shootdowns.
            let tlb_epoch = platform.remote_tlb_epoch(self.id);
            if tlb_epoch != self.last_remote_tlb_epoch {
                self.last_remote_tlb_epoch = tlb_epoch;
                self.cpu.access_log().flush(Flush::All);
                #[cfg(all(
                    feature = "smir-jit",
                    any(target_arch = "x86_64", target_arch = "aarch64")
                ))]
                self.cpu.forget_jit_translations();
            }
            let icache_epoch = platform.remote_icache_epoch(self.id);
            if icache_epoch != self.last_remote_icache_epoch {
                self.last_remote_icache_epoch = icache_epoch;
                // Regions whose instructions did not change stay valid.
                #[cfg(all(
                    feature = "smir-jit",
                    any(target_arch = "x86_64", target_arch = "aarch64")
                ))]
                self.cpu.recheck_jit_code();
            }
            // Honor any pending SBI HSM hart_start request for this hart.
            if let Some(req) = platform.take_hart_start(self.id) {
                self.cpu.set_privilege(Priv::Supervisor);
                self.cpu.set_pc(req.start_addr);
                self.cpu.set_x(10, u64::from(self.id));
                self.cpu.set_x(11, req.opaque);
                self.waiting_for_interrupt = false;
                self.halted = false;
                self.cpu.attempt_log().change(Change::Started);
            }
            if let Some(signals) = platform.sample(self.id)? {
                self.cpu.set_time(signals.time);
                self.cpu
                    .set_interrupt_pending(1 << cause::INT_M_SOFTWARE, signals.software);
                self.cpu
                    .set_interrupt_pending(1 << cause::INT_M_TIMER, signals.timer);
                if let Some((machine, supervisor)) = signals.external {
                    self.cpu
                        .set_interrupt_pending(1 << cause::INT_M_EXTERNAL, machine);
                    self.cpu
                        .set_interrupt_pending(1 << cause::INT_S_EXTERNAL, supervisor);
                }
            }
        }
        Ok(())
    }

    fn required_private_checkpoint_kind(&self) -> Option<u32> {
        Some(rax_contracts::backend_context::RISCV_CONTEXT)
    }

    fn validate_checkpoint_for_machine(
        &self,
        config: &rax_config::CheckpointConfig,
        state: &CpuState,
        emulator: &rax_state::x86_64::emulator::EmulatorState,
        context: Option<&rax_contracts::backend_context::BackendContext>,
    ) -> Result<()> {
        self.validate_checkpoint_context(state, emulator, context)?;
        let profile = match context {
            Some(context) => self.context_configuration(&context.data)?,
            None => *self.cpu.config(),
        };
        if config.arch != rax_core::guest::ArchKind::Riscv64
            || profile.xlen != rax_isa_riscv::Xlen::Rv64
        {
            return Err(Error::InvalidConfig(
                "Riscv64 checkpoint requires an RV64 backend profile".into(),
            ));
        }
        if context.is_none() && self.pending_software_mmio_write()?.is_some() {
            return Err(Error::InvalidConfig(format!(
                "pending software MMIO write on hart {} requires a complete checkpoint",
                self.id
            )));
        }
        Ok(())
    }

    fn riscv_configuration(&self) -> Option<RiscVConfig> {
        Some(*self.cpu.config())
    }

    fn capture_backend_context_for_mapping(
        &self,
        memory: &GuestMemoryMmap,
    ) -> Result<Option<rax_contracts::backend_context::BackendContext>> {
        Ok(Some(rax_contracts::backend_context::BackendContext {
            kind: rax_contracts::backend_context::RISCV_CONTEXT,
            data: self.context_for_mapping(memory)?,
        }))
    }

    fn mapping_reservation(&self) -> Option<rax_memory::reservations::MappingReservation> {
        Some(self.exclusive.mapping_witness())
    }

    fn reconcile_mapping_reservation(
        &mut self,
        source: &rax_memory::reservations::MappingReservation,
    ) -> Result<()> {
        if !self.exclusive.retain_from(source) {
            self.cpu.clear_reservation();
        }
        Ok(())
    }

    fn capture_backend_context_in_scope(
        &self,
        scope: &rax_checkpoint::CheckpointPublication<'_>,
    ) -> Result<Option<rax_contracts::backend_context::BackendContext>> {
        Ok(Some(rax_contracts::backend_context::BackendContext {
            kind: rax_contracts::backend_context::RISCV_CONTEXT,
            data: self.context_in_scope(scope)?,
        }))
    }

    fn prepare_checkpoint_publication<'scope, 'bindings>(
        &mut self,
        scope: &'scope rax_checkpoint::CheckpointPublication<'bindings>,
    ) -> Result<rax_checkpoint::CpuPublication<'scope, 'bindings>> {
        self.publication(scope)
    }

    fn prepare_checkpoint_replacement(
        &self,
        state: &CpuState,
        emulator: &rax_state::x86_64::emulator::EmulatorState,
        context: Option<&rax_contracts::backend_context::BackendContext>,
        _resources: &rax_checkpoint::resources::PreparedResources,
    ) -> Result<Option<Box<dyn VCpu>>> {
        self.validate_checkpoint_context(state, emulator, context)?;
        let candidate = match context {
            Some(raw) => self.prepare_context(&raw.data)?,
            None => {
                let mut candidate = match &self.user {
                    Some(user) => Self::new_user(
                        self.id,
                        self.physical_memory.clone(),
                        *self.cpu.config(),
                        user.translation.clone(),
                    ),
                    None => Self::build(
                        self.id,
                        self.physical_memory.clone(),
                        *self.cpu.config(),
                        self.devices_enabled,
                        self.platform.clone(),
                    ),
                };
                #[cfg(all(
                    feature = "smir-jit",
                    any(target_arch = "x86_64", target_arch = "aarch64")
                ))]
                {
                    candidate.jit_enabled = self.jit_enabled;
                }
                candidate.stop_ranges = self.stop_ranges.clone();
                candidate.set_state(state)?;
                candidate.set_emulator_state(emulator)?;
                candidate.stage_without_reservation();
                candidate
            }
        };
        Ok(Some(Box::new(candidate)))
    }

    fn capture_backend_context(
        &self,
    ) -> Result<Option<rax_contracts::backend_context::BackendContext>> {
        Ok(Some(rax_contracts::backend_context::BackendContext {
            kind: rax_contracts::backend_context::RISCV_CONTEXT,
            data: self.save_context()?,
        }))
    }

    fn validate_checkpoint_context(
        &self,
        state: &CpuState,
        emulator: &rax_state::x86_64::emulator::EmulatorState,
        context: Option<&rax_contracts::backend_context::BackendContext>,
    ) -> Result<()> {
        self.validate_checkpoint_state(state, emulator)?;
        if let Some(context) = context {
            if context.kind != rax_contracts::backend_context::RISCV_CONTEXT {
                return Err(Error::InvalidConfig(
                    "RISC-V checkpoint context producer differs from target backend".into(),
                ));
            }
            self.validate_context_record(state, &context.data)?;
        }
        Ok(())
    }

    fn restore_checkpoint_context(
        &mut self,
        state: &CpuState,
        emulator: &rax_state::x86_64::emulator::EmulatorState,
        context: Option<&rax_contracts::backend_context::BackendContext>,
    ) -> Result<()> {
        self.validate_checkpoint_context(state, emulator, context)?;
        if let Some(context) = context {
            self.restore_context(&context.data)
        } else {
            self.set_state(state)?;
            self.set_emulator_state(emulator)
        }
    }

    fn run(&mut self) -> Result<VcpuExit> {
        self.ensure_checkpoint_active()?;
        if self.user.is_some() {
            self.refresh_address_space();
        }
        let mut remaining = MAX_ITERS;
        while remaining != 0 {
            let (exit, consumed) = self.step_batch(Caller::Run, remaining)?;
            if let Some(exit) = exit {
                return Ok(exit);
            }
            if self.control_requested() {
                break;
            }
            remaining = remaining.saturating_sub(consumed.max(1));
        }
        // The end of a batch. WFI completes as a hint in user mode, so `Hlt`
        // never reports a halted process hart.
        Ok(VcpuExit::Hlt)
    }

    fn get_state(&self) -> Result<CpuState> {
        let tohost = *self
            .tohost_addr
            .lock()
            .map_err(|_| Error::Emulator("RISC-V tohost lock poisoned during capture".into()))?;
        Ok(CpuState::riscv(self.cpu.public_registers(tohost)))
    }

    fn validate_checkpoint_state(
        &self,
        state: &CpuState,
        _emulator: &rax_state::x86_64::emulator::EmulatorState,
    ) -> Result<()> {
        let CpuState::RiscV(state) = state else {
            return Err(Error::Emulator(
                "expected riscv state for riscv vCPU".to_string(),
            ));
        };
        if let Some(level) = state.regs.privilege {
            RiscVCpu::privilege_from_level(level).ok_or_else(|| {
                Error::Emulator(format!("invalid RISC-V privilege level {level}"))
            })?;
        }
        if let Some(vector) = &state.regs.vector {
            self.cpu
                .validate_vector_state(vector)
                .map_err(Error::Emulator)?;
        }
        drop(self.tohost_addr.lock().map_err(|_| {
            Error::Emulator("RISC-V tohost lock poisoned during restore".to_string())
        })?);
        Ok(())
    }

    fn set_state(&mut self, state: &CpuState) -> Result<()> {
        self.apply_public_state(state)?;
        #[cfg(all(
            feature = "smir-jit",
            any(target_arch = "x86_64", target_arch = "aarch64")
        ))]
        self.cpu.clear_jit_cache();
        self.cpu.clear_reservation();
        self.wake();
        if let Some(user) = self.user.as_mut() {
            user.trap = None;
        }
        Ok(())
    }

    fn get_emulator_state(&self) -> Option<rax_state::x86_64::emulator::EmulatorState> {
        (self.user.is_none() && self.halted).then(|| rax_state::x86_64::emulator::EmulatorState {
            halted: true,
            ..Default::default()
        })
    }

    fn set_emulator_state(
        &mut self,
        state: &rax_state::x86_64::emulator::EmulatorState,
    ) -> Result<()> {
        // Legacy checkpoints have a generic halt bit. A complete RISC-V
        // context carries the authoritative halt and interrupt-wait state.
        if self.user.is_none() {
            self.halted = state.halted;
            if self.halted {
                self.waiting_for_interrupt = false;
            }
        }
        Ok(())
    }

    fn update_state(&mut self, state: &CpuState) -> Result<()> {
        self.apply_public_state(state)
    }

    fn complete_io_in(&mut self, _data: &[u8]) {
        // UART reads are serviced synchronously inside the bridge; no resume
        // state is pending.
    }

    fn pending_software_mmio_write(&self) -> Result<Option<VcpuExit>> {
        if !self.uart_write_issued {
            return Ok(None);
        }
        let pending = self
            .pending
            .lock()
            .map_err(|_| Error::Emulator("RISC-V event queue poisoned".into()))?;
        let Some(PendingEvent::MmioWrite { addr, data }) = pending.front() else {
            return Err(Error::Emulator(
                "issued RISC-V UART write is missing".into(),
            ));
        };
        Ok(Some(VcpuExit::MmioWrite {
            addr: *addr,
            data: data.clone(),
        }))
    }

    fn complete_io_out(&mut self) -> Result<()> {
        if self.uart_write_issued {
            let mut pending = self
                .pending
                .lock()
                .map_err(|_| Error::Emulator("RISC-V event queue poisoned".into()))?;
            if !matches!(pending.front(), Some(PendingEvent::MmioWrite { .. })) {
                return Err(Error::Emulator(
                    "issued RISC-V UART write is missing".into(),
                ));
            }
            pending.pop_front();
            self.uart_write_issued = false;
        }
        Ok(())
    }

    fn id(&self) -> u32 {
        self.id
    }

    fn instruction_count(&self) -> u64 {
        let ecalls = self.user.as_ref().map_or(0, |user| user.ecalls);
        self.cpu.instret().wrapping_add(ecalls)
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
        self.cpu.find_frame(address)
    }

    fn current_pc(&self) -> u64 {
        self.cpu.pc()
    }

    fn set_current_pc(&mut self, pc: u64) -> Result<()> {
        self.cpu.set_pc(pc);
        Ok(())
    }

    fn wake(&mut self) {
        self.halted = false;
        self.waiting_for_interrupt = false;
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
        Ok(self.step_batch(Caller::Run, 1)?.0)
    }

    fn step_insns(
        &mut self,
        budget: u64,
        until: Option<u64>,
        attempted: &mut u64,
    ) -> Result<Option<VcpuExit>> {
        self.step_until(budget, until, attempted, OwnerChanges::Possible)
    }

    fn continue_insns(
        &mut self,
        budget: u64,
        until: Option<u64>,
        attempted: &mut u64,
    ) -> Result<Option<VcpuExit>> {
        self.step_until(budget, until, attempted, OwnerChanges::None)
    }

    fn set_stop_ranges(&mut self, stops: &Arc<StopRanges>) -> bool {
        self.stop_ranges = Arc::clone(stops);
        true
    }

    fn run_retirement_budget(&mut self, budget: u64) -> Result<RetirementRun> {
        self.run_budget(budget, None)
    }

    fn run_retirement_budget_until(
        &mut self,
        budget: u64,
        stops: &Arc<StopRanges>,
    ) -> Result<RetirementRun> {
        self.run_budget(budget, Some(stops).filter(|stops| !stops.is_empty()))
    }
}

impl RiscVVcpu {
    fn run_budget(
        &mut self,
        budget: u64,
        stops: Option<&Arc<StopRanges>>,
    ) -> Result<RetirementRun> {
        let mut result = self.run_steps(budget, stops);
        // Each step samples its inputs before executing. Publish again at the
        // exposed boundary, after the last completed instruction has advanced
        // the clock. The system counter records only completed retirement.
        if budget != 0
            && !matches!(result.stop, RetirementStop::Fault(_))
            && let Err(error) = self.poll_vm_clock()
        {
            result.stop = RetirementStop::Fault(error);
        }
        Ok(result)
    }
}

#[cfg(test)]
mod user_tests;

#[cfg(test)]
mod state_tests;

#[cfg(test)]
mod checkpoint_lock_tests {
    use super::*;
    use vm_memory::GuestAddress;

    #[test]
    fn poisoned_tohost_rejects_restore_before_register_assignment() {
        let memory = Arc::new(GuestMemoryMmap::from_ranges(&[(GuestAddress(0), 4096)]).unwrap());
        let mut cpu = RiscVVcpu::new(0, memory);
        let before = rax_core::codec::serialize(&cpu.get_state().unwrap()).unwrap();
        let mut state = cpu.get_state().unwrap();
        let CpuState::RiscV(regs) = &mut state else {
            unreachable!()
        };
        regs.regs.x[5] = 0x12345678;
        let shared = cpu.tohost_addr.clone();
        assert!(
            std::thread::spawn(move || {
                let _guard = shared.lock().unwrap();
                panic!("owned tohost poison fixture");
            })
            .join()
            .is_err()
        );
        assert!(
            cpu.validate_checkpoint_state(&state, &Default::default())
                .is_err()
        );
        assert!(cpu.set_state(&state).is_err());
        // get_state also reads tohost. Recover only the test lock marker;
        // state itself must be exactly as captured before the failed restore.
        cpu.tohost_addr.clear_poison();
        assert_eq!(
            rax_core::codec::serialize(&cpu.get_state().unwrap()).unwrap(),
            before
        );
    }
}

#[cfg(test)]
mod reservation_tests;

#[cfg(test)]
mod platform_tests;

#[cfg(all(
    test,
    feature = "smir-jit",
    any(target_arch = "x86_64", target_arch = "aarch64")
))]
mod batch_tests;

#[cfg(all(
    test,
    feature = "smir-jit",
    any(target_arch = "x86_64", target_arch = "aarch64")
))]
mod jit_tests;

#[cfg(all(
    test,
    feature = "smir-jit",
    any(target_arch = "x86_64", target_arch = "aarch64")
))]
mod native_device_tests;

#[cfg(all(
    test,
    feature = "smir-jit",
    any(target_arch = "x86_64", target_arch = "aarch64")
))]
mod native_machine_tests;

#[cfg(all(
    test,
    feature = "smir-jit",
    any(target_arch = "x86_64", target_arch = "aarch64")
))]
mod native_random_tests;

#[cfg(all(
    test,
    feature = "smir-jit",
    any(target_arch = "x86_64", target_arch = "aarch64")
))]
mod native_trap_tests;
