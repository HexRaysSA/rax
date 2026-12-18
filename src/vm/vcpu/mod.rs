//! CPU abstraction layer.
//!
//! This module provides backend-agnostic types and traits for CPU emulation.

pub(crate) mod budget;
pub use budget::{DEFAULT_RETIREMENT_QUANTUM, RetirementRun, RetirementStop};
mod checkpoint_capture;
mod checkpoint_io;
pub use checkpoint_capture::PreparedCheckpointCapture;
pub use checkpoint_io::{CheckpointIoReply, CheckpointIoState};

#[cfg(feature = "debug")]
mod debug_memory;
#[cfg(feature = "debug")]
mod debugger;
pub mod exit;
#[cfg(feature = "debug")]
pub use debug_memory::{DebugAddressSpace, X86DebugPaging};
#[cfg(feature = "debug")]
pub use debugger::DebuggerControls;
mod power;
pub use rax_state::snapshot as state;

pub use exit::VcpuExit;
pub use power::CpuPowerRequest;
pub use state::{
    Aarch32CpuState, Aarch32Registers, Aarch32SystemRegisters, Aarch64CpuState,
    Aarch64ExecutionState, Aarch64Registers, Aarch64SystemRegisters, CortexMCpuState,
    CortexMRegisters, CortexMSystemRegisters, CpuState, DescriptorTable, HexagonCpuState,
    HexagonRegisters, Registers, RiscVCpuState, RiscVRegisters, RiscVVectorState, Segment,
    SystemRegisters, X86_64CpuState,
};

use crate::error::{Error, Result};

/// Idle observation after the coordinator has synchronized pending interrupts.
pub enum ClockIdle {
    Runnable,
    Waiting { timer_delay_quanta: Option<u128> },
}

/// Native host scheduling interval; this does not describe guest retirement.
pub const DEFAULT_HOST_SLICE: std::time::Duration = std::time::Duration::from_millis(10);

/// Intent of a guest memory access, used by [`VCpu::translate_addr`] to select
/// the correct permission check when walking translation structures, and to tag
/// recorded accesses ([`MemRecord`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub enum MemAccess {
    /// Data read.
    Read,
    /// Data write.
    Write,
    /// Instruction fetch.
    Exec,
}

/// A single recorded guest memory access, surfaced to embedders via per-access
/// memory hooks. Produced by backends that implement [`VCpu::set_mem_recording`]
/// and collected through [`VCpu::drain_mem_records`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct MemRecord {
    /// Kind of access: [`MemAccess::Read`], [`MemAccess::Write`], or
    /// [`MemAccess::Exec`] (instruction fetch).
    pub access: MemAccess,
    /// Guest virtual/linear address of the access.
    pub addr: u64,
    /// Access width in bytes.
    pub size: u8,
    /// The value read or written, little-endian, truncated to 64 bits (the low
    /// 8 bytes for wider vector accesses; 0 for fetches).
    pub value: u64,
    /// Address of the instruction that performed the access, when the backend
    /// knows it. Instruction-fetch records carry the fetch address. Backends
    /// that do not track RIP per access report zero.
    pub rip: u64,
}

/// Abstract vCPU interface.
///
/// This trait is implemented by both KVM and emulator backends.
pub trait VCpu: Send {
    /// Test instrumentation only; never part of a checkpoint or public ABI.
    #[cfg(test)]
    fn bounded_native_test_count(&self) -> u64 {
        0
    }
    /// Run the vCPU until an exit condition.
    fn run(&mut self) -> Result<VcpuExit>;

    /// Return the asynchronous cross-thread wakeup / exit-request handle for
    /// this vCPU, when supported by the backend.
    fn kick_handle(&self) -> Option<std::sync::Arc<crate::vm::sync::VcpuKick>> {
        None
    }

    /// Whether this backend implements [`VCpu::run_host_slice`]. Individual
    /// host capabilities or intervals can still be rejected before entry.
    fn supports_host_slices(&self) -> bool {
        false
    }

    /// Refresh scheduling eligibility owned by a native interrupt controller.
    /// `Some(false)` waits for native startup; `Some(true)` permits finite host
    /// entry, including a halted CPU which can wake on a native interrupt.
    /// `None` preserves coordinator ownership or defers observation until a
    /// pending native I/O completion has been drained. Implementations may
    /// process pending controller events, so this requires exclusive CPU access.
    fn native_run_eligibility(&mut self) -> Result<Option<bool>> {
        Ok(None)
    }

    /// Use a finite native-entry deadline for a positive host scheduling interval.
    /// `None` yields to the scheduler without fabricating a guest exit or an
    /// instruction-retirement count. Actual guest exits are returned as `Some`.
    /// Prepared exits retain priority over an expired entry deadline. The
    /// deadline belongs to this call and must not enter guest checkpoint state.
    /// The default rejects before entry and never falls back to unbounded run.
    fn run_host_slice(&mut self, _limit: std::time::Duration) -> Result<Option<VcpuExit>> {
        Err(Error::InvalidConfig(
            "time-bounded host entry is not supported by this backend".into(),
        ))
    }

    /// Begin a bounded host slice for a coordinator that manages several
    /// native CPUs. A successful post must be collected before checkpoint,
    /// device dispatch, or another post on the same CPU.
    #[doc(hidden)]
    fn post_host_slice(&mut self, _limit: std::time::Duration) -> Result<()> {
        Err(Error::InvalidConfig(
            "asynchronous host entry is not supported by this backend".into(),
        ))
    }

    /// Post a bounded entry with controller-owned interrupt window hints.
    #[doc(hidden)]
    fn post_coordinated_host_slice(
        &mut self,
        limit: std::time::Duration,
        _pending_maskable_irq: bool,
        _pending_nmi: bool,
    ) -> Result<()> {
        self.post_host_slice(limit)
    }

    /// Wait for the CPU's previously posted entry. Its exit and I/O ownership
    /// have the same semantics as the synchronous host-slice path.
    #[doc(hidden)]
    fn collect_host_slice(&mut self) -> Result<Option<VcpuExit>> {
        Err(Error::InvalidConfig(
            "no asynchronous host entry is available for this backend".into(),
        ))
    }

    /// A coordinated host slice may yield early when the guest can accept a
    /// pending controller-owned maskable interrupt. The caller retains the
    /// interrupt and retries normal arbitration after a yield.
    fn run_coordinated_host_slice(
        &mut self,
        limit: std::time::Duration,
        _pending_maskable_irq: bool,
    ) -> Result<Option<VcpuExit>> {
        self.run_host_slice(limit)
    }

    /// Extend coordinated entry with a controller-owned NMI readiness hint.
    /// Both hints remain with the caller after a scheduling yield.
    fn run_coordinated_host_slice_with_events(
        &mut self,
        limit: std::time::Duration,
        pending_maskable_irq: bool,
        _pending_nmi: bool,
    ) -> Result<Option<VcpuExit>> {
        self.run_coordinated_host_slice(limit, pending_maskable_irq)
    }

    /// Execute at most `budget` retired units, preserving the reason for yield.
    /// One Hexagon packet is one unit. A zero budget performs no execution.
    /// Non-stepping backends reject before entry; there is no unbounded fallback.
    /// A delivered exception/interrupt with no retirement returns StateChange.
    /// A backend fault retains previously retired work in RetirementRun instead
    /// of losing that progress through an outer error. See RetirementStop.
    fn run_retirement_budget(&mut self, budget: u64) -> Result<RetirementRun> {
        budget::run(self, budget, budget::ErrorRetirement::NoRetirement)
    }

    /// Execute exactly one guest instruction.
    ///
    /// Returns `Ok(Some(exit))` when the instruction produced a synchronous
    /// exit condition (HLT, port/MMIO I/O, software interrupt, ...), or
    /// `Ok(None)` to indicate the vCPU should continue at the next instruction.
    ///
    /// Faults the backend can deliver to the guest (page faults, #GP) are
    /// handled internally exactly as they are by [`VCpu::run`], so single
    /// stepping observes identical architectural behaviour to free-running
    /// execution. Backends that cannot single-step return
    /// [`Error::InvalidConfig`]; callers should consult
    /// [`VCpu::supports_stepping`] first.
    fn step_insn(&mut self) -> Result<Option<VcpuExit>> {
        Err(Error::InvalidConfig(
            "single-instruction stepping is not supported by this backend".to_string(),
        ))
    }

    /// Whether [`VCpu::step_insn`] is implemented by this backend.
    fn supports_stepping(&self) -> bool {
        false
    }

    /// Refresh VM-clock-driven platform outputs without executing or retiring
    /// an instruction. Implementations retain their owning clock; the caller's
    /// ambient clock must not redirect another CPU's timers.
    fn poll_vm_clock(&mut self) -> Result<()> {
        Ok(())
    }

    /// Report an architectural wait and the next timer output transition.
    /// Delays are in thirds of a nanosecond in the owning VM's clock domain.
    /// Backends without this contract keep the coordinator from advancing.
    fn clock_idle(&self) -> Result<ClockIdle> {
        Ok(ClockIdle::Runnable)
    }

    /// Translate a guest virtual/linear address to a guest-physical address
    /// using the backend's current paging/translation state.
    ///
    /// Backends with no active translation stage (paging disabled, or a flat
    /// address space) return the input unchanged. This is intended for
    /// tooling/debugger-style access: it never sets accessed/dirty bits and
    /// never injects a fault — a translation failure is reported as `Err`.
    fn translate_addr(&mut self, vaddr: u64, _access: MemAccess) -> Result<u64> {
        Ok(vaddr)
    }

    /// Reset architectural state to this backend's power-on defaults, clearing
    /// the run state (halt/wait) and resetting registers. Attached guest memory
    /// is left untouched. The default reports that reset is unsupported so the
    /// caller can fall back to an explicit state load.
    fn reset(&mut self) -> Result<()> {
        Err(Error::InvalidConfig(
            "architectural reset is not supported by this backend".to_string(),
        ))
    }

    /// The current program counter / instruction pointer. Cheap fast path used
    /// by stepping and hook dispatch; the default reads it from a full state
    /// snapshot, which backends may override for efficiency.
    fn current_pc(&self) -> u64 {
        self.get_state().map(|s| s.pc()).unwrap_or(0)
    }

    /// Deliver an x86 INIT signal while preserving state that INIT leaves unchanged.
    /// Secondary startup/wait-for-SIPI ownership belongs to the VMM coordinator.
    fn deliver_init(&mut self) -> Result<()> {
        Err(Error::InvalidConfig(
            "INIT delivery is not supported by this backend".into(),
        ))
    }

    /// Install the reset state and return width/EL selected by PSCI CPU_ON.
    /// This low-level operation leaves request acknowledgement to the caller.
    fn start_aarch64_cpu(&mut self, _entry: u64, _context: u64, _pstate: u64) -> Result<()> {
        Err(Error::InvalidConfig(
            "AArch64 startup is not supported by this backend".into(),
        ))
    }

    /// Install a requested PSCI entry state and acknowledge the request.
    /// Backends sharing a firmware power lock must serialize both updates
    /// against VM shutdown. The VMM publishes the online bit on success.
    fn start_coordinated_aarch64_cpu(
        &mut self,
        vm: &dyn crate::backend::Vm,
        entry: u64,
        context: u64,
        pstate: u64,
    ) -> Result<()> {
        self.start_aarch64_cpu(entry, context, pstate)?;
        vm.complete_cpu_start(self.id())
    }

    /// Leave a halted or waiting state (x86 `HLT`, AArch64 `WFI`/`WFE`, a
    /// latched shutdown) so the next `run` or `step_insn` executes from the
    /// current PC. Embedders call it when they explicitly restart execution;
    /// guests leave these states through interrupts as usual. Backends without
    /// such a state keep the default no-op.
    fn wake(&mut self) {}

    /// Set only the program counter, preserving all other architectural and
    /// backend execution state. Backends should override this when loading a
    /// full [`CpuState`] has reset semantics or omits implementation-private
    /// state such as vector registers or monotonic counters.
    fn set_current_pc(&mut self, pc: u64) -> Result<()> {
        let mut state = self.get_state()?;
        match &mut state {
            CpuState::X86_64(s) => s.regs.rip = pc,
            CpuState::Aarch64(s) => s.regs.pc = pc,
            CpuState::Aarch32(s) => s.regs.pc = pc as u32,
            CpuState::CortexM(s) => s.regs.pc = pc as u32,
            CpuState::RiscV(s) => s.regs.pc = pc,
            CpuState::Hexagon(s) => s.regs.set_pc(pc as u32),
            CpuState::Ebpf(s) => s.regs.pc = pc,
        }
        self.set_state(&state)
    }

    /// Whether this backend records per-access memory events (load/store/fetch)
    /// for memory hooks.
    fn supports_mem_hooks(&self) -> bool {
        false
    }

    /// Enable or disable recording of individual guest memory accesses. While
    /// enabled, every data load/store and instruction fetch is appended to an
    /// internal buffer drained by [`VCpu::drain_mem_records`]. Recording is off
    /// by default and has near-zero cost when disabled. Backends without support
    /// treat this as a no-op.
    fn set_mem_recording(&mut self, _on: bool) {
        let _ = _on;
    }

    /// Append all buffered memory-access records to `out` and clear the buffer.
    /// No-op on backends that do not record.
    fn drain_mem_records(&mut self, _out: &mut Vec<MemRecord>) {}

    /// Get general-purpose registers (x86_64 only).
    fn get_regs(&self) -> Result<Registers> {
        match self.get_state()? {
            CpuState::X86_64(state) => Ok(state.regs),
            _ => Err(Error::InvalidConfig(
                "register access is only supported for x86_64".to_string(),
            )),
        }
    }

    /// Set general-purpose registers (x86_64 only).
    fn set_regs(&mut self, regs: &Registers) -> Result<()> {
        match self.get_state()? {
            CpuState::X86_64(state) => self.set_state(&CpuState::x86_64(regs.clone(), state.sregs)),
            _ => Err(Error::InvalidConfig(
                "register access is only supported for x86_64".to_string(),
            )),
        }
    }

    /// Get system registers (x86_64 only).
    fn get_sregs(&self) -> Result<SystemRegisters> {
        match self.get_state()? {
            CpuState::X86_64(state) => Ok(state.sregs),
            _ => Err(Error::InvalidConfig(
                "system register access is only supported for x86_64".to_string(),
            )),
        }
    }

    /// Set system registers (x86_64 only).
    fn set_sregs(&mut self, sregs: &SystemRegisters) -> Result<()> {
        match self.get_state()? {
            CpuState::X86_64(state) => self.set_state(&CpuState::x86_64(state.regs, sregs.clone())),
            _ => Err(Error::InvalidConfig(
                "system register access is only supported for x86_64".to_string(),
            )),
        }
    }

    /// Get this backend's public architectural register projection. Private
    /// controls, banked registers and in-flight state may require a separate
    /// backend context; this projection alone does not establish a checkpoint.
    fn get_state(&self) -> Result<CpuState>;

    /// Set the public architectural register projection. Private-state/reset
    /// semantics are backend-specific; this is not a complete checkpoint import.
    fn set_state(&mut self, state: &CpuState) -> Result<()>;

    /// Update the exported architectural register state without resetting
    /// implementation-private runtime state (for example monotonic execution
    /// counters, pending device state, or debugger configuration).  Register
    /// APIs use this path after modifying a snapshot returned by
    /// [`VCpu::get_state`].  Backends whose `set_state` operation is already a
    /// non-destructive overlay may use the default implementation.
    fn update_state(&mut self, state: &CpuState) -> Result<()> {
        self.set_state(state)
    }

    /// Complete an I/O in operation by providing the data read from the device.
    fn complete_io_in(&mut self, data: &[u8]);

    /// A software port transaction already issued at the saved execution boundary.
    /// The VMM services this request before it enters any vCPU on resume.
    #[doc(hidden)]
    fn pending_software_port_io(&self) -> Result<Option<VcpuExit>> {
        Ok(None)
    }

    /// A software MMIO write issued by the previous coordinated turn but
    /// still awaiting device dispatch.
    #[doc(hidden)]
    fn pending_software_mmio_write(&self) -> Result<Option<VcpuExit>> {
        Ok(None)
    }

    /// Recover native device I/O retained at a stopped checkpoint or failed turn.
    /// Report a retained terminal exit or an I/O exit that still needs device
    /// dispatch. A backend may finish a staged reply or acknowledged write
    /// without entering guest code. The VMM calls this before resuming peers.
    #[doc(hidden)]
    fn resume_native_device_io(&mut self) -> Result<Option<VcpuExit>> {
        Ok(None)
    }

    /// Retry a received port reply. A returned result means the port has
    /// already been read and the device must not be called again.
    #[doc(hidden)]
    fn retry_software_port_input(&mut self) -> Option<Result<()>> {
        None
    }

    /// Retain a software port write until the VMM dispatches and acknowledges
    /// it. Return true when dispatch must precede any pending CPU reset.
    #[doc(hidden)]
    fn stage_software_port_output(&mut self, _port: u16, _data: &[u8]) -> bool {
        false
    }

    /// Acknowledge a successfully dispatched output exit. Backends that stage
    /// an output retain its operand and re-emit it until this call succeeds.
    /// A checkpoint after successful dispatch must include the acknowledgement
    /// to avoid replay. A failed dispatch leaves the write unacknowledged.
    fn complete_io_out(&mut self) -> Result<()> {
        Ok(())
    }

    /// Surface a failed or still-pending completion before further execution
    /// or an automatic checkpoint. Fallible SDK backends latch their status in
    /// the compatibility `complete_io_in` callback and report it here.
    fn io_completion_result(&self) -> Result<()> {
        Ok(())
    }

    /// Inject an external interrupt (hardware IRQ).
    /// Returns Ok(true) if the interrupt was injected, Ok(false) if interrupts are disabled.
    fn inject_interrupt(&mut self, vector: u8) -> Result<bool> {
        // Default implementation does nothing
        let _ = vector;
        Ok(false)
    }

    /// Check if interrupts are enabled and can be injected.
    fn can_inject_interrupt(&self) -> bool {
        false
    }

    /// Hint that an external interrupt controller has a pending maskable IRQ
    /// waiting for the guest interrupt window (`RFLAGS.IF = 1` without an
    /// active STI/MOV-SS shadow). Software backends that run multi-instruction
    /// slices exit on the first legal instruction boundary where
    /// `can_inject_interrupt()` becomes true so short `STI; MWAIT; CLI` or
    /// `STI; NOP; RET` windows are never missed.
    fn request_interrupt_window(&mut self, _requested: bool) {}

    /// Whether the PC's PIC signal bypasses the virtual-wire LINT0 route.
    /// The fixed xAPIC profile keeps global APIC enable set. Backends admitting
    /// writes to IA32_APIC_BASE's global enable bit report that state here.
    #[doc(hidden)]
    fn pc_pic_bypasses_lint0(&self) -> Result<bool> {
        Ok(false)
    }

    /// Inject a Non-Maskable Interrupt (NMI).
    /// NMIs are delivered regardless of the IF flag.
    /// Returns Ok(true) if delivered, Ok(false) if blocked (e.g., during NMI handling).
    fn inject_nmi(&mut self) -> Result<bool> {
        Ok(false)
    }

    /// Attach the VMM-owned local APIC for this processor. Software backends
    /// route guest LAPIC MMIO to this same controller. Backends with native
    /// interrupt controllers retain their backend-specific ownership contract.
    fn attach_local_apic(
        &mut self,
        _lapic: std::sync::Arc<std::sync::Mutex<crate::devices::lapic::LocalApic>>,
    ) {
    }

    /// Bind PC I/O APIC MMIO to the same controller used by IRQs/checkpoints.
    fn attach_ioapic(
        &mut self,
        _ioapic: std::sync::Arc<std::sync::Mutex<crate::devices::ioapic::IoApic>>,
    ) {
    }

    /// Bind PC HPET MMIO to the same device polled by the VMM.
    fn attach_hpet(&mut self, _hpet: std::sync::Arc<std::sync::Mutex<crate::devices::hpet::Hpet>>) {
    }

    /// Attach the shared PL011 console device so the vCPU's memory bridge can
    /// service UART MMIO synchronously against the same instance the VMM
    /// feeds with host console input. Default no-op — only the AArch64
    /// emulator backend uses it.
    fn attach_pl011(
        &mut self,
        _base: u64,
        _uart: std::sync::Arc<std::sync::Mutex<crate::devices::pl011::Pl011>>,
    ) {
    }

    /// Attach the shared Samsung S3C UART console device (ARMv6/S3C64xx
    /// machines). Default no-op.
    fn attach_s3c_uart(
        &mut self,
        _uart: std::sync::Arc<std::sync::Mutex<crate::devices::s3c64xx::S3cUart>>,
    ) {
    }

    fn arm926_input(&mut self, _event: crate::host::board::Command) -> Result<()> {
        Err(Error::InvalidConfig("no ARM926 input port".into()))
    }

    /// Attach a shared console RX queue for ARM926EJ-S Versatile/PB and Integrator/CP boards.
    fn attach_arm926_console_rx(&mut self, _rx: std::sync::Arc<std::sync::Mutex<Vec<u8>>>) {}

    /// Attach the PCI host bridge so the emulator MMU can divert a physical
    /// MMIO aperture from RAM to PCI device BAR handlers. `ap_base..ap_end`
    /// bounds that aperture. Default no-op — only the x86_64 emulator backend
    /// implements MMIO-BAR routing.
    fn set_pci_bridge(
        &mut self,
        _bridge: std::sync::Arc<std::sync::Mutex<crate::devices::pci::PciStub>>,
        _ap_base: u64,
        _ap_end: u64,
    ) {
    }

    /// Attach x86_64 real-mode BIOS state for El-Torito boot. Default no-op —
    /// only the x86_64 emulator backend services BIOS interrupts directly.
    fn attach_x86_64_bios(&mut self, _cdrom: Option<std::sync::Arc<Vec<u8>>>, _mem_bytes: u64) {}

    /// Retain immutable boot attachment and reported memory across CPU reset.
    fn x86_bios_binding(&self) -> Option<(Option<std::sync::Arc<Vec<u8>>>, u64)> {
        None
    }

    /// Enable or disable single-step mode for debugging.
    #[cfg(feature = "debug")]
    fn set_single_step(&mut self, enabled: bool) {
        let _ = enabled;
    }

    /// Check if single-step mode is enabled.
    #[cfg(feature = "debug")]
    fn is_single_step(&self) -> bool {
        false
    }

    /// Mark whether an external debugger is controlling this vCPU.
    ///
    /// Software backends use this to keep debug execution precise (for example by
    /// disabling JIT tiers). Hardware backends may ignore it.
    #[cfg(feature = "debug")]
    fn set_debugger_active(&mut self, active: bool) {
        let _ = active;
    }

    /// Host overlay carried by a prepared CPU replacement, when represented.
    /// A whole-VM restore binds this to the current target debugger session.
    #[cfg(feature = "debug")]
    fn debugger_controls(&self) -> Option<DebuggerControls> {
        None
    }

    /// Bind a prepared replacement before it or RAM can become live.
    /// Providers exporting controls implement this without altering guest state.
    /// Source-only host notifications must not complete the target's requests;
    /// guest exceptions and pending device effects retain their imported state.
    #[cfg(feature = "debug")]
    fn bind_debugger_controls(&mut self, _controls: &DebuggerControls) -> Result<()> {
        Err(crate::error::Error::InvalidConfig(
            "CPU replacement cannot bind target debugger controls".into(),
        ))
    }

    /// Snapshot the selected CPU's address space without executing a guest access.
    #[cfg(feature = "debug")]
    fn debug_address_space(&self) -> Result<DebugAddressSpace> {
        Ok(DebugAddressSpace::Physical)
    }

    /// Prepare code/translation caches before a stopped debugger RAM publication.
    #[cfg(feature = "debug")]
    fn debug_memory_changed(&mut self, pages: &[u64]) -> Result<()> {
        for &page in pages {
            self.invalidate_code_cache(page);
        }
        Ok(())
    }

    /// Whether internal execute breakpoints can be installed on this CPU.
    #[cfg(feature = "debug")]
    fn supports_debug_breakpoints(&self) -> bool {
        false
    }

    /// Set an internal debugger execute breakpoint.
    ///
    /// This must not modify guest memory: guest-owned `INT3` instructions and
    /// anti-debug code that reads its own text must continue to observe the
    /// original bytes.
    #[cfg(feature = "debug")]
    fn set_debug_breakpoint(&mut self, addr: u64) -> Result<()> {
        let _ = addr;
        Err(Error::InvalidConfig(
            "internal debugger breakpoints are not supported by this backend".to_string(),
        ))
    }

    /// Clear an internal debugger execute breakpoint.
    #[cfg(feature = "debug")]
    fn clear_debug_breakpoint(&mut self, addr: u64) -> Result<()> {
        let _ = addr;
        Err(Error::InvalidConfig(
            "internal debugger breakpoints are not supported by this backend".to_string(),
        ))
    }

    /// Invalidate any cached instruction decodes for the given address.
    /// Called when modifying code memory (e.g., for software breakpoints).
    #[cfg(feature = "debug")]
    fn invalidate_code_cache(&mut self, addr: u64) {
        let _ = addr;
    }

    /// Get vCPU ID.
    fn id(&self) -> u32;

    /// Current bootstrap role used by x86 INIT. Static-role adapters retain
    /// CPU zero; backends with writable IA32_APIC_BASE override this query.
    fn is_bootstrap_processor(&self) -> Result<bool> {
        Ok(self.id() == 0)
    }

    /// Get current instruction count (for snapshotting).
    fn instruction_count(&self) -> u64 {
        0
    }

    /// Pure checkpoint admission before any live state changes. Backends should
    /// validate private/profile-dependent state here as well. Native setter I/O
    /// may still fail later; this hook does not promise hardware transactions.
    fn validate_checkpoint_state(
        &self,
        state: &CpuState,
        _emulator: &crate::vm::snapshot::EmulatorState,
    ) -> Result<()> {
        if std::mem::discriminant(state) != std::mem::discriminant(&self.get_state()?) {
            return Err(Error::InvalidConfig(
                "checkpoint CPU kind does not match target vCPU".to_string(),
            ));
        }
        Ok(())
    }

    /// Capture additional backend-owned state, without replacing the stable
    /// public register and legacy emulator projections. The producer's format
    /// must include its version and admit all bytes before changing live state.
    fn capture_backend_context(&self) -> Result<Option<crate::vm::snapshot::BackendContext>> {
        Ok(None)
    }

    /// Required per-CPU producer when a bundle carries a private context set.
    /// An absent section retains legacy projection compatibility. Shared
    /// backend graphs may impose stricter requirements independently.
    fn required_private_checkpoint_kind(&self) -> Option<u32> {
        None
    }

    /// Admit this CPU for a legacy checkpoint that projects only CPU 0.
    /// Native implementations can use the caller's stopped boundary to reject
    /// in-flight work even when no register projection is requested.
    fn capture_legacy_checkpoint_projection(
        &self,
        _boundary: &crate::backend::CheckpointBoundary<'_>,
        bootstrap: bool,
    ) -> Result<Option<crate::vm::snapshot::CpuSnapshot>> {
        if !bootstrap {
            return Ok(None);
        }
        Ok(Some(crate::vm::snapshot::CpuSnapshot {
            state: self.get_state()?,
            emulator: self.get_emulator_state().unwrap_or_default(),
        }))
    }

    /// Capture a public/private pair at the caller's backend boundary. Native
    /// producers override this to derive both projections from one capture.
    /// A RAM scope is supplied during complete capture; rollback preparation
    /// can take a stopped CPU record before physical publication begins.
    fn capture_checkpoint_record(
        &self,
        _boundary: &crate::backend::CheckpointBoundary<'_>,
        scope: Option<&crate::vm::memory::checkpoint::CheckpointPublication<'_>>,
    ) -> Result<(
        crate::vm::snapshot::CpuSnapshot,
        Option<crate::vm::snapshot::BackendContext>,
    )> {
        let public = crate::vm::snapshot::CpuSnapshot {
            state: self.get_state()?,
            emulator: self.get_emulator_state().unwrap_or_default(),
        };
        let private = match scope {
            Some(scope) => self.capture_backend_context_in_scope(scope)?,
            None => self.capture_backend_context()?,
        };
        Ok((public, private))
    }

    /// Restore through an already-held backend exclusion boundary. Ordinary
    /// standalone imports retain their existing entry point and semantics.
    fn restore_checkpoint_record(
        &mut self,
        _boundary: &crate::backend::CheckpointBoundary<'_>,
        state: &CpuState,
        emulator: &crate::vm::snapshot::EmulatorState,
        context: Option<&crate::vm::snapshot::BackendContext>,
    ) -> Result<()> {
        self.restore_checkpoint_context(state, emulator, context)
    }

    /// Restore a destination backup after a failed hardware transaction.
    /// Unlike forward publication, rollback must retain the original host
    /// notification state as well as guest state. Existing producers retain
    /// their previous restore behavior through this default.
    fn rollback_checkpoint_record(
        &mut self,
        boundary: &crate::backend::CheckpointBoundary<'_>,
        state: &CpuState,
        emulator: &crate::vm::snapshot::EmulatorState,
        context: Option<&crate::vm::snapshot::BackendContext>,
    ) -> Result<()> {
        self.restore_checkpoint_record(boundary, state, emulator, context)
    }

    /// Complete derived controller and translation state after shared RAM and
    /// backend state have been published, with entry still excluded.
    fn finish_checkpoint_restore(
        &mut self,
        _boundary: &crate::backend::CheckpointBoundary<'_>,
        _context: Option<&crate::vm::snapshot::BackendContext>,
    ) -> Result<()> {
        Ok(())
    }

    /// Preserve execution state across address-map reconstruction. A mapping
    /// change may invalidate reservation rights independently of CPU state.
    fn capture_backend_context_for_remap(
        &self,
    ) -> Result<Option<crate::vm::snapshot::BackendContext>> {
        self.capture_backend_context()
    }

    /// Capture private state for a particular reconstructed address map.
    /// Backends may discard rights whose physical backing is replaced/removed.
    fn capture_backend_context_for_mapping(
        &self,
        _memory: &vm_memory::GuestMemoryMmap,
    ) -> Result<Option<crate::vm::snapshot::BackendContext>> {
        self.capture_backend_context_for_remap()
    }

    /// Retain a live source witness until an embedding mapping transaction has
    /// admitted its replacement CPU. This witness is never serialized.
    fn mapping_reservation(&self) -> Option<crate::vm::memory::MappingReservation> {
        None
    }

    /// Reconcile the replacement with intervening source writers before it is
    /// exposed by the embedder. The default has no reservation transfer.
    fn reconcile_mapping_reservation(
        &mut self,
        _source: &crate::vm::memory::MappingReservation,
    ) -> Result<()> {
        Ok(())
    }

    /// Owned controllers that must be locked before freezing physical memory.
    fn checkpoint_owned_gics(
        &self,
    ) -> Vec<std::sync::Arc<std::sync::Mutex<crate::isa::arm::aarch64::gic::Gic>>> {
        Vec::new()
    }

    /// S3C UART owners excluded across all CPU records and RAM publication.
    fn checkpoint_owned_s3c_uarts(
        &self,
    ) -> Vec<std::sync::Arc<std::sync::Mutex<crate::devices::s3c64xx::S3cUart>>> {
        Vec::new()
    }

    /// Software ARM power state, checked against the shared PSCI graph.
    fn checkpoint_powered_off(&self) -> Option<bool> {
        None
    }

    /// Move a legacy clustered AArch64 CPU-local latch into the shared restore.
    /// The caller operates on a detached CPU candidate before publication.
    fn take_legacy_aarch64_shutdown(&mut self) -> bool {
        false
    }

    /// Capture at the caller's existing memory/controller boundary.
    fn capture_backend_context_in_scope(
        &self,
        _scope: &crate::vm::memory::checkpoint::CheckpointPublication<'_>,
    ) -> Result<Option<crate::vm::snapshot::BackendContext>> {
        self.capture_backend_context()
    }

    /// Admit detached bindings before any RAM or live CPU changes. The permit
    /// publishes only after restored RAM has been copied under the same scope.
    fn prepare_checkpoint_publication<'scope, 'bindings>(
        &mut self,
        scope: &'scope crate::vm::memory::checkpoint::CheckpointPublication<'bindings>,
    ) -> Result<crate::vm::memory::checkpoint::CpuPublication<'scope, 'bindings>> {
        Ok(scope.empty())
    }

    /// Prepare host-backed immutable input before taking shared device locks.
    /// The caller must have stopped this CPU; source-owned software state must
    /// remain unchanged until the matching scoped record is captured. Hardware
    /// producers retain their existing boundary path through the default None.
    /// Close native userspace I/O before taking device/RAM publication locks.
    /// Device service runs without a CPU owner guard. A deferred result retains
    /// an exit or powered-off transfer and requires an explicit private producer.
    fn settle_checkpoint_io(
        &self,
        _service: &mut dyn FnMut(VcpuExit) -> Result<CheckpointIoReply>,
    ) -> Result<CheckpointIoState> {
        Ok(CheckpointIoState::Complete)
    }

    fn prepare_checkpoint_capture(&self) -> Result<Option<PreparedCheckpointCapture>> {
        Ok(None)
    }

    /// Capture one coherent CPU record and its prepared immutable bindings.
    /// The default retains the existing record/resource hooks and ordering.
    fn capture_prepared_checkpoint_record(
        &self,
        boundary: &crate::backend::CheckpointBoundary<'_>,
        scope: Option<&crate::vm::memory::checkpoint::CheckpointPublication<'_>>,
        prepared: Option<&PreparedCheckpointCapture>,
    ) -> Result<(
        crate::vm::snapshot::CpuSnapshot,
        Option<crate::vm::snapshot::BackendContext>,
        Vec<crate::vm::snapshot::CheckpointResource>,
    )> {
        if prepared.is_some() {
            return Err(crate::error::Error::InvalidConfig(
                "unexpected prepared CPU resources".into(),
            ));
        }
        let (public, private) = self.capture_checkpoint_record(boundary, scope)?;
        Ok((public, private, self.capture_checkpoint_resources()?))
    }

    /// Immutable contents referenced by this CPU's backend context. The bundle
    /// stores each complete identity once, regardless of the number of CPUs.
    fn capture_checkpoint_resources(&self) -> Result<Vec<crate::vm::snapshot::CheckpointResource>> {
        Ok(Vec::new())
    }

    /// Pure resource-reference discovery after backend/machine admission.
    fn checkpoint_resource_references(
        &self,
        _context: Option<&crate::vm::snapshot::BackendContext>,
    ) -> Result<Vec<crate::vm::snapshot::ResourceKey>> {
        Ok(Vec::new())
    }

    /// Prepare a replacement CPU offside, with all resource binding and decode
    /// failures resolved before publication. None retains the existing backend
    /// restore path; it does not promise whole-VM/native setter transactions.
    fn prepare_checkpoint_replacement(
        &self,
        _state: &CpuState,
        _emulator: &crate::vm::snapshot::EmulatorState,
        _context: Option<&crate::vm::snapshot::BackendContext>,
        _resources: &crate::vm::snapshot::PreparedResources,
    ) -> Result<Option<Box<dyn VCpu>>> {
        Ok(None)
    }

    /// Discard derived caches on a retained CPU after checkpoint RAM is
    /// published. The VM must hold this CPU at a stopped execution boundary.
    fn checkpoint_memory_replaced(&mut self) {}

    /// Interpreter profile retained by a RISC-V backend context. Embedders use
    /// it when reconstructing the same engine after a memory-map change/reset.
    fn riscv_configuration(&self) -> Option<crate::isa::riscv::RiscVConfig> {
        None
    }

    /// Selected software AArch64 FP/SIMD ArmFeatures bits, when configurable.
    fn aarch64_fp_features(&self) -> Option<u64> {
        None
    }

    /// Select backend-owned capability flags without replacing execution state.
    fn set_aarch64_fp_features(&mut self, _features: u64) -> Result<()> {
        Err(Error::InvalidConfig(
            "backend has no configurable AArch64 FP/SIMD profile".into(),
        ))
    }

    /// Selected software AArch32 core profile (`ARMv4`..=`V8A32`), when configurable.
    fn aarch32_core_profile(
        &self,
    ) -> Option<crate::isa::arm::aarch32::profile::Aarch32CoreProfile> {
        None
    }

    /// Select software AArch32 core profile (`ARMv4`..=`V8A32`, optional `VFP9-S`)
    /// without replacing unrelated architectural register state.
    fn set_aarch32_core_profile(
        &mut self,
        _profile: crate::isa::arm::aarch32::profile::Aarch32CoreProfile,
    ) -> Result<()> {
        Err(Error::InvalidConfig(
            "backend has no configurable AArch32 core profile".into(),
        ))
    }

    /// Read software AArch32 Jazelle DBX (`CP14`) and XScale (`CP0`/`CP1`/`CPAR`) state.
    fn aarch32_prev6_ext(
        &self,
    ) -> Option<(
        crate::isa::arm::aarch32::jazelle::JazelleState,
        crate::isa::arm::aarch32::xscale::XscaleState,
    )> {
        None
    }

    /// Update software AArch32 Jazelle DBX (`CP14`) and XScale (`CP0`/`CP1`/`CPAR`) state.
    fn set_aarch32_prev6_ext(
        &mut self,
        _jazelle: crate::isa::arm::aarch32::jazelle::JazelleState,
        _xscale: crate::isa::arm::aarch32::xscale::XscaleState,
    ) -> Result<()> {
        Err(Error::InvalidConfig(
            "backend has no AArch32 Jazelle/XScale state".into(),
        ))
    }

    fn x86_configuration(&self) -> Option<crate::isa::x86_64::X86_64Config> {
        None
    }

    fn set_x86_configuration(&mut self, _config: crate::isa::x86_64::X86_64Config) -> Result<()> {
        Err(Error::InvalidConfig(
            "backend has no software-x86 configuration".into(),
        ))
    }

    /// Validate the live execution boundary for a legacy CPU projection.
    #[doc(hidden)]
    fn validate_legacy_checkpoint_frontier(&self) -> Result<()> {
        Ok(())
    }

    /// Admit backend-owned state against the declared machine before any live
    /// restore changes. Standalone context import has no machine envelope.
    fn validate_checkpoint_for_machine(
        &self,
        _config: &crate::config::CheckpointConfig,
        state: &CpuState,
        emulator: &crate::vm::snapshot::EmulatorState,
        context: Option<&crate::vm::snapshot::BackendContext>,
    ) -> Result<()> {
        if context.is_none() {
            self.validate_legacy_checkpoint_frontier()?;
        }
        self.validate_checkpoint_context(state, emulator, context)
    }

    /// Admit the public projection and backend record before any CPU is changed.
    fn validate_checkpoint_context(
        &self,
        state: &CpuState,
        emulator: &crate::vm::snapshot::EmulatorState,
        context: Option<&crate::vm::snapshot::BackendContext>,
    ) -> Result<()> {
        self.validate_checkpoint_state(state, emulator)?;
        if context.is_some() {
            return Err(Error::InvalidConfig(
                "checkpoint context producer differs from target backend".into(),
            ));
        }
        Ok(())
    }

    /// Import an admitted backend record, or retain the legacy projection path
    /// for files/backends without one. Native publication remains fallible.
    fn restore_checkpoint_context(
        &mut self,
        state: &CpuState,
        emulator: &crate::vm::snapshot::EmulatorState,
        context: Option<&crate::vm::snapshot::BackendContext>,
    ) -> Result<()> {
        self.validate_checkpoint_context(state, emulator, context)?;
        self.set_state(state)?;
        self.set_emulator_state(emulator)
    }

    /// Get extended emulator state for snapshotting.
    /// Returns None for backends that don't support it.
    fn get_emulator_state(&self) -> Option<crate::vm::snapshot::EmulatorState> {
        None
    }

    /// Set extended emulator state (for snapshot restore).
    fn set_emulator_state(&mut self, _state: &crate::vm::snapshot::EmulatorState) -> Result<()> {
        Ok(())
    }
}
