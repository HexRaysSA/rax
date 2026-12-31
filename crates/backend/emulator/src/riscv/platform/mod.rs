//! One classic CLINT and PLIC per generic RV64 VMM, shared by every hart.
//!
//! `rax_devices` owns both register models. The platform supplies their 10 MHz
//! clock, which is independent of CPU retirement frequency, routes their
//! outputs to harts and saves them in one checkpoint. Unsupported widths,
//! alignment and boundary crossings fault before any state changes.
use super::sbi::{
    HartStartRequest, HsmState, SBI_ERR_ALREADY_STARTED, SBI_ERR_ALREADY_STOPPED,
    SBI_ERR_INVALID_PARAM, SBI_SUCCESS,
};
use rax_contracts::backend_context::BackendContext;
use rax_core::error::{Error, Result};
use rax_core::sync::{VcpuKick, kick_bits};
use rax_core::timing::{
    CLOCK_EPOCH_QUANTA, ClockMode, ClockState, RETIREMENT_FREQUENCY_HZ, TimingContext,
};
use rax_devices::bus::{MmioDevice, MmioRange};
use rax_devices::interrupt::plic;
use rax_devices::register::AccessError;
use rax_devices::serial::uart16550::Serial16550;
use rax_devices::timer::clint::{self, Clint};
use rax_isa_riscv::{MemError, MemResult};
use rax_state::snapshot::CpuState;
use serde::{Deserialize, Serialize};
use std::sync::{
    Arc, LockResult, Mutex, OnceLock, PoisonError,
    atomic::{AtomicU8, AtomicU64, Ordering},
};

mod access;
mod inputs;

pub(super) use access::Access;
use inputs::{Controllers, Inputs};

pub const BASE: u64 = clint::BASE;
pub const LEN: u64 = clint::LEN;
pub const PLIC_BASE: u64 = plic::BASE;
pub const PLIC_LEN: u64 = plic::LEN;
pub const UART_BASE: u64 = 0x1000_0000;
pub const UART_LEN: u64 = 8;
pub const FINISHER_BASE: u64 = 0x0010_0000;
const FINISHER_LEN: u64 = 0x1000;
const FINISHER_PASS: u32 = 0x5555;
pub const FREQUENCY_HZ: u64 = clint::FREQUENCY_HZ;
const CLINT_PROFILE: u8 = 1;
const PLIC_PROFILE: u8 = 2;
const ARCHITECTURAL_TRAPS_PROFILE: u8 = 4;
const SV39_PROFILE: u8 = 8;
const FINISHER_PROFILE: u8 = 16;
const SHUTDOWN: u8 = 32;
const CLINT_VERSION: u8 = 1;
const PLIC_VERSION: u8 = 2;
const ARCHITECTURAL_TRAPS_VERSION: u8 = 3;
const SV39_VERSION: u8 = 4;
const FINISHER_VERSION: u8 = 5;

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct PlatformCheckpoint {
    version: u8,
    ram_end: u64,
    clint: Clint,
    #[serde(skip)]
    plic: Option<plic::Plic>,
    #[serde(skip)]
    shutdown: bool,
}

impl PlatformCheckpoint {
    /// Rebuild a hart's cached inputs from the shared devices at `clock`.
    pub fn project_cpu(
        &self,
        hart: usize,
        clock: &ClockState,
        private: Option<&BackendContext>,
    ) -> Result<(CpuState, BackendContext)> {
        let signals = self.signals_at(hart, clock.counter_ticks(FREQUENCY_HZ))?;
        super::project_checkpoint_signals(hart, signals, private)
    }

    pub fn signals_at(&self, hart: usize, ticks: u64) -> Result<Signals> {
        let (software, compare) = self
            .clint
            .msip
            .get(hart)
            .zip(self.clint.compare.get(hart))
            .ok_or_else(|| invalid("hart outside topology"))?;
        let time = self.clint.time(ticks);
        Ok(Signals {
            time,
            software: *software,
            timer: time >= *compare,
            external: self.plic.as_ref().map(|plic| plic.hart_lines(hart)),
        })
    }

    pub fn validate(&self, count: usize, ram_end: u64) -> Result<()> {
        if !matches!(
            (self.version, self.plic.is_some()),
            (CLINT_VERSION, false)
                | (
                    PLIC_VERSION | ARCHITECTURAL_TRAPS_VERSION | SV39_VERSION | FINISHER_VERSION,
                    true
                )
        ) || count == 0
            || count > 255
            || self.ram_end != ram_end
            || !self.clint.matches_topology(count)
            || self.shutdown && self.version != FINISHER_VERSION
        {
            return Err(invalid("checkpoint topology or version differs"));
        }
        if let Some(plic) = &self.plic {
            plic.validate(count).map_err(invalid)?;
        }
        Ok(())
    }

    pub fn plic_enabled(&self) -> bool {
        self.plic.is_some()
    }

    pub fn sv39_enabled(&self) -> bool {
        matches!(self.version, SV39_VERSION | FINISHER_VERSION)
    }

    fn profile(&self) -> u8 {
        let mut profile = CLINT_PROFILE;
        if self.plic_enabled() {
            profile |= PLIC_PROFILE;
        }
        if self.version == ARCHITECTURAL_TRAPS_VERSION || self.sv39_enabled() {
            profile |= ARCHITECTURAL_TRAPS_PROFILE;
        }
        if self.sv39_enabled() {
            profile |= SV39_PROFILE;
        }
        if self.version == FINISHER_VERSION {
            profile |= FINISHER_PROFILE;
            if self.shutdown {
                profile |= SHUTDOWN;
            }
        }
        profile
    }

    pub fn validate_uart(&self, serial: &Serial16550) -> Result<()> {
        if let Some(plic) = &self.plic
            && plic.uart_level() != serial.interrupt_output()
        {
            return Err(invalid(
                "saved PLIC UART line disagrees with the serial device",
            ));
        }
        Ok(())
    }

    pub fn encode(&self, limit: usize) -> Result<Vec<u8>> {
        match &self.plic {
            Some(plic) if self.version == FINISHER_VERSION => {
                rax_core::codec::serialize_limited(&(self, plic, self.shutdown), limit)
            }
            Some(plic) => rax_core::codec::serialize_limited(&(self, plic), limit),
            None => rax_core::codec::serialize_limited(self, limit),
        }
        .map_err(|e| invalid(&e.to_string()))
    }

    pub fn decode<const LIMIT: usize>(bytes: &[u8]) -> Result<Self> {
        fn invalid_payload(error: impl std::fmt::Display) -> Error {
            invalid(&error.to_string())
        }

        match bytes.first().copied() {
            Some(CLINT_VERSION) => {
                rax_core::codec::deserialize_limited::<_, LIMIT>(bytes).map_err(invalid_payload)
            }
            Some(PLIC_VERSION | ARCHITECTURAL_TRAPS_VERSION | SV39_VERSION) => {
                let (mut state, plic): (Self, plic::Plic) =
                    rax_core::codec::deserialize_limited::<_, LIMIT>(bytes)
                        .map_err(invalid_payload)?;
                state.plic = Some(plic);
                Ok(state)
            }
            Some(FINISHER_VERSION) => {
                let (mut state, plic, shutdown): (Self, plic::Plic, bool) =
                    rax_core::codec::deserialize_limited::<_, LIMIT>(bytes)
                        .map_err(invalid_payload)?;
                state.plic = Some(plic);
                state.shutdown = shutdown;
                Ok(state)
            }
            _ => Err(invalid("unknown checkpoint version")),
        }
    }
}
struct State {
    enabled: bool,
    registers: PlatformCheckpoint,
}
struct HsmSlot {
    state: HsmState,
    start_req: Option<HartStartRequest>,
}

/// The VMM owns this object and retains its selected clock before CPU creation.
/// MMIO samples the clock before taking `state`. Capture, restore and
/// synchronous UART reads take the platform lock before the serial lock.
/// The coordinator publishes a deferred UART write after releasing its
/// bus and serial locks. No instruction runs between these operations.
pub struct Platform {
    /// Change it through [`Platform::controllers`].
    state: Mutex<State>,
    inputs: Inputs,
    profile: AtomicU8,
    serial: OnceLock<Arc<Mutex<Serial16550>>>,
    clock: Arc<TimingContext>,
    count: usize,
    ram_end: u64,
    /// Per-hart asynchronous wakeup handles signaled on MSIP, PLIC, RFENCE, HSM, SRST.
    kicks: Vec<OnceLock<Arc<VcpuKick>>>,
    /// Per-hart monotonic remote TLB shootdown epochs (incremented by SBI RFENCE).
    tlb_epochs: Vec<AtomicU64>,
    /// Per-hart monotonic remote I-cache / JIT shootdown epochs (incremented by SBI RFENCE).
    icache_epochs: Vec<AtomicU64>,
    /// Starts and ends of every hart's steps. The count is odd during a step.
    step_edges: Vec<AtomicU64>,
    /// Per-hart SBI HSM lifecycle states.
    hsm: Mutex<Vec<HsmSlot>>,
}

/// One step of a hart, from before it applies the remote fences until its last
/// instruction completed. [`Platform::sbi_remote_fence`] waits for the end of
/// a step that can have missed the fence.
pub(super) struct HartStep {
    platform: Arc<Platform>,
    hart: usize,
}

impl Drop for HartStep {
    fn drop(&mut self) {
        self.platform.step_edges[self.hart].fetch_add(1, Ordering::Release);
    }
}

fn invalid(message: &str) -> Error {
    Error::Emulator(format!("RISC-V platform: {message}"))
}
fn fault(address: u64, size: usize) -> MemError {
    MemError::OutOfBounds {
        addr: address,
        size,
    }
}
pub fn overlapping_controller(address: u64, size: usize) -> Option<&'static str> {
    if clint::overlaps(address, size) {
        Some("CLINT")
    } else if plic::overlaps(address, size) {
        Some("PLIC")
    } else {
        None
    }
}

pub fn overlaps_finisher(address: u64, size: usize) -> bool {
    size != 0
        && address < FINISHER_BASE + FINISHER_LEN
        && u128::from(address) + size as u128 > u128::from(FINISHER_BASE)
}

fn controller_fault(error: AccessError, addr: u64, size: usize) -> MemError {
    match error {
        AccessError::Range => fault(addr, size),
        AccessError::Alignment => MemError::Misaligned { addr, size },
    }
}

#[derive(Debug, PartialEq, Eq)]
pub struct Signals {
    pub time: u64,
    pub software: bool,
    pub timer: bool,
    pub external: Option<(bool, bool)>,
}

impl Platform {
    pub fn new(
        count: u8,
        ram_end: u64,
        clock: Arc<TimingContext>,
        architectural_traps: bool,
    ) -> Result<Self> {
        if count == 0 {
            return Err(invalid("empty hart topology"));
        }
        let registers = PlatformCheckpoint {
            version: if architectural_traps {
                FINISHER_VERSION
            } else {
                PLIC_VERSION
            },
            ram_end,
            clint: Clint::new(count, clock.counter_ticks(FREQUENCY_HZ)),
            plic: Some(plic::Plic::new(count)),
            shutdown: false,
        };
        let profile = AtomicU8::new(registers.profile());
        let n = usize::from(count);
        let hsm = (0..n)
            .map(|_| HsmSlot {
                state: HsmState::Started,
                start_req: None,
            })
            .collect();
        Ok(Self {
            inputs: Inputs::new(n, &registers),
            state: Mutex::new(State {
                enabled: true,
                registers,
            }),
            profile,
            serial: OnceLock::new(),
            clock,
            count: n,
            ram_end,
            kicks: (0..n).map(|_| OnceLock::new()).collect(),
            tlb_epochs: (0..n).map(|_| AtomicU64::new(0)).collect(),
            icache_epochs: (0..n).map(|_| AtomicU64::new(0)).collect(),
            step_edges: (0..n).map(|_| AtomicU64::new(0)).collect(),
            hsm: Mutex::new(hsm),
        })
    }

    /// Lock the controllers to change them.
    fn controllers(&self) -> LockResult<Controllers<'_>> {
        match self.state.lock() {
            Ok(state) => Ok(Controllers::new(state, &self.inputs)),
            Err(poisoned) => {
                let state = Controllers::new(poisoned.into_inner(), &self.inputs);
                Err(PoisonError::new(state))
            }
        }
    }

    pub fn register_kick(&self, hart_id: u32, kick: Arc<VcpuKick>) {
        if let Some(slot) = self.kicks.get(hart_id as usize) {
            let _ = slot.set(kick);
        }
    }

    fn kick_hart(&self, hart: usize, bits: u32) {
        if let Some(kick) = self.kicks.get(hart).and_then(|s| s.get()) {
            kick.raise(bits);
        }
    }

    fn kick_all_harts(&self, bits: u32) {
        for slot in &self.kicks {
            if let Some(kick) = slot.get() {
                kick.raise(bits);
            }
        }
    }

    pub(crate) fn remote_tlb_epoch(&self, hart_id: u32) -> u64 {
        self.tlb_epochs
            .get(hart_id as usize)
            .map_or(0, |e| e.load(Ordering::SeqCst))
    }

    pub(crate) fn remote_icache_epoch(&self, hart_id: u32) -> u64 {
        self.icache_epochs
            .get(hart_id as usize)
            .map_or(0, |e| e.load(Ordering::SeqCst))
    }

    /// Announce a step of `hart_id`. The hart reads the remote fence epochs
    /// after this call and executes instructions only while it holds the result.
    /// It must not request a fence meanwhile.
    ///
    /// The announcement and the epochs are sequentially consistent: either the
    /// step applies a concurrent fence, or the fence sees the step and waits.
    pub(super) fn begin_step(self: &Arc<Self>, hart_id: u32) -> Option<HartStep> {
        let hart = hart_id as usize;
        if self.count == 1 {
            return None;
        }
        self.step_edges.get(hart)?.fetch_add(1, Ordering::SeqCst);
        Some(HartStep {
            platform: Arc::clone(self),
            hart,
        })
    }

    /// Wait for the end of the step that `hart` is executing, if any. Its next
    /// one applies the fences that were requested before this call.
    fn wait_for_step(&self, hart: usize) {
        const SPINS: u32 = 100;
        let edges = &self.step_edges[hart];
        let current = edges.load(Ordering::SeqCst);
        if current & 1 == 0 {
            return;
        }
        let mut spins = 0;
        while edges.load(Ordering::Acquire) == current {
            if spins < SPINS {
                spins += 1;
                std::hint::spin_loop();
            } else {
                std::thread::yield_now();
            }
        }
    }

    pub(crate) fn sbi_set_timer(&self, hart_id: u32, stime_value: u64) {
        if let Ok(mut state) = self.controllers() {
            if let Some(slot) = state.registers.clint.compare.get_mut(hart_id as usize) {
                *slot = stime_value;
            }
        }
        self.kick_hart(hart_id as usize, kick_bits::IRQ);
    }

    pub(crate) fn sbi_send_ipi(&self, hart_mask: u64, hart_mask_base: u64) -> i64 {
        let mut targeted = Vec::new();
        if hart_mask_base == u64::MAX {
            targeted.extend(0..self.count);
        } else {
            for bit in 0..64u64 {
                if (hart_mask >> bit) & 1 != 0 {
                    let Some(hart) = hart_mask_base.checked_add(bit) else {
                        return SBI_ERR_INVALID_PARAM;
                    };
                    if (hart as usize) >= self.count {
                        return SBI_ERR_INVALID_PARAM;
                    }
                    targeted.push(hart as usize);
                }
            }
        }
        if let Ok(mut state) = self.controllers() {
            for &hart in &targeted {
                state.registers.clint.msip[hart] = true;
            }
        }
        for hart in targeted {
            self.kick_hart(hart, kick_bits::IRQ | kick_bits::IPI);
        }
        SBI_SUCCESS
    }

    /// Execute the fences on the selected harts. When this returns, none of
    /// them uses an older translation or instruction any more. The calling hart
    /// is between two steps.
    pub(crate) fn sbi_remote_fence(
        &self,
        hart_mask: u64,
        hart_mask_base: u64,
        fence_i: bool,
        sfence_vma: bool,
    ) -> i64 {
        let mut targeted = Vec::new();
        if hart_mask_base == u64::MAX {
            targeted.extend(0..self.count);
        } else {
            for bit in 0..64u64 {
                if (hart_mask >> bit) & 1 != 0 {
                    let Some(hart) = hart_mask_base.checked_add(bit) else {
                        return SBI_ERR_INVALID_PARAM;
                    };
                    if (hart as usize) >= self.count {
                        return SBI_ERR_INVALID_PARAM;
                    }
                    targeted.push(hart as usize);
                }
            }
        }
        for &hart in &targeted {
            let mut bits = 0u32;
            if sfence_vma {
                self.tlb_epochs[hart].fetch_add(1, Ordering::SeqCst);
                bits |= kick_bits::TLB;
            }
            if fence_i {
                self.icache_epochs[hart].fetch_add(1, Ordering::SeqCst);
                bits |= kick_bits::SMC;
            }
            if bits != 0 {
                self.kick_hart(hart, bits);
            }
        }
        for hart in targeted {
            self.wait_for_step(hart);
        }
        SBI_SUCCESS
    }

    pub(crate) fn sbi_hart_start(&self, hartid: u64, start_addr: u64, opaque: u64) -> i64 {
        let idx = hartid as usize;
        if idx >= self.count {
            return SBI_ERR_INVALID_PARAM;
        }
        let mut hsm = self.hsm.lock().unwrap_or_else(|e| e.into_inner());
        match hsm[idx].state {
            HsmState::Stopped => {
                hsm[idx].state = HsmState::StartPending;
                hsm[idx].start_req = Some(HartStartRequest { start_addr, opaque });
                self.inputs.set_start_request(idx, true);
                drop(hsm);
                self.kick_hart(idx, kick_bits::IPI | kick_bits::WAKE);
                SBI_SUCCESS
            }
            _ => SBI_ERR_ALREADY_STARTED,
        }
    }

    pub(crate) fn sbi_hart_stop(&self, hart_id: u32) -> i64 {
        let idx = hart_id as usize;
        if idx >= self.count {
            return SBI_ERR_INVALID_PARAM;
        }
        let mut hsm = self.hsm.lock().unwrap_or_else(|e| e.into_inner());
        if hsm[idx].state == HsmState::Stopped {
            return SBI_ERR_ALREADY_STOPPED;
        }
        hsm[idx].state = HsmState::Stopped;
        hsm[idx].start_req = None;
        self.inputs.set_start_request(idx, false);
        SBI_SUCCESS
    }

    pub(crate) fn sbi_hart_status(&self, hartid: u64) -> Option<HsmState> {
        let idx = hartid as usize;
        let hsm = self.hsm.lock().unwrap_or_else(|e| e.into_inner());
        hsm.get(idx).map(|s| s.state)
    }

    pub(crate) fn sbi_hart_suspend(
        &self,
        hart_id: u32,
        _suspend_type: u64,
        _resume_addr: u64,
        _opaque: u64,
    ) -> i64 {
        let idx = hart_id as usize;
        if idx >= self.count {
            return SBI_ERR_INVALID_PARAM;
        }
        let mut hsm = self.hsm.lock().unwrap_or_else(|e| e.into_inner());
        hsm[idx].state = HsmState::Suspended;
        SBI_SUCCESS
    }

    pub(crate) fn take_hart_start(&self, hart_id: u32) -> Option<HartStartRequest> {
        let hart = hart_id as usize;
        if hart >= self.count || !self.inputs.has_start_request(hart) {
            return None;
        }
        let mut hsm = self.hsm.lock().unwrap_or_else(|e| e.into_inner());
        self.inputs.set_start_request(hart, false);
        let slot = hsm.get_mut(hart)?;
        let req = slot.start_req.take()?;
        slot.state = HsmState::Started;
        Some(req)
    }

    pub(crate) fn trigger_sbi_shutdown(&self) {
        if let Ok(mut state) = self.controllers() {
            state.registers.shutdown = true;
        }
        self.profile.fetch_or(SHUTDOWN, Ordering::Release);
        self.kick_all_harts(kick_bits::STOP);
    }
    pub fn enabled(&self) -> bool {
        self.profile.load(Ordering::Acquire) & CLINT_PROFILE != 0
    }
    /// The Sv39 firmware platform can wait on wall time. Restore checks the
    /// recorded profile before publishing it to the shared controller.
    pub(super) fn supports_interrupt_wait(&self, firmware_profile: bool) -> bool {
        match self.clock.mode() {
            ClockMode::Wall => firmware_profile,
            ClockMode::Retired => false,
            ClockMode::RetiredWithIdle => true,
        }
    }
    /// Whether time advances with retired instructions, not with the host.
    #[cfg(all(
        feature = "smir-jit",
        any(target_arch = "x86_64", target_arch = "aarch64")
    ))]
    pub(super) fn uses_retired_clock(&self) -> bool {
        self.clock.mode().uses_retirement()
    }

    /// Whether [`timing::record_retirement`](rax_core::timing::record_retirement)
    /// on this thread advances the platform's clock.
    #[cfg(all(
        feature = "smir-jit",
        any(target_arch = "x86_64", target_arch = "aarch64")
    ))]
    pub(super) fn has_current_clock(&self) -> bool {
        TimingContext::current().is_some_and(|clock| Arc::ptr_eq(&clock, &self.clock))
    }

    /// `time` after `retired` further retirements, or `None` while the platform
    /// does not drive it.
    pub(super) fn time_after(&self, retired: u64) -> Option<u64> {
        let ticks = self.clock.counter_ticks_after(FREQUENCY_HZ, retired);
        self.accepts_samples()
            .is_ok_and(|accepted| accepted)
            .then(|| self.inputs.time(ticks))
    }
    pub fn plic_enabled(&self) -> bool {
        self.profile.load(Ordering::Acquire) & PLIC_PROFILE != 0
    }
    pub fn architectural_traps(&self) -> bool {
        self.profile.load(Ordering::Acquire) & ARCHITECTURAL_TRAPS_PROFILE != 0
    }
    pub(super) fn sv39_enabled(&self) -> bool {
        self.profile.load(Ordering::Acquire) & SV39_PROFILE != 0
    }
    pub fn shutdown(&self) -> bool {
        self.profile.load(Ordering::Acquire) & SHUTDOWN != 0
    }
    pub fn bind_serial(&self, serial: Arc<Mutex<Serial16550>>) -> Result<()> {
        self.serial
            .set(serial)
            .map_err(|_| invalid("serial already bound"))
    }
    pub(super) fn has_bound_serial(&self) -> bool {
        self.serial.get().is_some()
    }
    pub fn set_irq_line(&self, source: u32, level: bool) -> Result<()> {
        if source == plic::UART_SOURCE && self.serial.get().is_some() {
            return Err(invalid("the serial device owns its PLIC input"));
        }
        {
            let mut state = self
                .controllers()
                .map_err(|_| invalid("IRQ lock poisoned"))?;
            if state.enabled
                && let Some(plic) = &mut state.registers.plic
            {
                plic.set_level(source, level).map_err(invalid)?;
            }
        }
        if level {
            self.kick_all_harts(kick_bits::IRQ);
        }
        Ok(())
    }
    fn with_serial(
        &self,
        require_plic: bool,
        operation: impl FnOnce(&mut Serial16550),
    ) -> Result<bool> {
        let Some(serial) = self.serial.get() else {
            return Ok(false);
        };
        let mut state = self
            .controllers()
            .map_err(|_| invalid("serial line lock poisoned"))?;
        let plic = if state.enabled {
            state.registers.plic.as_mut()
        } else {
            None
        };
        if require_plic && plic.is_none() {
            return Ok(false);
        }
        let mut irq_asserted = false;
        {
            let mut serial = serial.lock().map_err(|_| invalid("serial lock poisoned"))?;
            operation(&mut serial);
            if let Some(plic) = plic {
                irq_asserted = serial.interrupt_output();
                plic.set_level(plic::UART_SOURCE, irq_asserted)
                    .map_err(invalid)?;
            }
        }
        drop(state);
        if irq_asserted {
            self.kick_all_harts(kick_bits::IRQ);
        }
        Ok(true)
    }
    pub(crate) fn read_uart(&self, addr: u64, bytes: &mut [u8]) -> MemResult<bool> {
        let size = bytes.len();
        self.with_serial(true, |serial| serial.read(addr, bytes))
            .map_err(|_| fault(addr, size))
    }
    pub fn queue_uart_input(&self, bytes: &[u8]) -> Result<bool> {
        self.with_serial(true, |serial| serial.queue_input(bytes))
    }
    pub fn write_uart(&self, addr: u64, bytes: &[u8]) -> Result<bool> {
        self.with_serial(false, |serial| serial.write(addr, bytes))
    }
    /// Whether an access lies entirely within the UART registers.
    pub fn owns_uart(&self, address: u64, size: usize) -> bool {
        let end = UART_BASE + UART_LEN;
        (UART_BASE..end).contains(&address) && size as u64 <= end - address
    }

    /// Controller windows that no hart can use as RAM.
    pub fn controller_ranges(&self) -> Vec<MmioRange> {
        let mut ranges = Vec::new();
        if self.enabled() {
            ranges.push(MmioRange {
                base: BASE,
                len: LEN,
            });
        }
        if self.plic_enabled() {
            ranges.push(MmioRange {
                base: PLIC_BASE,
                len: PLIC_LEN,
            });
        }
        ranges
    }

    pub fn publish_uart_write(&self) -> Result<()> {
        self.with_serial(true, |_| ())?;
        Ok(())
    }
    pub(crate) fn contains_hart(&self, id: u32) -> bool {
        (id as usize) < self.count
    }
    pub(crate) fn claims(&self, address: u64, size: usize) -> bool {
        let profile = self.profile.load(Ordering::Acquire);
        profile & CLINT_PROFILE != 0 && clint::overlaps(address, size)
            || profile & PLIC_PROFILE != 0 && plic::overlaps(address, size)
            || profile & FINISHER_PROFILE != 0 && overlaps_finisher(address, size)
    }
    fn finisher_access(&self, address: u64, size: usize) -> MemResult<bool> {
        if self.profile.load(Ordering::Acquire) & FINISHER_PROFILE == 0
            || !overlaps_finisher(address, size)
        {
            return Ok(false);
        }
        if !matches!(size, 2 | 4)
            || address < FINISHER_BASE
            || u128::from(address) + size as u128 > u128::from(FINISHER_BASE + FINISHER_LEN)
        {
            return Err(fault(address, size));
        }
        if address & (size as u64 - 1) != 0 {
            return Err(MemError::Misaligned {
                addr: address,
                size,
            });
        }
        Ok(true)
    }
    pub(crate) fn probe(&self, address: u64, size: usize) -> MemResult<()> {
        if self.finisher_access(address, size)? {
            return Ok(());
        }
        if plic::overlaps(address, size) {
            let state = self.state.lock().map_err(|_| fault(address, size))?;
            if !state.enabled {
                return Err(fault(address, size));
            }
            let plic = state
                .registers
                .plic
                .as_ref()
                .ok_or_else(|| fault(address, size))?;
            return plic
                .probe(address, size)
                .map_err(|error| controller_fault(error, address, size));
        }
        clint::probe(address, size, self.count)
            .map_err(|error| controller_fault(error, address, size))
    }
    pub fn read(&self, address: u64, bytes: &mut [u8]) -> MemResult<()> {
        self.read_at(address, bytes, None)
    }

    /// [`read`](Self::read) when the counter is `ticks`, or now.
    pub(super) fn read_at(
        &self,
        address: u64,
        bytes: &mut [u8],
        ticks: Option<u64>,
    ) -> MemResult<()> {
        if self.finisher_access(address, bytes.len())? {
            bytes.fill(0);
            return Ok(());
        }
        if plic::overlaps(address, bytes.len()) {
            let size = bytes.len();
            let mut state = self.controllers().map_err(|_| fault(address, size))?;
            if !state.enabled {
                return Err(fault(address, size));
            }
            let plic = state
                .registers
                .plic
                .as_mut()
                .ok_or_else(|| fault(address, size))?;
            if size != 4 {
                return Err(fault(address, size));
            }
            let value = plic
                .read(address)
                .map_err(|error| controller_fault(error, address, size))?;
            bytes.copy_from_slice(&value.to_le_bytes());
            return Ok(());
        }
        let size = bytes.len();
        let ticks = ticks.unwrap_or_else(|| self.clock.counter_ticks(FREQUENCY_HZ));
        let state = self.state.lock().map_err(|_| fault(address, size))?;
        if !state.enabled {
            return Err(fault(address, size));
        }
        state
            .registers
            .clint
            .read(address, bytes, ticks)
            .map_err(|error| controller_fault(error, address, size))
    }
    pub fn write(&self, address: u64, bytes: &[u8]) -> MemResult<()> {
        self.write_at(address, bytes, None)
    }

    /// [`write`](Self::write) when the counter is `ticks`, or now.
    pub(super) fn write_at(&self, address: u64, bytes: &[u8], ticks: Option<u64>) -> MemResult<()> {
        if self.finisher_access(address, bytes.len())? {
            if address == FINISHER_BASE {
                let mut raw = [0; 4];
                raw[..bytes.len()].copy_from_slice(bytes);
                match u32::from_le_bytes(raw) {
                    FINISHER_PASS => {
                        let mut state = self
                            .controllers()
                            .map_err(|_| fault(address, bytes.len()))?;
                        if !state.enabled || state.registers.version != FINISHER_VERSION {
                            return Err(fault(address, bytes.len()));
                        }
                        state.registers.shutdown = true;
                        self.profile.fetch_or(SHUTDOWN, Ordering::Release);
                    }
                    // The firmware profile implements the zero-code power-off
                    // command. Reject reset and coded termination explicitly.
                    other if matches!(other & 0xffff, 0x3333 | 0x5555 | 0x7777) => {
                        return Err(fault(address, bytes.len()));
                    }
                    _ => (),
                }
            }
            return Ok(());
        }
        if plic::overlaps(address, bytes.len()) {
            let size = bytes.len();
            let mut state = self.controllers().map_err(|_| fault(address, size))?;
            if !state.enabled {
                return Err(fault(address, size));
            }
            let plic = state
                .registers
                .plic
                .as_mut()
                .ok_or_else(|| fault(address, size))?;
            let raw = bytes.try_into().map_err(|_| fault(address, size))?;
            return plic
                .write(address, u32::from_le_bytes(raw))
                .map_err(|error| controller_fault(error, address, size));
        }
        let size = bytes.len();
        let ticks = ticks.unwrap_or_else(|| self.clock.counter_ticks(FREQUENCY_HZ));
        let mut state = self.controllers().map_err(|_| fault(address, size))?;
        if !state.enabled {
            return Err(fault(address, size));
        }
        let kick_target = state
            .registers
            .clint
            .write(address, bytes, ticks)
            .map_err(|error| controller_fault(error, address, size))?;
        drop(state);
        if let Some(id) = kick_target {
            self.kick_hart(id, kick_bits::IRQ);
        }
        Ok(())
    }
    pub fn signals(&self, id: u32) -> Result<Option<Signals>> {
        if !self.contains_hart(id) {
            return Err(invalid("hart outside topology"));
        }
        let ticks = self.clock.counter_ticks(FREQUENCY_HZ);
        if !self.accepts_samples()? {
            return Ok(None);
        }
        let signals = self.inputs.signals(id as usize, ticks, self.plic_enabled());
        Ok(Some(signals))
    }

    /// Whether the harts have controllers to sample.
    fn accepts_samples(&self) -> Result<bool> {
        if self.state.is_poisoned() {
            return Err(invalid("state lock poisoned"));
        }
        Ok(self.enabled())
    }

    pub(super) fn next_timer_assertion(&self, id: u32) -> Result<Option<u128>> {
        let clock = self.clock.checkpoint_state();
        let ticks = clock.counter_ticks(FREQUENCY_HZ);
        if !self.accepts_samples()? {
            return Ok(None);
        }
        if !self.contains_hart(id) {
            return Err(invalid("hart outside topology"));
        }
        let (compare, offset) = self.inputs.timer(id as usize);
        let now = ticks.wrapping_add(offset);
        if now >= compare {
            return Ok(None);
        }
        const QUANTA_PER_TICK: u128 = (RETIREMENT_FREQUENCY_HZ / FREQUENCY_HZ) as u128;
        let before_wrap = (u128::from(ticks) + u128::from(compare - now)) * QUANTA_PER_TICK;
        let asserted_at = if before_wrap < CLOCK_EPOCH_QUANTA {
            before_wrap
        } else {
            // At elapsed-clock wrap, the base tick resets to zero, while
            // the guest-programmed MTIME offset is retained.
            CLOCK_EPOCH_QUANTA + u128::from(compare.saturating_sub(offset)) * QUANTA_PER_TICK
        };
        let delay = asserted_at - clock.elapsed_quanta();
        Ok((delay < CLOCK_EPOCH_QUANTA).then_some(delay))
    }
    pub fn checkpoint(&self) -> Result<Option<PlatformCheckpoint>> {
        self.checkpoint_with(Ok)
    }
    pub fn checkpoint_with<T>(
        &self,
        capture: impl FnOnce(Option<PlatformCheckpoint>) -> Result<T>,
    ) -> Result<T> {
        let state = self
            .state
            .lock()
            .map_err(|_| invalid("capture lock poisoned"))?;
        capture(state.enabled.then(|| state.registers.clone()))
    }
    pub fn validate_checkpoint(&self, saved: Option<&PlatformCheckpoint>) -> Result<()> {
        if let Some(saved) = saved {
            saved.validate(self.count, self.ram_end)?;
        }
        Ok(())
    }
    pub fn restore_with<T>(
        &self,
        saved: Option<PlatformCheckpoint>,
        commit: impl FnOnce() -> Result<T>,
    ) -> Result<T> {
        self.validate_checkpoint(saved.as_ref())?;
        let mut state = self
            .controllers()
            .map_err(|_| invalid("restore lock poisoned"))?;
        let result = commit()?;
        state.enabled = saved.is_some();
        if let Some(saved) = saved {
            state.registers = saved;
        }
        let profile = if state.enabled {
            state.registers.profile()
        } else {
            0
        };
        self.profile.store(profile, Ordering::Release);
        Ok(result)
    }
}
#[cfg(test)]
mod tests;
