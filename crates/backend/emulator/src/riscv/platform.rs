//! One classic CLINT and PLIC per generic RV64 VMM, shared by every hart.
//!
//! Register semantics follow the retained ACLINT 1.0-rc4 compatibility map.
//! The platform supplies a 10 MHz clock; this is independent of CPU retirement
//! frequency. Unimplemented slots read zero and ignore writes. Unsupported
//! widths, alignment and boundary crossings fault before any state changes.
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
use rax_devices::interconnect::bus::{MmioDevice, MmioRange};
use rax_devices::peripheral::serial::Serial16550;
use rax_isa_riscv::{MemError, MemResult};
use rax_state::snapshot::CpuState;
use serde::{Deserialize, Serialize};
use std::sync::{
    Arc, Mutex, OnceLock,
    atomic::{AtomicU8, AtomicU64, Ordering},
};

mod plic;

pub const BASE: u64 = 0x0200_0000;
pub const LEN: u64 = 0x1_0000;
pub const PLIC_BASE: u64 = plic::BASE;
pub const PLIC_LEN: u64 = plic::LEN;
pub const UART_BASE: u64 = 0x1000_0000;
pub const UART_LEN: u64 = 8;
pub const FINISHER_BASE: u64 = 0x0010_0000;
const FINISHER_LEN: u64 = 0x1000;
const FINISHER_PASS: u32 = 0x5555;
pub const FREQUENCY_HZ: u64 = 10_000_000;
const COMPARE: u64 = 0x4000;
const TIME: u64 = 0xbff8;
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
    #[serde(deserialize_with = "saved_software")]
    msip: Vec<bool>,
    #[serde(deserialize_with = "saved_compare")]
    compare: Vec<u64>,
    offset: u64,
    #[serde(skip)]
    plic: Option<plic::Plic>,
    #[serde(skip)]
    shutdown: bool,
}

fn saved_software<'de, D: serde::Deserializer<'de>>(
    d: D,
) -> std::result::Result<Vec<bool>, D::Error> {
    rax_core::checkpoint_serde::vector::<bool, D, { u8::MAX as usize }>(d)
}

fn saved_compare<'de, D: serde::Deserializer<'de>>(
    d: D,
) -> std::result::Result<Vec<u64>, D::Error> {
    rax_core::checkpoint_serde::vector::<u64, D, { u8::MAX as usize }>(d)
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
            .msip
            .get(hart)
            .zip(self.compare.get(hart))
            .ok_or_else(|| invalid("hart outside topology"))?;
        let time = ticks.wrapping_add(self.offset);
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
            || self.msip.len() != count
            || self.compare.len() != count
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
    state: Mutex<State>,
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
    /// Per-hart SBI HSM lifecycle states.
    hsm: Mutex<Vec<HsmSlot>>,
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
    if overlaps_clint(address, size) {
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

fn overlaps_clint(address: u64, size: usize) -> bool {
    size != 0
        && u128::from(address) < u128::from(BASE + LEN)
        && u128::from(address) + size as u128 > u128::from(BASE)
}

fn plic_fault(error: plic::AccessError, addr: u64, size: usize) -> MemError {
    match error {
        plic::AccessError::Range => fault(addr, size),
        plic::AccessError::Alignment => MemError::Misaligned { addr, size },
    }
}

#[derive(Debug, PartialEq, Eq)]
pub struct Signals {
    pub time: u64,
    pub software: bool,
    pub timer: bool,
    pub external: Option<(bool, bool)>,
}
enum Register {
    Software(usize),
    Compare(usize, u32),
    Time(u32),
    Reserved,
}
fn register(address: u64, size: usize, count: usize) -> MemResult<Register> {
    if !matches!(size, 4 | 8)
        || address < BASE
        || address
            .checked_add(size as u64)
            .is_none_or(|end| end > BASE + LEN)
    {
        return Err(fault(address, size));
    }
    if address & (size as u64 - 1) != 0 {
        return Err(MemError::Misaligned {
            addr: address,
            size,
        });
    }
    let offset = address - BASE;
    if offset < COMPARE {
        if size != 4 {
            return Err(fault(address, size));
        }
        let index = (offset / 4) as usize;
        return Ok(if index < count {
            Register::Software(index)
        } else {
            Register::Reserved
        });
    }
    if (TIME..TIME + 8).contains(&offset) {
        return Ok(Register::Time(((offset - TIME) * 8) as u32));
    }
    if offset < TIME {
        let index = ((offset - COMPARE) / 8) as usize;
        return Ok(if index < count {
            Register::Compare(index, ((offset & 7) * 8) as u32)
        } else {
            Register::Reserved
        });
    }
    Ok(Register::Reserved)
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
        let offset = clock.counter_ticks(FREQUENCY_HZ).wrapping_neg();
        let registers = PlatformCheckpoint {
            version: if architectural_traps {
                FINISHER_VERSION
            } else {
                PLIC_VERSION
            },
            ram_end,
            msip: vec![false; usize::from(count)],
            compare: vec![u64::MAX; usize::from(count)],
            offset,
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
            hsm: Mutex::new(hsm),
        })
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
            .map_or(0, |e| e.load(Ordering::Acquire))
    }

    pub(crate) fn remote_icache_epoch(&self, hart_id: u32) -> u64 {
        self.icache_epochs
            .get(hart_id as usize)
            .map_or(0, |e| e.load(Ordering::Acquire))
    }

    pub(crate) fn sbi_set_timer(&self, hart_id: u32, stime_value: u64) {
        if let Ok(mut state) = self.state.lock() {
            if let Some(slot) = state.registers.compare.get_mut(hart_id as usize) {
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
        if let Ok(mut state) = self.state.lock() {
            for &hart in &targeted {
                state.registers.msip[hart] = true;
            }
        }
        for hart in targeted {
            self.kick_hart(hart, kick_bits::IRQ | kick_bits::IPI);
        }
        SBI_SUCCESS
    }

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
        for hart in targeted {
            let mut bits = 0u32;
            if sfence_vma {
                self.tlb_epochs[hart].fetch_add(1, Ordering::AcqRel);
                bits |= kick_bits::TLB;
            }
            if fence_i {
                self.icache_epochs[hart].fetch_add(1, Ordering::AcqRel);
                bits |= kick_bits::SMC;
            }
            if bits != 0 {
                self.kick_hart(hart, bits);
            }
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
        let mut hsm = self.hsm.lock().unwrap_or_else(|e| e.into_inner());
        let slot = hsm.get_mut(hart_id as usize)?;
        let req = slot.start_req.take()?;
        slot.state = HsmState::Started;
        Some(req)
    }

    pub(crate) fn trigger_sbi_shutdown(&self) {
        if let Ok(mut state) = self.state.lock() {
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
                .state
                .lock()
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
            .state
            .lock()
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
        profile & CLINT_PROFILE != 0 && overlaps_clint(address, size)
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
                .map_err(|error| plic_fault(error, address, size));
        }
        register(address, size, self.count).map(|_| ())
    }
    pub fn read(&self, address: u64, bytes: &mut [u8]) -> MemResult<()> {
        if self.finisher_access(address, bytes.len())? {
            bytes.fill(0);
            return Ok(());
        }
        if plic::overlaps(address, bytes.len()) {
            let size = bytes.len();
            let mut state = self.state.lock().map_err(|_| fault(address, size))?;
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
                .map_err(|error| plic_fault(error, address, size))?;
            bytes.copy_from_slice(&value.to_le_bytes());
            return Ok(());
        }
        let reg = register(address, bytes.len(), self.count)?;
        let ticks = self.clock.counter_ticks(FREQUENCY_HZ);
        let state = self.state.lock().map_err(|_| fault(address, bytes.len()))?;
        if !state.enabled {
            return Err(fault(address, bytes.len()));
        }
        let value = match reg {
            Register::Software(id) => u64::from(state.registers.msip[id]),
            Register::Compare(id, shift) => state.registers.compare[id] >> shift,
            Register::Time(shift) => ticks.wrapping_add(state.registers.offset) >> shift,
            Register::Reserved => 0,
        };
        bytes.copy_from_slice(&value.to_le_bytes()[..bytes.len()]);
        Ok(())
    }
    pub fn write(&self, address: u64, bytes: &[u8]) -> MemResult<()> {
        if self.finisher_access(address, bytes.len())? {
            if address == FINISHER_BASE {
                let mut raw = [0; 4];
                raw[..bytes.len()].copy_from_slice(bytes);
                match u32::from_le_bytes(raw) {
                    FINISHER_PASS => {
                        let mut state =
                            self.state.lock().map_err(|_| fault(address, bytes.len()))?;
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
            let mut state = self.state.lock().map_err(|_| fault(address, size))?;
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
                .map_err(|error| plic_fault(error, address, size));
        }
        let reg = register(address, bytes.len(), self.count)?;
        let ticks = self.clock.counter_ticks(FREQUENCY_HZ);
        let mut state = self.state.lock().map_err(|_| fault(address, bytes.len()))?;
        if !state.enabled {
            return Err(fault(address, bytes.len()));
        }
        let mut raw = [0; 8];
        raw[..bytes.len()].copy_from_slice(bytes);
        let value = u64::from_le_bytes(raw);
        let merge = |old: u64, shift: u32| {
            if bytes.len() == 8 {
                value
            } else {
                let mask = u64::from(u32::MAX) << shift;
                (old & !mask) | ((value << shift) & mask)
            }
        };
        let mut kick_target = None;
        match reg {
            Register::Software(id) => {
                let asserted = value & 1 != 0;
                state.registers.msip[id] = asserted;
                if asserted {
                    kick_target = Some(id);
                }
            }
            Register::Compare(id, shift) => {
                state.registers.compare[id] = merge(state.registers.compare[id], shift);
                kick_target = Some(id);
            }
            Register::Time(shift) => {
                state.registers.offset =
                    merge(ticks.wrapping_add(state.registers.offset), shift).wrapping_sub(ticks);
            }
            Register::Reserved => {}
        }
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
        let state = self
            .state
            .lock()
            .map_err(|_| invalid("state lock poisoned"))?;
        if !state.enabled {
            return Ok(None);
        }
        state.registers.signals_at(id as usize, ticks).map(Some)
    }

    pub(super) fn next_timer_assertion(&self, id: u32) -> Result<Option<u128>> {
        let clock = self.clock.checkpoint_state();
        let ticks = clock.counter_ticks(FREQUENCY_HZ);
        let state = self
            .state
            .lock()
            .map_err(|_| invalid("state lock poisoned"))?;
        if !state.enabled {
            return Ok(None);
        }
        let compare = *state
            .registers
            .compare
            .get(id as usize)
            .ok_or_else(|| invalid("hart outside topology"))?;
        let offset = state.registers.offset;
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
            .state
            .lock()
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
