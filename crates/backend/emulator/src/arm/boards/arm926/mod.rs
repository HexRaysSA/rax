//! Full-system `Arm926BoardVcpu` runtime shared by the `versatilepb` and
//! `integratorcp` boards and by external ARM926 platforms.
//!
//! Integrates:
//! - ARM926EJ-S core (`MIDR = 0x4106_9265`, VMSAv5 MMU, DTCM/ITCM, Hardware Jazelle DBX,
//!   and `VFP9-S` VFPv2 D16 coprocessor; or explicit `--aarch32-isa` pre-v6 override),
//! - Full VMSAv5 guest exception delivery (`Reset`, `Undefined`, `SVC`, `PrefetchAbort`
//!   with `IFSR`, `DataAbort` with `DFSR`/`DFAR`, and asynchronous `IRQ`/`FIQ` with `WFI` wakeup),
//! - Board peripherals (`PL190` VIC + `SIC`, dual `SP804` timers, `PL031` RTC, `SYSREGS`
//!   with `SYS_24MHZ`/`SYS_100HZ`/`SYS_RESETCTL`, and 3 x `PL011` UARTs on Versatile/PB;
//!   `CM926EJ-S` Core Module with `CM_CTRL.REMAP` boot-ROM-to-SDRAM alias, `IntegratorPic`,
//!   triple `IntegratorTimers`, `PL031` RTC, `IntegratorCpCtrl`, and 2 x `PL011` UARTs on Integrator/CP),
//! - Versioned `BackendContext` checkpoint/restore (`VERSATILEPB_CONTEXT` / `INTEGRATORCP_CONTEXT`).

use std::cell::RefCell;
use std::sync::Arc;

use rax_checkpoint::resources::PreparedResources;
use rax_config::kinds::Arm32BoardKind;
use rax_contracts::backend_context::{
    ARM926_PLATFORM_CONTEXT, BackendContext, INTEGRATORCP_CONTEXT, VERSATILEPB_CONTEXT,
};
use rax_contracts::board::Command;
use rax_contracts::{ClockIdle, RetirementRun, StopRanges, VCpu, VcpuExit};
use rax_core::attempt::{AttemptLog, Domain, Flush, Frame, PAGE_BITS, Reach};
use rax_core::guest::Aarch32Isa;
use rax_core::timing::TimingContext;
use rax_core::{Error, Result, codec};
use rax_devices::interrupt::vic::Pl190Vic;
use rax_devices::soc::integrator::{
    CM_CTRL_REMAP, IntegratorCmRegs, IntegratorCpCtrl, IntegratorPic, IntegratorTimers,
};
use rax_devices::soc::versatile::{BoardPl011, VersatileSic, VersatileSysRegs};
use rax_devices::timer::pl031_rtc::Pl031Rtc;
use rax_devices::timer::sp804_timer::Sp804DualTimer;
use rax_isa_arm::aarch32::adapter::context::validate_checkpoint_halt;
use rax_isa_arm::aarch32::adapter::{
    apply_public_registers, apply_public_state, public_state, validate_platform_checkpoint_state,
};
use rax_isa_arm::aarch32::cpu::{ArmMemory, Armv7Cpu, MemoryError};
use rax_isa_arm::aarch32::execute::instructions::{
    ExceptionType, ExclusiveMonitor, ExecResult, Executor,
};
use rax_isa_arm::aarch32::execute::jazelle::{JazelleState, JazelleStepResult};
use rax_isa_arm::aarch32::execute::xscale::XscaleState;
use rax_isa_arm::aarch32::jit::physical::Backing;
use rax_isa_arm::aarch32::memory::mmu_v5::{self, V5Access, V5Fault, V5MmuConfig, V5Translation};
use rax_isa_arm::aarch32::memory::tcm::TcmState;
use rax_isa_arm::aarch32::profile::{Aarch32CoreProfile, Aarch32MmuModel};
use rax_memory::log::AccessLog;
use rax_memory::reservations;
use rax_model_arm::common::isa::ExecutionState;
use rax_model_arm::decoder::{DecodedInsn, Decoder, Mnemonic};
use rax_state::snapshot::CpuState;
use rax_state::x86_64::emulator::EmulatorState;
use serde::{Deserialize, Serialize};
use vm_memory::{Address, Bytes, GuestAddress, GuestMemory, GuestMemoryMmap};

mod checkpoint;
#[cfg(all(
    test,
    feature = "smir-jit",
    any(target_arch = "aarch64", target_arch = "x86_64")
))]
mod debug_channel_tests;
mod jit;
#[cfg(all(
    test,
    feature = "smir-jit",
    any(target_arch = "aarch64", target_arch = "x86_64")
))]
mod native_tests;
pub mod platform;
#[cfg(all(
    test,
    feature = "smir-jit",
    any(target_arch = "aarch64", target_arch = "x86_64")
))]
mod translation_tests;

use super::native::NativeExecution;
use super::{frames, read_descriptor};
use platform::{Instance, Lines, PlatformFactory};

/// Versatile/PB primary console PL011 UART0 base (`0x101F_1000`).
pub const VERSATILEPB_UART0_BASE: u64 = 0x101F_1000;
/// Versatile/PB UART0 VIC IRQ line (`12`).
pub const VERSATILEPB_UART0_IRQ: u32 = 12;
/// Synthetic bare-metal power-off MMIO register (`0x1000_E000`, write `0xDEAD_0FF0`).
pub const ARM926_POWEROFF_BASE: u32 = 0x1000_E000;
pub const ARM926_POWEROFF_MAGIC: u32 = 0xDEAD_0FF0;

const BOOT_ROM_SIZE: usize = 256 * 1024;
const BATCH_STEPS: u32 = 32_768;
const VPB_TAG: &[u8; 8] = b"RAXVPB02";
const ICP_TAG: &[u8; 8] = b"RAXICP02";
const MAX_BOARD_CONTEXT: usize = 8 * 1024 * 1024;

// =============================================================================
// Board Device State & Memory Bridge
// =============================================================================

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct VersatilePbDevices {
    pub sysregs: VersatileSysRegs,
    pub sic: VersatileSic,
    pub vic: Pl190Vic,
    pub timer01: Sp804DualTimer,
    pub timer23: Sp804DualTimer,
    pub rtc: Pl031Rtc,
    pub uarts: [BoardPl011; 3],
    pub poweroff: bool,
}

impl VersatilePbDevices {
    pub fn new(emit_stdout: bool) -> Self {
        Self {
            sysregs: VersatileSysRegs::new(),
            sic: VersatileSic::new(),
            vic: Pl190Vic::new(),
            timer01: Sp804DualTimer::new(),
            timer23: Sp804DualTimer::new(),
            rtc: Pl031Rtc::new(),
            uarts: [
                BoardPl011::new(emit_stdout),
                BoardPl011::new(emit_stdout),
                BoardPl011::new(emit_stdout),
            ],
            poweroff: false,
        }
    }

    pub fn sync_irqs(&mut self) {
        let mut lines = 0u32;
        if self.timer01.irq_pending() {
            lines |= 1 << 4;
        }
        if self.timer23.irq_pending() {
            lines |= 1 << 5;
        }
        if self.rtc.irq_pending() {
            lines |= 1 << 10;
        }
        if self.uarts[0].irq_pending() {
            lines |= 1 << 12;
        }
        if self.uarts[1].irq_pending() {
            lines |= 1 << 13;
        }
        if self.uarts[2].irq_pending() {
            lines |= 1 << 14;
        }
        if self.sic.irq_pending() {
            lines |= 1 << 31;
        }
        self.vic.set_raw_lines(lines);
    }

    pub fn tick(&mut self, cycles: u32) {
        self.sysregs.tick(cycles);
        self.timer01.tick(cycles);
        self.timer23.tick(cycles);
        self.rtc.tick(cycles);
        self.sync_irqs();
    }

    pub fn shutdown_requested(&self) -> bool {
        self.poweroff || self.sysregs.reset_requested
    }

    fn mmio_read(&mut self, pa: u32) -> Option<u32> {
        if pa < 0x1000_0000 {
            return None;
        }
        let val = match pa & 0xFFFF_F000 {
            0x1000_0000 => self.sysregs.read(pa & 0xFFF),
            0x1000_3000 => self.sic.read(pa & 0xFFF),
            0x1014_0000 => self.vic.read(pa & 0xFFF),
            0x101E_2000 => self.timer01.read(pa & 0xFFF),
            0x101E_3000 => self.timer23.read(pa & 0xFFF),
            0x101E_8000 => self.rtc.read(pa & 0xFFF),
            0x101F_1000 => {
                let v = self.uarts[0].read(pa & 0xFFF);
                self.sync_irqs();
                v
            }
            0x101F_2000 => {
                let v = self.uarts[1].read(pa & 0xFFF);
                self.sync_irqs();
                v
            }
            0x101F_3000 => {
                let v = self.uarts[2].read(pa & 0xFFF);
                self.sync_irqs();
                v
            }
            0x1000_0000..=0x1FFF_F000 => 0,
            _ => return None,
        };
        Some(val)
    }

    fn mmio_write(&mut self, pa: u32, val: u32) -> bool {
        if pa < 0x1000_0000 {
            return false;
        }
        if pa == ARM926_POWEROFF_BASE && val == ARM926_POWEROFF_MAGIC {
            self.poweroff = true;
            return true;
        }
        match pa & 0xFFFF_F000 {
            0x1000_0000 => self.sysregs.write(pa & 0xFFF, val),
            0x1000_3000 => {
                self.sic.write(pa & 0xFFF, val);
                self.sync_irqs();
            }
            0x1014_0000 => self.vic.write(pa & 0xFFF, val),
            0x101E_2000 => {
                self.timer01.write(pa & 0xFFF, val);
                self.sync_irqs();
            }
            0x101E_3000 => {
                self.timer23.write(pa & 0xFFF, val);
                self.sync_irqs();
            }
            0x101E_8000 => {
                self.rtc.write(pa & 0xFFF, val);
                self.sync_irqs();
            }
            0x101F_1000 => {
                self.uarts[0].write(pa & 0xFFF, val);
                self.sync_irqs();
            }
            0x101F_2000 => {
                self.uarts[1].write(pa & 0xFFF, val);
                self.sync_irqs();
            }
            0x101F_3000 => {
                self.uarts[2].write(pa & 0xFFF, val);
                self.sync_irqs();
            }
            0x1000_0000..=0x1FFF_F000 => {}
            _ => return false,
        }
        true
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct IntegratorCpDevices {
    pub cm: IntegratorCmRegs,
    pub pic: IntegratorPic,
    pub timers: IntegratorTimers,
    pub rtc: Pl031Rtc,
    pub cp_ctrl: IntegratorCpCtrl,
    pub uarts: [BoardPl011; 2],
    /// Optional 256 KiB boot ROM / flash at `0x2400_0000` (aliased at `0x0000_0000` when `CM_CTRL.REMAP == 0`).
    pub boot_rom: Vec<u8>,
    pub poweroff: bool,
}

impl IntegratorCpDevices {
    pub fn new(emit_stdout: bool) -> Self {
        Self {
            cm: IntegratorCmRegs::new(),
            pic: IntegratorPic::new(),
            timers: IntegratorTimers::new(),
            rtc: Pl031Rtc::new(),
            cp_ctrl: IntegratorCpCtrl::new(),
            uarts: [BoardPl011::new(emit_stdout), BoardPl011::new(emit_stdout)],
            boot_rom: Vec::new(),
            poweroff: false,
        }
    }

    pub fn sync_irqs(&mut self) {
        let mut lines = 0u32;
        if self.uarts[0].irq_pending() {
            lines |= 1 << 1;
        }
        if self.uarts[1].irq_pending() {
            lines |= 1 << 2;
        }
        if self.timers.channels[0].irq_pending() {
            lines |= 1 << 5;
        }
        if self.timers.channels[1].irq_pending() {
            lines |= 1 << 6;
        }
        if self.timers.channels[2].irq_pending() {
            lines |= 1 << 7;
        }
        if self.rtc.irq_pending() {
            lines |= 1 << 8;
        }
        self.pic.set_raw_lines(lines);
    }

    pub fn tick(&mut self, cycles: u32) {
        self.timers.tick(cycles);
        self.rtc.tick(cycles);
        self.sync_irqs();
    }

    pub fn shutdown_requested(&self) -> bool {
        self.poweroff || self.cm.reset_requested
    }

    fn boot_rom_read(&self, off: usize, out: &mut [u8]) {
        out.fill(0);
        if !self.boot_rom.is_empty() && off < self.boot_rom.len() {
            let end = (off + out.len()).min(self.boot_rom.len());
            let n = end - off;
            out[..n].copy_from_slice(&self.boot_rom[off..end]);
        }
    }

    fn boot_rom_write(&mut self, off: usize, data: &[u8]) {
        if off + data.len() <= BOOT_ROM_SIZE {
            if self.boot_rom.is_empty() {
                self.boot_rom.resize(BOOT_ROM_SIZE, 0);
            }
            self.boot_rom[off..off + data.len()].copy_from_slice(data);
        }
    }

    fn mmio_read(&mut self, pa: u32) -> Option<u32> {
        let val = match pa & 0xFFFF_F000 {
            0x1000_0000 => self.cm.read(pa & 0xFFF),
            0x1300_0000 => self.timers.read(pa & 0xFFF),
            0x1400_0000 => self.pic.read(pa & 0xFFF),
            0x1500_0000 => self.rtc.read(pa & 0xFFF),
            0x1600_0000 => {
                let v = self.uarts[0].read(pa & 0xFFF);
                self.sync_irqs();
                v
            }
            0x1700_0000 => {
                let v = self.uarts[1].read(pa & 0xFFF);
                self.sync_irqs();
                v
            }
            0xCB00_0000 => self.cp_ctrl.read(pa & 0xFFF),
            0x1100_0000..=0x1FFF_F000 | 0xC000_0000..=0xCFFF_F000 => 0,
            _ => return None,
        };
        Some(val)
    }

    fn mmio_write(&mut self, pa: u32, val: u32) -> bool {
        if pa == ARM926_POWEROFF_BASE && val == ARM926_POWEROFF_MAGIC {
            self.poweroff = true;
            return true;
        }
        match pa & 0xFFFF_F000 {
            0x1000_0000 => self.cm.write(pa & 0xFFF, val),
            0x1300_0000 => {
                self.timers.write(pa & 0xFFF, val);
                self.sync_irqs();
            }
            0x1400_0000 => self.pic.write(pa & 0xFFF, val),
            0x1500_0000 => {
                self.rtc.write(pa & 0xFFF, val);
                self.sync_irqs();
            }
            0x1600_0000 => {
                self.uarts[0].write(pa & 0xFFF, val);
                self.sync_irqs();
            }
            0x1700_0000 => {
                self.uarts[1].write(pa & 0xFFF, val);
                self.sync_irqs();
            }
            0xCB00_0000 => self.cp_ctrl.write(pa & 0xFFF, val),
            0x1100_0000..=0x1FFF_F000 | 0xC000_0000..=0xCFFF_F000 => {}
            _ => return false,
        }
        true
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum BoardPeripherals {
    VersatilePb(VersatilePbDevices),
    IntegratorCp(IntegratorCpDevices),
    /// Serialized state only. Live devices belong to the bridge instance.
    Platform {
        identity: String,
        state: Vec<u8>,
    },
}

impl BoardPeripherals {
    pub fn irq_pending(&self) -> bool {
        match self {
            Self::VersatilePb(d) => d.vic.irq_pending(),
            Self::IntegratorCp(d) => d.pic.irq_pending(),
            Self::Platform { .. } => false,
        }
    }

    pub fn fiq_pending(&self) -> bool {
        match self {
            Self::VersatilePb(d) => d.vic.fiq_pending(),
            Self::IntegratorCp(d) => d.pic.fiq_pending(),
            Self::Platform { .. } => false,
        }
    }

    pub fn tick(&mut self, cycles: u32) {
        match self {
            Self::VersatilePb(d) => d.tick(cycles),
            Self::IntegratorCp(d) => d.tick(cycles),
            Self::Platform { .. } => (),
        }
    }

    pub fn shutdown_requested(&self) -> bool {
        match self {
            Self::VersatilePb(d) => d.shutdown_requested(),
            Self::IntegratorCp(d) => d.shutdown_requested(),
            Self::Platform { .. } => false,
        }
    }

    pub fn queue_uart0_input(&mut self, bytes: &[u8]) {
        match self {
            Self::Platform { .. } => (),
            Self::VersatilePb(d) => {
                d.uarts[0].queue_input(bytes);
                d.sync_irqs();
            }
            Self::IntegratorCp(d) => {
                d.uarts[0].queue_input(bytes);
                d.sync_irqs();
            }
        }
    }

    pub fn uart0_tx_log(&self) -> &[u8] {
        match self {
            Self::VersatilePb(d) => &d.uarts[0].tx_log,
            Self::IntegratorCp(d) => &d.uarts[0].tx_log,
            Self::Platform { .. } => &[],
        }
    }

    pub fn set_emit_stdout(&mut self, emit: bool) {
        match self {
            Self::Platform { .. } => (),
            Self::VersatilePb(d) => {
                for u in &mut d.uarts {
                    u.emit_stdout = emit;
                }
            }
            Self::IntegratorCp(d) => {
                for u in &mut d.uarts {
                    u.emit_stdout = emit;
                }
            }
        }
    }
}

struct BoardBridgeState {
    v5_mmu: V5MmuConfig,
    use_v5_mmu: bool,
    privileged: bool,
    big_endian_data: bool,
    last_v5_fault: Option<(V5Fault, V5Access)>,
    tcm: TcmState,
    devices: BoardPeripherals,
    /// Counts the writes of the CPU to the boot ROM.
    rom_writes: u64,
}

struct Arm926BoardBridge {
    trace_pc: std::cell::Cell<Option<u32>>,
    mem: Arc<GuestMemoryMmap>,
    log: AccessLog,
    inner: RefCell<BoardBridgeState>,
    platform: Option<Instance>,
    /// The lines of the external platform at its last tick and the time of
    /// that tick, until an access to its devices or a word of the debug
    /// channel can change them.
    platform_lines: std::cell::Cell<Option<(Lines, u64)>>,
}

impl Arm926BoardBridge {
    fn ram_address(&self, pa: u32) -> u64 {
        if matches!(
            self.inner.borrow().devices,
            BoardPeripherals::IntegratorCp(_)
        ) {
            if let Some(alias) = pa.checked_sub(0x8000_0000)
                && u64::from(alias) <= self.mem.last_addr().raw_value()
            {
                return u64::from(alias);
            }
        }
        u64::from(pa)
    }

    fn external_abort(&self, va: u32, mva: u32, access: V5Access) -> MemoryError {
        self.inner.borrow_mut().last_v5_fault = Some((
            V5Fault {
                fsr: 0x08,
                domain: 0,
                mva,
            },
            access,
        ));
        MemoryError::OutOfBounds(va)
    }

    fn translate(&self, va: u32, access: V5Access) -> std::result::Result<(u32, u32), MemoryError> {
        let (use_v5, mmu_cfg, privileged) = {
            let st = self.inner.borrow();
            (st.use_v5_mmu, st.v5_mmu, st.privileged)
        };
        if !use_v5 {
            return Ok((va, va));
        }
        let walk = |pa: u32| read_descriptor(&self.mem, self.ram_address(pa));
        match mmu_v5::translate_v5(&mmu_cfg, va, privileged, access, walk) {
            Ok(V5Translation { mva, pa, .. }) => Ok((mva, pa)),
            Err(fault) => {
                self.inner.borrow_mut().last_v5_fault = Some((fault, access));
                Err(MemoryError::PermissionDenied(va))
            }
        }
    }

    fn read_bytes(
        &self,
        va: u32,
        buf: &mut [u8],
        access: V5Access,
    ) -> std::result::Result<(), MemoryError> {
        let (mva, pa) = self.translate(va, access)?;
        {
            let st = self.inner.borrow();
            let hit = match access {
                V5Access::Execute => st.tcm.try_fetch(mva, buf),
                V5Access::Read => st.tcm.try_read_data(mva, buf),
                V5Access::Write => false,
            };
            if hit {
                return Ok(());
            }
        }

        if let Some(platform) = &self.platform {
            let addr = u64::from(pa);
            let end = self.mem.last_addr().raw_value();
            if addr > end {
                if let Some(pc) = self.trace_pc.get() {
                    eprintln!("pc={pc:#010x} MMIO read pa={addr:#010x} size={}", buf.len());
                }
                if matches!(access, V5Access::Execute) {
                    return Err(self.external_abort(va, mva, access));
                }
                self.platform_lines.set(None);
                return platform
                    .bus
                    .read_strict(addr, buf)
                    .map_err(|_| self.external_abort(va, mva, access));
            }
            if addr + buf.len() as u64 > end + 1 {
                return Err(self.external_abort(va, mva, access));
            }
            return self
                .mem
                .read_slice(buf, GuestAddress(addr))
                .map_err(|_| self.external_abort(va, mva, access));
        }

        // Integrator/CP boot-ROM alias (`0x0000_0000..0x0003_FFFF` when `CM_CTRL.REMAP == 0`),
        // direct boot-ROM window (`0x2400_0000..0x2403_FFFF`), and `0x8000_0000` SDRAM alias:
        {
            let mut st = self.inner.borrow_mut();
            if let BoardPeripherals::IntegratorCp(ref icp) = st.devices {
                if !icp.cm.remap_enabled() && (pa as usize) + buf.len() <= BOOT_ROM_SIZE {
                    icp.boot_rom_read(pa as usize, buf);
                    return Ok(());
                }
                if (0x2400_0000..0x2404_0000).contains(&pa) {
                    let off = (pa - 0x2400_0000) as usize;
                    if off + buf.len() <= BOOT_ROM_SIZE {
                        icp.boot_rom_read(off, buf);
                        return Ok(());
                    }
                }
            }
            // Device MMIO windows (word/sub-word read):
            let aligned_pa = pa & !3;
            let mmio_word = match &mut st.devices {
                BoardPeripherals::VersatilePb(vpb) => vpb.mmio_read(aligned_pa),
                BoardPeripherals::IntegratorCp(icp) => icp.mmio_read(aligned_pa),
                BoardPeripherals::Platform { .. } => None,
            };
            if let Some(word) = mmio_word {
                let le = word.to_le_bytes();
                let lane = (pa & 3) as usize;
                for (i, out) in buf.iter_mut().enumerate() {
                    *out = le.get(lane + i).copied().unwrap_or(0);
                }
                return Ok(());
            }
        }

        self.mem
            .read_slice(buf, GuestAddress(self.ram_address(pa)))
            .map_err(|_| self.external_abort(va, mva, access))
    }

    fn write_bytes(&self, va: u32, data: &[u8]) -> std::result::Result<(), MemoryError> {
        let (mva, pa) = self.translate(va, V5Access::Write)?;
        {
            let mut st = self.inner.borrow_mut();
            if st.tcm.try_write_data(mva, data) {
                return Ok(());
            }
            if let Some(platform) = &self.platform {
                drop(st);
                let addr = u64::from(pa);
                let end = self.mem.last_addr().raw_value();
                if addr > end {
                    if let Some(pc) = self.trace_pc.get() {
                        eprintln!("pc={pc:#010x} MMIO write pa={addr:#010x} data={data:02x?}");
                    }
                    self.platform_lines.set(None);
                    return platform
                        .bus
                        .write_strict(addr, data)
                        .map_err(|_| self.external_abort(va, mva, V5Access::Write));
                }
                if addr + data.len() as u64 > end + 1 {
                    return Err(self.external_abort(va, mva, V5Access::Write));
                }
                return reservations::write(&self.mem, addr, data)
                    .map_err(|_| self.external_abort(va, mva, V5Access::Write));
            }
            if let BoardPeripherals::IntegratorCp(ref mut icp) = st.devices
                && (0x2400_0000..0x2404_0000).contains(&pa)
            {
                let off = (pa - 0x2400_0000) as usize;
                icp.boot_rom_write(off, data);
                st.rom_writes += 1;
                return Ok(());
            }

            let aligned_pa = pa & !3;
            let lane = (pa & 3) as usize;
            let val = if data.len() == 4 && lane == 0 {
                u32::from_le_bytes([data[0], data[1], data[2], data[3]])
            } else {
                let mut b = [0u8; 4];
                for (i, &v) in data.iter().enumerate() {
                    if lane + i < 4 {
                        b[lane + i] = v;
                    }
                }
                u32::from_le_bytes(b)
            };
            let handled = match &mut st.devices {
                BoardPeripherals::VersatilePb(vpb) => vpb.mmio_write(aligned_pa, val),
                BoardPeripherals::IntegratorCp(icp) => {
                    let had_remap = icp.cm.remap_enabled();
                    let handled = icp.mmio_write(aligned_pa, val);
                    if icp.cm.remap_enabled() != had_remap {
                        // The lowest addresses have the boot ROM or RAM now.
                        self.log.flush(Flush::All);
                    }
                    handled
                }
                BoardPeripherals::Platform { .. } => false,
            };
            if handled {
                return Ok(());
            }
        }

        let store = if matches!(self.memory_page(pa), Some(Backing::Ram(_))) {
            reservations::write
        } else {
            // Loads find the boot ROM at this address. Nobody could tell from
            // the instruction that it changes the RAM behind it.
            reservations::write_from_device
        };
        store(&self.mem, self.ram_address(pa), data)
            .map_err(|_| self.external_abort(va, mva, V5Access::Write))
    }
}

impl ArmMemory for Arm926BoardBridge {
    fn set_user_access(&mut self, user: bool) {
        self.inner.borrow_mut().privileged = !user;
    }

    fn access_log(&self) -> Option<&AccessLog> {
        Some(&self.log)
    }

    fn is_big_endian(&self) -> bool {
        self.inner.borrow().big_endian_data
    }

    fn write_jazelle_words(
        &mut self,
        words: &[(u32, u32)],
    ) -> std::result::Result<(), (u32, MemoryError)> {
        if let &[(addr, value)] = words {
            return self.write_word(addr, value).map_err(|e| (addr, e));
        }
        // Never invoke a device callback during preflight. Only RAM and TCM
        // can participate in a fault-atomic multiword store.
        let access = V5Access::Write;
        let big_endian = self.inner.borrow().big_endian_data;
        let mut stores = Vec::with_capacity(words.len());
        for &(va, value) in words {
            let (mva, pa) = self.translate(va, access).map_err(|e| (va, e))?;
            let gpa = self.ram_address(pa);
            if !self.inner.borrow().tcm.contains_data(mva, 4) {
                if gpa >= 0x1000_0000 || reservations::preflight_write(&self.mem, gpa, 4).is_err() {
                    return Err((va, self.external_abort(va, mva, access)));
                }
            }
            let bytes = if big_endian {
                value.to_be_bytes()
            } else {
                value.to_le_bytes()
            };
            stores.push((va, mva, gpa, bytes));
        }
        for (va, mva, gpa, bytes) in stores {
            if !self.inner.borrow_mut().tcm.try_write_data(mva, &bytes) {
                reservations::write(&self.mem, gpa, &bytes)
                    .map_err(|_| (va, self.external_abort(va, mva, access)))?;
            }
        }
        Ok(())
    }

    fn read_word(&self, addr: u32) -> std::result::Result<u32, MemoryError> {
        let mut b = [0u8; 4];
        self.read_bytes(addr, &mut b, V5Access::Read)?;
        Ok(if self.inner.borrow().big_endian_data {
            u32::from_be_bytes(b)
        } else {
            u32::from_le_bytes(b)
        })
    }

    fn write_word(&mut self, addr: u32, value: u32) -> std::result::Result<(), MemoryError> {
        let b = if self.inner.borrow().big_endian_data {
            value.to_be_bytes()
        } else {
            value.to_le_bytes()
        };
        self.write_bytes(addr, &b)
    }

    fn read_halfword(&self, addr: u32) -> std::result::Result<u16, MemoryError> {
        let mut b = [0u8; 2];
        self.read_bytes(addr, &mut b, V5Access::Read)?;
        Ok(if self.inner.borrow().big_endian_data {
            u16::from_be_bytes(b)
        } else {
            u16::from_le_bytes(b)
        })
    }

    fn write_halfword(&mut self, addr: u32, value: u16) -> std::result::Result<(), MemoryError> {
        let b = if self.inner.borrow().big_endian_data {
            value.to_be_bytes()
        } else {
            value.to_le_bytes()
        };
        self.write_bytes(addr, &b)
    }

    fn read_byte(&self, addr: u32) -> std::result::Result<u8, MemoryError> {
        let mut b = [0u8; 1];
        self.read_bytes(addr, &mut b, V5Access::Read)?;
        Ok(b[0])
    }

    fn fetch_byte(&self, addr: u32) -> std::result::Result<u8, MemoryError> {
        let mut b = [0u8; 1];
        self.read_bytes(addr, &mut b, V5Access::Execute)?;
        Ok(b[0])
    }

    fn write_byte(&mut self, addr: u32, value: u8) -> std::result::Result<(), MemoryError> {
        self.write_bytes(addr, &[value])
    }
}

// =============================================================================
// Full-System ARM926EJ-S Board vCPU & Checkpoint Envelope
// =============================================================================

#[derive(Serialize, Deserialize)]
struct BoardCheckpointPayload {
    id: u32,
    isa: Aarch32Isa,
    has_vfp9_s: bool,
    cpu: Armv7Cpu,
    tcm: TcmState,
    jazelle: JazelleState,
    psr_j_bits: u8,
    xscale: XscaleState,
    insn_count: u64,
    devices: BoardPeripherals,
}

pub struct Arm926BoardVcpu {
    clock: Option<Arc<TimingContext>>,
    id: u32,
    board: Arm32BoardKind,
    cpu: Armv7Cpu,
    bridge: Arm926BoardBridge,
    decoder: Decoder,
    excl: ExclusiveMonitor,
    insn_count: u64,
    console_rx: Option<Arc<std::sync::Mutex<Vec<u8>>>>,
    native: NativeExecution,
}

/// How a step begins.
enum StepStart {
    /// The instruction at the PC runs next.
    Execute,
    /// The step ends without an instruction.
    Finished(Option<VcpuExit>),
}

impl Arm926BoardVcpu {
    pub fn with_platform(
        mem: Arc<GuestMemoryMmap>,
        factory: Arc<dyn PlatformFactory>,
        clock: Arc<TimingContext>,
    ) -> Result<Self> {
        let platform = Instance::new(factory, mem.clone(), None)?;
        let mut cpu = Self::new(0, Arm32BoardKind::VersatilePb, mem, false);
        cpu.bridge.inner.borrow_mut().devices = BoardPeripherals::Platform {
            identity: platform.factory.identity().to_owned(),
            state: Vec::new(),
        };
        cpu.bridge.platform = Some(platform);
        if std::env::var_os("RAX_ARM926_TRACE").is_some() {
            cpu.bridge.trace_pc.set(Some(0));
        }
        cpu.clock = Some(clock);
        Ok(cpu)
    }

    pub fn new(
        id: u32,
        board: Arm32BoardKind,
        mem: Arc<GuestMemoryMmap>,
        emit_stdout: bool,
    ) -> Self {
        let mut cpu = Armv7Cpu::new();
        cpu.standalone_hstr = Some(0);
        // ARM926EJ-S full-system boards include the VFP9-S VFPv2 D16 coprocessor by default.
        cpu.configure_core_profile(Aarch32CoreProfile::arm926ejs(true));
        let devices = match board {
            Arm32BoardKind::IntegratorCp => {
                BoardPeripherals::IntegratorCp(IntegratorCpDevices::new(emit_stdout))
            }
            _ => BoardPeripherals::VersatilePb(VersatilePbDevices::new(emit_stdout)),
        };
        Self {
            clock: None,
            id,
            board,
            cpu,
            native: NativeExecution::new(mem.clone()),
            bridge: Arm926BoardBridge {
                trace_pc: std::cell::Cell::new(None),
                platform: None,
                platform_lines: std::cell::Cell::new(None),
                mem,
                log: AccessLog::default(),
                inner: RefCell::new(BoardBridgeState {
                    v5_mmu: V5MmuConfig::default(),
                    use_v5_mmu: true,
                    privileged: true,
                    big_endian_data: false,
                    last_v5_fault: None,
                    tcm: TcmState::default(),
                    devices,
                    rom_writes: 0,
                }),
            },
            decoder: Decoder::new_aarch32(),
            excl: ExclusiveMonitor::default(),
            insn_count: 0,
            console_rx: None,
        }
    }

    /// Override the configured 32-bit ARM ISA profile (keeps `arm926ejs(true)` with `VFP9-S`
    /// when `isa == Aarch32Isa::V5TEJ`).
    pub fn configure_isa(&mut self, isa: Aarch32Isa) {
        if isa == Aarch32Isa::V5TEJ {
            self.cpu
                .configure_core_profile(Aarch32CoreProfile::arm926ejs(true));
        } else {
            self.cpu.configure_isa(isa);
        }
        self.native.forget_memory();
    }

    /// Permits native code in [`VCpu::run_retirement_budget`]. The caller has
    /// to write guest RAM through [`rax_memory::reservations`] or set the CPU
    /// state after other stores.
    pub fn set_coordinated_jit(&mut self, enabled: bool) {
        self.native.set_allowed(enabled);
    }

    /// Enable or silence host stdout mirroring on board PL011 UARTs (useful for hermetic tests).
    pub fn set_uart_stdout(&mut self, emit: bool) {
        self.bridge.inner.borrow_mut().devices.set_emit_stdout(emit);
    }

    /// Inspect all bytes transmitted by the guest on primary `UART0`.
    pub fn uart0_output(&self) -> Vec<u8> {
        self.bridge.inner.borrow().devices.uart0_tx_log().to_vec()
    }

    /// Queue incoming RX bytes onto primary `UART0`.
    pub fn queue_uart0_input(&mut self, bytes: &[u8]) {
        self.bridge
            .inner
            .borrow_mut()
            .devices
            .queue_uart0_input(bytes);
    }

    /// Preload Integrator/CP's 256 KiB boot ROM (`0x2400_0000`, aliased at `0x0000_0000`
    /// when `CM_CTRL.REMAP == 0`) and optionally clear `CM_CTRL.REMAP` for cold boot-ROM execution.
    pub fn load_integrator_boot_rom(&mut self, rom: &[u8], start_unremapped: bool) {
        self.native.forget_memory();
        let mut st = self.bridge.inner.borrow_mut();
        if let BoardPeripherals::IntegratorCp(ref mut icp) = st.devices {
            icp.boot_rom.clear();
            icp.boot_rom.resize(BOOT_ROM_SIZE, 0);
            let n = rom.len().min(BOOT_ROM_SIZE);
            icp.boot_rom[..n].copy_from_slice(&rom[..n]);
            if start_unremapped {
                icp.cm.ctrl &= !CM_CTRL_REMAP;
            }
        }
    }

    fn context_kind(&self) -> u32 {
        if self.bridge.platform.is_some() {
            return ARM926_PLATFORM_CONTEXT;
        }
        match self.board {
            Arm32BoardKind::IntegratorCp => INTEGRATORCP_CONTEXT,
            _ => VERSATILEPB_CONTEXT,
        }
    }

    fn context_tag(&self) -> &'static [u8; 8] {
        if self.bridge.platform.is_some() {
            return b"RAXSOC01";
        }
        match self.board {
            Arm32BoardKind::IntegratorCp => ICP_TAG,
            _ => VPB_TAG,
        }
    }

    fn sync_bridge_from_cpu(&mut self) {
        let profile = self.cpu.core_profile();
        let mut st = self.bridge.inner.borrow_mut();
        st.use_v5_mmu = profile.mmu == Aarch32MmuModel::VmsaV4V5;
        st.v5_mmu = V5MmuConfig::of(&self.cpu.cp15);
        st.privileged = self.cpu.is_privileged();
        st.big_endian_data = self.cpu.has_big_endian_data();
        st.last_v5_fault = None;
    }

    fn deliver_exception(&mut self, exc: ExceptionType) {
        if self.bridge.trace_pc.get().is_some() {
            eprintln!(
                "pc={:#010x} exception={exc:?} lr={:#010x} dfsr={:#x} dfar={:#x}",
                self.cpu.regs[15], self.cpu.regs[14], self.cpu.cp15.dfsr, self.cpu.cp15.dfar
            );
        }
        let vbar = self.cpu.cp15.sctlr.vector_base();
        let mut exec = Executor::with_vbar(&mut self.cpu, &mut self.bridge, vbar);
        exec.exclusive_monitor = self.excl.clone();
        exec.take_exception(exc);
        self.excl = exec.exclusive_monitor.clone();
    }

    fn latch_and_deliver_abort(&mut self, fault_va: u32, is_fetch: bool) {
        let recorded = self.bridge.inner.borrow_mut().last_v5_fault.take();
        if is_fetch {
            if let Some((f, _)) = recorded {
                self.cpu.cp15.ifsr = f.fsr & 0xF;
            }
            self.deliver_exception(ExceptionType::PrefetchAbort(fault_va));
        } else {
            if let Some((f, _)) = recorded {
                self.cpu.cp15.dfsr = f.to_dfsr();
                self.cpu.cp15.dfar = f.mva;
            }
            self.deliver_exception(ExceptionType::DataAbort(fault_va));
        }
    }

    /// Moves console input from the host to `UART0`.
    fn poll_console(&mut self) {
        if let Some(ref rx_buf) = self.console_rx
            && let Ok(mut pending) = rx_buf.try_lock()
            && !pending.is_empty()
        {
            self.bridge
                .inner
                .borrow_mut()
                .devices
                .queue_uart0_input(&pending);
            pending.clear();
        }
    }

    /// Runs one instruction with all its effects on the board.
    pub fn step_one(&mut self) -> Result<Option<VcpuExit>> {
        match self.begin_step()? {
            StepStart::Execute => {}
            StepStart::Finished(exit) => return Ok(exit),
        }
        self.cpu.begin_attempt();
        if self.cpu.cpsr.j {
            self.step_jazelle();
            return Ok(None);
        }
        match self.fetch() {
            Some(insn) => self.execute(&insn),
            None => Ok(None),
        }
    }

    /// Moves the board's clocks by one instruction and takes a pending
    /// interrupt.
    fn begin_step(&mut self) -> Result<StepStart> {
        self.poll_console();
        // 1. Advance board timers/clocks and evaluate pending FIQ / IRQ lines:
        let (mut fiq_line, mut irq_line, shutdown) = if let Some(lines) = self.sample_platform()? {
            (lines.fiq, lines.irq, lines.shutdown)
        } else {
            let mut st = self.bridge.inner.borrow_mut();
            st.devices.tick(1);
            (
                st.devices.fiq_pending(),
                st.devices.irq_pending(),
                st.devices.shutdown_requested(),
            )
        };
        if shutdown {
            return Ok(StepStart::Finished(Some(VcpuExit::Shutdown)));
        }

        // Asynchronous interrupt wakeup from WFI (`is_halted`):
        // ARM926EJ-S wakes from WFI when an enabled VIC/PIC interrupt asserts, even if CPSR.I/F is set,
        // and immediately vectors to FIQ/IRQ when CPSR.F/I is unmasked!
        if self.cpu.is_halted {
            if fiq_line || irq_line {
                self.cpu.is_halted = false;
                self.cpu.wake();
            } else {
                if self.bridge.platform.is_some() {
                    return Ok(StepStart::Finished(None));
                }
                // Fast-forward timers in chunks while sleeping in WFI so periodic timers wake promptly!
                let (fiq2, irq2) = {
                    let mut st = self.bridge.inner.borrow_mut();
                    st.devices.tick(64);
                    (st.devices.fiq_pending(), st.devices.irq_pending())
                };
                if fiq2 || irq2 {
                    fiq_line = fiq2;
                    irq_line = irq2;
                    self.cpu.is_halted = false;
                    self.cpu.wake();
                } else {
                    return Ok(StepStart::Finished(None));
                }
            }
        }

        if fiq_line && !self.cpu.cpsr.f {
            self.deliver_exception(ExceptionType::Fiq);
            return Ok(StepStart::Finished(None));
        }
        if irq_line && !self.cpu.cpsr.i {
            self.deliver_exception(ExceptionType::Irq);
            return Ok(StepStart::Finished(None));
        }

        self.sync_bridge_from_cpu();
        if self.bridge.trace_pc.get().is_some() {
            self.bridge.trace_pc.set(Some(self.cpu.regs[15]));
        }
        Ok(StepStart::Execute)
    }

    /// Lets an external platform serve its clocks and the debug channel, and
    /// samples its lines. Returns `None` if the devices are built in.
    fn sample_platform(&mut self) -> Result<Option<Lines>> {
        let (Some(platform), Some(clock)) = (&mut self.bridge.platform, &self.clock) else {
            return Ok(None);
        };
        let now = clock.elapsed_nanos();
        let lines = platform.devices.tick(now, &mut self.cpu.dcc)?;
        self.bridge.platform_lines.set(Some((lines, now)));
        Ok(Some(lines))
    }

    /// Gives the TCMs to the bridge for accesses, or takes them back.
    fn swap_tcm(&mut self) {
        if self.cpu.core_profile().has_tcm() {
            std::mem::swap(&mut self.cpu.tcm, &mut self.bridge.inner.borrow_mut().tcm);
        }
    }

    /// 2. Hardware Jazelle DBX (`CPSR.J == 1`) execution path:
    fn step_jazelle(&mut self) {
        if !self.cpu.core_profile().has_jazelle_dbx() || self.cpu.cpsr.t {
            self.deliver_exception(ExceptionType::UndefinedInstruction);
            return;
        }
        self.swap_tcm();
        let vbar = self.cpu.cp15.sctlr.vector_base();
        let outcome = {
            let mut exec = Executor::with_vbar(&mut self.cpu, &mut self.bridge, vbar);
            exec.exclusive_monitor = self.excl.clone();
            let res = exec.step_jazelle();
            self.excl = exec.exclusive_monitor.clone();
            res
        };
        self.swap_tcm();
        match outcome {
            JazelleStepResult::Continue(next_pc) | JazelleStepResult::TrapToArm(next_pc) => {
                self.cpu.regs[15] = next_pc;
                self.insn_count = self.insn_count.wrapping_add(1);
            }
            JazelleStepResult::PrefetchFault { addr, .. } => {
                self.latch_and_deliver_abort(addr, true);
            }
            JazelleStepResult::DataFault { addr, .. } => {
                self.latch_and_deliver_abort(addr, false);
            }
        }
    }

    /// 3. ARM / Thumb-1 instruction fetch. Delivers the exception if there is
    /// no instruction to execute.
    fn fetch(&mut self) -> Option<DecodedInsn> {
        let pc = self.cpu.regs[15];
        let is_thumb = self.cpu.cpsr.t;
        let len = if is_thumb { 2 } else { 4 };
        let mut bytes = [0u8; 4];
        self.swap_tcm();
        let fetched = self
            .bridge
            .read_bytes(pc, &mut bytes[..len], V5Access::Execute);
        self.swap_tcm();
        if fetched.is_err() {
            self.latch_and_deliver_abort(pc, true);
            return None;
        }
        self.cpu.attempts.fetched(&bytes[..len]);

        self.decoder.set_state(if is_thumb {
            ExecutionState::Thumb
        } else {
            ExecutionState::Aarch32
        });
        let isa = self.cpu.core_profile().isa;
        let decoded = self.decoder.decode_for_isa(&bytes[..len], isa);
        if decoded.is_err() {
            self.deliver_exception(ExceptionType::UndefinedInstruction);
        }
        decoded.ok()
    }

    /// Executes the instruction at the PC, whose decoding is `decoded`.
    fn execute(&mut self, decoded: &DecodedInsn) -> Result<Option<VcpuExit>> {
        let pc = self.cpu.regs[15];
        let len = u32::from(decoded.size);
        // MCR and MRC reach the TCM registers through CP15 c9 and perform no
        // bus accesses. For all others the bridge serves the TCMs.
        let coproc_reg_xfer = matches!(
            decoded.mnemonic,
            Mnemonic::MCR | Mnemonic::MRC | Mnemonic::MCR2 | Mnemonic::MRC2
        );
        let channel = self.cpu.dcc;
        if !coproc_reg_xfer {
            self.swap_tcm();
        }

        let vbar = self.cpu.cp15.sctlr.vector_base();
        let snapshot = (self.cpu.regs, self.cpu.cpsr.clone());
        let result = {
            let mut exec = Executor::with_vbar(&mut self.cpu, &mut self.bridge, vbar);
            exec.exclusive_monitor = self.excl.clone();
            let res = exec.execute_for_vcpu(decoded);
            self.excl = exec.exclusive_monitor.clone();
            res
        };
        if !coproc_reg_xfer {
            self.swap_tcm();
        }
        self.note_transfer(channel);

        match result {
            ExecResult::Continue => {
                self.cpu.regs[15] = pc.wrapping_add(len);
            }
            ExecResult::Branch(target) => {
                self.cpu.regs[15] = target;
            }
            ExecResult::Halt => {
                self.cpu.regs[15] = pc.wrapping_add(len);
                self.cpu.halt(decoded.mnemonic == Mnemonic::WFE);
            }
            ExecResult::Undefined => {
                (self.cpu.regs, self.cpu.cpsr) = snapshot;
                self.deliver_exception(ExceptionType::UndefinedInstruction);
                return Ok(None);
            }
            ExecResult::Exception(
                exc @ (ExceptionType::UndefinedInstruction
                | ExceptionType::FloatingPoint(_)
                | ExceptionType::HypervisorTrap { .. }),
            ) => {
                (self.cpu.regs, self.cpu.cpsr) = snapshot;
                self.deliver_exception(exc);
                return Ok(None);
            }
            ExecResult::Exception(exc) => {
                self.deliver_exception(exc);
            }
            ExecResult::MemoryFault(err) => {
                (self.cpu.regs, self.cpu.cpsr) = snapshot;
                self.data_abort(err);
                return Ok(None);
            }
            ExecResult::FpAccessTrap { .. } => {
                (self.cpu.regs, self.cpu.cpsr) = snapshot;
                self.deliver_exception(ExceptionType::UndefinedInstruction);
                return Ok(None);
            }
        }

        Ok(self.count_instruction())
    }

    /// Takes the exception for a data access of the instruction at the PC that
    /// failed with `error`.
    fn data_abort(&mut self, error: MemoryError) {
        let (MemoryError::Unaligned(address)
        | MemoryError::OutOfBounds(address)
        | MemoryError::PermissionDenied(address)
        | MemoryError::BusError(address)) = error;
        self.latch_and_deliver_abort(address, false);
    }

    /// Counts a completed instruction, which can have shut down the machine.
    fn count_instruction(&mut self) -> Option<VcpuExit> {
        self.insn_count = self.insn_count.wrapping_add(1);
        let is_shut_down = self.bridge.inner.borrow().devices.shutdown_requested();
        is_shut_down.then_some(VcpuExit::Shutdown)
    }
}

impl VCpu for Arm926BoardVcpu {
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

    fn arm926_input(&mut self, event: Command) -> Result<()> {
        self.bridge.platform_lines.set(None);
        self.bridge
            .platform
            .as_mut()
            .ok_or_else(|| Error::InvalidConfig("no external board".into()))?
            .devices
            .input(event)
    }

    fn required_private_checkpoint_kind(&self) -> Option<u32> {
        Some(self.context_kind())
    }

    fn capture_backend_context(&self) -> Result<Option<BackendContext>> {
        Ok(Some(BackendContext {
            kind: self.context_kind(),
            data: self.save_board_context()?,
        }))
    }

    fn capture_backend_context_for_mapping(
        &self,
        _memory: &GuestMemoryMmap,
    ) -> Result<Option<BackendContext>> {
        self.capture_backend_context()
    }

    fn validate_checkpoint_context(
        &self,
        state: &CpuState,
        emulator: &EmulatorState,
        context: Option<&BackendContext>,
    ) -> Result<()> {
        validate_platform_checkpoint_state(&self.cpu, state)?;
        let Some(context) = context else {
            return Err(Error::InvalidConfig(
                "ARM926 board checkpoint requires private board context".into(),
            ));
        };
        if context.kind != self.context_kind() {
            return Err(Error::InvalidConfig(
                "ARM926 board checkpoint context producer differs from target board".into(),
            ));
        }
        let payload = self.decode_board_payload(&context.data)?;
        validate_checkpoint_halt(payload.cpu.is_halted, emulator.halted, true)?;
        if codec::serialize(&public_state(&payload.cpu))
            .map_err(|e| Error::Emulator(e.to_string()))?
            != codec::serialize(state).map_err(|e| Error::Emulator(e.to_string()))?
        {
            return Err(Error::InvalidConfig(
                "public registers disagree with ARM926 board context".into(),
            ));
        }
        Ok(())
    }

    fn prepare_checkpoint_replacement(
        &self,
        state: &CpuState,
        emulator: &EmulatorState,
        context: Option<&BackendContext>,
        _resources: &PreparedResources,
    ) -> Result<Option<Box<dyn VCpu>>> {
        self.validate_checkpoint_context(state, emulator, context)?;
        let Some(context) = context else {
            return Ok(None);
        };
        let mut candidate =
            if let (Some(instance), Some(clock)) = (&self.bridge.platform, &self.clock) {
                Self::with_platform(
                    self.bridge.mem.clone(),
                    instance.factory.clone(),
                    clock.clone(),
                )?
            } else {
                Self::new(self.id, self.board, self.bridge.mem.clone(), true)
            };
        candidate.set_coordinated_jit(self.native.is_allowed());
        candidate.console_rx = self.console_rx.clone();
        candidate.restore_board_context(&context.data)?;
        Ok(Some(Box::new(candidate)))
    }

    fn restore_checkpoint_context(
        &mut self,
        state: &CpuState,
        emulator: &EmulatorState,
        context: Option<&BackendContext>,
    ) -> Result<()> {
        self.validate_checkpoint_context(state, emulator, context)?;
        if let Some(context) = context {
            self.restore_board_context(&context.data)
        } else {
            let _ = apply_public_registers;
            self.set_state(state)?;
            self.set_emulator_state(emulator)
        }
    }

    fn run(&mut self) -> Result<VcpuExit> {
        for _ in 0..BATCH_STEPS {
            if let Some(exit) = self.step_one()? {
                return Ok(exit);
            }
        }
        Ok(VcpuExit::Hlt)
    }

    fn attach_arm926_console_rx(&mut self, rx: Arc<std::sync::Mutex<Vec<u8>>>) {
        self.console_rx = Some(rx);
    }

    fn clock_idle(&self) -> Result<ClockIdle> {
        if self.cpu.is_halted
            && let (Some(instance), Some(clock)) = (&self.bridge.platform, &self.clock)
        {
            let now = clock.checkpoint_state();
            let delay = instance
                .devices
                .deadline_ns()
                .map(|deadline| (u128::from(deadline) * 3).saturating_sub(now.elapsed_quanta()));
            if delay != Some(0) {
                return Ok(ClockIdle::Waiting {
                    timer_delay_quanta: delay,
                });
            }
        }
        Ok(ClockIdle::Runnable)
    }

    fn step_insn(&mut self) -> Result<Option<VcpuExit>> {
        self.step_one()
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
        // Without the MMU of this core, addresses are physical.
        let mmu = if self.cpu.core_profile().mmu == Aarch32MmuModel::VmsaV4V5 {
            V5MmuConfig::of(&self.cpu.cp15)
        } else {
            V5MmuConfig::default()
        };
        let bridge = &self.bridge;
        let read = |address| read_descriptor(&bridge.mem, bridge.ram_address(address));
        let page = frames::find_v5(mmu, address, read)?;
        let is_device = self.cpu.tcm.contains_data(page.mva, 1 << PAGE_BITS)
            || !matches!(bridge.memory_page(page.pa), Some(Backing::Ram(_)));
        Some(Frame {
            number: bridge.ram_address(page.pa) >> PAGE_BITS,
            reach: Reach::Root,
            is_device,
        })
    }

    fn read_registers(&self, cells: &mut [u64]) -> bool {
        self.cpu.copy_registers(cells);
        true
    }

    fn current_pc(&self) -> u64 {
        u64::from(self.cpu.regs[15])
    }

    fn set_current_pc(&mut self, pc: u64) -> Result<()> {
        self.cpu.regs[15] = pc as u32;
        Ok(())
    }

    fn wake(&mut self) {
        self.cpu.is_halted = false;
        self.cpu.wake();
    }

    fn get_state(&self) -> Result<CpuState> {
        Ok(public_state(&self.cpu))
    }

    fn set_state(&mut self, state: &CpuState) -> Result<()> {
        let CpuState::Aarch32(s) = state else {
            return Err(Error::Emulator(
                "expected AArch32 state for ARM926 board".into(),
            ));
        };
        apply_public_state(&mut self.cpu, s);
        self.sync_bridge_from_cpu();
        self.native.forget_memory();
        Ok(())
    }

    fn get_emulator_state(&self) -> Option<EmulatorState> {
        self.cpu.is_halted.then(|| EmulatorState {
            halted: true,
            ..Default::default()
        })
    }

    fn set_emulator_state(&mut self, state: &EmulatorState) -> Result<()> {
        self.cpu.restore_public_halt(state.halted);
        self.excl = ExclusiveMonitor::default();
        Ok(())
    }

    fn complete_io_in(&mut self, _data: &[u8]) {}

    fn id(&self) -> u32 {
        self.id
    }

    fn instruction_count(&self) -> u64 {
        self.insn_count
    }
}

#[cfg(test)]
mod interrupt_tests;

#[cfg(test)]
mod observation_tests;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn jazelle_lstore_aborts_on_the_second_word_without_touching_ram_or_mmio() {
        for (board, base, uart) in [
            (
                Arm32BoardKind::VersatilePb,
                0,
                VERSATILEPB_UART0_BASE as u32,
            ),
            (Arm32BoardKind::IntegratorCp, 0x8000_0000, 0x1600_0000),
        ] {
            let mem = Arc::new(GuestMemoryMmap::from_ranges(&[(GuestAddress(0), 0x4000)]).unwrap());
            mem.write_slice(&[0x3f], GuestAddress(0x1000)).unwrap(); // lstore_0
            mem.write_slice(&[0xaa; 4], GuestAddress(0x3ffc)).unwrap();
            let mut vcpu = Arm926BoardVcpu::new(0, board, mem.clone(), false);
            let cpu = &mut vcpu.cpu;
            cpu.jazelle.jmcr = 1;
            cpu.jazelle.joscr = 2;
            cpu.cpsr.j = true;
            cpu.regs[0] = 0x0123_4567;
            cpu.regs[1] = 0x89ab_cdef;
            cpu.regs[4] = (2 << 2) | 2;
            cpu.regs[7] = base + 0x3ffc;
            cpu.regs[14] = base + 0x1000;
            cpu.regs[15] = cpu.regs[14];

            assert!(vcpu.step_one().unwrap().is_none());
            assert_eq!(vcpu.cpu.cp15.dfar, base + 0x4000);
            assert_eq!(vcpu.cpu.regs[15], vcpu.cpu.cp15.sctlr.vector_base() + 0x10);
            assert_eq!(vcpu.cpu.regs[4], (2 << 2) | 2);
            assert_eq!(vcpu.insn_count, 0);
            assert_eq!(
                mem.read_obj::<u32>(GuestAddress(0x3ffc)).unwrap(),
                0xaaaa_aaaa
            );

            let err = vcpu
                .bridge
                .write_jazelle_words(&[(uart, 65), (uart + 4, 66)])
                .unwrap_err();
            assert_eq!(err.0, uart);
            assert!(vcpu.uart0_output().is_empty());
            vcpu.bridge.write_jazelle_words(&[(uart, 67)]).unwrap();
            assert_eq!(vcpu.uart0_output(), b"C");
        }
    }
}
