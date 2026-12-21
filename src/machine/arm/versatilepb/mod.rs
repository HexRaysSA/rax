//! RealView Versatile/PB926EJ-S (`versatilepb`, `MACH_TYPE = 387`) machine and shared
//! full-system `Arm926BoardVcpu` runtime for `versatilepb` and `integratorcp`.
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

use serde::{Deserialize, Serialize};
use vm_memory::{Address, Bytes, GuestAddress, GuestMemory, GuestMemoryMmap};

use crate::backend::emulator::aarch32::context::validate_checkpoint_halt;
use crate::backend::emulator::aarch32::{apply_public_registers, apply_public_state, public_state};
use crate::config::{Aarch32Isa, Arm32BoardKind, VmConfig};
use crate::devices::bus::{IoBus, MmioBus};
use crate::devices::integrator::{
    IntegratorCmRegs, IntegratorCpCtrl, IntegratorPic, IntegratorTimers,
};
use crate::devices::pl031_rtc::Pl031Rtc;
use crate::devices::pl190_vic::Pl190Vic;
use crate::devices::sp804_timer::Sp804DualTimer;
use crate::devices::versatile::{BoardPl011, VersatileSic, VersatileSysRegs};
use crate::error::{Error, Result};
use crate::isa::arm::aarch32::cpu::{ArmMemory, MemoryError};
use crate::isa::arm::aarch32::jazelle::{JazelleState, JazelleStepResult};
use crate::isa::arm::aarch32::mmu_v5::{self, V5Access, V5Fault, V5MmuConfig, V5Translation};
use crate::isa::arm::aarch32::profile::{Aarch32CoreProfile, Aarch32MmuModel};
use crate::isa::arm::aarch32::tcm::TcmState;
use crate::isa::arm::aarch32::xscale::XscaleState;
use crate::isa::arm::instructions::ExclusiveMonitor;
use crate::isa::arm::{
    Armv7Cpu, Decoder, ExceptionType, ExecResult, ExecutionState, Executor, Mnemonic,
};
use crate::machine::arm::arm926::boot::{MACH_TYPE_VERSATILE_PB, load_arm926_board_image};
use crate::machine::arm::arm926::platform::{Instance, PlatformFactory};
use crate::machine::{BootInfo, Machine};
use crate::vm::snapshot::{
    BackendContext, EmulatorState, INTEGRATORCP_CONTEXT, VERSATILEPB_CONTEXT,
};
use crate::vm::timing::TimingContext;
use crate::vm::vcpu::{Aarch32Registers, Aarch32SystemRegisters, CpuState, VCpu, VcpuExit};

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
// Versatile/PB Machine Definition
// =============================================================================

pub struct VersatilePbMachine;

impl Default for VersatilePbMachine {
    fn default() -> Self {
        Self::new()
    }
}

impl VersatilePbMachine {
    pub const fn new() -> Self {
        Self
    }
}

impl Machine for VersatilePbMachine {
    fn name(&self) -> &'static str {
        "versatilepb"
    }

    fn setup_devices(&self, _io_bus: &mut IoBus, _mmio_bus: &mut MmioBus) -> Result<()> {
        Ok(())
    }

    fn serial_mmio_base(&self) -> Option<u64> {
        Some(VERSATILEPB_UART0_BASE)
    }

    fn serial_irq(&self) -> Option<u32> {
        Some(VERSATILEPB_UART0_IRQ)
    }

    fn ram_base(&self) -> u64 {
        0
    }

    fn load_kernel(&self, mem: &GuestMemoryMmap, config: &VmConfig) -> Result<BootInfo> {
        Ok(BootInfo::Arm(load_arm926_board_image(
            Arm32BoardKind::VersatilePb,
            mem,
            config,
        )?))
    }

    #[cfg(all(feature = "kvm", target_os = "linux", target_arch = "x86_64"))]
    fn init_vm(&self, _vm: &crate::backend::kvm::KvmVm, _boot: &BootInfo) -> Result<()> {
        Err(Error::InvalidConfig(
            "KVM is not supported for ARMv5TEJ Versatile/PB".into(),
        ))
    }

    fn initial_cpu_state(&self, mem: &GuestMemoryMmap, boot: &BootInfo) -> Result<CpuState> {
        arm926_initial_cpu_state(mem, boot, MACH_TYPE_VERSATILE_PB)
    }
}

pub(crate) fn arm926_initial_cpu_state(
    mem: &GuestMemoryMmap,
    boot: &BootInfo,
    mach_type: u32,
) -> Result<CpuState> {
    let BootInfo::Arm(info) = boot else {
        return Err(Error::InvalidConfig("expected ARM boot info".into()));
    };
    let mut regs = Aarch32Registers::default();
    regs.pc = info.entry_point as u32;
    let mem_end = mem
        .last_addr()
        .raw_value()
        .saturating_add(1)
        .min(0x1000_0000);
    regs.sp = info.initial_sp.unwrap_or(mem_end.saturating_sub(16) & !7) as u32;
    regs.r[0] = 0;
    regs.r[1] = mach_type;
    regs.r[2] = info.dtb_addr.unwrap_or(0) as u32;
    // Supervisor mode, IRQ + FIQ masked, ARM state.
    regs.cpsr = 0x0000_00D3;

    let mut sregs = Aarch32SystemRegisters::default();
    // ARM926EJ-S reset SCTLR (`0x0005_0078`).
    sregs.sctlr = 0x0005_0078;
    Ok(CpuState::aarch32(regs, sregs))
}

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
}

struct Arm926BoardBridge {
    trace_pc: std::cell::Cell<Option<u32>>,
    mem: Arc<GuestMemoryMmap>,
    inner: RefCell<BoardBridgeState>,
    platform: Option<Instance>,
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
        let walk = |pa: u32| -> Option<u32> {
            let gpa = self.ram_address(pa);
            let mut b = [0u8; 4];
            self.mem.read_slice(&mut b, GuestAddress(gpa)).ok()?;
            Some(u32::from_le_bytes(b))
        };
        match mmu_v5::translate_v5(&mmu_cfg, va, privileged, access, walk) {
            Ok(V5Translation { mva, pa }) => Ok((mva, pa)),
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
                    return platform
                        .bus
                        .write_strict(addr, data)
                        .map_err(|_| self.external_abort(va, mva, V5Access::Write));
                }
                if addr + data.len() as u64 > end + 1 {
                    return Err(self.external_abort(va, mva, V5Access::Write));
                }
                return crate::vm::memory::reservations::write(&self.mem, addr, data)
                    .map_err(|_| self.external_abort(va, mva, V5Access::Write));
            }
            if let BoardPeripherals::IntegratorCp(ref mut icp) = st.devices
                && (0x2400_0000..0x2404_0000).contains(&pa)
            {
                let off = (pa - 0x2400_0000) as usize;
                icp.boot_rom_write(off, data);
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
                BoardPeripherals::IntegratorCp(icp) => icp.mmio_write(aligned_pa, val),
                BoardPeripherals::Platform { .. } => false,
            };
            if handled {
                return Ok(());
            }
        }

        crate::vm::memory::reservations::write(&self.mem, self.ram_address(pa), data)
            .map_err(|_| self.external_abort(va, mva, V5Access::Write))
    }
}

impl ArmMemory for Arm926BoardBridge {
    fn write_jazelle_words(
        &mut self,
        words: &[(u32, u32)],
    ) -> std::result::Result<(), (u32, MemoryError)> {
        use crate::vm::memory::reservations;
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
            bridge: Arm926BoardBridge {
                trace_pc: std::cell::Cell::new(None),
                platform: None,
                mem,
                inner: RefCell::new(BoardBridgeState {
                    v5_mmu: V5MmuConfig::default(),
                    use_v5_mmu: true,
                    privileged: true,
                    big_endian_data: false,
                    last_v5_fault: None,
                    tcm: TcmState::default(),
                    devices,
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
        let mut st = self.bridge.inner.borrow_mut();
        if let BoardPeripherals::IntegratorCp(ref mut icp) = st.devices {
            icp.boot_rom.clear();
            icp.boot_rom.resize(BOOT_ROM_SIZE, 0);
            let n = rom.len().min(BOOT_ROM_SIZE);
            icp.boot_rom[..n].copy_from_slice(&rom[..n]);
            if start_unremapped {
                icp.cm.ctrl &= !crate::devices::integrator::CM_CTRL_REMAP;
            }
        }
    }

    fn context_kind(&self) -> u32 {
        if self.bridge.platform.is_some() {
            return crate::vm::snapshot::ARM926_PLATFORM_CONTEXT;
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
        st.v5_mmu = V5MmuConfig {
            enabled: self.cpu.cp15.sctlr.m(),
            sctlr_s: self.cpu.cp15.sctlr.s(),
            sctlr_r: self.cpu.cp15.sctlr.r(),
            ttbr0: self.cpu.cp15.ttbr0 as u32,
            dacr: self.cpu.cp15.dacr,
            fcseidr: self.cpu.cp15.fcseidr,
        };
        st.privileged = self.cpu.is_privileged();
        st.big_endian_data = self.cpu.cpsr.e || self.cpu.cp15.sctlr.b();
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

    pub fn step_one(&mut self) -> Result<Option<VcpuExit>> {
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
        // 1. Advance board timers/clocks and evaluate pending FIQ / IRQ lines:
        let (mut fiq_line, mut irq_line, shutdown) =
            if let (Some(platform), Some(clock)) = (&mut self.bridge.platform, &self.clock) {
                let lines = platform
                    .devices
                    .tick(clock.elapsed_nanos(), &mut self.cpu.dcc)?;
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
            return Ok(Some(VcpuExit::Shutdown));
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
                    return Ok(None);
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
                    return Ok(None);
                }
            }
        }

        if fiq_line && !self.cpu.cpsr.f {
            self.deliver_exception(ExceptionType::Fiq);
            return Ok(None);
        }
        if irq_line && !self.cpu.cpsr.i {
            self.deliver_exception(ExceptionType::Irq);
            return Ok(None);
        }

        self.sync_bridge_from_cpu();
        let pc = self.cpu.regs[15];
        if self.bridge.trace_pc.get().is_some() {
            self.bridge.trace_pc.set(Some(pc));
        }
        let profile = self.cpu.core_profile();
        let has_tcm = profile.has_tcm();

        // 2. Hardware Jazelle DBX (`CPSR.J == 1`) execution path:
        if self.cpu.cpsr.j {
            if !profile.has_jazelle_dbx() || self.cpu.cpsr.t {
                self.deliver_exception(ExceptionType::UndefinedInstruction);
                return Ok(None);
            }
            if has_tcm {
                std::mem::swap(&mut self.cpu.tcm, &mut self.bridge.inner.borrow_mut().tcm);
            }
            let vbar = self.cpu.cp15.sctlr.vector_base();
            let outcome = {
                let mut exec = Executor::with_vbar(&mut self.cpu, &mut self.bridge, vbar);
                exec.exclusive_monitor = self.excl.clone();
                let res = exec.step_jazelle();
                self.excl = exec.exclusive_monitor.clone();
                res
            };
            if has_tcm {
                std::mem::swap(&mut self.cpu.tcm, &mut self.bridge.inner.borrow_mut().tcm);
            }
            match outcome {
                JazelleStepResult::Continue(next_pc) | JazelleStepResult::TrapToArm(next_pc) => {
                    self.cpu.regs[15] = next_pc;
                    self.insn_count = self.insn_count.wrapping_add(1);
                    return Ok(None);
                }
                JazelleStepResult::PrefetchFault { addr, .. } => {
                    self.latch_and_deliver_abort(addr, true);
                    return Ok(None);
                }
                JazelleStepResult::DataFault { addr, .. } => {
                    self.latch_and_deliver_abort(addr, false);
                    return Ok(None);
                }
            }
        }

        // 3. ARM / Thumb-1 instruction fetch:
        let is_thumb = self.cpu.cpsr.t;
        if has_tcm {
            std::mem::swap(&mut self.cpu.tcm, &mut self.bridge.inner.borrow_mut().tcm);
        }
        let mut bytes = [0u8; 4];
        let mut len = 4u32;
        let fetch_ok = if is_thumb {
            len = 2;
            self.bridge
                .read_bytes(pc, &mut bytes[..2], V5Access::Execute)
        } else {
            self.bridge.read_bytes(pc, &mut bytes, V5Access::Execute)
        };
        if fetch_ok.is_err() {
            if has_tcm {
                std::mem::swap(&mut self.cpu.tcm, &mut self.bridge.inner.borrow_mut().tcm);
            }
            self.latch_and_deliver_abort(pc, true);
            return Ok(None);
        }

        self.decoder.set_state(if is_thumb {
            ExecutionState::Thumb
        } else {
            ExecutionState::Aarch32
        });
        let decoded = match self
            .decoder
            .decode_for_isa(&bytes[..len as usize], profile.isa)
        {
            Ok(d) => d,
            Err(_) => {
                if has_tcm {
                    std::mem::swap(&mut self.cpu.tcm, &mut self.bridge.inner.borrow_mut().tcm);
                }
                self.deliver_exception(ExceptionType::UndefinedInstruction);
                return Ok(None);
            }
        };

        let coproc_reg_xfer = matches!(
            decoded.mnemonic,
            Mnemonic::MCR | Mnemonic::MRC | Mnemonic::MCR2 | Mnemonic::MRC2
        );
        if has_tcm && coproc_reg_xfer {
            std::mem::swap(&mut self.cpu.tcm, &mut self.bridge.inner.borrow_mut().tcm);
        }

        let vbar = self.cpu.cp15.sctlr.vector_base();
        let snapshot = (self.cpu.regs, self.cpu.cpsr.clone());
        let result = {
            let mut exec = Executor::with_vbar(&mut self.cpu, &mut self.bridge, vbar);
            exec.exclusive_monitor = self.excl.clone();
            let res = exec.execute_for_vcpu(&decoded);
            self.excl = exec.exclusive_monitor.clone();
            res
        };
        if has_tcm && !coproc_reg_xfer {
            std::mem::swap(&mut self.cpu.tcm, &mut self.bridge.inner.borrow_mut().tcm);
        }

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
                self.cpu.regs[15] = pc;
                let fault_va = match err {
                    MemoryError::Unaligned(a)
                    | MemoryError::OutOfBounds(a)
                    | MemoryError::PermissionDenied(a)
                    | MemoryError::BusError(a) => a,
                };
                self.latch_and_deliver_abort(fault_va, false);
                return Ok(None);
            }
            ExecResult::FpAccessTrap { .. } => {
                (self.cpu.regs, self.cpu.cpsr) = snapshot;
                self.deliver_exception(ExceptionType::UndefinedInstruction);
                return Ok(None);
            }
        }

        self.insn_count = self.insn_count.wrapping_add(1);
        if self.bridge.inner.borrow().devices.shutdown_requested() {
            return Ok(Some(VcpuExit::Shutdown));
        }
        Ok(None)
    }
}

mod checkpoint;

impl VCpu for Arm926BoardVcpu {
    fn arm926_input(&mut self, event: crate::host::board::Command) -> Result<()> {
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
        crate::backend::emulator::aarch32::validate_platform_checkpoint_state(&self.cpu, state)?;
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
        if crate::codec::serialize(&public_state(&payload.cpu))
            .map_err(|e| Error::Emulator(e.to_string()))?
            != crate::codec::serialize(state).map_err(|e| Error::Emulator(e.to_string()))?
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
        _resources: &crate::vm::snapshot::PreparedResources,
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

    fn clock_idle(&self) -> Result<crate::vm::vcpu::ClockIdle> {
        use crate::vm::vcpu::ClockIdle;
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
