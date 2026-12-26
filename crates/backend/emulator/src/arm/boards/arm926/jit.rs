//! The ARM926 boards as native A32 and T32 regions need them.
//!
//! Regions run between two events of the board's timers, or up to the next
//! deadline of an external platform on a retirement clock. RAM behind a TCM,
//! the boot ROM and the devices belong to the interpreter.

use rax_contracts::{RetirementRun, VcpuExit};
use rax_core::Result;
use rax_core::timing::{ClockMode, TimingContext};
use rax_isa_arm::aarch32::cpu::Armv7Cpu;
use rax_isa_arm::aarch32::memory::mmu_v5::V5Access;
use rax_model_arm::decoder::DecodedInsn;

use super::super::native::{self, NativeBoard, NativeExecution, PageUse, Quiet};
use super::platform::{Instance, Lines};
use super::{Arm926BoardBridge, Arm926BoardVcpu, BOOT_ROM_SIZE, BoardPeripherals, StepStart};

/// The smallest unit with its own translation and permissions: a tiny page
/// or a subpage of a small page (ARM DDI 0198E, 3.2).
const SUBPAGE_SIZE: usize = 0x400;
const PAGE_SIZE: usize = rax_isa_arm::aarch32::jit::PAGE_SIZE;

impl BoardPeripherals {
    /// The lines of the built-in devices in their current state.
    fn lines(&mut self) -> Lines {
        match self {
            Self::VersatilePb(devices) => devices.sync_irqs(),
            Self::IntegratorCp(devices) => devices.sync_irqs(),
            Self::Platform { .. } => {}
        }
        Lines {
            irq: self.irq_pending(),
            fiq: self.fiq_pending(),
            shutdown: self.shutdown_requested(),
        }
    }

    /// The number of cycles that can pass before a timer changes a line.
    fn cycles_before_expiry(&self) -> u64 {
        match self {
            Self::VersatilePb(devices) => devices
                .timer01
                .cycles_before_expiry()
                .min(devices.timer23.cycles_before_expiry())
                .min(devices.rtc.cycles_before_expiry()),
            Self::IntegratorCp(devices) => devices
                .timers
                .cycles_before_expiry()
                .min(devices.rtc.cycles_before_expiry()),
            Self::Platform { .. } => u64::MAX,
        }
    }
}

/// The number of instructions that can run before the platform's next
/// deadline, if it last sampled the clock at `sampled` ns. A wall clock does
/// not count instructions, so the platform is sampled once in each budget.
fn instructions_before_deadline(platform: &Instance, clock: &TimingContext, sampled: u64) -> u64 {
    if clock.mode() == ClockMode::Wall {
        return u64::MAX;
    }
    match platform.devices.deadline_ns() {
        Some(deadline) if deadline > sampled => {
            let quanta = (u128::from(deadline) * 3)
                .saturating_sub(clock.checkpoint_state().elapsed_quanta());
            u64::try_from(quanta).unwrap_or(u64::MAX)
        }
        _ => u64::MAX,
    }
}

impl Arm926BoardBridge {
    /// The guest RAM page behind the physical page at `physical`, if it is
    /// not covered by the boot ROM or by devices.
    fn ram_page(&self, physical: u32) -> Option<u64> {
        if self.platform.is_some() {
            return Some(u64::from(physical));
        }
        let is_device = (0x1000_0000..0x2000_0000).contains(&physical);
        let is_integrator_window = match &self.inner.borrow().devices {
            BoardPeripherals::IntegratorCp(devices) => {
                let is_rom_alias =
                    !devices.cm.remap_enabled() && (physical as usize) < BOOT_ROM_SIZE;
                is_rom_alias
                    || (0x2400_0000..0x2404_0000).contains(&physical)
                    || (0xc000_0000..0xd000_0000).contains(&physical)
            }
            BoardPeripherals::VersatilePb(_) | BoardPeripherals::Platform { .. } => false,
        };
        if is_device || is_integrator_window {
            return None;
        }
        Some(self.ram_address(physical))
    }
}

impl Arm926BoardVcpu {
    /// Retires up to `budget` instructions, natively if the owner allows it.
    pub(super) fn run_budget(&mut self, budget: u64) -> Result<RetirementRun> {
        // The platform can have received input since the last run.
        self.bridge.platform_lines.set(None);
        native::run(self, budget)
    }
}

impl NativeBoard for Arm926BoardVcpu {
    fn native(&mut self) -> &mut NativeExecution {
        &mut self.native
    }

    fn cpu(&mut self) -> &mut Armv7Cpu {
        &mut self.cpu
    }

    fn step_board(&mut self) -> Result<Option<VcpuExit>> {
        self.step_one()
    }

    fn step_board_decoded(&mut self, insn: &DecodedInsn) -> Result<Option<VcpuExit>> {
        match self.begin_step()? {
            StepStart::Execute => self.execute(insn),
            StepStart::Finished(exit) => Ok(exit),
        }
    }

    fn retire(&mut self, instructions: u32) {
        self.bridge.inner.borrow_mut().devices.tick(instructions);
        self.insn_count = self.insn_count.wrapping_add(u64::from(instructions));
    }

    fn quiet(&mut self) -> Quiet {
        if self.cpu.is_halted || self.bridge.trace_pc.get().is_some() {
            return Quiet::NONE;
        }
        self.poll_console();
        let (lines, instructions) = match (&self.bridge.platform, &self.clock) {
            (Some(platform), Some(clock)) => {
                let Some((lines, sampled)) = self.bridge.platform_lines.get() else {
                    return Quiet::NONE;
                };
                let instructions = instructions_before_deadline(platform, clock, sampled);
                (lines, instructions)
            }
            _ => {
                let devices = &mut self.bridge.inner.borrow_mut().devices;
                (devices.lines(), devices.cycles_before_expiry())
            }
        };
        if lines.shutdown {
            return Quiet::NONE;
        }
        Quiet::new(instructions, lines.irq, lines.fiq, &self.cpu)
    }

    fn physical_page(&mut self, page: u32, access: PageUse) -> Option<u64> {
        self.sync_bridge_from_cpu();
        let access = match access {
            PageUse::Fetch => V5Access::Execute,
            PageUse::Read => V5Access::Read,
            PageUse::Write => V5Access::Write,
        };
        let mut first = None;
        for offset in (0..PAGE_SIZE as u32).step_by(SUBPAGE_SIZE) {
            let translated = self.bridge.translate(page.wrapping_add(offset), access);
            let Ok((modified, physical)) = translated else {
                // The query is not an access: it leaves no fault behind.
                self.bridge.inner.borrow_mut().last_v5_fault = None;
                return None;
            };
            let tcm = &self.cpu.tcm;
            let is_tightly_coupled = match access {
                V5Access::Execute => tcm.itcm.offset_of(modified, 1).is_some(),
                V5Access::Read | V5Access::Write => tcm.contains_data(modified, 1),
            };
            let base = *first.get_or_insert(physical);
            if is_tightly_coupled || physical != base.wrapping_add(offset) {
                return None;
            }
        }
        let physical = first.filter(|physical| physical % PAGE_SIZE as u32 == 0)?;
        self.bridge.ram_page(physical)
    }

    fn exclusive_address(&self) -> Option<u32> {
        self.excl.address
    }

    fn open_exclusive(&mut self, address: u32, size: u8) {
        // The only CPU of these boards keeps its monitor to itself.
        self.excl.mark_exclusive(address, size);
    }

    fn close_exclusive(&mut self) {
        self.excl.clear();
    }

    fn big_endian_data(&self) -> bool {
        self.cpu.has_big_endian_data()
    }

    fn memory_map(&self) -> u32 {
        match &self.bridge.inner.borrow().devices {
            BoardPeripherals::IntegratorCp(devices) => u32::from(devices.cm.remap_enabled()),
            BoardPeripherals::VersatilePb(_) | BoardPeripherals::Platform { .. } => 0,
        }
    }
}
