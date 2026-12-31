//! The ARM926 boards as native A32 and T32 regions need them.
//!
//! Regions run between two events of the board's timers, or up to the next
//! deadline of an external platform on a retirement clock. They access RAM
//! and the TCMs, and load from the boot ROM. An access to a device or a store
//! to the boot ROM is a step of the board.

use std::sync::Arc;

use rax_contracts::{RetirementRun, StopRanges, VcpuExit};
use rax_core::Result;
use rax_core::timing::{ClockMode, TimingContext};
use rax_isa_arm::aarch32::cpu::Armv7Cpu;
use rax_isa_arm::aarch32::execute::instructions::ExceptionType;
use rax_isa_arm::aarch32::jit::physical::{Backing, PrivatePage};
use rax_isa_arm::aarch32::jit::system::{self, NoTransfer, Outcome};
use rax_isa_arm::aarch32::jit::{SingleAccess, TranslationScope};
use rax_isa_arm::aarch32::memory::mmu_v5::{self, V5Access, V5MmuConfig, V5Translation};
use rax_isa_arm::aarch32::system::dcc::Dcc;
use rax_model_arm::decoder::{DecodedInsn, Mnemonic};

use super::super::native::{
    self, MemoryMap, NativeBoard, NativeExecution, PageUse, PhysicalPage, Quiet,
};
use super::super::read_descriptor;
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
    /// The translation of `address`, without a trace of the query.
    fn probe(&self, address: u32, usage: PageUse) -> Option<V5Translation> {
        let access = match usage {
            PageUse::Fetch => V5Access::Execute,
            PageUse::Data(usage) if usage.is_store => V5Access::Write,
            PageUse::Data(_) => V5Access::Read,
        };
        let state = self.inner.borrow();
        let is_privileged = state.privileged && !usage.is_as_user();
        // Without the MMU of this core, addresses are physical.
        let config = if state.use_v5_mmu {
            state.v5_mmu
        } else {
            V5MmuConfig::default()
        };
        let walk = |physical| read_descriptor(&self.mem, self.ram_address(physical));
        mmu_v5::translate_v5(&config, address, is_privileged, access, walk).ok()
    }

    /// The page of RAM or ROM at `physical`, if it is not covered by devices.
    pub(super) fn memory_page(&self, physical: u32) -> Option<Backing> {
        const ROM_WINDOW: std::ops::Range<u32> = 0x2400_0000..0x2404_0000;

        if self.platform.is_some() {
            return Some(Backing::Ram(u64::from(physical)));
        }
        if (0x1000_0000..0x2000_0000).contains(&physical) {
            return None;
        }
        if let BoardPeripherals::IntegratorCp(devices) = &self.inner.borrow().devices {
            let is_rom_alias = !devices.cm.remap_enabled() && (physical as usize) < BOOT_ROM_SIZE;
            if is_rom_alias || ROM_WINDOW.contains(&physical) {
                let offset = physical as usize % BOOT_ROM_SIZE;
                return PrivatePage::of_rom(&devices.boot_rom, offset).map(Backing::Private);
            }
            if (0xc000_0000..0xd000_0000).contains(&physical) {
                return None;
            }
        }
        Some(Backing::Ram(self.ram_address(physical)))
    }
}

impl Arm926BoardVcpu {
    /// Retires up to `budget` instructions, natively if the owner allows it.
    pub(super) fn run_budget(
        &mut self,
        budget: u64,
        stops: Option<&Arc<StopRanges>>,
    ) -> Result<RetirementRun> {
        // The platform can have received input since the last run.
        self.bridge.platform_lines.set(None);
        native::run(self, budget, stops)
    }

    /// Forgets the lines of the platform if an instruction has transferred a
    /// word through the debug channel, whose latches were `before`. The
    /// platform can answer it. The status of the channel has no effect.
    pub(super) fn note_transfer(&mut self, before: Dcc) {
        if self.cpu.dcc != before {
            self.bridge.platform_lines.set(None);
        }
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

    fn step_board_access(
        &mut self,
        insn: &DecodedInsn,
        access: SingleAccess,
        result: &mut Option<u32>,
    ) -> Result<Option<VcpuExit>> {
        if let StepStart::Finished(exit) = self.begin_step()? {
            return Ok(exit);
        }
        self.swap_tcm();
        let outcome = access.run(&mut self.bridge);
        self.swap_tcm();
        match outcome {
            Ok(value) => {
                *result = Some(value);
                system::pass(&mut self.cpu, insn);
                Ok(self.count_instruction())
            }
            Err(error) => {
                self.data_abort(error);
                Ok(None)
            }
        }
    }

    fn step_board_transfer(&mut self, insn: &DecodedInsn) -> Result<Option<VcpuExit>> {
        if let StepStart::Finished(exit) = self.begin_step()? {
            return Ok(exit);
        }
        let registers = self.cpu.regs;
        self.swap_tcm();
        let outcome = system::transfer(&mut self.cpu, &mut self.bridge, &mut self.excl, insn);
        self.swap_tcm();
        match outcome {
            Ok(()) => return Ok(self.count_instruction()),
            Err(NoTransfer::Fault(error)) => {
                // On this board, an LDM that aborts loads no register.
                self.cpu.regs = registers;
                self.data_abort(error);
            }
            Err(NoTransfer::Undefined) => {
                self.deliver_exception(ExceptionType::UndefinedInstruction);
            }
        }
        Ok(None)
    }

    fn step_board_undefined(&mut self, insn: &DecodedInsn) -> Result<Option<VcpuExit>> {
        if let StepStart::Finished(exit) = self.begin_step()? {
            return Ok(exit);
        }
        self.cpu.instruction_size = insn.size;
        self.deliver_exception(ExceptionType::UndefinedInstruction);
        Ok(None)
    }

    fn execute_system(&mut self, insn: &DecodedInsn) -> Outcome {
        self.sync_bridge_from_cpu();
        // The bridge serves the TCMs. Transfers of coprocessor registers are
        // those of the CPU, which has them for that.
        let is_transfer = matches!(insn.mnemonic, Mnemonic::MCR | Mnemonic::MRC);
        if !is_transfer {
            self.swap_tcm();
        }
        let channel = self.cpu.dcc;
        let outcome = system::execute(&mut self.cpu, &mut self.bridge, &mut self.excl, insn);
        self.note_transfer(channel);
        if !is_transfer {
            self.swap_tcm();
        }
        outcome
    }

    fn needs_sample(&self) -> bool {
        self.bridge.platform.is_some() && self.bridge.platform_lines.get().is_none()
    }

    fn sample(&mut self) -> Result<()> {
        self.sample_platform().map(|_| ())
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

    fn physical_page(&mut self, page: u32, access: PageUse) -> Option<PhysicalPage> {
        self.sync_bridge_from_cpu();
        let first = self.bridge.probe(page, access)?;
        let mut is_contiguous = first.pa % PAGE_SIZE as u32 == 0;
        if !first.is_uniform_page {
            for offset in (SUBPAGE_SIZE as u32..PAGE_SIZE as u32).step_by(SUBPAGE_SIZE) {
                let subpage = self.bridge.probe(page.wrapping_add(offset), access)?;
                is_contiguous &= subpage.pa == first.pa.wrapping_add(offset);
            }
        }
        // A TCM covers whole pages, whatever their translation is.
        let is_fetch = access == PageUse::Fetch;
        let backing = match PrivatePage::of_tcm(&mut self.cpu.tcm, first.mva, is_fetch) {
            Some(page) => Backing::Private(page),
            None if is_contiguous => self.bridge.memory_page(first.pa)?,
            None => return None,
        };
        Some(PhysicalPage {
            backing,
            // These cores have no ASID, and a system ends all translations
            // when it changes the address space.
            scope: TranslationScope {
                is_page: first.is_small_page,
                global_domain: None,
            },
        })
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

    fn memory_map(&self) -> MemoryMap {
        let (decoder, rom) = match &self.bridge.inner.borrow().devices {
            BoardPeripherals::IntegratorCp(devices) => (
                u32::from(devices.cm.remap_enabled()),
                devices.boot_rom.as_ptr() as usize,
            ),
            BoardPeripherals::VersatilePb(_) | BoardPeripherals::Platform { .. } => (0, 0),
        };
        let [data, instructions] = self.cpu.tcm.sram_addresses();
        MemoryMap {
            decoder,
            private: [data, instructions, rom],
        }
    }

    fn private_writes(&self) -> u64 {
        let rom_writes = self.bridge.inner.borrow().rom_writes;
        self.cpu.tcm.writes().wrapping_add(rom_writes)
    }
}
