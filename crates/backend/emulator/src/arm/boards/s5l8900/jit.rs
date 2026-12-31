//! The board as native A32 and T32 regions need it.
//!
//! Regions run between two events of the system timer and of the display.
//! The interrupt inputs change only there and in steps of the board, except
//! for console input, which a run observes when it starts. The diagnostics
//! report single instructions, so they keep the CPU in the interpreter.

use rax_contracts::{RetirementRun, RetirementStop, StopRanges, VcpuExit};
use rax_core::Result;
use rax_isa_arm::aarch32::jit::system::{self, NoTransfer, Outcome};
use rax_isa_arm::aarch32::jit::{PAGE_SIZE, SingleAccess};
use rax_model_arm::decoder::DecodedInsn;

use super::super::native::{self, MemoryMap, NativeBoard, PageUse, PhysicalPage, Quiet};
use super::*;

/// The addresses that [`S5L8900Vcpu::track_wmr_init`] watches.
const WMR_INIT_PCS: [u32; 5] = [
    0xC046_3AC8,
    0xC046_3FB0,
    0xC046_3FB8,
    0xC046_3FC0,
    0xC046_3FC4,
];

/// The lowest address of the kernel. The first instruction there changes how
/// the interrupt controllers arbitrate.
const KERNEL_BASE: u32 = 0xC000_0000;

/// Every step with this many instructions behind it looks for a root device.
const ROOT_DEVICE_POLL: u64 = 0x1_0000;

/// Console input from the environment waits for this many instructions.
const INPUT_DELAY: u64 = 50_000_000;

impl S5lBridge {
    /// The physical page behind the page at `page` if it is plain RAM or, for
    /// loads, the array of the NOR flash. The query leaves no trace.
    fn probe_memory_page(&self, page: u32, usage: PageUse) -> Option<PhysicalPage> {
        const LAST_BYTE: u32 = PAGE_SIZE as u32 - 1;
        let access = usage.of_v6();
        let inner = self.inner.borrow();
        let is_privileged = inner.privileged && !usage.is_as_user();
        let walk = |address| read_descriptor(&self.mem, u64::from(address));
        let translation =
            mmu_v6::translate_v6(&inner.mmu, page, is_privileged, access, walk).ok()?;
        let physical = translation.pa;
        // Stores to the NOR window are commands, after some of which loads
        // return identification data.
        let is_nor = (NOR_BASE..NOR_BASE + NOR_SIZE).contains(&physical);
        let has_effect = is_nor && (access == V6Access::Write || !inner.nor.reads_array());
        let is_plain = is_memory(physical) && is_memory(physical | LAST_BYTE) && !has_effect;
        is_plain.then(|| translation.into())
    }
}

impl S5L8900Vcpu {
    /// Retires up to `budget` instructions, natively if the owner allows it.
    pub(super) fn run_budget(
        &mut self,
        budget: u64,
        stops: Option<&Arc<StopRanges>>,
    ) -> Result<RetirementRun> {
        if budget <= 1 || !self.native.is_active() {
            return native::run(self, budget, stops);
        }
        self.finish_publication()?;
        if self.shutdown {
            return Ok(RetirementRun {
                retired: 0,
                stop: RetirementStop::Exit(VcpuExit::Shutdown),
            });
        }
        let run = native::run(self, budget, stops)?;
        self.heartbeat();
        Ok(run)
    }

    /// Whether a diagnostic looks at each instruction.
    fn is_observed(&self) -> bool {
        let trace_budgets = [
            self.storage_call_trace_remaining,
            self.fdisk_trace_remaining,
            self.nandftl_trace_remaining,
            self.wmr_trace_remaining,
            self.partition_trace_remaining,
            self.kernel_trace_remaining,
            self.root_trace_remaining,
            self.root_boot_trace_remaining,
            self.apple_arm_function_trace_remaining,
            self.iokit_lifetime_trace_remaining,
            self.ioreg_free_trace_remaining,
            self.sdio_power_trace_remaining,
            self.iokit_message_trace_remaining,
            self.pmqueue_trace_remaining,
            self.admfmc_trace_remaining,
            self.fiq_trace_budget,
            self.adm_irq_trace_budget,
            self.i2c_irq_trace_budget,
        ];
        let is_object_watched =
            self.iokit_watch_object.is_some() && self.iokit_watch_trace_remaining != 0;
        let is_sampled = self.pc_sample_interval != 0 && self.pc_sample_remaining != 0;
        let has_trace = self.trace_all
            || self.printf_trace
            || self.vfl_scan_trace
            || self.derail_trace
            || self.fsboot_trace
            || self.irq_trace
            || self.idle_trace;
        has_trace
            || is_object_watched
            || is_sampled
            || !self.trace_pcs.is_empty()
            || trace_budgets.iter().any(|&budget| budget != 0)
            || watch_range().is_some()
            || vwatch_range().is_some()
    }

    /// The number of instructions before the system timer changes.
    fn instructions_before_timer(&self) -> u64 {
        if !self.timer_irq {
            return u64::MAX;
        }
        let inner = self.bridge.inner.borrow();
        let Some((micros, instructions)) = inner.timer.next_tick(self.timer_irq_ready) else {
            return u64::MAX;
        };
        // The step after `n` instructions compares the time that includes
        // itself, `(timer_irq_clock + n + 1) / det_timer * timer_mul`, and
        // the instruction count without itself.
        let units = micros.div_ceil(self.timer_mul);
        let clock = units
            .checked_mul(self.timer_mul)
            .and_then(|_| units.checked_mul(self.det_timer));
        let by_clock = match clock {
            Some(clock) if inner.timer.micros() < micros => {
                clock.saturating_sub(self.timer_irq_clock).saturating_sub(1)
            }
            // The time has come, or the counter wraps before it does.
            _ => 0,
        };
        by_clock.max(instructions.saturating_sub(self.insn_count))
    }

    /// The number of instructions before the display raises an interrupt or
    /// has to look for the condition that starts its refresh.
    fn instructions_before_display(&self) -> u64 {
        if !self.lcd_irq {
            return u64::MAX;
        }
        if self.lcd_irq_armed {
            if self.lcd_irq_budget == 0 {
                return u64::MAX;
            }
            return self.bridge.inner.borrow().lcd.ticks_before_refresh();
        }
        if self.lcd_irq_arm_after_rootdev {
            self.insn_count.wrapping_neg() % ROOT_DEVICE_POLL
        } else {
            u64::MAX
        }
    }

    /// The number of instructions before the console receives the input that
    /// the environment supplies.
    fn instructions_before_input(&self) -> u64 {
        if self.input_seeded {
            u64::MAX
        } else {
            (INPUT_DELAY + 1).saturating_sub(self.insn_count)
        }
    }
}

impl NativeBoard for S5L8900Vcpu {
    fn native(&mut self) -> &mut NativeExecution {
        &mut self.native
    }

    fn cpu(&mut self) -> &mut Armv7Cpu {
        &mut self.cpu
    }

    fn step_board(&mut self) -> Result<Option<VcpuExit>> {
        self.step_platform()
    }

    // The diagnostics that report the instruction words keep the CPU out of
    // native code, so these steps leave them out.
    fn step_board_decoded(&mut self, insn: &DecodedInsn) -> Result<Option<VcpuExit>> {
        let outcome = match self.begin_step() {
            Ok(interrupt) => self.execute(insn, interrupt),
            Err(outcome) => outcome,
        };
        self.settle(outcome)
    }

    fn step_board_access(
        &mut self,
        insn: &DecodedInsn,
        access: SingleAccess,
        result: &mut Option<u32>,
    ) -> Result<Option<VcpuExit>> {
        if let Err(outcome) = self.begin_step() {
            return self.settle(outcome);
        }
        match access.run(&mut self.bridge) {
            Ok(value) => {
                *result = Some(value);
                system::pass(&mut self.cpu, insn);
                self.insn_count = self.insn_count.wrapping_add(1);
                self.serve_requests();
            }
            Err(error) => self.data_abort(error, insn),
        }
        self.settle(StepOutcome::Progress)
    }

    fn step_board_transfer(&mut self, insn: &DecodedInsn) -> Result<Option<VcpuExit>> {
        if let Err(outcome) = self.begin_step() {
            return self.settle(outcome);
        }
        let result = system::transfer(&mut self.cpu, &mut self.bridge, &mut self.excl, insn);
        self.insn_count = self.insn_count.wrapping_add(u64::from(result.is_ok()));
        // Stores before the one that failed can have asked for something.
        self.serve_requests();
        match result {
            Ok(()) => {}
            Err(NoTransfer::Fault(error)) => self.data_abort(error, insn),
            Err(NoTransfer::Undefined) => {
                self.take_exception(ExceptionType::UndefinedInstruction);
            }
        }
        self.settle(StepOutcome::Progress)
    }

    fn step_board_undefined(&mut self, insn: &DecodedInsn) -> Result<Option<VcpuExit>> {
        if let Err(outcome) = self.begin_step() {
            return self.settle(outcome);
        }
        self.cpu.instruction_size = insn.size;
        let (pc, size) = (self.cpu.regs[15], u32::from(insn.size));
        self.log_undefined_instruction("execute", pc, insn.raw, size, Some(insn.mnemonic));
        self.take_exception(ExceptionType::UndefinedInstruction);
        self.settle(StepOutcome::Progress)
    }

    fn execute_system(&mut self, insn: &DecodedInsn) -> Outcome {
        self.sync_mmu();
        system::execute(&mut self.cpu, &mut self.bridge, &mut self.excl, insn)
    }

    fn retire(&mut self, instructions: u32) {
        let instructions = u64::from(instructions);
        self.tick_lcd_refresh(instructions);
        self.timer_irq_clock = self.timer_irq_clock.saturating_add(instructions);
        let micros = self.timer_ticks();
        self.bridge.inner.borrow_mut().timer.set_micros(micros);
        self.insn_count = self.insn_count.wrapping_add(instructions);
    }

    fn quiet(&mut self) -> Quiet {
        // A timer on the host's clock can expire at each instruction.
        if self.cpu.is_halted || self.det_timer == 0 || self.is_observed() {
            return Quiet::NONE;
        }
        let (is_irq_pending, is_fiq_pending) = self.sync_irqs();
        let instructions = self
            .instructions_before_timer()
            .min(self.instructions_before_display())
            .min(self.instructions_before_input());
        Quiet::new(instructions, is_irq_pending, is_fiq_pending, &self.cpu)
    }

    fn physical_page(&mut self, page: u32, access: PageUse) -> Option<PhysicalPage> {
        self.sync_mmu();
        self.bridge.probe_memory_page(page, access)
    }

    fn memory_map(&self) -> MemoryMap {
        MemoryMap {
            decoder: u32::from(self.bridge.inner.borrow().nor.reads_array()),
            ..MemoryMap::default()
        }
    }

    fn reads_code(&mut self, _page: u32, _code: PhysicalPage) -> bool {
        // See `physical_page`.
        true
    }

    fn exclusive_address(&self) -> Option<u32> {
        self.excl.address
    }

    fn open_exclusive(&mut self, address: u32, size: u8) {
        self.sync_mmu();
        if let Some(Ok(_)) = self.bridge.load_exclusive(address, size) {
            self.excl.mark_exclusive(address, size);
        }
    }

    fn close_exclusive(&mut self) {
        self.excl.clear();
        self.bridge.clear_exclusive();
    }

    fn big_endian_data(&self) -> bool {
        self.cpu.has_big_endian_data()
    }

    fn is_hooked(&self, address: u32) -> bool {
        let is_first_in_kernel = address >= KERNEL_BASE
            && !(self.kernel_entry_logged && self.bridge.inner.borrow().kernel_started);
        let is_patched = matches!(
            address,
            KERNEL_BSD_INIT_AFTER_VFS_MOUNTROOT
                | IBOOT_SECURITY_STATE_CHECK
                | IBOOT_VFL_MASK_TEST
                | KERNEL_USB_WRANGLER_PHY_REGISTERED_NOTIFIER
                | KERNEL_IO_SERVICE_CHECK_RESOURCES
                | KERNEL_SLEH_ABORT
                | KERNEL_IOPANIC
                | KERNEL_PANIC
        );
        is_first_in_kernel || is_patched || WMR_INIT_PCS.contains(&address)
    }
}
