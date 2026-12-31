//! The board as native A32 and T32 regions need it.
//!
//! Regions run between two events of the PWM timers. The interrupt inputs
//! change only there and in steps of the board, except for console input,
//! which a run observes when it starts.

use std::sync::Arc;

use rax_contracts::{RetirementRun, RetirementStop, StopRanges, VcpuExit};
use rax_core::Result;
use rax_isa_arm::aarch32::cpu::{ArmMemory, Armv7Cpu};
use rax_isa_arm::aarch32::execute::instructions::ExceptionType;
use rax_isa_arm::aarch32::jit::SingleAccess;
use rax_isa_arm::aarch32::jit::system::{self, NoTransfer, Outcome};
use rax_isa_arm::aarch32::memory::mmu_v6;
use rax_model_arm::decoder::DecodedInsn;

use super::super::native::{self, NativeBoard, NativeExecution, PageUse, PhysicalPage, Quiet};
use super::super::read_descriptor;
use super::{Armv6Vcpu, S3C_RAM_BASE, S3C_RAM_SIZE, S3cBridge, StepOutcome};

impl S3cBridge {
    /// The RAM page behind the page at `page`, without a trace of the query.
    fn probe_ram(&self, page: u32, usage: PageUse) -> Option<PhysicalPage> {
        let inner = self.inner.borrow();
        let is_privileged = inner.privileged && !usage.is_as_user();
        let walk = |address| read_descriptor(&self.mem, u64::from(address));
        let translation =
            mmu_v6::translate_v6(&inner.mmu, page, is_privileged, usage.of_v6(), walk).ok()?;
        let is_ram = (S3C_RAM_BASE..S3C_RAM_BASE + S3C_RAM_SIZE).contains(&translation.pa);
        is_ram.then(|| translation.into())
    }
}

impl Armv6Vcpu {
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
        if self.shutdown || self.bridge.inner.borrow().poweroff {
            self.shutdown = true;
            return Ok(RetirementRun {
                retired: 0,
                stop: RetirementStop::Exit(VcpuExit::Shutdown),
            });
        }
        let run = native::run(self, budget, stops)?;
        self.heartbeat();
        Ok(run)
    }
}

impl NativeBoard for Armv6Vcpu {
    fn native(&mut self) -> &mut NativeExecution {
        &mut self.native
    }

    fn cpu(&mut self) -> &mut Armv7Cpu {
        &mut self.cpu
    }

    fn step_board(&mut self) -> Result<Option<VcpuExit>> {
        let outcome = self.step();
        self.settle(outcome)
    }

    fn step_board_decoded(&mut self, insn: &DecodedInsn) -> Result<Option<VcpuExit>> {
        let outcome = match self.begin_step() {
            Ok(interrupt) => self.execute_decoded(insn, interrupt),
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
            }
            Err(error) => self.data_abort(error, insn),
        }
        self.settle(StepOutcome::Progress)
    }

    fn step_board_transfer(&mut self, insn: &DecodedInsn) -> Result<Option<VcpuExit>> {
        if let Err(outcome) = self.begin_step() {
            return self.settle(outcome);
        }
        match system::transfer(&mut self.cpu, &mut self.bridge, &mut self.excl, insn) {
            Ok(()) => self.insn_count = self.insn_count.wrapping_add(1),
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
        self.take_exception(ExceptionType::UndefinedInstruction);
        self.settle(StepOutcome::Progress)
    }

    fn execute_system(&mut self, insn: &DecodedInsn) -> Outcome {
        self.sync_mmu();
        system::execute(&mut self.cpu, &mut self.bridge, &mut self.excl, insn)
    }

    fn retire(&mut self, instructions: u32) {
        let instructions = u64::from(instructions);
        self.bridge.inner.borrow_mut().pwm.tick(instructions);
        self.insn_count = self.insn_count.wrapping_add(instructions);
    }

    fn quiet(&mut self) -> Quiet {
        // The diagnostics report single instructions.
        let is_observed =
            !self.trace_pcs.is_empty() || self.bridge.inner.borrow().watch_va.is_some();
        if self.cpu.is_halted || is_observed {
            return Quiet::NONE;
        }
        let is_irq_pending = self.sync_irqs();
        let instructions = self.bridge.inner.borrow().pwm.cycles_before_expiry();
        Quiet::new(instructions, is_irq_pending, false, &self.cpu)
    }

    fn physical_page(&mut self, page: u32, access: PageUse) -> Option<PhysicalPage> {
        self.sync_mmu();
        self.bridge.probe_ram(page, access)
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
}
