//! The board as native A32 and T32 regions need it.
//!
//! Regions run between two events of the PWM timers. The interrupt inputs
//! change only there and in instructions that the interpreter runs, except
//! for console input, which a run observes when it starts.

use rax_contracts::{RetirementRun, RetirementStop, VcpuExit};
use rax_core::Result;
use rax_isa_arm::aarch32::cpu::{ArmMemory, Armv7Cpu};
use rax_isa_arm::aarch32::memory::mmu_v6::V6Access;
use rax_model_arm::decoder::DecodedInsn;

use super::super::native::{self, NativeBoard, NativeExecution, PageUse, Quiet};
use super::{Armv6Vcpu, S3C_RAM_BASE, S3C_RAM_SIZE, S3cBridge};

impl S3cBridge {
    /// The physical address of a RAM byte, without a trace of the query.
    fn probe_ram(&self, va: u32, access: V6Access) -> Option<u32> {
        let mut inner = self.inner.borrow_mut();
        let last_fault = inner.last_fault;
        let translated = Self::translate(&self.mem, &mut inner, va, access);
        inner.last_fault = last_fault;
        translated
            .ok()
            .filter(|pa| (S3C_RAM_BASE..S3C_RAM_BASE + S3C_RAM_SIZE).contains(pa))
    }
}

impl Armv6Vcpu {
    /// Retires up to `budget` instructions, natively if the owner allows it.
    pub(super) fn run_budget(&mut self, budget: u64) -> Result<RetirementRun> {
        if budget <= 1 || !self.native.is_active() {
            return native::run(self, budget);
        }
        self.finish_publication()?;
        if self.shutdown || self.bridge.inner.borrow().poweroff {
            self.shutdown = true;
            return Ok(RetirementRun {
                retired: 0,
                stop: RetirementStop::Exit(VcpuExit::Shutdown),
            });
        }
        let run = native::run(self, budget)?;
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

    fn physical_page(&mut self, page: u32, access: PageUse) -> Option<u64> {
        self.sync_mmu();
        let access = match access {
            // Instruction fetches take the read permission.
            PageUse::Fetch | PageUse::Read => V6Access::Read,
            PageUse::Write => V6Access::Write,
        };
        self.bridge.probe_ram(page, access).map(u64::from)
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
