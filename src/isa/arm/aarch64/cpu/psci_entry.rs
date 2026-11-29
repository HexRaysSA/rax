//! CPU entry and retention for the software PSCI conduit.
use super::{AArch64Cpu, Aarch64SystemRegisters};
use crate::isa::arm::cpu_trait::{ArmCpu, ArmError};

const SCTLR_EE: u64 = 1 << 25;

fn set_psci_controls(scr: &mut u64, hcr: &mut u64, pstate: u64) {
    *scr |= 1 | (1 << 8);
    if pstate & 16 != 0 {
        *hcr &= !(1 << 31);
        if pstate & 31 == 0x1a {
            *scr &= !(1 << 10);
        }
    }
}

impl AArch64Cpu {
    pub(crate) fn psci_a64_big_endian(&self) -> bool {
        self.aarch32.is_none() && self.sysregs.bank(self.current_el).sctlr & SCTLR_EE != 0
    }

    pub(crate) fn poll_psci_powerdown_wakeup(&mut self) -> Result<bool, ArmError> {
        self.tick_system(0)?;
        if self.pending_interrupts(false)?.any() {
            return Ok(true);
        }
        self.fast_forward_timers()?;
        Ok(false)
    }

    pub(crate) fn resume_psci_powerdown(
        &mut self,
        pc: u64,
        context: u64,
        pstate: u64,
        big_endian: bool,
    ) -> Result<(), ArmError> {
        let breakpoints = std::mem::take(&mut self.breakpoints);
        let watchpoints = std::mem::take(&mut self.watchpoints);
        let counter = self.sysregs.cntpct_el0;
        let instructions = self.insn_count;
        let entry = self.enter_psci(pc, context, pstate);
        self.breakpoints = breakpoints;
        self.watchpoints = watchpoints;
        entry?;
        // CPU-local reset retains the system counter and host observations.
        self.sysregs.cntpct_el0 = counter;
        self.insn_count = instructions;
        if self.aarch32.is_none() {
            let bank = self.sysregs.bank_mut(self.current_el);
            bank.sctlr = (bank.sctlr & !SCTLR_EE) | if big_endian { SCTLR_EE } else { 0 };
        }
        Ok(())
    }

    pub(crate) fn enter_psci_standby(&mut self) {
        // Firmware's standby wait is independent of guest instruction traps.
        // The architectural WFI path already handles pending interrupts and
        // timer wakeup, and its wait latch is included in the private record.
        self.wfi = true;
    }

    pub(crate) fn configure_nonsecure_reset(&mut self) {
        self.nonsecure_reset = true;
        self.sysregs.scr_el3 |= 1 | (1 << 8);
    }

    pub(crate) fn validate_psci_pstate(
        pstate: u64,
        system: &Aarch64SystemRegisters,
    ) -> Result<(), ArmError> {
        if pstate & 16 == 0 {
            return Self::validate_pstate_bits(pstate);
        }
        let mut controls = system.clone();
        if let Some(execution) = controls.execution.as_mut() {
            set_psci_controls(
                &mut execution.sysregs.scr_el3,
                &mut execution.sysregs.hcr_el2,
                pstate,
            );
        }
        Self::validate_saved_state(pstate, &controls)
    }

    pub(crate) fn enter_psci(
        &mut self,
        pc: u64,
        context: u64,
        pstate: u64,
    ) -> Result<(), ArmError> {
        Self::validate_psci_pstate(pstate, &self.export_sregs())?;
        self.reset();
        set_psci_controls(&mut self.sysregs.scr_el3, &mut self.sysregs.hcr_el2, pstate);
        self.set_pstate_bits(pstate)?;
        self.set_pc(pc);
        self.set_gpr(0, context);
        Ok(())
    }
}
