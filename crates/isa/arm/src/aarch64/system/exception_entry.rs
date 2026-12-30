//! Architectural exception entry to a target exception level.

use crate::aarch64::cpu::AArch64Cpu;
use crate::aarch64::system::exceptions::{ExceptionType, SyndromeRegister, vector_offset};
use rax_core::attempt::{Exception, Notice};
use rax_model_arm::aarch64::exception_return::uses_aarch32;
use rax_model_arm::common::cpu::{ArmError, CpuExit};

impl AArch64Cpu {
    /// Direct flat replay with explicit synchronous call routing. No external
    /// interrupt controller or firmware service consumes the calls.
    pub fn step_with_vectors(&mut self) -> Result<CpuExit, ArmError> {
        let (target, syndrome) = match self.step_direct(false)? {
            CpuExit::Svc(imm) => (self.current_el.max(1), SyndromeRegister::svc(imm as u16)),
            CpuExit::Hvc(imm) if matches!(self.current_el, 1 | 2) => {
                (2, SyndromeRegister::hvc(imm))
            }
            CpuExit::Smc(imm) if self.current_el > 0 => (3, SyndromeRegister::smc(imm)),
            other => return Ok(other),
        };
        if self.pauth_controls().implemented_els & (1 << target) == 0 {
            return Err(ArmError::InvalidExceptionLevel(target));
        }

        self.take_exception(target, ExceptionType::Synchronous, syndrome)?;

        Ok(CpuExit::Continue)
    }

    /// Take an exception.
    pub(crate) fn take_exception(
        &mut self,
        target_el: u8,
        exc_type: ExceptionType,
        syndrome: SyndromeRegister,
    ) -> Result<(), ArmError> {
        let is_aarch32 = uses_aarch32(
            self.pauth_controls(),
            self.sysregs.id_aa64pfr0_el1,
            target_el,
        ) == Some(true);
        self.interrupt_attempt();
        if self.attempts.is_listening() {
            let exception = self.describe_exception(target_el, exc_type, syndrome, is_aarch32);
            self.attempts.notice(Notice::Exception(exception));
        }
        if is_aarch32 {
            return self.take_aarch32_exception(target_el, exc_type, syndrome);
        }
        // Build SPSR from current state
        let saved_spsr = self.pstate_bits();
        let from_aarch64 = self.aarch32.is_none();
        self.clear_exclusive_monitor();

        // Save state to target EL. Asynchronous exceptions (IRQ/FIQ) do not
        // report a syndrome; leave ESR untouched for them.
        self.sysregs.bank_mut(target_el).spsr = saved_spsr;
        self.sysregs.bank_mut(target_el).elr = self.pc;
        if !matches!(exc_type, ExceptionType::Irq | ExceptionType::Fiq) {
            self.sysregs.bank_mut(target_el).esr = syndrome.value;
        }

        // Calculate vector offset
        let offset = vector_offset(
            exc_type,
            self.current_el,
            target_el,
            from_aarch64,
            self.sp_sel,
        );

        // Get VBAR
        let vbar = self.sysregs.bank(target_el).vbar;

        // Switch to target EL
        let old_regime = self.pauth_controls().regime_el();
        self.current_el = target_el;
        self.aarch32 = None;
        self.sp_sel = true; // Use SP_ELx
        self.daif = 0xF; // Mask all interrupts
        self.uao = false;

        // Clear single-step
        self.ss = false;

        // Clear IL
        self.il = false;

        // Set BTYPE to 0
        self.btype = 0;

        // Branch to handler. Every exception level has its own cached
        // translations, so none of them become stale here.
        self.pc = vbar.wrapping_add(offset);
        if self.pauth_controls().regime_el() != old_regime {
            self.update_mmu_config();
        }

        Ok(())
    }

    /// An exception that is taken now, for the log.
    fn describe_exception(
        &self,
        target_el: u8,
        exc_type: ExceptionType,
        syndrome: SyndromeRegister,
        is_aarch32: bool,
    ) -> Exception {
        let number = match exc_type {
            ExceptionType::Synchronous => 0,
            ExceptionType::Irq => 1,
            ExceptionType::Fiq => 2,
            ExceptionType::SError => 3,
        };
        let far = self.sysregs.bank(target_el).far;
        // AArch32 EL1 has IFAR and DFAR in the two halves of the register.
        let is_split = is_aarch32 && target_el == 1;
        let address = match syndrome.value >> 26 {
            _ if number != 0 => None,
            0x20 | 0x21 if is_split => Some(far >> 32),
            0x24 | 0x25 if is_split => Some(far & 0xffff_ffff),
            // Aborts, PC alignment and watchpoints.
            0x20..=0x22 | 0x24 | 0x25 | 0x34 | 0x35 => Some(far),
            _ => None,
        };
        Exception {
            is_interrupt: number != 0,
            number,
            detail: syndrome.value,
            address,
            source: self.pc,
        }
    }

    /// Take a synchronous exception with the given syndrome (and FAR, for
    /// aborts).
    pub(crate) fn enter_sync_exception(
        &mut self,
        syndrome: SyndromeRegister,
        far: Option<u64>,
    ) -> Result<(), ArmError> {
        let target = self.pauth_controls().local_exception_target();
        if let Some(addr) = far {
            self.sysregs.bank_mut(target).far = addr;
        }
        self.take_exception(target, ExceptionType::Synchronous, syndrome)
    }
}
