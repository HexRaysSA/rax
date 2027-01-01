//! What a process in AArch32 state below an AArch64 kernel can reach of the generic
//! timer and of the debug channel, and the instructions that the kernel can disable.

use crate::aarch32::cpu::{Armv7Cpu, Psr};
use crate::aarch32::execute::instructions::{ExecResult, transfer_trap, trap_condition};
use crate::aarch64::cpu::AArch64Cpu;
use rax_model_arm::aarch64::aarch32_state::system_trap_rt;
use rax_model_arm::aarch64::control::sctlr;
use rax_model_arm::aarch64::exception_return::uses_aarch32;
use rax_model_arm::common::sysreg::Aarch64SysRegEncoding;
use rax_model_arm::decoder::{DecodedInsn, Mnemonic};

/// MDSCR_EL1.TDCC, which traps the debug communications channel at EL0.
const MDSCR_TDCC: u64 = 1 << 12;
/// CNTKCTL_EL1 and CNTHCTL_EL2 with HCR_EL2.{E2H, TGE} set: EL0PCTEN, EL0VCTEN,
/// EL0VTEN and EL0PTEN.
const READS_PHYSICAL_COUNTER: u64 = 1 << 0;
const READS_VIRTUAL_COUNTER: u64 = 1 << 1;
const HAS_VIRTUAL_TIMER: u64 = 1 << 8;
const HAS_PHYSICAL_TIMER: u64 = 1 << 9;

/// A register of the generic timer.
struct TimerRegister {
    encoding: Aarch64SysRegEncoding,
    /// The controls of which one has to be set.
    enabled_by: u64,
    writable: bool,
    /// Whether MRRC and MCRR transfer it.
    is_pair: bool,
}

impl TimerRegister {
    /// The register that `insn` names, which transfers a register of coprocessor 15.
    fn of(insn: &DecodedInsn) -> Option<Self> {
        let raw = insn.raw;
        let is_pair = matches!(insn.mnemonic, Mnemonic::MRRC | Mnemonic::MCRR);
        let key = if is_pair {
            (raw & 15, raw >> 4 & 15, 0, 0)
        } else {
            (raw >> 16 & 15, raw >> 21 & 7, raw & 15, raw >> 5 & 7)
        };
        let any_counter = READS_PHYSICAL_COUNTER | READS_VIRTUAL_COUNTER;
        let (crm, op2, enabled_by, writable) = match (is_pair, key) {
            (false, (14, 0, 0, 0)) => (0, 0, any_counter, false),
            (true, (14, 0, ..)) => (0, 1, READS_PHYSICAL_COUNTER, false),
            (true, (14, 1, ..)) => (0, 2, READS_VIRTUAL_COUNTER, false),
            (false, (14, 0, 2, op2 @ 0..=1)) => (2, op2, HAS_PHYSICAL_TIMER, true),
            (false, (14, 0, 3, op2 @ 0..=1)) => (3, op2, HAS_VIRTUAL_TIMER, true),
            (true, (14, 2, ..)) => (2, 2, HAS_PHYSICAL_TIMER, true),
            (true, (14, 3, ..)) => (3, 2, HAS_VIRTUAL_TIMER, true),
            _ => return None,
        };
        Some(Self {
            encoding: Aarch64SysRegEncoding::new(3, 3, 14, crm as u8, op2 as u8),
            enabled_by,
            writable,
            is_pair,
        })
    }
}

impl AArch64Cpu {
    /// Whether the kernel has disabled `insn`, which is SETEND or a part of an IT block
    /// that Armv8 deprecates (`AArch32.CheckSETENDEnabled`, `AArch32.CheckITEnabled`).
    /// The instruction in the block takes the exception here and not the IT, which is
    /// IMPLEMENTATION DEFINED.
    pub(super) fn is_disabled_aarch32_instruction(
        &self,
        insn: &DecodedInsn,
        state: &Armv7Cpu,
    ) -> bool {
        let regime = self.pauth_controls().regime_el() as u8;
        let controls = self.sysregs.bank(regime).sctlr;
        if insn.mnemonic == Mnemonic::SETEND {
            return controls & sctlr::SED != 0;
        }
        if controls & sctlr::ITD == 0 || !state.cpsr.t {
            return false;
        }
        if insn.mnemonic == Mnemonic::IT {
            return insn.raw & 15 != 0b1000;
        }
        let first = insn.raw >> if insn.size == 4 { 16 } else { 0 };
        let is_deprecated = first >> 14 == 0b11
            || first >> 12 == 0b1011
            || first >> 11 == 0b10100
            || first >> 11 == 0b01001
            || first & 0xfc78 == 0x4478
            || first & 0xfc87 == 0x4487;
        state.cpsr.in_it_block() && is_deprecated
    }

    /// Execute a transfer of a register of the timer or of the debug channel at EL0,
    /// or the trap of it. The rules are those of an AArch64 kernel; `None` leaves the
    /// instruction to the executor.
    pub(super) fn execute_aarch32_el0_transfer(
        &mut self,
        insn: &DecodedInsn,
        state: &mut Armv7Cpu,
    ) -> Option<ExecResult> {
        let raw = insn.raw;
        let is_unconditional = !insn.state.is_thumb() && raw >> 28 == 15;
        if self.current_el != 0 || is_unconditional {
            return None;
        }
        let controls = self.pauth_controls();
        let target = controls.local_exception_target();
        if uses_aarch32(controls, self.sysregs.id_aa64pfr0_el1, target) == Some(true) {
            return None;
        }
        let is_transfer = matches!(
            insn.mnemonic,
            Mnemonic::MRC | Mnemonic::MCR | Mnemonic::MRRC | Mnemonic::MCRR
        );
        match (raw >> 8 & 15, insn.mnemonic) {
            (14, Mnemonic::LDC | Mnemonic::STC) => self.debug_channel_trap(insn, state, target),
            (14, _) if is_transfer => self.debug_channel_trap(insn, state, target),
            (15, _) if is_transfer => {
                let register = TimerRegister::of(insn)?;
                self.transfer_timer_register(insn, state, &register, target)
            }
            _ => None,
        }
    }

    fn transfer_timer_register(
        &mut self,
        insn: &DecodedInsn,
        state: &mut Armv7Cpu,
        register: &TimerRegister,
        target: u8,
    ) -> Option<ExecResult> {
        let raw = insn.raw;
        let reads = raw & 1 << 20 != 0;
        let [low, high] = [12, 16].map(|shift| (raw >> shift & 15) as usize);
        let is_unpredictable =
            register.is_pair && (low == 15 || high == 15 || low == high) || !reads && low == 15;
        if is_unpredictable || !reads && !register.writable {
            return Some(ExecResult::Undefined);
        }
        // HSTR_EL2 comes after the rules of EL0, which the executor of the counters
        // applies in the same order.
        let is_host = self.pauth_controls().regime_el() == 2;
        let enabled = if is_host {
            let register = Aarch64SysRegEncoding::new(3, 4, 14, 1, 0);
            self.sysregs.read(register, 2).unwrap_or(0)
        } else {
            self.sysregs.cntkctl_el1
        };
        if enabled & register.enabled_by == 0 {
            return Some(transfer_trap(state, insn, target, true));
        }
        if self.aarch32_fp_context().traps_cp15(14) {
            return Some(transfer_trap(state, insn, 2, true));
        }
        if reads {
            let value = self.sysregs.read(register.encoding, 1)?;
            if register.is_pair {
                state.regs[low] = value as u32;
                state.regs[high] = (value >> 32) as u32;
            } else if low == 15 {
                let flags = state.cpsr.to_u32() & 0x0fff_ffff | value as u32 & 0xf000_0000;
                state.cpsr = Psr::from_u32(flags);
            } else {
                state.regs[low] = value as u32;
            }
        } else {
            let low = u64::from(state.regs[low]);
            let value = if register.is_pair {
                low | u64::from(state.regs[high]) << 32
            } else {
                low
            };
            self.sysregs.write(register.encoding, value, 1);
        }
        Some(ExecResult::Continue)
    }

    /// The trap of the debug communications channel by MDSCR_EL1.TDCC. The registers
    /// of coprocessor 14 that EL0 can read are DBGDIDR, DBGDSCRint, DBGDTRRXint,
    /// DBGDRAR and DBGDSAR, and it can write DBGDTRTXint.
    fn debug_channel_trap(
        &self,
        insn: &DecodedInsn,
        state: &Armv7Cpu,
        target: u8,
    ) -> Option<ExecResult> {
        let raw = insn.raw;
        let reads = raw & 1 << 20 != 0;
        let is_channel = match insn.mnemonic {
            Mnemonic::LDC | Mnemonic::STC => raw >> 12 & 15 == 5 && raw & 1 << 22 == 0,
            Mnemonic::MRRC => raw >> 4 & 15 == 0 && matches!(raw & 15, 1 | 2),
            Mnemonic::MCRR => false,
            _ => {
                let opc1 = raw >> 21 & 7;
                let key = (raw >> 16 & 15, raw & 15, raw >> 5 & 7);
                opc1 == 0
                    && match key {
                        (0, 0, 0) | (0, 1, 0) | (1, 0, 0) | (2, 0, 0) => reads,
                        (0, 5, 0) => true,
                        _ => false,
                    }
            }
        };
        let mdscr = Aarch64SysRegEncoding::new(2, 0, 0, 2, 2);
        let traps = self
            .sysregs
            .read(mdscr, 1)
            .is_some_and(|value| value & MDSCR_TDCC != 0);
        if !is_channel || !traps {
            return None;
        }
        if !matches!(insn.mnemonic, Mnemonic::LDC | Mnemonic::STC) {
            return Some(transfer_trap(state, insn, target, true));
        }
        // `AArch64.AArch32SystemAccessTrapSyndrome` for EC 0x06: the immediate, Rn, U,
        // whether the address is a literal, P and W.
        let rn = (raw >> 16 & 15) as u8;
        let (base, is_literal) = match rn {
            15 => (0, 1),
            _ => (u32::from(system_trap_rt(rn, state.cpsr.mode, true)), 0),
        };
        let iss = 1 << 24
            | trap_condition(state, insn) << 20
            | (raw & 0xff) << 12
            | base << 5
            | (raw >> 23 & 1) << 4
            | is_literal << 3
            | (raw >> 24 & 1) << 2
            | (raw >> 21 & 1) << 1
            | u32::from(reads);
        Some(ExecResult::FpAccessTrap {
            target_el: target,
            syndrome: 6 << 26 | 1 << 25 | iss,
            undefined: false,
        })
    }
}
