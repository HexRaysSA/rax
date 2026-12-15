//! CP14 (`opc1 = 7`) Jazelle DBX register transfers (`JIDR`, `JOSCR`, `JMCR`).

use super::{JMCR_MASK, JOSCR_MASK};
use crate::isa::arm::aarch32::cpu::ArmMemory;
use crate::isa::arm::aarch32::instructions::{ExecResult, Executor};
use crate::isa::arm::decoder::DecodedInsn;

impl<'a, M: ArmMemory> Executor<'a, M> {
    /// Read a Jazelle DBX CP14 register (`MRC p14, 7, Rt, CRn, c0, 0`).
    pub(crate) fn exec_jazelle_cp14_mrc(&mut self, insn: &DecodedInsn) -> ExecResult {
        if insn.state.is_thumb() || !self.cpu.core_profile().has_jazelle_dbx() {
            return ExecResult::Undefined;
        }
        let opc1 = ((insn.raw >> 21) & 7) as u8;
        let crn = ((insn.raw >> 16) & 0xF) as u8;
        let t = ((insn.raw >> 12) & 0xF) as usize;
        let opc2 = ((insn.raw >> 5) & 7) as u8;
        let crm = (insn.raw & 0xF) as u8;

        if opc1 != 7 || crm != 0 || opc2 != 0 {
            return ExecResult::Undefined;
        }

        let privileged = self.cpu.is_privileged();
        let value = match crn {
            // JIDR (c0, c0, 0): User / Privileged Read-Only
            0 if privileged || !self.cpu.jazelle.user_config_disabled() => self.cpu.jazelle.jidr,
            // JOSCR (c1, c0, 0): Privileged Read/Write only
            1 => {
                if !privileged {
                    return ExecResult::Undefined;
                }
                self.cpu.jazelle.joscr
            }
            // JMCR (c2, c0, 0): Privileged RW; User write-only iff JOSCR.CD == 0
            2 => {
                if !privileged {
                    return ExecResult::Undefined;
                }
                self.cpu.jazelle.jmcr
            }
            _ => return ExecResult::Undefined,
        };

        if t == 15 {
            self.cpu.cpsr.n = (value & (1 << 31)) != 0;
            self.cpu.cpsr.z = (value & (1 << 30)) != 0;
            self.cpu.cpsr.c = (value & (1 << 29)) != 0;
            self.cpu.cpsr.v = (value & (1 << 28)) != 0;
        } else {
            self.cpu.regs[t] = value;
        }
        ExecResult::Continue
    }

    /// Write a Jazelle DBX CP14 register (`MCR p14, 7, Rt, CRn, c0, 0`).
    pub(crate) fn exec_jazelle_cp14_mcr(&mut self, insn: &DecodedInsn) -> ExecResult {
        if insn.state.is_thumb() || !self.cpu.core_profile().has_jazelle_dbx() {
            return ExecResult::Undefined;
        }
        let opc1 = ((insn.raw >> 21) & 7) as u8;
        let crn = ((insn.raw >> 16) & 0xF) as u8;
        let t = ((insn.raw >> 12) & 0xF) as usize;
        let opc2 = ((insn.raw >> 5) & 7) as u8;
        let crm = (insn.raw & 0xF) as u8;

        if opc1 != 7 || crm != 0 || opc2 != 0 || t == 15 {
            return ExecResult::Undefined;
        }

        let privileged = self.cpu.is_privileged();
        let value = self.reg(t);
        match crn {
            // JIDR is Read-Only at all privilege levels.
            0 => ExecResult::Undefined,
            // JOSCR: Privileged RW only.
            1 => {
                if !privileged {
                    return ExecResult::Undefined;
                }
                self.cpu.jazelle.joscr = value & JOSCR_MASK;
                ExecResult::Continue
            }
            // JMCR: Privileged RW; User write-only iff JOSCR.CD == 0.
            2 => {
                if !privileged && self.cpu.jazelle.user_config_disabled() {
                    return ExecResult::Undefined;
                }
                self.cpu.jazelle.jmcr = value & JMCR_MASK;
                ExecResult::Continue
            }
            _ => ExecResult::Undefined,
        }
    }
}
