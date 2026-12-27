//! A64 instruction dispatch and handlers, and A32/T32 execution on the same PE.

use crate::aarch64::cpu::AArch64Cpu;
use rax_model_arm::common::cpu::{ArmError, CpuExit};

mod aarch32;
mod branch;
pub(super) mod fp_access;
pub(super) mod fp_profile;
pub(super) mod fp_traps;
mod integer;
mod load_store;
pub(super) mod math;
mod ordered;
mod pauth;
mod simd;
mod sme;
pub(super) mod sve;
pub(super) mod tags;

#[cfg(test)]
mod fp_control_tests;
#[cfg(test)]
mod fp_trap_tests;
#[cfg(test)]
mod fpexc32_tests;
#[cfg(test)]
pub(super) mod tests;

impl AArch64Cpu {
    /// Decode and execute an instruction.
    pub(crate) fn decode_and_execute(&mut self, insn: u32) -> Result<CpuExit, ArmError> {
        if sme::recognizes(insn) {
            return self.exec_sme(insn);
        }

        self.check_fp_instruction(insn)?;
        // Top-level decode by bits [28:25]
        let op0 = (insn >> 25) & 0xF;

        match op0 {
            // Reserved
            0b0000 => Err(ArmError::UndefinedInstruction(insn)),

            // Unallocated
            0b0001 | 0b0011 => Err(ArmError::UndefinedInstruction(insn)),

            // SVE (Scalable Vector Extension)
            0b0010 => self.exec_sve(insn),

            // Data Processing - Immediate
            0b1000 | 0b1001 => self.exec_dp_imm(insn),

            // Branches, Exception Generating, System
            0b1010 | 0b1011 => self.exec_branch_system(insn),

            // Loads and Stores
            0b0100 | 0b0110 | 0b1100 | 0b1110 => self.exec_load_store(insn),

            // Data Processing - Register
            0b0101 | 0b1101 => self.exec_dp_reg(insn),

            // Data Processing - SIMD and FP
            0b0111 | 0b1111 => self.exec_simd_fp(insn),

            _ => Err(ArmError::UndefinedInstruction(insn)),
        }
    }
}
