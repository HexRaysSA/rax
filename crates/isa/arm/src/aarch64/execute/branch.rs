//! Branch and conditional-branch execution

use crate::aarch64::cpu::AArch64Cpu;
use rax_model_arm::common::ArmFeatures;
use rax_model_arm::common::cpu::{ArmError, CpuExit};

impl AArch64Cpu {
    /// Execute branch and system instruction.
    pub(crate) fn exec_branch_system(&mut self, insn: u32) -> Result<CpuExit, ArmError> {
        // Use bits [31:24] for primary decode
        let bits_31_24 = (insn >> 24) & 0xFF;

        // B.cond: bits[31:24] = 01010100 (0x54)
        if bits_31_24 == 0x54 {
            return self.exec_b_cond(insn);
        }

        // B, BL: bits[31:26] = 00010x or 10010x -> bits[31:24] starts with 000101 or 100101
        // Actually B: 000101, BL: 100101, so check bits[30:26] = 00101
        let bits_30_26 = (insn >> 26) & 0x1F;
        if bits_30_26 == 0b00101 {
            return self.exec_b_bl(insn);
        }

        // CBZ/CBNZ: bits[31:24] = x0110100 or x0110101 -> 0x34/0x35 or 0xB4/0xB5
        if bits_31_24 == 0x34 || bits_31_24 == 0x35 || bits_31_24 == 0xB4 || bits_31_24 == 0xB5 {
            return self.exec_cbz_cbnz(insn);
        }

        // TBZ/TBNZ: bits[31:24] = x0110110 or x0110111 -> 0x36/0x37 or 0xB6/0xB7
        if bits_31_24 == 0x36 || bits_31_24 == 0x37 || bits_31_24 == 0xB6 || bits_31_24 == 0xB7 {
            return self.exec_tbz_tbnz(insn);
        }

        // Exception generation: bits[31:24] = 0xD4
        if bits_31_24 == 0xD4 {
            return self.exec_exception_system(insn);
        }

        // System instructions: bits[31:22] = 1101010100 -> bits[31:24] = 0xD5 and bits[23:22] = 00
        if bits_31_24 == 0xD5 {
            let bits_23_22 = (insn >> 22) & 0x3;
            if bits_23_22 == 0 {
                return self.exec_exception_system(insn);
            }
        }

        // Unconditional branch (register): bits[31:25] = 1101011 -> bits[31:24]
        // = 0xD6, or 0xD7 for the FEAT_PAuth forms with opc<3> set (BRAA,
        // BRAB, BLRAA, BLRAB).
        if bits_31_24 == 0xD6 || bits_31_24 == 0xD7 {
            #[cfg(all(
                feature = "smir-jit",
                any(target_arch = "aarch64", target_arch = "x86_64")
            ))]
            {
                let next = self.pc;
                let exit = self.exec_br_reg(insn)?;
                self.jit_record_branch(insn, next);
                return Ok(exit);
            }
            #[cfg(not(all(
                feature = "smir-jit",
                any(target_arch = "aarch64", target_arch = "x86_64")
            )))]
            return self.exec_br_reg(insn);
        }

        Err(ArmError::UndefinedInstruction(insn))
    }

    pub(crate) fn exec_b_cond(&mut self, insn: u32) -> Result<CpuExit, ArmError> {
        if (insn >> 4) & 1 != 0 {
            return Err(ArmError::UndefinedInstruction(insn));
        }

        let imm19 = ((insn >> 5) & 0x7FFFF) as i64;
        let cond = (insn & 0xF) as u8;

        let offset = ((imm19 << 45) >> 43) as i64; // Sign extend and multiply by 4

        if self.condition_holds(cond) {
            self.branch_by(offset);
        }

        Ok(CpuExit::Continue)
    }

    pub(crate) fn exec_cbz_cbnz(&mut self, insn: u32) -> Result<CpuExit, ArmError> {
        let sf = (insn >> 31) & 1;
        let op = (insn >> 24) & 1; // 0=CBZ, 1=CBNZ
        let imm19 = ((insn >> 5) & 0x7FFFF) as i64;
        let rt = (insn & 0x1F) as u8;

        let offset = ((imm19 << 45) >> 43) as i64;
        let operand = if sf != 0 {
            self.get_x(rt)
        } else {
            self.get_w(rt) as u64
        };

        let take_branch = if op == 0 { operand == 0 } else { operand != 0 };

        if take_branch {
            self.branch_by(offset);
        }

        Ok(CpuExit::Continue)
    }

    pub(crate) fn exec_tbz_tbnz(&mut self, insn: u32) -> Result<CpuExit, ArmError> {
        let b5 = (insn >> 31) & 1;
        let op = (insn >> 24) & 1; // 0=TBZ, 1=TBNZ
        let b40 = ((insn >> 19) & 0x1F) as u32;
        let imm14 = ((insn >> 5) & 0x3FFF) as i64;
        let rt = (insn & 0x1F) as u8;

        let bit_pos = (b5 << 5) | b40;
        let offset = ((imm14 << 50) >> 48) as i64;
        let operand = self.get_x(rt);
        let bit_set = (operand >> bit_pos) & 1 != 0;

        let take_branch = if op == 0 { !bit_set } else { bit_set };

        if take_branch {
            self.branch_by(offset);
        }

        Ok(CpuExit::Continue)
    }

    /// Branch to the address `offset` bytes from the current instruction, whose
    /// successor is in the PC. Without an ignored top byte
    /// (`AArch64.BranchAddr()`), which only another half of the address space can
    /// have.
    fn branch_by(&mut self, offset: i64) {
        let target = self.pc.wrapping_sub(4).wrapping_add_signed(offset);
        self.pc = if (target ^ self.pc) >> 55 == 0 {
            target
        } else {
            self.pauth_controls().branch_address(target)
        };
    }

    pub(crate) fn exec_b_bl(&mut self, insn: u32) -> Result<CpuExit, ArmError> {
        let op = (insn >> 31) & 1; // 0=B, 1=BL
        let imm26 = (insn & 0x03FF_FFFF) as i64;

        let offset = ((imm26 << 38) >> 36) as i64; // Sign extend and multiply by 4

        if op != 0 {
            // BL - save return address
            self.set_x(30, self.pc);
        }

        self.branch_by(offset);

        Ok(CpuExit::Continue)
    }

    pub(crate) fn exec_br_reg(&mut self, insn: u32) -> Result<CpuExit, ArmError> {
        let opc = (insn >> 21) & 0xF;
        let op2 = (insn >> 16) & 0x1F;
        let op3 = (insn >> 10) & 0x3F;
        let rn = ((insn >> 5) & 0x1F) as u8;
        let op4 = insn & 0x1F;

        if op2 != 0x1F {
            return Err(ArmError::UndefinedInstruction(insn));
        }
        // FEAT_PAuth forms: op3 = 00001M selects key A (M=0) or B (M=1).
        if op3 & 0b111110 == 0b000010 {
            return self.exec_br_reg_pauth(insn, opc, rn, op4 as u8);
        }
        if op3 != 0 {
            return Err(ArmError::UndefinedInstruction(insn));
        }

        let target = self.pauth_controls().branch_address(self.get_x(rn));

        match (opc, op4) {
            (0b0000, 0) => {
                // BR
                self.pc = target;
                let guarded = self
                    .instruction_guarded
                    .load(std::sync::atomic::Ordering::Relaxed);
                self.set_branch_type(if guarded && rn != 16 && rn != 17 {
                    0b11
                } else {
                    0b01
                });
            }
            (0b0001, 0) => {
                // BLR
                self.set_x(30, self.pc);
                self.pc = target;
                self.set_branch_type(0b10);
            }
            (0b0010, 0) => {
                // RET
                self.pc = target;
            }
            (0b0100, 0) if rn == 31 => {
                // ERET
                if self.current_el == 0 {
                    return Err(ArmError::InvalidExceptionLevel(0));
                }
                return self.exception_return();
            }
            // DRPS is UNDEFINED outside of debug state, which this CPU has not.
            _ => return Err(ArmError::UndefinedInstruction(insn)),
        }

        Ok(CpuExit::Continue)
    }

    /// Set PSTATE.BTYPE for the instruction after an indirect branch. Without
    /// FEAT_BTI, PSTATE has no such field and its place in SPSR_ELx is zero.
    pub(crate) fn set_branch_type(&mut self, value: u8) {
        if self.config.features.contains(ArmFeatures::BTI) {
            self.btype = value;
        }
    }
}
