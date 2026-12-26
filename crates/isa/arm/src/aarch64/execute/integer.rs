//! Integer and data-processing instruction execution

use crate::aarch64::cpu::AArch64Cpu;
use crate::aarch64::execute::math::*;
use rax_model_arm::common::cpu::{ArmError, CpuExit};

impl AArch64Cpu {
    /// Execute data processing (immediate) instruction.
    pub(crate) fn exec_dp_imm(&mut self, insn: u32) -> Result<CpuExit, ArmError> {
        let op0 = (insn >> 23) & 0x7;

        match op0 {
            0b000 | 0b001 => self.exec_pc_rel(insn),
            0b010 => self.exec_add_sub_imm(insn),
            0b011 => self.exec_add_sub_imm_tags(insn),
            0b100 => self.exec_logical_imm(insn),
            0b101 => self.exec_move_wide(insn),
            0b110 => self.exec_bitfield(insn),
            0b111 => self.exec_extract(insn),
            _ => Err(ArmError::UndefinedInstruction(insn)),
        }
    }

    /// Execute data processing (register) instruction.
    pub(crate) fn exec_dp_reg(&mut self, insn: u32) -> Result<CpuExit, ArmError> {
        let op1 = (insn >> 28) & 0x1;
        let op2 = (insn >> 21) & 0xF;
        let _op3 = (insn >> 10) & 0x3F;

        if op1 == 0 {
            if (op2 & 0b1000) == 0 {
                // Logical (shifted register)
                return self.exec_logical_shifted(insn);
            } else if (op2 & 1) == 0 || op2 == 0b1001 {
                // Add/sub shifted register uses op2=1xx0; extended register
                // is only op2=1001. The other 1xx1 encodings are unallocated.
                return self.exec_add_sub_shifted_ext(insn);
            }
            return Err(ArmError::UndefinedInstruction(insn));
        } else {
            // op1 = 1
            match op2 {
                0b0000 => {
                    // Add/sub with carry
                    return self.exec_adc_sbc(insn);
                }
                0b0010 => {
                    // Conditional compare (register)
                    return self.exec_ccmp_ccmn(insn);
                }
                0b0100 => {
                    // Conditional select
                    return self.exec_csel(insn);
                }
                0b0110 => {
                    if ((insn >> 30) & 1) == 0 {
                        // Data processing (2 source)
                        return self.exec_dp_2src(insn);
                    }
                    // Data processing (1 source)
                    return self.exec_dp_1src(insn);
                }
                _ if (op2 & 0b1000) != 0 => {
                    // Data processing (3 source)
                    return self.exec_dp_3src(insn);
                }
                _ => {}
            }
        }

        Err(ArmError::UndefinedInstruction(insn))
    }

    /// Extend register with optional shift.
    pub(crate) fn extend_reg(&self, rm: u8, option: u8, shift: u32) -> Result<u64, ArmError> {
        let val = self.get_x(rm);

        let extended = match option {
            0b000 => (val as u8) as u64,                // UXTB
            0b001 => (val as u16) as u64,               // UXTH
            0b010 => (val as u32) as u64,               // UXTW
            0b011 => val,                               // UXTX
            0b100 => (val as u8 as i8 as i64) as u64,   // SXTB
            0b101 => (val as u16 as i16 as i64) as u64, // SXTH
            0b110 => (val as u32 as i32 as i64) as u64, // SXTW
            0b111 => val,                               // SXTX
            _ => return Err(ArmError::UndefinedInstruction(0)),
        };

        Ok(extended << shift)
    }

    pub(crate) fn exec_pc_rel(&mut self, insn: u32) -> Result<CpuExit, ArmError> {
        let op = (insn >> 31) & 1;
        let rd = (insn & 0x1F) as u8;
        let immhi = ((insn >> 5) & 0x7FFFF) as i64;
        let immlo = ((insn >> 29) & 0x3) as i64;
        let imm = (immhi << 2) | immlo;
        let imm = (imm << 43) >> 43; // Sign extend from 21 bits

        // PC was already incremented, use the address of this instruction
        let current_pc = self.pc.wrapping_sub(4);

        let result = if op == 0 {
            // ADR
            (current_pc as i64).wrapping_add(imm) as u64
        } else {
            // ADRP
            let base = current_pc & !0xFFF;
            (base as i64).wrapping_add(imm << 12) as u64
        };

        self.set_x(rd, result);
        Ok(CpuExit::Continue)
    }

    pub(crate) fn exec_add_sub_imm(&mut self, insn: u32) -> Result<CpuExit, ArmError> {
        let sf = (insn >> 31) & 1;
        let op = (insn >> 30) & 1; // 0=ADD, 1=SUB
        let s = (insn >> 29) & 1; // Set flags
        let sh = (insn >> 22) & 1; // Shift imm by 12
        let imm12 = ((insn >> 10) & 0xFFF) as u64;
        let rn = ((insn >> 5) & 0x1F) as u8;
        let rd = (insn & 0x1F) as u8;

        let imm = if sh != 0 { imm12 << 12 } else { imm12 };

        if sf != 0 {
            // 64-bit
            let rn_val = if rn == 31 {
                self.current_sp()
            } else {
                self.get_x(rn)
            };

            let (result, carry, overflow) = if op == 0 {
                let (r, c) = rn_val.overflowing_add(imm);
                let v = (!(rn_val ^ imm) & (rn_val ^ r)) >> 63 != 0;
                (r, c, v)
            } else {
                let (r, c) = rn_val.overflowing_sub(imm);
                let v = ((rn_val ^ imm) & (rn_val ^ r)) >> 63 != 0;
                (r, !c, v)
            };

            if s != 0 {
                self.update_nz_64(result);
                self.set_c(carry);
                self.set_v(overflow);
            }

            if rd == 31 {
                if s == 0 {
                    self.set_current_sp(result);
                }
            } else {
                self.set_x(rd, result);
            }
        } else {
            // 32-bit
            let rn_val = if rn == 31 {
                self.current_sp() as u32
            } else {
                self.get_w(rn)
            };
            let imm = imm as u32;

            let (result, carry, overflow) = if op == 0 {
                let (r, c) = rn_val.overflowing_add(imm);
                let v = (!(rn_val ^ imm) & (rn_val ^ r)) >> 31 != 0;
                (r, c, v)
            } else {
                let (r, c) = rn_val.overflowing_sub(imm);
                let v = ((rn_val ^ imm) & (rn_val ^ r)) >> 31 != 0;
                (r, !c, v)
            };

            if s != 0 {
                self.update_nz_32(result);
                self.set_c(carry);
                self.set_v(overflow);
            }

            if rd == 31 {
                if s == 0 {
                    self.set_current_sp(result as u64);
                }
            } else {
                self.set_w(rd, result);
            }
        }

        Ok(CpuExit::Continue)
    }

    /// Execute Add/Sub Immediate with Tags (ADDG/SUBG - MTE instructions).
    ///
    /// Encoding:
    /// 31:31 sf (must be 1 for 64-bit)
    /// 30:30 op (0=ADD, 1=SUB)
    /// 29:29 S (must be 0)
    /// 28:23 100011
    /// 22:22 o2 (must be 0)
    /// 21:16 uimm6 (offset in 16-byte granules)
    /// 15:14 op3
    /// 13:10 uimm4 (tag offset)
    /// 9:5   Xn (source register)
    /// 4:0   Xd (destination register)
    pub(crate) fn exec_add_sub_imm_tags(&mut self, insn: u32) -> Result<CpuExit, ArmError> {
        let sf = (insn >> 31) & 1;
        let op = (insn >> 30) & 1; // 0=ADDG, 1=SUBG
        let s = (insn >> 29) & 1;
        let o2 = (insn >> 22) & 1;
        let uimm6 = ((insn >> 16) & 0x3F) as u64;
        let uimm4 = ((insn >> 10) & 0xF) as u8;
        let rn = ((insn >> 5) & 0x1F) as u8;
        let rd = (insn & 0x1F) as u8;

        if sf == 0 || s != 0 || o2 != 0 || insn & 0xc000 != 0 {
            return Err(ArmError::UndefinedInstruction(insn));
        }

        // TAG_GRANULE is 16 bytes (LOG2_TAG_GRANULE = 4)
        const TAG_GRANULE: u64 = 16;
        let offset = uimm6 * TAG_GRANULE;

        // Get source operand
        let operand1 = if rn == 31 {
            self.current_sp()
        } else {
            self.get_x(rn)
        };

        // Extract the current allocation tag from address bits [59:56]
        let start_tag = ((operand1 >> 56) & 0xF) as u8;

        // Compute new tag (simplified - in full MTE, this uses GCR_EL1.Exclude)
        // The tag is modified by uimm4, wrapping at 16
        let rtag = if self.config.features.has_mte() {
            // MTE enabled - compute new tag
            (start_tag.wrapping_add(uimm4)) & 0xF
        } else {
            // MTE disabled - tag is 0
            0
        };

        // Compute result address
        let result = if op == 0 {
            // ADDG
            operand1.wrapping_add(offset)
        } else {
            // SUBG
            operand1.wrapping_sub(offset)
        };

        // Insert the new allocation tag into the result address
        // Tags are stored in bits [59:56] (top byte, lower nibble)
        let result = (result & !0x0F00_0000_0000_0000u64) | ((rtag as u64) << 56);

        // Write result
        if rd == 31 {
            self.set_current_sp(result);
        } else {
            self.set_x(rd, result);
        }

        Ok(CpuExit::Continue)
    }

    pub(crate) fn exec_logical_imm(&mut self, insn: u32) -> Result<CpuExit, ArmError> {
        let sf = (insn >> 31) & 1;
        let opc = (insn >> 29) & 0x3;
        let n = (insn >> 22) & 1;
        let immr = ((insn >> 16) & 0x3F) as u32;
        let imms = ((insn >> 10) & 0x3F) as u32;
        let rn = ((insn >> 5) & 0x1F) as u8;
        let rd = (insn & 0x1F) as u8;

        if sf == 0 && n != 0 {
            return Err(ArmError::UndefinedInstruction(insn));
        }

        // Decode bitmask immediate
        let imm = decode_bitmask(n != 0, imms, immr, sf != 0)?;

        if sf != 0 {
            // 64-bit
            let rn_val = self.get_x(rn);

            let result = match opc {
                0b00 => rn_val & imm, // AND
                0b01 => rn_val | imm, // ORR
                0b10 => rn_val ^ imm, // EOR
                0b11 => rn_val & imm, // ANDS
                _ => unreachable!(),
            };

            if opc == 0b11 {
                self.update_nz_64(result);
                self.set_c(false);
                self.set_v(false);
            }

            if rd == 31 && opc != 0b11 {
                self.set_current_sp(result);
            } else {
                self.set_x(rd, result);
            }
        } else {
            // 32-bit
            let rn_val = self.get_w(rn);
            let imm = imm as u32;

            let result = match opc {
                0b00 => rn_val & imm,
                0b01 => rn_val | imm,
                0b10 => rn_val ^ imm,
                0b11 => rn_val & imm,
                _ => unreachable!(),
            };

            if opc == 0b11 {
                self.update_nz_32(result);
                self.set_c(false);
                self.set_v(false);
            }

            if rd == 31 && opc != 0b11 {
                self.set_current_sp(result as u64);
            } else {
                self.set_w(rd, result);
            }
        }

        Ok(CpuExit::Continue)
    }

    pub(crate) fn exec_move_wide(&mut self, insn: u32) -> Result<CpuExit, ArmError> {
        let sf = (insn >> 31) & 1;
        let opc = (insn >> 29) & 0x3;
        let hw = ((insn >> 21) & 0x3) as u32;
        let imm16 = ((insn >> 5) & 0xFFFF) as u64;
        let rd = (insn & 0x1F) as u8;

        if sf == 0 && hw >= 2 {
            return Err(ArmError::UndefinedInstruction(insn));
        }

        let shift = hw * 16;

        let result = match opc {
            0b00 => {
                // MOVN
                let val = imm16 << shift;
                if sf != 0 { !val } else { (!val) & 0xFFFF_FFFF }
            }
            0b10 => {
                // MOVZ
                imm16 << shift
            }
            0b11 => {
                // MOVK
                let old = if sf != 0 {
                    self.get_x(rd)
                } else {
                    self.get_w(rd) as u64
                };
                let mask = !(0xFFFFu64 << shift);
                (old & mask) | (imm16 << shift)
            }
            _ => return Err(ArmError::UndefinedInstruction(insn)),
        };

        if sf != 0 {
            self.set_x(rd, result);
        } else {
            self.set_w(rd, result as u32);
        }

        Ok(CpuExit::Continue)
    }

    pub(crate) fn exec_bitfield(&mut self, insn: u32) -> Result<CpuExit, ArmError> {
        let sf = (insn >> 31) & 1;
        let opc = (insn >> 29) & 0x3;
        let n = (insn >> 22) & 1;
        let immr = ((insn >> 16) & 0x3F) as u32;
        let imms = ((insn >> 10) & 0x3F) as u32;
        let rn = ((insn >> 5) & 0x1F) as u8;
        let rd = (insn & 0x1F) as u8;

        let datasize = if sf != 0 { 64u32 } else { 32 };
        if (sf == 0 && (n != 0 || immr >= 32 || imms >= 32)) || (sf != 0 && n == 0) {
            return Err(ArmError::UndefinedInstruction(insn));
        }

        // Decode wmask and tmask
        let (wmask, tmask) = decode_bitmasks(n != 0, imms, immr, false, datasize)?;

        let src = if sf != 0 {
            self.get_x(rn)
        } else {
            self.get_w(rn) as u64
        };

        let dst = if sf != 0 {
            self.get_x(rd)
        } else {
            self.get_w(rd) as u64
        };

        // Rotate right
        let bot = if immr == 0 {
            src
        } else {
            (src >> immr) | (src << (datasize - immr))
        };

        // Per the ARM pseudocode: bot = ROR(src, immr) AND wmask, and the
        // destination combines top/bot under TMASK (not wmask — using wmask
        // here turns e.g. `asr xD, xN, #32` into a rotate).
        let bot = bot & wmask;
        let result = match opc {
            0b00 => {
                // SBFM
                // Sign-extend based on imms
                let top = if (src >> imms) & 1 != 0 { !0u64 } else { 0u64 };
                (top & !tmask) | (bot & tmask)
            }
            0b01 => {
                // BFM
                let merged = (dst & !wmask) | bot;
                (dst & !tmask) | (merged & tmask)
            }
            0b10 => {
                // UBFM
                bot & tmask
            }
            _ => return Err(ArmError::UndefinedInstruction(insn)),
        };

        if sf != 0 {
            self.set_x(rd, result);
        } else {
            self.set_w(rd, result as u32);
        }

        Ok(CpuExit::Continue)
    }

    // Data processing (register) implementations
    pub(crate) fn exec_logical_shifted(&mut self, insn: u32) -> Result<CpuExit, ArmError> {
        let sf = (insn >> 31) & 1;
        let opc = (insn >> 29) & 0x3;
        let shift = ((insn >> 22) & 0x3) as u32;
        let n = (insn >> 21) & 1;
        let rm = ((insn >> 16) & 0x1F) as u8;
        let imm6 = ((insn >> 10) & 0x3F) as u32;
        let rn = ((insn >> 5) & 0x1F) as u8;
        let rd = (insn & 0x1F) as u8;

        // For 32-bit forms a shift amount with bit 5 set is UNDEFINED.
        if sf == 0 && (imm6 & 0x20) != 0 {
            return Err(ArmError::UndefinedInstruction(insn));
        }

        let operand1 = if sf != 0 {
            self.get_x(rn)
        } else {
            self.get_w(rn) as u64
        };

        let mut operand2 = if sf != 0 {
            self.get_x(rm)
        } else {
            self.get_w(rm) as u64
        };

        // Apply shift at the correct datasize (32 or 64 bits).
        operand2 = if sf != 0 {
            match shift {
                0b00 => operand2 << imm6,                   // LSL
                0b01 => operand2 >> imm6,                   // LSR
                0b10 => ((operand2 as i64) >> imm6) as u64, // ASR
                0b11 => operand2.rotate_right(imm6),        // ROR
                _ => unreachable!(),
            }
        } else {
            let v = operand2 as u32;
            (match shift {
                0b00 => v << imm6,                   // LSL
                0b01 => v >> imm6,                   // LSR
                0b10 => ((v as i32) >> imm6) as u32, // ASR
                0b11 => v.rotate_right(imm6),        // ROR
                _ => unreachable!(),
            }) as u64
        };

        if sf == 0 {
            operand2 &= 0xFFFF_FFFF;
        }

        // Invert if N bit set
        if n != 0 {
            operand2 = !operand2;
            if sf == 0 {
                operand2 &= 0xFFFF_FFFF;
            }
        }

        let result = match opc {
            0b00 => operand1 & operand2, // AND / BIC
            0b01 => operand1 | operand2, // ORR / ORN
            0b10 => operand1 ^ operand2, // EOR / EON
            0b11 => operand1 & operand2, // ANDS / BICS
            _ => unreachable!(),
        };

        if opc == 0b11 {
            if sf != 0 {
                self.update_nz_64(result);
            } else {
                self.update_nz_32(result as u32);
            }
            self.set_c(false);
            self.set_v(false);
        }

        if sf != 0 {
            self.set_x(rd, result);
        } else {
            self.set_w(rd, result as u32);
        }

        Ok(CpuExit::Continue)
    }

    pub(crate) fn exec_add_sub_shifted_ext(&mut self, insn: u32) -> Result<CpuExit, ArmError> {
        let sf = (insn >> 31) & 1;
        let op = (insn >> 30) & 1;
        let s = (insn >> 29) & 1;
        let extended = (insn >> 21) & 1; // bit 21 distinguishes shifted (0) from extended (1)
        let rm = ((insn >> 16) & 0x1F) as u8;
        let rn = ((insn >> 5) & 0x1F) as u8;
        let rd = (insn & 0x1F) as u8;

        if extended == 0 {
            // Shifted register
            let shift = ((insn >> 22) & 0x3) as u32;
            let imm6 = ((insn >> 10) & 0x3F) as u32;

            // ROR is not a valid shift for add/sub, and 32-bit forms with bit 5
            // of the shift amount set are UNDEFINED.
            if shift == 0b11 || (sf == 0 && (imm6 & 0x20) != 0) {
                return Err(ArmError::UndefinedInstruction(insn));
            }

            let operand1 = if sf != 0 {
                self.get_x(rn)
            } else {
                self.get_w(rn) as u64
            };

            let mut operand2 = if sf != 0 {
                self.get_x(rm)
            } else {
                self.get_w(rm) as u64
            };

            operand2 = match shift {
                0b00 => operand2 << imm6,
                0b01 => {
                    if sf != 0 {
                        operand2 >> imm6
                    } else {
                        // 32-bit LSR: shift the 32-bit value, not the zero-extended u64.
                        ((operand2 as u32) >> imm6) as u64
                    }
                }
                0b10 => {
                    if sf != 0 {
                        ((operand2 as i64) >> imm6) as u64
                    } else {
                        // 32-bit ASR: sign-extend from bit 31 before shifting.
                        (((operand2 as u32 as i32 as i64) >> imm6) as u64)
                    }
                }
                _ => return Err(ArmError::UndefinedInstruction(insn)),
            };

            if sf == 0 {
                operand2 &= 0xFFFF_FFFF;
            }

            let (result, carry, overflow) = if op == 0 {
                // ADD
                if sf != 0 {
                    let (r, c) = operand1.overflowing_add(operand2);
                    let v = (!(operand1 ^ operand2) & (operand1 ^ r)) >> 63 != 0;
                    (r, c, v)
                } else {
                    let o1 = operand1 as u32;
                    let o2 = operand2 as u32;
                    let (r, c) = o1.overflowing_add(o2);
                    let v = (!(o1 ^ o2) & (o1 ^ r)) >> 31 != 0;
                    (r as u64, c, v)
                }
            } else {
                // SUB
                if sf != 0 {
                    let (r, c) = operand1.overflowing_sub(operand2);
                    let v = ((operand1 ^ operand2) & (operand1 ^ r)) >> 63 != 0;
                    (r, !c, v)
                } else {
                    let o1 = operand1 as u32;
                    let o2 = operand2 as u32;
                    let (r, c) = o1.overflowing_sub(o2);
                    let v = ((o1 ^ o2) & (o1 ^ r)) >> 31 != 0;
                    (r as u64, !c, v)
                }
            };

            if s != 0 {
                if sf != 0 {
                    self.update_nz_64(result);
                } else {
                    self.update_nz_32(result as u32);
                }
                self.set_c(carry);
                self.set_v(overflow);
            }

            if sf != 0 {
                self.set_x(rd, result);
            } else {
                self.set_w(rd, result as u32);
            }
        } else {
            // Extended register
            let option = ((insn >> 13) & 0x7) as u8;
            let imm3 = ((insn >> 10) & 0x7) as u32;

            if imm3 > 4 {
                return Err(ArmError::UndefinedInstruction(insn));
            }

            let operand2 = self.extend_reg(rm, option, imm3)?;

            let (result, carry, overflow) = if op == 0 {
                if sf != 0 {
                    let operand1 = if rn == 31 {
                        self.current_sp()
                    } else {
                        self.get_x(rn)
                    };
                    let (r, c) = operand1.overflowing_add(operand2);
                    let v = (!(operand1 ^ operand2) & (operand1 ^ r)) >> 63 != 0;
                    (r, c, v)
                } else {
                    let operand1 = if rn == 31 {
                        self.current_sp() as u32
                    } else {
                        self.get_w(rn)
                    };
                    let operand2 = operand2 as u32;
                    let (r, c) = operand1.overflowing_add(operand2);
                    let v = (!(operand1 ^ operand2) & (operand1 ^ r)) >> 31 != 0;
                    (r as u64, c, v)
                }
            } else {
                if sf != 0 {
                    let operand1 = if rn == 31 {
                        self.current_sp()
                    } else {
                        self.get_x(rn)
                    };
                    let (r, c) = operand1.overflowing_sub(operand2);
                    let v = ((operand1 ^ operand2) & (operand1 ^ r)) >> 63 != 0;
                    (r, !c, v)
                } else {
                    let operand1 = if rn == 31 {
                        self.current_sp() as u32
                    } else {
                        self.get_w(rn)
                    };
                    let operand2 = operand2 as u32;
                    let (r, c) = operand1.overflowing_sub(operand2);
                    let v = ((operand1 ^ operand2) & (operand1 ^ r)) >> 31 != 0;
                    (r as u64, !c, v)
                }
            };

            if s != 0 {
                if sf != 0 {
                    self.update_nz_64(result);
                } else {
                    self.update_nz_32(result as u32);
                }
                self.set_c(carry);
                self.set_v(overflow);
            }

            if rd == 31 && s == 0 {
                self.set_current_sp(result);
            } else if sf != 0 {
                self.set_x(rd, result);
            } else {
                self.set_w(rd, result as u32);
            }
        }

        Ok(CpuExit::Continue)
    }

    pub(crate) fn exec_adc_sbc(&mut self, insn: u32) -> Result<CpuExit, ArmError> {
        let sf = (insn >> 31) & 1;
        let op = (insn >> 30) & 1;
        let s = (insn >> 29) & 1;
        let rm = ((insn >> 16) & 0x1F) as u8;
        let rn = ((insn >> 5) & 0x1F) as u8;
        let rd = (insn & 0x1F) as u8;

        // RMIF Xn, #imm6, #mask (FEAT_FlagM): rotate Xn right by imm6 and move
        // the low four bits into the NZCV flags selected by mask.
        if sf == 1 && op == 0 && s == 1 && (insn >> 10) & 0x1F == 0b00001 && (insn >> 4) & 1 == 0 {
            let imm6 = (insn >> 15) & 0x3F;
            let mask = insn & 0xF;
            let val = self.get_x(rn).rotate_right(imm6);
            let mut n = self.get_n();
            let mut z = self.get_z();
            let mut c = self.get_c();
            let mut v = self.get_v();
            if mask & 0b1000 != 0 {
                n = (val >> 3) & 1 == 1;
            }
            if mask & 0b0100 != 0 {
                z = (val >> 2) & 1 == 1;
            }
            if mask & 0b0010 != 0 {
                c = (val >> 1) & 1 == 1;
            }
            if mask & 0b0001 != 0 {
                v = val & 1 == 1;
            }
            self.set_nzcv(n, z, c, v);
            return Ok(CpuExit::Continue);
        }

        // SETF8/SETF16 Wn (FEAT_FlagM): set NZV from a narrow value, C
        // unchanged. N = sign bit, Z = narrow value == 0, V = bit(width) XOR
        // bit(width-1).
        if sf == 0
            && op == 0
            && s == 1
            && (insn >> 10) & 0xF == 0b0010
            && (insn >> 15) & 0x3F == 0
            && insn & 0x1F == 0b01101
        {
            let width = if (insn >> 14) & 1 == 1 { 16 } else { 8 };
            let w = self.get_w(rn);
            let n = (w >> (width - 1)) & 1 == 1;
            let z = w & ((1u32 << width) - 1) == 0;
            let v = ((w >> width) & 1) != ((w >> (width - 1)) & 1);
            let c = self.get_c();
            self.set_nzcv(n, z, c, v);
            return Ok(CpuExit::Continue);
        }

        // ADC/ADCS/SBC/SBCS require bits[15:10] == 0; anything else in this
        // space is unallocated.
        if (insn >> 10) & 0x3F != 0 {
            return Err(ArmError::UndefinedInstruction(insn));
        }

        let c_in = if self.get_c() { 1u64 } else { 0 };

        if sf != 0 {
            let operand1 = self.get_x(rn);
            let operand2 = self.get_x(rm);

            let (result, carry, overflow) = if op == 0 {
                // ADC
                let (r1, c1) = operand1.overflowing_add(operand2);
                let (r, c2) = r1.overflowing_add(c_in);
                let v = (!(operand1 ^ operand2) & (operand1 ^ r)) >> 63 != 0;
                (r, c1 || c2, v)
            } else {
                // SBC
                let not_c = if self.get_c() { 0u64 } else { 1 };
                let (r1, c1) = operand1.overflowing_sub(operand2);
                let (r, c2) = r1.overflowing_sub(not_c);
                let v = ((operand1 ^ operand2) & (operand1 ^ r)) >> 63 != 0;
                (r, !(c1 || c2), v)
            };

            if s != 0 {
                self.update_nz_64(result);
                self.set_c(carry);
                self.set_v(overflow);
            }

            self.set_x(rd, result);
        } else {
            let operand1 = self.get_w(rn);
            let operand2 = self.get_w(rm);
            let c_in = c_in as u32;

            let (result, carry, overflow) = if op == 0 {
                let (r1, c1) = operand1.overflowing_add(operand2);
                let (r, c2) = r1.overflowing_add(c_in);
                let v = (!(operand1 ^ operand2) & (operand1 ^ r)) >> 31 != 0;
                (r, c1 || c2, v)
            } else {
                let not_c = if self.get_c() { 0u32 } else { 1 };
                let (r1, c1) = operand1.overflowing_sub(operand2);
                let (r, c2) = r1.overflowing_sub(not_c);
                let v = ((operand1 ^ operand2) & (operand1 ^ r)) >> 31 != 0;
                (r, !(c1 || c2), v)
            };

            if s != 0 {
                self.update_nz_32(result);
                self.set_c(carry);
                self.set_v(overflow);
            }

            self.set_w(rd, result);
        }

        Ok(CpuExit::Continue)
    }

    pub(crate) fn exec_ccmp_ccmn(&mut self, insn: u32) -> Result<CpuExit, ArmError> {
        let sf = (insn >> 31) & 1;
        let op = (insn >> 30) & 1; // 0=CCMN, 1=CCMP
        let imm_or_reg = (insn >> 11) & 1;
        let rm_imm5 = ((insn >> 16) & 0x1F) as u8;
        let cond = ((insn >> 12) & 0xF) as u8;
        let rn = ((insn >> 5) & 0x1F) as u8;
        let nzcv = (insn & 0xF) as u8;

        if ((insn >> 29) & 1) == 0 || ((insn >> 10) & 1) != 0 || ((insn >> 4) & 1) != 0 {
            return Err(ArmError::UndefinedInstruction(insn));
        }

        if self.condition_holds(cond) {
            let operand2 = if imm_or_reg != 0 {
                rm_imm5 as u64
            } else {
                if sf != 0 {
                    self.get_x(rm_imm5)
                } else {
                    self.get_w(rm_imm5) as u64
                }
            };

            if sf != 0 {
                let operand1 = self.get_x(rn);
                let (result, carry, overflow) = if op == 0 {
                    // CCMN (add)
                    let (r, c) = operand1.overflowing_add(operand2);
                    let v = (!(operand1 ^ operand2) & (operand1 ^ r)) >> 63 != 0;
                    (r, c, v)
                } else {
                    // CCMP (sub)
                    let (r, c) = operand1.overflowing_sub(operand2);
                    let v = ((operand1 ^ operand2) & (operand1 ^ r)) >> 63 != 0;
                    (r, !c, v)
                };
                self.update_nz_64(result);
                self.set_c(carry);
                self.set_v(overflow);
            } else {
                let operand1 = self.get_w(rn);
                let operand2 = operand2 as u32;
                let (result, carry, overflow) = if op == 0 {
                    let (r, c) = operand1.overflowing_add(operand2);
                    let v = (!(operand1 ^ operand2) & (operand1 ^ r)) >> 31 != 0;
                    (r, c, v)
                } else {
                    let (r, c) = operand1.overflowing_sub(operand2);
                    let v = ((operand1 ^ operand2) & (operand1 ^ r)) >> 31 != 0;
                    (r, !c, v)
                };
                self.update_nz_32(result);
                self.set_c(carry);
                self.set_v(overflow);
            }
        } else {
            self.nzcv = nzcv;
        }

        Ok(CpuExit::Continue)
    }

    pub(crate) fn exec_csel(&mut self, insn: u32) -> Result<CpuExit, ArmError> {
        let sf = (insn >> 31) & 1;
        let op = (insn >> 30) & 1;
        let rm = ((insn >> 16) & 0x1F) as u8;
        let cond = ((insn >> 12) & 0xF) as u8;
        let op2 = (insn >> 10) & 0x3;
        let rn = ((insn >> 5) & 0x1F) as u8;
        let rd = (insn & 0x1F) as u8;

        if ((insn >> 29) & 1) != 0 || (op2 & 0b10) != 0 {
            return Err(ArmError::UndefinedInstruction(insn));
        }

        let cond_met = self.condition_holds(cond);

        if sf != 0 {
            let operand1 = self.get_x(rn);
            let operand2 = self.get_x(rm);

            let result = if cond_met {
                operand1
            } else {
                match (op, op2) {
                    (0, 0) => operand2,                 // CSEL
                    (0, 1) => operand2.wrapping_add(1), // CSINC
                    (1, 0) => !operand2,                // CSINV
                    (1, 1) => operand2.wrapping_neg(),  // CSNEG
                    _ => unreachable!(),
                }
            };

            self.set_x(rd, result);
        } else {
            let operand1 = self.get_w(rn);
            let operand2 = self.get_w(rm);

            let result = if cond_met {
                operand1
            } else {
                match (op, op2) {
                    (0, 0) => operand2,
                    (0, 1) => operand2.wrapping_add(1),
                    (1, 0) => !operand2,
                    (1, 1) => operand2.wrapping_neg(),
                    _ => unreachable!(),
                }
            };

            self.set_w(rd, result);
        }

        Ok(CpuExit::Continue)
    }

    pub(crate) fn exec_dp_1src(&mut self, insn: u32) -> Result<CpuExit, ArmError> {
        let sf = (insn >> 31) & 1;
        let s = (insn >> 29) & 1;
        let opcode2 = (insn >> 16) & 0x1F;
        let opcode = (insn >> 10) & 0x3F;
        let rn = ((insn >> 5) & 0x1F) as u8;
        let rd = (insn & 0x1F) as u8;

        if s != 0 {
            return Err(ArmError::UndefinedInstruction(insn));
        }

        if sf == 1 && opcode2 == 1 {
            return self.exec_pauth_dp1(insn, opcode, rn, rd);
        } else if opcode2 != 0 {
            return Err(ArmError::UndefinedInstruction(insn));
        }

        if sf != 0 {
            let operand = self.get_x(rn);
            let result = match opcode {
                0b000000 => operand.reverse_bits(), // RBIT
                0b000001 => {
                    // REV16
                    ((operand & 0x00ff_00ff_00ff_00ff) << 8)
                        | ((operand & 0xff00_ff00_ff00_ff00) >> 8)
                }
                0b000010 => {
                    // REV32
                    ((operand & 0x0000_00ff) << 24)
                        | ((operand & 0x0000_ff00) << 8)
                        | ((operand & 0x00ff_0000) >> 8)
                        | ((operand & 0xff00_0000) >> 24)
                        | ((operand & 0x0000_00ff_0000_0000) << 24)
                        | ((operand & 0x0000_ff00_0000_0000) << 8)
                        | ((operand & 0x00ff_0000_0000_0000) >> 8)
                        | ((operand & 0xff00_0000_0000_0000) >> 24)
                }
                0b000011 => operand.swap_bytes(), // REV
                0b000100 => u64::from(operand.leading_zeros()), // CLZ
                0b000101 => count_leading_sign(operand, 64), // CLS
                _ => return Err(ArmError::UndefinedInstruction(insn)),
            };
            self.set_x(rd, result);
        } else {
            let operand = self.get_w(rn);
            let result = match opcode {
                0b000000 => operand.reverse_bits(), // RBIT
                0b000001 => {
                    // REV16
                    ((operand & 0x00ff_00ff) << 8) | ((operand & 0xff00_ff00) >> 8)
                }
                0b000010 => operand.swap_bytes(),    // REV
                0b000100 => operand.leading_zeros(), // CLZ
                0b000101 => count_leading_sign(u64::from(operand), 32) as u32, // CLS
                _ => return Err(ArmError::UndefinedInstruction(insn)),
            };
            self.set_w(rd, result);
        }

        Ok(CpuExit::Continue)
    }

    pub(crate) fn exec_dp_2src(&mut self, insn: u32) -> Result<CpuExit, ArmError> {
        let sf = (insn >> 31) & 1;
        let s = (insn >> 29) & 1;
        let rm = ((insn >> 16) & 0x1F) as u8;
        let opcode = (insn >> 10) & 0x3F;
        let rn = ((insn >> 5) & 0x1F) as u8;
        let rd = (insn & 0x1F) as u8;

        // FEAT_MTE / FEAT_PAuth data-processing (2-source). These all require
        // sf=1 (64-bit). The flag-setting SUBPS aside, the rest leave NZCV.
        if sf == 1 {
            match (s, opcode) {
                // SUBP Xd, Xn|SP, Xm|SP — subtract address tags ignored
                // (bits[63:56] of each operand are sign-extended from bit 55).
                (0, 0b000000) => {
                    let a = sign_extend_56(self.gpr_or_sp(rn));
                    let b = sign_extend_56(self.gpr_or_sp(rm));
                    self.set_x(rd, a.wrapping_sub(b));
                    return Ok(CpuExit::Continue);
                }
                // SUBPS Xd, Xn|SP, Xm|SP — as SUBP, sets NZCV.
                (1, 0b000000) => {
                    let a = sign_extend_56(self.gpr_or_sp(rn));
                    let b = sign_extend_56(self.gpr_or_sp(rm));
                    let (res, n, z, c, v) = sub_with_flags_64(a, b);
                    self.set_nzcv(n, z, c, v);
                    self.set_x(rd, res);
                    return Ok(CpuExit::Continue);
                }
                // Deterministic IRG with GCR_EL1.Exclude clear. Choose the
                // lowest available tag, or zero when all are excluded.
                (0, 0b000100) => {
                    let excluded = self.get_x(rm) as u16;
                    let tag = if self.config.features.has_mte() {
                        u64::from(excluded.trailing_ones() % 16)
                    } else {
                        0
                    };
                    let address = self.gpr_or_sp(rn) & !(0xFu64 << 56);
                    self.set_gpr_or_sp(rd, address | (tag << 56));

                    return Ok(CpuExit::Continue);
                }
                // GMI Xd, Xn|SP, Xm — tag mask insert: Xd = Xm | (1 << tag(Xn)).
                (0, 0b000101) => {
                    let tag = (self.gpr_or_sp(rn) >> 56) & 0xF;
                    self.set_x(rd, self.get_x(rm) | (1u64 << tag));
                    return Ok(CpuExit::Continue);
                }
                // PACGA has no SCTLR key enable; its generic-key use may trap.
                (0, 0b001100) => return self.exec_pauth_generic(insn, rd, rn, rm),
                _ => {}
            }
        }

        if s != 0 {
            return Err(ArmError::UndefinedInstruction(insn));
        }

        if sf != 0 {
            let operand1 = self.get_x(rn);
            let operand2 = self.get_x(rm);

            let result = match opcode {
                0b000010 => {
                    // UDIV
                    if operand2 == 0 {
                        0
                    } else {
                        operand1 / operand2
                    }
                }
                0b000011 => {
                    // SDIV
                    if operand2 == 0 {
                        0
                    } else {
                        (operand1 as i64).wrapping_div(operand2 as i64) as u64
                    }
                }
                0b001000 => {
                    // LSLV
                    let shift = (operand2 & 0x3F) as u32;
                    operand1 << shift
                }
                0b001001 => {
                    // LSRV
                    let shift = (operand2 & 0x3F) as u32;
                    operand1 >> shift
                }
                0b001010 => {
                    // ASRV
                    let shift = (operand2 & 0x3F) as u32;
                    ((operand1 as i64) >> shift) as u64
                }
                0b001011 => {
                    // RORV
                    let shift = (operand2 & 0x3F) as u32;
                    operand1.rotate_right(shift)
                }
                0b010000 => {
                    return Err(ArmError::UndefinedInstruction(insn));
                }
                0b010001 => {
                    return Err(ArmError::UndefinedInstruction(insn));
                }
                0b010010 => {
                    return Err(ArmError::UndefinedInstruction(insn));
                }
                0b010011 => {
                    // CRC32X
                    crc32(self.get_w(rn) as u64, operand2, 64)
                }
                0b010100 => {
                    return Err(ArmError::UndefinedInstruction(insn));
                }
                0b010101 => {
                    return Err(ArmError::UndefinedInstruction(insn));
                }
                0b010110 => {
                    return Err(ArmError::UndefinedInstruction(insn));
                }
                0b010111 => {
                    // CRC32CX
                    crc32c(self.get_w(rn) as u64, operand2, 64)
                }
                _ => return Err(ArmError::UndefinedInstruction(insn)),
            };

            self.set_x(rd, result);
        } else {
            let operand1 = self.get_w(rn);
            let operand2 = self.get_w(rm);

            let result = match opcode {
                0b000010 => {
                    // UDIV
                    if operand2 == 0 {
                        0
                    } else {
                        operand1 / operand2
                    }
                }
                0b000011 => {
                    // SDIV
                    if operand2 == 0 {
                        0
                    } else {
                        (operand1 as i32).wrapping_div(operand2 as i32) as u32
                    }
                }
                0b001000 => {
                    // LSLV
                    let shift = (operand2 & 0x1F) as u32;
                    operand1 << shift
                }
                0b001001 => {
                    // LSRV
                    let shift = (operand2 & 0x1F) as u32;
                    operand1 >> shift
                }
                0b001010 => {
                    // ASRV
                    let shift = (operand2 & 0x1F) as u32;
                    ((operand1 as i32) >> shift) as u32
                }
                0b001011 => {
                    // RORV
                    let shift = (operand2 & 0x1F) as u32;
                    operand1.rotate_right(shift)
                }
                0b010000 => {
                    // CRC32B
                    crc32(operand1 as u64, operand2 as u8 as u64, 8) as u32
                }
                0b010001 => {
                    // CRC32H
                    crc32(operand1 as u64, operand2 as u16 as u64, 16) as u32
                }
                0b010010 => {
                    // CRC32W
                    crc32(operand1 as u64, operand2 as u64, 32) as u32
                }
                0b010100 => {
                    // CRC32CB
                    crc32c(operand1 as u64, operand2 as u8 as u64, 8) as u32
                }
                0b010101 => {
                    // CRC32CH
                    crc32c(operand1 as u64, operand2 as u16 as u64, 16) as u32
                }
                0b010110 => {
                    // CRC32CW
                    crc32c(operand1 as u64, operand2 as u64, 32) as u32
                }
                _ => return Err(ArmError::UndefinedInstruction(insn)),
            };

            self.set_w(rd, result);
        }

        Ok(CpuExit::Continue)
    }

    pub(crate) fn exec_dp_3src(&mut self, insn: u32) -> Result<CpuExit, ArmError> {
        let sf = (insn >> 31) & 1;
        let op54 = (insn >> 29) & 0x3;
        let op31 = (insn >> 21) & 0x7;
        let rm = ((insn >> 16) & 0x1F) as u8;
        let o0 = (insn >> 15) & 1;
        let ra = ((insn >> 10) & 0x1F) as u8;
        let rn = ((insn >> 5) & 0x1F) as u8;
        let rd = (insn & 0x1F) as u8;

        if op54 != 0 {
            return Err(ArmError::UndefinedInstruction(insn));
        }

        if sf != 0 {
            // 64-bit
            let operand1 = self.get_x(rn);
            let operand2 = self.get_x(rm);
            let addend = self.get_x(ra);

            let result = match (op31, o0) {
                (0b000, 0) => {
                    // MADD
                    addend.wrapping_add(operand1.wrapping_mul(operand2))
                }
                (0b000, 1) => {
                    // MSUB
                    addend.wrapping_sub(operand1.wrapping_mul(operand2))
                }
                (0b001, 0) => {
                    // SMADDL
                    let p = (operand1 as i32 as i64).wrapping_mul(operand2 as i32 as i64);
                    (addend as i64).wrapping_add(p) as u64
                }
                (0b001, 1) => {
                    // SMSUBL
                    let p = (operand1 as i32 as i64).wrapping_mul(operand2 as i32 as i64);
                    (addend as i64).wrapping_sub(p) as u64
                }
                (0b010, 0) => {
                    // SMULH
                    let a = operand1 as i64 as i128;
                    let b = operand2 as i64 as i128;
                    ((a * b) >> 64) as u64
                }
                (0b101, 0) => {
                    // UMADDL
                    let p = (operand1 as u32 as u64).wrapping_mul(operand2 as u32 as u64);
                    addend.wrapping_add(p)
                }
                (0b101, 1) => {
                    // UMSUBL
                    let p = (operand1 as u32 as u64).wrapping_mul(operand2 as u32 as u64);
                    addend.wrapping_sub(p)
                }
                (0b110, 0) => {
                    // UMULH
                    let a = operand1 as u128;
                    let b = operand2 as u128;
                    ((a * b) >> 64) as u64
                }
                _ => return Err(ArmError::UndefinedInstruction(insn)),
            };

            self.set_x(rd, result);
        } else {
            // 32-bit
            let operand1 = self.get_w(rn);
            let operand2 = self.get_w(rm);
            let addend = self.get_w(ra);

            let result = match (op31, o0) {
                (0b000, 0) => {
                    // MADD
                    addend.wrapping_add(operand1.wrapping_mul(operand2))
                }
                (0b000, 1) => {
                    // MSUB
                    addend.wrapping_sub(operand1.wrapping_mul(operand2))
                }
                _ => return Err(ArmError::UndefinedInstruction(insn)),
            };

            self.set_w(rd, result);
        }

        Ok(CpuExit::Continue)
    }
}
