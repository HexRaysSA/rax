use super::*;

impl Aarch64Decoder {
    pub(super) fn decode_branch_sys(raw: u32) -> Result<DecodedInsn, DecodeError> {
        let op0 = (raw >> 29) & 0x7;
        let op_bit25 = (raw >> 25) & 0x1; // Bit 25 distinguishes CBZ/CBNZ from TBZ/TBNZ

        match op0 {
            // Unconditional branch (immediate)
            0b000 | 0b100 => Self::decode_uncond_branch_imm(raw),
            // Compare and branch (bit 25 = 0) or Test and branch (bit 25 = 1)
            0b001 | 0b101 => {
                if op_bit25 == 0 {
                    Self::decode_compare_branch(raw)
                } else {
                    Self::decode_test_branch(raw)
                }
            }
            // Conditional branch (bit 25 = 0)
            0b010 if op_bit25 == 0 => Self::decode_cond_branch(raw),
            0b010 | 0b011 | 0b111 => Ok(DecodedInsn::new(
                Mnemonic::UNDEFINED,
                ExecutionState::Aarch64,
                raw,
                4,
            )),
            // System, exception, unconditional branch (register)
            0b110 => {
                // Check bits [31:24] for instruction type
                let top8 = (raw >> 24) & 0xFF;
                match top8 {
                    // Exception generating: 1101 0100 xxx = 0xD4
                    0xD4 => Self::decode_exception(raw),
                    // System: 1101 0101 00x = 0xD5 with bits [23:22] = 0
                    0xD5 if (raw >> 22) & 3 == 0 => Self::decode_system(raw),
                    // Unconditional branch (register): 1101 011x = 0xD6/0xD7
                    0xD6 | 0xD7 => Self::decode_uncond_branch_reg(raw),
                    _ => Ok(DecodedInsn::new(
                        Mnemonic::UNKNOWN,
                        ExecutionState::Aarch64,
                        raw,
                        4,
                    )),
                }
            }
            _ => Ok(DecodedInsn::new(
                Mnemonic::UNKNOWN,
                ExecutionState::Aarch64,
                raw,
                4,
            )),
        }
    }

    fn decode_uncond_branch_imm(raw: u32) -> Result<DecodedInsn, DecodeError> {
        let op = (raw >> 31) & 1;
        let imm26 = (raw & 0x3FFFFFF) as i64;

        // Sign extend 26-bit offset
        let offset = if imm26 & (1 << 25) != 0 {
            (imm26 | !0x3FFFFFF) << 2
        } else {
            imm26 << 2
        };

        let mnemonic = if op == 0 { Mnemonic::B } else { Mnemonic::BL };

        Ok(DecodedInsn::new(mnemonic, ExecutionState::Aarch64, raw, 4)
            .with_operand(Operand::Label(offset)))
    }

    fn decode_compare_branch(raw: u32) -> Result<DecodedInsn, DecodeError> {
        let sf = (raw >> 31) & 1;
        let op = (raw >> 24) & 1;
        let imm19 = ((raw >> 5) & 0x7FFFF) as i64;
        let rt = (raw & 0x1F) as u8;

        let is_64bit = sf == 1;

        // Sign extend 19-bit offset
        let offset = if imm19 & (1 << 18) != 0 {
            (imm19 | !0x7FFFF) << 2
        } else {
            imm19 << 2
        };

        let mnemonic = if op == 0 {
            Mnemonic::CBZ
        } else {
            Mnemonic::CBNZ
        };

        Ok(DecodedInsn::new(mnemonic, ExecutionState::Aarch64, raw, 4)
            .with_operand(Operand::Reg(Register::with_zr(rt, is_64bit)))
            .with_operand(Operand::Label(offset)))
    }

    fn decode_test_branch(raw: u32) -> Result<DecodedInsn, DecodeError> {
        let b5 = (raw >> 31) & 1;
        let op = (raw >> 24) & 1;
        let b40 = ((raw >> 19) & 0x1F) as u8;
        let imm14 = ((raw >> 5) & 0x3FFF) as i64;
        let rt = (raw & 0x1F) as u8;

        let bit_pos = (b5 << 5) as u8 | b40;
        let is_64bit = b5 == 1;

        // Sign extend 14-bit offset
        let offset = if imm14 & (1 << 13) != 0 {
            (imm14 | !0x3FFF) << 2
        } else {
            imm14 << 2
        };

        let mnemonic = if op == 0 {
            Mnemonic::TBZ
        } else {
            Mnemonic::TBNZ
        };

        Ok(DecodedInsn::new(mnemonic, ExecutionState::Aarch64, raw, 4)
            .with_operand(Operand::Reg(Register::with_zr(rt, is_64bit)))
            .with_operand(Operand::Imm(Immediate::new(bit_pos as i64)))
            .with_operand(Operand::Label(offset)))
    }

    fn decode_cond_branch(raw: u32) -> Result<DecodedInsn, DecodeError> {
        let o1 = (raw >> 24) & 1;
        let imm19 = ((raw >> 5) & 0x7FFFF) as i64;
        let o0 = (raw >> 4) & 1;
        let cond = (raw & 0xF) as u8;

        if o1 != 0 || o0 != 0 {
            return Ok(DecodedInsn::new(
                Mnemonic::UNDEFINED,
                ExecutionState::Aarch64,
                raw,
                4,
            ));
        }

        // Sign extend 19-bit offset
        let offset = if imm19 & (1 << 18) != 0 {
            (imm19 | !0x7FFFF) << 2
        } else {
            imm19 << 2
        };

        Ok(
            DecodedInsn::new(Mnemonic::BCC, ExecutionState::Aarch64, raw, 4)
                .with_cond(Condition::from_bits(cond))
                .with_operand(Operand::Label(offset)),
        )
    }

    fn decode_exception(raw: u32) -> Result<DecodedInsn, DecodeError> {
        let opc = (raw >> 21) & 0x7;
        let imm16 = ((raw >> 5) & 0xFFFF) as i64;
        let ll = raw & 0x3;

        let mnemonic = match (opc, ll) {
            (0b000, 0b01) => Mnemonic::SVC,
            (0b000, 0b10) => Mnemonic::HVC,
            (0b000, 0b11) => Mnemonic::SMC,
            (0b001, 0b00) => Mnemonic::BRK,
            (0b010, 0b00) => Mnemonic::HLT,
            (0b101, 0b01) => Mnemonic::UDF, // DCPS1
            (0b101, 0b10) => Mnemonic::UDF, // DCPS2
            (0b101, 0b11) => Mnemonic::UDF, // DCPS3
            _ => Mnemonic::UNDEFINED,
        };

        Ok(DecodedInsn::new(mnemonic, ExecutionState::Aarch64, raw, 4)
            .with_operand(Operand::Imm(Immediate::new(imm16))))
    }

    fn decode_system(raw: u32) -> Result<DecodedInsn, DecodeError> {
        let l = (raw >> 21) & 1;
        let op0 = (raw >> 19) & 0x3;
        let op1 = ((raw >> 16) & 0x7) as u8;
        let crn = ((raw >> 12) & 0xF) as u8;
        let crm = ((raw >> 8) & 0xF) as u8;
        let op2 = ((raw >> 5) & 0x7) as u8;
        let rt = (raw & 0x1F) as u8;

        // No hint, barrier, wait or PSTATE instruction has L = 1.
        if op0 == 0 && l == 1 {
            return Ok(DecodedInsn::new(
                Mnemonic::UNKNOWN,
                ExecutionState::Aarch64,
                raw,
                4,
            ));
        }

        // Flag manipulation system instructions.
        if op0 == 0 && op1 == 0 && crn == 4 && crm == 0 && rt == 31 {
            let mnemonic = match op2 {
                0b000 => Mnemonic::CFINV,
                0b001 => Mnemonic::XAFLAG,
                0b010 => Mnemonic::AXFLAG,
                _ => Mnemonic::UNDEFINED,
            };
            return Ok(DecodedInsn::new(mnemonic, ExecutionState::Aarch64, raw, 4));
        }

        // FEAT_WFxT: WFET/WFIT use Rt as the timeout register.
        if op0 == 0 && op1 == 3 && crn == 1 && crm == 0 && matches!(op2, 0b000 | 0b001) {
            let mnemonic = if op2 == 0 {
                Mnemonic::WFET
            } else {
                Mnemonic::WFIT
            };
            return Ok(DecodedInsn::new(mnemonic, ExecutionState::Aarch64, raw, 4)
                .with_operand(Operand::Reg(Register::with_zr(rt, true))));
        }

        // Hints: op0 = 0, op1 = 3, CRn = 2, Rt = 31
        if op0 == 0 && op1 == 3 && crn == 2 && rt == 31 {
            return Self::decode_hint_barrier(raw, op1, crm, op2, rt);
        }

        // Barriers: op0 = 0, op1 = 3, CRn = 3, Rt = 31
        if op0 == 0 && op1 == 3 && crn == 3 && rt == 31 {
            return Self::decode_barrier(raw, crm, op2);
        }

        // MSR/MRS (op0 >= 2)
        if op0 >= 2 {
            let sysreg = ((op0 as u16) << 14)
                | ((op1 as u16) << 11)
                | ((crn as u16) << 7)
                | ((crm as u16) << 3)
                | (op2 as u16);

            if l == 0 {
                // MSR
                Ok(
                    DecodedInsn::new(Mnemonic::MSR, ExecutionState::Aarch64, raw, 4)
                        .with_operand(Operand::SysReg(sysreg))
                        .with_operand(Operand::Reg(Register::with_zr(rt, true))),
                )
            } else {
                // MRS
                Ok(
                    DecodedInsn::new(Mnemonic::MRS, ExecutionState::Aarch64, raw, 4)
                        .with_operand(Operand::Reg(Register::with_zr(rt, true)))
                        .with_operand(Operand::SysReg(sysreg)),
                )
            }
        } else {
            Ok(DecodedInsn::new(
                Mnemonic::SYS,
                ExecutionState::Aarch64,
                raw,
                4,
            ))
        }
    }

    fn decode_barrier(raw: u32, crm: u8, op2: u8) -> Result<DecodedInsn, DecodeError> {
        let mnemonic = match op2 {
            0b010 => Mnemonic::CLREX,
            0b100 => Mnemonic::DSB,
            0b101 => Mnemonic::DMB,
            0b110 => Mnemonic::ISB,
            0b111 if crm == 0 => Mnemonic::SB,
            _ => Mnemonic::UNKNOWN,
        };

        Ok(DecodedInsn::new(mnemonic, ExecutionState::Aarch64, raw, 4)
            .with_operand(Operand::Barrier(BarrierOption::from_bits(crm))))
    }

    fn decode_hint_barrier(
        raw: u32,
        _op1: u8,
        crm: u8,
        op2: u8,
        rt: u8,
    ) -> Result<DecodedInsn, DecodeError> {
        // NOP, YIELD, WFE, WFI, SEV, SEVL, etc.
        if rt != 31 {
            return Ok(DecodedInsn::new(
                Mnemonic::UNDEFINED,
                ExecutionState::Aarch64,
                raw,
                4,
            ));
        }

        if let Some(mnemonic) = Self::pauth_hint_mnemonic((crm << 3) | op2) {
            return Ok(DecodedInsn::new(mnemonic, ExecutionState::Aarch64, raw, 4));
        }
        let mnemonic = match (crm, op2) {
            (0b0000, 0b000) => Mnemonic::NOP,
            (0b0000, 0b001) => Mnemonic::YIELD,
            (0b0000, 0b010) => Mnemonic::WFE,
            (0b0000, 0b011) => Mnemonic::WFI,
            (0b0000, 0b100) => Mnemonic::SEV,
            (0b0000, 0b101) => Mnemonic::SEVL,
            (0b0000, 0b110) => Mnemonic::DGH,
            (0b0010, 0b000) => Mnemonic::NOP, // ESB
            (0b0010, 0b001) => Mnemonic::NOP, // PSB CSYNC
            (0b0010, 0b010) => Mnemonic::NOP, // TSB CSYNC
            (0b0010, 0b100) => Mnemonic::NOP, // CSDB
            (0b0100, 0b000 | 0b010 | 0b100 | 0b110) => Mnemonic::BTI,
            _ => Mnemonic::HINT,
        };

        if mnemonic == Mnemonic::HINT {
            let imm = (crm << 3) | op2;
            Ok(DecodedInsn::new(mnemonic, ExecutionState::Aarch64, raw, 4)
                .with_operand(Operand::Imm(Immediate::new(imm as i64))))
        } else {
            Ok(DecodedInsn::new(mnemonic, ExecutionState::Aarch64, raw, 4))
        }
    }
}
