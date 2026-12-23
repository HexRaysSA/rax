use super::*;

impl Aarch64Decoder {
    pub(super) fn decode_dp_reg(raw: u32) -> Result<DecodedInsn, DecodeError> {
        let op0 = (raw >> 30) & 1;
        let op1 = (raw >> 28) & 1;
        let op2 = (raw >> 21) & 0xF;

        if op1 == 0 {
            // Logical shifted register, add/sub shifted register, add/sub extended register
            // Logical: op2 = 0xxx (bit 24 = 0)
            // Add/sub shifted: op2 = 1xx0 (bit 24 = 1, bit 21 = 0)
            // Add/sub extended: op2 = 1xx1 (bit 24 = 1, bit 21 = 1)
            if (op2 & 0x8) == 0x0 {
                Self::decode_logical_shifted_reg(raw)
            } else if (op2 & 0x9) == 0x8 {
                Self::decode_add_sub_shifted_reg(raw)
            } else if op2 == 0b1001 {
                Self::decode_add_sub_extended_reg(raw)
            } else {
                Ok(DecodedInsn::new(
                    Mnemonic::UNKNOWN,
                    ExecutionState::Aarch64,
                    raw,
                    4,
                ))
            }
        } else {
            // Data processing (3 source), data processing (2 source), etc.
            if op2 == 0b0110 {
                if op0 == 0 {
                    Self::decode_dp_2_source(raw)
                } else {
                    Self::decode_dp_1_source(raw)
                }
            } else if op2 == 0b0000 && (raw >> 10) & 0x3F == 0 {
                // Add/sub with carry. RMIF, SETF8 and SETF16 have other values in
                // bits [15:10].
                Self::decode_add_sub_carry(raw)
            } else if op2 == 0b0010 {
                // Conditional compare
                Self::decode_cond_compare(raw)
            } else if op2 == 0b0100 {
                // Conditional select
                Self::decode_cond_select(raw)
            } else if op2 & 0x8 == 0x8 {
                // Data processing (3 source)
                Self::decode_dp_3_source(raw)
            } else {
                Ok(DecodedInsn::new(
                    Mnemonic::UNKNOWN,
                    ExecutionState::Aarch64,
                    raw,
                    4,
                ))
            }
        }
    }

    fn decode_logical_shifted_reg(raw: u32) -> Result<DecodedInsn, DecodeError> {
        let sf = (raw >> 31) & 1;
        let opc = (raw >> 29) & 0x3;
        let shift = ShiftType::from_bits(((raw >> 22) & 0x3) as u8);
        let n = (raw >> 21) & 1;
        let rm = ((raw >> 16) & 0x1F) as u8;
        let imm6 = ((raw >> 10) & 0x3F) as u8;
        let rn = ((raw >> 5) & 0x1F) as u8;
        let rd = (raw & 0x1F) as u8;

        let is_64bit = sf == 1;

        // For 32-bit, imm6 must be < 32
        if !is_64bit && imm6 >= 32 {
            return Ok(DecodedInsn::new(
                Mnemonic::UNDEFINED,
                ExecutionState::Aarch64,
                raw,
                4,
            ));
        }

        let mnemonic = match (opc, n) {
            (0b00, 0) => Mnemonic::AND,
            (0b00, 1) => Mnemonic::BIC,
            (0b01, 0) => Mnemonic::ORR,
            (0b01, 1) => Mnemonic::ORN,
            (0b10, 0) => Mnemonic::EOR,
            (0b10, 1) => Mnemonic::EON,
            (0b11, 0) => Mnemonic::ANDS,
            (0b11, 1) => Mnemonic::BICS,
            _ => unreachable!(),
        };

        // Check for aliases
        // MOV is ORR with Rn = XZR/WZR and shift = 0
        // MVN is ORN with Rn = XZR/WZR
        // TST is ANDS with Rd = XZR/WZR
        let (mnemonic, skip_rn, skip_rd) =
            if opc == 0b01 && n == 0 && rn == 31 && shift == ShiftType::LSL && imm6 == 0 {
                (Mnemonic::MOV, true, false)
            } else if opc == 0b01 && n == 1 && rn == 31 {
                (Mnemonic::MVN, true, false)
            } else if opc == 0b11 && n == 0 && rd == 31 {
                (Mnemonic::TST, false, true)
            } else {
                (mnemonic, false, false)
            };

        let mut insn = DecodedInsn::new(mnemonic, ExecutionState::Aarch64, raw, 4);

        if opc == 0b11 {
            insn.sets_flags = true;
        }

        if !skip_rd {
            insn = insn.with_operand(Operand::Reg(Register::with_zr(rd, is_64bit)));
        }

        if !skip_rn {
            insn = insn.with_operand(Operand::Reg(Register::with_zr(rn, is_64bit)));
        }

        if imm6 == 0 && shift == ShiftType::LSL {
            insn = insn.with_operand(Operand::Reg(Register::with_zr(rm, is_64bit)));
        } else {
            insn = insn.with_operand(Operand::ShiftedReg(ShiftedRegister::new(
                Register::with_zr(rm, is_64bit),
                shift,
                imm6,
            )));
        }

        Ok(insn)
    }

    fn decode_add_sub_shifted_reg(raw: u32) -> Result<DecodedInsn, DecodeError> {
        let sf = (raw >> 31) & 1;
        let op = (raw >> 30) & 1;
        let s = (raw >> 29) & 1;
        let shift = ShiftType::from_bits(((raw >> 22) & 0x3) as u8);
        let rm = ((raw >> 16) & 0x1F) as u8;
        let imm6 = ((raw >> 10) & 0x3F) as u8;
        let rn = ((raw >> 5) & 0x1F) as u8;
        let rd = (raw & 0x1F) as u8;

        let is_64bit = sf == 1;

        // ROR is not allowed
        if shift == ShiftType::ROR {
            return Ok(DecodedInsn::new(
                Mnemonic::UNDEFINED,
                ExecutionState::Aarch64,
                raw,
                4,
            ));
        }

        // For 32-bit, imm6 must be < 32
        if !is_64bit && imm6 >= 32 {
            return Ok(DecodedInsn::new(
                Mnemonic::UNDEFINED,
                ExecutionState::Aarch64,
                raw,
                4,
            ));
        }

        let mnemonic = match (op, s) {
            (0, 0) => Mnemonic::ADD,
            (0, 1) => Mnemonic::ADDS,
            (1, 0) => Mnemonic::SUB,
            (1, 1) => Mnemonic::SUBS,
            _ => unreachable!(),
        };

        // Check for aliases
        // NEG is SUB with Rn = XZR/WZR
        // NEGS is SUBS with Rn = XZR/WZR
        // CMP is SUBS with Rd = XZR/WZR
        // CMN is ADDS with Rd = XZR/WZR
        let (mnemonic, skip_rn, skip_rd) = if s == 1 && rd == 31 {
            if op == 0 {
                (Mnemonic::CMN, false, true)
            } else {
                (Mnemonic::CMP, false, true)
            }
        } else if op == 1 && rn == 31 {
            if s == 0 {
                (Mnemonic::NEG, true, false)
            } else {
                (Mnemonic::NEGS, true, false)
            }
        } else {
            (mnemonic, false, false)
        };

        let mut insn = DecodedInsn::new(mnemonic, ExecutionState::Aarch64, raw, 4);

        if s == 1 {
            insn.sets_flags = true;
        }

        if !skip_rd {
            insn = insn.with_operand(Operand::Reg(Register::with_zr(rd, is_64bit)));
        }

        if !skip_rn {
            insn = insn.with_operand(Operand::Reg(Register::with_zr(rn, is_64bit)));
        }

        if imm6 == 0 && shift == ShiftType::LSL {
            insn = insn.with_operand(Operand::Reg(Register::with_zr(rm, is_64bit)));
        } else {
            insn = insn.with_operand(Operand::ShiftedReg(ShiftedRegister::new(
                Register::with_zr(rm, is_64bit),
                shift,
                imm6,
            )));
        }

        Ok(insn)
    }

    fn decode_add_sub_extended_reg(raw: u32) -> Result<DecodedInsn, DecodeError> {
        let sf = (raw >> 31) & 1;
        let op = (raw >> 30) & 1;
        let s = (raw >> 29) & 1;
        let rm = ((raw >> 16) & 0x1F) as u8;
        let option = ((raw >> 13) & 0x7) as u8;
        let imm3 = ((raw >> 10) & 0x7) as u8;
        let rn = ((raw >> 5) & 0x1F) as u8;
        let rd = (raw & 0x1F) as u8;

        let is_64bit = sf == 1;

        // imm3 must be <= 4
        if imm3 > 4 {
            return Ok(DecodedInsn::new(
                Mnemonic::UNDEFINED,
                ExecutionState::Aarch64,
                raw,
                4,
            ));
        }

        let mnemonic = match (op, s) {
            (0, 0) => Mnemonic::ADD,
            (0, 1) => Mnemonic::ADDS,
            (1, 0) => Mnemonic::SUB,
            (1, 1) => Mnemonic::SUBS,
            _ => unreachable!(),
        };

        // Check for CMP/CMN aliases
        let (mnemonic, skip_rd) = if s == 1 && rd == 31 {
            if op == 0 {
                (Mnemonic::CMN, true)
            } else {
                (Mnemonic::CMP, true)
            }
        } else {
            (mnemonic, false)
        };

        let extend_type = ExtendType::from_bits(option);
        let rm_is_64bit = option & 0x3 == 0x3;

        let mut insn = DecodedInsn::new(mnemonic, ExecutionState::Aarch64, raw, 4);

        if s == 1 {
            insn.sets_flags = true;
        }

        if !skip_rd {
            insn = insn.with_operand(Operand::Reg(Register::with_sp(rd, is_64bit)));
        }

        insn = insn.with_operand(Operand::Reg(Register::with_sp(rn, is_64bit)));
        insn = insn.with_operand(Operand::ExtendedReg(ExtendedRegister::new(
            Register::with_zr(rm, rm_is_64bit),
            extend_type,
            imm3,
        )));

        Ok(insn)
    }

    fn decode_add_sub_carry(raw: u32) -> Result<DecodedInsn, DecodeError> {
        let sf = (raw >> 31) & 1;
        let op = (raw >> 30) & 1;
        let s = (raw >> 29) & 1;
        let rm = ((raw >> 16) & 0x1F) as u8;
        let rn = ((raw >> 5) & 0x1F) as u8;
        let rd = (raw & 0x1F) as u8;

        let is_64bit = sf == 1;

        let mnemonic = match (op, s) {
            (0, 0) => Mnemonic::ADC,
            (0, 1) => Mnemonic::ADCS,
            (1, 0) => Mnemonic::SBC,
            (1, 1) => Mnemonic::SBCS,
            _ => unreachable!(),
        };

        let (mnemonic, skip_rn) = if op == 1 && rn == 31 {
            if s == 0 {
                (Mnemonic::NGC, true)
            } else {
                (Mnemonic::NGCS, true)
            }
        } else {
            (mnemonic, false)
        };

        let mut insn = DecodedInsn::new(mnemonic, ExecutionState::Aarch64, raw, 4);

        if s == 1 {
            insn.sets_flags = true;
        }

        insn = insn.with_operand(Operand::Reg(Register::with_zr(rd, is_64bit)));

        if !skip_rn {
            insn = insn.with_operand(Operand::Reg(Register::with_zr(rn, is_64bit)));
        }
        insn = insn.with_operand(Operand::Reg(Register::with_zr(rm, is_64bit)));

        Ok(insn)
    }

    fn decode_cond_compare(raw: u32) -> Result<DecodedInsn, DecodeError> {
        let sf = (raw >> 31) & 1;
        let op = (raw >> 30) & 1;
        let s = (raw >> 29) & 1;
        let o2 = (raw >> 10) & 1;
        let o3 = (raw >> 4) & 1;
        let rm_or_imm = ((raw >> 16) & 0x1F) as u8;
        let cond = ((raw >> 12) & 0xF) as u8;
        let rn = ((raw >> 5) & 0x1F) as u8;
        let nzcv = (raw & 0xF) as u8;
        let is_imm = (raw >> 11) & 1 == 1;

        if s == 0 || o2 != 0 || o3 != 0 {
            return Ok(DecodedInsn::new(
                Mnemonic::UNDEFINED,
                ExecutionState::Aarch64,
                raw,
                4,
            ));
        }

        let is_64bit = sf == 1;
        let mnemonic = if op == 0 {
            Mnemonic::CCMN
        } else {
            Mnemonic::CCMP
        };

        let mut insn = DecodedInsn::new(mnemonic, ExecutionState::Aarch64, raw, 4)
            .with_operand(Operand::Reg(Register::with_zr(rn, is_64bit)));

        if is_imm {
            insn = insn.with_operand(Operand::Imm(Immediate::new(rm_or_imm as i64)));
        } else {
            insn = insn.with_operand(Operand::Reg(Register::with_zr(rm_or_imm, is_64bit)));
        }

        insn = insn.with_operand(Operand::Imm(Immediate::new(nzcv as i64)));
        insn = insn.with_operand(Operand::Cond(Condition::from_bits(cond)));

        Ok(insn)
    }

    fn decode_dp_2_source(raw: u32) -> Result<DecodedInsn, DecodeError> {
        let sf = (raw >> 31) & 1;
        let s = (raw >> 29) & 1;
        let rm = ((raw >> 16) & 0x1F) as u8;
        let opcode = (raw >> 10) & 0x3F;
        let rn = ((raw >> 5) & 0x1F) as u8;
        let rd = (raw & 0x1F) as u8;

        if s != 0 && !(sf == 1 && opcode == 0b000000) {
            return Ok(DecodedInsn::new(
                Mnemonic::UNDEFINED,
                ExecutionState::Aarch64,
                raw,
                4,
            ));
        }

        let is_64bit = sf == 1;

        let mnemonic = match opcode {
            0b000010 => Mnemonic::UDIV,
            0b000011 => Mnemonic::SDIV,
            0b001000 => Mnemonic::LSL,
            0b001001 => Mnemonic::LSR,
            0b001010 => Mnemonic::ASR,
            0b001011 => Mnemonic::ROR,
            // CRC32
            0b010000 if !is_64bit => Mnemonic::CRC32B,
            0b010001 if !is_64bit => Mnemonic::CRC32H,
            0b010010 if !is_64bit => Mnemonic::CRC32W,
            0b010011 if is_64bit => Mnemonic::CRC32X,
            0b010100 if !is_64bit => Mnemonic::CRC32CB,
            0b010101 if !is_64bit => Mnemonic::CRC32CH,
            0b010110 if !is_64bit => Mnemonic::CRC32CW,
            0b010111 if is_64bit => Mnemonic::CRC32CX,
            0b000000 if is_64bit && s == 0 => Mnemonic::SUBP,
            0b000000 if is_64bit && s == 1 => Mnemonic::SUBPS,
            0b000100 if is_64bit && s == 0 => Mnemonic::IRG,
            0b000101 if is_64bit && s == 0 => Mnemonic::GMI,
            // PAC
            0b001100 if is_64bit && s == 0 => Mnemonic::PACGA,
            _ => Mnemonic::UNKNOWN,
        };

        if matches!(
            mnemonic,
            Mnemonic::CRC32B
                | Mnemonic::CRC32H
                | Mnemonic::CRC32W
                | Mnemonic::CRC32X
                | Mnemonic::CRC32CB
                | Mnemonic::CRC32CH
                | Mnemonic::CRC32CW
                | Mnemonic::CRC32CX
        ) {
            let source_is_64bit = matches!(mnemonic, Mnemonic::CRC32X | Mnemonic::CRC32CX);
            return Ok(DecodedInsn::new(mnemonic, ExecutionState::Aarch64, raw, 4)
                .with_operand(Operand::Reg(Register::with_zr(rd, false)))
                .with_operand(Operand::Reg(Register::with_zr(rn, false)))
                .with_operand(Operand::Reg(Register::with_zr(rm, source_is_64bit))));
        }

        if matches!(mnemonic, Mnemonic::SUBP | Mnemonic::SUBPS) {
            let mut insn = DecodedInsn::new(mnemonic, ExecutionState::Aarch64, raw, 4)
                .with_operand(Operand::Reg(Register::with_zr(rd, true)))
                .with_operand(Operand::Reg(Register::with_sp(rn, true)))
                .with_operand(Operand::Reg(Register::with_sp(rm, true)));
            if mnemonic == Mnemonic::SUBPS {
                insn.sets_flags = true;
            }
            return Ok(insn);
        }

        if mnemonic == Mnemonic::IRG {
            return Ok(DecodedInsn::new(mnemonic, ExecutionState::Aarch64, raw, 4)
                .with_operand(Operand::Reg(Register::with_sp(rd, true)))
                .with_operand(Operand::Reg(Register::with_sp(rn, true)))
                .with_operand(Operand::Reg(Register::with_zr(rm, true))));
        }

        if mnemonic == Mnemonic::GMI {
            return Ok(DecodedInsn::new(mnemonic, ExecutionState::Aarch64, raw, 4)
                .with_operand(Operand::Reg(Register::with_zr(rd, true)))
                .with_operand(Operand::Reg(Register::with_sp(rn, true)))
                .with_operand(Operand::Reg(Register::with_zr(rm, true))));
        }

        if mnemonic == Mnemonic::PACGA {
            return Ok(DecodedInsn::new(mnemonic, ExecutionState::Aarch64, raw, 4)
                .with_operand(Operand::Reg(Register::with_zr(rd, true)))
                .with_operand(Operand::Reg(Register::with_zr(rn, true)))
                .with_operand(Operand::Reg(Register::with_sp(rm, true))));
        }

        Ok(DecodedInsn::new(mnemonic, ExecutionState::Aarch64, raw, 4)
            .with_operand(Operand::Reg(Register::with_zr(rd, is_64bit)))
            .with_operand(Operand::Reg(Register::with_zr(rn, is_64bit)))
            .with_operand(Operand::Reg(Register::with_zr(rm, is_64bit))))
    }

    fn decode_dp_1_source(raw: u32) -> Result<DecodedInsn, DecodeError> {
        let sf = (raw >> 31) & 1;
        let s = (raw >> 29) & 1;
        let opcode2 = (raw >> 16) & 0x1F;
        let opcode = (raw >> 10) & 0x3F;
        let rn = ((raw >> 5) & 0x1F) as u8;
        let rd = (raw & 0x1F) as u8;

        if s != 0 {
            return Ok(DecodedInsn::new(
                Mnemonic::UNDEFINED,
                ExecutionState::Aarch64,
                raw,
                4,
            ));
        }

        if sf == 1 && opcode2 == 0b00001 {
            let mnemonic = match opcode {
                0b000000 => Mnemonic::PACIA,
                0b000001 => Mnemonic::PACIB,
                0b000010 => Mnemonic::PACDA,
                0b000011 => Mnemonic::PACDB,
                0b000100 => Mnemonic::AUTIA,
                0b000101 => Mnemonic::AUTIB,
                0b000110 => Mnemonic::AUTDA,
                0b000111 => Mnemonic::AUTDB,
                0b001000 => Mnemonic::PACIZA,
                0b001001 => Mnemonic::PACIZB,
                0b001010 => Mnemonic::PACDZA,
                0b001011 => Mnemonic::PACDZB,
                0b001100 => Mnemonic::AUTIZA,
                0b001101 => Mnemonic::AUTIZB,
                0b001110 => Mnemonic::AUTDZA,
                0b001111 => Mnemonic::AUTDZB,
                0b010000 => Mnemonic::XPACI,
                0b010001 => Mnemonic::XPACD,
                _ => Mnemonic::UNDEFINED,
            };

            if mnemonic == Mnemonic::UNDEFINED {
                return Ok(DecodedInsn::new(mnemonic, ExecutionState::Aarch64, raw, 4));
            }

            let mut insn = DecodedInsn::new(mnemonic, ExecutionState::Aarch64, raw, 4)
                .with_operand(Operand::Reg(Register::with_zr(rd, true)));
            if opcode <= 0b000111 {
                insn = insn.with_operand(Operand::Reg(Register::with_sp(rn, true)));
            } else if rn != 31 {
                return Ok(DecodedInsn::new(
                    Mnemonic::UNDEFINED,
                    ExecutionState::Aarch64,
                    raw,
                    4,
                ));
            }
            return Ok(insn);
        }

        if opcode2 != 0 {
            return Ok(DecodedInsn::new(
                Mnemonic::UNKNOWN,
                ExecutionState::Aarch64,
                raw,
                4,
            ));
        }

        let is_64bit = sf == 1;
        let mnemonic = match opcode {
            0b000000 => Mnemonic::RBIT,
            0b000001 => Mnemonic::REV16,
            0b000010 if is_64bit => Mnemonic::REV32,
            0b000010 => Mnemonic::REV,
            0b000011 if is_64bit => Mnemonic::REV,
            0b000100 => Mnemonic::CLZ,
            0b000101 => Mnemonic::CLS,
            _ => Mnemonic::UNKNOWN,
        };

        Ok(DecodedInsn::new(mnemonic, ExecutionState::Aarch64, raw, 4)
            .with_operand(Operand::Reg(Register::with_zr(rd, is_64bit)))
            .with_operand(Operand::Reg(Register::with_zr(rn, is_64bit))))
    }

    fn decode_dp_3_source(raw: u32) -> Result<DecodedInsn, DecodeError> {
        let sf = (raw >> 31) & 1;
        let op54 = (raw >> 29) & 0x3;
        let op31 = (raw >> 21) & 0x7;
        let rm = ((raw >> 16) & 0x1F) as u8;
        let o0 = (raw >> 15) & 1;
        let ra = ((raw >> 10) & 0x1F) as u8;
        let rn = ((raw >> 5) & 0x1F) as u8;
        let rd = (raw & 0x1F) as u8;

        if op54 != 0 {
            return Ok(DecodedInsn::new(
                Mnemonic::UNDEFINED,
                ExecutionState::Aarch64,
                raw,
                4,
            ));
        }

        let is_64bit = sf == 1;

        let mnemonic = match (sf, op31, o0) {
            (_, 0b000, 0) => Mnemonic::MADD,
            (_, 0b000, 1) => Mnemonic::MSUB,
            (1, 0b001, 0) => Mnemonic::SMADDL,
            (1, 0b001, 1) => Mnemonic::SMSUBL,
            (1, 0b010, 0) => Mnemonic::SMULH,
            (1, 0b101, 0) => Mnemonic::UMADDL,
            (1, 0b101, 1) => Mnemonic::UMSUBL,
            (1, 0b110, 0) => Mnemonic::UMULH,
            _ => Mnemonic::UNDEFINED,
        };

        // Check for MUL/MNEG aliases
        // MUL is MADD with Ra = XZR
        // MNEG is MSUB with Ra = XZR
        let (mnemonic, skip_ra) = if matches!(mnemonic, Mnemonic::SMULH | Mnemonic::UMULH) {
            (mnemonic, true)
        } else if ra == 31 {
            match mnemonic {
                Mnemonic::MADD => (Mnemonic::MUL, true),
                Mnemonic::MSUB => (Mnemonic::MNEG, true),
                Mnemonic::SMADDL => (Mnemonic::SMULL, true),
                Mnemonic::SMSUBL => (Mnemonic::SMNEGL, true),
                Mnemonic::UMADDL => (Mnemonic::UMULL, true),
                Mnemonic::UMSUBL => (Mnemonic::UMNEGL, true),
                _ => (mnemonic, false),
            }
        } else {
            (mnemonic, false)
        };

        let mut insn = DecodedInsn::new(mnemonic, ExecutionState::Aarch64, raw, 4)
            .with_operand(Operand::Reg(Register::with_zr(rd, is_64bit)));

        // For long multiplies, Rn and Rm are 32-bit
        let src_64bit = if matches!(
            mnemonic,
            Mnemonic::SMADDL
                | Mnemonic::SMSUBL
                | Mnemonic::UMADDL
                | Mnemonic::UMSUBL
                | Mnemonic::SMULL
                | Mnemonic::UMULL
                | Mnemonic::SMNEGL
                | Mnemonic::UMNEGL
        ) {
            false
        } else {
            is_64bit
        };

        insn = insn.with_operand(Operand::Reg(Register::with_zr(rn, src_64bit)));
        insn = insn.with_operand(Operand::Reg(Register::with_zr(rm, src_64bit)));

        if !skip_ra {
            insn = insn.with_operand(Operand::Reg(Register::with_zr(ra, is_64bit)));
        }

        Ok(insn)
    }
}
