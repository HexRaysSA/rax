use super::*;

impl Aarch64Decoder {
    pub(super) fn scalar_fp_size(ptype: u32) -> Option<FpRegSize> {
        match ptype {
            0b00 => Some(FpRegSize::S),
            0b01 => Some(FpRegSize::D),
            0b11 => Some(FpRegSize::H),
            _ => None,
        }
    }

    /// Decode the ten FMOV forms between a general-purpose and an FP register.
    ///
    /// Only sf, type, rmode and opcode select a form, so the remaining fields
    /// are matched exactly. Other combinations are conversions, FJCVTZS or
    /// unallocated. Register 31 is WZR or XZR. The upper-half forms carry the
    /// D element and its index in the same operands as INS and UMOV.
    pub(super) fn decode_fp_general_move(raw: u32) -> Option<DecodedInsn> {
        let rn = ((raw >> 5) & 0x1F) as u8;
        let rd = (raw & 0x1F) as u8;
        let general = |num, is_64bit| Operand::Reg(Register::with_zr(num, is_64bit));
        let fp_reg = |num, size| Operand::FpReg(FpRegister { num, size });

        let (destination, source, upper_half) = match raw & 0xFFFF_FC00 {
            0x1E26_0000 => (general(rd, false), fp_reg(rn, FpRegSize::S), false),
            0x1E27_0000 => (fp_reg(rd, FpRegSize::S), general(rn, false), false),
            0x9E66_0000 => (general(rd, true), fp_reg(rn, FpRegSize::D), false),
            0x9E67_0000 => (fp_reg(rd, FpRegSize::D), general(rn, true), false),
            0x9EAE_0000 => (general(rd, true), fp_reg(rn, FpRegSize::D), true),
            0x9EAF_0000 => (fp_reg(rd, FpRegSize::Q), general(rn, true), true),
            0x1EE6_0000 => (general(rd, false), fp_reg(rn, FpRegSize::H), false),
            0x1EE7_0000 => (fp_reg(rd, FpRegSize::H), general(rn, false), false),
            0x9EE6_0000 => (general(rd, true), fp_reg(rn, FpRegSize::H), false),
            0x9EE7_0000 => (fp_reg(rd, FpRegSize::H), general(rn, true), false),
            _ => return None,
        };

        let insn = DecodedInsn::new(Mnemonic::FMOV, ExecutionState::Aarch64, raw, 4)
            .with_operand(destination)
            .with_operand(source);
        Some(if upper_half {
            insn.with_operand(Operand::Imm(Immediate::new(1)))
        } else {
            insn
        })
    }

    pub(super) fn decode_scalar_fp(raw: u32) -> Result<DecodedInsn, DecodeError> {
        // Bit 21 == 0 encodes conversion between floating-point and fixed-point
        // (SCVTF/UCVTF/FCVTZS/FCVTZU with #fbits). It is never scalar FMOV
        // (register) (which has bit 21 == 1 and bits [15:10] == 0b10000). Leave
        // for direct execution / fallback instead of misdecoding as FMOV. The
        // caller has already refused bit 29 == 1.
        if (raw >> 21) & 1 == 0 {
            return Ok(DecodedInsn::new(
                Mnemonic::UNKNOWN,
                ExecutionState::Aarch64,
                raw,
                4,
            ));
        }

        // Scalar FP immediate (FMOV #imm). The decoder has no FP-immediate
        // operand representation, so leave valid forms for the interpreter
        // instead of emitting an FMOV that the lifter treats as register-source.
        if (raw >> 10) & 0x7 == 0b100 && (raw >> 5) & 0x1F == 0 {
            return Self::decode_scalar_fp_immediate(raw);
        }

        if (raw >> 10) & 0x3 == 0b10 {
            return Self::decode_scalar_fp_2source(raw);
        }

        if (raw >> 10) & 0x1F == 0b10000 {
            return Self::decode_scalar_fp_1source(raw);
        }

        if (raw >> 14) & 0x3 == 0 && (raw >> 10) & 0xF == 0b1000 && (raw & 0x7) == 0 {
            return Self::decode_scalar_fp_compare(raw);
        }

        if (raw >> 10) & 0x3 == 0b01 {
            return Self::decode_scalar_fp_cond_compare(raw);
        }

        if (raw >> 10) & 0x3 == 0b11 {
            return Self::decode_scalar_fp_cond_select(raw);
        }

        Ok(DecodedInsn::new(
            Mnemonic::UNKNOWN,
            ExecutionState::Aarch64,
            raw,
            4,
        ))
    }

    fn decode_scalar_fp_immediate(raw: u32) -> Result<DecodedInsn, DecodeError> {
        let ptype = (raw >> 22) & 0x3;
        let mnemonic = if Self::scalar_fp_size(ptype).is_some() {
            Mnemonic::UNKNOWN
        } else {
            Mnemonic::UNDEFINED
        };
        Ok(DecodedInsn::new(mnemonic, ExecutionState::Aarch64, raw, 4))
    }

    fn decode_scalar_fp_1source(raw: u32) -> Result<DecodedInsn, DecodeError> {
        let ptype = (raw >> 22) & 0x3;
        let rn = ((raw >> 5) & 0x1F) as u8;
        let rd = (raw & 0x1F) as u8;
        let opc6 = (raw >> 15) & 0x3F;

        let Some(fp_size) = Self::scalar_fp_size(ptype) else {
            return Ok(DecodedInsn::new(
                Mnemonic::UNDEFINED,
                ExecutionState::Aarch64,
                raw,
                4,
            ));
        };
        let fp_reg = |num, size| Operand::FpReg(FpRegister { num, size });

        let mnemonic = match opc6 {
            0b000000 => Mnemonic::FMOV,
            0b000001 => Mnemonic::FABS,
            0b000010 => Mnemonic::FNEG,
            0b000011 => Mnemonic::FSQRT,
            0b000100 | 0b000101 | 0b000111 => Mnemonic::FCVT,
            0b001000 => Mnemonic::FRINTN,
            0b001001 => Mnemonic::FRINTP,
            0b001010 => Mnemonic::FRINTM,
            0b001011 => Mnemonic::FRINTZ,
            0b001100 => Mnemonic::FRINTA,
            0b001110 => Mnemonic::FRINTX,
            0b001111 => Mnemonic::FRINTI,
            _ => Mnemonic::UNKNOWN,
        };

        if mnemonic == Mnemonic::UNKNOWN {
            return Ok(DecodedInsn::new(mnemonic, ExecutionState::Aarch64, raw, 4));
        }

        if mnemonic == Mnemonic::FCVT {
            let dst_size = match opc6 & 0b11 {
                0b00 => FpRegSize::S,
                0b01 => FpRegSize::D,
                0b11 => FpRegSize::H,
                _ => {
                    return Ok(DecodedInsn::new(
                        Mnemonic::UNDEFINED,
                        ExecutionState::Aarch64,
                        raw,
                        4,
                    ));
                }
            };
            if dst_size == fp_size {
                return Ok(DecodedInsn::new(
                    Mnemonic::UNDEFINED,
                    ExecutionState::Aarch64,
                    raw,
                    4,
                ));
            }
            return Ok(DecodedInsn::new(mnemonic, ExecutionState::Aarch64, raw, 4)
                .with_operand(fp_reg(rd, dst_size))
                .with_operand(fp_reg(rn, fp_size)));
        }

        Ok(DecodedInsn::new(mnemonic, ExecutionState::Aarch64, raw, 4)
            .with_operand(fp_reg(rd, fp_size))
            .with_operand(fp_reg(rn, fp_size)))
    }

    fn decode_scalar_fp_2source(raw: u32) -> Result<DecodedInsn, DecodeError> {
        let ptype = (raw >> 22) & 0x3;
        let rm = ((raw >> 16) & 0x1F) as u8;
        let rn = ((raw >> 5) & 0x1F) as u8;
        let rd = (raw & 0x1F) as u8;
        let Some(fp_size) = Self::scalar_fp_size(ptype) else {
            return Ok(DecodedInsn::new(
                Mnemonic::UNDEFINED,
                ExecutionState::Aarch64,
                raw,
                4,
            ));
        };
        let fp_reg = |num, size| Operand::FpReg(FpRegister { num, size });

        let mnemonic = match (raw >> 12) & 0xF {
            0b0000 => Mnemonic::FMUL,
            0b0001 => Mnemonic::FDIV,
            0b0010 => Mnemonic::FADD,
            0b0011 => Mnemonic::FSUB,
            0b0100 => Mnemonic::FMAX,
            0b0101 => Mnemonic::FMIN,
            0b0110 => Mnemonic::FMAXNM,
            0b0111 => Mnemonic::FMINNM,
            0b1000 => Mnemonic::FNMUL,
            _ => Mnemonic::UNKNOWN,
        };

        if mnemonic == Mnemonic::UNKNOWN {
            return Ok(DecodedInsn::new(mnemonic, ExecutionState::Aarch64, raw, 4));
        }

        Ok(DecodedInsn::new(mnemonic, ExecutionState::Aarch64, raw, 4)
            .with_operand(fp_reg(rd, fp_size))
            .with_operand(fp_reg(rn, fp_size))
            .with_operand(fp_reg(rm, fp_size)))
    }

    fn decode_scalar_fp_compare(raw: u32) -> Result<DecodedInsn, DecodeError> {
        let ptype = (raw >> 22) & 0x3;
        let rm = ((raw >> 16) & 0x1F) as u8;
        let rn = ((raw >> 5) & 0x1F) as u8;

        let Some(fp_size) = Self::scalar_fp_size(ptype) else {
            return Ok(DecodedInsn::new(
                Mnemonic::UNDEFINED,
                ExecutionState::Aarch64,
                raw,
                4,
            ));
        };

        let fp_reg = |num| Operand::FpReg(FpRegister { num, size: fp_size });
        let mnemonic = if (raw >> 4) & 1 == 1 {
            Mnemonic::FCMPE
        } else {
            Mnemonic::FCMP
        };

        let mut insn =
            DecodedInsn::new(mnemonic, ExecutionState::Aarch64, raw, 4).with_operand(fp_reg(rn));
        if (raw & 0x8) == 0 {
            insn = insn.with_operand(fp_reg(rm));
        }
        Ok(insn)
    }

    fn decode_scalar_fp_cond_compare(raw: u32) -> Result<DecodedInsn, DecodeError> {
        let ptype = (raw >> 22) & 0x3;
        let mnemonic = if Self::scalar_fp_size(ptype).is_some() {
            // FCCMP/FCCMPE need condition-false NZCV semantics in SMIR. Until
            // that is modeled, do not emit an actionable compare instruction.
            Mnemonic::UNKNOWN
        } else {
            Mnemonic::UNDEFINED
        };
        Ok(DecodedInsn::new(mnemonic, ExecutionState::Aarch64, raw, 4))
    }

    fn decode_scalar_fp_cond_select(raw: u32) -> Result<DecodedInsn, DecodeError> {
        let ptype = (raw >> 22) & 0x3;
        let rm = ((raw >> 16) & 0x1F) as u8;
        let cond = ((raw >> 12) & 0xF) as u8;
        let rn = ((raw >> 5) & 0x1F) as u8;
        let rd = (raw & 0x1F) as u8;

        let Some(fp_size) = Self::scalar_fp_size(ptype) else {
            return Ok(DecodedInsn::new(
                Mnemonic::UNDEFINED,
                ExecutionState::Aarch64,
                raw,
                4,
            ));
        };
        let fp_reg = |num| Operand::FpReg(FpRegister { num, size: fp_size });

        Ok(
            DecodedInsn::new(Mnemonic::FCSEL, ExecutionState::Aarch64, raw, 4)
                .with_operand(fp_reg(rd))
                .with_operand(fp_reg(rn))
                .with_operand(fp_reg(rm))
                .with_operand(Operand::Cond(Condition::from_bits(cond))),
        )
    }
}
