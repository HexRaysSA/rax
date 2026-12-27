use super::*;

impl Aarch64Decoder {
    pub(super) fn decode_dp_imm(raw: u32) -> Result<DecodedInsn, DecodeError> {
        let op0 = (raw >> 23) & 0x7;

        match op0 {
            // PC-rel addressing
            0b000 | 0b001 => Self::decode_pc_rel(raw),
            // Add/sub immediate
            0b010 => Self::decode_add_sub_imm(raw),
            // Add/sub immediate with tags
            0b011 => Self::decode_add_sub_imm_tags(raw),
            // Logical immediate
            0b100 => Self::decode_logical_imm(raw),
            // Move wide immediate
            0b101 => Self::decode_move_wide_imm(raw),
            // Bitfield
            0b110 => Self::decode_bitfield(raw),
            // Extract
            0b111 => Self::decode_extract(raw),
            _ => Ok(DecodedInsn::new(
                Mnemonic::UNKNOWN,
                ExecutionState::Aarch64,
                raw,
                4,
            )),
        }
    }

    fn decode_pc_rel(raw: u32) -> Result<DecodedInsn, DecodeError> {
        let op = (raw >> 31) & 1;
        let immlo = (raw >> 29) & 0x3;
        let immhi = (raw >> 5) & 0x7FFFF;
        let rd = (raw & 0x1F) as u8;

        let imm = ((immhi << 2) | immlo) as i64;
        // Sign extend 21-bit value
        let imm = if imm & (1 << 20) != 0 {
            imm | !0x1FFFFF
        } else {
            imm
        };

        // ADR: op=0, forms PC + imm
        // ADRP: op=1, forms (PC & ~0xFFF) + (imm << 12)
        let (mnemonic, label) = if op == 0 {
            (Mnemonic::ADR, imm)
        } else {
            (Mnemonic::ADRP, imm << 12)
        };

        let insn = DecodedInsn::new(mnemonic, ExecutionState::Aarch64, raw, 4)
            .with_operand(Operand::Reg(Register::x(rd)))
            .with_operand(Operand::Label(label));

        Ok(insn)
    }

    fn decode_add_sub_imm(raw: u32) -> Result<DecodedInsn, DecodeError> {
        let sf = (raw >> 31) & 1;
        let op = (raw >> 30) & 1;
        let s = (raw >> 29) & 1;
        let sh = (raw >> 22) & 1;
        let imm12 = ((raw >> 10) & 0xFFF) as i64;
        let rn = ((raw >> 5) & 0x1F) as u8;
        let rd = (raw & 0x1F) as u8;

        let is_64bit = sf == 1;
        let shift = if sh == 1 { 12 } else { 0 };

        // Determine mnemonic
        let mnemonic = match (op, s) {
            (0, 0) => Mnemonic::ADD,
            (0, 1) => Mnemonic::ADDS,
            (1, 0) => Mnemonic::SUB,
            (1, 1) => Mnemonic::SUBS,
            _ => unreachable!(),
        };

        // Check for aliases
        // CMN is ADDS with Rd = XZR/WZR
        // CMP is SUBS with Rd = XZR/WZR
        // MOV (to/from SP) is ADD with imm=0 and one operand is SP
        let (mnemonic, skip_rd, skip_imm) = if s == 1 && rd == 31 {
            if op == 0 {
                (Mnemonic::CMN, true, false)
            } else {
                (Mnemonic::CMP, true, false)
            }
        } else if op == 0 && s == 0 && sh == 0 && imm12 == 0 && (rd == 31 || rn == 31) {
            (Mnemonic::MOV, false, true)
        } else {
            (mnemonic, false, false)
        };

        let mut insn = DecodedInsn::new(mnemonic, ExecutionState::Aarch64, raw, 4);

        if s == 1 {
            insn.sets_flags = true;
        }

        if !skip_rd {
            // For ADD/SUB, Rd can be SP
            insn = insn.with_operand(Operand::Reg(Register::with_sp(rd, is_64bit)));
        }

        // Rn can be SP for ADD/SUB immediate
        insn = insn.with_operand(Operand::Reg(Register::with_sp(rn, is_64bit)));
        if !skip_imm {
            insn = insn.with_operand(Operand::Imm(Immediate::shifted(imm12, shift)));
        }

        Ok(insn)
    }

    fn decode_add_sub_imm_tags(raw: u32) -> Result<DecodedInsn, DecodeError> {
        // MTE instructions: ADDG, SUBG
        let sf = (raw >> 31) & 1;
        let op = (raw >> 30) & 1;
        let s = (raw >> 29) & 1;
        let o2 = (raw >> 22) & 1;
        // Should be zero. Other values are CONSTRAINED UNPREDICTABLE, and this
        // CPU makes them UNDEFINED.
        let op3 = (raw >> 14) & 0b11;

        if sf == 0 || s == 1 || o2 == 1 || op3 != 0 {
            return Ok(DecodedInsn::new(
                Mnemonic::UNDEFINED,
                ExecutionState::Aarch64,
                raw,
                4,
            ));
        }

        let mnemonic = if op == 0 {
            Mnemonic::ADDG
        } else {
            Mnemonic::SUBG
        };

        let uimm6 = ((raw >> 16) & 0x3F) as i64;
        let uimm4 = ((raw >> 10) & 0xF) as i64;
        let rn = ((raw >> 5) & 0x1F) as u8;
        let rd = (raw & 0x1F) as u8;

        Ok(DecodedInsn::new(mnemonic, ExecutionState::Aarch64, raw, 4)
            .with_operand(Operand::Reg(Register::with_sp(rd, true)))
            .with_operand(Operand::Reg(Register::with_sp(rn, true)))
            .with_operand(Operand::Imm(Immediate::new(uimm6 << 4)))
            .with_operand(Operand::Imm(Immediate::new(uimm4))))
    }

    fn decode_logical_imm(raw: u32) -> Result<DecodedInsn, DecodeError> {
        let sf = (raw >> 31) & 1;
        let opc = (raw >> 29) & 0x3;
        let n = (raw >> 22) & 1;
        let immr = ((raw >> 16) & 0x3F) as u8;
        let imms = ((raw >> 10) & 0x3F) as u8;
        let rn = ((raw >> 5) & 0x1F) as u8;
        let rd = (raw & 0x1F) as u8;

        let is_64bit = sf == 1;

        // For 32-bit, N must be 0
        if !is_64bit && n == 1 {
            return Ok(DecodedInsn::new(
                Mnemonic::UNDEFINED,
                ExecutionState::Aarch64,
                raw,
                4,
            ));
        }

        let mnemonic = match opc {
            0b00 => Mnemonic::AND,
            0b01 => Mnemonic::ORR,
            0b10 => Mnemonic::EOR,
            0b11 => Mnemonic::ANDS,
            _ => unreachable!(),
        };

        // Decode bitmask immediate
        let Some(imm) = Self::decode_bitmask_imm(n as u8, imms, immr, is_64bit) else {
            return Ok(DecodedInsn::new(
                Mnemonic::UNDEFINED,
                ExecutionState::Aarch64,
                raw,
                4,
            ));
        };

        // Check for aliases
        // TST is ANDS with Rd = XZR/WZR
        // MOV (bitmask immediate) is ORR with Rn = XZR/WZR
        let (mnemonic, skip_rd) = if opc == 0b11 && rd == 31 {
            (Mnemonic::TST, true)
        } else if opc == 0b01 && rn == 31 && !Self::move_wide_preferred(imm, is_64bit) {
            (Mnemonic::MOV, false)
        } else {
            (mnemonic, false)
        };

        let mut insn = DecodedInsn::new(mnemonic, ExecutionState::Aarch64, raw, 4);

        if opc == 0b11 {
            insn.sets_flags = true;
        }

        if !skip_rd {
            // For logical immediate, Rd can be SP only for AND/ORR/EOR (not ANDS)
            if opc != 0b11 {
                insn = insn.with_operand(Operand::Reg(Register::with_sp(rd, is_64bit)));
            } else {
                insn = insn.with_operand(Operand::Reg(Register::with_zr(rd, is_64bit)));
            }
        }

        if mnemonic != Mnemonic::MOV {
            insn = insn.with_operand(Operand::Reg(Register::with_zr(rn, is_64bit)));
        }

        insn = insn.with_operand(Operand::Imm(Immediate::new(imm as i64)));

        Ok(insn)
    }

    fn move_wide_preferred(imm: u64, is_64bit: bool) -> bool {
        let width = if is_64bit { 64 } else { 32 };
        let mask = if is_64bit { u64::MAX } else { u32::MAX as u64 };
        let value = imm & mask;
        let inverted = (!value) & mask;

        for shift in (0..width).step_by(16) {
            let chunk_mask = 0xffffu64 << shift;
            if value & !chunk_mask == 0 {
                return true;
            }
            if inverted & !chunk_mask == 0 {
                return true;
            }
        }

        false
    }

    fn decode_bitmask_imm(n: u8, imms: u8, immr: u8, is_64bit: bool) -> Option<u64> {
        // Decode the bitmask immediate encoding
        let len = if n != 0 {
            6
        } else {
            // Find highest bit set in ~imms
            let not_imms = !imms & 0x3F;
            if not_imms == 0 {
                return None;
            }
            (0..6).rev().find(|&i| (not_imms >> i) & 1 == 1)?
        };

        if len < 1 {
            return None;
        }

        let levels = (1u64 << len) - 1;
        let s = (imms as u64) & levels;
        let r = (immr as u64) & levels;
        let esize = 1u64 << len;

        if s == levels {
            return None;
        }

        // Create the basic pattern
        let welem = (1u64 << (s + 1)) - 1;

        // Rotate right
        let pattern = if esize == 64 {
            welem.rotate_right(r as u32)
        } else if r == 0 {
            welem
        } else {
            let mask = (1u64 << esize) - 1;
            ((welem >> r) | (welem << (esize - r))) & mask
        };

        // Replicate the pattern
        let mut result = pattern;
        let mut pos = esize;
        while pos < 64 {
            result |= pattern << pos;
            pos += esize;
        }

        if !is_64bit {
            result &= 0xFFFFFFFF;
        }

        Some(result)
    }

    fn decode_move_wide_imm(raw: u32) -> Result<DecodedInsn, DecodeError> {
        let sf = (raw >> 31) & 1;
        let opc = (raw >> 29) & 0x3;
        let hw = ((raw >> 21) & 0x3) as u8;
        let imm16 = ((raw >> 5) & 0xFFFF) as i64;
        let rd = (raw & 0x1F) as u8;

        let is_64bit = sf == 1;

        // For 32-bit, hw must be 0 or 1
        if !is_64bit && hw >= 2 {
            return Ok(DecodedInsn::new(
                Mnemonic::UNDEFINED,
                ExecutionState::Aarch64,
                raw,
                4,
            ));
        }

        let mnemonic = match opc {
            0b00 => Mnemonic::MOVN,
            0b10 => Mnemonic::MOVZ,
            0b11 => Mnemonic::MOVK,
            _ => {
                return Ok(DecodedInsn::new(
                    Mnemonic::UNDEFINED,
                    ExecutionState::Aarch64,
                    raw,
                    4,
                ));
            }
        };

        let shift = hw * 16;

        Ok(DecodedInsn::new(mnemonic, ExecutionState::Aarch64, raw, 4)
            .with_operand(Operand::Reg(Register::with_zr(rd, is_64bit)))
            .with_operand(Operand::Imm(Immediate::shifted(imm16, shift))))
    }

    fn decode_bitfield(raw: u32) -> Result<DecodedInsn, DecodeError> {
        let sf = (raw >> 31) & 1;
        let opc = (raw >> 29) & 0x3;
        let n = (raw >> 22) & 1;
        let immr = ((raw >> 16) & 0x3F) as u8;
        let imms = ((raw >> 10) & 0x3F) as u8;
        let rn = ((raw >> 5) & 0x1F) as u8;
        let rd = (raw & 0x1F) as u8;

        let is_64bit = sf == 1;

        // sf and N must match
        if sf != n {
            return Ok(DecodedInsn::new(
                Mnemonic::UNDEFINED,
                ExecutionState::Aarch64,
                raw,
                4,
            ));
        }
        if !is_64bit && (immr >= 32 || imms >= 32) {
            return Ok(DecodedInsn::new(
                Mnemonic::UNDEFINED,
                ExecutionState::Aarch64,
                raw,
                4,
            ));
        }

        let base_mnemonic = match opc {
            0b00 => Mnemonic::SBFM,
            0b01 => Mnemonic::BFI, // Actually BFM, but we'll determine alias
            0b10 => Mnemonic::UBFM,
            _ => {
                return Ok(DecodedInsn::new(
                    Mnemonic::UNDEFINED,
                    ExecutionState::Aarch64,
                    raw,
                    4,
                ));
            }
        };

        // Determine aliases based on immr/imms values
        let reg_size = if is_64bit { 64 } else { 32 };

        let mnemonic = match opc {
            0b00 => {
                // SBFM aliases
                if imms == (reg_size - 1) as u8 {
                    Mnemonic::ASR // ASR when imms == regsize-1
                } else if imms < immr {
                    Mnemonic::SBFIZ
                } else if immr == 0 {
                    match imms {
                        7 => Mnemonic::SXTB,
                        15 => Mnemonic::SXTH,
                        31 => Mnemonic::SXTW,
                        _ => Mnemonic::SBFX,
                    }
                } else {
                    Mnemonic::SBFX
                }
            }
            0b01 => {
                // BFM aliases
                if imms < immr {
                    if rn == 31 {
                        Mnemonic::BFC // BFC when Rn == WZR/XZR
                    } else {
                        Mnemonic::BFI
                    }
                } else {
                    Mnemonic::BFXIL
                }
            }
            0b10 => {
                // UBFM aliases
                if imms == (reg_size - 1) as u8 {
                    Mnemonic::LSR // LSR when imms == regsize-1
                } else if imms + 1 == immr {
                    Mnemonic::LSL // LSL when imms+1 == immr
                } else if imms < immr {
                    Mnemonic::UBFIZ
                } else if immr == 0 {
                    match imms {
                        7 if !is_64bit => Mnemonic::UXTB,
                        15 if !is_64bit => Mnemonic::UXTH,
                        _ => Mnemonic::UBFX,
                    }
                } else {
                    Mnemonic::UBFX
                }
            }
            _ => base_mnemonic,
        };

        if matches!(mnemonic, Mnemonic::SXTB | Mnemonic::SXTH) {
            return Ok(DecodedInsn::new(mnemonic, ExecutionState::Aarch64, raw, 4)
                .with_operand(Operand::Reg(Register::with_zr(rd, is_64bit)))
                .with_operand(Operand::Reg(Register::with_zr(rn, false))));
        }

        if matches!(mnemonic, Mnemonic::UXTB | Mnemonic::UXTH) {
            return Ok(DecodedInsn::new(mnemonic, ExecutionState::Aarch64, raw, 4)
                .with_operand(Operand::Reg(Register::with_zr(rd, false)))
                .with_operand(Operand::Reg(Register::with_zr(rn, false))));
        }

        if mnemonic == Mnemonic::SXTW {
            return Ok(DecodedInsn::new(mnemonic, ExecutionState::Aarch64, raw, 4)
                .with_operand(Operand::Reg(Register::with_zr(rd, true)))
                .with_operand(Operand::Reg(Register::with_zr(rn, false))));
        }

        Ok(DecodedInsn::new(mnemonic, ExecutionState::Aarch64, raw, 4)
            .with_operand(Operand::Reg(Register::with_zr(rd, is_64bit)))
            .with_operand(Operand::Reg(Register::with_zr(rn, is_64bit)))
            .with_operand(Operand::Imm(Immediate::new(immr as i64)))
            .with_operand(Operand::Imm(Immediate::new(imms as i64))))
    }

    fn decode_extract(raw: u32) -> Result<DecodedInsn, DecodeError> {
        let sf = (raw >> 31) & 1;
        let opc = (raw >> 29) & 0x3;
        let n = (raw >> 22) & 1;
        let rm = ((raw >> 16) & 0x1F) as u8;
        let imms = ((raw >> 10) & 0x3F) as u8;
        let rn = ((raw >> 5) & 0x1F) as u8;
        let rd = (raw & 0x1F) as u8;

        let is_64bit = sf == 1;
        let o0 = (raw >> 21) & 1;

        if opc != 0 || o0 != 0 {
            return Ok(DecodedInsn::new(
                Mnemonic::UNDEFINED,
                ExecutionState::Aarch64,
                raw,
                4,
            ));
        }

        // sf and N must match
        if sf != n {
            return Ok(DecodedInsn::new(
                Mnemonic::UNDEFINED,
                ExecutionState::Aarch64,
                raw,
                4,
            ));
        }

        // For 32-bit, imms must be < 32
        if !is_64bit && imms >= 32 {
            return Ok(DecodedInsn::new(
                Mnemonic::UNDEFINED,
                ExecutionState::Aarch64,
                raw,
                4,
            ));
        }

        // ROR is EXTR when Rn == Rm
        let mnemonic = if rn == rm {
            Mnemonic::ROR
        } else {
            Mnemonic::EXTR
        };

        let mut insn = DecodedInsn::new(mnemonic, ExecutionState::Aarch64, raw, 4)
            .with_operand(Operand::Reg(Register::with_zr(rd, is_64bit)))
            .with_operand(Operand::Reg(Register::with_zr(rn, is_64bit)));

        if mnemonic == Mnemonic::EXTR {
            insn = insn.with_operand(Operand::Reg(Register::with_zr(rm, is_64bit)));
        }

        insn = insn.with_operand(Operand::Imm(Immediate::new(imms as i64)));

        Ok(insn)
    }
}
