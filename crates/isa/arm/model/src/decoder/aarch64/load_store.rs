use super::*;

impl Aarch64Decoder {
    pub(super) fn decode_load_store(raw: u32) -> Result<DecodedInsn, DecodeError> {
        // AArch64 load/store encoding uses multiple bits for dispatch
        // bits [29:27] gives the major category
        let op_cat = (raw >> 27) & 0x7;

        // Check for load/store pair: bits [29:27] = 101
        // This needs to come before the 0b101 match for register!
        if op_cat == 0b101 {
            return Self::decode_load_store_pair(raw);
        }

        if (raw >> 31) & 1 == 0 && matches!((raw >> 24) & 0x3F, 0b001100 | 0b001101) {
            return Self::decode_simd_ldst(raw, (raw >> 30) & 1);
        }

        if (raw >> 24) & 0xFF == 0xD9 && !matches!((raw >> 21) & 0x7, 0 | 2 | 4 | 6) {
            return Self::decode_mte_tag_load_store(raw);
        }

        let bit26 = (raw >> 26) & 1;
        let bit24 = (raw >> 24) & 1;

        // Bits [11:10] select other instructions, such as the memory copies.
        let is_ordered_unscaled = op_cat == 0b011
            && bit26 == 0
            && bit24 == 1
            && (raw >> 21) & 1 == 0
            && (raw >> 10) & 0x3 == 0;
        if is_ordered_unscaled {
            return Self::decode_ordered_unscaled(raw);
        }

        match op_cat {
            // Exclusive, atomic, ordered: bits[29:27] = 00x, bit26 = 0, bit24 = 0.
            _ if op_cat & 0b110 == 0 && bit26 == 0 && bit24 == 0 => {
                Self::decode_load_store_exclusive(raw)
            }
            // 0b011: Load register literal
            0b011 if bit24 == 0 => Self::decode_ldr_literal(raw),
            // 0b100, 0b110: Load/store register variants
            0b100 | 0b110 => Self::decode_load_store_register(raw),
            // 0b111: Load/store register unsigned offset
            0b111 => Self::decode_load_store_register(raw),
            _ => Ok(DecodedInsn::new(
                Mnemonic::UNKNOWN,
                ExecutionState::Aarch64,
                raw,
                4,
            )),
        }
    }

    fn decode_mte_tag_load_store(raw: u32) -> Result<DecodedInsn, DecodeError> {
        let opc = (raw >> 22) & 0x3;
        let imm9 = ((raw >> 12) & 0x1FF) as i64;
        let imm9 = if imm9 & (1 << 8) != 0 {
            imm9 | !0x1FF
        } else {
            imm9
        };
        let op2 = (raw >> 10) & 0x3;
        let rn = ((raw >> 5) & 0x1F) as u8;
        let rt = (raw & 0x1F) as u8;
        let offset = imm9 << 4;

        if op2 == 0 {
            if opc != 0b01 {
                return Ok(DecodedInsn::new(
                    Mnemonic::UNKNOWN,
                    ExecutionState::Aarch64,
                    raw,
                    4,
                ));
            }
            return Ok(
                DecodedInsn::new(Mnemonic::LDG, ExecutionState::Aarch64, raw, 4)
                    .with_operand(Operand::Reg(Register::with_zr(rt, true)))
                    .with_operand(Operand::Mem(MemOperand::imm_offset(
                        Register::with_sp(rn, true),
                        offset,
                    ))),
            );
        }

        let mnemonic = match opc {
            0b00 => Mnemonic::STG,
            0b01 => Mnemonic::STZG,
            0b10 => Mnemonic::ST2G,
            0b11 => Mnemonic::STZ2G,
            _ => unreachable!(),
        };
        let mem = match op2 {
            0b01 => MemOperand::post_index(Register::with_sp(rn, true), offset),
            0b10 => MemOperand::imm_offset(Register::with_sp(rn, true), offset),
            0b11 => MemOperand::pre_index(Register::with_sp(rn, true), offset),
            _ => unreachable!(),
        };

        Ok(DecodedInsn::new(mnemonic, ExecutionState::Aarch64, raw, 4)
            .with_operand(Operand::Reg(Register::with_zr(rt, true)))
            .with_operand(Operand::Mem(mem)))
    }

    fn decode_load_store_exclusive(raw: u32) -> Result<DecodedInsn, DecodeError> {
        if (raw >> 24) & 0x3F != 0b001000 {
            return Ok(DecodedInsn::new(
                Mnemonic::UNDEFINED,
                ExecutionState::Aarch64,
                raw,
                4,
            ));
        }

        let size = (raw >> 30) & 0x3;
        let l = (raw >> 22) & 1;
        let o0 = (raw >> 15) & 1;
        let rs = ((raw >> 16) & 0x1F) as u8;
        let o1 = (raw >> 21) & 1;
        let o2 = (raw >> 23) & 1;
        let rt2 = ((raw >> 10) & 0x1F) as u8;
        let rn = ((raw >> 5) & 0x1F) as u8;
        let rt = (raw & 0x1F) as u8;

        let is_64bit = size == 0b11;
        let is_pair = o1 == 1;
        let is_ordered_non_exclusive = o2 == 1;
        let is_ordered_exclusive = o0 == 1;

        // CAS and CASP require Rt2 = 31. The other encodings in their space are
        // unallocated: exclusive pairs exist for words and doublewords only.
        let is_compare_and_swap = o1 == 1 && (o2 == 1 || size & 0b10 == 0);
        if is_compare_and_swap && rt2 != 31 {
            return Ok(DecodedInsn::new(
                Mnemonic::UNDEFINED,
                ExecutionState::Aarch64,
                raw,
                4,
            ));
        }

        if o2 == 1 && o1 == 1 {
            let mnemonic = match (l, o0) {
                (0, 0) => Mnemonic::CAS,
                (1, 0) => Mnemonic::CASA,
                (0, 1) => Mnemonic::CASL,
                (1, 1) => Mnemonic::CASAL,
                _ => unreachable!(),
            };
            return Ok(DecodedInsn::new(mnemonic, ExecutionState::Aarch64, raw, 4)
                .with_operand(Operand::Reg(Register::with_zr(rs, is_64bit)))
                .with_operand(Operand::Reg(Register::with_zr(rt, is_64bit)))
                .with_operand(Operand::Mem(MemOperand::base(Register::with_sp(rn, true)))));
        }

        if is_compare_and_swap {
            let mnemonic = match (l, o0) {
                (0, 0) => Mnemonic::CASP,
                (1, 0) => Mnemonic::CASPA,
                (0, 1) => Mnemonic::CASPL,
                (1, 1) => Mnemonic::CASPAL,
                _ => unreachable!(),
            };
            let is_64bit = ((raw >> 30) & 1) != 0;
            return Ok(DecodedInsn::new(mnemonic, ExecutionState::Aarch64, raw, 4)
                .with_operand(Operand::Reg(Register::with_zr(rs, is_64bit)))
                .with_operand(Operand::Reg(Register::with_zr(rs + 1, is_64bit)))
                .with_operand(Operand::Reg(Register::with_zr(rt, is_64bit)))
                .with_operand(Operand::Reg(Register::with_zr(rt + 1, is_64bit)))
                .with_operand(Operand::Mem(MemOperand::base(Register::with_sp(rn, true)))));
        }

        let mnemonic = match (
            l,
            is_pair,
            is_ordered_non_exclusive,
            is_ordered_exclusive,
            size,
        ) {
            // Load exclusive
            (1, false, false, false, 0b00) => Mnemonic::LDXRB,
            (1, false, false, false, 0b01) => Mnemonic::LDXRH,
            (1, false, false, false, _) => Mnemonic::LDXR,
            // Load-acquire exclusive
            (1, false, false, true, 0b00) => Mnemonic::LDAXRB,
            (1, false, false, true, 0b01) => Mnemonic::LDAXRH,
            (1, false, false, true, _) => Mnemonic::LDAXR,
            // Load-acquire
            (1, false, true, true, 0b00) => Mnemonic::LDARB,
            (1, false, true, true, 0b01) => Mnemonic::LDARH,
            (1, false, true, true, _) => Mnemonic::LDAR,
            // LORegion load-acquire
            (1, false, true, false, 0b00) => Mnemonic::LDLARB,
            (1, false, true, false, 0b01) => Mnemonic::LDLARH,
            (1, false, true, false, _) => Mnemonic::LDLAR,
            // Load exclusive pair
            (1, true, false, false, _) => Mnemonic::LDXP,
            (1, true, false, true, _) => Mnemonic::LDAXP,
            // Store exclusive
            (0, false, false, false, 0b00) => Mnemonic::STXRB,
            (0, false, false, false, 0b01) => Mnemonic::STXRH,
            (0, false, false, false, _) => Mnemonic::STXR,
            // Store-release exclusive
            (0, false, false, true, 0b00) => Mnemonic::STLXRB,
            (0, false, false, true, 0b01) => Mnemonic::STLXRH,
            (0, false, false, true, _) => Mnemonic::STLXR,
            // Store-release
            (0, false, true, true, 0b00) => Mnemonic::STLRB,
            (0, false, true, true, 0b01) => Mnemonic::STLRH,
            (0, false, true, true, _) => Mnemonic::STLR,
            // LORegion store-release
            (0, false, true, false, 0b00) => Mnemonic::STLLRB,
            (0, false, true, false, 0b01) => Mnemonic::STLLRH,
            (0, false, true, false, _) => Mnemonic::STLLR,
            // Store exclusive pair
            (0, true, false, false, _) => Mnemonic::STXP,
            (0, true, false, true, _) => Mnemonic::STLXP,
            _ => Mnemonic::UNKNOWN,
        };

        let mut insn = DecodedInsn::new(mnemonic, ExecutionState::Aarch64, raw, 4);

        // For store-exclusive, Rs comes first. STLR uses o2=1 and has no
        // status register, while STLXR/STLXP still have Rs.
        if l == 0 && !is_ordered_non_exclusive {
            insn = insn.with_operand(Operand::Reg(Register::w(rs)));
        }

        insn = insn.with_operand(Operand::Reg(Register::with_zr(rt, is_64bit)));

        if is_pair {
            insn = insn.with_operand(Operand::Reg(Register::with_zr(rt2, is_64bit)));
        }

        insn = insn.with_operand(Operand::Mem(MemOperand::base(Register::with_sp(rn, true))));

        Ok(insn)
    }

    fn decode_load_store_pair(raw: u32) -> Result<DecodedInsn, DecodeError> {
        let opc = (raw >> 30) & 0x3;
        let v = (raw >> 26) & 1;
        let mode = (raw >> 23) & 0x3;
        let l = (raw >> 22) & 1;
        let imm7 = ((raw >> 15) & 0x7F) as i64;
        let rt2 = ((raw >> 10) & 0x1F) as u8;
        let rn = ((raw >> 5) & 0x1F) as u8;
        let rt = (raw & 0x1F) as u8;

        // Sign extend 7-bit immediate
        let imm7 = if imm7 & (1 << 6) != 0 {
            imm7 | !0x7F
        } else {
            imm7
        };

        if v == 0 && l == 0 && mode == 0b00 && opc == 0b01 {
            return Ok(DecodedInsn::new(
                Mnemonic::UNDEFINED,
                ExecutionState::Aarch64,
                raw,
                4,
            ));
        }

        let stgp = v == 0 && l == 0 && mode != 0b00 && opc == 0b01;
        let scale = if stgp {
            4
        } else if v == 0 {
            2 + (opc >> 1)
        } else {
            2 + opc
        };
        let offset = imm7 << scale;

        let is_64bit = stgp || opc & 1 == 1 || (opc == 0b10);

        let mnemonic = match (l, v, mode, opc) {
            // Integer no-allocate pair forms. The opc==01 form is not allocated.
            (1, 0, 0b00, 0b00 | 0b10) => Mnemonic::LDNP,
            (0, 0, 0b00, 0b00 | 0b10) => Mnemonic::STNP,
            (1, 0, 0b00, 0b11) => Mnemonic::LDTNP,
            (0, 0, 0b00, 0b11) => Mnemonic::STTNP,
            // Integer load pair
            (1, 0, _, 0b00) => Mnemonic::LDP,
            (1, 0, 0b01 | 0b10 | 0b11, 0b01) => Mnemonic::LDPSW,
            (1, 0, _, 0b10) => Mnemonic::LDP,
            (1, 0, 0b01 | 0b10 | 0b11, 0b11) => Mnemonic::LDTP,
            // Integer store pair
            (0, 0, _, 0b00 | 0b10) => Mnemonic::STP,
            (0, 0, 0b01 | 0b10 | 0b11, 0b01) => Mnemonic::STGP,
            (0, 0, 0b01 | 0b10 | 0b11, 0b11) => Mnemonic::STTP,
            // SIMD/FP load/store pair (opc == 0b11 is unallocated)
            (_, 1, _, 0b11) => Mnemonic::UNDEFINED,
            (1, 1, 0b00, _) => Mnemonic::LDNP,
            (0, 1, 0b00, _) => Mnemonic::STNP,
            (1, 1, _, _) => Mnemonic::LDP,
            (0, 1, _, _) => Mnemonic::STP,
            _ => Mnemonic::UNKNOWN,
        };

        let addr_mode = match mode {
            0b01 => AddressingMode::PostIndex,
            0b10 => AddressingMode::Offset,
            0b11 => AddressingMode::PreIndex,
            _ => AddressingMode::Offset,
        };

        let mem = MemOperand {
            base: Register::with_sp(rn, true),
            offset: MemOffset::Imm(offset),
            mode: addr_mode,
        };

        if v == 1 {
            let Some(fp_size) = (match opc {
                0b00 => Some(FpRegSize::S),
                0b01 => Some(FpRegSize::D),
                0b10 => Some(FpRegSize::Q),
                _ => None,
            }) else {
                return Ok(DecodedInsn::new(
                    Mnemonic::UNDEFINED,
                    ExecutionState::Aarch64,
                    raw,
                    4,
                ));
            };
            return Ok(DecodedInsn::new(mnemonic, ExecutionState::Aarch64, raw, 4)
                .with_operand(Operand::FpReg(FpRegister {
                    num: rt,
                    size: fp_size,
                }))
                .with_operand(Operand::FpReg(FpRegister {
                    num: rt2,
                    size: fp_size,
                }))
                .with_operand(Operand::Mem(mem)));
        }

        Ok(DecodedInsn::new(mnemonic, ExecutionState::Aarch64, raw, 4)
            .with_operand(Operand::Reg(Register::with_zr(rt, is_64bit)))
            .with_operand(Operand::Reg(Register::with_zr(rt2, is_64bit)))
            .with_operand(Operand::Mem(mem)))
    }

    fn decode_load_store_register(raw: u32) -> Result<DecodedInsn, DecodeError> {
        if let Some(insn) = Self::decode_pauth_load(raw) {
            return Ok(insn);
        }
        let size = (raw >> 30) & 0x3;
        let v = (raw >> 26) & 1;
        let opc = (raw >> 22) & 0x3;
        let rn = ((raw >> 5) & 0x1F) as u8;
        let rt = (raw & 0x1F) as u8;

        // Determine if unsigned offset or other addressing mode
        let op2 = (raw >> 10) & 0x3;
        let addr_class = (raw >> 24) & 0x3;

        let is_unsigned_imm = addr_class == 0b01;
        let bit21 = (raw >> 21) & 1;
        let is_signed_offset = !is_unsigned_imm && bit21 == 0 && op2 == 0b00;
        let is_register_offset = !is_unsigned_imm && bit21 == 1 && op2 == 0b10;

        // Atomic memory operations (FEAT_LSE): size 111 0 00 A R 1 Rs o3 opc 00 Rn Rt.
        if v == 0 && ((raw >> 24) & 1) == 0 && bit21 == 1 && op2 == 0b00 {
            return Self::decode_atomic_memory(raw);
        }

        if v == 0 && !is_unsigned_imm && bit21 == 0 && op2 == 0b10 {
            return Self::decode_unprivileged_load_store(raw);
        }

        if v == 0 && size == 0b11 && opc == 0b10 {
            let mem = if is_unsigned_imm {
                let imm12 = ((raw >> 10) & 0xFFF) as i64;
                MemOperand::imm_offset(Register::with_sp(rn, true), imm12 << 3)
            } else if is_signed_offset {
                let imm9 = ((raw >> 12) & 0x1FF) as i64;
                let imm9 = if imm9 & (1 << 8) != 0 {
                    imm9 | !0x1FF
                } else {
                    imm9
                };
                MemOperand::imm_offset(Register::with_sp(rn, true), imm9)
            } else if is_register_offset {
                let rm = ((raw >> 16) & 0x1F) as u8;
                let option = ((raw >> 13) & 0x7) as u8;
                if option & 0b010 == 0 {
                    return Ok(DecodedInsn::new(
                        Mnemonic::UNKNOWN,
                        ExecutionState::Aarch64,
                        raw,
                        4,
                    ));
                }
                let shift = if ((raw >> 12) & 1) != 0 { 3 } else { 0 };
                let rm_is_64bit = option & 0x3 == 0x3;
                MemOperand {
                    base: Register::with_sp(rn, true),
                    offset: MemOffset::ExtendedReg(ExtendedRegister::new(
                        Register::with_zr(rm, rm_is_64bit),
                        ExtendType::from_bits(option),
                        shift,
                    )),
                    mode: AddressingMode::Offset,
                }
            } else {
                return Ok(DecodedInsn::new(
                    Mnemonic::UNKNOWN,
                    ExecutionState::Aarch64,
                    raw,
                    4,
                ));
            };

            return Ok(
                DecodedInsn::new(Mnemonic::PRFM, ExecutionState::Aarch64, raw, 4)
                    .with_operand(Operand::Prfop(PrefetchOp::from_bits(rt)))
                    .with_operand(Operand::Mem(mem)),
            );
        }

        // Bit 21 and bits [11:10] = 10 together select the register offset. One
        // without the other is unallocated here: the atomic, unprivileged and
        // authenticated forms were handled above and have no vector variant.
        if !is_unsigned_imm && (bit21 == 1) != (op2 == 0b10) {
            return Ok(DecodedInsn::new(
                Mnemonic::UNDEFINED,
                ExecutionState::Aarch64,
                raw,
                4,
            ));
        }

        let (mnemonic, is_64bit) = match (size, v, opc) {
            // Byte
            (0b00, 0, 0b00) => (Mnemonic::STRB, false),
            (0b00, 0, 0b01) => (Mnemonic::LDRB, false),
            (0b00, 0, 0b10) => (Mnemonic::LDRSB, true), // 64-bit sign-extend
            (0b00, 0, 0b11) => (Mnemonic::LDRSB, false), // 32-bit sign-extend
            // Halfword
            (0b01, 0, 0b00) => (Mnemonic::STRH, false),
            (0b01, 0, 0b01) => (Mnemonic::LDRH, false),
            (0b01, 0, 0b10) => (Mnemonic::LDRSH, true),
            (0b01, 0, 0b11) => (Mnemonic::LDRSH, false),
            // Word
            (0b10, 0, 0b00) => (Mnemonic::STR, false),
            (0b10, 0, 0b01) => (Mnemonic::LDR, false),
            (0b10, 0, 0b10) => (Mnemonic::LDRSW, true),
            // Doubleword
            (0b11, 0, 0b00) => (Mnemonic::STR, true),
            (0b11, 0, 0b01) => (Mnemonic::LDR, true),
            // SIMD
            (_, 1, _) => {
                let is_load = opc & 1 == 1;
                if is_load {
                    (Mnemonic::LDR, true)
                } else {
                    (Mnemonic::STR, true)
                }
            }
            _ => (Mnemonic::UNKNOWN, false),
        };

        // SIMD&FP load/store (V=1): the access size is `opc[1]:size` (B/H/S/D/Q),
        // and Rt names an FP/vector register, not a GPR. (Previously these
        // decoded as GPR LDR/STR with the wrong size — the "SIMD load as GPR"
        // bug that mis-executed vector loads in the interpreter and blocked
        // vector-memory JIT.)
        let simd_fp_size = if v == 1 {
            match ((opc >> 1) & 1, size) {
                (0, 0b00) => Some(FpRegSize::B),
                (0, 0b01) => Some(FpRegSize::H),
                (0, 0b10) => Some(FpRegSize::S),
                (0, 0b11) => Some(FpRegSize::D),
                (1, 0b00) => Some(FpRegSize::Q),
                _ => {
                    return Ok(DecodedInsn::new(
                        Mnemonic::UNKNOWN,
                        ExecutionState::Aarch64,
                        raw,
                        4,
                    ));
                }
            }
        } else {
            None
        };
        // Offset scale = log2(access bytes). For GPR this is `size`; for SIMD it
        // is derived from the FP size (size==00 for Q would otherwise scale by 0).
        let mem_scale = match simd_fp_size {
            Some(FpRegSize::B) => 0,
            Some(FpRegSize::H) => 1,
            Some(FpRegSize::S) => 2,
            Some(FpRegSize::D) => 3,
            Some(FpRegSize::Q) => 4,
            _ => size as i64,
        };

        let mem = if is_unsigned_imm {
            let imm12 = ((raw >> 10) & 0xFFF) as i64;
            let offset = imm12 << mem_scale;
            MemOperand::imm_offset(Register::with_sp(rn, true), offset)
        } else if is_register_offset {
            let rm = ((raw >> 16) & 0x1F) as u8;
            let option = ((raw >> 13) & 0x7) as u8;
            if option & 0b010 == 0 {
                return Ok(DecodedInsn::new(
                    Mnemonic::UNKNOWN,
                    ExecutionState::Aarch64,
                    raw,
                    4,
                ));
            }
            let shift = if ((raw >> 12) & 1) != 0 {
                mem_scale as u8
            } else {
                0
            };
            let rm_is_64bit = option & 0x3 == 0x3;
            MemOperand {
                base: Register::with_sp(rn, true),
                offset: MemOffset::ExtendedReg(ExtendedRegister::new(
                    Register::with_zr(rm, rm_is_64bit),
                    ExtendType::from_bits(option),
                    shift,
                )),
                mode: AddressingMode::Offset,
            }
        } else {
            let imm9 = ((raw >> 12) & 0x1FF) as i64;
            let imm9 = if imm9 & (1 << 8) != 0 {
                imm9 | !0x1FF
            } else {
                imm9
            };

            match op2 {
                0b00 | 0b10 => MemOperand::imm_offset(Register::with_sp(rn, true), imm9),
                0b01 => MemOperand::post_index(Register::with_sp(rn, true), imm9),
                0b11 => MemOperand::pre_index(Register::with_sp(rn, true), imm9),
                _ => unreachable!(),
            }
        };

        let rt_operand = match simd_fp_size {
            Some(fp_size) => Operand::FpReg(FpRegister {
                num: rt,
                size: fp_size,
            }),
            None => Operand::Reg(Register::with_zr(rt, is_64bit)),
        };

        Ok(DecodedInsn::new(mnemonic, ExecutionState::Aarch64, raw, 4)
            .with_operand(rt_operand)
            .with_operand(Operand::Mem(mem)))
    }

    fn decode_unprivileged_load_store(raw: u32) -> Result<DecodedInsn, DecodeError> {
        let size = (raw >> 30) & 0x3;
        let opc = (raw >> 22) & 0x3;
        let imm9 = ((raw >> 12) & 0x1FF) as i64;
        let imm9 = if imm9 & (1 << 8) != 0 {
            imm9 | !0x1FF
        } else {
            imm9
        };
        let rn = ((raw >> 5) & 0x1F) as u8;
        let rt = (raw & 0x1F) as u8;

        let (mnemonic, is_64bit) = match (size, opc) {
            (0b00, 0b00) => (Mnemonic::STTRB, false),
            (0b01, 0b00) => (Mnemonic::STTRH, false),
            (0b10, 0b00) => (Mnemonic::STTR, false),
            (0b11, 0b00) => (Mnemonic::STTR, true),
            (0b00, 0b01) => (Mnemonic::LDTRB, false),
            (0b01, 0b01) => (Mnemonic::LDTRH, false),
            (0b10, 0b01) => (Mnemonic::LDTR, false),
            (0b11, 0b01) => (Mnemonic::LDTR, true),
            (0b00, 0b10) => (Mnemonic::LDTRSB, true),
            (0b01, 0b10) => (Mnemonic::LDTRSH, true),
            (0b10, 0b10) => (Mnemonic::LDTRSW, true),
            (0b00, 0b11) => (Mnemonic::LDTRSB, false),
            (0b01, 0b11) => (Mnemonic::LDTRSH, false),
            _ => {
                return Ok(DecodedInsn::new(
                    Mnemonic::UNDEFINED,
                    ExecutionState::Aarch64,
                    raw,
                    4,
                ));
            }
        };

        Ok(DecodedInsn::new(mnemonic, ExecutionState::Aarch64, raw, 4)
            .with_operand(Operand::Reg(Register::with_zr(rt, is_64bit)))
            .with_operand(Operand::Mem(MemOperand::imm_offset(
                Register::with_sp(rn, true),
                imm9,
            ))))
    }

    fn decode_ordered_unscaled(raw: u32) -> Result<DecodedInsn, DecodeError> {
        let size = (raw >> 30) & 0x3;
        let opc = (raw >> 22) & 0x3;
        let imm9 = ((raw >> 12) & 0x1FF) as i64;
        let imm9 = if imm9 & (1 << 8) != 0 {
            imm9 | !0x1FF
        } else {
            imm9
        };
        let rn = ((raw >> 5) & 0x1F) as u8;
        let rt = (raw & 0x1F) as u8;

        let (mnemonic, is_64bit) = match (size, opc) {
            (0b00, 0b00) => (Mnemonic::STLURB, false),
            (0b01, 0b00) => (Mnemonic::STLURH, false),
            (0b10, 0b00) => (Mnemonic::STLUR, false),
            (0b11, 0b00) => (Mnemonic::STLUR, true),
            (0b00, 0b01) => (Mnemonic::LDAPURB, false),
            (0b01, 0b01) => (Mnemonic::LDAPURH, false),
            (0b10, 0b01) => (Mnemonic::LDAPUR, false),
            (0b11, 0b01) => (Mnemonic::LDAPUR, true),
            (0b00, 0b10) => (Mnemonic::LDAPURSB, true),
            (0b01, 0b10) => (Mnemonic::LDAPURSH, true),
            (0b10, 0b10) => (Mnemonic::LDAPURSW, true),
            (0b00, 0b11) => (Mnemonic::LDAPURSB, false),
            (0b01, 0b11) => (Mnemonic::LDAPURSH, false),
            _ => {
                return Ok(DecodedInsn::new(
                    Mnemonic::UNDEFINED,
                    ExecutionState::Aarch64,
                    raw,
                    4,
                ));
            }
        };

        Ok(DecodedInsn::new(mnemonic, ExecutionState::Aarch64, raw, 4)
            .with_operand(Operand::Reg(Register::with_zr(rt, is_64bit)))
            .with_operand(Operand::Mem(MemOperand::imm_offset(
                Register::with_sp(rn, true),
                imm9,
            ))))
    }

    fn decode_atomic_memory(raw: u32) -> Result<DecodedInsn, DecodeError> {
        let size = (raw >> 30) & 0x3;
        let acquire = ((raw >> 23) & 1) != 0;
        let release = ((raw >> 22) & 1) != 0;
        let rs = ((raw >> 16) & 0x1F) as u8;
        let o3 = (raw >> 15) & 1;
        let opc = (raw >> 12) & 0x7;
        let rn = ((raw >> 5) & 0x1F) as u8;
        let rt = (raw & 0x1F) as u8;
        let is_64bit = size == 0b11;

        let suffix = (acquire, release);
        if o3 == 1 && opc == 0b100 && suffix == (true, false) && rs == 31 {
            let mnemonic = match size {
                0b00 => Mnemonic::LDAPRB,
                0b01 => Mnemonic::LDAPRH,
                _ => Mnemonic::LDAPR,
            };
            return Ok(DecodedInsn::new(mnemonic, ExecutionState::Aarch64, raw, 4)
                .with_operand(Operand::Reg(Register::with_zr(rt, is_64bit)))
                .with_operand(Operand::Mem(MemOperand::base(Register::with_sp(rn, true)))));
        }

        let mnemonic = if o3 == 1 {
            match (opc, suffix) {
                (0b000, (false, false)) => Mnemonic::SWP,
                (0b000, (true, false)) => Mnemonic::SWPA,
                (0b000, (false, true)) => Mnemonic::SWPL,
                (0b000, (true, true)) => Mnemonic::SWPAL,
                _ => Mnemonic::UNKNOWN,
            }
        } else {
            match (opc, suffix) {
                (0b000, (false, false)) => Mnemonic::LDADD,
                (0b000, (true, false)) => Mnemonic::LDADDA,
                (0b000, (false, true)) => Mnemonic::LDADDL,
                (0b000, (true, true)) => Mnemonic::LDADDAL,
                (0b001, _) => Mnemonic::LDCLR,
                (0b010, _) => Mnemonic::LDEOR,
                (0b011, _) => Mnemonic::LDSET,
                (0b100, _) => Mnemonic::LDSMAX,
                (0b101, _) => Mnemonic::LDSMIN,
                (0b110, _) => Mnemonic::LDUMAX,
                (0b111, _) => Mnemonic::LDUMIN,
                _ => Mnemonic::UNKNOWN,
            }
        };

        Ok(DecodedInsn::new(mnemonic, ExecutionState::Aarch64, raw, 4)
            .with_operand(Operand::Reg(Register::with_zr(rs, is_64bit)))
            .with_operand(Operand::Reg(Register::with_zr(rt, is_64bit)))
            .with_operand(Operand::Mem(MemOperand::base(Register::with_sp(rn, true)))))
    }

    fn decode_ldr_literal(raw: u32) -> Result<DecodedInsn, DecodeError> {
        // LDR (literal) - Load register from PC-relative address
        let opc = (raw >> 30) & 0x3;
        let v = (raw >> 26) & 1;
        let imm19 = ((raw >> 5) & 0x7FFFF) as i64;
        let rt = (raw & 0x1F) as u8;

        // Sign extend 19-bit offset
        let offset = if imm19 & (1 << 18) != 0 {
            (imm19 | !0x7FFFF) << 2
        } else {
            imm19 << 2
        };

        if opc == 0b11 && v == 0 {
            return Ok(
                DecodedInsn::new(Mnemonic::PRFM, ExecutionState::Aarch64, raw, 4)
                    .with_operand(Operand::Prfop(PrefetchOp::from_bits(rt)))
                    .with_operand(Operand::Label(offset)),
            );
        }

        let general = |is_64bit| Operand::Reg(Register::with_zr(rt, is_64bit));
        let fp_reg = |size| Operand::FpReg(FpRegister { num: rt, size });
        let (mnemonic, destination) = match (opc, v) {
            (0b00, 0) => (Mnemonic::LDR, general(false)),  // LDR Wt
            (0b01, 0) => (Mnemonic::LDR, general(true)),   // LDR Xt
            (0b10, 0) => (Mnemonic::LDRSW, general(true)), // LDRSW Xt
            (0b00, 1) => (Mnemonic::LDR, fp_reg(FpRegSize::S)),
            (0b01, 1) => (Mnemonic::LDR, fp_reg(FpRegSize::D)),
            (0b10, 1) => (Mnemonic::LDR, fp_reg(FpRegSize::Q)),
            // opc == 0b11 with V == 1 is unallocated.
            _ => {
                return Ok(DecodedInsn::new(
                    Mnemonic::UNDEFINED,
                    ExecutionState::Aarch64,
                    raw,
                    4,
                ));
            }
        };

        Ok(DecodedInsn::new(mnemonic, ExecutionState::Aarch64, raw, 4)
            .with_operand(destination)
            .with_operand(Operand::Label(offset)))
    }
}
