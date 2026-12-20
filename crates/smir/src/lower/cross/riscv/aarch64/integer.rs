use super::*;

impl RiscVAarch64Lowerer {
    pub(super) fn lower_binop(
        &mut self,
        dst: VReg,
        src1: VReg,
        src2: &SrcOperand,
        width: OpWidth,
        flags: FlagUpdate,
        op: BinOp,
    ) -> Result<(), LowerError> {
        Self::require_no_flags(flags, "integer binop")?;
        self.load_vreg_to(src1, ACC, width)?;
        self.load_src_to(src2, RHS, width)?;
        match op {
            BinOp::Add => self.emit_addsub_reg(ACC, ACC, RHS, false, false, width)?,
            BinOp::Sub => self.emit_addsub_reg(ACC, ACC, RHS, true, false, width)?,
            BinOp::And => self.emit_logic_reg(ACC, ACC, RHS, 0b00, false, width)?,
            BinOp::Or => self.emit_logic_reg(ACC, ACC, RHS, 0b01, false, width)?,
            BinOp::Xor => self.emit_logic_reg(ACC, ACC, RHS, 0b10, false, width)?,
        }
        self.store_reg_to(dst, ACC, width)
    }

    pub(super) fn lower_shift(
        &mut self,
        dst: VReg,
        src: VReg,
        amount: &SrcOperand,
        width: OpWidth,
        flags: FlagUpdate,
        kind: Shift,
    ) -> Result<(), LowerError> {
        Self::require_no_flags(flags, "shift")?;
        if matches!(width, OpWidth::W8 | OpWidth::W16) {
            let bits = width.bits();
            let log2_minus_1 = if bits == 8 { 2 } else { 3 };
            self.load_vreg_to(src, ACC, OpWidth::W32)?;
            self.emit_bitfield(ACC, ACC, kind == Shift::Asr, 0, bits - 1, OpWidth::W32)?;
            match amount {
                SrcOperand::Imm(value) | SrcOperand::Imm64(value) => match kind {
                    Shift::Lsl | Shift::Lsr | Shift::Asr => {
                        let amt = (*value as u64 & 0x1f) as u32;
                        if amt >= bits {
                            if kind == Shift::Asr {
                                self.emit_bitfield(ACC, ACC, true, 31, 31, OpWidth::W32)?;
                            } else {
                                self.emit_mov_imm(ACC, 0, OpWidth::W32)?;
                            }
                        } else if amt != 0 {
                            match kind {
                                Shift::Lsl => self.emit_bitfield(
                                    ACC,
                                    ACC,
                                    false,
                                    32 - amt,
                                    31 - amt,
                                    OpWidth::W32,
                                )?,
                                Shift::Lsr => {
                                    self.emit_bitfield(ACC, ACC, false, amt, 31, OpWidth::W32)?
                                }
                                Shift::Asr => {
                                    self.emit_bitfield(ACC, ACC, true, amt, 31, OpWidth::W32)?
                                }
                                _ => unreachable!(),
                            }
                        }
                    }
                    Shift::Ror | Shift::Rol => {
                        let mut amt = (*value as u64 & u64::from(bits - 1)) as u32;
                        if kind == Shift::Rol {
                            amt = (bits - amt) & (bits - 1);
                        }
                        if amt != 0 {
                            self.emit_bitfield(TMP0, ACC, false, amt, 31, OpWidth::W32)?;
                            let left = bits - amt;
                            self.emit_bitfield(
                                ACC,
                                ACC,
                                false,
                                32 - left,
                                31 - left,
                                OpWidth::W32,
                            )?;
                            self.emit_logic_reg(ACC, ACC, TMP0, 0b01, false, OpWidth::W32)?;
                        }
                    }
                },
                SrcOperand::Reg(reg) => {
                    self.load_vreg_to(*reg, RHS, OpWidth::W32)?;
                    match kind {
                        Shift::Lsl | Shift::Lsr | Shift::Asr => {
                            self.emit_bitfield(RHS, RHS, false, 0, 4, OpWidth::W32)?;
                            let opcode = match kind {
                                Shift::Lsl => 0b1000,
                                Shift::Lsr => 0b1001,
                                Shift::Asr => 0b1010,
                                _ => unreachable!(),
                            };
                            self.emit_dp2(ACC, ACC, RHS, opcode, OpWidth::W32)?;
                        }
                        Shift::Ror | Shift::Rol => {
                            self.emit_bitfield(RHS, RHS, false, 0, log2_minus_1, OpWidth::W32)?;
                            if kind == Shift::Rol {
                                self.emit_addsub_reg(RHS, 31, RHS, true, false, OpWidth::W32)?;
                                self.emit_bitfield(RHS, RHS, false, 0, log2_minus_1, OpWidth::W32)?;
                            }
                            self.emit_dp2(TMP0, ACC, RHS, 0b1001, OpWidth::W32)?;
                            self.emit_mov_imm(TMP1, i64::from(bits), OpWidth::W32)?;
                            self.emit_addsub_reg(TMP1, TMP1, RHS, true, false, OpWidth::W32)?;
                            self.emit_dp2(ACC, ACC, TMP1, 0b1000, OpWidth::W32)?;
                            self.emit_logic_reg(ACC, ACC, TMP0, 0b01, false, OpWidth::W32)?;
                        }
                    }
                }
                other => {
                    return Err(LowerError::UnsupportedOp {
                        op: format!("RISC-V AArch64 shift amount {other:?}"),
                    });
                }
            }
            return self.store_reg_to(dst, ACC, width);
        }
        if !matches!(width, OpWidth::W32 | OpWidth::W64) {
            return Err(LowerError::UnsupportedOp {
                op: format!("RISC-V AArch64 shift width {width:?}"),
            });
        }
        self.load_vreg_to(src, ACC, width)?;
        match amount {
            SrcOperand::Imm(value) | SrcOperand::Imm64(value) => {
                let bits = width.bits();
                let mut amount = (*value as u64 & u64::from(bits - 1)) as u32;
                if kind == Shift::Rol {
                    amount = (bits - amount) & (bits - 1);
                }
                match kind {
                    Shift::Lsl if amount != 0 => self.emit_bitfield(
                        ACC,
                        ACC,
                        false,
                        bits - amount,
                        bits - 1 - amount,
                        width,
                    )?,
                    Shift::Lsr if amount != 0 => {
                        self.emit_bitfield(ACC, ACC, false, amount, bits - 1, width)?
                    }
                    Shift::Asr if amount != 0 => {
                        self.emit_bitfield(ACC, ACC, true, amount, bits - 1, width)?
                    }
                    Shift::Ror | Shift::Rol if amount != 0 => {
                        self.emit_extract(ACC, ACC, amount, width)?
                    }
                    _ => {}
                }
            }
            SrcOperand::Reg(reg) => {
                self.load_vreg_to(*reg, RHS, width)?;
                let opcode = match kind {
                    Shift::Lsl => 0b1000,
                    Shift::Lsr => 0b1001,
                    Shift::Asr => 0b1010,
                    Shift::Ror => 0b1011,
                    Shift::Rol => {
                        self.emit_addsub_reg(TMP0, 31, RHS, true, false, width)?;
                        self.emit_dp2(ACC, ACC, TMP0, 0b1011, width)?;
                        return self.store_reg_to(dst, ACC, width);
                    }
                };
                self.emit_dp2(ACC, ACC, RHS, opcode, width)?;
            }
            other => {
                return Err(LowerError::UnsupportedOp {
                    op: format!("RISC-V AArch64 shift amount {other:?}"),
                });
            }
        }
        self.store_reg_to(dst, ACC, width)
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn lower_mul(
        &mut self,
        dst_lo: VReg,
        dst_hi: Option<VReg>,
        src1: VReg,
        src2: &SrcOperand,
        width: OpWidth,
        flags: FlagUpdate,
        signed: bool,
    ) -> Result<(), LowerError> {
        Self::require_no_flags(flags, "multiply")?;
        if !matches!(width, OpWidth::W32 | OpWidth::W64) {
            return Err(LowerError::UnsupportedOp {
                op: format!("RISC-V AArch64 multiply width {width:?}"),
            });
        }
        self.load_vreg_to(src1, ACC, width)?;
        self.load_src_to(src2, RHS, width)?;
        if width == OpWidth::W64 {
            if let Some(dst_hi) = dst_hi {
                self.emit_dp3(
                    HI,
                    ACC,
                    RHS,
                    31,
                    if signed { 0b010 } else { 0b110 },
                    false,
                    width,
                )?;
                self.emit_dp3(ACC, ACC, RHS, 31, 0, false, width)?;
                self.store_reg_to(dst_lo, ACC, width)?;
                self.store_reg_to(dst_hi, HI, width)?;
            } else {
                self.emit_dp3(ACC, ACC, RHS, 31, 0, false, width)?;
                self.store_reg_to(dst_lo, ACC, width)?;
            }
        } else {
            if signed {
                self.emit_bitfield(ACC, ACC, true, 0, 31, OpWidth::W64)?;
                self.emit_bitfield(RHS, RHS, true, 0, 31, OpWidth::W64)?;
            }
            self.emit_dp3(ACC, ACC, RHS, 31, 0, false, OpWidth::W64)?;
            if let Some(dst_hi) = dst_hi {
                self.emit_bitfield(HI, ACC, false, 32, 63, OpWidth::W64)?;
                self.store_reg_to(dst_lo, ACC, OpWidth::W32)?;
                self.store_reg_to(dst_hi, HI, OpWidth::W32)?;
            } else {
                self.store_reg_to(dst_lo, ACC, OpWidth::W32)?;
            }
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn lower_div(
        &mut self,
        quot: VReg,
        rem: Option<VReg>,
        src1: VReg,
        src2: &SrcOperand,
        width: OpWidth,
        flags: FlagUpdate,
        signed: bool,
    ) -> Result<(), LowerError> {
        Self::require_no_flags(flags, "divide")?;
        if !matches!(width, OpWidth::W32 | OpWidth::W64) {
            return Err(LowerError::UnsupportedOp {
                op: format!("RISC-V AArch64 divide width {width:?}"),
            });
        }
        self.load_vreg_to(src1, ACC, width)?;
        self.load_src_to(src2, RHS, width)?;
        if rem.is_some() {
            self.emit_mov_reg(TMP0, ACC, width)?;
        }
        self.emit_dp2(ACC, ACC, RHS, if signed { 0b0011 } else { 0b0010 }, width)?;
        if let Some(rem) = rem {
            self.emit_dp3(HI, ACC, RHS, TMP0, 0, true, width)?; // MSUB
            self.store_reg_to(quot, ACC, width)?;
            self.store_reg_to(rem, HI, width)?;
        } else {
            self.store_reg_to(quot, ACC, width)?;
        }
        Ok(())
    }

    pub(super) fn lower_popcnt(
        &mut self,
        dst: VReg,
        src: VReg,
        width: OpWidth,
    ) -> Result<(), LowerError> {
        if !matches!(width, OpWidth::W32 | OpWidth::W64) {
            return Err(LowerError::UnsupportedOp {
                op: format!("RISC-V AArch64 POPCNT width {width:?}"),
            });
        }
        self.load_vreg_to(src, ACC, width)?;
        self.emit_bitfield(TMP0, ACC, false, 1, width.bits() - 1, width)?;
        self.emit_mov_imm(TMP1, 0x5555_5555_5555_5555, width)?;
        self.emit_logic_reg(TMP0, TMP0, TMP1, 0, false, width)?;
        self.emit_addsub_reg(ACC, ACC, TMP0, true, false, width)?;
        self.emit_bitfield(TMP0, ACC, false, 2, width.bits() - 1, width)?;
        self.emit_mov_imm(TMP1, 0x3333_3333_3333_3333, width)?;
        self.emit_logic_reg(ACC, ACC, TMP1, 0, false, width)?;
        self.emit_logic_reg(TMP0, TMP0, TMP1, 0, false, width)?;
        self.emit_addsub_reg(ACC, ACC, TMP0, false, false, width)?;
        self.emit_bitfield(TMP0, ACC, false, 4, width.bits() - 1, width)?;
        self.emit_addsub_reg(ACC, ACC, TMP0, false, false, width)?;
        self.emit_mov_imm(TMP1, 0x0f0f_0f0f_0f0f_0f0f, width)?;
        self.emit_logic_reg(ACC, ACC, TMP1, 0, false, width)?;
        for shift in [8, 16, 32] {
            if shift < width.bits() {
                self.emit_bitfield(TMP0, ACC, false, shift, width.bits() - 1, width)?;
                self.emit_addsub_reg(ACC, ACC, TMP0, false, false, width)?;
            }
        }
        self.emit_mov_imm(TMP1, if width == OpWidth::W32 { 0x3f } else { 0x7f }, width)?;
        self.emit_logic_reg(ACC, ACC, TMP1, 0, false, width)?;
        self.store_reg_to(dst, ACC, width)
    }

    pub(super) fn condition_code(cond: Condition) -> Result<u32, LowerError> {
        match cond {
            Condition::Eq => Ok(0),
            Condition::Ne => Ok(1),
            Condition::Uge => Ok(2),
            Condition::Ult => Ok(3),
            Condition::Negative => Ok(4),
            Condition::Positive => Ok(5),
            Condition::Overflow => Ok(6),
            Condition::NoOverflow => Ok(7),
            Condition::Ugt => Ok(8),
            Condition::Ule => Ok(9),
            Condition::Sge => Ok(10),
            Condition::Slt => Ok(11),
            Condition::Sgt => Ok(12),
            Condition::Sle => Ok(13),
            Condition::Always => Ok(14),
            Condition::Parity | Condition::NoParity => Err(LowerError::UnsupportedOp {
                op: format!("RISC-V AArch64 condition {cond:?}"),
            }),
        }
    }
}
