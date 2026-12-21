use super::super::*;

impl Aarch64Lowerer {
    pub(in crate::lower::aarch64) fn lower_subword_div(
        &mut self,
        quot: VReg,
        rem: Option<VReg>,
        src1: VReg,
        src2: &SrcOperand,
        width: OpWidth,
        signed: bool,
    ) -> Result<(), LowerError> {
        let quot = Self::dst_gpr_arm_or_x86(quot)?;
        let rem = rem.map(Self::dst_gpr_arm_or_x86).transpose()?;
        let src1 = Self::gpr_arm_or_x86(src1)?;
        let src2_reg = match src2 {
            SrcOperand::Reg(reg) => Some(Self::gpr_arm_or_x86(*reg)?),
            SrcOperand::Imm(_) | SrcOperand::Imm64(_) => None,
            other => {
                return Err(LowerError::UnsupportedOp {
                    op: format!("AArch64 native divide source {other:?}"),
                });
            }
        };

        let mut avoid = vec![quot, src1];
        if let Some(rem) = rem {
            avoid.push(rem);
        }
        if let Some(src2_reg) = src2_reg {
            avoid.push(src2_reg);
        }
        let scratches = Self::scratch_regs(&avoid, 2)?;
        let rn = scratches[0];
        let rm = scratches[1];
        let top_bit = width.bits() - 1;
        let opc = if signed { 0b00 } else { 0b10 };

        self.emit_scratch_save(&scratches);
        self.emit_bitfield(rn, src1, opc, 0, top_bit, OpWidth::W32)?;
        match (src2, src2_reg) {
            (SrcOperand::Reg(_), Some(src2_reg)) => {
                self.emit_bitfield(rm, src2_reg, opc, 0, top_bit, OpWidth::W32)?;
            }
            (SrcOperand::Imm(imm) | SrcOperand::Imm64(imm), None) => {
                let divisor = if signed {
                    let mask = width.mask() as i64;
                    let sign = 1_i64 << top_bit;
                    ((*imm & mask) ^ sign) - sign
                } else {
                    *imm & width.mask() as i64
                };
                self.emit_mov_imm(rm, divisor, OpWidth::W32)?;
            }
            _ => unreachable!("subword divide source already classified"),
        }

        let opcode2 = if signed { 0b0011 } else { 0b0010 };
        self.emit_dp2(quot, rn, rm, opcode2, OpWidth::W32)?;
        if let Some(rem) = rem {
            self.emit_dp3(rem, quot, rm, rn, 0b000, 1, OpWidth::W32)?;
        }
        if rem != Some(quot) {
            self.emit_bitfield(quot, quot, 0b10, 0, top_bit, OpWidth::W32)?;
        }
        if let Some(rem) = rem {
            self.emit_bitfield(rem, rem, 0b10, 0, top_bit, OpWidth::W32)?;
        }
        self.emit_scratch_restore(&scratches);
        Ok(())
    }

    pub(in crate::lower::aarch64) fn lower_div(
        &mut self,
        quot: VReg,
        rem: Option<VReg>,
        src1: VReg,
        src2: &SrcOperand,
        width: OpWidth,
        _flags_set: bool,
        signed: bool,
    ) -> Result<(), LowerError> {
        if !signed {
            if let (VReg::Imm(dividend), Some(divisor)) = (src1, Self::src_imm(src2)) {
                let emit_width = match width {
                    OpWidth::W8 | OpWidth::W16 | OpWidth::W32 => OpWidth::W32,
                    OpWidth::W64 => OpWidth::W64,
                    other => {
                        return Err(LowerError::UnsupportedOp {
                            op: format!("AArch64 native divide width {other:?}"),
                        });
                    }
                };
                let dividend = (dividend as u64) & width.mask();
                let divisor = (divisor as u64) & width.mask();
                if divisor != 0 {
                    let quot_dst = Self::dst_gpr_arm_or_x86(quot)?;
                    let quotient = dividend / divisor;
                    if !self.try_emit_movn_single(quot_dst, quotient, emit_width)? {
                        self.emit_mov_imm(quot_dst, quotient as i64, emit_width)?;
                    }
                    if let Some(rem) = rem {
                        let rem_dst = Self::dst_gpr_arm_or_x86(rem)?;
                        let remainder = dividend % divisor;
                        if !self.try_emit_movn_single(rem_dst, remainder, emit_width)? {
                            self.emit_mov_imm(rem_dst, remainder as i64, emit_width)?;
                        }
                    }
                    return Ok(());
                }
            }
        } else if let (VReg::Imm(dividend), Some(divisor)) = (src1, Self::src_imm(src2)) {
            let emit_width = match width {
                OpWidth::W8 | OpWidth::W16 | OpWidth::W32 => OpWidth::W32,
                OpWidth::W64 => OpWidth::W64,
                other => {
                    return Err(LowerError::UnsupportedOp {
                        op: format!("AArch64 native divide width {other:?}"),
                    });
                }
            };
            let bits = width.bits();
            let mask = width.mask();
            let sign_extend = |value: u64| -> i128 {
                let shift = 128 - bits;
                (((value & mask) as u128) << shift) as i128 >> shift
            };
            let dividend = sign_extend(dividend as u64);
            let divisor = sign_extend(divisor as u64);
            if divisor == 0 {
                return Err(LowerError::UnsupportedOp {
                    op: "AArch64 native signed immediate divide by zero".into(),
                });
            }
            let quotient = dividend / divisor;
            let remainder = dividend % divisor;
            let qmin = -(1_i128 << (bits - 1));
            let qmax = (1_i128 << (bits - 1)) - 1;
            if quotient < qmin || quotient > qmax {
                return Err(LowerError::UnsupportedOp {
                    op: "AArch64 native signed immediate divide overflow".into(),
                });
            }
            let quot_dst = Self::dst_gpr_arm_or_x86(quot)?;
            let quotient = (quotient as u64) & mask;
            if !self.try_emit_movn_single(quot_dst, quotient, emit_width)? {
                self.emit_mov_imm(quot_dst, quotient as i64, emit_width)?;
            }
            if let Some(rem) = rem {
                let rem_dst = Self::dst_gpr_arm_or_x86(rem)?;
                let remainder = (remainder as u64) & mask;
                if !self.try_emit_movn_single(rem_dst, remainder, emit_width)? {
                    self.emit_mov_imm(rem_dst, remainder as i64, emit_width)?;
                }
            }
            return Ok(());
        }
        if Self::src_imm(src2).map(|imm| (imm as u64) & width.mask()) == Some(1) {
            let quot = Self::dst_gpr_arm_or_x86(quot)?;
            let rn = Self::gpr_arm_or_x86(src1)?;
            match width {
                OpWidth::W8 | OpWidth::W16 => {
                    if quot != rn {
                        self.emit_mov_reg(quot, rn, OpWidth::W32)?;
                    }
                    self.emit_bitfield(quot, quot, 0b10, 0, width.bits() - 1, OpWidth::W32)?;
                    if let Some(rem) = rem {
                        self.emit_mov_imm(Self::dst_gpr_arm_or_x86(rem)?, 0, OpWidth::W32)?;
                    }
                }
                OpWidth::W32 | OpWidth::W64 => {
                    if width != OpWidth::W64 || quot != rn {
                        self.emit_mov_reg(quot, rn, width)?;
                    }
                    if let Some(rem) = rem {
                        self.emit_mov_imm(Self::dst_gpr_arm_or_x86(rem)?, 0, width)?;
                    }
                }
                other => {
                    return Err(LowerError::UnsupportedOp {
                        op: format!("AArch64 native divide width {other:?}"),
                    });
                }
            }
            return Ok(());
        }
        if signed {
            if let Some(imm) = Self::src_imm(src2) {
                if ((imm as u64) & width.mask()) == width.mask() {
                    if let Some(rem) = rem {
                        if quot == rem {
                            return Err(LowerError::UnsupportedOp {
                                op: "AArch64 native signed neg-one divide quotient/remainder overlap"
                                    .into(),
                            });
                        }
                        self.lower_neg(quot, src1, false, width)?;
                        let emit_width = match width {
                            OpWidth::W8 | OpWidth::W16 | OpWidth::W32 => OpWidth::W32,
                            OpWidth::W64 => OpWidth::W64,
                            other => {
                                return Err(LowerError::UnsupportedOp {
                                    op: format!(
                                        "AArch64 native signed neg-one divide width {other:?}"
                                    ),
                                });
                            }
                        };
                        return self.emit_mov_imm(Self::dst_gpr(rem)?, 0, emit_width);
                    }
                    return match width {
                        OpWidth::W8 | OpWidth::W16 | OpWidth::W32 | OpWidth::W64 => {
                            self.lower_neg(quot, src1, false, width)
                        }
                        other => Err(LowerError::UnsupportedOp {
                            op: format!("AArch64 native signed neg-one divide width {other:?}"),
                        }),
                    };
                }
            }
        }
        if !signed {
            if let Some(imm) = Self::src_imm(src2) {
                let divisor = (imm as u64) & width.mask();
                let subword_rem = rem.is_some() && matches!(width, OpWidth::W8 | OpWidth::W16);
                if divisor.is_power_of_two() && divisor > 1 && !subword_rem {
                    if let Some(rem) = rem {
                        let emit_width = match width {
                            OpWidth::W8 | OpWidth::W16 => OpWidth::W32,
                            OpWidth::W32 | OpWidth::W64 => width,
                            other => {
                                return Err(LowerError::UnsupportedOp {
                                    op: format!("AArch64 native divide width {other:?}"),
                                });
                            }
                        };
                        let quot = Self::dst_gpr_arm_or_x86(quot)?;
                        let rem = Self::dst_gpr_arm_or_x86(rem)?;
                        let rn = Self::gpr_arm_or_x86(src1)?;
                        let shift = divisor.trailing_zeros();
                        let mask = (divisor - 1) as i64;
                        let (n, immr, imms) = Self::logical_bitmask_imm(mask, emit_width)?;
                        if quot == rem {
                            return self.emit_logic_imm(rem, rn, 0b00, n, immr, imms, emit_width);
                        }
                        if quot == rn {
                            self.emit_logic_imm(rem, rn, 0b00, n, immr, imms, emit_width)?;
                            return self.emit_bitfield(
                                quot,
                                rn,
                                0b10,
                                shift,
                                width.bits() - 1,
                                emit_width,
                            );
                        }
                        self.emit_bitfield(quot, rn, 0b10, shift, width.bits() - 1, emit_width)?;
                        return self.emit_logic_imm(rem, rn, 0b00, n, immr, imms, emit_width);
                    }
                    let emit_width = match width {
                        OpWidth::W8 | OpWidth::W16 => OpWidth::W32,
                        OpWidth::W32 | OpWidth::W64 => width,
                        other => {
                            return Err(LowerError::UnsupportedOp {
                                op: format!("AArch64 native divide width {other:?}"),
                            });
                        }
                    };
                    return self.emit_bitfield(
                        Self::dst_gpr_arm_or_x86(quot)?,
                        Self::gpr_arm_or_x86(src1)?,
                        0b10,
                        divisor.trailing_zeros(),
                        width.bits() - 1,
                        emit_width,
                    );
                }
            }
        } else if rem.is_none() {
            if let Some(imm) = Self::src_imm(src2) {
                let divisor = (imm as u64) & width.mask();
                let bits = width.bits();
                if divisor.is_power_of_two() && divisor > 1 && divisor < (1_u64 << (bits - 1)) {
                    let emit_width = match width {
                        OpWidth::W32 | OpWidth::W64 => width,
                        other => {
                            return Err(LowerError::UnsupportedOp {
                                op: format!(
                                    "AArch64 native signed power-of-two divide width {other:?}"
                                ),
                            });
                        }
                    };
                    let quot = Self::dst_gpr(quot)?;
                    let rn = Self::gpr(src1)?;
                    let shift = divisor.trailing_zeros();
                    if quot == rn {
                        let scratches = Self::scratch_regs(&[quot, rn], 1)?;
                        let sign = scratches[0];
                        self.emit_scratch_save(&scratches);
                        self.emit_bitfield(sign, rn, 0b00, bits - 1, bits - 1, emit_width)?;
                        self.emit_addsub_shifted(
                            quot,
                            rn,
                            sign,
                            false,
                            false,
                            1,
                            bits - shift,
                            emit_width,
                        )?;
                        self.emit_bitfield(quot, quot, 0b00, shift, bits - 1, emit_width)?;
                        self.emit_scratch_restore(&scratches);
                        return Ok(());
                    }
                    self.emit_bitfield(quot, rn, 0b00, bits - 1, bits - 1, emit_width)?;
                    self.emit_addsub_shifted(
                        quot,
                        rn,
                        quot,
                        false,
                        false,
                        1,
                        bits - shift,
                        emit_width,
                    )?;
                    return self.emit_bitfield(quot, quot, 0b00, shift, bits - 1, emit_width);
                }
            }
        }
        if matches!(width, OpWidth::W8 | OpWidth::W16) {
            return self.lower_subword_div(quot, rem, src1, src2, width, signed);
        }
        let quot = Self::dst_gpr_arm_or_x86(quot)?;
        let rn = Self::gpr_arm_or_x86(src1)?;
        let mut scratch = None;
        let rm = match src2 {
            SrcOperand::Reg(src2) => Self::gpr_arm_or_x86(*src2)?,
            SrcOperand::Imm(imm) | SrcOperand::Imm64(imm) => {
                let mut avoid = vec![quot, rn];
                if let Some(rem) = rem {
                    avoid.push(Self::dst_gpr_arm_or_x86(rem)?);
                }
                let scratches = Self::scratch_regs(&avoid, 1)?;
                let rm = scratches[0];
                self.emit_scratch_save(&scratches);
                let divisor = (i128::from(*imm) & i128::from(width.mask())) as i64;
                self.emit_mov_imm(rm, divisor, width)?;
                scratch = Some(scratches);
                rm
            }
            other => {
                return Err(LowerError::UnsupportedOp {
                    op: format!("AArch64 native divide source {other:?}"),
                });
            }
        };
        self.lower_div_regs(quot, rem, rn, rm, width, signed)?;
        if let Some(scratch) = scratch {
            self.emit_scratch_restore(&scratch);
        }
        Ok(())
    }
}
