use super::super::*;

impl Aarch64Lowerer {
    pub(in crate::lower::aarch64) fn emit_addsub_shifted(
        &mut self,
        dst: u8,
        rn: u8,
        rm: u8,
        subtract: bool,
        set_flags: bool,
        shift: u32,
        amount: u32,
        width: OpWidth,
    ) -> Result<(), LowerError> {
        let sf = Self::sf(width)?;
        self.emit(
            (sf << 31)
                | ((subtract as u32) << 30)
                | ((set_flags as u32) << 29)
                | (0b01011 << 24)
                | (shift << 22)
                | ((rm as u32) << 16)
                | (amount << 10)
                | ((rn as u32) << 5)
                | (dst as u32),
        );
        Ok(())
    }

    pub(in crate::lower::aarch64) fn emit_addsub_reg(
        &mut self,
        dst: u8,
        rn: u8,
        rm: u8,
        subtract: bool,
        set_flags: bool,
        width: OpWidth,
    ) -> Result<(), LowerError> {
        self.emit_addsub_shifted(dst, rn, rm, subtract, set_flags, 0, 0, width)
    }

    pub(in crate::lower::aarch64) fn emit_addsub_extended(
        &mut self,
        dst: u8,
        rn: u8,
        rm: u8,
        subtract: bool,
        set_flags: bool,
        option: u32,
        amount: u32,
        width: OpWidth,
    ) -> Result<(), LowerError> {
        let sf = Self::sf(width)?;
        self.emit(
            (sf << 31)
                | ((subtract as u32) << 30)
                | ((set_flags as u32) << 29)
                | (0b01011 << 24)
                | (1 << 21)
                | ((rm as u32) << 16)
                | (option << 13)
                | (amount << 10)
                | ((rn as u32) << 5)
                | (dst as u32),
        );
        Ok(())
    }

    pub(in crate::lower::aarch64) fn emit_addsub_carry(
        &mut self,
        dst: u8,
        rn: u8,
        rm: u8,
        subtract: bool,
        set_flags: bool,
        width: OpWidth,
    ) -> Result<(), LowerError> {
        let sf = Self::sf(width)?;
        self.emit(
            (sf << 31)
                | ((subtract as u32) << 30)
                | ((set_flags as u32) << 29)
                | (0b11010000 << 21)
                | ((rm as u32) << 16)
                | ((rn as u32) << 5)
                | (dst as u32),
        );
        Ok(())
    }

    pub(in crate::lower::aarch64) fn emit_addsub_imm(
        &mut self,
        dst: u8,
        rn: u8,
        imm: i64,
        subtract: bool,
        set_flags: bool,
        width: OpWidth,
    ) -> Result<(), LowerError> {
        if imm < 0 {
            return Err(LowerError::InvalidOperand {
                op: if subtract { "SUB" } else { "ADD" }.into(),
                operand: format!("negative immediate {imm}"),
            });
        }
        let imm = imm as u64;
        let (shift, imm12) = if imm <= 0xfff {
            (0, imm as u32)
        } else if imm & 0xfff == 0 && (imm >> 12) <= 0xfff {
            (1, (imm >> 12) as u32)
        } else {
            return Err(LowerError::InvalidOperand {
                op: if subtract { "SUB" } else { "ADD" }.into(),
                operand: format!("immediate {imm:#x} does not fit AArch64 add/sub immediate"),
            });
        };
        let sf = Self::sf(width)?;
        self.emit(
            (sf << 31)
                | ((subtract as u32) << 30)
                | ((set_flags as u32) << 29)
                | (0b10001 << 24)
                | (shift << 22)
                | (imm12 << 10)
                | ((rn as u32) << 5)
                | (dst as u32),
        );
        Ok(())
    }

    pub(in crate::lower::aarch64) fn addsub_imm_fits(imm: u64) -> bool {
        imm <= 0xfff || (imm & 0xfff == 0 && (imm >> 12) <= 0xfff)
    }

    pub(in crate::lower::aarch64) fn canonical_addsub_imm(
        imm: i64,
        subtract: bool,
        width: OpWidth,
    ) -> Option<(bool, i64)> {
        let value = match width {
            OpWidth::W32 => u64::from(imm as u32),
            OpWidth::W64 => imm as u64,
            _ => return None,
        };
        if Self::addsub_imm_fits(value) {
            return i64::try_from(value).ok().map(|imm| (subtract, imm));
        }

        let negated = value.wrapping_neg() & width.mask();
        if negated != 0 && Self::addsub_imm_fits(negated) {
            return i64::try_from(negated).ok().map(|imm| (!subtract, imm));
        }

        None
    }

    pub(in crate::lower::aarch64) fn canonical_subword_addsub_imm(
        imm: i64,
        subtract: bool,
        width: OpWidth,
    ) -> Option<(bool, u64)> {
        if !matches!(width, OpWidth::W8 | OpWidth::W16) {
            return None;
        }

        let value = (imm as u64) & width.mask();
        if Self::addsub_imm_fits(value) {
            return Some((subtract, value));
        }

        let negated = value.wrapping_neg() & width.mask();
        if negated != 0 && Self::addsub_imm_fits(negated) {
            return Some((!subtract, negated));
        }

        None
    }

    pub(in crate::lower::aarch64) fn direct_addr_reg(addr: &Address) -> Option<VReg> {
        match addr {
            Address::Direct(reg) => Some(*reg),
            _ => None,
        }
    }

    pub(in crate::lower::aarch64) fn writeback_add_parts(kind: &OpKind) -> Option<(VReg, i64)> {
        match kind {
            OpKind::Add {
                dst,
                src1,
                src2,
                width: OpWidth::W64,
                flags,
            } if *dst == *src1 && !flags.updates_any() => Some((*dst, Self::src_imm(src2)?)),
            _ => None,
        }
    }

    pub(in crate::lower::aarch64) fn signed_addsub_imm_fits(offset: i64) -> bool {
        let imm = if offset < 0 {
            match offset.checked_neg() {
                Some(value) => value,
                None => return false,
            }
        } else {
            offset
        } as u64;

        imm <= 0xfff || (imm & 0xfff == 0 && (imm >> 12) <= 0xfff)
    }

    pub(in crate::lower::aarch64) fn emit_add_signed_imm(
        &mut self,
        dst: u8,
        rn: u8,
        offset: i64,
        width: OpWidth,
    ) -> Result<(), LowerError> {
        let (subtract, imm) = if offset < 0 {
            (
                true,
                offset
                    .checked_neg()
                    .ok_or_else(|| LowerError::InvalidOperand {
                        op: "AArch64 native signed immediate".into(),
                        operand: format!("{offset:#x}"),
                    })?,
            )
        } else {
            (false, offset)
        };
        self.emit_addsub_imm(dst, rn, imm, subtract, false, width)
    }

    pub(in crate::lower::aarch64) fn lower_addsub(
        &mut self,
        dst: VReg,
        src1: VReg,
        src2: &SrcOperand,
        subtract: bool,
        set_flags: bool,
        width: OpWidth,
    ) -> Result<(), LowerError> {
        if let Some((dst_reg, result)) =
            Self::x86_partial_write_scratch(dst, width, &[src1], &[src2])?
        {
            let scratches = [result];
            self.emit_scratch_save(&scratches);
            self.lower_addsub(
                Self::arm_x_reg(result),
                src1,
                src2,
                subtract,
                set_flags,
                width,
            )?;
            self.emit_bitfield(dst_reg, result, 0b01, 0, width.bits() - 1, OpWidth::W64)?;
            self.emit_scratch_restore(&scratches);
            return Ok(());
        }

        if matches!(width, OpWidth::W8 | OpWidth::W16) {
            if set_flags {
                return self.lower_subword_addsub_with_flags(dst, src1, src2, subtract, width);
            }
            return self.lower_subword_addsub(dst, src1, src2, subtract, width);
        }

        let dst = Self::dst_or_zero_for_flags_arm_or_x86(dst, set_flags)?;
        if src1 == VReg::Imm(0) {
            if !subtract && !set_flags {
                if let SrcOperand::Reg(reg) = src2 {
                    let rm = Self::gpr(*reg)?;
                    if width == OpWidth::W64 && dst == rm {
                        return Ok(());
                    }
                    return self.emit_mov_reg(dst, rm, width);
                }
            }

            match src2 {
                SrcOperand::Shifted {
                    reg,
                    shift: ShiftOp::Ror,
                    amount,
                } => {
                    if !matches!(width, OpWidth::W32 | OpWidth::W64) {
                        return Err(LowerError::UnsupportedOp {
                            op: format!("AArch64 native zero-base add/sub width {width:?}"),
                        });
                    }
                    return self.lower_addsub_materialized_ror_src2(
                        dst,
                        31,
                        Self::gpr(*reg)?,
                        *amount,
                        subtract,
                        set_flags,
                        width,
                    );
                }
                SrcOperand::Reg(_) | SrcOperand::Shifted { .. } => {
                    if !matches!(width, OpWidth::W32 | OpWidth::W64) {
                        return Err(LowerError::UnsupportedOp {
                            op: format!("AArch64 native zero-base add/sub width {width:?}"),
                        });
                    }
                    let (rm, shift, amount) = Self::addsub_src2(src2, width)?;
                    return self.emit_addsub_shifted(
                        dst, 31, rm, subtract, set_flags, shift, amount, width,
                    );
                }
                SrcOperand::Extended { .. } => {
                    if !matches!(width, OpWidth::W32 | OpWidth::W64) {
                        return Err(LowerError::UnsupportedOp {
                            op: format!("AArch64 native zero-base add/sub width {width:?}"),
                        });
                    }
                    let (rm, option, amount) = Self::addsub_ext_src2(src2)?;
                    if dst == 31 {
                        return self
                            .emit_zero_base_extended_flags(rm, option, amount, subtract, width);
                    }
                    // dst = extend(rm) << amount (no SP). Fold in the subtract
                    // sign and/or flag update with an XZR-based shifted add/sub
                    // (Rn = 31 is XZR in the shifted-register encoding).
                    self.emit_zero_base_extended(dst, rm, option, amount, width)?;
                    if subtract || set_flags {
                        return self.emit_addsub_reg(dst, 31, dst, subtract, set_flags, width);
                    }
                    return Ok(());
                }
                _ => {}
            }

            if let SrcOperand::Imm(imm) | SrcOperand::Imm64(imm) = src2 {
                let is_zero = match width {
                    OpWidth::W32 => *imm as u32 == 0,
                    OpWidth::W64 => *imm == 0,
                    _ => false,
                };
                if set_flags {
                    if is_zero {
                        return self.emit_addsub_reg(dst, 31, 31, subtract, true, width);
                    }
                    let bits = match width {
                        OpWidth::W32 => u64::from(*imm as u32),
                        OpWidth::W64 => *imm as u64,
                        _ => unreachable!(),
                    };
                    if dst == 31 {
                        let sign_bit = width.sign_bit();
                        let clears_flags = if subtract {
                            (bits & sign_bit) != 0 && bits != sign_bit
                        } else {
                            (bits & sign_bit) == 0
                        };
                        if clears_flags {
                            return self.emit_sysreg(31, ArmReg::Nzcv, false);
                        }
                        return Err(LowerError::UnsupportedOp {
                            op: format!(
                                "AArch64 native flag-setting zero-base {} with nonzero immediate needs a destination scratch",
                                if subtract { "Sub" } else { "Add" }
                            ),
                        });
                    }
                    if !self.try_emit_movn_single(dst, bits, width)? {
                        self.emit_mov_imm(dst, *imm, width)?;
                    }
                    return self.emit_addsub_reg(dst, 31, dst, subtract, true, width);
                }

                let value = if subtract {
                    (*imm).wrapping_neg()
                } else {
                    *imm
                };
                let bits = match width {
                    OpWidth::W32 => u64::from(value as u32),
                    OpWidth::W64 => value as u64,
                    _ => unreachable!(),
                };
                if self.try_emit_movn_single(dst, bits, width)? {
                    return Ok(());
                }
                return self.emit_mov_imm(dst, value, width);
            }
        }

        let rn = Self::gpr_arm_or_x86(src1)?;
        let is_zero_imm = |imm: i64| match width {
            OpWidth::W32 => imm as u32 == 0,
            OpWidth::W64 => imm == 0,
            _ => false,
        };
        if !set_flags {
            match src2 {
                SrcOperand::Reg(reg) if *reg == VReg::Imm(0) => {
                    if width == OpWidth::W64 && dst == rn {
                        return Ok(());
                    }
                    return self.emit_mov_reg(dst, rn, width);
                }
                SrcOperand::Imm(imm) | SrcOperand::Imm64(imm) if is_zero_imm(*imm) => {
                    if width == OpWidth::W64 && dst == rn {
                        return Ok(());
                    }
                    return self.emit_mov_reg(dst, rn, width);
                }
                _ => {}
            }
        }
        match src2 {
            SrcOperand::Shifted {
                reg,
                shift: ShiftOp::Ror,
                amount,
            } => self.lower_addsub_materialized_ror_src2(
                dst,
                rn,
                Self::gpr(*reg)?,
                *amount,
                subtract,
                set_flags,
                width,
            ),
            SrcOperand::Reg(_) | SrcOperand::Shifted { .. } => {
                let (rm, shift, amount) = Self::addsub_src2(src2, width)?;
                self.emit_addsub_shifted(dst, rn, rm, subtract, set_flags, shift, amount, width)
            }
            SrcOperand::Extended { .. } => {
                let (rm, option, amount) = Self::addsub_ext_src2(src2)?;
                self.emit_addsub_extended(dst, rn, rm, subtract, set_flags, option, amount, width)
            }
            SrcOperand::Imm(imm) | SrcOperand::Imm64(imm) => {
                match Self::canonical_addsub_imm(*imm, subtract, width) {
                    Some((subtract, imm)) => {
                        self.emit_addsub_imm(dst, rn, imm, subtract, set_flags, width)
                    }
                    None => self.emit_addsub_constant(dst, rn, *imm, subtract, set_flags, width),
                }
            }
        }
    }

    /// Add or subtract a constant that has no immediate encoding, such as one
    /// that constant propagation moved out of a register. The constant is built
    /// in the destination, or in a saved scratch register when the destination
    /// is also the base or is the zero register.
    fn emit_addsub_constant(
        &mut self,
        dst: u8,
        rn: u8,
        constant: i64,
        subtract: bool,
        set_flags: bool,
        width: OpWidth,
    ) -> Result<(), LowerError> {
        if dst != 31 && dst != rn {
            self.emit_mov_imm_best(dst, constant, width)?;
            return self.emit_addsub_reg(dst, rn, dst, subtract, set_flags, width);
        }

        let scratches = Self::scratch_regs(&[dst, rn], 1)?;
        let rm = scratches[0];
        self.emit_scratch_save(&scratches);
        self.emit_mov_imm_best(rm, constant, width)?;
        self.emit_addsub_reg(dst, rn, rm, subtract, set_flags, width)?;
        self.emit_scratch_restore(&scratches);
        Ok(())
    }

    pub(in crate::lower::aarch64) fn lower_addsub_materialized_ror_src2(
        &mut self,
        dst: u8,
        rn: u8,
        rm: u8,
        amount: u8,
        subtract: bool,
        set_flags: bool,
        width: OpWidth,
    ) -> Result<(), LowerError> {
        let amount = u32::from(amount) & (width.bits() - 1);
        if amount == 0 {
            return self.emit_addsub_reg(dst, rn, rm, subtract, set_flags, width);
        }
        if dst == 31 {
            return Err(LowerError::UnsupportedOp {
                op: "AArch64 native add/sub ROR source needs a writable destination scratch".into(),
            });
        }
        if dst == rn {
            return Err(LowerError::UnsupportedOp {
                op: "AArch64 native add/sub ROR source with destination aliased to base".into(),
            });
        }
        self.lower_shift_imm(dst, rm, i64::from(amount), ShiftOp::Ror, width)?;
        self.emit_addsub_reg(dst, rn, dst, subtract, set_flags, width)
    }

    pub(in crate::lower::aarch64) fn lower_subword_addsub(
        &mut self,
        dst: VReg,
        src1: VReg,
        src2: &SrcOperand,
        subtract: bool,
        width: OpWidth,
    ) -> Result<(), LowerError> {
        let dst = Self::dst_gpr_arm_or_x86(dst)?;
        let top_bit = width.bits() - 1;
        if let SrcOperand::Reg(reg) = src2 {
            if *reg == VReg::Imm(0) {
                if src1 == VReg::Imm(0) {
                    return self.emit_mov_imm(dst, 0, OpWidth::W32);
                }
                return self.emit_bitfield(
                    dst,
                    Self::gpr_arm_or_x86(src1)?,
                    0b10,
                    0,
                    top_bit,
                    OpWidth::W32,
                );
            }
            if !subtract && src1 == VReg::Imm(0) {
                return self.emit_bitfield(
                    dst,
                    Self::gpr_arm_or_x86(*reg)?,
                    0b10,
                    0,
                    top_bit,
                    OpWidth::W32,
                );
            }
        }

        if let SrcOperand::Imm(imm) | SrcOperand::Imm64(imm) = src2 {
            if src1 == VReg::Imm(0) {
                let value = (*imm as u64) & width.mask();
                let result = if subtract {
                    value.wrapping_neg() & width.mask()
                } else {
                    value
                };
                return self.emit_mov_imm(dst, result as i64, OpWidth::W32);
            }
        }

        if src1 == VReg::Imm(0) {
            match src2 {
                SrcOperand::Reg(_) => {
                    let (rm, shift, amount) = Self::addsub_src2(src2, OpWidth::W32)?;
                    self.emit_addsub_shifted(
                        dst,
                        31,
                        rm,
                        subtract,
                        false,
                        shift,
                        amount,
                        OpWidth::W32,
                    )?;
                    return self.emit_bitfield(dst, dst, 0b10, 0, top_bit, OpWidth::W32);
                }
                SrcOperand::Shifted {
                    reg,
                    shift: ShiftOp::Ror,
                    amount,
                } => {
                    self.lower_addsub_materialized_ror_src2(
                        dst,
                        31,
                        Self::gpr_arm_or_x86(*reg)?,
                        *amount,
                        subtract,
                        false,
                        OpWidth::W64,
                    )?;
                    return self.emit_bitfield(dst, dst, 0b10, 0, top_bit, OpWidth::W32);
                }
                SrcOperand::Shifted { .. } => {
                    let (rm, shift, amount) = Self::addsub_src2(src2, OpWidth::W64)?;
                    self.emit_addsub_shifted(
                        dst,
                        31,
                        rm,
                        subtract,
                        false,
                        shift,
                        amount,
                        OpWidth::W64,
                    )?;
                    return self.emit_bitfield(dst, dst, 0b10, 0, top_bit, OpWidth::W32);
                }
                SrcOperand::Extended { .. } => {
                    let (rm, option, amount) = Self::addsub_ext_src2(src2)?;
                    // dst = extend(rm) << amount (no SP); negate via an
                    // XZR-based reg sub when subtracting, then truncate to the
                    // subword width. The old `emit_addsub_extended(dst, 31, ..)`
                    // used SP (Rn = 31) as the base.
                    self.emit_zero_base_extended(dst, rm, option, amount, OpWidth::W64)?;
                    if subtract {
                        self.emit_addsub_reg(dst, 31, dst, true, false, OpWidth::W64)?;
                    }
                    return self.emit_bitfield(dst, dst, 0b10, 0, top_bit, OpWidth::W32);
                }
                _ => {}
            }
        }

        let rn = Self::gpr_arm_or_x86(src1)?;

        match src2 {
            SrcOperand::Reg(reg) => {
                self.emit_addsub_reg(
                    dst,
                    rn,
                    Self::gpr_arm_or_x86(*reg)?,
                    subtract,
                    false,
                    OpWidth::W32,
                )?;
            }
            SrcOperand::Shifted {
                reg,
                shift: ShiftOp::Ror,
                amount,
            } => {
                self.lower_addsub_materialized_ror_src2(
                    dst,
                    rn,
                    Self::gpr_arm_or_x86(*reg)?,
                    *amount,
                    subtract,
                    false,
                    OpWidth::W64,
                )?;
            }
            SrcOperand::Shifted { .. } => {
                let (rm, shift, amount) = Self::addsub_src2(src2, OpWidth::W64)?;
                self.emit_addsub_shifted(
                    dst,
                    rn,
                    rm,
                    subtract,
                    false,
                    shift,
                    amount,
                    OpWidth::W64,
                )?;
            }
            SrcOperand::Extended { .. } => {
                let (rm, option, amount) = Self::addsub_ext_src2(src2)?;
                self.emit_addsub_extended(
                    dst,
                    rn,
                    rm,
                    subtract,
                    false,
                    option,
                    amount,
                    OpWidth::W64,
                )?;
            }
            SrcOperand::Imm(imm) | SrcOperand::Imm64(imm) => {
                let (subtract, imm) = Self::canonical_subword_addsub_imm(*imm, subtract, width)
                    .unwrap_or((subtract, (*imm as u64) & width.mask()));
                if imm == 0 {
                    return self.emit_bitfield(dst, rn, 0b10, 0, top_bit, OpWidth::W32);
                }

                let lo = imm & 0xfff;
                let hi = imm & !0xfff;
                let mut emitted = false;
                if lo != 0 {
                    self.emit_addsub_imm(dst, rn, lo as i64, subtract, false, OpWidth::W32)?;
                    emitted = true;
                }
                if hi != 0 {
                    self.emit_addsub_imm(
                        dst,
                        if emitted { dst } else { rn },
                        hi as i64,
                        subtract,
                        false,
                        OpWidth::W32,
                    )?;
                }
            }
        }

        self.emit_bitfield(dst, dst, 0b10, 0, top_bit, OpWidth::W32)
    }

    pub(in crate::lower::aarch64) fn emit_shifted_subword_addsub_operand(
        &mut self,
        dst: u8,
        src: u8,
        width: OpWidth,
    ) -> Result<(), LowerError> {
        let top_bit = width.bits() - 1;
        let shift = OpWidth::W32.bits() - width.bits();
        self.emit_bitfield(dst, src, 0b10, 0, top_bit, OpWidth::W32)?;
        self.emit_logic_shifted(dst, 31, dst, 0b01, false, 0, shift, OpWidth::W32)
    }

    pub(in crate::lower::aarch64) fn lower_subword_addsub_with_flags(
        &mut self,
        dst: VReg,
        src1: VReg,
        src2: &SrcOperand,
        subtract: bool,
        width: OpWidth,
    ) -> Result<(), LowerError> {
        let dst_reg = Self::dst_or_zero_for_flags_arm_or_x86(dst, true)?;
        let rn = Self::gpr_arm_or_x86(src1)?;
        let rm = match src2 {
            SrcOperand::Reg(reg) => Some(Self::gpr_arm_or_x86(*reg)?),
            SrcOperand::Imm(_) | SrcOperand::Imm64(_) => None,
            other => {
                return Err(LowerError::UnsupportedOp {
                    op: format!("AArch64 native subword add/sub source {other:?}"),
                });
            }
        };

        let mut avoid = vec![dst_reg, rn];
        if let Some(rm) = rm {
            avoid.push(rm);
        }
        let scratches = Self::scratch_regs(&avoid, 2)?;
        let lhs = scratches[0];
        let rhs = scratches[1];
        let shift = OpWidth::W32.bits() - width.bits();

        self.emit_scratch_save(&scratches);
        self.emit_shifted_subword_addsub_operand(lhs, rn, width)?;
        match src2 {
            SrcOperand::Reg(_) => {
                self.emit_shifted_subword_addsub_operand(rhs, rm.unwrap(), width)?;
            }
            SrcOperand::Imm(imm) | SrcOperand::Imm64(imm) => {
                let imm = ((*imm as u64) & width.mask()) << shift;
                self.emit_mov_imm(rhs, imm as i64, OpWidth::W32)?;
            }
            _ => unreachable!(),
        }

        self.emit_addsub_reg(dst_reg, lhs, rhs, subtract, true, OpWidth::W32)?;
        if dst_reg != 31 {
            self.emit_logic_shifted(dst_reg, 31, dst_reg, 0b01, false, 1, shift, OpWidth::W32)?;
        }
        self.emit_scratch_restore(&scratches);
        Ok(())
    }

    pub(in crate::lower::aarch64) fn lower_addsub_carry(
        &mut self,
        dst: VReg,
        src1: VReg,
        src2: &SrcOperand,
        subtract: bool,
        set_flags: bool,
        width: OpWidth,
    ) -> Result<(), LowerError> {
        if let Some((dst_reg, result)) =
            Self::x86_partial_write_scratch(dst, width, &[src1], &[src2])?
        {
            let scratches = [result];
            self.emit_scratch_save(&scratches);
            self.lower_addsub_carry(
                Self::arm_x_reg(result),
                src1,
                src2,
                subtract,
                set_flags,
                width,
            )?;
            self.emit_bitfield(dst_reg, result, 0b01, 0, width.bits() - 1, OpWidth::W64)?;
            self.emit_scratch_restore(&scratches);
            return Ok(());
        }

        if matches!(width, OpWidth::W8 | OpWidth::W16) {
            if set_flags {
                return self
                    .lower_subword_addsub_carry_with_flags(dst, src1, src2, subtract, width);
            }
            return self.lower_subword_addsub_carry(dst, src1, src2, subtract, width);
        }

        let dst = Self::dst_or_zero_for_flags_arm_or_x86(dst, set_flags)?;
        let rn = Self::gpr_arm_or_x86(src1)?;
        match src2 {
            SrcOperand::Reg(reg) => self.emit_addsub_carry(
                dst,
                rn,
                Self::gpr_arm_or_x86(*reg)?,
                subtract,
                set_flags,
                width,
            ),
            SrcOperand::Imm(imm) | SrcOperand::Imm64(imm) => {
                let value = match width {
                    OpWidth::W32 => u64::from(*imm as u32),
                    OpWidth::W64 => *imm as u64,
                    _ => {
                        return Err(LowerError::UnsupportedOp {
                            op: format!("AArch64 native add/sub carry width {width:?}"),
                        });
                    }
                };
                if value == 0 {
                    self.emit_addsub_carry(dst, rn, 31, subtract, set_flags, width)
                } else if value == width.mask() {
                    self.emit_addsub_carry(dst, rn, 31, !subtract, set_flags, width)
                } else if dst != 31 && dst != rn {
                    self.emit_mov_imm(dst, value as i64, width)?;
                    self.emit_addsub_carry(dst, rn, dst, subtract, set_flags, width)
                } else {
                    let scratches = Self::scratch_regs(&[dst, rn], 1)?;
                    let rm = scratches[0];
                    self.emit_scratch_save(&scratches);
                    self.emit_mov_imm(rm, value as i64, width)?;
                    self.emit_addsub_carry(dst, rn, rm, subtract, set_flags, width)?;
                    self.emit_scratch_restore(&scratches);
                    Ok(())
                }
            }
            other => Err(LowerError::UnsupportedOp {
                op: format!("AArch64 native add/sub carry source {other:?}"),
            }),
        }
    }

    pub(in crate::lower::aarch64) fn lower_subword_addsub_carry(
        &mut self,
        dst: VReg,
        src1: VReg,
        src2: &SrcOperand,
        subtract: bool,
        width: OpWidth,
    ) -> Result<(), LowerError> {
        let dst = Self::dst_gpr_arm_or_x86(dst)?;
        let rn = Self::gpr_arm_or_x86(src1)?;
        let top_bit = width.bits() - 1;

        match src2 {
            SrcOperand::Reg(reg) => {
                self.emit_addsub_carry(
                    dst,
                    rn,
                    Self::gpr_arm_or_x86(*reg)?,
                    subtract,
                    false,
                    OpWidth::W32,
                )?;
            }
            SrcOperand::Imm(imm) | SrcOperand::Imm64(imm) => {
                let value = (*imm as u64) & width.mask();
                if value == 0 || value == width.mask() {
                    let op_subtract = if value == 0 { subtract } else { !subtract };
                    self.emit_addsub_carry(dst, rn, 31, op_subtract, false, OpWidth::W32)?;
                } else {
                    let scratches = Self::scratch_regs(&[dst, rn], 1)?;
                    let rm = scratches[0];
                    self.emit_scratch_save(&scratches);
                    self.emit_mov_imm(rm, value as i64, OpWidth::W32)?;
                    self.emit_addsub_carry(dst, rn, rm, subtract, false, OpWidth::W32)?;
                    self.emit_scratch_restore(&scratches);
                }
            }
            other => {
                return Err(LowerError::UnsupportedOp {
                    op: format!("AArch64 native subword add/sub carry source {other:?}"),
                });
            }
        }

        self.emit_bitfield(dst, dst, 0b10, 0, top_bit, OpWidth::W32)
    }

    pub(in crate::lower::aarch64) fn emit_finalize_subword_addsub_carry_flags(
        &mut self,
        saved_flags: u8,
        flags: u8,
        lhs: u8,
        rhs: u8,
        result: u8,
        temp: u8,
        subtract: bool,
        width: OpWidth,
    ) -> Result<(), LowerError> {
        self.emit_init_shift_nz_flags(flags, temp, result, width)?;

        self.emit_ubfx_bit_to_low(temp, saved_flags, 29, OpWidth::W32)?;
        if subtract {
            let (imm_n, immr, imms) = Self::logical_bitmask_imm(1, OpWidth::W32)?;
            self.emit_logic_imm(temp, temp, 0b10, imm_n, immr, imms, OpWidth::W32)?;
            self.emit_addsub_reg(temp, rhs, temp, false, false, OpWidth::W32)?;
            self.emit_addsub_reg(31, lhs, temp, true, true, OpWidth::W32)?;
        } else {
            self.emit_addsub_reg(temp, temp, lhs, false, false, OpWidth::W32)?;
            self.emit_addsub_reg(temp, temp, rhs, false, false, OpWidth::W32)?;
            self.emit_addsub_imm(
                31,
                temp,
                (width.mask() + 1) as i64,
                true,
                true,
                OpWidth::W32,
            )?;
        }
        let no_carry = self.code.position();
        self.emit(0x5400_0000 | Self::arm_cond_code(Condition::Ult)?);
        self.emit_or_nzcv_const(flags, temp, NZCV_C)?;
        self.patch_cond_branch_to_current(no_carry, Self::arm_cond_code(Condition::Ult)?)?;

        if subtract {
            self.emit_logic_shifted(temp, lhs, rhs, 0b10, false, 0, 0, OpWidth::W32)?;
        } else {
            self.emit_logic_shifted(temp, lhs, rhs, 0b10, true, 0, 0, OpWidth::W32)?;
        }
        self.emit_logic_shifted(saved_flags, lhs, result, 0b10, false, 0, 0, OpWidth::W32)?;
        self.emit_logic_shifted(temp, temp, saved_flags, 0b00, false, 0, 0, OpWidth::W32)?;
        let no_overflow = self.code.position();
        self.emit_test_branch(temp, width.bits() - 1, false, 0)?;
        self.emit_or_nzcv_const(flags, temp, NZCV_V)?;
        self.patch_test_branch_to_current(no_overflow, temp, width.bits() - 1, false)?;

        self.emit_sysreg(flags, ArmReg::Nzcv, false)
    }

    pub(in crate::lower::aarch64) fn lower_subword_addsub_carry_with_flags(
        &mut self,
        dst: VReg,
        src1: VReg,
        src2: &SrcOperand,
        subtract: bool,
        width: OpWidth,
    ) -> Result<(), LowerError> {
        let dst_reg = Self::dst_or_zero_for_flags_arm_or_x86(dst, true)?;
        let rn = Self::gpr_arm_or_x86(src1)?;
        let rm = match src2 {
            SrcOperand::Reg(reg) => Some(Self::gpr_arm_or_x86(*reg)?),
            SrcOperand::Imm(_) | SrcOperand::Imm64(_) => None,
            other => {
                return Err(LowerError::UnsupportedOp {
                    op: format!("AArch64 native subword add/sub carry source {other:?}"),
                });
            }
        };
        let top_bit = width.bits() - 1;
        let mut avoid = vec![dst_reg, rn];
        if let Some(rm) = rm {
            avoid.push(rm);
        }
        let scratches = Self::scratch_regs(&avoid, 6)?;
        let saved_flags = scratches[0];
        let flags = scratches[1];
        let lhs = scratches[2];
        let rhs = scratches[3];
        let result = scratches[4];
        let temp = scratches[5];

        self.emit_scratch_save(&scratches);
        self.emit_sysreg(saved_flags, ArmReg::Nzcv, true)?;
        self.emit_bitfield(lhs, rn, 0b10, 0, top_bit, OpWidth::W32)?;
        let result_src = match src2 {
            SrcOperand::Reg(_) => {
                let rm = rm.unwrap();
                self.emit_bitfield(rhs, rm, 0b10, 0, top_bit, OpWidth::W32)?;
                rm
            }
            SrcOperand::Imm(imm) | SrcOperand::Imm64(imm) => {
                let imm = (i128::from(*imm) & i128::from(width.mask())) as i64;
                self.emit_mov_imm(rhs, imm, OpWidth::W32)?;
                rhs
            }
            _ => unreachable!(),
        };
        self.emit_addsub_carry(result, rn, result_src, subtract, false, OpWidth::W32)?;
        self.emit_bitfield(result, result, 0b10, 0, top_bit, OpWidth::W32)?;
        if dst_reg != 31 {
            self.emit_mov_reg(dst_reg, result, OpWidth::W32)?;
        }
        self.emit_finalize_subword_addsub_carry_flags(
            saved_flags,
            flags,
            lhs,
            rhs,
            result,
            temp,
            subtract,
            width,
        )?;
        self.emit_scratch_restore(&scratches);
        Ok(())
    }

    pub(in crate::lower::aarch64) fn lower_neg(
        &mut self,
        dst: VReg,
        src: VReg,
        set_flags: bool,
        width: OpWidth,
    ) -> Result<(), LowerError> {
        if let Some((dst_reg, result)) = Self::x86_partial_write_scratch(dst, width, &[src], &[])? {
            let scratches = [result];
            self.emit_scratch_save(&scratches);
            self.lower_neg(Self::arm_x_reg(result), src, set_flags, width)?;
            self.emit_bitfield(dst_reg, result, 0b01, 0, width.bits() - 1, OpWidth::W64)?;
            self.emit_scratch_restore(&scratches);
            return Ok(());
        }

        if !set_flags {
            if let VReg::Imm(value) = src {
                let emit_width = match width {
                    OpWidth::W8 | OpWidth::W16 | OpWidth::W32 => OpWidth::W32,
                    OpWidth::W64 => OpWidth::W64,
                    other => {
                        return Err(LowerError::UnsupportedOp {
                            op: format!("AArch64 native Neg width {other:?}"),
                        });
                    }
                };
                let value = 0_u64.wrapping_sub((value as u64) & width.mask()) & width.mask();
                let dst = Self::dst_gpr(dst)?;
                if self.try_emit_movn_single(dst, value, emit_width)? {
                    return Ok(());
                }
                return self.emit_mov_imm(dst, value as i64, emit_width);
            }
        }

        if matches!(width, OpWidth::W8 | OpWidth::W16) {
            if set_flags {
                return self.lower_subword_neg_with_flags(dst, src, width);
            }

            let dst = Self::dst_gpr_arm_or_x86(dst)?;
            self.emit_addsub_reg(
                dst,
                31,
                Self::gpr_arm_or_x86(src)?,
                true,
                false,
                OpWidth::W32,
            )?;
            let imms = if width == OpWidth::W8 { 7 } else { 15 };
            return self.emit_bitfield(dst, dst, 0b10, 0, imms, OpWidth::W32);
        }

        self.emit_addsub_reg(
            Self::dst_gpr_arm_or_x86(dst)?,
            31,
            Self::gpr_arm_or_x86(src)?,
            true,
            set_flags,
            width,
        )
    }

    pub(in crate::lower::aarch64) fn lower_subword_neg_with_flags(
        &mut self,
        dst: VReg,
        src: VReg,
        width: OpWidth,
    ) -> Result<(), LowerError> {
        let dst_reg = Self::dst_or_zero_for_flags_arm_or_x86(dst, true)?;
        let rn = Self::gpr_arm_or_x86(src)?;
        let scratches = Self::scratch_regs(&[dst_reg, rn], 1)?;
        let rhs = scratches[0];
        let shift = OpWidth::W32.bits() - width.bits();

        self.emit_scratch_save(&scratches);
        self.emit_shifted_subword_addsub_operand(rhs, rn, width)?;
        self.emit_addsub_reg(dst_reg, 31, rhs, true, true, OpWidth::W32)?;
        if dst_reg != 31 {
            self.emit_logic_shifted(dst_reg, 31, dst_reg, 0b01, false, 1, shift, OpWidth::W32)?;
        }
        self.emit_scratch_restore(&scratches);
        Ok(())
    }

    pub(in crate::lower::aarch64) fn lower_subword_inc_dec_with_flags(
        &mut self,
        dst: VReg,
        src: VReg,
        decrement: bool,
        width: OpWidth,
    ) -> Result<(), LowerError> {
        let dst_reg = Self::dst_or_zero_for_flags_arm_or_x86(dst, true)?;
        let rn = Self::gpr_arm_or_x86(src)?;
        let scratches = Self::scratch_regs(&[dst_reg, rn], 4)?;
        let saved_flags = scratches[0];
        let flags = scratches[1];
        let lhs = scratches[2];
        let rhs = scratches[3];
        let shift = OpWidth::W32.bits() - width.bits();

        self.emit_scratch_save(&scratches);
        self.emit_sysreg(saved_flags, ArmReg::Nzcv, true)?;
        self.emit_shifted_subword_addsub_operand(lhs, rn, width)?;
        self.emit_mov_imm(rhs, 1_i64 << shift, OpWidth::W32)?;
        self.emit_addsub_reg(dst_reg, lhs, rhs, decrement, true, OpWidth::W32)?;
        if dst_reg != 31 {
            self.emit_logic_shifted(dst_reg, 31, dst_reg, 0b01, false, 1, shift, OpWidth::W32)?;
        }
        self.emit_preserve_saved_c_flag(saved_flags, flags)?;
        self.emit_scratch_restore(&scratches);
        Ok(())
    }

    pub(in crate::lower::aarch64) fn addsub_src2(
        src2: &SrcOperand,
        width: OpWidth,
    ) -> Result<(u8, u32, u32), LowerError> {
        let bits = width.bits();
        match src2 {
            SrcOperand::Reg(reg) => Ok((Self::gpr_arm_or_x86(*reg)?, 0, 0)),
            SrcOperand::Shifted { reg, shift, amount } => {
                let shift = match shift {
                    ShiftOp::Lsl => 0,
                    ShiftOp::Lsr => 1,
                    ShiftOp::Asr => 2,
                    ShiftOp::Ror | ShiftOp::Rrx => {
                        return Err(LowerError::UnsupportedOp {
                            op: format!("AArch64 native add/sub {shift:?} source"),
                        });
                    }
                };
                if u32::from(*amount) >= bits {
                    return Err(LowerError::InvalidOperand {
                        op: "AArch64 add/sub shifted register".into(),
                        operand: format!("amount={amount}, width={width:?}"),
                    });
                }
                Ok((Self::gpr_arm_or_x86(*reg)?, shift, u32::from(*amount)))
            }
            other => Err(LowerError::UnsupportedOp {
                op: format!("AArch64 native add/sub source {other:?}"),
            }),
        }
    }

    pub(in crate::lower::aarch64) fn addsub_ext_src2(
        src2: &SrcOperand,
    ) -> Result<(u8, u32, u32), LowerError> {
        match src2 {
            SrcOperand::Extended { reg, extend, shift } => {
                let option = match extend {
                    ExtendOp::Uxtb => 0b000,
                    ExtendOp::Uxth => 0b001,
                    ExtendOp::Uxtw => 0b010,
                    ExtendOp::Uxtx => 0b011,
                    ExtendOp::Sxtb => 0b100,
                    ExtendOp::Sxth => 0b101,
                    ExtendOp::Sxtw => 0b110,
                    ExtendOp::Sxtx => 0b111,
                };
                if *shift > 4 {
                    return Err(LowerError::InvalidOperand {
                        op: "AArch64 add/sub extended register".into(),
                        operand: format!("shift={shift}"),
                    });
                }
                Ok((Self::gpr_arm_or_x86(*reg)?, option, u32::from(*shift)))
            }
            other => Err(LowerError::UnsupportedOp {
                op: format!("AArch64 native add/sub extended source {other:?}"),
            }),
        }
    }
}
