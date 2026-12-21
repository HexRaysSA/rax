use super::super::*;

impl Aarch64Lowerer {
    pub(in crate::lower::aarch64) fn lower_subword_shift_imm(
        &mut self,
        dst: u8,
        src: u8,
        amount: i64,
        shift: ShiftOp,
        width: OpWidth,
    ) -> Result<(), LowerError> {
        let bits = width.bits();
        let top_bit = bits - 1;
        let amount = match shift {
            ShiftOp::Ror | ShiftOp::Rrx => (amount as u64 & u64::from(bits - 1)) as u32,
            ShiftOp::Lsl | ShiftOp::Lsr | ShiftOp::Asr => (amount as u64 & 0x3f) as u32,
        };

        match shift {
            ShiftOp::Lsl => {
                if amount == 0 {
                    self.emit_bitfield(dst, src, 0b10, 0, top_bit, OpWidth::W32)
                } else if amount >= bits {
                    self.emit_mov_imm(dst, 0, OpWidth::W32)
                } else {
                    self.emit_bitfield(
                        dst,
                        src,
                        0b10,
                        OpWidth::W32.bits() - amount,
                        top_bit - amount,
                        OpWidth::W32,
                    )
                }
            }
            ShiftOp::Lsr => {
                if amount == 0 {
                    self.emit_bitfield(dst, src, 0b10, 0, top_bit, OpWidth::W32)
                } else if amount >= bits {
                    self.emit_mov_imm(dst, 0, OpWidth::W32)
                } else {
                    self.emit_bitfield(dst, src, 0b10, amount, top_bit, OpWidth::W32)
                }
            }
            ShiftOp::Asr => {
                self.emit_bitfield(dst, src, 0b00, amount.min(top_bit), top_bit, OpWidth::W32)?;
                self.emit_bitfield(dst, dst, 0b10, 0, top_bit, OpWidth::W32)
            }
            ShiftOp::Ror => {
                if amount == 0 {
                    return self.emit_bitfield(dst, src, 0b10, 0, top_bit, OpWidth::W32);
                }
                self.emit_bitfield(dst, src, 0b10, 0, top_bit, OpWidth::W32)?;
                self.emit_bitfield(
                    dst,
                    dst,
                    0b01,
                    OpWidth::W32.bits() - bits,
                    top_bit,
                    OpWidth::W32,
                )?;
                self.emit_bitfield(dst, dst, 0b10, amount, amount + top_bit, OpWidth::W32)
            }
            ShiftOp::Rrx => Err(LowerError::UnsupportedOp {
                op: format!("AArch64 native {width:?} immediate {shift:?}"),
            }),
        }
    }

    pub(in crate::lower::aarch64) fn emit_subword_shift_oob_guards(
        &mut self,
        amount: u8,
        width: OpWidth,
    ) -> Result<Vec<(usize, u32)>, LowerError> {
        let guard_bits: &[u32] = match width {
            OpWidth::W8 => &[3, 4, 5],
            OpWidth::W16 => &[4, 5],
            _ => {
                return Err(LowerError::UnsupportedOp {
                    op: format!("AArch64 native subword shift guard width {width:?}"),
                });
            }
        };

        let mut guards = Vec::with_capacity(guard_bits.len());
        for &bit in guard_bits {
            let offset = self.code.position();
            self.emit_test_branch(amount, bit, true, 0)?;
            guards.push((offset, bit));
        }
        Ok(guards)
    }

    pub(in crate::lower::aarch64) fn patch_subword_shift_oob_guards(
        &mut self,
        amount: u8,
        guards: &[(usize, u32)],
    ) -> Result<(), LowerError> {
        for &(offset, bit) in guards {
            self.patch_test_branch_to_current(offset, amount, bit, true)?;
        }
        Ok(())
    }

    pub(in crate::lower::aarch64) fn lower_subword_shift_reg(
        &mut self,
        dst: u8,
        src: u8,
        amount: u8,
        shift: ShiftOp,
        width: OpWidth,
    ) -> Result<(), LowerError> {
        match shift {
            ShiftOp::Rrx => {
                return Err(LowerError::UnsupportedOp {
                    op: format!("AArch64 native {width:?} variable {shift:?}"),
                });
            }
            _ => {}
        }

        let needs_temp = match shift {
            ShiftOp::Lsr | ShiftOp::Asr => dst == amount,
            ShiftOp::Ror => dst == amount,
            ShiftOp::Lsl | ShiftOp::Rrx => false,
        };
        let scratches = if needs_temp {
            Self::scratch_regs(&[dst, src, amount], 1)?
        } else {
            Vec::new()
        };
        let temp = scratches.first().copied().unwrap_or(dst);
        self.emit_scratch_save(&scratches);

        let top_bit = width.bits() - 1;
        let guards = if shift == ShiftOp::Ror {
            Vec::new()
        } else {
            self.emit_subword_shift_oob_guards(amount, width)?
        };

        match shift {
            ShiftOp::Lsl => {
                self.emit_dp2(dst, src, amount, 0b1000, OpWidth::W32)?;
                self.emit_bitfield(dst, dst, 0b10, 0, top_bit, OpWidth::W32)?;
                let end_branch = self.code.position();
                self.emit(0x1400_0000);
                self.patch_subword_shift_oob_guards(amount, &guards)?;
                self.emit_mov_imm(dst, 0, OpWidth::W32)?;
                self.patch_branch_to_current(end_branch)?;
                self.emit_scratch_restore(&scratches);
                Ok(())
            }
            ShiftOp::Lsr => {
                self.emit_bitfield(temp, src, 0b10, 0, top_bit, OpWidth::W32)?;
                self.emit_dp2(dst, temp, amount, 0b1001, OpWidth::W32)?;
                let end_branch = self.code.position();
                self.emit(0x1400_0000);
                self.patch_subword_shift_oob_guards(amount, &guards)?;
                self.emit_mov_imm(dst, 0, OpWidth::W32)?;
                self.patch_branch_to_current(end_branch)?;
                self.emit_scratch_restore(&scratches);
                Ok(())
            }
            ShiftOp::Asr => {
                let align_sign_shift = OpWidth::W32.bits() - width.bits();
                self.emit_bitfield(
                    temp,
                    src,
                    0b10,
                    OpWidth::W32.bits() - align_sign_shift,
                    top_bit,
                    OpWidth::W32,
                )?;
                self.emit_dp2(dst, temp, amount, 0b1010, OpWidth::W32)?;
                self.emit_bitfield(
                    dst,
                    dst,
                    0b10,
                    align_sign_shift,
                    OpWidth::W32.bits() - 1,
                    OpWidth::W32,
                )?;
                let end_branch = self.code.position();
                self.emit(0x1400_0000);
                self.patch_subword_shift_oob_guards(amount, &guards)?;
                self.emit_bitfield(dst, src, 0b00, top_bit, top_bit, OpWidth::W32)?;
                self.emit_bitfield(dst, dst, 0b10, 0, top_bit, OpWidth::W32)?;
                self.patch_branch_to_current(end_branch)?;
                self.emit_scratch_restore(&scratches);
                Ok(())
            }
            ShiftOp::Ror => {
                if needs_temp || temp == src {
                    self.emit_bitfield(temp, src, 0b10, 0, top_bit, OpWidth::W32)?;
                    match width {
                        OpWidth::W8 => {
                            self.emit_logic_shifted(
                                temp,
                                temp,
                                temp,
                                0b01,
                                false,
                                0,
                                8,
                                OpWidth::W32,
                            )?;
                            self.emit_logic_shifted(
                                temp,
                                temp,
                                temp,
                                0b01,
                                false,
                                0,
                                16,
                                OpWidth::W32,
                            )?;
                        }
                        OpWidth::W16 => {
                            self.emit_logic_shifted(
                                temp,
                                temp,
                                temp,
                                0b01,
                                false,
                                0,
                                16,
                                OpWidth::W32,
                            )?;
                        }
                        _ => unreachable!(),
                    }
                } else {
                    self.emit_bitfield(temp, src, 0b10, 0, top_bit, OpWidth::W32)?;
                    match width {
                        OpWidth::W8 => {
                            for immr in [24, 16, 8] {
                                self.emit_bitfield(temp, temp, 0b01, immr, top_bit, OpWidth::W32)?;
                            }
                        }
                        OpWidth::W16 => {
                            self.emit_bitfield(temp, temp, 0b01, 16, top_bit, OpWidth::W32)?;
                        }
                        _ => unreachable!(),
                    }
                }
                self.emit_dp2(dst, temp, amount, 0b1011, OpWidth::W32)?;
                self.emit_bitfield(dst, dst, 0b10, 0, top_bit, OpWidth::W32)?;
                self.emit_scratch_restore(&scratches);
                Ok(())
            }
            ShiftOp::Rrx => unreachable!(),
        }
    }
}
