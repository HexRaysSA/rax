use super::*;

impl RiscVAarch64Lowerer {
    fn add_i64_to_reg(&mut self, reg: u8, value: i64) -> Result<(), LowerError> {
        if value == 0 {
            return Ok(());
        }
        self.emit_mov_imm(TMP1, value, OpWidth::W64)?;
        self.emit_addsub_reg(reg, reg, TMP1, false, false, OpWidth::W64)
    }

    pub(super) fn load_addr_to(&mut self, addr: &Address, dst: u8) -> Result<(), LowerError> {
        match addr {
            Address::Direct(base) => self.load_vreg_to(*base, dst, OpWidth::W64)?,
            Address::BaseOffset { base, offset, .. } => {
                self.load_vreg_to(*base, dst, OpWidth::W64)?;
                self.add_i64_to_reg(dst, *offset)?;
            }
            Address::BaseIndexScale {
                base,
                index,
                scale,
                disp,
                ..
            } => {
                if let Some(base) = base {
                    self.load_vreg_to(*base, dst, OpWidth::W64)?;
                } else {
                    self.emit_mov_imm(dst, 0, OpWidth::W64)?;
                }
                self.load_vreg_to(*index, TMP0, OpWidth::W64)?;
                match scale {
                    1 => {}
                    2 | 4 | 8 => self.emit_bitfield(
                        TMP0,
                        TMP0,
                        false,
                        64 - scale.trailing_zeros(),
                        63 - scale.trailing_zeros(),
                        OpWidth::W64,
                    )?,
                    _ => {
                        return Err(LowerError::UnsupportedOp {
                            op: format!("RISC-V AArch64 memory scale {scale}"),
                        });
                    }
                }
                self.emit_addsub_reg(dst, dst, TMP0, false, false, OpWidth::W64)?;
                self.add_i64_to_reg(dst, i64::from(*disp))?;
            }
            Address::Absolute(value) => self.emit_mov_imm(dst, *value as i64, OpWidth::W64)?,
            Address::PcRel { offset, base, .. } => self.emit_mov_imm(
                dst,
                base.unwrap_or(0).wrapping_add(*offset as u64) as i64,
                OpWidth::W64,
            )?,
            other => {
                return Err(LowerError::UnsupportedOp {
                    op: format!("RISC-V AArch64 memory address {other:?}"),
                });
            }
        }
        Ok(())
    }

    fn emit_fast_tlb_probe(
        &mut self,
        size: u32,
        write: bool,
    ) -> Result<Vec<(usize, u32)>, LowerError> {
        let mut slow = Vec::with_capacity(3);
        let tlb_off = if write {
            Regs::WRITE_TLB_PTR_OFFSET as u32
        } else {
            Regs::READ_TLB_PTR_OFFSET as u32
        };
        self.emit_ldst_unsigned(TMP0, STATE, true, tlb_off);
        self.emit_addsub_imm(31, TMP0, 0, true, true, OpWidth::W64)?;
        slow.push((self.emit_cond_branch_placeholder(0), 0)); // b.eq
        if size > 1 {
            self.emit_bitfield(RHS, ADDR, false, 0, 11, OpWidth::W64)?;
            self.emit_addsub_imm(31, RHS, 4096 - size, true, true, OpWidth::W64)?;
            slow.push((self.emit_cond_branch_placeholder(8), 8)); // b.hi
        }
        self.emit_bitfield(TMP1, ADDR, false, 12, 63, OpWidth::W64)?;
        self.emit_bitfield(TMP1, TMP1, false, 52, 51, OpWidth::W64)?;
        self.emit_bitfield(RHS, ADDR, false, 12, 21, OpWidth::W64)?;
        self.emit_bitfield(RHS, RHS, false, 60, 59, OpWidth::W64)?;
        self.emit_addsub_reg(TMP0, TMP0, RHS, false, false, OpWidth::W64)?;
        self.emit_ldst_unsigned(RHS, TMP0, true, 0);
        self.emit_addsub_reg(31, RHS, TMP1, true, true, OpWidth::W64)?;
        slow.push((self.emit_cond_branch_placeholder(1), 1)); // b.ne
        self.emit_ldst_unsigned(RHS, TMP0, true, 8);
        self.emit_addsub_reg(RHS, RHS, ADDR, false, false, OpWidth::W64)?;
        Ok(slow)
    }

    pub(super) fn lower_load(
        &mut self,
        dst: VReg,
        addr: &Address,
        width: MemWidth,
        sign: SignExtend,
        pc: u64,
    ) -> Result<(), LowerError> {
        let size = match width {
            MemWidth::B1 | MemWidth::B2 | MemWidth::B4 | MemWidth::B8 => width.bytes(),
            _ => {
                return Err(LowerError::UnsupportedOp {
                    op: format!("RISC-V AArch64 scalar load width {width:?}"),
                });
            }
        };
        self.load_addr_to(addr, ADDR)?;
        let mut done_jmp = None;
        if self.fast_tlb {
            let slow = self.emit_fast_tlb_probe(size, false)?;
            let word = match (width, sign) {
                (MemWidth::B1, SignExtend::Zero) => 0x3940_0140,
                (MemWidth::B1, SignExtend::Sign) => 0x3980_0140,
                (MemWidth::B2, SignExtend::Zero) => 0x7940_0140,
                (MemWidth::B2, SignExtend::Sign) => 0x7980_0140,
                (MemWidth::B4, SignExtend::Zero) => 0xb940_0140,
                (MemWidth::B4, SignExtend::Sign) => 0xb980_0140,
                (MemWidth::B8, _) => 0xf940_0140,
                _ => unreachable!("guarded above"),
            };
            self.emit(word);
            done_jmp = Some(self.emit_uncond_branch_placeholder());
            for (off, cond) in slow {
                self.patch_cond_branch_to_current(off, cond)?;
            }
        }
        self.emit_ldst_unsigned(0, STATE, true, Regs::CTX_OFFSET as u32);
        self.emit_mov_imm(2, i64::from(size), OpWidth::W64)?;
        self.emit_mov_imm(3, i64::from(matches!(sign, SignExtend::Sign)), OpWidth::W64)?;
        self.emit_ldst_unsigned(TARGET, STATE, true, Regs::LOAD_FN_OFFSET as u32);
        self.emit_blr(TARGET);
        self.emit_trap_unless_one(1, pc)?;
        if let Some(done) = done_jmp {
            self.patch_uncond_branch_to_current(done)?;
        }
        self.store_reg_to(dst, 0, OpWidth::W64)
    }

    fn lower_cbo_zero(&mut self, addr: &Address, pc: u64) -> Result<(), LowerError> {
        self.load_addr_to(addr, ADDR)?;
        self.emit_ldst_unsigned(TARGET, STATE, true, Regs::CBO_ZERO_FN_OFFSET as u32);
        self.emit_addsub_imm(31, TARGET, 0, true, true, OpWidth::W64)?;
        let have_fn = self.emit_cond_branch_placeholder(1); // b.ne
        self.emit_arch_exit(pc, EXIT_TRAP)?;
        self.patch_cond_branch_to_current(have_fn, 1)?;
        self.emit_ldst_unsigned(0, STATE, true, Regs::CTX_OFFSET as u32);
        self.emit_blr(TARGET);
        self.emit_trap_unless_one(0, pc)
    }

    pub(super) fn lower_store(
        &mut self,
        src: VReg,
        addr: &Address,
        width: MemWidth,
        pc: u64,
    ) -> Result<(), LowerError> {
        if width == MemWidth::B64 {
            if src != VReg::Imm(0) {
                return Err(LowerError::UnsupportedOp {
                    op: "RISC-V AArch64 64-byte store requires zero source (cbo.zero)".into(),
                });
            }
            return self.lower_cbo_zero(addr, pc);
        }
        let op_width = width
            .to_op_width()
            .ok_or_else(|| LowerError::UnsupportedOp {
                op: format!("RISC-V AArch64 scalar store width {width:?}"),
            })?;
        if op_width == OpWidth::W128 {
            return Err(LowerError::UnsupportedOp {
                op: "RISC-V AArch64 scalar store width B16".into(),
            });
        }
        self.load_addr_to(addr, ADDR)?;
        self.load_vreg_to(src, 2, op_width)?;
        let mut done_jmp = None;
        if self.fast_tlb {
            let slow = self.emit_fast_tlb_probe(width.bytes(), true)?;
            let word = match width {
                MemWidth::B1 => 0x3900_0142,
                MemWidth::B2 => 0x7900_0142,
                MemWidth::B4 => 0xb900_0142,
                MemWidth::B8 => 0xf900_0142,
                _ => unreachable!("guarded above"),
            };
            self.emit(word);
            done_jmp = Some(self.emit_uncond_branch_placeholder());
            for (off, cond) in slow {
                self.patch_cond_branch_to_current(off, cond)?;
            }
        }
        self.emit_ldst_unsigned(0, STATE, true, Regs::CTX_OFFSET as u32);
        self.emit_mov_imm(3, i64::from(width.bytes()), OpWidth::W64)?;
        self.emit_ldst_unsigned(TARGET, STATE, true, Regs::STORE_FN_OFFSET as u32);
        self.emit_blr(TARGET);
        self.emit_trap_unless_one(0, pc)?;
        if let Some(done) = done_jmp {
            self.patch_uncond_branch_to_current(done)?;
        }
        Ok(())
    }
}
