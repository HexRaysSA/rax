use super::super::*;

impl Aarch64Lowerer {
    pub(in crate::lower::aarch64) fn lower_fused_select(
        &mut self,
        dst: VReg,
        cond: Condition,
        src_true: VReg,
        src_false_base: VReg,
        false_op: CondSelectFalseOp,
        width: OpWidth,
    ) -> Result<(), LowerError> {
        let cond = Self::arm_cond_code(cond)?;
        self.lower_fused_select_cond(dst, cond, src_true, src_false_base, false_op, width)
    }

    pub(in crate::lower::aarch64) fn lower_fused_select_cond(
        &mut self,
        dst: VReg,
        cond: u32,
        src_true: VReg,
        src_false_base: VReg,
        false_op: CondSelectFalseOp,
        width: OpWidth,
    ) -> Result<(), LowerError> {
        let (op, op2) = match false_op {
            CondSelectFalseOp::Identity => (0, 0),
            CondSelectFalseOp::Increment => (0, 1),
            CondSelectFalseOp::Invert => (1, 0),
            CondSelectFalseOp::Negate => (1, 1),
        };
        // The operands can be temporary values of earlier instructions.
        self.with_operands_in_registers(
            dst,
            [src_true, src_false_base],
            |lowerer, dst, [src_true, src_false_base]| {
                lowerer.emit_cond_select(
                    Self::dst_gpr_arm_or_x86(dst)?,
                    Self::gpr_arm_or_x86(src_true)?,
                    Self::gpr_arm_or_x86(src_false_base)?,
                    cond,
                    op,
                    op2,
                    width,
                )
            },
        )
    }

    pub(in crate::lower::aarch64) fn try_lower_fused_flagm(
        &mut self,
        ops: &[SmirOp],
    ) -> Result<Option<usize>, LowerError> {
        if let Some(SmirOp {
            kind:
                OpKind::Xor {
                    dst,
                    src1,
                    src2,
                    width: OpWidth::W32,
                    flags,
                },
            ..
        }) = ops.first()
        {
            if Self::is_nzcv(*dst)
                && Self::is_nzcv(*src1)
                && Self::src_masked_imm_eq(src2, NZCV_C, OpWidth::W32)
                && !flags.updates_any()
            {
                self.lower_cfinv()?;
                return Ok(Some(1));
            }
        }

        if Self::matches_axflag_ops(ops) {
            self.lower_axflag()?;
            return Ok(Some(8));
        }

        if Self::matches_xaflag_ops(ops) {
            self.lower_xaflag()?;
            return Ok(Some(16));
        }

        Ok(None)
    }

    pub(in crate::lower::aarch64) fn try_lower_fused_cls(
        &mut self,
        ops: &[SmirOp],
    ) -> Result<Option<usize>, LowerError> {
        let [
            SmirOp {
                kind:
                    OpKind::Sar {
                        dst: sign_mask,
                        src,
                        amount,
                        width,
                        flags,
                    },
                ..
            },
            SmirOp {
                kind:
                    OpKind::Xor {
                        dst: normalized,
                        src1: xor_src,
                        src2,
                        width: xor_width,
                        flags: xor_flags,
                    },
                ..
            },
            SmirOp {
                kind:
                    OpKind::Clz {
                        dst: leading,
                        src: clz_src,
                        width: clz_width,
                    },
                ..
            },
            SmirOp {
                kind:
                    OpKind::Sub {
                        dst,
                        src1: sub_src,
                        src2: sub_amount,
                        width: sub_width,
                        flags: sub_flags,
                    },
                ..
            },
            ..,
        ] = ops
        else {
            return Ok(None);
        };

        if flags.updates_any()
            || xor_flags.updates_any()
            || sub_flags.updates_any()
            || !matches!(width, OpWidth::W32 | OpWidth::W64)
            || xor_width != width
            || clz_width != width
            || sub_width != width
            || !Self::src_shift_count_eq(amount, width.bits() - 1)
            || xor_src != src
            || !Self::src_reg_eq(src2, *sign_mask)
            || clz_src != normalized
            || sub_src != leading
            || !Self::src_masked_imm_eq(sub_amount, 1, *width)
            // The three intermediates must be dead virtual scratch: fusing to a
            // single CLS writes only `dst` and never sign_mask/normalized/leading.
            // If any is an architectural register (a real guest SAR/EOR/CLZ
            // sequence), dropping its write would leave that register stale. (#8)
            || !matches!(sign_mask, VReg::Virtual(_))
            || !matches!(normalized, VReg::Virtual(_))
            || !matches!(leading, VReg::Virtual(_))
        {
            return Ok(None);
        }

        self.lower_cls(*dst, *src, *width)?;
        Ok(Some(4))
    }

    pub(in crate::lower::aarch64) fn try_lower_fused_signed_load_w(
        &mut self,
        ops: &[SmirOp],
    ) -> Result<Option<usize>, LowerError> {
        if let [writeback, load, extend, ..] = ops {
            if let Some((base, offset)) = Self::writeback_add_parts(&writeback.kind) {
                if let Some((rt, addr, size, opc)) =
                    Self::signed_load_w_parts(&load.kind, &extend.kind)?
                {
                    if Self::direct_addr_reg(addr) == Some(base)
                        && !Self::transfer_reg_aliases_base(rt, base)
                        && (-256..=255).contains(&offset)
                    {
                        self.lower_mem_indexed_access(rt, base, size, opc, offset, 0b11)?;
                        return Ok(Some(3));
                    }
                }
            }
        }

        if let [load, extend, writeback, ..] = ops {
            if let Some((base, offset)) = Self::writeback_add_parts(&writeback.kind) {
                if let Some((rt, addr, size, opc)) =
                    Self::signed_load_w_parts(&load.kind, &extend.kind)?
                {
                    if Self::direct_addr_reg(addr) == Some(base)
                        && !Self::transfer_reg_aliases_base(rt, base)
                        && (-256..=255).contains(&offset)
                    {
                        self.lower_mem_indexed_access(rt, base, size, opc, offset, 0b01)?;
                        return Ok(Some(3));
                    }
                }
            }
        }

        if let [load, extend, ..] = ops {
            if let Some((rt, addr, size, opc)) =
                Self::signed_load_w_parts(&load.kind, &extend.kind)?
            {
                self.lower_mem_access(rt, addr, size, opc)?;
                return Ok(Some(2));
            }
        }

        Ok(None)
    }

    pub(in crate::lower::aarch64) fn try_lower_fused_mem_indexed(
        &mut self,
        ops: &[SmirOp],
    ) -> Result<Option<usize>, LowerError> {
        if let [writeback, access, ..] = ops {
            if let Some((base, offset)) = Self::writeback_add_parts(&writeback.kind) {
                if let Some((rt, addr, size, opc)) = Self::mem_access_parts(&access.kind)? {
                    if Self::direct_addr_reg(addr) == Some(base)
                        && !Self::transfer_reg_aliases_base(rt, base)
                        && (-256..=255).contains(&offset)
                    {
                        self.lower_mem_indexed_access(rt, base, size, opc, offset, 0b11)?;
                        return Ok(Some(2));
                    }
                }
            }
        }

        if let [access, writeback, ..] = ops {
            if let Some((base, offset)) = Self::writeback_add_parts(&writeback.kind) {
                if let Some((rt, addr, size, opc)) = Self::mem_access_parts(&access.kind)? {
                    if Self::direct_addr_reg(addr) == Some(base)
                        && !Self::transfer_reg_aliases_base(rt, base)
                        && (-256..=255).contains(&offset)
                    {
                        self.lower_mem_indexed_access(rt, base, size, opc, offset, 0b01)?;
                        return Ok(Some(2));
                    }
                }
            }
        }

        Ok(None)
    }

    pub(in crate::lower::aarch64) fn try_lower_fused_pair_indexed(
        &mut self,
        ops: &[SmirOp],
    ) -> Result<Option<usize>, LowerError> {
        if let [writeback, access, ..] = ops {
            if let Some((base, offset)) = Self::writeback_add_parts(&writeback.kind) {
                if let Some((rt, rt2, addr, width, load)) = Self::pair_access_parts(&access.kind)? {
                    if Self::direct_addr_reg(addr) == Some(base)
                        && !Self::transfer_reg_aliases_base(rt, base)
                        && !Self::transfer_reg_aliases_base(rt2, base)
                        && Self::pair_scaled_imm(width, offset)?.is_some()
                    {
                        self.lower_pair_indexed_access(rt, rt2, base, width, load, offset, 0b11)?;
                        return Ok(Some(2));
                    }
                }
            }
        }

        if let [access, writeback, ..] = ops {
            if let Some((base, offset)) = Self::writeback_add_parts(&writeback.kind) {
                if let Some((rt, rt2, addr, width, load)) = Self::pair_access_parts(&access.kind)? {
                    if Self::direct_addr_reg(addr) == Some(base)
                        && !Self::transfer_reg_aliases_base(rt, base)
                        && !Self::transfer_reg_aliases_base(rt2, base)
                        && Self::pair_scaled_imm(width, offset)?.is_some()
                    {
                        self.lower_pair_indexed_access(rt, rt2, base, width, load, offset, 0b01)?;
                        return Ok(Some(2));
                    }
                }
            }
        }

        Ok(None)
    }

    pub(in crate::lower::aarch64) fn try_lower_fused_ldpsw_pair(
        &mut self,
        ops: &[SmirOp],
    ) -> Result<Option<usize>, LowerError> {
        if let [writeback, first, second, ..] = ops {
            if writeback.guest_pc == first.guest_pc {
                if let Some((base, offset)) = Self::writeback_add_parts(&writeback.kind) {
                    if let Some((rt, rt2, addr)) = Self::lifted_ldpsw_pair_parts(first, second)? {
                        if Self::direct_addr_reg(addr) == Some(base)
                            && !Self::transfer_reg_aliases_base(rt, base)
                            && !Self::transfer_reg_aliases_base(rt2, base)
                            && Self::ldpsw_scaled_imm(offset).is_some()
                        {
                            self.lower_ldpsw_pair_access(rt, rt2, base, offset, 0b11)?;
                            return Ok(Some(3));
                        }
                    }
                }
            }
        }

        if let [first, second, writeback, ..] = ops {
            if writeback.guest_pc == first.guest_pc {
                if let Some((base, offset)) = Self::writeback_add_parts(&writeback.kind) {
                    if let Some((rt, rt2, addr)) = Self::lifted_ldpsw_pair_parts(first, second)? {
                        if Self::direct_addr_reg(addr) == Some(base)
                            && !Self::transfer_reg_aliases_base(rt, base)
                            && !Self::transfer_reg_aliases_base(rt2, base)
                            && Self::ldpsw_scaled_imm(offset).is_some()
                        {
                            self.lower_ldpsw_pair_access(rt, rt2, base, offset, 0b01)?;
                            return Ok(Some(3));
                        }
                    }
                }
            }
        }

        if let [first, second, ..] = ops {
            if let Some((rt, rt2, addr)) = Self::lifted_ldpsw_pair_parts(first, second)? {
                if let Some((base, offset)) = Self::addr_base_offset(addr) {
                    self.lower_ldpsw_pair_access(rt, rt2, base, offset, 0b10)?;
                    return Ok(Some(2));
                }
            }
        }

        Ok(None)
    }

    pub(in crate::lower::aarch64) fn try_lower_fused_extract(
        &mut self,
        ops: &[SmirOp],
    ) -> Result<Option<usize>, LowerError> {
        let [lo_op, hi_op, or_op, ..] = ops else {
            return Ok(None);
        };
        if lo_op.guest_pc != hi_op.guest_pc || lo_op.guest_pc != or_op.guest_pc {
            return Ok(None);
        }

        let (
            OpKind::Shr {
                dst: lo,
                src: rm,
                amount: lo_amount,
                width,
                flags: lo_flags,
            },
            OpKind::Shl {
                dst: hi,
                src: rn,
                amount: hi_amount,
                width: hi_width,
                flags: hi_flags,
            },
            OpKind::Or {
                dst,
                src1,
                src2: SrcOperand::Reg(src2),
                width: or_width,
                flags: or_flags,
            },
        ) = (&lo_op.kind, &hi_op.kind, &or_op.kind)
        else {
            return Ok(None);
        };

        if width != hi_width
            || width != or_width
            || lo_flags.updates_any()
            || hi_flags.updates_any()
            || or_flags.updates_any()
            || *src1 != *lo
            || *src2 != *hi
        {
            return Ok(None);
        }

        let bits = i64::from(width.bits());
        let (Some(lo_amount), Some(hi_amount)) =
            (Self::src_imm(lo_amount), Self::src_imm(hi_amount))
        else {
            return Ok(None);
        };
        let lo_amount = (lo_amount as u64 & 0x3f) as i64;
        let hi_amount = (hi_amount as u64 & 0x3f) as i64;
        if !(1..bits).contains(&lo_amount) || hi_amount != bits - lo_amount {
            return Ok(None);
        }

        self.emit_extract(
            Self::dst_gpr_arm_or_x86(*dst)?,
            Self::gpr_arm_or_x86(*rn)?,
            Self::gpr_arm_or_x86(*rm)?,
            lo_amount as u32,
            *width,
        )?;
        Ok(Some(3))
    }

    pub(in crate::lower::aarch64) fn try_lower_fused_rev16(
        &mut self,
        ops: &[SmirOp],
    ) -> Result<Option<usize>, LowerError> {
        let [lo_op, hi_op, lo_shift_op, hi_shift_op, or_op, ..] = ops else {
            return Ok(None);
        };
        if lo_op.guest_pc != hi_op.guest_pc
            || lo_op.guest_pc != lo_shift_op.guest_pc
            || lo_op.guest_pc != hi_shift_op.guest_pc
            || lo_op.guest_pc != or_op.guest_pc
        {
            return Ok(None);
        }

        let (
            OpKind::And {
                dst: lo,
                src1,
                src2: lo_mask,
                width,
                flags: lo_flags,
            },
            OpKind::And {
                dst: hi,
                src1: hi_src,
                src2: hi_mask,
                width: hi_width,
                flags: hi_flags,
            },
            OpKind::Shl {
                dst: lo_shifted,
                src: lo_shift_src,
                amount: lo_amount,
                width: lo_shift_width,
                flags: lo_shift_flags,
            },
            OpKind::Shr {
                dst: hi_shifted,
                src: hi_shift_src,
                amount: hi_amount,
                width: hi_shift_width,
                flags: hi_shift_flags,
            },
            OpKind::Or {
                dst,
                src1: or_src1,
                src2: SrcOperand::Reg(or_src2),
                width: or_width,
                flags: or_flags,
            },
        ) = (
            &lo_op.kind,
            &hi_op.kind,
            &lo_shift_op.kind,
            &hi_shift_op.kind,
            &or_op.kind,
        )
        else {
            return Ok(None);
        };

        let Some((expected_lo_mask, expected_hi_mask)) = Self::rev16_masks(*width) else {
            return Ok(None);
        };
        if width != hi_width
            || width != lo_shift_width
            || width != hi_shift_width
            || width != or_width
            || lo_flags.updates_any()
            || hi_flags.updates_any()
            || lo_shift_flags.updates_any()
            || hi_shift_flags.updates_any()
            || or_flags.updates_any()
            || hi_src != src1
            || !Self::src_masked_imm_eq(lo_mask, expected_lo_mask, *width)
            || !Self::src_masked_imm_eq(hi_mask, expected_hi_mask, *width)
            || lo_shift_src != lo
            || hi_shift_src != hi
            || !Self::src_shift_count_eq(lo_amount, 8)
            || !Self::src_shift_count_eq(hi_amount, 8)
            || or_src1 != lo_shifted
            || or_src2 != hi_shifted
        {
            return Ok(None);
        }

        self.lower_rev16(*dst, *src1, *width)?;
        Ok(Some(5))
    }

    pub(in crate::lower::aarch64) fn try_lower_fused_rev32(
        &mut self,
        ops: &[SmirOp],
    ) -> Result<Option<usize>, LowerError> {
        let [lo_rev_op, hi_op, hi_rev_op, hi_shift_op, or_op, ..] = ops else {
            return Ok(None);
        };
        if lo_rev_op.guest_pc != hi_op.guest_pc
            || lo_rev_op.guest_pc != hi_rev_op.guest_pc
            || lo_rev_op.guest_pc != hi_shift_op.guest_pc
            || lo_rev_op.guest_pc != or_op.guest_pc
        {
            return Ok(None);
        }

        let (
            OpKind::Bswap {
                dst: lo_rev,
                src,
                width: OpWidth::W32,
            },
            OpKind::Shr {
                dst: hi,
                src: hi_src,
                amount,
                width: OpWidth::W64,
                flags: hi_flags,
            },
            OpKind::Bswap {
                dst: hi_rev,
                src: hi_rev_src,
                width: OpWidth::W32,
            },
            OpKind::Shl {
                dst: hi_shifted,
                src: hi_shift_src,
                amount: hi_shift_amount,
                width: OpWidth::W64,
                flags: hi_shift_flags,
            },
            OpKind::Or {
                dst,
                src1,
                src2: SrcOperand::Reg(src2),
                width: OpWidth::W64,
                flags: or_flags,
            },
        ) = (
            &lo_rev_op.kind,
            &hi_op.kind,
            &hi_rev_op.kind,
            &hi_shift_op.kind,
            &or_op.kind,
        )
        else {
            return Ok(None);
        };

        if hi_flags.updates_any()
            || hi_shift_flags.updates_any()
            || or_flags.updates_any()
            || hi_src != src
            || !Self::src_shift_count_eq(amount, 32)
            || hi_rev_src != hi
            || hi_shift_src != hi_rev
            || !Self::src_shift_count_eq(hi_shift_amount, 32)
            || src1 != hi_shifted
            || src2 != lo_rev
        {
            return Ok(None);
        }

        self.lower_rev32(*dst, *src, OpWidth::W64)?;
        Ok(Some(5))
    }

    pub(in crate::lower::aarch64) fn try_lower_fused_bitfield_insert_zero(
        &mut self,
        ops: &[SmirOp],
    ) -> Result<Option<usize>, LowerError> {
        let [bfx_op, shl_op, ..] = ops else {
            return Ok(None);
        };
        if bfx_op.guest_pc != shl_op.guest_pc {
            return Ok(None);
        }

        let (
            OpKind::Bfx {
                dst: extracted,
                src,
                lsb: 0,
                width_bits,
                sign_extend,
                op_width,
            },
            OpKind::Shl {
                dst,
                src: shl_src,
                amount,
                width,
                flags,
            },
        ) = (&bfx_op.kind, &shl_op.kind)
        else {
            return Ok(None);
        };

        let Some(amount) = Self::src_imm(amount) else {
            return Ok(None);
        };
        let amount = (amount as u64 & 0x3f) as i64;
        let bits = i64::from(op_width.bits());
        if flags.updates_any()
            || shl_src != extracted
            // The Bfx result must be a dead virtual scratch: fusing emits only the
            // final SBFIZ/UBFIZ and never writes `extracted`. If it is an
            // architectural register (a real guest Bfx), dropping its write would
            // leave that register stale. (#11)
            || !matches!(extracted, VReg::Virtual(_))
            || width != op_width
            || !(1..bits).contains(&amount)
            || i64::from(*width_bits) + amount > bits
        {
            return Ok(None);
        }

        self.lower_bitfield_insert_zero(
            *dst,
            *src,
            amount as u8,
            *width_bits,
            *sign_extend,
            *op_width,
        )?;
        Ok(Some(2))
    }

    pub(in crate::lower::aarch64) fn try_lower_fused_bitfield_insert_low(
        &mut self,
        ops: &[SmirOp],
    ) -> Result<Option<usize>, LowerError> {
        let [bfx_op, bfi_op, ..] = ops else {
            return Ok(None);
        };
        if bfx_op.guest_pc != bfi_op.guest_pc {
            return Ok(None);
        }

        let (
            OpKind::Bfx {
                dst: extracted,
                src,
                lsb,
                width_bits,
                sign_extend: false,
                op_width,
            },
            OpKind::Bfi {
                dst,
                dst_in,
                src: bfi_src,
                lsb: 0,
                width_bits: bfi_width_bits,
                op_width: bfi_width,
            },
        ) = (&bfx_op.kind, &bfi_op.kind)
        else {
            return Ok(None);
        };

        if bfi_src != extracted
            // The Bfx result must be a dead virtual scratch: fusing to a single
            // BFXIL never writes `extracted`, so an architectural register there
            // (a real guest Bfx) would be left stale. (#12)
            || !matches!(extracted, VReg::Virtual(_))
            || width_bits != bfi_width_bits
            || op_width != bfi_width
        {
            return Ok(None);
        }

        self.lower_bitfield_insert_low(*dst, *dst_in, *src, *lsb, *width_bits, *op_width)?;
        Ok(Some(2))
    }

    pub(in crate::lower::aarch64) fn try_lower_fused_mem_reg_offset(
        &mut self,
        ops: &[SmirOp],
    ) -> Result<Option<usize>, LowerError> {
        if let [
            extend,
            SmirOp {
                kind:
                    OpKind::Shl {
                        dst: shifted,
                        src: shift_src,
                        amount,
                        width: OpWidth::W64,
                        flags: shift_flags,
                    },
                ..
            },
            SmirOp {
                kind:
                    OpKind::Add {
                        dst: addr_tmp,
                        src1: base,
                        src2,
                        width: OpWidth::W64,
                        flags: add_flags,
                    },
                ..
            },
            ..,
        ] = ops
        {
            if !shift_flags.updates_any()
                && !add_flags.updates_any()
                && Self::src_reg_eq(src2, *shifted)
            {
                if let Some((extended, index, option)) = Self::mem_extend_parts(&extend.kind) {
                    if shift_src == &extended {
                        if let Some((rt, addr, size, opc, access_consumed)) =
                            Self::mem_access_sequence_parts(&ops[3..])?
                        {
                            if Self::direct_addr_reg(addr) == Some(*addr_tmp)
                                // Intermediates must be dead virtual scratch: a real
                                // guest extend/shift/add writing architectural regs
                                // must not be fused away (its writes would vanish). (#9)
                                && matches!(addr_tmp, VReg::Virtual(_))
                                && matches!(shifted, VReg::Virtual(_))
                                && matches!(extended, VReg::Virtual(_))
                            {
                                if let Some(s) = Self::mem_shift_bit(amount, size) {
                                    self.lower_mem_reg_offset_access(
                                        rt, *base, index, size, opc, option, s,
                                    )?;
                                    return Ok(Some(3 + access_consumed));
                                }
                            }
                        }
                    }
                }
            }
        }

        if let [
            SmirOp {
                kind:
                    OpKind::Shl {
                        dst: shifted,
                        src: index,
                        amount,
                        width: OpWidth::W64,
                        flags: shift_flags,
                    },
                ..
            },
            SmirOp {
                kind:
                    OpKind::Add {
                        dst: addr_tmp,
                        src1: base,
                        src2,
                        width: OpWidth::W64,
                        flags: add_flags,
                    },
                ..
            },
            ..,
        ] = ops
        {
            if !shift_flags.updates_any()
                && !add_flags.updates_any()
                && Self::src_reg_eq(src2, *shifted)
            {
                if let Some((rt, addr, size, opc, access_consumed)) =
                    Self::mem_access_sequence_parts(&ops[2..])?
                {
                    if Self::direct_addr_reg(addr) == Some(*addr_tmp)
                        // Intermediates must be dead virtual scratch (see #9).
                        && matches!(addr_tmp, VReg::Virtual(_))
                        && matches!(shifted, VReg::Virtual(_))
                    {
                        if let Some(s) = Self::mem_shift_bit(amount, size) {
                            self.lower_mem_reg_offset_access(
                                rt, *base, *index, size, opc, 0b011, s,
                            )?;
                            return Ok(Some(2 + access_consumed));
                        }
                    }
                }
            }
        }

        if let [
            extend,
            SmirOp {
                kind:
                    OpKind::Add {
                        dst: addr_tmp,
                        src1: base,
                        src2,
                        width: OpWidth::W64,
                        flags,
                    },
                ..
            },
            ..,
        ] = ops
        {
            if !flags.updates_any() {
                if let Some((extended, index, option)) = Self::mem_extend_parts(&extend.kind) {
                    if Self::src_reg_eq(src2, extended) {
                        if let Some((rt, addr, size, opc, access_consumed)) =
                            Self::mem_access_sequence_parts(&ops[2..])?
                        {
                            if Self::direct_addr_reg(addr) == Some(*addr_tmp)
                                // Intermediates must be dead virtual scratch (see #9).
                                && matches!(addr_tmp, VReg::Virtual(_))
                                && matches!(extended, VReg::Virtual(_))
                            {
                                self.lower_mem_reg_offset_access(
                                    rt, *base, index, size, opc, option, 0,
                                )?;
                                return Ok(Some(2 + access_consumed));
                            }
                        }
                    }
                }
            }
        }

        if let [
            SmirOp {
                kind:
                    OpKind::Add {
                        dst: addr_tmp,
                        src1: base,
                        src2,
                        width: OpWidth::W64,
                        flags,
                    },
                ..
            },
            ..,
        ] = ops
        {
            if !flags.updates_any() {
                if let SrcOperand::Reg(index) = src2 {
                    if let Some((rt, addr, size, opc, access_consumed)) =
                        Self::mem_access_sequence_parts(&ops[1..])?
                    {
                        if Self::direct_addr_reg(addr) == Some(*addr_tmp)
                            // The Add result must be a dead virtual scratch: a real
                            // guest `add xN, ...; ldr/str [xN]` must not drop the
                            // architectural Add write. (#9)
                            && matches!(addr_tmp, VReg::Virtual(_))
                        {
                            self.lower_mem_reg_offset_access(
                                rt, *base, *index, size, opc, 0b011, 0,
                            )?;
                            return Ok(Some(1 + access_consumed));
                        }
                    }
                }
            }
        }

        Ok(None)
    }

    pub(in crate::lower::aarch64) fn try_lower_fused_ldclr(
        &mut self,
        ops: &[SmirOp],
    ) -> Result<Option<usize>, LowerError> {
        let [
            SmirOp {
                guest_pc,
                kind:
                    OpKind::Not {
                        dst: inverted,
                        src,
                        width: not_width,
                    },
                ..
            },
            SmirOp {
                guest_pc: atomic_pc,
                kind:
                    OpKind::AtomicRmw {
                        dst,
                        addr,
                        src: atomic_src,
                        op: AtomicOp::And,
                        width,
                        order,
                    },
                ..
            },
            ..,
        ] = ops
        else {
            return Ok(None);
        };

        if guest_pc != atomic_pc
            || atomic_src != inverted
            || !matches!(inverted, VReg::Virtual(_))
            || *not_width != OpWidth::W64
        {
            return Ok(None);
        }

        self.lower_ldclr(*dst, addr, *src, *width, *order)?;
        Ok(Some(2))
    }

    pub(in crate::lower::aarch64) fn try_lower_fused_inverted_shifted_logic(
        &mut self,
        ops: &[SmirOp],
    ) -> Result<Option<usize>, LowerError> {
        let [
            SmirOp {
                kind:
                    OpKind::Mov {
                        dst: shifted,
                        src: shifted_src @ SrcOperand::Shifted { .. },
                        width: mov_width,
                    },
                ..
            },
            SmirOp {
                kind:
                    OpKind::Not {
                        dst: inverted,
                        src: not_src,
                        width: not_width,
                    },
                ..
            },
            ..,
        ] = ops
        else {
            return Ok(None);
        };

        if not_src != shifted
            || !matches!(shifted, VReg::Virtual(_))
            || mov_width != not_width
            || !matches!(mov_width, OpWidth::W32 | OpWidth::W64)
        {
            return Ok(None);
        }

        let (rm, shift, amount) = Self::logical_src2(shifted_src, *mov_width)?;

        if let Some(op) = ops.get(2) {
            let Some((dst, src1, src2, width, flags, opc)) = (match &op.kind {
                OpKind::Or {
                    dst,
                    src1,
                    src2,
                    width,
                    flags,
                } => Some((dst, src1, src2, width, flags, 0b01)),
                OpKind::Xor {
                    dst,
                    src1,
                    src2,
                    width,
                    flags,
                } => Some((dst, src1, src2, width, flags, 0b10)),
                _ => None,
            }) else {
                let dst = Self::dst_gpr_arm_or_x86(*inverted)?;
                self.emit_logic_shifted(dst, 31, rm, 0b01, true, shift, amount, *mov_width)?;
                return Ok(Some(2));
            };

            if !flags.updates_any()
                && width == mov_width
                && matches!(src2, SrcOperand::Reg(reg) if reg == inverted)
            {
                let dst = Self::dst_gpr_arm_or_x86(*dst)?;
                let rn = Self::gpr_arm_or_x86(*src1)?;
                self.emit_logic_shifted(dst, rn, rm, opc, true, shift, amount, *mov_width)?;
                return Ok(Some(3));
            }
        }

        let dst = Self::dst_gpr_arm_or_x86(*inverted)?;
        self.emit_logic_shifted(dst, 31, rm, 0b01, true, shift, amount, *mov_width)?;
        Ok(Some(2))
    }

    pub(in crate::lower::aarch64) fn try_lower_fused_inverted_reg_logic(
        &mut self,
        ops: &[SmirOp],
    ) -> Result<Option<usize>, LowerError> {
        let [
            SmirOp {
                kind:
                    OpKind::Not {
                        dst: inverted,
                        src,
                        width: not_width,
                    },
                ..
            },
            next,
            ..,
        ] = ops
        else {
            return Ok(None);
        };

        if !matches!(inverted, VReg::Virtual(_))
            || !matches!(not_width, OpWidth::W32 | OpWidth::W64)
        {
            return Ok(None);
        }

        let Some((dst, src1, src2, width, flags, opc)) = (match &next.kind {
            OpKind::Or {
                dst,
                src1,
                src2,
                width,
                flags,
            } => Some((dst, src1, src2, width, flags, 0b01)),
            OpKind::Xor {
                dst,
                src1,
                src2,
                width,
                flags,
            } => Some((dst, src1, src2, width, flags, 0b10)),
            _ => None,
        }) else {
            return Ok(None);
        };

        if flags.updates_any()
            || width != not_width
            || !matches!(src2, SrcOperand::Reg(reg) if reg == inverted)
        {
            return Ok(None);
        }

        let dst = Self::dst_gpr_arm_or_x86(*dst)?;
        let rn = Self::gpr_arm_or_x86(*src1)?;
        let rm = Self::gpr_arm_or_x86(*src)?;
        self.emit_logic_shifted(dst, rn, rm, opc, true, 0, 0, *not_width)?;
        Ok(Some(2))
    }

    pub(in crate::lower::aarch64) fn try_lower_fused_sysreg_access(
        &mut self,
        ops: &[SmirOp],
    ) -> Result<Option<usize>, LowerError> {
        let [
            SmirOp {
                kind:
                    OpKind::And {
                        dst: masked,
                        src1,
                        src2,
                        width,
                        flags,
                    },
                ..
            },
            SmirOp {
                kind:
                    OpKind::Mov {
                        dst,
                        src: SrcOperand::Reg(mov_src),
                        width: mov_width,
                    },
                ..
            },
            ..,
        ] = ops
        else {
            return Ok(None);
        };

        if flags.updates_any() || mov_src != masked {
            return Ok(None);
        }

        if let Some(reg) = Self::sysreg_vreg(*src1) {
            let Some(info) = Self::sysreg_info(reg) else {
                return Ok(None);
            };
            if *width != info.read_width
                || *mov_width != OpWidth::W64
                || !Self::src_masked_imm_eq(src2, info.mask, info.read_width)
            {
                return Ok(None);
            }
            self.emit_sysreg(Self::dst_gpr(*dst)?, reg, true)?;
            return Ok(Some(2));
        }

        let Some(reg) = Self::sysreg_vreg(*dst) else {
            return Ok(None);
        };
        let Some(info) = Self::sysreg_info(reg) else {
            return Ok(None);
        };
        if *width != OpWidth::W64
            || *mov_width != info.write_width
            || !Self::src_masked_imm_eq(src2, info.mask, info.write_width)
        {
            return Ok(None);
        }
        self.emit_sysreg(Self::gpr(*src1)?, reg, false)?;
        Ok(Some(2))
    }

    pub(in crate::lower::aarch64) fn try_lower_fused_select(
        &mut self,
        ops: &[SmirOp],
    ) -> Result<Option<usize>, LowerError> {
        let Some(SmirOp {
            kind:
                OpKind::TestCondition {
                    dst: cond_vreg,
                    cond,
                },
            ..
        }) = ops.first()
        else {
            return Ok(None);
        };
        let Some(next) = ops.get(1) else {
            return Ok(None);
        };

        if let OpKind::Select {
            dst,
            cond: select_cond,
            src_true,
            src_false,
            width,
        } = &next.kind
        {
            if select_cond == cond_vreg {
                self.lower_fused_select(
                    *dst,
                    *cond,
                    *src_true,
                    *src_false,
                    CondSelectFalseOp::Identity,
                    *width,
                )?;
                return Ok(Some(2));
            }
        }

        let Some(select) = ops.get(2) else {
            return Ok(None);
        };
        let OpKind::Select {
            dst,
            cond: select_cond,
            src_true,
            src_false,
            width,
        } = &select.kind
        else {
            return Ok(None);
        };
        if select_cond != cond_vreg {
            return Ok(None);
        }

        if let Some((false_tmp, false_base, false_op, op_width)) =
            Self::cond_select_false_transform(&next.kind)
        {
            if src_false == &false_tmp && width == &op_width {
                self.lower_fused_select(*dst, *cond, *src_true, false_base, false_op, *width)?;
                return Ok(Some(3));
            }
        }

        if let Some((true_tmp, true_base, true_op, op_width)) =
            Self::cond_select_false_transform(&next.kind)
        {
            if src_true == &true_tmp && width == &op_width {
                let cond = match Self::inverted_arm_cond_code(*cond) {
                    Ok(cond) => cond,
                    Err(_) => return Ok(None),
                };
                self.lower_fused_select_cond(*dst, cond, *src_false, true_base, true_op, *width)?;
                return Ok(Some(3));
            }
        }

        Ok(None)
    }

    pub(in crate::lower::aarch64) fn try_lower_fused_cond_compare(
        &mut self,
        ops: &[SmirOp],
    ) -> Result<Option<usize>, LowerError> {
        let [
            SmirOp {
                kind:
                    OpKind::TestCondition {
                        dst: cond_vreg,
                        cond,
                    },
                ..
            },
            cmp_op,
            SmirOp {
                kind:
                    OpKind::Mov {
                        dst: cmp_nzcv,
                        src: SrcOperand::Reg(VReg::Arch(ArchReg::Arm(ArmReg::Nzcv))),
                        width: OpWidth::W32,
                    },
                ..
            },
            SmirOp {
                kind:
                    OpKind::Select {
                        dst: final_nzcv,
                        cond: select_cond,
                        src_true,
                        src_false,
                        width: OpWidth::W32,
                    },
                ..
            },
            SmirOp {
                kind:
                    OpKind::Mov {
                        dst: VReg::Arch(ArchReg::Arm(ArmReg::Nzcv)),
                        src: SrcOperand::Reg(writeback_nzcv),
                        width: OpWidth::W32,
                    },
                ..
            },
            ..,
        ] = ops
        else {
            return Ok(None);
        };

        if select_cond != cond_vreg || writeback_nzcv != final_nzcv {
            return Ok(None);
        }

        let Some((discarded_dst, rn, src2, subtract, width)) =
            Self::cond_compare_op_args(&cmp_op.kind)
        else {
            return Ok(None);
        };
        if !matches!(discarded_dst, VReg::Virtual(_)) {
            return Ok(None);
        }

        let src2 = Self::cond_compare_src2(src2)?;
        let (fallback_nzcv, cond) = if src_true == cmp_nzcv {
            let VReg::Imm(fallback_nzcv) = src_false else {
                return Ok(None);
            };
            (*fallback_nzcv, Self::arm_cond_code(*cond)?)
        } else if src_false == cmp_nzcv {
            let VReg::Imm(fallback_nzcv) = src_true else {
                return Ok(None);
            };
            let cond = match Self::inverted_arm_cond_code(*cond) {
                Ok(cond) => cond,
                Err(_) => return Ok(None),
            };
            (*fallback_nzcv, cond)
        } else {
            return Ok(None);
        };
        let nzcv = Self::cond_compare_nzcv(fallback_nzcv)?;
        let rn = Self::gpr_arm_or_x86(rn)?;
        match src2 {
            CondCompareSource::Encoded { rm_imm5, immediate } => {
                self.emit_cond_compare(rn, rm_imm5, cond, nzcv, subtract, immediate, width)?;
            }
            CondCompareSource::Immediate(imm) => {
                let scratches = Self::scratch_regs(&[rn], 1)?;
                let rm = scratches[0];
                self.emit_scratch_save(&scratches);
                self.emit_mov_imm(rm, imm, width)?;
                self.emit_cond_compare(rn, rm, cond, nzcv, subtract, false, width)?;
                self.emit_scratch_restore(&scratches);
            }
        }
        Ok(Some(5))
    }
}
