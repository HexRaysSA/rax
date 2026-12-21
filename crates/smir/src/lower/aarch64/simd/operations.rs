use super::super::*;

impl Aarch64Lowerer {
    pub(in crate::lower::aarch64) fn lower_vload(
        &mut self,
        dst: VReg,
        addr: &Address,
        width: VecWidth,
    ) -> Result<(), LowerError> {
        let rt = Self::fp_reg(dst)?;
        self.lower_simd_mem_access(rt, addr, width, true)
    }

    pub(in crate::lower::aarch64) fn lower_vstore(
        &mut self,
        src: VReg,
        addr: &Address,
        width: VecWidth,
    ) -> Result<(), LowerError> {
        let rt = Self::fp_reg(src)?;
        self.lower_simd_mem_access(rt, addr, width, false)
    }

    pub(in crate::lower::aarch64) fn lower_vmov(
        &mut self,
        dst: VReg,
        src: VReg,
        width: VecWidth,
    ) -> Result<(), LowerError> {
        let rd = Self::fp_reg(dst)?;
        let rn = Self::fp_reg(src)?;
        self.emit_simd_logical(rd, rn, rn, width, SimdLogicOp::Or)
    }

    pub(in crate::lower::aarch64) fn lower_vbit_select(
        &mut self,
        dst: VReg,
        mask: VReg,
        src_true: VReg,
        src_false: VReg,
        width: VecWidth,
    ) -> Result<(), LowerError> {
        let rd = Self::fp_reg(dst)?;
        let q = Self::simd_vec_q(width)?;

        if mask == dst {
            let rn = Self::fp_reg(src_true)?;
            let rm = Self::fp_reg(src_false)?;
            self.emit_simd_three_same(rd, rn, rm, q, 1, 0b01, 0b00011);
            return Ok(());
        }

        if src_false == dst {
            let rn = Self::fp_reg(src_true)?;
            let rm = Self::fp_reg(mask)?;
            self.emit_simd_three_same(rd, rn, rm, q, 1, 0b10, 0b00011);
            return Ok(());
        }

        if src_true == dst {
            let rn = Self::fp_reg(src_false)?;
            let rm = Self::fp_reg(mask)?;
            self.emit_simd_three_same(rd, rn, rm, q, 1, 0b11, 0b00011);
            return Ok(());
        }

        Err(LowerError::UnsupportedOp {
            op: format!(
                "AArch64 native VBitSelect shape dst={dst:?} mask={mask:?} true={src_true:?} false={src_false:?}"
            ),
        })
    }

    /// Lower a vector two-source permute (ZIP/UZP/TRN) to the native AArch64
    /// "advanced SIMD permute" form.
    pub(in crate::lower::aarch64) fn lower_vpermute2(
        &mut self,
        dst: VReg,
        src1: VReg,
        src2: VReg,
        elem: VecElementType,
        lanes: u8,
        kind: VecPermuteKind,
    ) -> Result<(), LowerError> {
        let rd = Self::fp_reg(dst)?;
        let rn = Self::fp_reg(src1)?;
        let rm = Self::fp_reg(src2)?;
        let (q, size) = Self::simd_integer_shape(elem, lanes)?;
        let opcode = match kind {
            VecPermuteKind::Uzp1 => 0b001,
            VecPermuteKind::Trn1 => 0b010,
            VecPermuteKind::Zip1 => 0b011,
            VecPermuteKind::Uzp2 => 0b101,
            VecPermuteKind::Trn2 => 0b110,
            VecPermuteKind::Zip2 => 0b111,
        };
        self.emit_simd_permute(rd, rn, rm, q, size, opcode);
        Ok(())
    }

    /// Lower a vector table lookup (TBL/TBX) to the native AArch64 "advanced
    /// SIMD table lookup" form: `0 Q 0 01110 00 0 Rm 0 len op 00 Rn Rd`, where
    /// len = num_tables - 1 (the native instruction reads the consecutive table
    /// registers Rn..Rn+len itself) and op = TBX.
    pub(in crate::lower::aarch64) fn lower_vtable(
        &mut self,
        dst: VReg,
        table: VReg,
        num_tables: u8,
        index: VReg,
        lanes: u8,
        is_tbx: bool,
    ) -> Result<(), LowerError> {
        if !(1..=4).contains(&num_tables) {
            return Err(LowerError::UnsupportedOp {
                op: format!("AArch64 TBL/TBX table count {num_tables}"),
            });
        }
        let rd = Self::fp_reg(dst)?;
        let rn = Self::fp_reg(table)?;
        let rm = Self::fp_reg(index)?;
        let q = if lanes == 16 { 1 } else { 0 };
        let len = u32::from(num_tables - 1);
        let op = if is_tbx { 1 } else { 0 };
        self.emit(
            0x0e00_0000
                | (q << 30)
                | ((rm as u32) << 16)
                | (len << 13)
                | (op << 12)
                | ((rn as u32) << 5)
                | (rd as u32),
        );
        Ok(())
    }

    pub(in crate::lower::aarch64) fn lower_vfp16_arith(
        &mut self,
        dst: VReg,
        src1: VReg,
        src2: VReg,
        op: Avx10FP16Op,
        width: VecWidth,
    ) -> Result<(), LowerError> {
        // FP16 Advanced SIMD arithmetic (FADD/FSUB/FMUL/FDIV .4h/.8h) requires the
        // optional FEAT_FP16 extension. On a host without it the emitted encodings
        // are UNDEFINED and would SIGILL, so bail to the interpreter (which performs
        // FP16 in software) when the host lacks the feature. (#32)
        if !self.fp16_available {
            return Err(LowerError::UnsupportedOp {
                op: "AArch64 native FP16 vector arithmetic without host FEAT_FP16".into(),
            });
        }
        let rd = Self::fp_reg(dst)?;
        let rn = Self::fp_reg(src1)?;
        let q = Self::simd_fp16_shape(width)?;
        if op == Avx10FP16Op::Sqrt {
            // FSQRT Vd.{4H,8H}, Vn.{4H,8H}
            self.emit(0x2ef9_f800 | (q << 30) | ((rn as u32) << 5) | (rd as u32));
            return Ok(());
        }
        let rm = Self::fp_reg(src2)?;
        let (u, a, opcode) = match op {
            Avx10FP16Op::Add => (0, 0, 0b010),
            Avx10FP16Op::Sub => (0, 1, 0b010),
            Avx10FP16Op::Mul => (1, 0, 0b011),
            Avx10FP16Op::Div => (1, 0, 0b111),
            // Intel VMINPH/VMAXPH select src2 bit-for-bit on unordered or equal
            // operands, which differs from AArch64 FMIN/FMAX (NaN-propagating)
            // and FMINNM/FMAXNM (numeric). Keep fail-closed.
            Avx10FP16Op::Min | Avx10FP16Op::Max => {
                return Err(LowerError::UnsupportedOp {
                    op: format!("AArch64 native AVX10 FP16 operation {op:?}"),
                });
            }
            Avx10FP16Op::Sqrt => unreachable!(),
        };
        self.emit_simd_fp16_three_same(rd, rn, rm, q, u, a, opcode);
        Ok(())
    }

    pub(in crate::lower::aarch64) fn lower_vfma(
        &mut self,
        dst: VReg,
        src1: VReg,
        src2: VReg,
        acc: VReg,
        elem: VecElementType,
        lanes: u8,
        negate_product: bool,
        negate_acc: bool,
    ) -> Result<(), LowerError> {
        if negate_acc {
            return Err(LowerError::UnsupportedOp {
                op: "AArch64 native vector FMA negated accumulator".to_string(),
            });
        }

        let rd = Self::fp_reg(dst)?;
        let rn = Self::fp_reg(src1)?;
        let rm = Self::fp_reg(src2)?;
        let ra = Self::fp_reg(acc)?;
        let (q, elem_size) = Self::simd_float_shape(elem, lanes)?;
        if rd != ra {
            if rd == rn || rd == rm {
                return Err(LowerError::UnsupportedOp {
                    op: "AArch64 native vector FMA accumulator copy alias".to_string(),
                });
            }
            let width = if q == 1 {
                VecWidth::V128
            } else {
                VecWidth::V64
            };
            self.lower_vmov(dst, acc, width)?;
        }

        let size = if negate_product {
            elem_size | 0b10
        } else {
            elem_size
        };
        self.emit_simd_three_same(rd, rn, rm, q, 0, size, 0b11001);
        Ok(())
    }

    pub(in crate::lower::aarch64) fn lower_vnavg(
        &mut self,
        dst: VReg,
        src1: VReg,
        src2: VReg,
        elem: VecElementType,
        lanes: u8,
        signed: bool,
    ) -> Result<(), LowerError> {
        self.lower_vlane_three_same(dst, src1, src2, elem, lanes, signed, 0b00100, false)
    }

    pub(in crate::lower::aarch64) fn lower_vpopcnt(
        &mut self,
        dst: VReg,
        src: VReg,
        elem: VecElementType,
        width: VecWidth,
    ) -> Result<(), LowerError> {
        if elem != VecElementType::I8 {
            return Err(LowerError::UnsupportedOp {
                op: format!("AArch64 native VPopcnt element {elem:?}"),
            });
        }
        self.lower_vlane_unary_two_reg(dst, src, elem, width.lanes(elem) as u8, 0, 0b00101, false)
    }

    pub(in crate::lower::aarch64) fn lower_vmpsadbw(
        &mut self,
        dst: VReg,
        src1: VReg,
        src2: VReg,
        width: VecWidth,
        imm: u8,
    ) -> Result<(), LowerError> {
        if width != VecWidth::V128 {
            return Err(LowerError::UnsupportedOp {
                op: format!("AArch64 native VMPSADBW width {width:?}"),
            });
        }

        let rd = Self::fp_reg(dst)?;
        let rn = Self::fp_reg(src1)?;
        let rm = Self::fp_reg(src2)?;
        let (src1_work, src2_work) = Self::scratch_fp_reg_pair(&[rd, rn, rm])?;
        let simd_scratches = [src1_work, src2_work];
        self.emit_simd_scratch_save(&simd_scratches);
        self.emit_simd_logical(src1_work, rn, rn, VecWidth::V128, SimdLogicOp::Or)?;
        self.emit_simd_logical(src2_work, rm, rm, VecWidth::V128, SimdLogicOp::Or)?;

        let scratches = Self::scratch_regs(&[], 6)?;
        self.emit_scratch_save(&scratches);
        let lhs = scratches[0];
        let rhs = scratches[1];
        let diff = scratches[2];
        let alt = scratches[3];
        let sum = scratches[4];
        let saved_flags = scratches[5];
        self.emit_sysreg(saved_flags, ArmReg::Nzcv, true)?;

        // VMPSADBW computes eight SAD results: lane `i` slides a 4-byte window over
        // SRC1 (window start = imm[2]*4, then + i) and compares it against a FIXED
        // 4-byte block from SRC2 (block = imm[1:0]*4). The previous code had this
        // backwards (fixed SRC1, sliding SRC2). Every byte index stays inside the
        // 128-bit lane (src1 max 4+7+3=14, src2 max 12+3=15), so no padding. (#33)
        let src1_base = ((imm >> 2) & 0x1) * 4;
        let src2_base = (imm & 0x3) * 4;
        let uge = Self::arm_cond_code(Condition::Uge)?;
        for lane in 0..8 {
            self.emit_mov_imm(sum, 0, OpWidth::W32)?;
            for offset in 0..4 {
                let (_, src1_imm5) =
                    Self::simd_lane_imm5(VecElementType::I8, src1_base + lane + offset)?;
                self.emit_simd_umov(lhs, src1_work, src1_imm5, false);

                let (_, src2_imm5) = Self::simd_lane_imm5(VecElementType::I8, src2_base + offset)?;
                self.emit_simd_umov(rhs, src2_work, src2_imm5, false);

                self.emit_addsub_reg(diff, lhs, rhs, true, true, OpWidth::W32)?;
                self.emit_addsub_reg(alt, rhs, lhs, true, false, OpWidth::W32)?;
                self.emit_cond_select(diff, diff, alt, uge, 0, 0, OpWidth::W32)?;
                self.emit_addsub_reg(sum, sum, diff, false, false, OpWidth::W32)?;
            }
            let (_, dst_imm5) = Self::simd_lane_imm5(VecElementType::I16, lane)?;
            self.emit_simd_ins_general(rd, sum, dst_imm5);
        }

        self.emit_sysreg(saved_flags, ArmReg::Nzcv, false)?;
        self.emit_scratch_restore(&scratches);
        self.emit_simd_scratch_restore(&simd_scratches);
        Ok(())
    }

    pub(in crate::lower::aarch64) fn lower_vminmax(
        &mut self,
        dst: VReg,
        src1: VReg,
        src2: VReg,
        elem: VecElementType,
        width: VecWidth,
        imm: u8,
    ) -> Result<(), LowerError> {
        if !matches!(elem, VecElementType::F32 | VecElementType::F64) {
            return Err(LowerError::UnsupportedOp {
                op: format!("AArch64 native VMINMAX element {elem:?}"),
            });
        }

        let lanes = width.lanes(elem) as u8;
        let op = if imm & 1 == 0 {
            SimdArithmeticOp::Min { signed: false }
        } else {
            SimdArithmeticOp::Max
        };
        self.lower_vfloat_arith(dst, src1, src2, elem, lanes, op)
    }

    pub(in crate::lower::aarch64) fn lower_vpermute_mask_indices(
        &mut self,
        rd: u8,
        rm: u8,
        mask: i64,
    ) -> Result<(), LowerError> {
        let (imm_n, immr, imms) = Self::logical_bitmask_imm(mask, OpWidth::W32)?;
        let mut lane_imm5 = Vec::with_capacity(16);
        for lane in 0..16 {
            let (_, imm5) = Self::simd_lane_imm5(VecElementType::I8, lane)?;
            lane_imm5.push(imm5);
        }

        let scratches = Self::scratch_regs(&[], 1)?;
        self.emit_scratch_save(&scratches);
        let scratch = scratches[0];
        for imm5 in lane_imm5 {
            self.emit_simd_umov(scratch, rm, imm5, false);
            self.emit_logic_imm(scratch, scratch, 0b00, imm_n, immr, imms, OpWidth::W32)?;
            self.emit_simd_ins_general(rd, scratch, imm5);
        }
        self.emit_scratch_restore(&scratches);
        Ok(())
    }

    pub(in crate::lower::aarch64) fn lower_vpermute(
        &mut self,
        dst: VReg,
        src1: VReg,
        src2: Option<VReg>,
        indices: VReg,
        elem: VecElementType,
        width: VecWidth,
        overwrite_table: bool,
    ) -> Result<(), LowerError> {
        if elem != VecElementType::I8 || width != VecWidth::V128 {
            return Err(LowerError::UnsupportedOp {
                op: format!("AArch64 native vector permute elem={elem:?} width={width:?}"),
            });
        }
        if src2.is_none() && overwrite_table {
            return Err(LowerError::UnsupportedOp {
                op: "AArch64 native vector permute missing second table".to_string(),
            });
        }

        let rd = Self::fp_reg(dst)?;
        let rn = Self::fp_reg(src1)?;
        let rm = Self::fp_reg(indices)?;
        if let Some(src2) = src2 {
            let r2 = Self::fp_reg(src2)?;
            let (table0, table1) = Self::scratch_fp_reg_pair(&[rd, rn, r2, rm])?;
            let tables = [table0, table1];
            self.emit_simd_scratch_save(&tables);
            self.emit_simd_logical(table0, rn, rn, VecWidth::V128, SimdLogicOp::Or)?;
            self.emit_simd_logical(table1, r2, r2, VecWidth::V128, SimdLogicOp::Or)?;
            self.lower_vpermute_mask_indices(rd, rm, 0x1f)?;
            self.emit_simd_tbl(rd, table0, rd, 1, 1, 0);
            self.emit_simd_scratch_restore(&tables);
        } else if rd == rn {
            let table = Self::scratch_fp_reg(&[rd, rm])?;
            self.emit_simd_scratch_save(&[table]);
            self.emit_simd_logical(table, rn, rn, VecWidth::V128, SimdLogicOp::Or)?;
            self.lower_vpermute_mask_indices(rd, rm, 0x0f)?;
            self.emit_simd_tbl(rd, table, rd, 1, 0, 0);
            self.emit_simd_scratch_restore(&[table]);
        } else {
            self.lower_vpermute_mask_indices(rd, rm, 0x0f)?;
            self.emit_simd_tbl(rd, rn, rd, 1, 0, 0);
        }
        Ok(())
    }
}
