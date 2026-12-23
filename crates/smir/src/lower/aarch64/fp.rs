use super::*;

impl Aarch64Lowerer {
    #[cfg(target_arch = "aarch64")]
    pub(super) fn detect_fp16_available() -> bool {
        std::arch::is_aarch64_feature_detected!("fp16")
    }

    #[cfg(not(target_arch = "aarch64"))]
    pub(super) fn detect_fp16_available() -> bool {
        true
    }

    #[cfg(any(test, feature = "test-instrumentation"))]
    pub fn set_fp16_available_for_test(&mut self, available: bool) {
        self.fp16_available = available;
    }

    pub(super) fn emit_fp_two_source(
        &mut self,
        rd: u8,
        rn: u8,
        rm: u8,
        opcode: u32,
        precision: FpPrecision,
    ) -> Result<(), LowerError> {
        let fp_type = self.fp_type_for_op(precision, true)?;
        self.emit(
            (0b00011110 << 24)
                | (fp_type << 22)
                | (1 << 21)
                | ((rm as u32) << 16)
                | ((opcode & 0xf) << 12)
                | (0b10 << 10)
                | ((rn as u32) << 5)
                | (rd as u32),
        );
        Ok(())
    }

    pub(super) fn emit_fp_one_source_with_feat(
        &mut self,
        rd: u8,
        rn: u8,
        opcode: u32,
        precision: FpPrecision,
        require_feat_fp16: bool,
    ) -> Result<(), LowerError> {
        let fp_type = self.fp_type_for_op(precision, require_feat_fp16)?;
        self.emit(
            (0b00011110 << 24)
                | (fp_type << 22)
                | (1 << 21)
                | ((opcode & 0x1f) << 15)
                | (0b10000 << 10)
                | ((rn as u32) << 5)
                | (rd as u32),
        );
        Ok(())
    }

    pub(super) fn emit_fp_one_source(
        &mut self,
        rd: u8,
        rn: u8,
        opcode: u32,
        precision: FpPrecision,
    ) -> Result<(), LowerError> {
        self.emit_fp_one_source_with_feat(rd, rn, opcode, precision, true)
    }

    /// Emit FCMP, or FCMPE when `signaling`. Without `rm` the instruction
    /// compares with positive zero.
    pub(super) fn emit_fp_compare(
        &mut self,
        rn: u8,
        rm: Option<u8>,
        precision: FpPrecision,
        signaling: bool,
    ) -> Result<(), LowerError> {
        let fp_type = self.fp_type_for_op(precision, true)?;
        let compares_with_zero = rm.is_none();
        self.emit(
            (0b00011110 << 24)
                | (fp_type << 22)
                | (1 << 21)
                | (u32::from(rm.unwrap_or(0)) << 16)
                | (0b1000 << 10)
                | (u32::from(rn) << 5)
                | (u32::from(signaling) << 4)
                | (u32::from(compares_with_zero) << 3),
        );
        Ok(())
    }

    pub(super) fn emit_fp_three_source(
        &mut self,
        rd: u8,
        rn: u8,
        rm: u8,
        ra: u8,
        o1: u32,
        o0: u32,
        precision: FpPrecision,
    ) -> Result<(), LowerError> {
        let fp_type = self.fp_type_for_op(precision, true)?;
        self.emit(
            (0b00011111 << 24)
                | (fp_type << 22)
                | ((o1 & 1) << 21)
                | ((rm as u32) << 16)
                | ((o0 & 1) << 15)
                | ((ra as u32) << 10)
                | ((rn as u32) << 5)
                | (rd as u32),
        );
        Ok(())
    }

    pub(super) fn emit_int_to_fp(
        &mut self,
        rd: u8,
        rn: u8,
        int_width: OpWidth,
        fp_precision: FpPrecision,
        signed: bool,
    ) -> Result<(), LowerError> {
        let sf = Self::sf(int_width)?;
        let ptype = self.fp_type_for_op(fp_precision, true)?;
        let opcode = if signed { 0b010 } else { 0b011 };
        self.emit(
            (sf << 31)
                | (0b0011110 << 24)
                | (ptype << 22)
                | (1 << 21)
                | (opcode << 16)
                | ((rn as u32) << 5)
                | (rd as u32),
        );
        Ok(())
    }

    pub(super) fn emit_fp_to_int(
        &mut self,
        rd: u8,
        rn: u8,
        fp_precision: FpPrecision,
        int_width: OpWidth,
        signed: bool,
        round: FpRoundMode,
    ) -> Result<(), LowerError> {
        let sf = Self::sf(int_width)?;
        let ptype = self.fp_type_for_op(fp_precision, true)?;
        let (rmode, opcode) = if round == FpRoundMode::RoundNearestTiesAway {
            (0b00, if signed { 0b100 } else { 0b101 })
        } else {
            (
                Self::fp_to_int_rmode(round)?,
                if signed { 0b000 } else { 0b001 },
            )
        };
        self.emit(
            (sf << 31)
                | (0b0011110 << 24)
                | (ptype << 22)
                | (1 << 21)
                | (rmode << 19)
                | (opcode << 16)
                | ((rn as u32) << 5)
                | (rd as u32),
        );
        Ok(())
    }

    /// Lower a vector FP numeric min/max (FMAXNM/FMINNM): three-same FP, U=0,
    /// opcode 11000, with a = size<1> selecting max (0) vs min (1) and sz the
    /// single/double element width.
    pub(super) fn lower_vfminmaxnm(
        &mut self,
        dst: VReg,
        src1: VReg,
        src2: VReg,
        elem: VecElementType,
        lanes: u8,
        min: bool,
    ) -> Result<(), LowerError> {
        let rd = Self::fp_reg(dst)?;
        let rn = Self::fp_reg(src1)?;
        let rm = Self::fp_reg(src2)?;
        let (q, sz) = Self::simd_float_shape(elem, lanes)?;
        let size = if min { 0b10 | sz } else { sz };
        self.emit_simd_three_same(rd, rn, rm, q, 0, size, 0b11000);
        Ok(())
    }

    pub(super) fn lower_fp_binary(
        &mut self,
        dst: VReg,
        src1: VReg,
        src2: VReg,
        precision: FpPrecision,
        opcode: u32,
    ) -> Result<(), LowerError> {
        let rd = Self::fp_reg(dst)?;
        let rn = Self::fp_reg(src1)?;
        let rm = Self::fp_reg(src2)?;
        self.emit_fp_two_source(rd, rn, rm, opcode, precision)
    }

    pub(super) fn lower_fp_unary(
        &mut self,
        dst: VReg,
        src: VReg,
        precision: FpPrecision,
        opcode: u32,
    ) -> Result<(), LowerError> {
        let rd = Self::fp_reg(dst)?;
        let rn = Self::fp_reg(src)?;
        self.emit_fp_one_source(rd, rn, opcode, precision)
    }

    pub(super) fn lower_fp_round(
        &mut self,
        dst: VReg,
        src: VReg,
        precision: FpPrecision,
        mode: FpRoundMode,
    ) -> Result<(), LowerError> {
        let opcode = match mode {
            FpRoundMode::RoundNearest => 0b01000,         // FRINTN
            FpRoundMode::RoundUp => 0b01001,              // FRINTP
            FpRoundMode::RoundDown => 0b01010,            // FRINTM
            FpRoundMode::RoundTowardZero => 0b01011,      // FRINTZ
            FpRoundMode::RoundNearestTiesAway => 0b01100, // FRINTA
            FpRoundMode::Dynamic => 0b01111,              // FRINTI
        };
        self.lower_fp_unary(dst, src, precision, opcode)
    }

    pub(super) fn lower_fp_compare(
        &mut self,
        src1: VReg,
        src2: VReg,
        precision: FpPrecision,
        signaling: bool,
    ) -> Result<(), LowerError> {
        let rn = Self::fp_reg(src1)?;
        let rm = match src2 {
            VReg::Imm(0) => None,
            register => Some(Self::fp_reg(register)?),
        };
        self.emit_fp_compare(rn, rm, precision, signaling)
    }

    pub(super) fn lower_fp_convert(
        &mut self,
        dst: VReg,
        src: VReg,
        from: FpPrecision,
        to: FpPrecision,
    ) -> Result<(), LowerError> {
        let rd = Self::fp_reg(dst)?;
        let rn = Self::fp_reg(src)?;
        if from == to {
            // Same-precision FMOV requires FEAT_FP16 for F16.
            self.emit_fp_one_source_with_feat(rd, rn, 0, from, true)
        } else {
            // Precision conversion FCVT between F16/F32/F64 is baseline ARMv8.0-A.
            let opcode = Self::fp_convert_opcode(to)?;
            self.emit_fp_one_source_with_feat(rd, rn, opcode, from, false)
        }
    }

    pub(super) fn lower_int_to_fp(
        &mut self,
        dst: VReg,
        src: VReg,
        int_width: OpWidth,
        fp_precision: FpPrecision,
        signed: bool,
    ) -> Result<(), LowerError> {
        let rd = Self::fp_reg(dst)?;
        let rn = Self::gpr_arm_or_x86(src)?;
        match int_width {
            OpWidth::W32 | OpWidth::W64 => {
                self.emit_int_to_fp(rd, rn, int_width, fp_precision, signed)
            }
            OpWidth::W8 | OpWidth::W16 => {
                let scratches = Self::scratch_regs(&[rn], 1)?;
                let scratch = scratches[0];
                self.emit_scratch_save(&scratches);
                self.emit_bitfield(
                    scratch,
                    rn,
                    if signed { 0b00 } else { 0b10 },
                    0,
                    int_width.bits() - 1,
                    OpWidth::W32,
                )?;
                self.emit_int_to_fp(rd, scratch, OpWidth::W32, fp_precision, signed)?;
                self.emit_scratch_restore(&scratches);
                Ok(())
            }
            other => Err(LowerError::UnsupportedOp {
                op: format!("AArch64 native IntToFp width {other:?}"),
            }),
        }
    }

    pub(super) fn lower_fp_to_int(
        &mut self,
        dst: VReg,
        src: VReg,
        fp_precision: FpPrecision,
        int_width: OpWidth,
        signed: bool,
        round: FpRoundMode,
    ) -> Result<(), LowerError> {
        let rd = Self::dst_gpr_arm_or_x86(dst)?;
        let rn = Self::fp_reg(src)?;
        let lower_width = match int_width {
            OpWidth::W8 | OpWidth::W16 => OpWidth::W64,
            OpWidth::W32 | OpWidth::W64 => int_width,
            other => {
                return Err(LowerError::UnsupportedOp {
                    op: format!("AArch64 native FpToInt width {other:?}"),
                });
            }
        };

        if round == FpRoundMode::Dynamic {
            self.lower_fp_to_int_dynamic(rd, rn, fp_precision, lower_width, signed)?;
        } else {
            self.emit_fp_to_int(rd, rn, fp_precision, lower_width, signed, round)?;
        }

        match int_width {
            OpWidth::W8 | OpWidth::W16 => {
                self.emit_bitfield(rd, rd, 0b10, 0, int_width.bits() - 1, OpWidth::W32)
            }
            OpWidth::W32 | OpWidth::W64 => Ok(()),
            _ => unreachable!(),
        }
    }

    pub(super) fn lower_fp_to_int_dynamic(
        &mut self,
        rd: u8,
        rn: u8,
        fp_precision: FpPrecision,
        int_width: OpWidth,
        signed: bool,
    ) -> Result<(), LowerError> {
        self.fp_type_for_op(fp_precision, true)?;
        Self::sf(int_width)?;

        let scratches = Self::scratch_regs(&[rd], 1)?;
        let rmode_reg = scratches[0];
        let mut done_branches = Vec::with_capacity(3);

        self.emit_scratch_save(&scratches);
        self.emit_sysreg(rmode_reg, ArmReg::Fpcr, true)?;
        self.emit_bitfield(rmode_reg, rmode_reg, 0b10, 22, 23, OpWidth::W32)?;

        let not_nearest = self.code.position();
        self.emit(0xb500_0000 | (rmode_reg as u32));
        self.emit_fp_to_int(
            rd,
            rn,
            fp_precision,
            int_width,
            signed,
            FpRoundMode::RoundNearest,
        )?;
        let done = self.code.position();
        self.emit(0x1400_0000);
        done_branches.push(done);
        self.patch_compare_branch_to_current(not_nearest, rmode_reg, true)?;

        self.emit_addsub_imm(rmode_reg, rmode_reg, 1, true, false, OpWidth::W32)?;
        let not_up = self.code.position();
        self.emit(0xb500_0000 | (rmode_reg as u32));
        self.emit_fp_to_int(
            rd,
            rn,
            fp_precision,
            int_width,
            signed,
            FpRoundMode::RoundUp,
        )?;
        let done = self.code.position();
        self.emit(0x1400_0000);
        done_branches.push(done);
        self.patch_compare_branch_to_current(not_up, rmode_reg, true)?;

        self.emit_addsub_imm(rmode_reg, rmode_reg, 1, true, false, OpWidth::W32)?;
        let not_down = self.code.position();
        self.emit(0xb500_0000 | (rmode_reg as u32));
        self.emit_fp_to_int(
            rd,
            rn,
            fp_precision,
            int_width,
            signed,
            FpRoundMode::RoundDown,
        )?;
        let done = self.code.position();
        self.emit(0x1400_0000);
        done_branches.push(done);
        self.patch_compare_branch_to_current(not_down, rmode_reg, true)?;

        self.emit_fp_to_int(
            rd,
            rn,
            fp_precision,
            int_width,
            signed,
            FpRoundMode::RoundTowardZero,
        )?;
        for done in done_branches {
            self.patch_branch_to_current(done)?;
        }
        self.emit_scratch_restore(&scratches);
        Ok(())
    }

    pub(super) fn lower_fp_fma(
        &mut self,
        dst: VReg,
        src1: VReg,
        src2: VReg,
        src3: VReg,
        precision: FpPrecision,
    ) -> Result<(), LowerError> {
        let rd = Self::fp_reg(dst)?;
        let rn = Self::fp_reg(src1)?;
        let rm = Self::fp_reg(src2)?;
        let ra = Self::fp_reg(src3)?;
        self.emit_fp_three_source(rd, rn, rm, ra, 0, 0, precision)
    }

    pub(super) fn scratch_fp_reg(avoid: &[u8]) -> Result<u8, LowerError> {
        for reg in (0_u8..=31).rev() {
            if !avoid.contains(&reg) {
                return Ok(reg);
            }
        }

        Err(LowerError::UnsupportedOp {
            op: "AArch64 native lowering needs a SIMD scratch register".to_string(),
        })
    }

    pub(super) fn scratch_fp_reg_pair(avoid: &[u8]) -> Result<(u8, u8), LowerError> {
        for first in (0_u8..31).rev() {
            let second = first + 1;
            if !avoid.contains(&first) && !avoid.contains(&second) {
                return Ok((first, second));
            }
        }

        Err(LowerError::UnsupportedOp {
            op: "AArch64 native lowering needs a consecutive SIMD scratch pair".to_string(),
        })
    }
}
