use super::super::*;

impl Aarch64Lowerer {
    /// Bytes accessed for a scalar memory width (the helper ABI `size` arg).
    pub(in crate::lower::aarch64) fn mem_width_bytes(width: MemWidth) -> Result<u32, LowerError> {
        match width {
            MemWidth::B1 => Ok(1),
            MemWidth::B2 => Ok(2),
            MemWidth::B4 => Ok(4),
            MemWidth::B8 => Ok(8),
            other => Err(LowerError::UnsupportedOp {
                op: format!("AArch64 mem-helper width {other:?}"),
            }),
        }
    }

    /// Vector access size in bytes for the helper ABI.
    pub(in crate::lower::aarch64) fn vec_width_bytes(width: VecWidth) -> Result<u32, LowerError> {
        match width {
            VecWidth::V64 => Ok(8),
            VecWidth::V128 => Ok(16),
            other => Err(LowerError::UnsupportedOp {
                op: format!("AArch64 vector mem-helper width {other:?}"),
            }),
        }
    }

    pub(in crate::lower::aarch64) fn sf(width: OpWidth) -> Result<u32, LowerError> {
        match width {
            OpWidth::W32 => Ok(0),
            OpWidth::W64 => Ok(1),
            other => Err(LowerError::UnsupportedOp {
                op: format!("AArch64 native scalar width {other:?}"),
            }),
        }
    }

    pub(in crate::lower::aarch64) fn gpr(vreg: VReg) -> Result<u8, LowerError> {
        match vreg {
            VReg::Arch(ArchReg::Arm(ArmReg::X(n))) if n < 31 => Ok(n),
            VReg::Imm(0) => Ok(31),
            other => Err(LowerError::InvalidRegister(format!(
                "AArch64 native lowerer expected X register, got {other:?}"
            ))),
        }
    }

    pub(in crate::lower::aarch64) fn dst_gpr(vreg: VReg) -> Result<u8, LowerError> {
        match vreg {
            VReg::Arch(ArchReg::Arm(ArmReg::X(n))) if n < 31 => Ok(n),
            other => Err(LowerError::InvalidRegister(format!(
                "AArch64 native lowerer expected writable X register, got {other:?}"
            ))),
        }
    }

    pub(in crate::lower::aarch64) fn fp_type(precision: FpPrecision) -> Result<u32, LowerError> {
        match precision {
            FpPrecision::F32 => Ok(0b00),
            FpPrecision::F64 => Ok(0b01),
            FpPrecision::F16 => Ok(0b11),
            other => Err(LowerError::UnsupportedOp {
                op: format!("AArch64 native FP precision {other:?}"),
            }),
        }
    }

    pub(in crate::lower::aarch64) fn fp_type_for_op(
        &self,
        precision: FpPrecision,
        require_feat_fp16: bool,
    ) -> Result<u32, LowerError> {
        if precision == FpPrecision::F16 && require_feat_fp16 && !self.fp16_available {
            return Err(LowerError::UnsupportedOp {
                op: "AArch64 native scalar FP16 operation without host FEAT_FP16".into(),
            });
        }
        Self::fp_type(precision)
    }

    pub(in crate::lower::aarch64) fn base_gpr(vreg: VReg) -> Result<u8, LowerError> {
        match vreg {
            VReg::Arch(ArchReg::Arm(ArmReg::X(n))) if n < 31 => Ok(n),
            VReg::Arch(ArchReg::Arm(ArmReg::Sp)) => Ok(31),
            VReg::Arch(ArchReg::X86(reg)) => reg.gpr_index().filter(|&n| n < 31).ok_or_else(|| {
                LowerError::InvalidRegister(format!(
                    "AArch64 native lowerer expected memory base register, got X86({reg:?})"
                ))
            }),
            other => Err(LowerError::InvalidRegister(format!(
                "AArch64 native lowerer expected memory base register, got {other:?}"
            ))),
        }
    }

    pub(in crate::lower::aarch64) fn lea_base_gpr(vreg: VReg) -> Result<u8, LowerError> {
        match vreg {
            VReg::Arch(ArchReg::Arm(ArmReg::Sp)) => Ok(31),
            other => Self::gpr_arm_or_x86(other),
        }
    }

    pub(in crate::lower::aarch64) fn dst_or_zero_for_flags(
        vreg: VReg,
        set_flags: bool,
    ) -> Result<u8, LowerError> {
        match vreg {
            VReg::Arch(ArchReg::Arm(ArmReg::X(n))) if n < 31 => Ok(n),
            VReg::Virtual(_) if set_flags => Ok(31),
            other => Err(LowerError::InvalidRegister(format!(
                "AArch64 native lowerer expected writable X register, got {other:?}"
            ))),
        }
    }

    pub(in crate::lower::aarch64) fn fp_convert_opcode(to: FpPrecision) -> Result<u32, LowerError> {
        match to {
            FpPrecision::F32 => Ok(0b00100),
            FpPrecision::F64 => Ok(0b00101),
            FpPrecision::F16 => Ok(0b00111),
            other => Err(LowerError::UnsupportedOp {
                op: format!("AArch64 native FP conversion destination {other:?}"),
            }),
        }
    }

    pub(in crate::lower::aarch64) fn fp_to_int_rmode(
        round: FpRoundMode,
    ) -> Result<u32, LowerError> {
        match round {
            FpRoundMode::RoundNearest => Ok(0b00),
            FpRoundMode::RoundUp => Ok(0b01),
            FpRoundMode::RoundDown => Ok(0b10),
            FpRoundMode::RoundTowardZero => Ok(0b11),
            FpRoundMode::RoundNearestTiesAway => Err(LowerError::UnsupportedOp {
                op: "AArch64 native FpToInt ties-away rmode".to_string(),
            }),
            FpRoundMode::Dynamic => Err(LowerError::UnsupportedOp {
                op: "AArch64 native FpToInt dynamic rounding".to_string(),
            }),
        }
    }

    /// Emit `dst = extend(src) << amount` for an add/sub *extended-register*
    /// zero base. In the extended-register and immediate add/sub encodings
    /// `Rn = 31` denotes SP/WSP (not XZR/WZR), so a zero base must never be
    /// routed through them: doing so computes `SP ± extend(src)` and leaks the
    /// host stack pointer into guest-visible state (#58). Realize the
    /// extend+shift directly with UBFIZ / SBFIZ / LSL, none of which reference
    /// SP. `option` is the 3-bit add/sub extend field (bit2 = signed, bits[1:0]
    /// = source size: 00=B, 01=H, 10=W, 11=X); `amount` is the 0..4 shift.
    pub(in crate::lower::aarch64) fn emit_zero_base_extended(
        &mut self,
        dst: u8,
        src: u8,
        option: u32,
        amount: u32,
        width: OpWidth,
    ) -> Result<(), LowerError> {
        let regbits = width.bits();
        let signed = (option & 0b100) != 0;
        let ext_bits: u32 = match option & 0b011 {
            0b00 => 8,
            0b01 => 16,
            0b10 => 32,
            _ => 64,
        };
        let emit_width = if width == OpWidth::W64 {
            OpWidth::W64
        } else {
            OpWidth::W32
        };
        if ext_bits >= regbits {
            // No narrowing extension applies (UXTX/SXTX, or *XTW at W32): the
            // value is simply `src << amount`.
            if amount == 0 {
                return self.emit_mov_reg(dst, src, emit_width);
            }
            return self.lower_shift_imm(dst, src, i64::from(amount), ShiftOp::Lsl, emit_width);
        }
        // UBFIZ/SBFIZ dst, src, #amount, #ext_bits == (extend low ext_bits bits
        // of src) << amount, with the rest of the register zeroed.
        let immr = (regbits - amount) & (regbits - 1);
        let imms = ext_bits - 1;
        self.emit_bitfield(
            dst,
            src,
            if signed { 0b00 } else { 0b10 },
            immr,
            imms,
            emit_width,
        )
    }

    pub(in crate::lower::aarch64) fn emit_zero_base_extended_flags(
        &mut self,
        src: u8,
        option: u32,
        amount: u32,
        subtract: bool,
        width: OpWidth,
    ) -> Result<(), LowerError> {
        let scratch = Self::scratch_regs(&[src], 1)?[0];
        self.emit_scratch_save(&[scratch]);

        let mut result = self.emit_zero_base_extended(scratch, src, option, amount, width);
        if result.is_ok() {
            result = self.emit_addsub_reg(31, 31, scratch, subtract, true, width);
        }

        self.emit_scratch_restore(&[scratch]);
        result
    }

    pub(in crate::lower::aarch64) fn emit_dp2(
        &mut self,
        dst: u8,
        rn: u8,
        rm: u8,
        opcode2: u32,
        width: OpWidth,
    ) -> Result<(), LowerError> {
        let sf = Self::sf(width)?;
        self.emit(
            (sf << 31)
                | (0b0011010110 << 21)
                | ((rm as u32) << 16)
                | (opcode2 << 10)
                | ((rn as u32) << 5)
                | (dst as u32),
        );
        Ok(())
    }

    pub(in crate::lower::aarch64) fn emit_dp3(
        &mut self,
        dst: u8,
        rn: u8,
        rm: u8,
        ra: u8,
        op31: u32,
        o0: u32,
        width: OpWidth,
    ) -> Result<(), LowerError> {
        let sf = Self::sf(width)?;
        self.emit(
            (sf << 31)
                | (0b11011 << 24)
                | (op31 << 21)
                | ((rm as u32) << 16)
                | (o0 << 15)
                | ((ra as u32) << 10)
                | ((rn as u32) << 5)
                | (dst as u32),
        );
        Ok(())
    }

    pub(in crate::lower::aarch64) fn emit_dp1(
        &mut self,
        dst: u8,
        rn: u8,
        opcode: u32,
        width: OpWidth,
    ) -> Result<(), LowerError> {
        let sf = Self::sf(width)?;
        self.emit(
            (sf << 31) | (0b1011010110 << 21) | (opcode << 10) | ((rn as u32) << 5) | (dst as u32),
        );
        Ok(())
    }

    pub(in crate::lower::aarch64) fn emit_prfm_literal(&mut self, prfop: u8, imm19: i32) {
        self.emit(
            (0b11 << 30)
                | (0b011 << 27)
                | (((imm19 as u32) & 0x7ffff) << 5)
                | u32::from(prfop & 0x1f),
        );
    }
}
