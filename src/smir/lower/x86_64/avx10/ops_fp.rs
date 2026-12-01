//! BF16, FP16, VMINMAX, and AVX10.2 media-acceleration lowering.

use crate::smir::ir::types::*;
use crate::smir::lower::{CodeBuffer, LowerError};

use super::{Avx10LowerResult, Avx10Lowerer, EvexEncoder};

impl Avx10Lowerer {
    pub(super) fn lower_vdpbf16ps(
        &self,
        code: &mut CodeBuffer,
        dst: &VReg,
        acc: &VReg,
        src1: &VReg,
        src2: &VReg,
        mask: Option<&VReg>,
        width: VecWidth,
        zeroing: bool,
    ) -> Avx10LowerResult<()> {
        if dst != acc {
            return Err(LowerError::UnsupportedOperation(
                "VDPBF16PS requires acc aliased with dst".to_string(),
            ));
        }
        if width == VecWidth::V64 || (zeroing && mask.is_none()) {
            return Err(LowerError::UnsupportedOperation(
                "VDPBF16PS requires 128/256/512-bit width and zeroing requires a nonzero opmask"
                    .to_string(),
            ));
        }
        let dst_reg = self.vreg_to_zmm(dst)?;
        let src1_reg = self.vreg_to_zmm(src1)?;
        let src2_reg = self.vreg_to_zmm(src2)?;
        let mask_reg = mask.map_or(Ok(0), |mask| self.vreg_to_k(mask))?;
        if dst_reg > 31
            || src1_reg > 31
            || src2_reg > 31
            || (mask.is_some() && !(1..=7).contains(&mask_reg))
        {
            return Err(LowerError::InvalidRegister(
                "VDPBF16PS vector register must be 0..31 and explicit opmask must be K1..K7"
                    .to_string(),
            ));
        }

        let mut enc = EvexEncoder::new(code);
        enc.emit_evex(
            2,     // map 0F38
            2,     // pp = F3
            false, // W = 0
            width, dst_reg, src1_reg, src2_reg, mask_reg, zeroing,
        );
        enc.emit_opcode(0x52);
        enc.emit_modrm_rr(dst_reg, src2_reg);

        Ok(())
    }

    pub(super) fn lower_vcvtfp32tobf16(
        &self,
        code: &mut CodeBuffer,
        dst: &VReg,
        src1: &VReg,
        src2: Option<&VReg>,
        mask: Option<&VReg>,
        width: VecWidth,
        zeroing: bool,
    ) -> Avx10LowerResult<()> {
        if width == VecWidth::V64 || (zeroing && mask.is_none()) {
            return Err(LowerError::UnsupportedOperation(
                "VCVTNEPS2BF16/VCVTNE2PS2BF16 requires 128/256/512-bit input width and zeroing requires a nonzero opmask"
                    .to_string(),
            ));
        }
        let dst_reg = self.vreg_to_zmm(dst)?;
        let src1_reg = self.vreg_to_zmm(src1)?;
        let mask_reg = mask.map_or(Ok(0), |mask| self.vreg_to_k(mask))?;

        let (pp, vvvv_reg, src2_reg) = if let Some(s2) = src2 {
            // VCVTNE2PS2BF16
            (3, src1_reg, self.vreg_to_zmm(s2)?) // F2
        } else {
            // VCVTNEPS2BF16 has reserved EVEX.vvvv = 0 after decoding.
            (2, 0, src1_reg) // F3
        };
        if dst_reg > 31
            || src1_reg > 31
            || src2_reg > 31
            || (mask.is_some() && !(1..=7).contains(&mask_reg))
        {
            return Err(LowerError::InvalidRegister(
                "VCVTNEPS2BF16/VCVTNE2PS2BF16 vector register must be 0..31 and explicit opmask must be K1..K7"
                    .to_string(),
            ));
        }

        let mut enc = EvexEncoder::new(code);
        enc.emit_evex(
            2, // map 0F38
            pp, false, // W = 0
            width, dst_reg, vvvv_reg, src2_reg, mask_reg, zeroing,
        );
        enc.emit_opcode(0x72);
        enc.emit_modrm_rr(dst_reg, src2_reg);

        Ok(())
    }

    pub(super) fn lower_vcvtbf16tofp32(
        &self,
        code: &mut CodeBuffer,
        dst: &VReg,
        src: &VReg,
        width: VecWidth,
    ) -> Avx10LowerResult<()> {
        if width == VecWidth::V64 {
            return Err(LowerError::UnsupportedOperation(
                "VCvtBF16ToFP32 requires 128/256/512-bit destination width".to_string(),
            ));
        }
        let dst_reg = self.vreg_to_zmm(dst)?;
        let src_reg = self.vreg_to_zmm(src)?;
        if dst_reg > 31 || src_reg > 31 {
            return Err(LowerError::InvalidRegister(
                "VCvtBF16ToFP32 vector register must be 0..31".to_string(),
            ));
        }

        // BF16 -> FP32 is exact zero-extension from u16 to u32 followed by << 16:
        //   VPMOVZXWD dst, src   (EVEX.128/256/512.66.0F38.WIG 33 /r, vvvv=0)
        //   VPSLLD    dst, dst, 16 (EVEX.128/256/512.66.0F.W0 72 /6 ib, vvvv=dst, rm=dst)
        let mut enc = EvexEncoder::new(code);
        enc.emit_evex(2, 1, false, width, dst_reg, 0, src_reg, 0, false);
        enc.emit_opcode(0x33);
        enc.emit_modrm_rr(dst_reg, src_reg);

        enc.emit_evex(1, 1, false, width, 6, dst_reg, dst_reg, 0, false);
        enc.emit_opcode(0x72);
        enc.emit_modrm_rr(6, dst_reg);
        enc.emit_imm8(16);

        Ok(())
    }

    // ========================================================================
    // FP16 Instructions
    // ========================================================================

    pub(super) fn lower_vfp16_arith(
        &self,
        code: &mut CodeBuffer,
        dst: &VReg,
        src1: &VReg,
        src2: &VReg,
        mask: Option<&VReg>,
        op: Avx10FP16Op,
        round: FpRoundMode,
        width: VecWidth,
        zeroing: bool,
    ) -> Avx10LowerResult<()> {
        if width == VecWidth::V64 || (zeroing && mask.is_none()) {
            return Err(LowerError::UnsupportedOperation(
                "packed FP16 arithmetic requires 128/256/512-bit width and zeroing requires a nonzero opmask"
                    .to_string(),
            ));
        }
        let (b_bit, ll_override) = match round {
            FpRoundMode::Dynamic => (false, None),
            FpRoundMode::RoundNearest
            | FpRoundMode::RoundDown
            | FpRoundMode::RoundUp
            | FpRoundMode::RoundTowardZero => {
                if width != VecWidth::V512 {
                    return Err(LowerError::UnsupportedOperation(
                        "packed FP16 embedded rounding / SAE requires 512-bit width".to_string(),
                    ));
                }
                if matches!(op, Avx10FP16Op::Min | Avx10FP16Op::Max) {
                    if round != FpRoundMode::RoundNearest {
                        return Err(LowerError::UnsupportedOperation(
                            "VMINPH/VMAXPH {sae} only supports canonical SAE (L'L=0)".to_string(),
                        ));
                    }
                    (true, Some(0))
                } else {
                    let rc = match round {
                        FpRoundMode::RoundNearest => 0,
                        FpRoundMode::RoundDown => 1,
                        FpRoundMode::RoundUp => 2,
                        FpRoundMode::RoundTowardZero => 3,
                        _ => unreachable!(),
                    };
                    (true, Some(rc))
                }
            }
            FpRoundMode::RoundNearestTiesAway => {
                return Err(LowerError::UnsupportedOperation(
                    "FP16 does not support ties-away rounding".to_string(),
                ));
            }
        };
        let dst_reg = self.vreg_to_zmm(dst)?;
        let src1_reg = self.vreg_to_zmm(src1)?;
        let src2_reg = self.vreg_to_zmm(src2)?;
        let mask_reg = mask.map_or(Ok(0), |mask| self.vreg_to_k(mask))?;
        if dst_reg > 31
            || src1_reg > 31
            || src2_reg > 31
            || (mask.is_some() && !(1..=7).contains(&mask_reg))
        {
            return Err(LowerError::InvalidRegister(
                "packed FP16 vector register must be 0..31 and explicit opmask must be K1..K7"
                    .to_string(),
            ));
        }

        if op == Avx10FP16Op::Sqrt {
            if src1 != src2 {
                return Err(LowerError::UnsupportedOperation(
                    "VSQRTPH is unary and requires src1 == src2".to_string(),
                ));
            }
            // VSQRTPH dst{k}{z}, src2 [{er}]: EVEX.NP.MAP5.W0 51 /r (vvvv=0, rm=src2)
            let mut enc = EvexEncoder::new(code);
            enc.emit_evex_with_b(
                5,
                0,
                false,
                width,
                dst_reg,
                0,
                src2_reg,
                mask_reg,
                zeroing,
                b_bit,
                ll_override,
            );
            enc.emit_opcode(0x51);
            enc.emit_modrm_rr(dst_reg, src2_reg);
            return Ok(());
        }

        let opcode = match op {
            Avx10FP16Op::Add => 0x58,
            Avx10FP16Op::Mul => 0x59,
            Avx10FP16Op::Sub => 0x5C,
            Avx10FP16Op::Min => 0x5D,
            Avx10FP16Op::Div => 0x5E,
            Avx10FP16Op::Max => 0x5F,
            _ => {
                return Err(LowerError::UnsupportedOperation(
                    "FP16: unsupported op".to_string(),
                ));
            }
        };

        let mut enc = EvexEncoder::new(code);
        enc.emit_evex_with_b(
            5,     // MAP5
            0,     // pp = none
            false, // W = 0
            width,
            dst_reg,
            src1_reg,
            src2_reg,
            mask_reg,
            zeroing,
            b_bit,
            ll_override,
        );
        enc.emit_opcode(opcode);
        enc.emit_modrm_rr(dst_reg, src2_reg);

        Ok(())
    }

    // ========================================================================
    // AVX10.2 VMINMAX
    // ========================================================================

    #[allow(clippy::too_many_arguments)]
    pub(super) fn lower_vminmax(
        &self,
        code: &mut CodeBuffer,
        dst: &VReg,
        src1: &VReg,
        src2: &VReg,
        mask: Option<&VReg>,
        elem: VecElementType,
        width: VecWidth,
        imm: u8,
        zeroing: bool,
        scalar: bool,
        suppress_exceptions: bool,
    ) -> Avx10LowerResult<()> {
        if width == VecWidth::V64
            || (scalar && width != VecWidth::V128)
            || (!scalar && suppress_exceptions && width != VecWidth::V512)
            || (zeroing && mask.is_none())
        {
            return Err(LowerError::UnsupportedOperation(
                "VMINMAX requires valid 128/256/512-bit width, scalar on V128, packed {sae} on V512, and nonzero opmask for zeroing"
                    .to_string(),
            ));
        }
        let dst_reg = self.vreg_to_zmm(dst)?;
        let src1_reg = self.vreg_to_zmm(src1)?;
        let src2_reg = self.vreg_to_zmm(src2)?;
        let mask_reg = mask.map_or(Ok(0), |mask| self.vreg_to_k(mask))?;
        if dst_reg > 31
            || src1_reg > 31
            || src2_reg > 31
            || (mask.is_some() && !(1..=7).contains(&mask_reg))
        {
            return Err(LowerError::InvalidRegister(
                "VMINMAX vector register must be 0..31 and explicit opmask must be K1..K7"
                    .to_string(),
            ));
        }

        let (pp, w) = match elem {
            VecElementType::F16 => (0, false), // VMINMAXPH/SH: EVEX.NP.0F3A.W0 52/53 /r /ib
            VecElementType::F32 => (1, false), // VMINMAXPS/SS: EVEX.66.0F3A.W0 52/53 /r /ib
            VecElementType::F64 => (1, true),  // VMINMAXPD/SD: EVEX.66.0F3A.W1 52/53 /r /ib
            _ => {
                return Err(LowerError::UnsupportedOperation(
                    "VMINMAX: invalid element type".to_string(),
                ));
            }
        };

        let ll_override = suppress_exceptions.then_some(0);
        let mut enc = EvexEncoder::new(code);
        enc.emit_evex_with_b(
            3, // map 0F3A
            pp,
            w,
            width,
            dst_reg,
            src1_reg,
            src2_reg,
            mask_reg,
            zeroing,
            suppress_exceptions,
            ll_override,
        );
        enc.emit_opcode(if scalar { 0x53 } else { 0x52 });
        enc.emit_modrm_rr(dst_reg, src2_reg);
        enc.emit_imm8(imm);

        Ok(())
    }

    // ========================================================================
    // AVX10.2 Media Acceleration
    // ========================================================================

    #[allow(clippy::too_many_arguments)]
    pub(super) fn lower_vdotproduct_ext(
        &self,
        code: &mut CodeBuffer,
        dst: &VReg,
        acc: &VReg,
        src1: &VReg,
        src2: &VReg,
        mask: Option<&VReg>,
        src_elem: VecElementType,
        acc_elem: VecElementType,
        width: VecWidth,
        src1_signed: bool,
        src2_signed: bool,
        saturate: bool,
        zeroing: bool,
    ) -> Avx10LowerResult<()> {
        if dst != acc
            || acc_elem != VecElementType::I32
            || width == VecWidth::V64
            || (zeroing && mask.is_none())
        {
            return Err(LowerError::UnsupportedOperation(
                "extended VNNI requires 128/256/512-bit width, an I32 accumulator aliased with dst, and nonzero opmask for zeroing"
                    .to_string(),
            ));
        }
        let dst_reg = self.vreg_to_zmm(dst)?;
        let src1_reg = self.vreg_to_zmm(src1)?;
        let src2_reg = self.vreg_to_zmm(src2)?;
        let mask_reg = mask.map_or(Ok(0), |mask| self.vreg_to_k(mask))?;
        if dst_reg > 31
            || src1_reg > 31
            || src2_reg > 31
            || (mask.is_some() && !(1..=7).contains(&mask_reg))
        {
            return Err(LowerError::InvalidRegister(
                "extended VNNI vector register must be 0..31 and explicit opmask must be K1..K7"
                    .to_string(),
            ));
        }

        // Determine pp and W based on signedness (Intel AVX10.2 / AVX-VNNI-INT8 / INT16):
        //   VPDPBSSD(S): EVEX.F2.0F38.W0 50/51
        //   VPDPBSUD(S): EVEX.F3.0F38.W0 50/51
        //   VPDPBUSD(S): EVEX.66.0F38.W0 50/51
        //   VPDPBUUD(S): EVEX.NP.0F38.W0 50/51
        //   VPDPWSUD(S): EVEX.F3.0F38.W0 D2/D3
        //   VPDPWUSD(S): EVEX.66.0F38.W0 D2/D3
        //   VPDPWUUD(S): EVEX.NP.0F38.W0 D2/D3
        let (pp, w) = match (src_elem, src1_signed, src2_signed) {
            // Byte variants (all W0)
            (VecElementType::I8, true, true) => (3, false), // VPDPBSSD(S) F2.W0
            (VecElementType::I8, true, false) => (2, false), // VPDPBSUD(S) F3.W0
            (VecElementType::I8, false, true) => (1, false), // VPDPBUSD(S) 66.W0
            (VecElementType::I8, false, false) => (0, false), // VPDPBUUD(S) NP.W0
            // Word variants (all W0)
            (VecElementType::I16, true, false) => (2, false), // VPDPWSUD(S) F3.W0
            (VecElementType::I16, false, true) => (1, false), // VPDPWUSD(S) 66.W0
            (VecElementType::I16, false, false) => (0, false), // VPDPWUUD(S) NP.W0
            _ => {
                return Err(LowerError::UnsupportedOperation(
                    "Media accel: invalid types".to_string(),
                ));
            }
        };

        let opcode = match src_elem {
            VecElementType::I8 => {
                if saturate {
                    0x51
                } else {
                    0x50
                }
            }
            VecElementType::I16 => {
                if saturate {
                    0xD3
                } else {
                    0xD2
                }
            }
            _ => {
                return Err(LowerError::UnsupportedOperation(
                    "Media accel: invalid element".to_string(),
                ));
            }
        };

        let mut enc = EvexEncoder::new(code);
        enc.emit_evex(
            2, // map 0F38
            pp, w, width, dst_reg, src1_reg, src2_reg, mask_reg, zeroing,
        );
        enc.emit_opcode(opcode);
        enc.emit_modrm_rr(dst_reg, src2_reg);

        Ok(())
    }
}
