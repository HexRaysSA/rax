//! Integer, permute, crypto, shift, rotate, and ternary AVX10 lowering.

use crate::smir::ir::types::*;
use crate::smir::lower::{CodeBuffer, LowerError};

use super::{Avx10LowerResult, Avx10Lowerer, EvexEncoder};

impl Avx10Lowerer {
    // ========================================================================
    // VNNI Instructions
    // ========================================================================

    pub(super) fn lower_vdotproduct(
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
        src1_unsigned: bool,
        saturate: bool,
        zeroing: bool,
    ) -> Avx10LowerResult<()> {
        if acc_elem != VecElementType::I32 || dst != acc {
            return Err(LowerError::UnsupportedOperation(format!(
                "VNNI requires an I32 accumulator aliased with dst, got acc={acc_elem:?} dst={dst:?} accumulator={acc:?}"
            )));
        }
        if width == VecWidth::V64 || (zeroing && mask.is_none()) {
            return Err(LowerError::UnsupportedOperation(
                "VNNI requires 128/256/512-bit width and zeroing requires a nonzero opmask"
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
                "VNNI vector register must be 0..31 and explicit opmask must be K1..K7".to_string(),
            ));
        }

        let opcode = match (src_elem, src1_unsigned, saturate) {
            (VecElementType::I8, true, false) => 0x50,   // VPDPBUSD
            (VecElementType::I8, true, true) => 0x51,    // VPDPBUSDS
            (VecElementType::I16, false, false) => 0x52, // VPDPWSSD
            (VecElementType::I16, false, true) => 0x53,  // VPDPWSSDS
            _ => {
                return Err(LowerError::UnsupportedOperation(
                    "VNNI: invalid element type or signedness".to_string(),
                ));
            }
        };

        let mut enc = EvexEncoder::new(code);
        enc.emit_evex(
            2,     // map 0F38
            1,     // pp = 66
            false, // W = 0
            width, dst_reg, src1_reg, src2_reg, mask_reg, zeroing,
        );
        enc.emit_opcode(opcode);
        enc.emit_modrm_rr(dst_reg, src2_reg);

        Ok(())
    }

    // ========================================================================
    // IFMA Instructions
    // ========================================================================

    pub(super) fn lower_vpmadd52(
        &self,
        code: &mut CodeBuffer,
        dst: &VReg,
        acc: &VReg,
        src1: &VReg,
        src2: &VReg,
        mask: Option<&VReg>,
        width: VecWidth,
        high: bool,
        zeroing: bool,
    ) -> Avx10LowerResult<()> {
        if dst != acc {
            return Err(LowerError::UnsupportedOperation(
                "VPMADD52 requires acc aliased with dst".to_string(),
            ));
        }
        if width == VecWidth::V64 || (zeroing && mask.is_none()) {
            return Err(LowerError::UnsupportedOperation(
                "VPMADD52 requires 128/256/512-bit width and zeroing requires a nonzero opmask"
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
                "VPMADD52 vector register must be 0..31 and explicit opmask must be K1..K7"
                    .to_string(),
            ));
        }

        let opcode = if high { 0xB5 } else { 0xB4 };

        let mut enc = EvexEncoder::new(code);
        enc.emit_evex(
            2,    // map 0F38
            1,    // pp = 66
            true, // W = 1
            width, dst_reg, src1_reg, src2_reg, mask_reg, zeroing,
        );
        enc.emit_opcode(opcode);
        enc.emit_modrm_rr(dst_reg, src2_reg);

        Ok(())
    }

    // ========================================================================
    // VPOPCNT Instructions
    // ========================================================================

    pub(super) fn lower_vpopcnt(
        &self,
        code: &mut CodeBuffer,
        dst: &VReg,
        src: &VReg,
        mask: Option<&VReg>,
        elem: VecElementType,
        width: VecWidth,
        zeroing: bool,
    ) -> Avx10LowerResult<()> {
        let dst_reg = self.vreg_to_zmm(dst)?;
        let src_reg = self.vreg_to_zmm(src)?;
        let mask_reg = mask.map_or(Ok(0), |mask| self.vreg_to_k(mask))?;

        let (opcode, w) = match elem {
            VecElementType::I8 => (0x54, false),
            VecElementType::I16 => (0x54, true),
            VecElementType::I32 => (0x55, false),
            VecElementType::I64 => (0x55, true),
            _ => {
                return Err(LowerError::UnsupportedOperation(
                    "VPOPCNT: invalid element type".to_string(),
                ));
            }
        };

        let mut enc = EvexEncoder::new(code);
        enc.emit_evex(
            2, // map 0F38
            1, // pp = 66
            w, width, dst_reg, 0, // no vvvv source
            src_reg, mask_reg, zeroing,
        );
        enc.emit_opcode(opcode);
        enc.emit_modrm_rr(dst_reg, src_reg);

        Ok(())
    }

    pub(super) fn lower_vpconflict(
        &self,
        code: &mut CodeBuffer,
        dst: &VReg,
        src: &VReg,
        mask: Option<&VReg>,
        elem: VecElementType,
        width: VecWidth,
        zeroing: bool,
    ) -> Avx10LowerResult<()> {
        if width == VecWidth::V64 || (zeroing && mask.is_none()) {
            return Err(LowerError::UnsupportedOperation(
                "VPCONFLICT requires 128/256/512-bit width and zeroing requires a nonzero opmask"
                    .to_string(),
            ));
        }
        let dst_reg = self.vreg_to_zmm(dst)?;
        let src_reg = self.vreg_to_zmm(src)?;
        let mask_reg = mask.map_or(Ok(0), |mask| self.vreg_to_k(mask))?;
        if dst_reg > 31 || src_reg > 31 || (mask.is_some() && !(1..=7).contains(&mask_reg)) {
            return Err(LowerError::InvalidRegister(
                "VPCONFLICT vector register must be 0..31 and explicit opmask must be K1..K7"
                    .to_string(),
            ));
        }
        let w = match elem {
            VecElementType::I32 => false,
            VecElementType::I64 => true,
            _ => {
                return Err(LowerError::UnsupportedOperation(
                    "VPCONFLICT requires I32 or I64 elements".to_string(),
                ));
            }
        };

        let mut enc = EvexEncoder::new(code);
        enc.emit_evex(
            2, // map 0F38
            1, // pp = 66
            w, width, dst_reg, 0, src_reg, mask_reg, zeroing,
        );
        enc.emit_opcode(0xC4);
        enc.emit_modrm_rr(dst_reg, src_reg);
        Ok(())
    }

    pub(super) fn lower_vplzcnt(
        &self,
        code: &mut CodeBuffer,
        dst: &VReg,
        src: &VReg,
        mask: Option<&VReg>,
        elem: VecElementType,
        width: VecWidth,
        zeroing: bool,
    ) -> Avx10LowerResult<()> {
        if width == VecWidth::V64 || (zeroing && mask.is_none()) {
            return Err(LowerError::UnsupportedOperation(
                "VPLZCNT requires 128/256/512-bit width and zeroing requires a nonzero opmask"
                    .to_string(),
            ));
        }
        let dst_reg = self.vreg_to_zmm(dst)?;
        let src_reg = self.vreg_to_zmm(src)?;
        let mask_reg = mask.map_or(Ok(0), |mask| self.vreg_to_k(mask))?;
        if dst_reg > 31 || src_reg > 31 || (mask.is_some() && !(1..=7).contains(&mask_reg)) {
            return Err(LowerError::InvalidRegister(
                "VPLZCNT vector register must be 0..31 and explicit opmask must be K1..K7"
                    .to_string(),
            ));
        }
        let w = match elem {
            VecElementType::I32 => false,
            VecElementType::I64 => true,
            _ => {
                return Err(LowerError::UnsupportedOperation(
                    "VPLZCNT requires I32 or I64 elements".to_string(),
                ));
            }
        };

        let mut enc = EvexEncoder::new(code);
        enc.emit_evex(
            2, // map 0F38
            1, // pp = 66
            w, width, dst_reg, 0, src_reg, mask_reg, zeroing,
        );
        enc.emit_opcode(0x44);
        enc.emit_modrm_rr(dst_reg, src_reg);
        Ok(())
    }

    // ========================================================================
    // VBMI Instructions
    // ========================================================================

    pub(super) fn lower_vpermute(
        &self,
        code: &mut CodeBuffer,
        dst: &VReg,
        src1: &VReg,
        src2: &Option<VReg>,
        indices: &VReg,
        elem: VecElementType,
        width: VecWidth,
        overwrite_table: bool,
    ) -> Avx10LowerResult<()> {
        if width == VecWidth::V64 {
            return Err(LowerError::UnsupportedOperation(
                "VPermute requires 128/256/512-bit vector width".to_string(),
            ));
        }
        let dst_reg = self.vreg_to_zmm(dst)?;
        let src1_reg = self.vreg_to_zmm(src1)?;
        let indices_reg = self.vreg_to_zmm(indices)?;
        if dst_reg > 31 || src1_reg > 31 || indices_reg > 31 {
            return Err(LowerError::InvalidRegister(
                "VPermute registers must be in 0..31".to_string(),
            ));
        }

        let (opcode, w, vvvv_reg, rm_reg) = if let Some(s2) = src2 {
            let src2_reg = self.vreg_to_zmm(s2)?;
            if src2_reg > 31 {
                return Err(LowerError::InvalidRegister(
                    "VPermute src2 register must be in 0..31".to_string(),
                ));
            }
            let (opcode, w) = match (elem, overwrite_table) {
                (VecElementType::I8, false) => (0x75, false), // VPERMI2B
                (VecElementType::I8, true) => (0x7D, false),  // VPERMT2B
                (VecElementType::I16, false) => (0x75, true), // VPERMI2W
                (VecElementType::I16, true) => (0x7D, true),  // VPERMT2W
                (VecElementType::I32 | VecElementType::F32, false) => (0x76, false), // VPERMI2D
                (VecElementType::I32 | VecElementType::F32, true) => (0x7E, false), // VPERMT2D
                (VecElementType::I64 | VecElementType::F64, false) => (0x76, true), // VPERMI2Q
                (VecElementType::I64 | VecElementType::F64, true) => (0x7E, true), // VPERMT2Q
                _ => {
                    return Err(LowerError::UnsupportedOperation(format!(
                        "VPermute two-table unsupported element {elem:?}"
                    )));
                }
            };
            if overwrite_table {
                // VPERMT2*: dst holds table1 (src1), vvvv = indices, rm = table2 (src2).
                if dst_reg != src1_reg {
                    return Err(LowerError::UnsupportedOperation(
                        "VPERMT2* requires dst == src1".to_string(),
                    ));
                }
                (opcode, w, indices_reg, src2_reg)
            } else {
                // VPERMI2*: dst holds indices, vvvv = table1 (src1), rm = table2 (src2).
                if dst_reg != indices_reg {
                    return Err(LowerError::UnsupportedOperation(
                        "VPERMI2* requires dst == indices".to_string(),
                    ));
                }
                (opcode, w, src1_reg, src2_reg)
            }
        } else {
            // Single-table VPERM{B,W,D,Q}: dst, vvvv = indices, rm = table1 (src1).
            let (opcode, w) = match elem {
                VecElementType::I8 => (0x8D, false), // VPERMB
                VecElementType::I16 => (0x8D, true), // VPERMW
                VecElementType::I32 | VecElementType::F32 => {
                    if width == VecWidth::V128 {
                        return Err(LowerError::UnsupportedOperation(
                            "VPERMD requires V256 or V512".to_string(),
                        ));
                    }
                    (0x36, false) // VPERMD
                }
                VecElementType::I64 | VecElementType::F64 => {
                    if width == VecWidth::V128 {
                        return Err(LowerError::UnsupportedOperation(
                            "VPERMQ requires V256 or V512".to_string(),
                        ));
                    }
                    (0x36, true) // VPERMQ
                }
                _ => {
                    return Err(LowerError::UnsupportedOperation(format!(
                        "VPermute single-table unsupported element {elem:?}"
                    )));
                }
            };
            (opcode, w, indices_reg, src1_reg)
        };

        let mut enc = EvexEncoder::new(code);
        enc.emit_evex(
            2, // map 0F38
            1, // pp = 66
            w, width, dst_reg, vvvv_reg, rm_reg, 0, false,
        );
        enc.emit_opcode(opcode);
        enc.emit_modrm_rr(dst_reg, rm_reg);

        Ok(())
    }

    pub(super) fn lower_x86_permute_bytes_words(
        &self,
        code: &mut CodeBuffer,
        dst: &VReg,
        table1: &VReg,
        table2: Option<&VReg>,
        indices: &VReg,
        mask: Option<&VReg>,
        elem: VecElementType,
        width: VecWidth,
        overwrite_table: bool,
        zeroing: bool,
    ) -> Avx10LowerResult<()> {
        if width == VecWidth::V64 || (zeroing && mask.is_none()) {
            return Err(LowerError::UnsupportedOperation(
                "VPERM B/W requires 128/256/512-bit width and zeroing requires a nonzero opmask"
                    .to_string(),
            ));
        }
        let dst_reg = self.vreg_to_zmm(dst)?;
        let table1_reg = self.vreg_to_zmm(table1)?;
        let indices_reg = self.vreg_to_zmm(indices)?;
        let table2_reg = table2.map(|reg| self.vreg_to_zmm(reg)).transpose()?;
        let mask_reg = mask.map_or(Ok(0), |reg| self.vreg_to_k(reg))?;
        if [
            Some(dst_reg),
            Some(table1_reg),
            Some(indices_reg),
            table2_reg,
        ]
        .into_iter()
        .flatten()
        .any(|reg| reg > 31)
            || (mask.is_some() && !(1..=7).contains(&mask_reg))
        {
            return Err(LowerError::InvalidRegister(
                "VPERM B/W vector registers must be 0..31 and explicit opmask must be K1..K7"
                    .to_string(),
            ));
        }
        let w = match elem {
            VecElementType::I8 => false,
            VecElementType::I16 => true,
            _ => {
                return Err(LowerError::UnsupportedOperation(
                    "VPERM B/W requires I8 or I16 elements".to_string(),
                ));
            }
        };
        let (opcode, vvvv, rm) = match table2_reg {
            None => (0x8D, indices_reg, table1_reg),
            Some(second) if !overwrite_table && dst == indices => (0x75, table1_reg, second),
            Some(second) if overwrite_table && dst == table1 => (0x7D, indices_reg, second),
            Some(_) => {
                return Err(LowerError::UnsupportedOperation(
                    "VPERMI2B/W requires dst == indices and VPERMT2B/W requires dst == table1"
                        .to_string(),
                ));
            }
        };

        let mut enc = EvexEncoder::new(code);
        enc.emit_evex(
            2, // map 0F38
            1, // pp = 66
            w, width, dst_reg, vvvv, rm, mask_reg, zeroing,
        );
        enc.emit_opcode(opcode);
        enc.emit_modrm_rr(dst_reg, rm);
        Ok(())
    }

    // ========================================================================
    // BITALG Instructions
    // ========================================================================

    pub(super) fn lower_vpshufbitqmb(
        &self,
        code: &mut CodeBuffer,
        dst: &VReg,
        src: &VReg,
        indices: &VReg,
        mask: Option<&VReg>,
        width: VecWidth,
    ) -> Avx10LowerResult<()> {
        let dst_reg = self.vreg_to_k(dst)?;
        let src_reg = self.vreg_to_zmm(src)?;
        let indices_reg = self.vreg_to_zmm(indices)?;
        let mask_reg = mask.map_or(Ok(0), |mask| self.vreg_to_k(mask))?;

        let mut enc = EvexEncoder::new(code);
        enc.emit_evex(
            2,     // map 0F38
            1,     // pp = 66
            false, // W = 0
            width,
            dst_reg,
            src_reg,
            indices_reg,
            mask_reg,
            false,
        );
        enc.emit_opcode(0x8F);
        enc.emit_modrm_rr(dst_reg, indices_reg);

        Ok(())
    }

    pub(super) fn lower_compress_expand(
        &self,
        code: &mut CodeBuffer,
        dst: &VReg,
        src: &VReg,
        mask: Option<&VReg>,
        elem: VecElementType,
        width: VecWidth,
        zeroing: bool,
        compress: bool,
    ) -> Avx10LowerResult<()> {
        if width == VecWidth::V64 || (zeroing && mask.is_none()) {
            return Err(LowerError::UnsupportedOperation(
                "compress/expand requires 128/256/512-bit width and zeroing requires an opmask"
                    .to_string(),
            ));
        }
        let dst_reg = self.vreg_to_zmm(dst)?;
        let src_reg = self.vreg_to_zmm(src)?;
        let mask_reg = mask.map_or(Ok(0), |reg| self.vreg_to_k(reg))?;
        if dst_reg > 31 || src_reg > 31 || (mask.is_some() && !(1..=7).contains(&mask_reg)) {
            return Err(LowerError::InvalidRegister(
                "compress/expand vector registers must be 0..31 and explicit opmask K1..K7"
                    .to_string(),
            ));
        }
        let (opcode, w) = match (compress, elem) {
            (true, VecElementType::I8) => (0x63, false),
            (true, VecElementType::I16) => (0x63, true),
            (true, VecElementType::I32) => (0x8B, false),
            (true, VecElementType::I64) => (0x8B, true),
            (true, VecElementType::F32) => (0x8A, false),
            (true, VecElementType::F64) => (0x8A, true),
            (false, VecElementType::I8) => (0x62, false),
            (false, VecElementType::I16) => (0x62, true),
            (false, VecElementType::I32) => (0x89, false),
            (false, VecElementType::I64) => (0x89, true),
            (false, VecElementType::F32) => (0x88, false),
            (false, VecElementType::F64) => (0x88, true),
            _ => {
                return Err(LowerError::UnsupportedOperation(
                    "native compress/expand requires I8/I16/I32/I64/F32/F64 elements".to_string(),
                ));
            }
        };
        let (evex_dst, rm) = if compress {
            (src_reg, dst_reg)
        } else {
            (dst_reg, src_reg)
        };
        let mut enc = EvexEncoder::new(code);
        enc.emit_evex(2, 1, w, width, evex_dst, 0, rm, mask_reg, zeroing);
        enc.emit_opcode(opcode);
        enc.emit_modrm_rr(evex_dst, rm);
        Ok(())
    }

    pub(super) fn lower_x86_narrow_int(
        &self,
        code: &mut CodeBuffer,
        dst: &VReg,
        src: &VReg,
        mask: Option<&VReg>,
        src_elem: VecElementType,
        dst_elem: VecElementType,
        width: VecWidth,
        mode: X86NarrowMode,
        zeroing: bool,
    ) -> Avx10LowerResult<()> {
        if width == VecWidth::V64 || (zeroing && mask.is_none()) {
            return Err(LowerError::UnsupportedOperation(
                "EVEX integer narrowing requires 128/256/512-bit source width and zeroing requires an opmask"
                    .to_string(),
            ));
        }
        let ratio = match (src_elem, dst_elem) {
            (VecElementType::I16, VecElementType::I8) => 0,
            (VecElementType::I32, VecElementType::I8) => 1,
            (VecElementType::I64, VecElementType::I8) => 2,
            (VecElementType::I32, VecElementType::I16) => 3,
            (VecElementType::I64, VecElementType::I16) => 4,
            (VecElementType::I64, VecElementType::I32) => 5,
            _ => {
                return Err(LowerError::UnsupportedOperation(
                    "EVEX integer narrowing requires I16/I32/I64 to a smaller I8/I16/I32 element"
                        .to_string(),
                ));
            }
        };
        let opcode = match mode {
            X86NarrowMode::UnsignedSaturate => 0x10 | ratio,
            X86NarrowMode::SignedSaturate => 0x20 | ratio,
            X86NarrowMode::Truncate => 0x30 | ratio,
        };
        let dst_reg = self.vreg_to_zmm(dst)?;
        let src_reg = self.vreg_to_zmm(src)?;
        let mask_reg = mask.map_or(Ok(0), |reg| self.vreg_to_k(reg))?;
        if dst_reg > 31 || src_reg > 31 || (mask.is_some() && !(1..=7).contains(&mask_reg)) {
            return Err(LowerError::InvalidRegister(
                "EVEX integer narrowing vector registers must be 0..31 and explicit opmask K1..K7"
                    .to_string(),
            ));
        }
        let output_bytes = width.lanes(src_elem) * dst_elem.bytes();
        let expected_dst = if output_bytes <= 16 {
            VecWidth::V128
        } else {
            VecWidth::V256
        };
        let actual_dst = match dst {
            VReg::Arch(ArchReg::X86(X86Reg::Xmm(_))) => VecWidth::V128,
            VReg::Arch(ArchReg::X86(X86Reg::Ymm(_))) => VecWidth::V256,
            VReg::Arch(ArchReg::X86(X86Reg::Zmm(_))) => VecWidth::V512,
            _ => unreachable!("vreg_to_zmm accepted non-vector destination"),
        };
        if actual_dst != expected_dst {
            return Err(LowerError::UnsupportedOperation(format!(
                "EVEX integer narrowing requires {expected_dst:?} destination for {width:?} {src_elem:?}->{dst_elem:?}"
            )));
        }
        let mut enc = EvexEncoder::new(code);
        enc.emit_evex(2, 2, false, width, src_reg, 0, dst_reg, mask_reg, zeroing);
        enc.emit_opcode(opcode);
        enc.emit_modrm_rr(src_reg, dst_reg);
        Ok(())
    }

    pub(super) fn lower_x86_aes(
        &self,
        code: &mut CodeBuffer,
        dst: &VReg,
        src1: &VReg,
        src2: Option<&VReg>,
        width: VecWidth,
        op: X86AesOp,
        imm: u8,
    ) -> Avx10LowerResult<()> {
        let vector_reg = |reg: &VReg| match (reg, width) {
            (VReg::Arch(ArchReg::X86(X86Reg::Xmm(n))), VecWidth::V128)
            | (VReg::Arch(ArchReg::X86(X86Reg::Ymm(n))), VecWidth::V256)
            | (VReg::Arch(ArchReg::X86(X86Reg::Zmm(n))), VecWidth::V512)
                if *n <= 31 =>
            {
                Ok(*n)
            }
            _ => Err(LowerError::InvalidRegister(format!(
                "X86Aes requires an architectural vector register matching {width:?}: {reg:?}"
            ))),
        };
        let dst_reg = vector_reg(dst)?;
        let src1_reg = vector_reg(src1)?;

        match op {
            X86AesOp::Enc | X86AesOp::EncLast | X86AesOp::Dec | X86AesOp::DecLast => {
                if imm != 0 {
                    return Err(LowerError::UnsupportedOperation(
                        "AES round operations require an unused zero immediate field".to_string(),
                    ));
                }
                let src2 = src2.ok_or_else(|| {
                    LowerError::UnsupportedOperation(
                        "AES round operations require a round-key source".to_string(),
                    )
                })?;
                let src2_reg = vector_reg(src2)?;
                let opcode = match op {
                    X86AesOp::Enc => 0xDC,
                    X86AesOp::EncLast => 0xDD,
                    X86AesOp::Dec => 0xDE,
                    X86AesOp::DecLast => 0xDF,
                    _ => unreachable!(),
                };
                if width != VecWidth::V512 && dst_reg <= 15 && src1_reg <= 15 && src2_reg <= 15 {
                    Self::emit_vex_rr(code, 2, 1, width, dst_reg, src1_reg, src2_reg, opcode, None);
                } else {
                    let mut enc = EvexEncoder::new(code);
                    enc.emit_evex(2, 1, false, width, dst_reg, src1_reg, src2_reg, 0, false);
                    enc.emit_opcode(opcode);
                    enc.emit_modrm_rr(dst_reg, src2_reg);
                }
            }
            X86AesOp::InvMixColumns | X86AesOp::KeygenAssist => {
                if width != VecWidth::V128 || dst_reg > 15 || src1_reg > 15 || src2.is_some() {
                    return Err(LowerError::UnsupportedOperation(
                        "VAESIMC and VAESKEYGENASSIST require XMM0..XMM15, 128-bit width, and no second source"
                            .to_string(),
                    ));
                }
                if op == X86AesOp::InvMixColumns && imm != 0 {
                    return Err(LowerError::UnsupportedOperation(
                        "VAESIMC requires an unused zero immediate field".to_string(),
                    ));
                }
                let (map, opcode, immediate) = match op {
                    X86AesOp::InvMixColumns => (2, 0xDB, None),
                    X86AesOp::KeygenAssist => (3, 0xDF, Some(imm)),
                    _ => unreachable!(),
                };
                Self::emit_vex_rr(code, map, 1, width, dst_reg, 0, src1_reg, opcode, immediate);
            }
        }
        Ok(())
    }

    pub(super) fn lower_x86_sha512(
        &self,
        code: &mut CodeBuffer,
        opcode: u8,
        dst: &VReg,
        state: Option<&VReg>,
        source: &VReg,
    ) -> Avx10LowerResult<()> {
        let ymm = |reg: &VReg| match reg {
            VReg::Arch(ArchReg::X86(X86Reg::Ymm(n))) if *n <= 15 => Ok(*n),
            _ => Err(LowerError::InvalidRegister(format!(
                "SHA-512 requires an architectural YMM0..YMM15 operand: {reg:?}"
            ))),
        };
        let xmm = |reg: &VReg| match reg {
            VReg::Arch(ArchReg::X86(X86Reg::Xmm(n))) if *n <= 15 => Ok(*n),
            _ => Err(LowerError::InvalidRegister(format!(
                "SHA-512 requires an architectural XMM0..XMM15 operand: {reg:?}"
            ))),
        };
        let dst_reg = ymm(dst)?;
        let (state_reg, source_reg) = match opcode {
            0xCC => {
                if state.is_some() {
                    return Err(LowerError::UnsupportedOperation(
                        "VSHA512MSG1 has no VEX.vvvv source".to_string(),
                    ));
                }
                (0, xmm(source)?)
            }
            0xCD => {
                if state.is_some() {
                    return Err(LowerError::UnsupportedOperation(
                        "VSHA512MSG2 has no VEX.vvvv source".to_string(),
                    ));
                }
                (0, ymm(source)?)
            }
            0xCB => {
                let state = state.ok_or_else(|| {
                    LowerError::UnsupportedOperation(
                        "VSHA512RNDS2 requires a YMM state source".to_string(),
                    )
                })?;
                (ymm(state)?, xmm(source)?)
            }
            _ => {
                return Err(LowerError::UnsupportedOperation(format!(
                    "unknown SHA-512 opcode {opcode:#04x}"
                )));
            }
        };
        Self::emit_vex_rr(
            code,
            2,
            3,
            VecWidth::V256,
            dst_reg,
            state_reg,
            source_reg,
            opcode,
            None,
        );
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn lower_x86_sm3(
        &self,
        code: &mut CodeBuffer,
        map: u8,
        pp: u8,
        opcode: u8,
        dst: &VReg,
        src1: &VReg,
        src2: &VReg,
        immediate: Option<u8>,
    ) -> Avx10LowerResult<()> {
        let xmm = |reg: &VReg| match reg {
            VReg::Arch(ArchReg::X86(X86Reg::Xmm(n))) if *n <= 15 => Ok(*n),
            _ => Err(LowerError::InvalidRegister(format!(
                "SM3 requires an architectural XMM0..XMM15 operand: {reg:?}"
            ))),
        };
        let dst_reg = xmm(dst)?;
        let src1_reg = xmm(src1)?;
        let src2_reg = xmm(src2)?;
        Self::emit_vex_rr(
            code,
            map,
            pp,
            VecWidth::V128,
            dst_reg,
            src1_reg,
            src2_reg,
            opcode,
            immediate,
        );
        Ok(())
    }

    pub(super) fn lower_x86_sm4(
        &self,
        code: &mut CodeBuffer,
        dst: &VReg,
        src1: &VReg,
        src2: &VReg,
        width: VecWidth,
        key_schedule: bool,
    ) -> Avx10LowerResult<()> {
        let pp = if key_schedule { 2 } else { 3 };
        if width == VecWidth::V512 {
            let zmm = |reg: &VReg| match reg {
                VReg::Arch(ArchReg::X86(X86Reg::Zmm(n))) if *n <= 31 => Ok(*n),
                _ => Err(LowerError::InvalidRegister(format!(
                    "EVEX SM4 V512 requires ZMM0..ZMM31: {reg:?}"
                ))),
            };
            let dst_reg = zmm(dst)?;
            let src1_reg = zmm(src1)?;
            let src2_reg = zmm(src2)?;
            let mut enc = EvexEncoder::new(code);
            enc.emit_evex(
                2,     // map 0F38
                pp,    // F3 = VSM4KEY4, F2 = VSM4RNDS4
                false, // W = 0
                VecWidth::V512,
                dst_reg,
                src1_reg,
                src2_reg,
                0,
                false,
            );
            enc.emit_opcode(0xDA);
            enc.emit_modrm_rr(dst_reg, src2_reg);
            return Ok(());
        }
        let vector = |reg: &VReg| match (reg, width) {
            (VReg::Arch(ArchReg::X86(X86Reg::Xmm(n))), VecWidth::V128)
            | (VReg::Arch(ArchReg::X86(X86Reg::Ymm(n))), VecWidth::V256)
                if *n <= 15 =>
            {
                Ok(*n)
            }
            _ => Err(LowerError::InvalidRegister(format!(
                "SM4 requires XMM0..XMM15, YMM0..YMM15, or ZMM0..ZMM31 matching {width:?}: {reg:?}"
            ))),
        };
        let dst_reg = vector(dst)?;
        let src1_reg = vector(src1)?;
        let src2_reg = vector(src2)?;
        Self::emit_vex_rr(code, 2, pp, width, dst_reg, src1_reg, src2_reg, 0xDA, None);
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn lower_x86_packed_shift_imm(
        &self,
        code: &mut CodeBuffer,
        dst: &VReg,
        src: &VReg,
        width: VecWidth,
        elem: VecElementType,
        shift: ShiftOp,
        amount: u8,
        byte_lane: bool,
    ) -> Avx10LowerResult<()> {
        let (opcode, group, w, evex_only) = if byte_lane {
            match (elem, shift) {
                (VecElementType::I8, ShiftOp::Lsr) => (0x73, 3, false, false),
                (VecElementType::I8, ShiftOp::Lsl) => (0x73, 7, false, false),
                _ => {
                    return Err(LowerError::UnsupportedOperation(
                        "packed byte-lane immediate shifts require I8 LSL or LSR".to_string(),
                    ));
                }
            }
        } else {
            match (elem, shift) {
                (VecElementType::I16, ShiftOp::Lsr) => (0x71, 2, false, false),
                (VecElementType::I16, ShiftOp::Asr) => (0x71, 4, false, false),
                (VecElementType::I16, ShiftOp::Lsl) => (0x71, 6, false, false),
                (VecElementType::I32, ShiftOp::Lsr) => (0x72, 2, false, false),
                (VecElementType::I32, ShiftOp::Asr) => (0x72, 4, false, false),
                (VecElementType::I32, ShiftOp::Lsl) => (0x72, 6, false, false),
                (VecElementType::I64, ShiftOp::Lsr) => (0x73, 2, true, false),
                (VecElementType::I64, ShiftOp::Asr) => (0x72, 4, true, true),
                (VecElementType::I64, ShiftOp::Lsl) => (0x73, 6, true, false),
                _ => {
                    return Err(LowerError::UnsupportedOperation(
                        "packed immediate shifts require I16/I32/I64 LSL/LSR or I16/I32/I64 ASR"
                            .to_string(),
                    ));
                }
            }
        };
        let vector = |reg: &VReg| match (reg, width) {
            (VReg::Arch(ArchReg::X86(X86Reg::Xmm(n))), VecWidth::V128)
            | (VReg::Arch(ArchReg::X86(X86Reg::Ymm(n))), VecWidth::V256)
            | (VReg::Arch(ArchReg::X86(X86Reg::Zmm(n))), VecWidth::V512)
                if *n <= 31 =>
            {
                Ok(*n)
            }
            _ => Err(LowerError::InvalidRegister(format!(
                "packed immediate shift requires a vector register matching {width:?}: {reg:?}"
            ))),
        };
        let dst_reg = vector(dst)?;
        let src_reg = vector(src)?;
        let evex = width == VecWidth::V512 || dst_reg > 15 || src_reg > 15 || evex_only;
        if evex {
            let mut enc = EvexEncoder::new(code);
            enc.emit_evex(1, 1, w, width, group, dst_reg, src_reg, 0, false);
            enc.emit_opcode(opcode);
            enc.emit_modrm_rr(group, src_reg);
            enc.emit_imm8(amount);
        } else {
            Self::emit_vex_rr(
                code,
                1,
                1,
                width,
                group,
                dst_reg,
                src_reg,
                opcode,
                Some(amount),
            );
        }
        Ok(())
    }

    pub(super) fn lower_x86_packed_shift(
        &self,
        code: &mut CodeBuffer,
        dst: &VReg,
        src: &VReg,
        count: &VReg,
        width: VecWidth,
        elem: VecElementType,
        shift: ShiftOp,
    ) -> Avx10LowerResult<()> {
        let (opcode, w, evex_only) = match (elem, shift) {
            (VecElementType::I16, ShiftOp::Lsr) => (0xD1, false, false),
            (VecElementType::I16, ShiftOp::Asr) => (0xE1, false, false),
            (VecElementType::I16, ShiftOp::Lsl) => (0xF1, false, false),
            (VecElementType::I32, ShiftOp::Lsr) => (0xD2, false, false),
            (VecElementType::I32, ShiftOp::Asr) => (0xE2, false, false),
            (VecElementType::I32, ShiftOp::Lsl) => (0xF2, false, false),
            (VecElementType::I64, ShiftOp::Lsr) => (0xD3, true, false),
            (VecElementType::I64, ShiftOp::Asr) => (0xE2, true, true),
            (VecElementType::I64, ShiftOp::Lsl) => (0xF3, true, false),
            _ => {
                return Err(LowerError::UnsupportedOperation(
                    "packed shared-count shifts require I16/I32/I64 LSL/LSR/ASR".to_string(),
                ));
            }
        };
        let vector = |reg: &VReg| match (reg, width) {
            (VReg::Arch(ArchReg::X86(X86Reg::Xmm(n))), VecWidth::V128)
            | (VReg::Arch(ArchReg::X86(X86Reg::Ymm(n))), VecWidth::V256)
            | (VReg::Arch(ArchReg::X86(X86Reg::Zmm(n))), VecWidth::V512)
                if *n <= 31 =>
            {
                Ok(*n)
            }
            _ => Err(LowerError::InvalidRegister(format!(
                "packed shared-count shift vector must match {width:?}: {reg:?}"
            ))),
        };
        let count_reg = match count {
            VReg::Arch(ArchReg::X86(X86Reg::Xmm(n))) if *n <= 31 => *n,
            _ => {
                return Err(LowerError::InvalidRegister(format!(
                    "packed shared-count shift requires XMM0..XMM31 count: {count:?}"
                )));
            }
        };
        let dst_reg = vector(dst)?;
        let src_reg = vector(src)?;
        let evex =
            width == VecWidth::V512 || dst_reg > 15 || src_reg > 15 || count_reg > 15 || evex_only;
        if evex {
            let mut enc = EvexEncoder::new(code);
            enc.emit_evex(1, 1, w, width, dst_reg, src_reg, count_reg, 0, false);
            enc.emit_opcode(opcode);
            enc.emit_modrm_rr(dst_reg, count_reg);
        } else {
            Self::emit_vex_rr(code, 1, 1, width, dst_reg, src_reg, count_reg, opcode, None);
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]

    pub(super) fn lower_packed_shift_variable(
        &self,
        code: &mut CodeBuffer,
        dst: &VReg,
        src: &VReg,
        count: &VReg,
        mask: Option<&VReg>,
        width: VecWidth,
        elem: VecElementType,
        shift: ShiftOp,
        zeroing: bool,
    ) -> Avx10LowerResult<()> {
        let dst_reg = self.vreg_to_zmm(dst)?;
        let src_reg = self.vreg_to_zmm(src)?;
        let count_reg = self.vreg_to_zmm(count)?;
        let mask_reg = mask.map_or(Ok(0), |mask| self.vreg_to_k(mask))?;
        let (opcode, w) = match (elem, shift) {
            (VecElementType::I16, ShiftOp::Lsr) => (0x10, true),
            (VecElementType::I16, ShiftOp::Asr) => (0x11, true),
            (VecElementType::I16, ShiftOp::Lsl) => (0x12, true),
            (VecElementType::I32 | VecElementType::I64, ShiftOp::Lsr) => {
                (0x45, elem == VecElementType::I64)
            }
            (VecElementType::I32 | VecElementType::I64, ShiftOp::Asr) => {
                (0x46, elem == VecElementType::I64)
            }
            (VecElementType::I32 | VecElementType::I64, ShiftOp::Lsl) => {
                (0x47, elem == VecElementType::I64)
            }
            _ => {
                return Err(LowerError::UnsupportedOperation(format!(
                    "packed variable shift {elem:?} {shift:?}"
                )));
            }
        };
        let mut enc = EvexEncoder::new(code);
        enc.emit_evex(
            2, 1, w, width, dst_reg, src_reg, count_reg, mask_reg, zeroing,
        );
        enc.emit_opcode(opcode);
        enc.emit_modrm_rr(dst_reg, count_reg);
        Ok(())
    }

    pub(super) fn lower_packed_rotate(
        &self,
        code: &mut CodeBuffer,
        dst: &VReg,
        src: &VReg,
        count: Option<&VReg>,
        mask: Option<&VReg>,
        amount: u8,
        width: VecWidth,
        elem: VecElementType,
        left: bool,
        zeroing: bool,
    ) -> Avx10LowerResult<()> {
        if !matches!(elem, VecElementType::I32 | VecElementType::I64) {
            return Err(LowerError::UnsupportedOperation(format!(
                "packed rotate {elem:?}"
            )));
        }
        let dst_reg = self.vreg_to_zmm(dst)?;
        let src_reg = self.vreg_to_zmm(src)?;
        let mask_reg = mask.map_or(Ok(0), |mask| self.vreg_to_k(mask))?;
        let mut enc = EvexEncoder::new(code);
        if let Some(count) = count {
            let count_reg = self.vreg_to_zmm(count)?;
            enc.emit_evex(
                2,
                1,
                elem == VecElementType::I64,
                width,
                dst_reg,
                src_reg,
                count_reg,
                mask_reg,
                zeroing,
            );
            enc.emit_opcode(if left { 0x15 } else { 0x14 });
            enc.emit_modrm_rr(dst_reg, count_reg);
        } else {
            // VPROL[DQ]/VPROR[DQ] immediate use 0F.72 /1 and /0. The
            // destination is encoded in EVEX.vvvv/V', while ModRM.reg is the
            // opcode extension and ModRM.r/m is the source.
            enc.emit_evex(
                1,
                1,
                elem == VecElementType::I64,
                width,
                0,
                dst_reg,
                src_reg,
                mask_reg,
                zeroing,
            );
            enc.emit_opcode(0x72);
            enc.emit_modrm_rr(u8::from(left), src_reg);
            enc.emit_imm8(amount);
        }
        Ok(())
    }

    pub(super) fn lower_ternary_logic(
        &self,
        code: &mut CodeBuffer,
        dst: &VReg,
        src1: &VReg,
        src2: &VReg,
        src3: &VReg,
        mask: Option<&VReg>,
        imm: u8,
        width: VecWidth,
        elem: VecElementType,
        zeroing: bool,
    ) -> Avx10LowerResult<()> {
        if dst != src1 {
            return Err(LowerError::UnsupportedOperation(
                "VPTERNLOG requires src1 aliased with dst".to_string(),
            ));
        }
        let dst_reg = self.vreg_to_zmm(dst)?;
        let src2_reg = self.vreg_to_zmm(src2)?;
        let src3_reg = self.vreg_to_zmm(src3)?;
        let mask_reg = mask.map_or(Ok(0), |mask| self.vreg_to_k(mask))?;
        if !matches!(elem, VecElementType::I32 | VecElementType::I64) {
            return Err(LowerError::UnsupportedOperation(format!(
                "VPTERNLOG element {elem:?}"
            )));
        }
        let mut enc = EvexEncoder::new(code);
        enc.emit_evex(
            3,
            1,
            elem == VecElementType::I64,
            width,
            dst_reg,
            src2_reg,
            src3_reg,
            mask_reg,
            zeroing,
        );
        enc.emit_opcode(0x25);
        enc.emit_modrm_rr(dst_reg, src3_reg);
        enc.emit_imm8(imm);
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn lower_packed_funnel_shift(
        &self,
        code: &mut CodeBuffer,
        dst: &VReg,
        src: &VReg,
        fill: &VReg,
        count: Option<&VReg>,
        mask: Option<&VReg>,
        amount: u8,
        width: VecWidth,
        elem: VecElementType,
        left: bool,
        zeroing: bool,
    ) -> Avx10LowerResult<()> {
        let (opcode, w) = match (left, elem) {
            (true, VecElementType::I16) => (0x70, true),
            (true, VecElementType::I32) => (0x71, false),
            (true, VecElementType::I64) => (0x71, true),
            (false, VecElementType::I16) => (0x72, true),
            (false, VecElementType::I32) => (0x73, false),
            (false, VecElementType::I64) => (0x73, true),
            _ => {
                return Err(LowerError::UnsupportedOperation(format!(
                    "packed funnel shift {elem:?}"
                )));
            }
        };
        let dst_reg = self.vreg_to_zmm(dst)?;
        let src_reg = self.vreg_to_zmm(src)?;
        let fill_reg = self.vreg_to_zmm(fill)?;
        let mask_reg = mask.map_or(Ok(0), |mask| self.vreg_to_k(mask))?;
        let (map, vvvv, rm, immediate) = if let Some(count) = count {
            if dst != src {
                return Err(LowerError::UnsupportedOperation(
                    "variable funnel shift requires src aliased with dst".to_string(),
                ));
            }
            (2, fill_reg, self.vreg_to_zmm(count)?, None)
        } else {
            (3, src_reg, fill_reg, Some(amount))
        };
        let mut enc = EvexEncoder::new(code);
        enc.emit_evex(map, 1, w, width, dst_reg, vvvv, rm, mask_reg, zeroing);
        enc.emit_opcode(opcode);
        enc.emit_modrm_rr(dst_reg, rm);
        if let Some(imm) = immediate {
            enc.emit_imm8(imm);
        }
        Ok(())
    }

    pub(super) fn lower_multishift_qb(
        &self,
        code: &mut CodeBuffer,
        dst: &VReg,
        control: &VReg,
        source: &VReg,
        mask: Option<&VReg>,
        width: VecWidth,
        zeroing: bool,
    ) -> Avx10LowerResult<()> {
        let dst_reg = self.vreg_to_zmm(dst)?;
        let control_reg = self.vreg_to_zmm(control)?;
        let source_reg = self.vreg_to_zmm(source)?;
        let mask_reg = mask.map_or(Ok(0), |mask| self.vreg_to_k(mask))?;
        let mut enc = EvexEncoder::new(code);
        enc.emit_evex(
            2,
            1,
            true,
            width,
            dst_reg,
            control_reg,
            source_reg,
            mask_reg,
            zeroing,
        );
        enc.emit_opcode(0x83);
        enc.emit_modrm_rr(dst_reg, source_reg);
        Ok(())
    }

    // ========================================================================
    // AVX10.2 VMPSADBW
    // ========================================================================

    pub(super) fn lower_vmpsadbw(
        &self,
        code: &mut CodeBuffer,
        dst: &VReg,
        src1: &VReg,
        src2: &VReg,
        mask: Option<&VReg>,
        width: VecWidth,
        imm: u8,
        zeroing: bool,
    ) -> Avx10LowerResult<()> {
        if width == VecWidth::V64 || (zeroing && mask.is_none()) {
            return Err(LowerError::UnsupportedOperation(
                "AVX10.2 VMPSADBW requires VL=128/256/512 and zeroing requires K1..K7".to_string(),
            ));
        }
        let vector_matches_width = |reg: &VReg| {
            matches!(
                (reg, width),
                (
                    VReg::Arch(ArchReg::X86(X86Reg::Xmm(0..=31))),
                    VecWidth::V128
                ) | (
                    VReg::Arch(ArchReg::X86(X86Reg::Ymm(0..=31))),
                    VecWidth::V256
                ) | (
                    VReg::Arch(ArchReg::X86(X86Reg::Zmm(0..=31))),
                    VecWidth::V512
                )
            )
        };
        if ![dst, src1, src2].into_iter().all(vector_matches_width) {
            return Err(LowerError::InvalidRegister(
                "AVX10.2 VMPSADBW vector registers must match VL and be numbered 0..31".to_string(),
            ));
        }
        let dst_reg = self.vreg_to_zmm(dst)?;
        let src1_reg = self.vreg_to_zmm(src1)?;
        let src2_reg = self.vreg_to_zmm(src2)?;
        let mask_reg = mask.map_or(Ok(0), |mask| self.vreg_to_k(mask))?;
        if mask.is_some() && !(1..=7).contains(&mask_reg) {
            return Err(LowerError::InvalidRegister(
                "AVX10.2 VMPSADBW explicit opmask must be K1..K7".to_string(),
            ));
        }

        let mut enc = EvexEncoder::new(code);
        enc.emit_evex(
            3,     // map 0F3A
            2,     // pp = F3
            false, // W = 0
            width, dst_reg, src1_reg, src2_reg, mask_reg, zeroing,
        );
        enc.emit_opcode(0x42);
        enc.emit_modrm_rr(dst_reg, src2_reg);
        enc.emit_imm8(imm);

        Ok(())
    }
}
