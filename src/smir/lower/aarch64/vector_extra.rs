//! Additional AArch64 Advanced SIMD vector lowering helpers.

use crate::smir::ir::types::{VReg, VecElementType, VecPermuteKind, VecWidth};
use crate::smir::lower::LowerError;

use super::{Aarch64Lowerer, SimdLogicOp};

impl Aarch64Lowerer {
    /// Lower signed/unsigned saturating packed integer add/sub (`SQADD`/`UQADD`/`SQSUB`/`UQSUB`).
    pub(crate) fn lower_vaddsub_sat(
        &mut self,
        dst: VReg,
        src1: VReg,
        src2: VReg,
        elem: VecElementType,
        lanes: u8,
        subtract: bool,
        signed: bool,
    ) -> Result<(), LowerError> {
        let rd = Self::fp_reg(dst)?;
        let rn = Self::fp_reg(src1)?;
        let rm = Self::fp_reg(src2)?;
        if elem == VecElementType::I64 && lanes == 1 {
            // Scalar SQADD/UQADD/SQSUB/UQSUB Dd, Dn, Dm.
            let u = u32::from(!signed);
            let opcode = if subtract { 0b00101 } else { 0b00001 };
            self.emit(
                0x5ee0_0400
                    | (u << 29)
                    | ((rm as u32) << 16)
                    | (opcode << 11)
                    | ((rn as u32) << 5)
                    | (rd as u32),
            );
            return Ok(());
        }
        let (q, size) = Self::simd_integer_shape(elem, lanes)?;
        let u = u32::from(!signed);
        let opcode = if subtract { 0b00101 } else { 0b00001 };
        self.emit_simd_three_same(rd, rn, rm, q, u, size, opcode);
        Ok(())
    }

    /// Lower full-vector lane interleave (`block_lanes == lanes`) via `ZIP1`/`ZIP2`.
    pub(crate) fn lower_vinterleave(
        &mut self,
        dst: VReg,
        src1: VReg,
        src2: VReg,
        elem: VecElementType,
        lanes: u8,
        block_lanes: u8,
        high: bool,
    ) -> Result<(), LowerError> {
        if block_lanes != lanes || block_lanes == 0 || !block_lanes.is_multiple_of(2) {
            return Err(LowerError::UnsupportedOp {
                op: format!(
                    "AArch64 native VInterleave {elem:?}x{lanes} block_lanes={block_lanes}"
                ),
            });
        }
        let kind = if high {
            VecPermuteKind::Zip2
        } else {
            VecPermuteKind::Zip1
        };
        let (q, size) = match elem {
            VecElementType::I8
            | VecElementType::I16
            | VecElementType::I32
            | VecElementType::I64 => Self::simd_integer_shape(elem, lanes)?,
            VecElementType::F32 => Self::simd_integer_shape(VecElementType::I32, lanes)?,
            VecElementType::F64 => Self::simd_integer_shape(VecElementType::I64, lanes)?,
            VecElementType::F16 => Self::simd_integer_shape(VecElementType::I16, lanes)?,
        };
        let rd = Self::fp_reg(dst)?;
        let rn = Self::fp_reg(src1)?;
        let rm = Self::fp_reg(src2)?;
        let opcode = match kind {
            VecPermuteKind::Zip1 => 0b011,
            VecPermuteKind::Zip2 => 0b111,
            _ => unreachable!(),
        };
        self.emit_simd_permute(rd, rn, rm, q, size, opcode);
        Ok(())
    }

    /// Lower `VShuffle` for byte lanes (`I8x8`, `I8x16`) with exact out-of-range zeroing.
    pub(crate) fn lower_vshuffle(
        &mut self,
        dst: VReg,
        src1: VReg,
        src2: Option<VReg>,
        indices: VReg,
        elem: VecElementType,
        lanes: u8,
    ) -> Result<(), LowerError> {
        if elem != VecElementType::I8 || !matches!(lanes, 8 | 16) {
            return Err(LowerError::UnsupportedOp {
                op: format!("AArch64 native VShuffle {elem:?}x{lanes}"),
            });
        }
        let rd = Self::fp_reg(dst)?;
        let rn = Self::fp_reg(src1)?;
        let rm = Self::fp_reg(indices)?;

        match (lanes, src2) {
            (16, None) => {
                self.emit_simd_tbl(rd, rn, rm, 1, 0, 0);
            }
            (16, Some(src2)) => {
                let r2 = Self::fp_reg(src2)?;
                if r2 == ((rn + 1) & 31) {
                    self.emit_simd_tbl(rd, rn, rm, 1, 1, 0);
                } else {
                    let (t0, t1) = Self::scratch_fp_reg_pair(&[rd, rn, r2, rm])?;
                    self.emit_simd_scratch_save(&[t0, t1]);
                    self.emit_simd_logical(t0, rn, rn, VecWidth::V128, SimdLogicOp::Or)?;
                    self.emit_simd_logical(t1, r2, r2, VecWidth::V128, SimdLogicOp::Or)?;
                    self.emit_simd_tbl(rd, t0, rm, 1, 1, 0);
                    self.emit_simd_scratch_restore(&[t0, t1]);
                }
            }
            (8, None) => {
                // Zero upper 64 bits of the 16B table so indices 8..=15 also produce 0.
                let table = Self::scratch_fp_reg(&[rd, rn, rm])?;
                self.emit_simd_scratch_save(&[table]);
                self.emit_simd_logical(table, rn, rn, VecWidth::V64, SimdLogicOp::Or)?;
                self.emit_simd_tbl(rd, table, rm, 0, 0, 0);
                self.emit_simd_scratch_restore(&[table]);
            }
            (8, Some(src2)) => {
                // Pack src1[0..8] into low 64 bits and src2[0..8] into high 64 bits
                // via ZIP1 table.2D, src1.2D, src2.2D; indices 0..7 hit src1,
                // 8..15 hit src2, and >=16 zero.
                let r2 = Self::fp_reg(src2)?;
                let table = Self::scratch_fp_reg(&[rd, rn, r2, rm])?;
                self.emit_simd_scratch_save(&[table]);
                self.emit_simd_permute(table, rn, r2, 1, 3, 0b011);
                self.emit_simd_tbl(rd, table, rm, 0, 0, 0);
                self.emit_simd_scratch_restore(&[table]);
            }
            _ => unreachable!(),
        }
        Ok(())
    }

    /// Lower `VByteShuffle` (x86 `PSHUFB` semantics) for 8-byte and 16-byte single-block vectors.
    pub(crate) fn lower_vbyte_shuffle(
        &mut self,
        dst: VReg,
        src: VReg,
        control: VReg,
        lanes: u8,
        block_lanes: u8,
    ) -> Result<(), LowerError> {
        if lanes != block_lanes || !matches!(lanes, 8 | 16) {
            return Err(LowerError::UnsupportedOp {
                op: format!("AArch64 native VByteShuffle lanes={lanes} block_lanes={block_lanes}"),
            });
        }
        let rd = Self::fp_reg(dst)?;
        let rn = Self::fp_reg(src)?;
        let rctrl = Self::fp_reg(control)?;
        let tmp = Self::scratch_fp_reg(&[rd, rn, rctrl])?;

        self.emit_simd_scratch_save(&[tmp]);
        if lanes == 16 {
            // MOVI tmp.16B, #0x8f: preserves bit 7 (>=0x80 -> TBL zeros) and low 4 index bits.
            self.emit(0x4f04_e5e0 | u32::from(tmp));
            self.emit_simd_logical(tmp, rctrl, tmp, VecWidth::V128, SimdLogicOp::And)?;
            self.emit_simd_tbl(rd, rn, tmp, 1, 0, 0);
        } else {
            // MOVI tmp.8B, #0x87: preserves bit 7 (>=0x80 -> TBL zeros) and low 3 index bits.
            self.emit(0x0f04_e4e0 | u32::from(tmp));
            self.emit_simd_logical(tmp, rctrl, tmp, VecWidth::V64, SimdLogicOp::And)?;
            self.emit_simd_tbl(rd, rn, tmp, 0, 0, 0);
        }
        self.emit_simd_scratch_restore(&[tmp]);
        Ok(())
    }

    /// Lower `VHorizontalBin` (`block_lanes == lanes`, 8/16 bytes) via `ADDP`/`FADDP` or `UZP1`/`UZP2`.
    pub(crate) fn lower_vhorizontal_bin(
        &mut self,
        dst: VReg,
        src1: VReg,
        src2: VReg,
        elem: VecElementType,
        lanes: u8,
        block_lanes: u8,
        subtract: bool,
        saturating: bool,
    ) -> Result<(), LowerError> {
        if block_lanes != lanes || block_lanes == 0 || !block_lanes.is_multiple_of(2) {
            return Err(LowerError::UnsupportedOp {
                op: format!(
                    "AArch64 native VHorizontalBin {elem:?}x{lanes} block_lanes={block_lanes}"
                ),
            });
        }
        let rd = Self::fp_reg(dst)?;
        let rn = Self::fp_reg(src1)?;
        let rm = Self::fp_reg(src2)?;

        if matches!(elem, VecElementType::F32 | VecElementType::F64) {
            if saturating {
                return Err(LowerError::UnsupportedOp {
                    op: format!("AArch64 native saturating FP VHorizontalBin {elem:?}"),
                });
            }
            let (q, sz) = Self::simd_float_shape(elem, lanes)?;
            if !subtract {
                // FADDP Vd, Vn, Vm
                self.emit_simd_three_same(rd, rn, rm, q, 1, sz, 0b11010);
                return Ok(());
            }
            let (even, odd) = Self::scratch_fp_reg_pair(&[rd, rn, rm])?;
            let int_size = sz + 2;
            self.emit_simd_scratch_save(&[even, odd]);
            self.emit_simd_permute(even, rn, rm, q, int_size, 0b001); // UZP1
            self.emit_simd_permute(odd, rn, rm, q, int_size, 0b101); // UZP2
            // FSUB Vd, even, odd
            self.emit_simd_three_same(rd, even, odd, q, 0, 0b10 | sz, 0b11010);
            self.emit_simd_scratch_restore(&[even, odd]);
            return Ok(());
        }

        let (q, size) = Self::simd_integer_shape(elem, lanes)?;
        if !subtract && !saturating {
            // ADDP Vd, Vn, Vm
            self.emit_simd_three_same(rd, rn, rm, q, 0, size, 0b10111);
            return Ok(());
        }

        let (even, odd) = Self::scratch_fp_reg_pair(&[rd, rn, rm])?;
        self.emit_simd_scratch_save(&[even, odd]);
        self.emit_simd_permute(even, rn, rm, q, size, 0b001); // UZP1
        self.emit_simd_permute(odd, rn, rm, q, size, 0b101); // UZP2
        match (subtract, saturating) {
            (true, false) => self.emit_simd_three_same(rd, even, odd, q, 1, size, 0b10000), // SUB
            (false, true) => self.emit_simd_three_same(rd, even, odd, q, 0, size, 0b00001), // SQADD
            (true, true) => self.emit_simd_three_same(rd, even, odd, q, 0, size, 0b00101),  // SQSUB
            (false, false) => unreachable!(),
        }
        self.emit_simd_scratch_restore(&[even, odd]);
        Ok(())
    }
}
