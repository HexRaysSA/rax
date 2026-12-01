//! AVX10.1 and AVX10.2 instruction lowering.
//!
//! This module lowers SMIR operations to EVEX-encoded AVX10 machine code.

use crate::smir::ir::ops::OpKind;
use crate::smir::ir::types::*;
use crate::smir::lower::{CodeBuffer, LowerError};

mod ops_fp;
mod ops_int;
mod saturating_convert;
mod sw_bridge;
mod sw_bridge_codec;
pub use sw_bridge::X86HostVectorCaps;
pub(crate) use sw_bridge::{x86_avx10_sw_bridge_active_on_host, x86_avx10_sw_bridge_eligible};
#[cfg(test)]
mod tests_part1;
#[cfg(test)]
mod tests_part2;
#[cfg(test)]
mod tests_part3;

/// Result type for AVX10 lowering operations
pub type Avx10LowerResult<T> = Result<T, LowerError>;

// ============================================================================
// EVEX Encoder
// ============================================================================

/// EVEX instruction encoder
pub struct EvexEncoder<'a> {
    code: &'a mut CodeBuffer,
}

impl<'a> EvexEncoder<'a> {
    pub fn new(code: &'a mut CodeBuffer) -> Self {
        Self { code }
    }

    /// Encode EVEX prefix
    ///
    /// EVEX format:
    /// P0: 62h
    /// P1: R X B R' 0 m m m
    /// P2: W v v v v 1 p p
    /// P3: z L' L b V' a a a
    pub fn emit_evex(
        &mut self,
        map: u8, // 1=0F, 2=0F38, 3=0F3A, 5=MAP5
        pp: u8,  // 0=none, 1=66, 2=F3, 3=F2
        w: bool,
        vl: VecWidth,
        dst: u8,  // destination register (0-31)
        src1: u8, // vvvv source register (0-31)
        src2: u8, // r/m source register (0-31)
        mask: u8, // opmask k0-k7
        zeroing: bool,
    ) {
        self.emit_evex_with_b(map, pp, w, vl, dst, src1, src2, mask, zeroing, false, None);
    }

    /// Encode an EVEX prefix with an explicit EVEX.b bit and optional L'L
    /// override. This is used for register-only SAE/embedded-rounding forms;
    /// ordinary callers retain b=0 and vector-length-derived L'L through
    /// [`Self::emit_evex`].
    pub fn emit_evex_with_b(
        &mut self,
        map: u8,
        pp: u8,
        w: bool,
        vl: VecWidth,
        dst: u8,
        src1: u8,
        src2: u8,
        mask: u8,
        zeroing: bool,
        b_bit: bool,
        ll_override: Option<u8>,
    ) {
        // Extract register bits
        let r = (dst >> 3) & 1; // bit 3 of dst
        let r_prime = (dst >> 4) & 1; // bit 4 of dst
        let x = (src2 >> 4) & 1; // bit 4 of src2 (index)
        let b = (src2 >> 3) & 1; // bit 3 of src2
        let vvvv = src1 & 0x0F;
        let v_prime = (src1 >> 4) & 1;

        let ll = ll_override.unwrap_or(match vl {
            VecWidth::V128 => 0,
            VecWidth::V256 => 1,
            VecWidth::V512 => 2,
            VecWidth::V64 => 0,
        });
        debug_assert!(ll < 4);

        // Build P0
        self.code.emit_u8(0x62);

        // Build P1: ~R ~X ~B ~R' 0 mmm
        let p1 =
            ((r ^ 1) << 7) | ((x ^ 1) << 6) | ((b ^ 1) << 5) | ((r_prime ^ 1) << 4) | (map & 0x07);
        self.code.emit_u8(p1);

        // Build P2: W ~vvvv 1 pp
        let vvvv_inv = (!vvvv) & 0x0F;
        let p2 = ((w as u8) << 7) | (vvvv_inv << 3) | 0x04 | (pp & 0x03);
        self.code.emit_u8(p2);

        // Build P3: z L'L b ~V' aaa
        let p3 = ((zeroing as u8) << 7)
            | (ll << 5)
            | ((b_bit as u8) << 4)
            | ((v_prime ^ 1) << 3)
            | (mask & 0x07);
        self.code.emit_u8(p3);
    }

    /// Emit opcode byte
    pub fn emit_opcode(&mut self, opcode: u8) {
        self.code.emit_u8(opcode);
    }

    /// Emit immediate byte
    pub fn emit_imm8(&mut self, imm: u8) {
        self.code.emit_u8(imm);
    }

    /// Emit ModR/M byte for register-register operation
    pub fn emit_modrm_rr(&mut self, reg: u8, rm: u8) {
        let modrm = 0xC0 | ((reg & 0x07) << 3) | (rm & 0x07);
        self.code.emit_u8(modrm);
    }

    /// Emit ModR/M and optional SIB for memory operand
    pub fn emit_modrm_mem(&mut self, reg: u8, base: u8, disp: i32) {
        let reg_bits = reg & 0x07;
        let base_bits = base & 0x07;

        // Determine mod bits based on displacement
        let (mod_bits, disp_bytes) = if disp == 0 && base_bits != 5 {
            (0, 0)
        } else if disp >= -128 && disp <= 127 {
            (1, 1)
        } else {
            (2, 4)
        };

        // Check if SIB is needed (RSP/R12 as base)
        if base_bits == 4 {
            self.code.emit_u8((mod_bits << 6) | (reg_bits << 3) | 4);
            self.code.emit_u8(0x24); // SIB: scale=0, index=RSP(4), base=RSP(4)
        } else {
            self.code
                .emit_u8((mod_bits << 6) | (reg_bits << 3) | base_bits);
        }

        // Emit displacement
        match disp_bytes {
            1 => self.code.emit_i8(disp as i8),
            4 => self.code.emit_i32(disp),
            _ => {}
        }
    }
}

// ============================================================================
// AVX10 Lowerer
// ============================================================================

/// AVX10 instruction lowerer
pub struct Avx10Lowerer;

impl Avx10Lowerer {
    pub fn new() -> Self {
        Self
    }

    /// Try to lower an SMIR operation to AVX10 machine code
    /// Returns None if not an AVX10 operation
    pub fn try_lower(&self, op: &OpKind, code: &mut CodeBuffer) -> Option<Avx10LowerResult<()>> {
        match op {
            // AVX10.1 VNNI
            OpKind::VDotProduct {
                dst,
                acc,
                src1,
                src2,
                mask,
                src_elem,
                acc_elem,
                width,
                src1_unsigned,
                saturate,
                zeroing,
                ..
            } => Some(self.lower_vdotproduct(
                code,
                dst,
                acc,
                src1,
                src2,
                mask.as_ref(),
                *src_elem,
                *acc_elem,
                *width,
                *src1_unsigned,
                *saturate,
                *zeroing,
            )),

            // AVX10.1 IFMA
            OpKind::VMultiplyAdd52 {
                dst,
                acc,
                src1,
                src2,
                mask,
                width,
                high,
                zeroing,
            } => Some(self.lower_vpmadd52(
                code,
                dst,
                acc,
                src1,
                src2,
                mask.as_ref(),
                *width,
                *high,
                *zeroing,
            )),

            // AVX10.1 VPOPCNT
            OpKind::VPopcnt {
                dst,
                src,
                mask,
                elem,
                width,
                zeroing,
            } => Some(self.lower_vpopcnt(code, dst, src, mask.as_ref(), *elem, *width, *zeroing)),

            // AVX-512 conflict detection
            OpKind::VConflict {
                dst,
                src,
                mask,
                elem,
                width,
                zeroing,
            } => {
                Some(self.lower_vpconflict(code, dst, src, mask.as_ref(), *elem, *width, *zeroing))
            }

            // AVX-512 leading-zero count
            OpKind::VLeadingZeros {
                dst,
                src,
                mask,
                elem,
                width,
                zeroing,
            } => Some(self.lower_vplzcnt(code, dst, src, mask.as_ref(), *elem, *width, *zeroing)),

            // AVX10.1 VBMI permute
            OpKind::VPermute {
                dst,
                src1,
                src2,
                indices,
                elem,
                width,
                overwrite_table,
            } => Some(self.lower_vpermute(
                code,
                dst,
                src1,
                src2,
                indices,
                *elem,
                *width,
                *overwrite_table,
            )),

            OpKind::X86PermuteBytesWords {
                dst,
                table1,
                table2,
                indices,
                mask,
                elem,
                width,
                overwrite_table,
                zeroing,
            } => Some(self.lower_x86_permute_bytes_words(
                code,
                dst,
                table1,
                table2.as_ref(),
                indices,
                mask.as_ref(),
                *elem,
                *width,
                *overwrite_table,
                *zeroing,
            )),

            // AVX10.1 BITALG
            OpKind::VShuffleBitQM {
                dst,
                src,
                indices,
                mask,
                width,
            } => Some(self.lower_vpshufbitqmb(code, dst, src, indices, mask.as_ref(), *width)),

            OpKind::VCompress {
                dst,
                src,
                mask,
                elem,
                width,
                zeroing,
            } => Some(self.lower_compress_expand(
                code,
                dst,
                src,
                mask.as_ref(),
                *elem,
                *width,
                *zeroing,
                true,
            )),
            OpKind::VExpand {
                dst,
                src,
                mask,
                elem,
                width,
                zeroing,
            } => Some(self.lower_compress_expand(
                code,
                dst,
                src,
                mask.as_ref(),
                *elem,
                *width,
                *zeroing,
                false,
            )),

            OpKind::X86NarrowInt {
                dst,
                src,
                mask,
                src_elem,
                dst_elem,
                width,
                mode,
                zeroing,
            } => Some(self.lower_x86_narrow_int(
                code,
                dst,
                src,
                mask.as_ref(),
                *src_elem,
                *dst_elem,
                *width,
                *mode,
                *zeroing,
            )),

            OpKind::X86Aes {
                dst,
                src1,
                src2,
                width,
                op,
                imm,
            } => Some(self.lower_x86_aes(code, dst, src1, src2.as_ref(), *width, *op, *imm)),

            OpKind::X86Sha512Msg1 { dst, src } => {
                Some(self.lower_x86_sha512(code, 0xCC, dst, None, src))
            }
            OpKind::X86Sha512Msg2 { dst, src } => {
                Some(self.lower_x86_sha512(code, 0xCD, dst, None, src))
            }
            OpKind::X86Sha512Rounds2 { dst, state, wk } => {
                Some(self.lower_x86_sha512(code, 0xCB, dst, Some(state), wk))
            }

            OpKind::X86Sm3Msg1 { dst, src1, src2 } => {
                Some(self.lower_x86_sm3(code, 2, 0, 0xDA, dst, src1, src2, None))
            }
            OpKind::X86Sm3Msg2 { dst, src1, src2 } => {
                Some(self.lower_x86_sm3(code, 2, 1, 0xDA, dst, src1, src2, None))
            }
            OpKind::X86Sm3Rounds2 {
                dst,
                state,
                words,
                imm,
            } => Some(self.lower_x86_sm3(code, 3, 1, 0xDE, dst, state, words, Some(*imm))),

            OpKind::X86Sm4 {
                dst,
                src1,
                src2,
                width,
                key_schedule,
            } => Some(self.lower_x86_sm4(code, dst, src1, src2, *width, *key_schedule)),

            OpKind::X86PackedShiftImm {
                dst,
                src,
                width,
                elem,
                shift,
                amount,
                byte_lane,
            } => Some(self.lower_x86_packed_shift_imm(
                code, dst, src, *width, *elem, *shift, *amount, *byte_lane,
            )),
            OpKind::X86PackedShift {
                dst,
                src,
                count,
                width,
                elem,
                shift,
            } => Some(self.lower_x86_packed_shift(code, dst, src, count, *width, *elem, *shift)),

            // AVX10.1 BF16
            OpKind::VDotProductBF16 {
                dst,
                acc,
                src1,
                src2,
                mask,
                width,
                zeroing,
            } => Some(self.lower_vdpbf16ps(
                code,
                dst,
                acc,
                src1,
                src2,
                mask.as_ref(),
                *width,
                *zeroing,
            )),

            OpKind::VCvtFP32ToBF16 {
                dst,
                src1,
                src2,
                mask,
                width,
                zeroing,
            } => Some(self.lower_vcvtfp32tobf16(
                code,
                dst,
                src1,
                src2.as_ref(),
                mask.as_ref(),
                *width,
                *zeroing,
            )),

            OpKind::VCvtBF16ToFP32 { dst, src, width } => {
                Some(self.lower_vcvtbf16tofp32(code, dst, src, *width))
            }

            // AVX10.1 FP16
            OpKind::VFP16Arith {
                dst,
                src1,
                src2,
                mask,
                op,
                round,
                width,
                lanes,
                zeroing,
            } => {
                if u32::from(*lanes) != width.lanes(VecElementType::F16) {
                    Some(Err(LowerError::UnsupportedOperation(
                        "partial-lane FP16 arithmetic requires exact source replay".to_string(),
                    )))
                } else {
                    Some(self.lower_vfp16_arith(
                        code,
                        dst,
                        src1,
                        src2,
                        mask.as_ref(),
                        *op,
                        *round,
                        *width,
                        *zeroing,
                    ))
                }
            }

            // AVX10.2 scalar saturation conversions
            OpKind::X86ScalarFpToIntSat {
                dst,
                src,
                elem,
                int_width,
                signed,
                suppress_exceptions,
            } => Some(self.lower_x86_scalar_fp_to_int_sat(
                code,
                dst,
                src,
                *elem,
                *int_width,
                *signed,
                *suppress_exceptions,
            )),

            // AVX10.2 packed saturation conversions
            OpKind::VCvtFpToIntSat {
                dst,
                src,
                mask,
                fp_elem: fp_format,
                int_elem,
                width,
                signed,
                truncate,
                round,
                zeroing,
                suppress_exceptions,
            } => Some(self.lower_vcvt_fp_to_int_sat(
                code,
                dst,
                src,
                mask.as_ref(),
                *fp_format,
                *int_elem,
                *width,
                *signed,
                *truncate,
                *round,
                *zeroing,
                *suppress_exceptions,
            )),

            // AVX10.2 VMINMAX
            OpKind::VMinMax {
                dst,
                src1,
                src2,
                mask,
                elem,
                width,
                imm,
                zeroing,
                scalar,
                suppress_exceptions,
            } => Some(self.lower_vminmax(
                code,
                dst,
                src1,
                src2,
                mask.as_ref(),
                *elem,
                *width,
                *imm,
                *zeroing,
                *scalar,
                *suppress_exceptions,
            )),

            OpKind::X86PackedShiftVariable {
                dst,
                src,
                count,
                mask,
                width,
                elem,
                shift,
                zeroing,
            } => Some(self.lower_packed_shift_variable(
                code,
                dst,
                src,
                count,
                mask.as_ref(),
                *width,
                *elem,
                *shift,
                *zeroing,
            )),

            OpKind::X86PackedRotate {
                dst,
                src,
                count,
                mask,
                amount,
                width,
                elem,
                left,
                zeroing,
            } => Some(self.lower_packed_rotate(
                code,
                dst,
                src,
                count.as_ref(),
                mask.as_ref(),
                *amount,
                *width,
                *elem,
                *left,
                *zeroing,
            )),

            OpKind::X86TernaryLogic {
                dst,
                src1,
                src2,
                src3,
                mask,
                imm,
                width,
                elem,
                zeroing,
            } => Some(self.lower_ternary_logic(
                code,
                dst,
                src1,
                src2,
                src3,
                mask.as_ref(),
                *imm,
                *width,
                *elem,
                *zeroing,
            )),

            OpKind::X86PackedFunnelShift {
                dst,
                src,
                fill,
                count,
                mask,
                amount,
                width,
                elem,
                left,
                zeroing,
            } => Some(self.lower_packed_funnel_shift(
                code,
                dst,
                src,
                fill,
                count.as_ref(),
                mask.as_ref(),
                *amount,
                *width,
                *elem,
                *left,
                *zeroing,
            )),

            OpKind::X86MultiShiftQB {
                dst,
                control,
                source,
                mask,
                width,
                zeroing,
            } => Some(self.lower_multishift_qb(
                code,
                dst,
                control,
                source,
                mask.as_ref(),
                *width,
                *zeroing,
            )),

            // AVX10.2 VMPSADBW
            OpKind::VMpsadbw {
                dst,
                src1,
                src2,
                mask,
                width,
                imm,
                zeroing,
            } => Some(self.lower_vmpsadbw(
                code,
                dst,
                src1,
                src2,
                mask.as_ref(),
                *width,
                *imm,
                *zeroing,
            )),

            // AVX10.2 Media acceleration
            OpKind::VDotProductExt {
                dst,
                acc,
                src1,
                src2,
                mask,
                src_elem,
                acc_elem,
                width,
                src1_signed,
                src2_signed,
                saturate,
                zeroing,
            } => Some(self.lower_vdotproduct_ext(
                code,
                dst,
                acc,
                src1,
                src2,
                mask.as_ref(),
                *src_elem,
                *acc_elem,
                *width,
                *src1_signed,
                *src2_signed,
                *saturate,
                *zeroing,
            )),

            _ => None,
        }
    }

    fn emit_vex_rr(
        code: &mut CodeBuffer,
        map: u8,
        pp: u8,
        width: VecWidth,
        dst: u8,
        src1: u8,
        src2: u8,
        opcode: u8,
        immediate: Option<u8>,
    ) {
        debug_assert!(matches!(width, VecWidth::V128 | VecWidth::V256));
        debug_assert!(dst <= 15 && src1 <= 15 && src2 <= 15);
        let r_inv = ((dst >> 3) & 1) ^ 1;
        let b_inv = ((src2 >> 3) & 1) ^ 1;
        let l = u8::from(width == VecWidth::V256);
        if map == 1 && src2 < 8 {
            code.emit_u8(0xC5);
            code.emit_u8((r_inv << 7) | ((!src1 & 0x0F) << 3) | (l << 2) | (pp & 3));
        } else {
            code.emit_u8(0xC4);
            code.emit_u8((r_inv << 7) | (1 << 6) | (b_inv << 5) | map);
            code.emit_u8(((!src1 & 0x0F) << 3) | (l << 2) | (pp & 3));
        }
        code.emit_u8(opcode);
        code.emit_u8(0xC0 | ((dst & 7) << 3) | (src2 & 7));
        if let Some(immediate) = immediate {
            code.emit_u8(immediate);
        }
    }

    // ========================================================================
    // BF16 Instructions
    // ========================================================================

    // ========================================================================
    // Helpers
    // ========================================================================

    fn vreg_to_zmm(&self, vreg: &VReg) -> Avx10LowerResult<u8> {
        match vreg {
            VReg::Arch(ArchReg::X86(X86Reg::Zmm(n))) => Ok(*n),
            VReg::Arch(ArchReg::X86(X86Reg::Ymm(n))) => Ok(*n),
            VReg::Arch(ArchReg::X86(X86Reg::Xmm(n))) => Ok(*n),
            _ => Err(LowerError::InvalidRegister(format!("{:?}", vreg))),
        }
    }

    fn vreg_to_k(&self, vreg: &VReg) -> Avx10LowerResult<u8> {
        match vreg {
            VReg::Arch(ArchReg::X86(X86Reg::K(n))) => Ok(*n),
            _ => Err(LowerError::InvalidRegister(format!("{:?}", vreg))),
        }
    }

    fn vreg_to_gpr(&self, vreg: &VReg) -> Avx10LowerResult<u8> {
        match vreg {
            VReg::Arch(ArchReg::X86(reg)) => reg
                .gpr_index()
                .filter(|index| *index < 32)
                .ok_or_else(|| LowerError::InvalidRegister(format!("{vreg:?}"))),
            _ => Err(LowerError::InvalidRegister(format!("{vreg:?}"))),
        }
    }
}

impl Default for Avx10Lowerer {
    fn default() -> Self {
        Self::new()
    }
}
