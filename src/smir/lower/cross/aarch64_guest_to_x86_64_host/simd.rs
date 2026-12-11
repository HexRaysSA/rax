//! NEON / AdvSIMD lowering for `Aarch64X86_64Lowerer`.
//!
//! Emits baseline x86-64 SSE2 inline for bit-exact integer/bitwise operations
//! (`VMov`, `VAnd`, `VAndNot`, `VOr`, `VXor`, `VBitSelect`, integer `VAdd`/`VSub`)
//! and direct slot accesses for `VInsertLane`/`VExtractLane`/`VBroadcast`.
//! Floating-point NEON, saturating (`FPSR.QC`), long/narrow, table lookup,
//! reductions, permutes, shifts, and comparisons route through
//! `Aarch64GuestRegs::simd_op_fn` using a 64-byte stack `A64SimdOpArgs` block.

use crate::smir::ir::ops::OpKind;
use crate::smir::ir::types::{
    ArchReg, ArmReg, DispSize, OpWidth, ShiftOp, SignExtend, SrcOperand, VReg, VecCmpCond,
    VecElementType, VecWidth,
};
use crate::smir::lower::LowerError;
use crate::smir::lower::cross::aarch64_x86_abi::{
    A64SimdOpCode, encode_shift_op, encode_vec_cmp, encode_vec_permute, encode_vec_reduce,
    encode_vec_unary, encode_vlane_op, pack_arm_long, pack_arm_narrow, pack_arm_saturating,
    pack_simd_meta,
};
use crate::smir::lower::regalloc::PhysReg;
use crate::smir::lower::x86_64::{X86Cond, X86Emitter};

use super::{A64_SIMD_OP_FN_OFFSET, ACC, ADDR, Aarch64X86_64Lowerer, B0, B3, HI, RHS, STATE};

impl Aarch64X86_64Lowerer {
    fn check_vec_extent(elem: VecElementType, lanes: u8) -> Result<bool, LowerError> {
        let total = usize::from(lanes) * (elem.bytes() as usize);
        if total == 0 || total > 16 {
            return Err(LowerError::UnsupportedOp {
                op: format!("AArch64 vector extent elem={elem:?} lanes={lanes}"),
            });
        }
        Ok(total <= 8)
    }

    fn check_vec_width(width: VecWidth) -> Result<bool, LowerError> {
        match width {
            VecWidth::V64 => Ok(true),
            VecWidth::V128 => Ok(false),
            other => Err(LowerError::UnsupportedOp {
                op: format!("AArch64 vector width {other:?}"),
            }),
        }
    }

    fn elem_op_width(elem: VecElementType) -> OpWidth {
        match elem.bytes() {
            1 => OpWidth::W8,
            2 => OpWidth::W16,
            4 => OpWidth::W32,
            _ => OpWidth::W64,
        }
    }

    /// Invoke `simd_op_fn(state: RDI, args: RSI, op_code: RDX, arg0: RCX, arg1: R8) -> ok`.
    /// `args` is a 64-byte stack `A64SimdOpArgs { dst, src1, src2, src3 }`.
    #[allow(clippy::too_many_arguments)]
    fn emit_simd_helper(
        &mut self,
        guest_pc: u64,
        op_code: A64SimdOpCode,
        arg0: u64,
        arg1_reg: Option<PhysReg>,
        arg1_imm: u64,
        dst: VReg,
        read_old_dst: bool,
        src1: VReg,
        src2: Option<VReg>,
        src3: Option<VReg>,
    ) -> Result<(), LowerError> {
        // Reserve 64-byte stack args block (RSP stays 16-byte aligned).
        // If `arg1_reg` is passed in `B0`, keep `B0` untouched while copying
        // vector operands (copy helpers only touch ACC).
        {
            let mut e = X86Emitter::new(&mut self.code);
            e.emit_sub_ri(PhysReg::Rsp, 64, OpWidth::W64);
        }
        if read_old_dst {
            self.copy_vec_to_rsp_slot(dst, 0)?;
        }
        self.copy_vec_to_rsp_slot(src1, 16)?;
        if let Some(s2) = src2 {
            self.copy_vec_to_rsp_slot(s2, 32)?;
        }
        if let Some(s3) = src3 {
            self.copy_vec_to_rsp_slot(s3, 48)?;
        }

        {
            let mut e = X86Emitter::new(&mut self.code);
            e.emit_mov_rm(B3, STATE, A64_SIMD_OP_FN_OFFSET, OpWidth::W64);
            e.emit_test_rr(B3, B3, OpWidth::W64);
        }
        let null_fn = self.emit_jcc_placeholder(X86Cond::E);

        if let Some(reg) = arg1_reg {
            if reg != B0 {
                let mut e = X86Emitter::new(&mut self.code);
                e.emit_mov_rr(B0, reg, OpWidth::W64);
            }
        } else {
            self.emit_mov_imm(B0, arg1_imm as i64, OpWidth::W64);
        }
        self.emit_mov_imm(RHS, arg0 as i64, OpWidth::W64);
        {
            let mut e = X86Emitter::new(&mut self.code);
            e.emit_mov_rr(ADDR, PhysReg::Rsp, OpWidth::W64);
            e.emit_mov_ri(HI, op_code as u64 as i64, OpWidth::W64);
        }
        self.emit_state_helper_call(B3, false);
        {
            let mut e = X86Emitter::new(&mut self.code);
            e.emit_test_rr(ACC, ACC, OpWidth::W64);
        }
        let ok = self.emit_jcc_placeholder(X86Cond::Ne);
        self.patch_rel32_to_current(null_fn)?;
        self.emit_fault_bail(guest_pc);
        self.patch_rel32_to_current(ok)?;

        self.copy_rsp_slot_to_vec(0, dst)?;
        let mut e = X86Emitter::new(&mut self.code);
        e.emit_add_ri(PhysReg::Rsp, 64, OpWidth::W64);
        Ok(())
    }

    pub(super) fn lower_simd_op(&mut self, guest_pc: u64, kind: &OpKind) -> Result<(), LowerError> {
        match kind {
            // ----------------------------------------------------------------
            // Native baseline SSE2 bitwise & move ops (zero MXCSR mutation)
            // ----------------------------------------------------------------
            OpKind::VMov { dst, src, width } => {
                let clear_hi = Self::check_vec_width(*width)?;
                self.load_vec_to_xmm(*src, PhysReg::Xmm(0))?;
                self.store_xmm_to_vec(*dst, PhysReg::Xmm(0), clear_hi)
            }
            OpKind::VAnd {
                dst,
                src1,
                src2,
                width,
            }
            | OpKind::VAndNot {
                dst,
                src1,
                src2,
                width,
            }
            | OpKind::VOr {
                dst,
                src1,
                src2,
                width,
            }
            | OpKind::VXor {
                dst,
                src1,
                src2,
                width,
            } => {
                let clear_hi = Self::check_vec_width(*width)?;
                self.load_vec_to_xmm(*src1, PhysReg::Xmm(0))?;
                self.load_vec_to_xmm(*src2, PhysReg::Xmm(1))?;
                let opcode = match kind {
                    OpKind::VAnd { .. } => 0xDB,    // pand
                    OpKind::VAndNot { .. } => 0xDF, // pandn (~dst & src)
                    OpKind::VOr { .. } => 0xEB,     // por
                    OpKind::VXor { .. } => 0xEF,    // pxor
                    _ => unreachable!(),
                };
                {
                    let mut e = X86Emitter::new(&mut self.code);
                    e.emit_sse_mov_rr(Some(0x66), opcode, PhysReg::Xmm(0), PhysReg::Xmm(1));
                }
                self.store_xmm_to_vec(*dst, PhysReg::Xmm(0), clear_hi)
            }
            OpKind::VBitSelect {
                dst,
                mask,
                src_true,
                src_false,
                width,
            } => {
                let clear_hi = Self::check_vec_width(*width)?;
                self.load_vec_to_xmm(*mask, PhysReg::Xmm(0))?;
                self.load_vec_to_xmm(*src_true, PhysReg::Xmm(1))?;
                self.load_vec_to_xmm(*src_false, PhysReg::Xmm(2))?;
                {
                    let mut e = X86Emitter::new(&mut self.code);
                    // xmm1 = src_true & mask
                    e.emit_sse_mov_rr(Some(0x66), 0xDB, PhysReg::Xmm(1), PhysReg::Xmm(0));
                    // xmm0 = !mask & src_false
                    e.emit_sse_mov_rr(Some(0x66), 0xDF, PhysReg::Xmm(0), PhysReg::Xmm(2));
                    // xmm0 |= xmm1
                    e.emit_sse_mov_rr(Some(0x66), 0xEB, PhysReg::Xmm(0), PhysReg::Xmm(1));
                }
                self.store_xmm_to_vec(*dst, PhysReg::Xmm(0), clear_hi)
            }

            // ----------------------------------------------------------------
            // Integer VAdd / VSub inline via SSE2; FP VAdd / VSub via helper
            // ----------------------------------------------------------------
            OpKind::VAdd {
                dst,
                src1,
                src2,
                elem,
                lanes,
            }
            | OpKind::VSub {
                dst,
                src1,
                src2,
                elem,
                lanes,
            } if !elem.is_float() => {
                let is_add = matches!(kind, OpKind::VAdd { .. });
                let total_bytes = usize::from(*lanes) * (elem.bytes() as usize);
                if total_bytes == 8 || total_bytes == 16 {
                    let opcode = match (is_add, elem) {
                        (true, VecElementType::I8) => 0xFC,
                        (true, VecElementType::I16) => 0xFD,
                        (true, VecElementType::I32) => 0xFE,
                        (true, VecElementType::I64) => 0xD4,
                        (false, VecElementType::I8) => 0xF8,
                        (false, VecElementType::I16) => 0xF9,
                        (false, VecElementType::I32) => 0xFA,
                        (false, VecElementType::I64) => 0xFB,
                        _ => unreachable!(),
                    };
                    self.load_vec_to_xmm(*src1, PhysReg::Xmm(0))?;
                    self.load_vec_to_xmm(*src2, PhysReg::Xmm(1))?;
                    {
                        let mut e = X86Emitter::new(&mut self.code);
                        e.emit_sse_mov_rr(Some(0x66), opcode, PhysReg::Xmm(0), PhysReg::Xmm(1));
                    }
                    self.store_xmm_to_vec(*dst, PhysReg::Xmm(0), total_bytes == 8)
                } else {
                    Self::check_vec_extent(*elem, *lanes)?;
                    let op = if is_add {
                        A64SimdOpCode::VAdd
                    } else {
                        A64SimdOpCode::VSub
                    };
                    let arg0 = pack_simd_meta(*elem, *lanes, 0, 0, 0);
                    self.emit_simd_helper(
                        guest_pc,
                        op,
                        arg0,
                        None,
                        0,
                        *dst,
                        false,
                        *src1,
                        Some(*src2),
                        None,
                    )
                }
            }

            // ----------------------------------------------------------------
            // Direct-slot lane insert / extract / broadcast
            // ----------------------------------------------------------------
            OpKind::VBroadcast {
                dst,
                scalar,
                elem,
                lanes,
            } => {
                Self::check_vec_extent(*elem, *lanes)?;
                if matches!(dst, VReg::Imm(_)) {
                    return Ok(());
                }
                let (base, disp) = self.vec_storage(*dst)?;
                let op_w = Self::elem_op_width(*elem);
                let elem_bytes = elem.bytes() as i32;
                self.load_vreg_to(*scalar, ACC, op_w)?;
                {
                    let mut e = X86Emitter::new(&mut self.code);
                    // Zero the full 16-byte slot first so inactive upper lanes are 0.
                    e.emit_mov_mi_disp(base, disp, DispSize::Auto, 0, OpWidth::W64);
                    e.emit_mov_mi_disp(base, disp + 8, DispSize::Auto, 0, OpWidth::W64);
                    for lane in 0..i32::from(*lanes) {
                        e.emit_mov_mr(base, disp + lane * elem_bytes, ACC, op_w);
                    }
                }
                Ok(())
            }
            OpKind::VInsertLane {
                dst,
                vec,
                scalar,
                lane,
                elem,
            } => {
                let elem_bytes = elem.bytes() as i32;
                let off_in_vec = i32::from(*lane) * elem_bytes;
                if off_in_vec + elem_bytes > 16 {
                    return Err(LowerError::InvalidOperand {
                        op: "VInsertLane".into(),
                        operand: format!("lane {lane} out of bounds for {elem:?}"),
                    });
                }
                if *dst != *vec {
                    self.load_vec_to_xmm(*vec, PhysReg::Xmm(0))?;
                    self.store_xmm_to_vec(*dst, PhysReg::Xmm(0), false)?;
                }
                if matches!(dst, VReg::Imm(_)) {
                    return Ok(());
                }
                let (base, disp) = self.vec_storage(*dst)?;
                let op_w = Self::elem_op_width(*elem);
                self.load_vreg_to(*scalar, ACC, op_w)?;
                let mut e = X86Emitter::new(&mut self.code);
                e.emit_mov_mr(base, disp + off_in_vec, ACC, op_w);
                Ok(())
            }
            OpKind::VExtractLane {
                dst,
                vec,
                lane,
                elem,
                sign,
            } => {
                let elem_bytes = elem.bytes() as i32;
                let off_in_vec = i32::from(*lane) * elem_bytes;
                if off_in_vec + elem_bytes > 16 {
                    return Err(LowerError::InvalidOperand {
                        op: "VExtractLane".into(),
                        operand: format!("lane {lane} out of bounds for {elem:?}"),
                    });
                }
                let (base, disp) = self.vec_storage(*vec)?;
                let op_w = Self::elem_op_width(*elem);
                let signed = matches!(sign, SignExtend::Sign);
                {
                    let mut e = X86Emitter::new(&mut self.code);
                    match (op_w, signed) {
                        (OpWidth::W8 | OpWidth::W16, false) => e.emit_movzx_rm_disp(
                            ACC,
                            base,
                            disp + off_in_vec,
                            DispSize::Auto,
                            op_w,
                            OpWidth::W64,
                        ),
                        (OpWidth::W8 | OpWidth::W16 | OpWidth::W32, true) => e.emit_movsx_rm_disp(
                            ACC,
                            base,
                            disp + off_in_vec,
                            DispSize::Auto,
                            op_w,
                            OpWidth::W64,
                        ),
                        (OpWidth::W32, false) => {
                            e.emit_mov_rm(ACC, base, disp + off_in_vec, OpWidth::W32)
                        }
                        _ => e.emit_mov_rm(ACC, base, disp + off_in_vec, OpWidth::W64),
                    }
                }
                self.store_reg_to(*dst, ACC, OpWidth::W64)
            }

            // ----------------------------------------------------------------
            // Selective inline baseline SSE2 integer VMul / VMin / VMax / VCmp / VShift
            // (zero MXCSR mutation; exotic shapes/widths fall through to helper)
            // ----------------------------------------------------------------
            OpKind::VMul {
                dst,
                src1,
                src2,
                elem: VecElementType::I16,
                lanes,
            } if matches!(usize::from(*lanes) * 2, 8 | 16) => {
                let clear_hi = usize::from(*lanes) * 2 == 8;
                self.load_vec_to_xmm(*src1, PhysReg::Xmm(0))?;
                self.load_vec_to_xmm(*src2, PhysReg::Xmm(1))?;
                {
                    let mut e = X86Emitter::new(&mut self.code);
                    // pmullw xmm0, xmm1 (66 0F D5)
                    e.emit_sse_mov_rr(Some(0x66), 0xD5, PhysReg::Xmm(0), PhysReg::Xmm(1));
                }
                self.store_xmm_to_vec(*dst, PhysReg::Xmm(0), clear_hi)
            }
            OpKind::VMax {
                dst,
                src1,
                src2,
                elem: VecElementType::I16,
                lanes,
            } if matches!(usize::from(*lanes) * 2, 8 | 16) => {
                let clear_hi = usize::from(*lanes) * 2 == 8;
                self.load_vec_to_xmm(*src1, PhysReg::Xmm(0))?;
                self.load_vec_to_xmm(*src2, PhysReg::Xmm(1))?;
                {
                    let mut e = X86Emitter::new(&mut self.code);
                    // pmaxsw xmm0, xmm1 (66 0F EE)
                    e.emit_sse_mov_rr(Some(0x66), 0xEE, PhysReg::Xmm(0), PhysReg::Xmm(1));
                }
                self.store_xmm_to_vec(*dst, PhysReg::Xmm(0), clear_hi)
            }
            OpKind::VMin {
                dst,
                src1,
                src2,
                elem,
                lanes,
                signed,
            } if ((*elem == VecElementType::I8 && !*signed)
                || (*elem == VecElementType::I16 && *signed))
                && matches!(usize::from(*lanes) * (elem.bytes() as usize), 8 | 16) =>
            {
                let clear_hi = usize::from(*lanes) * (elem.bytes() as usize) == 8;
                let opcode = if *elem == VecElementType::I8 {
                    0xDA
                } else {
                    0xEA
                };
                self.load_vec_to_xmm(*src1, PhysReg::Xmm(0))?;
                self.load_vec_to_xmm(*src2, PhysReg::Xmm(1))?;
                {
                    let mut e = X86Emitter::new(&mut self.code);
                    e.emit_sse_mov_rr(Some(0x66), opcode, PhysReg::Xmm(0), PhysReg::Xmm(1));
                }
                self.store_xmm_to_vec(*dst, PhysReg::Xmm(0), clear_hi)
            }
            OpKind::VCmp {
                dst,
                src1,
                src2,
                cond: cond @ (VecCmpCond::Eq | VecCmpCond::Gt | VecCmpCond::Lt),
                elem: elem @ (VecElementType::I8 | VecElementType::I16 | VecElementType::I32),
                lanes,
            } if matches!(usize::from(*lanes) * (elem.bytes() as usize), 8 | 16) => {
                let clear_hi = usize::from(*lanes) * (elem.bytes() as usize) == 8;
                let opcode = match (cond, elem) {
                    (VecCmpCond::Eq, VecElementType::I8) => 0x74,
                    (VecCmpCond::Eq, VecElementType::I16) => 0x75,
                    (VecCmpCond::Eq, VecElementType::I32) => 0x76,
                    (VecCmpCond::Gt | VecCmpCond::Lt, VecElementType::I8) => 0x64,
                    (VecCmpCond::Gt | VecCmpCond::Lt, VecElementType::I16) => 0x65,
                    (VecCmpCond::Gt | VecCmpCond::Lt, VecElementType::I32) => 0x66,
                    _ => unreachable!(),
                };
                if *cond == VecCmpCond::Lt {
                    // src1 < src2  <=>  src2 > src1
                    self.load_vec_to_xmm(*src2, PhysReg::Xmm(0))?;
                    self.load_vec_to_xmm(*src1, PhysReg::Xmm(1))?;
                } else {
                    self.load_vec_to_xmm(*src1, PhysReg::Xmm(0))?;
                    self.load_vec_to_xmm(*src2, PhysReg::Xmm(1))?;
                }
                {
                    let mut e = X86Emitter::new(&mut self.code);
                    e.emit_sse_mov_rr(Some(0x66), opcode, PhysReg::Xmm(0), PhysReg::Xmm(1));
                }
                self.store_xmm_to_vec(*dst, PhysReg::Xmm(0), clear_hi)
            }
            OpKind::VShift {
                dst,
                src,
                amount: SrcOperand::Imm(amt) | SrcOperand::Imm64(amt),
                shift: shift @ (ShiftOp::Lsl | ShiftOp::Lsr | ShiftOp::Asr),
                elem: elem @ (VecElementType::I16 | VecElementType::I32 | VecElementType::I64),
                lanes,
            } if !(*shift == ShiftOp::Asr && *elem == VecElementType::I64)
                && *amt >= 0
                && (*amt as u32) < (elem.bytes() as u32) * 8
                && matches!(usize::from(*lanes) * (elem.bytes() as usize), 8 | 16) =>
            {
                let clear_hi = usize::from(*lanes) * (elem.bytes() as usize) == 8;
                let opcode = match elem {
                    VecElementType::I16 => 0x71u8,
                    VecElementType::I32 => 0x72u8,
                    VecElementType::I64 => 0x73u8,
                    _ => unreachable!(),
                };
                let ext = match shift {
                    ShiftOp::Lsl => 6u8,
                    ShiftOp::Lsr => 2u8,
                    ShiftOp::Asr => 4u8,
                    _ => unreachable!(),
                };
                self.load_vec_to_xmm(*src, PhysReg::Xmm(0))?;
                // 66 0F 71/72/73 /ext xmm0, imm8
                self.code
                    .emit_bytes(&[0x66, 0x0F, opcode, 0xC0 | (ext << 3), *amt as u8]);
                self.store_xmm_to_vec(*dst, PhysReg::Xmm(0), clear_hi)
            }

            // ----------------------------------------------------------------
            // Helper-backed FP NEON & complex integer NEON
            // ----------------------------------------------------------------
            OpKind::VAdd {
                dst,
                src1,
                src2,
                elem,
                lanes,
            }
            | OpKind::VSub {
                dst,
                src1,
                src2,
                elem,
                lanes,
            }
            | OpKind::VMul {
                dst,
                src1,
                src2,
                elem,
                lanes,
            }
            | OpKind::VDiv {
                dst,
                src1,
                src2,
                elem,
                lanes,
            } => {
                Self::check_vec_extent(*elem, *lanes)?;
                let op = match kind {
                    OpKind::VAdd { .. } => A64SimdOpCode::VAdd,
                    OpKind::VSub { .. } => A64SimdOpCode::VSub,
                    OpKind::VMul { .. } => A64SimdOpCode::VMul,
                    OpKind::VDiv { .. } => A64SimdOpCode::VDiv,
                    _ => unreachable!(),
                };
                let arg0 = pack_simd_meta(*elem, *lanes, 0, 0, 0);
                self.emit_simd_helper(
                    guest_pc,
                    op,
                    arg0,
                    None,
                    0,
                    *dst,
                    false,
                    *src1,
                    Some(*src2),
                    None,
                )
            }
            OpKind::VMax {
                dst,
                src1,
                src2,
                elem,
                lanes,
            } => {
                Self::check_vec_extent(*elem, *lanes)?;
                let arg0 = pack_simd_meta(*elem, *lanes, 0, 1, 0);
                self.emit_simd_helper(
                    guest_pc,
                    A64SimdOpCode::VMax,
                    arg0,
                    None,
                    0,
                    *dst,
                    false,
                    *src1,
                    Some(*src2),
                    None,
                )
            }
            OpKind::VMin {
                dst,
                src1,
                src2,
                elem,
                lanes,
                signed,
            } => {
                Self::check_vec_extent(*elem, *lanes)?;
                let arg0 = pack_simd_meta(*elem, *lanes, 0, u8::from(*signed), 0);
                self.emit_simd_helper(
                    guest_pc,
                    A64SimdOpCode::VMin,
                    arg0,
                    None,
                    0,
                    *dst,
                    false,
                    *src1,
                    Some(*src2),
                    None,
                )
            }
            OpKind::VFMinMaxNm {
                dst,
                src1,
                src2,
                elem,
                lanes,
                min,
            } => {
                Self::check_vec_extent(*elem, *lanes)?;
                let arg0 = pack_simd_meta(*elem, *lanes, 0, u8::from(*min) << 1, 0);
                self.emit_simd_helper(
                    guest_pc,
                    A64SimdOpCode::VFMinMaxNm,
                    arg0,
                    None,
                    0,
                    *dst,
                    false,
                    *src1,
                    Some(*src2),
                    None,
                )
            }
            OpKind::VFma {
                dst,
                src1,
                src2,
                acc,
                elem,
                lanes,
                negate_product,
                negate_acc,
            } => {
                Self::check_vec_extent(*elem, *lanes)?;
                let flags = u8::from(*negate_product) | (u8::from(*negate_acc) << 1);
                let arg0 = pack_simd_meta(*elem, *lanes, 0, flags, 0);
                self.emit_simd_helper(
                    guest_pc,
                    A64SimdOpCode::VFma,
                    arg0,
                    None,
                    0,
                    *dst,
                    false,
                    *src1,
                    Some(*src2),
                    Some(*acc),
                )
            }
            OpKind::VUnary {
                dst,
                src,
                elem,
                lanes,
                op,
            } => {
                Self::check_vec_extent(*elem, *lanes)?;
                let arg0 = pack_simd_meta(*elem, *lanes, encode_vec_unary(*op), 0, 0);
                self.emit_simd_helper(
                    guest_pc,
                    A64SimdOpCode::VUnary,
                    arg0,
                    None,
                    0,
                    *dst,
                    false,
                    *src,
                    None,
                    None,
                )
            }
            OpKind::VReduce {
                dst,
                src,
                elem,
                lanes,
                op,
            } => {
                Self::check_vec_extent(*elem, *lanes)?;
                let arg0 = pack_simd_meta(*elem, *lanes, encode_vec_reduce(*op), 0, 0);
                self.emit_simd_helper(
                    guest_pc,
                    A64SimdOpCode::VReduce,
                    arg0,
                    None,
                    0,
                    *dst,
                    false,
                    *src,
                    None,
                    None,
                )
            }
            OpKind::VPermute2 {
                dst,
                src1,
                src2,
                elem,
                lanes,
                kind: perm,
            } => {
                Self::check_vec_extent(*elem, *lanes)?;
                let arg0 = pack_simd_meta(*elem, *lanes, encode_vec_permute(*perm), 0, 0);
                self.emit_simd_helper(
                    guest_pc,
                    A64SimdOpCode::VPermute2,
                    arg0,
                    None,
                    0,
                    *dst,
                    false,
                    *src1,
                    Some(*src2),
                    None,
                )
            }
            OpKind::VTableLookup {
                dst,
                table,
                num_tables,
                index,
                lanes,
                is_tbx,
            } => {
                let VReg::Arch(ArchReg::Arm(ArmReg::V(table_base))) = *table else {
                    return Err(LowerError::UnsupportedOp {
                        op: format!("AArch64 VTableLookup non-architectural table {table:?}"),
                    });
                };
                if table_base >= 32 || *num_tables == 0 || *num_tables > 4 || *lanes > 16 {
                    return Err(LowerError::InvalidOperand {
                        op: "VTableLookup".into(),
                        operand: format!(
                            "table=V{table_base} num_tables={num_tables} lanes={lanes}"
                        ),
                    });
                }
                let arg0 = pack_simd_meta(
                    VecElementType::I8,
                    *lanes,
                    table_base,
                    u8::from(*is_tbx),
                    *num_tables,
                );
                self.emit_simd_helper(
                    guest_pc,
                    A64SimdOpCode::VTableLookup,
                    arg0,
                    None,
                    0,
                    *dst,
                    *is_tbx,
                    *index,
                    None,
                    None,
                )
            }
            OpKind::VAddSubSat {
                dst,
                src1,
                src2,
                elem,
                lanes,
                subtract,
                signed,
            } => {
                Self::check_vec_extent(*elem, *lanes)?;
                let flags = u8::from(*subtract) | (u8::from(*signed) << 1);
                let arg0 = pack_simd_meta(*elem, *lanes, 0, flags, 0);
                self.emit_simd_helper(
                    guest_pc,
                    A64SimdOpCode::VAddSubSat,
                    arg0,
                    None,
                    0,
                    *dst,
                    false,
                    *src1,
                    Some(*src2),
                    None,
                )
            }
            OpKind::VLane {
                dst,
                src1,
                src2,
                elem,
                lanes,
                op,
                signed,
                set_ovf,
            } => {
                if *set_ovf {
                    return Err(LowerError::UnsupportedOp {
                        op: "AArch64 VLane with Hexagon USR.OVF".into(),
                    });
                }
                Self::check_vec_extent(*elem, *lanes)?;
                let arg0 =
                    pack_simd_meta(*elem, *lanes, encode_vlane_op(*op), u8::from(*signed), 0);
                self.emit_simd_helper(
                    guest_pc,
                    A64SimdOpCode::VLane,
                    arg0,
                    None,
                    0,
                    *dst,
                    false,
                    *src1,
                    Some(*src2),
                    None,
                )
            }
            OpKind::VNavg {
                dst,
                src1,
                src2,
                elem,
                lanes,
                signed,
            } => {
                Self::check_vec_extent(*elem, *lanes)?;
                let arg0 = pack_simd_meta(*elem, *lanes, 0, u8::from(*signed), 0);
                self.emit_simd_helper(
                    guest_pc,
                    A64SimdOpCode::VNavg,
                    arg0,
                    None,
                    0,
                    *dst,
                    false,
                    *src1,
                    Some(*src2),
                    None,
                )
            }
            OpKind::VShift {
                dst,
                src,
                amount,
                shift,
                elem,
                lanes,
            }
            | OpKind::VShiftAcc {
                dst,
                src,
                amount,
                shift,
                elem,
                lanes,
            } => {
                Self::check_vec_extent(*elem, *lanes)?;
                let is_acc = matches!(kind, OpKind::VShiftAcc { .. });
                let op_code = if is_acc {
                    A64SimdOpCode::VShiftAcc
                } else {
                    A64SimdOpCode::VShift
                };
                let arg0 = pack_simd_meta(*elem, *lanes, encode_shift_op(*shift), 0, 0);
                match amount {
                    SrcOperand::Imm(v) | SrcOperand::Imm64(v) => self.emit_simd_helper(
                        guest_pc, op_code, arg0, None, *v as u64, *dst, is_acc, *src, None, None,
                    ),
                    _ => {
                        self.load_src_to(amount, B0, OpWidth::W64)?;
                        self.emit_simd_helper(
                            guest_pc,
                            op_code,
                            arg0,
                            Some(B0),
                            0,
                            *dst,
                            is_acc,
                            *src,
                            None,
                            None,
                        )
                    }
                }
            }
            OpKind::VCmp {
                dst,
                src1,
                src2,
                cond,
                elem,
                lanes,
            } => {
                Self::check_vec_extent(*elem, *lanes)?;
                let arg0 = pack_simd_meta(*elem, *lanes, encode_vec_cmp(*cond), 0, 0);
                self.emit_simd_helper(
                    guest_pc,
                    A64SimdOpCode::VCmp,
                    arg0,
                    None,
                    0,
                    *dst,
                    false,
                    *src1,
                    Some(*src2),
                    None,
                )
            }
            OpKind::VInterleave {
                dst,
                src1,
                src2,
                elem,
                lanes,
                block_lanes,
                high,
            } => {
                Self::check_vec_extent(*elem, *lanes)?;
                let arg0 = pack_simd_meta(*elem, *lanes, 0, u8::from(*high), *block_lanes);
                self.emit_simd_helper(
                    guest_pc,
                    A64SimdOpCode::VInterleave,
                    arg0,
                    None,
                    0,
                    *dst,
                    false,
                    *src1,
                    Some(*src2),
                    None,
                )
            }
            OpKind::VShuffle {
                dst,
                src1,
                src2,
                indices,
                elem,
                lanes,
            } => {
                Self::check_vec_extent(*elem, *lanes)?;
                let arg0 = pack_simd_meta(*elem, *lanes, 0, u8::from(src2.is_some()), 0);
                self.emit_simd_helper(
                    guest_pc,
                    A64SimdOpCode::VShuffle,
                    arg0,
                    None,
                    0,
                    *dst,
                    false,
                    *src1,
                    *src2,
                    Some(*indices),
                )
            }
            OpKind::VByteShuffle {
                dst,
                src,
                control,
                lanes,
                block_lanes,
            } => {
                Self::check_vec_extent(VecElementType::I8, *lanes)?;
                let arg0 = pack_simd_meta(VecElementType::I8, *lanes, 0, 0, *block_lanes);
                self.emit_simd_helper(
                    guest_pc,
                    A64SimdOpCode::VByteShuffle,
                    arg0,
                    None,
                    0,
                    *dst,
                    false,
                    *src,
                    Some(*control),
                    None,
                )
            }
            OpKind::VHorizontalBin {
                dst,
                src1,
                src2,
                elem,
                lanes,
                block_lanes,
                subtract,
                saturating,
            } => {
                Self::check_vec_extent(*elem, *lanes)?;
                let flags = u8::from(*subtract) | (u8::from(*saturating) << 1);
                let arg0 = pack_simd_meta(*elem, *lanes, 0, flags, *block_lanes);
                self.emit_simd_helper(
                    guest_pc,
                    A64SimdOpCode::VHorizontalBin,
                    arg0,
                    None,
                    0,
                    *dst,
                    false,
                    *src1,
                    Some(*src2),
                    None,
                )
            }
            OpKind::ArmSimdSaturating(sat) => {
                if !sat.shape_valid() {
                    return Err(LowerError::InvalidOperand {
                        op: "ArmSimdSaturating".into(),
                        operand: format!("{sat:?}"),
                    });
                }
                let (arg0, arg1) = pack_arm_saturating(sat);
                let read_dst = matches!(
                    sat.kind,
                    crate::smir::ir::ops::ArmSimdSaturatingKind::MixedAccumulate
                );
                self.emit_simd_helper(
                    guest_pc,
                    A64SimdOpCode::ArmSimdSaturating,
                    arg0,
                    None,
                    arg1,
                    sat.dst,
                    read_dst,
                    sat.src1,
                    sat.src2,
                    None,
                )
            }
            OpKind::ArmSimdLong(long) => {
                if !long.shape_valid() {
                    return Err(LowerError::InvalidOperand {
                        op: "ArmSimdLong".into(),
                        operand: format!("{long:?}"),
                    });
                }
                let (arg0, arg1) = pack_arm_long(long);
                self.emit_simd_helper(
                    guest_pc,
                    A64SimdOpCode::ArmSimdLong,
                    arg0,
                    None,
                    arg1,
                    long.dst,
                    long.reads_destination(),
                    long.src1,
                    long.src2,
                    None,
                )
            }
            OpKind::ArmSimdNarrow(narrow) => {
                if !narrow.shape_valid() {
                    return Err(LowerError::InvalidOperand {
                        op: "ArmSimdNarrow".into(),
                        operand: format!("{narrow:?}"),
                    });
                }
                let (arg0, arg1) = pack_arm_narrow(narrow);
                let read_dst = narrow.part == crate::smir::ir::ops::ArmSimdPart::UpperHalf;
                self.emit_simd_helper(
                    guest_pc,
                    A64SimdOpCode::ArmSimdNarrow,
                    arg0,
                    None,
                    arg1,
                    narrow.dst,
                    read_dst,
                    narrow.src1,
                    narrow.src2,
                    None,
                )
            }
            other => Err(LowerError::UnsupportedOp {
                op: format!("AArch64 SIMD op {other:?}"),
            }),
        }
    }
}
