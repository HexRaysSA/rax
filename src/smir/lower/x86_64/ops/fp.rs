//! Generic scalar floating-point lowering (`F32` and `F64`) via SSE2 / SSE4.1 / FMA3.

use crate::smir::ir::ops::{OpKind, SmirOp, X86SsePrefix, X86VecMap};
use crate::smir::ir::types::{DispSize, FpPrecision, FpRoundMode, OpWidth, VReg, VecWidth};
use crate::smir::lower::LowerError;
use crate::smir::lower::regalloc::PhysReg;
use crate::smir::lower::x86_64::{X86_64Lowerer, X86Cond, X86Emitter, x86_state_backed_arch_gpr};

impl X86_64Lowerer {
    fn fp_precision_prefix(
        op_name: &'static str,
        precision: FpPrecision,
    ) -> Result<(u8, bool), LowerError> {
        match precision {
            FpPrecision::F32 => Ok((0xF3, false)),
            FpPrecision::F64 => Ok((0xF2, true)),
            other => Err(LowerError::UnsupportedOp {
                op: format!("{op_name} precision {other:?}"),
            }),
        }
    }

    pub(crate) fn require_legacy_xmm(
        op_name: &'static str,
        reg: PhysReg,
    ) -> Result<PhysReg, LowerError> {
        if reg.is_xmm() && reg.encoding() < 16 {
            Ok(reg)
        } else {
            Err(LowerError::InvalidOperand {
                op: op_name.to_string(),
                operand: format!("requires XMM0-XMM15 register, got {reg:?}"),
            })
        }
    }

    fn require_gpr(op_name: &'static str, reg: PhysReg) -> Result<PhysReg, LowerError> {
        if !reg.is_vec() && !reg.is_mmx() {
            Ok(reg)
        } else {
            Err(LowerError::InvalidOperand {
                op: op_name.to_string(),
                operand: format!("requires GPR register, got {reg:?}"),
            })
        }
    }

    fn sse41_round_imm(op_name: &'static str, mode: FpRoundMode) -> Result<u8, LowerError> {
        match mode {
            FpRoundMode::RoundNearest => Ok(0x00),
            FpRoundMode::RoundDown => Ok(0x01),
            FpRoundMode::RoundUp => Ok(0x02),
            FpRoundMode::RoundTowardZero => Ok(0x03),
            FpRoundMode::Dynamic => Ok(0x04),
            FpRoundMode::RoundNearestTiesAway => Err(LowerError::UnsupportedOp {
                op: format!("{op_name} rounding mode {mode:?}"),
            }),
        }
    }

    /// Lower a 2-operand SSE2 scalar FP binary op (`ADD`/`SUB`/`MUL`/`DIV`/`MIN`/`MAX`),
    /// handling destructive aliasing (`dst == src2 && dst != src1`) without clobbering
    /// any live XMM or GPR register or RFLAGS.
    fn emit_sse_scalar_binop(
        &mut self,
        op_name: &'static str,
        dst: VReg,
        src1: VReg,
        src2: VReg,
        precision: FpPrecision,
        opcode: u8,
        commutative: bool,
    ) -> Result<(), LowerError> {
        let (prefix, _) = Self::fp_precision_prefix(op_name, precision)?;
        let dst_reg = Self::require_legacy_xmm(op_name, self.get_dst_reg(dst)?)?;
        let src1_reg = Self::require_legacy_xmm(op_name, self.get_reg(src1)?)?;
        let src2_reg = Self::require_legacy_xmm(op_name, self.get_reg(src2)?)?;

        let mut e = X86Emitter::new(&mut self.code);
        if dst_reg == src1_reg {
            e.emit_sse_mov_rr(Some(prefix), opcode, dst_reg, src2_reg);
        } else if commutative && dst_reg == src2_reg {
            e.emit_sse_mov_rr(Some(prefix), opcode, dst_reg, src1_reg);
        } else if dst_reg == src2_reg {
            // Non-commutative with dst == src2: spill src2 to a temporary
            // stack slot (unaligned-safe MOVSS/MOVSD) before copying src1->dst.
            e.emit_lea(PhysReg::Rsp, PhysReg::Rsp, -16);
            e.emit_sse_mov_rm_disp(
                Some(prefix),
                0x11,
                src2_reg,
                PhysReg::Rsp,
                0,
                DispSize::Auto,
            );
            e.emit_sse_mov_rr(Some(prefix), 0x10, dst_reg, src1_reg);
            e.emit_sse_mov_rm_disp(
                Some(prefix),
                opcode,
                dst_reg,
                PhysReg::Rsp,
                0,
                DispSize::Auto,
            );
            e.emit_lea(PhysReg::Rsp, PhysReg::Rsp, 16);
        } else {
            e.emit_sse_mov_rr(Some(prefix), 0x10, dst_reg, src1_reg);
            e.emit_sse_mov_rr(Some(prefix), opcode, dst_reg, src2_reg);
        }
        Ok(())
    }

    fn emit_sse_sign_op(
        &mut self,
        op_name: &'static str,
        dst: VReg,
        src: VReg,
        precision: FpPrecision,
        negate: bool,
    ) -> Result<(), LowerError> {
        let (prefix, is_f64) = Self::fp_precision_prefix(op_name, precision)?;
        let dst_reg = Self::require_legacy_xmm(op_name, self.get_dst_reg(dst)?)?;
        let src_reg = Self::require_legacy_xmm(op_name, self.get_reg(src)?)?;

        {
            let mut e = X86Emitter::new(&mut self.code);
            e.emit_lea(PhysReg::Rsp, PhysReg::Rsp, -16);
            e.emit_sse_mov_rm_disp(Some(prefix), 0x11, src_reg, PhysReg::Rsp, 0, DispSize::Auto);
        }
        // Preserve RFLAGS while clearing/flipping the IEEE sign bit in memory.
        self.code.emit_u8(0x9C); // pushfq (shifts slot by +8)
        match (negate, is_f64) {
            (false, false) => self
                .code
                .emit_bytes(&[0x81, 0x64, 0x24, 0x08, 0xFF, 0xFF, 0xFF, 0x7F]), // and dword [rsp+8], 0x7fffffff
            (false, true) => self
                .code
                .emit_bytes(&[0x81, 0x64, 0x24, 0x0C, 0xFF, 0xFF, 0xFF, 0x7F]), // and dword [rsp+12], 0x7fffffff
            (true, false) => self
                .code
                .emit_bytes(&[0x81, 0x74, 0x24, 0x08, 0x00, 0x00, 0x00, 0x80]), // xor dword [rsp+8], 0x80000000
            (true, true) => self
                .code
                .emit_bytes(&[0x81, 0x74, 0x24, 0x0C, 0x00, 0x00, 0x00, 0x80]), // xor dword [rsp+12], 0x80000000
        }
        self.code.emit_u8(0x9D); // popfq
        {
            let mut e = X86Emitter::new(&mut self.code);
            e.emit_sse_mov_rm_disp(Some(prefix), 0x10, dst_reg, PhysReg::Rsp, 0, DispSize::Auto);
            e.emit_lea(PhysReg::Rsp, PhysReg::Rsp, 16);
        }
        Ok(())
    }

    fn lower_int_to_fp(
        &mut self,
        dst: VReg,
        src: VReg,
        int_width: OpWidth,
        fp_precision: FpPrecision,
        signed: bool,
    ) -> Result<(), LowerError> {
        if x86_state_backed_arch_gpr(&src) {
            return self.lower_state_backed_gpr_int_to_fp(
                dst,
                src,
                int_width,
                fp_precision,
                signed,
            );
        }
        let dst_reg = Self::require_legacy_xmm("IntToFp", self.get_dst_reg(dst)?)?;
        let src_reg = Self::require_gpr("IntToFp", self.get_reg(src)?)?;
        self.lower_int_to_fp_regs(dst_reg, src_reg, int_width, fp_precision, signed)
    }

    pub(crate) fn lower_int_to_fp_regs(
        &mut self,
        dst_reg: PhysReg,
        src_reg: PhysReg,
        int_width: OpWidth,
        fp_precision: FpPrecision,
        signed: bool,
    ) -> Result<(), LowerError> {
        let (prefix, _) = Self::fp_precision_prefix("IntToFp", fp_precision)?;

        match (signed, int_width) {
            (true, OpWidth::W32 | OpWidth::W64) => {
                let mut e = X86Emitter::new(&mut self.code);
                e.emit_sse_fp_to_int_rr(prefix, 0x2A, dst_reg, src_reg, int_width);
            }
            (true, OpWidth::W8 | OpWidth::W16)
            | (false, OpWidth::W8 | OpWidth::W16 | OpWidth::W32) => {
                // Zero- or sign-extend into a saved temporary GPR, then CVTSI2SS/SD r64.
                let tmp = if src_reg == PhysReg::Rax {
                    PhysReg::Rcx
                } else {
                    PhysReg::Rax
                };
                let mut e = X86Emitter::new(&mut self.code);
                e.emit_push(tmp);
                match (signed, int_width) {
                    (true, OpWidth::W8 | OpWidth::W16) => {
                        e.emit_movsx(tmp, src_reg, int_width, OpWidth::W64);
                    }
                    (false, OpWidth::W8 | OpWidth::W16) => {
                        e.emit_movzx(tmp, src_reg, int_width, OpWidth::W64);
                    }
                    (false, OpWidth::W32) => {
                        e.emit_mov_rr(tmp, src_reg, OpWidth::W32);
                    }
                    _ => unreachable!(),
                }
                e.emit_sse_fp_to_int_rr(prefix, 0x2A, dst_reg, tmp, OpWidth::W64);
                e.emit_pop(tmp);
            }
            (false, OpWidth::W64) => {
                // Unsigned 64-bit -> F32/F64 with sticky-bit rounding when bit 63 is set:
                // if (src as i64) >= 0: cvtsi2ss/sd dst, src
                // else: tmp = (src >> 1) | (src & 1); cvtsi2ss/sd dst, tmp; addss/addsd dst, dst
                let (t1, t2) = match src_reg {
                    PhysReg::Rax => (PhysReg::Rcx, PhysReg::Rdx),
                    PhysReg::Rcx => (PhysReg::Rax, PhysReg::Rdx),
                    _ => (PhysReg::Rax, PhysReg::Rcx),
                };
                self.code.emit_u8(0x9C); // pushfq
                {
                    let mut e = X86Emitter::new(&mut self.code);
                    e.emit_test_rr(src_reg, src_reg, OpWidth::W64);
                }
                let high_bit = self.emit_jcc_placeholder(X86Cond::S);
                {
                    let mut e = X86Emitter::new(&mut self.code);
                    e.emit_sse_fp_to_int_rr(prefix, 0x2A, dst_reg, src_reg, OpWidth::W64);
                }
                let done = {
                    let off = self.code.position();
                    let mut e = X86Emitter::new(&mut self.code);
                    e.emit_jmp_rel32(0);
                    off + 1
                };
                self.patch_rel32_to_current(high_bit)?;
                {
                    let mut e = X86Emitter::new(&mut self.code);
                    e.emit_push(t1);
                    e.emit_push(t2);
                    e.emit_mov_rr(t1, src_reg, OpWidth::W64);
                    e.emit_mov_rr(t2, src_reg, OpWidth::W64);
                    e.emit_shr_ri(t1, 1, OpWidth::W64);
                    e.emit_and_ri(t2, 1, OpWidth::W64);
                    e.emit_or_rr(t1, t2, OpWidth::W64);
                    e.emit_sse_fp_to_int_rr(prefix, 0x2A, dst_reg, t1, OpWidth::W64);
                    e.emit_sse_mov_rr(Some(prefix), 0x58, dst_reg, dst_reg);
                    e.emit_pop(t2);
                    e.emit_pop(t1);
                }
                self.patch_rel32_to_current(done)?;
                self.code.emit_u8(0x9D); // popfq
            }
            (_, OpWidth::W128) => {
                return Err(LowerError::UnsupportedOp {
                    op: "IntToFp W128".to_string(),
                });
            }
        }
        Ok(())
    }

    fn lower_fp_to_int(
        &mut self,
        dst: VReg,
        src: VReg,
        fp_precision: FpPrecision,
        int_width: OpWidth,
        signed: bool,
        round: FpRoundMode,
    ) -> Result<(), LowerError> {
        if x86_state_backed_arch_gpr(&dst) {
            return self.lower_state_backed_gpr_fp_to_int(
                dst,
                src,
                fp_precision,
                int_width,
                signed,
                round,
            );
        }
        let dst_reg = Self::require_gpr("FpToInt", self.get_dst_reg(dst)?)?;
        let src_reg = Self::require_legacy_xmm("FpToInt", self.get_reg(src)?)?;
        self.lower_fp_to_int_regs(dst_reg, src_reg, fp_precision, int_width, signed, round)
    }

    pub(crate) fn lower_fp_to_int_regs(
        &mut self,
        dst_reg: PhysReg,
        src_reg: PhysReg,
        fp_precision: FpPrecision,
        int_width: OpWidth,
        signed: bool,
        round: FpRoundMode,
    ) -> Result<(), LowerError> {
        let (prefix, is_f64) = Self::fp_precision_prefix("FpToInt", fp_precision)?;
        let round_imm = Self::sse41_round_imm("FpToInt", round)?;

        if !matches!(int_width, OpWidth::W32 | OpWidth::W64) {
            return Err(LowerError::UnsupportedOp {
                op: format!("FpToInt int_width {int_width:?}"),
            });
        }

        // Helper: apply ROUNDSS/ROUNDSD into a saved scratch XMM when explicit
        // non-truncate rounding is required for unsigned or directed modes.
        let direct_signed_opcode = match round {
            FpRoundMode::RoundTowardZero => Some(0x2C), // CVTTSS2SI / CVTTSD2SI
            FpRoundMode::Dynamic => Some(0x2D),         // CVTSS2SI / CVTSD2SI
            _ => None,
        };

        if signed {
            if let Some(opcode) = direct_signed_opcode {
                let mut e = X86Emitter::new(&mut self.code);
                e.emit_sse_fp_to_int_rr(prefix, opcode, dst_reg, src_reg, int_width);
                return Ok(());
            }
            let tmp_xmm = if src_reg == PhysReg::Xmm(0) {
                PhysReg::Xmm(1)
            } else {
                PhysReg::Xmm(0)
            };
            let round_op = if is_f64 { 0x0B } else { 0x0A };
            let mut e = X86Emitter::new(&mut self.code);
            e.emit_lea(PhysReg::Rsp, PhysReg::Rsp, -16);
            e.emit_sse_mov_rm_disp(Some(0xF3), 0x7F, tmp_xmm, PhysReg::Rsp, 0, DispSize::Auto); // movdqu [rsp], tmp
            e.emit_sse_op3a_rr_imm(Some(0x66), round_op, tmp_xmm, src_reg, round_imm);
            e.emit_sse_fp_to_int_rr(prefix, 0x2C, dst_reg, tmp_xmm, int_width);
            e.emit_sse_mov_rm_disp(Some(0xF3), 0x6F, tmp_xmm, PhysReg::Rsp, 0, DispSize::Auto); // movdqu tmp, [rsp]
            e.emit_lea(PhysReg::Rsp, PhysReg::Rsp, 16);
            return Ok(());
        }

        // Unsigned conversions:
        if int_width == OpWidth::W32 {
            // u32 fits completely inside signed i64.
            if let Some(opcode) = direct_signed_opcode {
                let mut e = X86Emitter::new(&mut self.code);
                e.emit_sse_fp_to_int_rr(prefix, opcode, dst_reg, src_reg, OpWidth::W64);
                e.emit_mov_rr(dst_reg, dst_reg, OpWidth::W32);
                return Ok(());
            }
            let tmp_xmm = if src_reg == PhysReg::Xmm(0) {
                PhysReg::Xmm(1)
            } else {
                PhysReg::Xmm(0)
            };
            let round_op = if is_f64 { 0x0B } else { 0x0A };
            let mut e = X86Emitter::new(&mut self.code);
            e.emit_lea(PhysReg::Rsp, PhysReg::Rsp, -16);
            e.emit_sse_mov_rm_disp(Some(0xF3), 0x7F, tmp_xmm, PhysReg::Rsp, 0, DispSize::Auto);
            e.emit_sse_op3a_rr_imm(Some(0x66), round_op, tmp_xmm, src_reg, round_imm);
            e.emit_sse_fp_to_int_rr(prefix, 0x2C, dst_reg, tmp_xmm, OpWidth::W64);
            e.emit_mov_rr(dst_reg, dst_reg, OpWidth::W32);
            e.emit_sse_mov_rm_disp(Some(0xF3), 0x6F, tmp_xmm, PhysReg::Rsp, 0, DispSize::Auto);
            e.emit_lea(PhysReg::Rsp, PhysReg::Rsp, 16);
            return Ok(());
        }

        // Unsigned W64: round into tmp_xmm, compare against 2^63, subtract 2^63
        // and flip bit 63 if >= 2^63.
        let tmp_xmm = if src_reg == PhysReg::Xmm(0) {
            PhysReg::Xmm(1)
        } else {
            PhysReg::Xmm(0)
        };
        let scratch_gpr = if dst_reg == PhysReg::Rax {
            PhysReg::Rcx
        } else {
            PhysReg::Rax
        };
        let round_op = if is_f64 { 0x0B } else { 0x0A };
        let cmp_prefix = if is_f64 { Some(0x66) } else { None };

        self.code.emit_u8(0x9C); // pushfq
        {
            let mut e = X86Emitter::new(&mut self.code);
            // Stack layout: [rsp..rsp+16] = saved tmp_xmm, [rsp+16..rsp+24] = 2^63 constant.
            e.emit_lea(PhysReg::Rsp, PhysReg::Rsp, -32);
            e.emit_sse_mov_rm_disp(Some(0xF3), 0x7F, tmp_xmm, PhysReg::Rsp, 0, DispSize::Auto);
            if round == FpRoundMode::RoundTowardZero {
                e.emit_sse_mov_rr(Some(prefix), 0x10, tmp_xmm, src_reg);
            } else {
                e.emit_sse_op3a_rr_imm(Some(0x66), round_op, tmp_xmm, src_reg, round_imm);
            }
            if is_f64 {
                // 2^63 as f64 = 0x43e0_0000_0000_0000
                e.emit_mov_mi_disp(PhysReg::Rsp, 16, DispSize::Auto, 0, OpWidth::W32);
                e.emit_mov_mi_disp(
                    PhysReg::Rsp,
                    20,
                    DispSize::Auto,
                    0x43e0_0000_u32 as i32 as i64,
                    OpWidth::W32,
                );
            } else {
                // 2^63 as f32 = 0x5f00_0000
                e.emit_mov_mi_disp(
                    PhysReg::Rsp,
                    16,
                    DispSize::Auto,
                    0x5f00_0000_u32 as i32 as i64,
                    OpWidth::W32,
                );
            }
            e.emit_sse_mov_rm_disp(cmp_prefix, 0x2E, tmp_xmm, PhysReg::Rsp, 16, DispSize::Auto);
        }
        let ge_2p63 = self.emit_jcc_placeholder(X86Cond::Ae);
        {
            let mut e = X86Emitter::new(&mut self.code);
            e.emit_sse_fp_to_int_rr(prefix, 0x2C, dst_reg, tmp_xmm, OpWidth::W64);
        }
        let done = {
            let off = self.code.position();
            let mut e = X86Emitter::new(&mut self.code);
            e.emit_jmp_rel32(0);
            off + 1
        };
        self.patch_rel32_to_current(ge_2p63)?;
        {
            let mut e = X86Emitter::new(&mut self.code);
            e.emit_sse_mov_rm_disp(
                Some(prefix),
                0x5C,
                tmp_xmm,
                PhysReg::Rsp,
                16,
                DispSize::Auto,
            ); // subss/subsd tmp, 2^63
            e.emit_sse_fp_to_int_rr(prefix, 0x2C, dst_reg, tmp_xmm, OpWidth::W64);
            e.emit_push(scratch_gpr);
            e.emit_mov_ri_imm64(scratch_gpr, i64::MIN);
            e.emit_xor_rr(dst_reg, scratch_gpr, OpWidth::W64);
            e.emit_pop(scratch_gpr);
        }
        self.patch_rel32_to_current(done)?;
        {
            let mut e = X86Emitter::new(&mut self.code);
            e.emit_sse_mov_rm_disp(Some(0xF3), 0x6F, tmp_xmm, PhysReg::Rsp, 0, DispSize::Auto);
            e.emit_lea(PhysReg::Rsp, PhysReg::Rsp, 32);
        }
        self.code.emit_u8(0x9D); // popfq
        Ok(())
    }

    pub(crate) fn lower_op_fp(&mut self, op: &SmirOp) -> Result<(), LowerError> {
        match &op.kind {
            OpKind::FAdd {
                dst,
                src1,
                src2,
                precision,
            } => self.emit_sse_scalar_binop("FAdd", *dst, *src1, *src2, *precision, 0x58, true),

            OpKind::FSub {
                dst,
                src1,
                src2,
                precision,
            } => self.emit_sse_scalar_binop("FSub", *dst, *src1, *src2, *precision, 0x5C, false),

            OpKind::FMul {
                dst,
                src1,
                src2,
                precision,
            } => self.emit_sse_scalar_binop("FMul", *dst, *src1, *src2, *precision, 0x59, true),

            OpKind::FDiv {
                dst,
                src1,
                src2,
                precision,
            } => self.emit_sse_scalar_binop("FDiv", *dst, *src1, *src2, *precision, 0x5E, false),

            OpKind::FMin {
                dst,
                src1,
                src2,
                precision,
            } => self.emit_sse_scalar_binop("FMin", *dst, *src1, *src2, *precision, 0x5D, false),

            OpKind::FMax {
                dst,
                src1,
                src2,
                precision,
            } => self.emit_sse_scalar_binop("FMax", *dst, *src1, *src2, *precision, 0x5F, false),

            OpKind::FFma {
                dst,
                src1,
                src2,
                src3,
                precision,
            } => {
                let (prefix, is_f64) = Self::fp_precision_prefix("FFma", *precision)?;
                let dst_reg = Self::require_legacy_xmm("FFma", self.get_dst_reg(*dst)?)?;
                let src1_reg = Self::require_legacy_xmm("FFma", self.get_reg(*src1)?)?;
                let src2_reg = Self::require_legacy_xmm("FFma", self.get_reg(*src2)?)?;
                let src3_reg = Self::require_legacy_xmm("FFma", self.get_reg(*src3)?)?;

                let mut e = X86Emitter::new(&mut self.code);
                if dst_reg == src3_reg {
                    // VFMADD231SS/SD dst, src1, src2 => dst = src1 * src2 + dst
                    e.emit_vex_rrr(
                        X86VecMap::Map0F38,
                        X86SsePrefix::OpSize,
                        VecWidth::V128,
                        is_f64,
                        0xB9,
                        dst_reg,
                        src1_reg,
                        src2_reg,
                    );
                } else if dst_reg == src1_reg {
                    // VFMADD213SS/SD dst, src2, src3 => dst = src2 * dst + src3
                    e.emit_vex_rrr(
                        X86VecMap::Map0F38,
                        X86SsePrefix::OpSize,
                        VecWidth::V128,
                        is_f64,
                        0xA9,
                        dst_reg,
                        src2_reg,
                        src3_reg,
                    );
                } else if dst_reg == src2_reg {
                    // VFMADD213SS/SD dst, src1, src3 => dst = src1 * dst + src3
                    e.emit_vex_rrr(
                        X86VecMap::Map0F38,
                        X86SsePrefix::OpSize,
                        VecWidth::V128,
                        is_f64,
                        0xA9,
                        dst_reg,
                        src1_reg,
                        src3_reg,
                    );
                } else {
                    e.emit_sse_mov_rr(Some(prefix), 0x10, dst_reg, src3_reg);
                    e.emit_vex_rrr(
                        X86VecMap::Map0F38,
                        X86SsePrefix::OpSize,
                        VecWidth::V128,
                        is_f64,
                        0xB9,
                        dst_reg,
                        src1_reg,
                        src2_reg,
                    );
                }
                Ok(())
            }

            OpKind::FSqrt {
                dst,
                src,
                precision,
            } => {
                let (prefix, _) = Self::fp_precision_prefix("FSqrt", *precision)?;
                let dst_reg = Self::require_legacy_xmm("FSqrt", self.get_dst_reg(*dst)?)?;
                let src_reg = Self::require_legacy_xmm("FSqrt", self.get_reg(*src)?)?;
                let mut e = X86Emitter::new(&mut self.code);
                e.emit_sse_mov_rr(Some(prefix), 0x51, dst_reg, src_reg);
                Ok(())
            }

            OpKind::FAbs {
                dst,
                src,
                precision,
            } => self.emit_sse_sign_op("FAbs", *dst, *src, *precision, false),

            OpKind::FNeg {
                dst,
                src,
                precision,
            } => self.emit_sse_sign_op("FNeg", *dst, *src, *precision, true),

            OpKind::FCmp {
                src1,
                src2,
                precision,
            } => {
                let (_, is_f64) = Self::fp_precision_prefix("FCmp", *precision)?;
                let src1_reg = Self::require_legacy_xmm("FCmp", self.get_reg(*src1)?)?;
                let src2_reg = Self::require_legacy_xmm("FCmp", self.get_reg(*src2)?)?;
                let prefix = if is_f64 { Some(0x66) } else { None };
                let mut e = X86Emitter::new(&mut self.code);
                e.emit_sse_mov_rr(prefix, 0x2E, src1_reg, src2_reg);
                Ok(())
            }

            OpKind::FConvert { dst, src, from, to } => {
                let dst_reg = Self::require_legacy_xmm("FConvert", self.get_dst_reg(*dst)?)?;
                let src_reg = Self::require_legacy_xmm("FConvert", self.get_reg(*src)?)?;
                let mut e = X86Emitter::new(&mut self.code);
                match (from, to) {
                    (FpPrecision::F32, FpPrecision::F64) => {
                        e.emit_sse_mov_rr(Some(0xF3), 0x5A, dst_reg, src_reg);
                    }
                    (FpPrecision::F64, FpPrecision::F32) => {
                        e.emit_sse_mov_rr(Some(0xF2), 0x5A, dst_reg, src_reg);
                    }
                    (FpPrecision::F32, FpPrecision::F32) => {
                        if dst_reg != src_reg {
                            e.emit_sse_mov_rr(Some(0xF3), 0x10, dst_reg, src_reg);
                        }
                    }
                    (FpPrecision::F64, FpPrecision::F64) => {
                        if dst_reg != src_reg {
                            e.emit_sse_mov_rr(Some(0xF2), 0x10, dst_reg, src_reg);
                        }
                    }
                    _ => {
                        return Err(LowerError::UnsupportedOp {
                            op: format!("FConvert {from:?}->{to:?}"),
                        });
                    }
                }
                Ok(())
            }

            OpKind::IntToFp {
                dst,
                src,
                int_width,
                fp_precision,
                signed,
            } => self.lower_int_to_fp(*dst, *src, *int_width, *fp_precision, *signed),

            OpKind::FpToInt {
                dst,
                src,
                fp_precision,
                int_width,
                signed,
                round,
            } => self.lower_fp_to_int(*dst, *src, *fp_precision, *int_width, *signed, *round),

            OpKind::FRound {
                dst,
                src,
                precision,
                mode,
            } => {
                let (_, is_f64) = Self::fp_precision_prefix("FRound", *precision)?;
                let dst_reg = Self::require_legacy_xmm("FRound", self.get_dst_reg(*dst)?)?;
                let src_reg = Self::require_legacy_xmm("FRound", self.get_reg(*src)?)?;
                let imm = Self::sse41_round_imm("FRound", *mode)?;
                let opcode = if is_f64 { 0x0B } else { 0x0A };
                let mut e = X86Emitter::new(&mut self.code);
                e.emit_sse_op3a_rr_imm(Some(0x66), opcode, dst_reg, src_reg, imm);
                Ok(())
            }

            _ => self.lower_op_misc(op),
        }
    }
}
