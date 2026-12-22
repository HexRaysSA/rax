//! Generic scalar floating-point lowering (`F32` and `F64`) via SSE2 / SSE4.1 / FMA3.

use crate::LowerError;
use crate::lower::{X86_64Lowerer, X86Cond, X86Emitter, x86_state_backed_arch_gpr};
use crate::regalloc::PhysReg;
use rax_smir::ir::ops::{OpKind, SmirOp, X86SsePrefix, X86VecMap};
use rax_smir::ir::types::{DispSize, FpPrecision, FpRoundMode, OpWidth, VReg, VecWidth};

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

    pub(crate) fn require_any_xmm(
        op_name: &'static str,
        reg: PhysReg,
    ) -> Result<PhysReg, LowerError> {
        if reg.is_xmm() && reg.encoding() < 32 {
            Ok(reg)
        } else {
            Err(LowerError::InvalidOperand {
                op: op_name.to_string(),
                operand: format!("requires XMM0-XMM31 register, got {reg:?}"),
            })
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

    fn emit_scalar_evex_rrr(
        &mut self,
        is_f64: bool,
        map: X86VecMap,
        pp: X86SsePrefix,
        opcode: u8,
        dst: PhysReg,
        src1: PhysReg,
        src2: PhysReg,
    ) {
        let mut e = X86Emitter::new(&mut self.code);
        e.emit_evex_prefix_full(
            map,
            pp,
            VecWidth::V128,
            is_f64,
            dst.vec_ext(),
            0,
            src2.vec_ext(),
            dst.vec_ext2(),
            0,
            src2.vec_ext2(),
            src1.encoding(),
            0,
            false,
            false,
        );
        e.code.emit_u8(opcode);
        e.emit_modrm_rr(dst, src2);
    }

    fn emit_scalar_mov(&mut self, prefix: u8, is_f64: bool, dst: PhysReg, src: PhysReg) {
        if dst == src {
            return;
        }
        if dst.encoding() >= 16 || src.encoding() >= 16 {
            let pp = if is_f64 {
                X86SsePrefix::Repne
            } else {
                X86SsePrefix::Rep
            };
            self.emit_scalar_evex_rrr(is_f64, X86VecMap::Map0F, pp, 0x10, dst, dst, src);
        } else {
            let mut e = X86Emitter::new(&mut self.code);
            e.emit_sse_mov_rr(Some(prefix), 0x10, dst, src);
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

    /// Emit F16C `VCVTPH2PS xmm_dst, xmm_src` (converts low F16 to F32).
    fn emit_f16_to_f32_xmm(&mut self, dst: PhysReg, src: PhysReg) {
        let mut e = X86Emitter::new(&mut self.code);
        e.emit_vex_prefix(
            X86VecMap::Map0F38,
            X86SsePrefix::OpSize,
            VecWidth::V128,
            false,
            dst.vec_ext(),
            0,
            src.vec_ext(),
            0,
        );
        e.code.emit_u8(0x13);
        e.emit_modrm_rr(dst, src);
    }

    /// Emit F16C `VCVTPS2PH xmm_dst, xmm_src, 0x04` (converts low F32 to F16,
    /// using current MXCSR rounding mode).
    fn emit_f32_to_f16_xmm(&mut self, dst: PhysReg, src: PhysReg) {
        let mut e = X86Emitter::new(&mut self.code);
        e.emit_vex_rr_imm(
            X86VecMap::Map0F3A,
            X86SsePrefix::OpSize,
            VecWidth::V128,
            false,
            0x1D,
            src,
            dst,
            0x04,
        );
    }

    /// Pick two low XMM scratch registers (`Xmm(0..=3)`) distinct from `used`.
    fn pick_two_xmm_scratch(used: &[PhysReg]) -> (PhysReg, PhysReg) {
        let t1 = (0u8..=5)
            .map(PhysReg::Xmm)
            .find(|r| !used.contains(r))
            .unwrap_or(PhysReg::Xmm(0));
        let t2 = (0u8..=5)
            .map(PhysReg::Xmm)
            .find(|r| *r != t1 && !used.contains(r))
            .unwrap_or(PhysReg::Xmm(1));
        (t1, t2)
    }

    /// Emit exact IEEE-754 round-to-nearest, ties away from zero (`FRound` /
    /// `FpToInt` `RoundNearestTiesAway`) into `dst` from `src` (legacy XMM0..15),
    /// preserving all other registers and `RFLAGS` under every MXCSR rounding mode:
    /// 1. `t1 = trunc(src)` (exact via `ROUNDSS`/`ROUNDSD imm=0x03`)
    /// 2. `t2 = |src - t1|` (exact fractional part by Sterbenz's lemma)
    /// 3. If `!unordered(t2, 0.5) && t2 >= 0.5`: `t1 += copysign(1.0, src)`
    fn emit_round_nearest_ties_away(
        &mut self,
        dst: PhysReg,
        src: PhysReg,
        is_f64: bool,
    ) -> Result<(), LowerError> {
        let (t1, t2) = Self::pick_two_xmm_scratch(&[dst, src]);
        let prefix = if is_f64 { 0xF2 } else { 0xF3 };
        let cmp_prefix = if is_f64 { Some(0x66) } else { None };
        let round_op = if is_f64 { 0x0B } else { 0x0A };

        // Stack layout (64 bytes):
        //   [rsp+0..16]  saved t1
        //   [rsp+16..32] saved t2
        //   [rsp+32..40] scratch scalar slot (for sign-bit clear / copysign)
        //   [rsp+40..48] 0.5 constant
        //   [rsp+48..56] 1.0 constant
        //   [rsp+56..64] saved src scalar bits
        self.code.emit_u8(0x9C); // pushfq
        {
            let mut e = X86Emitter::new(&mut self.code);
            e.emit_lea(PhysReg::Rsp, PhysReg::Rsp, -64);
            e.emit_sse_mov_rm_disp(Some(0xF3), 0x7F, t1, PhysReg::Rsp, 0, DispSize::Auto);
            e.emit_sse_mov_rm_disp(Some(0xF3), 0x7F, t2, PhysReg::Rsp, 16, DispSize::Auto);
            e.emit_sse_mov_rm_disp(Some(prefix), 0x11, src, PhysReg::Rsp, 56, DispSize::Auto);

            // t1 = trunc(src), t2 = src - t1
            e.emit_sse_op3a_rr_imm(Some(0x66), round_op, t1, src, 0x03);
            e.emit_sse_mov_rr(Some(prefix), 0x10, t2, src);
            e.emit_sse_mov_rr(Some(prefix), 0x5C, t2, t1); // subss/subsd t2, t1

            // t2 = |t2| via stack slot [rsp+32]
            e.emit_sse_mov_rm_disp(Some(prefix), 0x11, t2, PhysReg::Rsp, 32, DispSize::Auto);
            if is_f64 {
                // and dword [rsp+36], 0x7FFF_FFFF
                e.code
                    .emit_bytes(&[0x81, 0x64, 0x24, 36, 0xFF, 0xFF, 0xFF, 0x7F]);
                // [rsp+40..48] = 0.5f64 (0x3FE0_0000_0000_0000)
                e.emit_mov_mi_disp(PhysReg::Rsp, 40, DispSize::Auto, 0, OpWidth::W32);
                e.emit_mov_mi_disp(
                    PhysReg::Rsp,
                    44,
                    DispSize::Auto,
                    0x3FE0_0000_u32 as i32 as i64,
                    OpWidth::W32,
                );
            } else {
                // and dword [rsp+32], 0x7FFF_FFFF
                e.code
                    .emit_bytes(&[0x81, 0x64, 0x24, 32, 0xFF, 0xFF, 0xFF, 0x7F]);
                // [rsp+40..44] = 0.5f32 (0x3F00_0000)
                e.emit_mov_mi_disp(
                    PhysReg::Rsp,
                    40,
                    DispSize::Auto,
                    0x3F00_0000_u32 as i32 as i64,
                    OpWidth::W32,
                );
            }
            e.emit_sse_mov_rm_disp(Some(prefix), 0x10, t2, PhysReg::Rsp, 32, DispSize::Auto);
            // ucomiss/ucomisd t2, [rsp+40] (0.5)
            e.emit_sse_mov_rm_disp(cmp_prefix, 0x2E, t2, PhysReg::Rsp, 40, DispSize::Auto);
        }
        let skip_unordered = self.emit_jcc_placeholder(X86Cond::P);
        let skip_lt_half = self.emit_jcc_placeholder(X86Cond::B);
        {
            // Build copysign(1.0, src) in [rsp+48] using a stack-saved RAX.
            let mut e = X86Emitter::new(&mut self.code);
            e.emit_push(PhysReg::Rax); // shifts frame offsets by +8
            if is_f64 {
                e.emit_mov_rm(PhysReg::Rax, PhysReg::Rsp, 56 + 8, OpWidth::W64);
                e.emit_shr_ri(PhysReg::Rax, 63, OpWidth::W64);
                e.emit_shl_ri(PhysReg::Rax, 63, OpWidth::W64);
                e.emit_mov_mr(PhysReg::Rsp, 48 + 8, PhysReg::Rax, OpWidth::W64);
                // or dword [rsp + 52 + 8], 0x3FF0_0000
                e.code
                    .emit_bytes(&[0x81, 0x4C, 0x24, 60, 0x00, 0x00, 0xF0, 0x3F]);
            } else {
                e.emit_mov_rm(PhysReg::Rax, PhysReg::Rsp, 56 + 8, OpWidth::W32);
                e.emit_and_ri(PhysReg::Rax, 0x8000_0000_u32 as i32 as i64, OpWidth::W32);
                e.emit_or_ri(PhysReg::Rax, 0x3F80_0000_u32 as i32 as i64, OpWidth::W32);
                e.emit_mov_mr(PhysReg::Rsp, 48 + 8, PhysReg::Rax, OpWidth::W32);
            }
            e.emit_pop(PhysReg::Rax);
            e.emit_sse_mov_rm_disp(Some(prefix), 0x58, t1, PhysReg::Rsp, 48, DispSize::Auto); // addss/addsd t1, [rsp+48]
        }
        self.patch_rel32_to_current(skip_unordered)?;
        self.patch_rel32_to_current(skip_lt_half)?;
        {
            let mut e = X86Emitter::new(&mut self.code);
            e.emit_sse_mov_rr(Some(prefix), 0x10, dst, t1);
            e.emit_sse_mov_rm_disp(Some(0xF3), 0x6F, t2, PhysReg::Rsp, 16, DispSize::Auto);
            e.emit_sse_mov_rm_disp(Some(0xF3), 0x6F, t1, PhysReg::Rsp, 0, DispSize::Auto);
            e.emit_lea(PhysReg::Rsp, PhysReg::Rsp, 64);
        }
        self.code.emit_u8(0x9D); // popfq
        Ok(())
    }

    /// Lower a scalar `FpPrecision::F16` binary op via F16C `VCVTPH2PS` -> F32 op -> `VCVTPS2PH`.
    fn emit_f16_scalar_binop(
        &mut self,
        op_name: &'static str,
        dst: VReg,
        src1: VReg,
        src2: VReg,
        opcode: u8,
    ) -> Result<(), LowerError> {
        let dst_reg = Self::require_legacy_xmm(op_name, self.get_dst_reg(dst)?)?;
        let src1_reg = Self::require_legacy_xmm(op_name, self.get_reg(src1)?)?;
        let src2_reg = Self::require_legacy_xmm(op_name, self.get_reg(src2)?)?;
        let (t1, t2) = Self::pick_two_xmm_scratch(&[dst_reg, src1_reg, src2_reg]);
        {
            let mut e = X86Emitter::new(&mut self.code);
            e.emit_lea(PhysReg::Rsp, PhysReg::Rsp, -32);
            e.emit_sse_mov_rm_disp(Some(0xF3), 0x7F, t1, PhysReg::Rsp, 0, DispSize::Auto);
            e.emit_sse_mov_rm_disp(Some(0xF3), 0x7F, t2, PhysReg::Rsp, 16, DispSize::Auto);
        }
        self.emit_f16_to_f32_xmm(t1, src1_reg);
        self.emit_f16_to_f32_xmm(t2, src2_reg);
        {
            let mut e = X86Emitter::new(&mut self.code);
            e.emit_sse_mov_rr(Some(0xF3), opcode, t1, t2);
        }
        self.emit_f32_to_f16_xmm(dst_reg, t1);
        {
            let mut e = X86Emitter::new(&mut self.code);
            e.emit_sse_mov_rm_disp(Some(0xF3), 0x6F, t2, PhysReg::Rsp, 16, DispSize::Auto);
            e.emit_sse_mov_rm_disp(Some(0xF3), 0x6F, t1, PhysReg::Rsp, 0, DispSize::Auto);
            e.emit_lea(PhysReg::Rsp, PhysReg::Rsp, 32);
        }
        Ok(())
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
        if precision == FpPrecision::F16 {
            return self.emit_f16_scalar_binop(op_name, dst, src1, src2, opcode);
        }
        let (prefix, is_f64) = Self::fp_precision_prefix(op_name, precision)?;
        let dst_reg = Self::require_any_xmm(op_name, self.get_dst_reg(dst)?)?;
        let src1_reg = Self::require_any_xmm(op_name, self.get_reg(src1)?)?;
        let src2_reg = Self::require_any_xmm(op_name, self.get_reg(src2)?)?;

        if dst_reg.encoding() >= 16 || src1_reg.encoding() >= 16 || src2_reg.encoding() >= 16 {
            let pp = if is_f64 {
                X86SsePrefix::Repne
            } else {
                X86SsePrefix::Rep
            };
            self.emit_scalar_evex_rrr(
                is_f64,
                X86VecMap::Map0F,
                pp,
                opcode,
                dst_reg,
                src1_reg,
                src2_reg,
            );
            return Ok(());
        }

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

    /// Lower IEEE 754 `minNum`/`maxNum` (`FMin`/`FMax`), matching
    /// `SmirInterpreter`'s `a.min(b)` / `a.max(b)`:
    /// - if `src1` is NaN, return `src2`;
    /// - else if `src2` is NaN, return `src1`;
    /// - else combine `MIN(a,b)` & `MIN(b,a)` with OR (`-0.0 < +0.0`) or
    ///   `MAX(a,b)` & `MAX(b,a)` with AND (`+0.0 > -0.0`).
    fn emit_ieee_scalar_minmax(
        &mut self,
        op_name: &'static str,
        dst: VReg,
        src1: VReg,
        src2: VReg,
        precision: FpPrecision,
        is_min: bool,
    ) -> Result<(), LowerError> {
        let is_f16 = precision == FpPrecision::F16;
        let (prefix, is_f64) = if is_f16 {
            (0xF3, false)
        } else {
            Self::fp_precision_prefix(op_name, precision)?
        };
        let dst_reg = if is_f16 {
            Self::require_legacy_xmm(op_name, self.get_dst_reg(dst)?)?
        } else {
            Self::require_any_xmm(op_name, self.get_dst_reg(dst)?)?
        };
        let src1_reg = if is_f16 {
            Self::require_legacy_xmm(op_name, self.get_reg(src1)?)?
        } else {
            Self::require_any_xmm(op_name, self.get_reg(src1)?)?
        };
        let src2_reg = if is_f16 {
            Self::require_legacy_xmm(op_name, self.get_reg(src2)?)?
        } else {
            Self::require_any_xmm(op_name, self.get_reg(src2)?)?
        };

        // Use two stack-saved low XMM temporaries so any aliasing (and XMM16..31) works cleanly.
        let (t1, t2) = Self::pick_two_xmm_scratch(&[dst_reg, src1_reg, src2_reg]);
        let cmp_prefix = if is_f64 { Some(0x66) } else { None };
        let minmax_op = if is_min { 0x5D } else { 0x5F };
        let combine_op = if is_min { 0x56 } else { 0x54 }; // ORPS/ORPD vs ANDPS/ANDPD

        self.code.emit_u8(0x9C); // pushfq
        {
            let mut e = X86Emitter::new(&mut self.code);
            e.emit_lea(PhysReg::Rsp, PhysReg::Rsp, -32);
            e.emit_sse_mov_rm_disp(Some(0xF3), 0x7F, t1, PhysReg::Rsp, 0, DispSize::Auto);
            e.emit_sse_mov_rm_disp(Some(0xF3), 0x7F, t2, PhysReg::Rsp, 16, DispSize::Auto);
        }
        // Snapshot scalar lanes of src1 -> t1 and src2 -> t2 before touching dst.
        if is_f16 {
            self.emit_f16_to_f32_xmm(t1, src1_reg);
            self.emit_f16_to_f32_xmm(t2, src2_reg);
        } else {
            self.emit_scalar_mov(prefix, is_f64, t1, src1_reg);
            self.emit_scalar_mov(prefix, is_f64, t2, src2_reg);
        }

        // If src1 (t1) is NaN -> return t2 (matches Rust `a.min(b)`/`a.max(b)`).
        {
            let mut e = X86Emitter::new(&mut self.code);
            e.emit_sse_mov_rr(cmp_prefix, 0x2E, t1, t1); // ucomiss/sd t1, t1
        }
        let src1_nan = self.emit_jcc_placeholder(X86Cond::P);

        // If src2 (t2) is NaN -> return t1.
        {
            let mut e = X86Emitter::new(&mut self.code);
            e.emit_sse_mov_rr(cmp_prefix, 0x2E, t2, t2); // ucomiss/sd t2, t2
        }
        let src2_nan = self.emit_jcc_placeholder(X86Cond::P);

        // Neither is NaN: compute both operand orders to handle -0.0 vs +0.0.
        {
            let mut e = X86Emitter::new(&mut self.code);
            // Save t1 into [rsp - 16] temporarily? We already have t1=a, t2=b:
            // Actually `min(a,b)` overwrites t1, so save a to dst first or spill 16B:
            e.emit_lea(PhysReg::Rsp, PhysReg::Rsp, -16);
            e.emit_sse_mov_rm_disp(Some(prefix), 0x11, t1, PhysReg::Rsp, 0, DispSize::Auto);
            e.emit_sse_mov_rr(Some(prefix), minmax_op, t1, t2); // t1 = minmax(a, b)
            e.emit_sse_mov_rm_disp(Some(prefix), minmax_op, t2, PhysReg::Rsp, 0, DispSize::Auto); // t2 = minmax(b, a)
            e.emit_sse_mov_rr(cmp_prefix, combine_op, t1, t2); // t1 = t1 | t2 (min) or t1 & t2 (max)
            e.emit_lea(PhysReg::Rsp, PhysReg::Rsp, 16);
        }
        let done_from_t1 = {
            let off = self.code.position();
            let mut e = X86Emitter::new(&mut self.code);
            e.emit_jmp_rel32(0);
            off + 1
        };

        // src1 is NaN -> result is t2
        self.patch_rel32_to_current(src1_nan)?;
        {
            let mut e = X86Emitter::new(&mut self.code);
            e.emit_sse_mov_rr(Some(prefix), 0x10, t1, t2);
        }

        // src2 is NaN -> result is already in t1
        self.patch_rel32_to_current(src2_nan)?;
        self.patch_rel32_to_current(done_from_t1)?;

        // Write scalar lane of t1 into dst_reg (preserving dst_reg upper lanes).
        if is_f16 {
            self.emit_f32_to_f16_xmm(dst_reg, t1);
        } else {
            self.emit_scalar_mov(prefix, is_f64, dst_reg, t1);
        }
        {
            let mut e = X86Emitter::new(&mut self.code);
            e.emit_sse_mov_rm_disp(Some(0xF3), 0x6F, t2, PhysReg::Rsp, 16, DispSize::Auto);
            e.emit_sse_mov_rm_disp(Some(0xF3), 0x6F, t1, PhysReg::Rsp, 0, DispSize::Auto);
            e.emit_lea(PhysReg::Rsp, PhysReg::Rsp, 32);
        }
        self.code.emit_u8(0x9D); // popfq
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
        if precision == FpPrecision::F16 {
            let dst_reg = Self::require_legacy_xmm(op_name, self.get_dst_reg(dst)?)?;
            let src_reg = Self::require_legacy_xmm(op_name, self.get_reg(src)?)?;
            {
                let mut e = X86Emitter::new(&mut self.code);
                e.emit_lea(PhysReg::Rsp, PhysReg::Rsp, -16);
                e.emit_sse_mov_rm_disp(Some(0xF3), 0x11, src_reg, PhysReg::Rsp, 0, DispSize::Auto);
            }
            self.code.emit_u8(0x9C); // pushfq
            if negate {
                // xor word [rsp+8], 0x8000
                self.code
                    .emit_bytes(&[0x66, 0x81, 0x74, 0x24, 0x08, 0x00, 0x80]);
            } else {
                // and word [rsp+8], 0x7FFF
                self.code
                    .emit_bytes(&[0x66, 0x81, 0x64, 0x24, 0x08, 0xFF, 0x7F]);
            }
            self.code.emit_u8(0x9D); // popfq
            {
                let mut e = X86Emitter::new(&mut self.code);
                e.emit_sse_mov_rm_disp(Some(0xF3), 0x10, dst_reg, PhysReg::Rsp, 0, DispSize::Auto);
                e.emit_lea(PhysReg::Rsp, PhysReg::Rsp, 16);
            }
            return Ok(());
        }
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
        if fp_precision == FpPrecision::F16 {
            self.lower_int_to_fp_regs(dst_reg, src_reg, int_width, FpPrecision::F32, signed)?;
            self.emit_f32_to_f16_xmm(dst_reg, dst_reg);
            return Ok(());
        }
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
        if fp_precision == FpPrecision::F16 {
            let (tmp_xmm, _) = Self::pick_two_xmm_scratch(&[src_reg]);
            {
                let mut e = X86Emitter::new(&mut self.code);
                e.emit_lea(PhysReg::Rsp, PhysReg::Rsp, -16);
                e.emit_sse_mov_rm_disp(Some(0xF3), 0x7F, tmp_xmm, PhysReg::Rsp, 0, DispSize::Auto);
            }
            self.emit_f16_to_f32_xmm(tmp_xmm, src_reg);
            self.lower_fp_to_int_regs(
                dst_reg,
                tmp_xmm,
                FpPrecision::F32,
                int_width,
                signed,
                round,
            )?;
            {
                let mut e = X86Emitter::new(&mut self.code);
                e.emit_sse_mov_rm_disp(Some(0xF3), 0x6F, tmp_xmm, PhysReg::Rsp, 0, DispSize::Auto);
                e.emit_lea(PhysReg::Rsp, PhysReg::Rsp, 16);
            }
            return Ok(());
        }
        let (prefix, is_f64) = Self::fp_precision_prefix("FpToInt", fp_precision)?;
        let ties_away = round == FpRoundMode::RoundNearestTiesAway;
        let round_imm = if ties_away {
            0x03
        } else {
            Self::sse41_round_imm("FpToInt", round)?
        };

        if !matches!(
            int_width,
            OpWidth::W8 | OpWidth::W16 | OpWidth::W32 | OpWidth::W64
        ) {
            return Err(LowerError::UnsupportedOp {
                op: format!("FpToInt int_width {int_width:?}"),
            });
        }

        // Sub-word W8/W16: convert to W32 (signed or unsigned) then zero-extend
        // the low 8/16 bits into 64-bit dst, matching `SmirInterpreter`.
        if matches!(int_width, OpWidth::W8 | OpWidth::W16) {
            self.lower_fp_to_int_regs(dst_reg, src_reg, fp_precision, OpWidth::W32, signed, round)?;
            let mut e = X86Emitter::new(&mut self.code);
            e.emit_movzx(dst_reg, dst_reg, int_width, OpWidth::W64);
            return Ok(());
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
            {
                let mut e = X86Emitter::new(&mut self.code);
                e.emit_lea(PhysReg::Rsp, PhysReg::Rsp, -16);
                e.emit_sse_mov_rm_disp(Some(0xF3), 0x7F, tmp_xmm, PhysReg::Rsp, 0, DispSize::Auto); // movdqu [rsp], tmp
            }
            if ties_away {
                self.emit_round_nearest_ties_away(tmp_xmm, src_reg, is_f64)?;
            } else {
                let mut e = X86Emitter::new(&mut self.code);
                e.emit_sse_op3a_rr_imm(Some(0x66), round_op, tmp_xmm, src_reg, round_imm);
            }
            {
                let mut e = X86Emitter::new(&mut self.code);
                e.emit_sse_fp_to_int_rr(prefix, 0x2C, dst_reg, tmp_xmm, int_width);
                e.emit_sse_mov_rm_disp(Some(0xF3), 0x6F, tmp_xmm, PhysReg::Rsp, 0, DispSize::Auto); // movdqu tmp, [rsp]
                e.emit_lea(PhysReg::Rsp, PhysReg::Rsp, 16);
            }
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
            {
                let mut e = X86Emitter::new(&mut self.code);
                e.emit_lea(PhysReg::Rsp, PhysReg::Rsp, -16);
                e.emit_sse_mov_rm_disp(Some(0xF3), 0x7F, tmp_xmm, PhysReg::Rsp, 0, DispSize::Auto);
            }
            if ties_away {
                self.emit_round_nearest_ties_away(tmp_xmm, src_reg, is_f64)?;
            } else {
                let mut e = X86Emitter::new(&mut self.code);
                e.emit_sse_op3a_rr_imm(Some(0x66), round_op, tmp_xmm, src_reg, round_imm);
            }
            {
                let mut e = X86Emitter::new(&mut self.code);
                e.emit_sse_fp_to_int_rr(prefix, 0x2C, dst_reg, tmp_xmm, OpWidth::W64);
                e.emit_mov_rr(dst_reg, dst_reg, OpWidth::W32);
                e.emit_sse_mov_rm_disp(Some(0xF3), 0x6F, tmp_xmm, PhysReg::Rsp, 0, DispSize::Auto);
                e.emit_lea(PhysReg::Rsp, PhysReg::Rsp, 16);
            }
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
        }
        if ties_away {
            self.emit_round_nearest_ties_away(tmp_xmm, src_reg, is_f64)?;
        } else {
            let mut e = X86Emitter::new(&mut self.code);
            if round == FpRoundMode::RoundTowardZero {
                e.emit_sse_mov_rr(Some(prefix), 0x10, tmp_xmm, src_reg);
            } else {
                e.emit_sse_op3a_rr_imm(Some(0x66), round_op, tmp_xmm, src_reg, round_imm);
            }
        }
        {
            let mut e = X86Emitter::new(&mut self.code);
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
            } => self.emit_ieee_scalar_minmax("FMin", *dst, *src1, *src2, *precision, true),

            OpKind::FMax {
                dst,
                src1,
                src2,
                precision,
            } => self.emit_ieee_scalar_minmax("FMax", *dst, *src1, *src2, *precision, false),

            OpKind::FFma {
                dst,
                src1,
                src2,
                src3,
                precision,
            } => {
                if *precision == FpPrecision::F16 {
                    let dst_reg = Self::require_legacy_xmm("FFma", self.get_dst_reg(*dst)?)?;
                    let src1_reg = Self::require_legacy_xmm("FFma", self.get_reg(*src1)?)?;
                    let src2_reg = Self::require_legacy_xmm("FFma", self.get_reg(*src2)?)?;
                    let src3_reg = Self::require_legacy_xmm("FFma", self.get_reg(*src3)?)?;
                    let used = [dst_reg, src1_reg, src2_reg, src3_reg];
                    let mut temps = (0u8..=7).map(PhysReg::Xmm).filter(|r| !used.contains(r));
                    let t1 = temps.next().unwrap_or(PhysReg::Xmm(0));
                    let t2 = temps.next().unwrap_or(PhysReg::Xmm(1));
                    let t3 = temps.next().unwrap_or(PhysReg::Xmm(2));
                    {
                        let mut e = X86Emitter::new(&mut self.code);
                        e.emit_lea(PhysReg::Rsp, PhysReg::Rsp, -48);
                        e.emit_sse_mov_rm_disp(
                            Some(0xF3),
                            0x7F,
                            t1,
                            PhysReg::Rsp,
                            0,
                            DispSize::Auto,
                        );
                        e.emit_sse_mov_rm_disp(
                            Some(0xF3),
                            0x7F,
                            t2,
                            PhysReg::Rsp,
                            16,
                            DispSize::Auto,
                        );
                        e.emit_sse_mov_rm_disp(
                            Some(0xF3),
                            0x7F,
                            t3,
                            PhysReg::Rsp,
                            32,
                            DispSize::Auto,
                        );
                    }
                    self.emit_f16_to_f32_xmm(t1, src1_reg);
                    self.emit_f16_to_f32_xmm(t2, src2_reg);
                    self.emit_f16_to_f32_xmm(t3, src3_reg);
                    {
                        let mut e = X86Emitter::new(&mut self.code);
                        // VFMADD231SS t3, t1, t2 => t3 = t1 * t2 + t3
                        e.emit_vex_rrr(
                            X86VecMap::Map0F38,
                            X86SsePrefix::OpSize,
                            VecWidth::V128,
                            false,
                            0xB9,
                            t3,
                            t1,
                            t2,
                        );
                    }
                    self.emit_f32_to_f16_xmm(dst_reg, t3);
                    {
                        let mut e = X86Emitter::new(&mut self.code);
                        e.emit_sse_mov_rm_disp(
                            Some(0xF3),
                            0x6F,
                            t3,
                            PhysReg::Rsp,
                            32,
                            DispSize::Auto,
                        );
                        e.emit_sse_mov_rm_disp(
                            Some(0xF3),
                            0x6F,
                            t2,
                            PhysReg::Rsp,
                            16,
                            DispSize::Auto,
                        );
                        e.emit_sse_mov_rm_disp(
                            Some(0xF3),
                            0x6F,
                            t1,
                            PhysReg::Rsp,
                            0,
                            DispSize::Auto,
                        );
                        e.emit_lea(PhysReg::Rsp, PhysReg::Rsp, 48);
                    }
                    return Ok(());
                }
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
                if *precision == FpPrecision::F16 {
                    let dst_reg = Self::require_legacy_xmm("FSqrt", self.get_dst_reg(*dst)?)?;
                    let src_reg = Self::require_legacy_xmm("FSqrt", self.get_reg(*src)?)?;
                    let (t1, _) = Self::pick_two_xmm_scratch(&[dst_reg, src_reg]);
                    {
                        let mut e = X86Emitter::new(&mut self.code);
                        e.emit_lea(PhysReg::Rsp, PhysReg::Rsp, -16);
                        e.emit_sse_mov_rm_disp(
                            Some(0xF3),
                            0x7F,
                            t1,
                            PhysReg::Rsp,
                            0,
                            DispSize::Auto,
                        );
                    }
                    self.emit_f16_to_f32_xmm(t1, src_reg);
                    {
                        let mut e = X86Emitter::new(&mut self.code);
                        e.emit_sse_mov_rr(Some(0xF3), 0x51, t1, t1);
                    }
                    self.emit_f32_to_f16_xmm(dst_reg, t1);
                    {
                        let mut e = X86Emitter::new(&mut self.code);
                        e.emit_sse_mov_rm_disp(
                            Some(0xF3),
                            0x6F,
                            t1,
                            PhysReg::Rsp,
                            0,
                            DispSize::Auto,
                        );
                        e.emit_lea(PhysReg::Rsp, PhysReg::Rsp, 16);
                    }
                    return Ok(());
                }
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
                signaling,
            } => {
                // COMISS/COMISD also raise Invalid for a quiet NaN; UCOMISS and
                // UCOMISD do not.
                let compare_opcode = if *signaling { 0x2F } else { 0x2E };
                if *precision == FpPrecision::F16 {
                    let src1_reg = Self::require_legacy_xmm("FCmp", self.get_reg(*src1)?)?;
                    let src2_reg = Self::require_legacy_xmm("FCmp", self.get_reg(*src2)?)?;
                    let (t1, t2) = Self::pick_two_xmm_scratch(&[src1_reg, src2_reg]);
                    {
                        let mut e = X86Emitter::new(&mut self.code);
                        e.emit_lea(PhysReg::Rsp, PhysReg::Rsp, -32);
                        e.emit_sse_mov_rm_disp(
                            Some(0xF3),
                            0x7F,
                            t1,
                            PhysReg::Rsp,
                            0,
                            DispSize::Auto,
                        );
                        e.emit_sse_mov_rm_disp(
                            Some(0xF3),
                            0x7F,
                            t2,
                            PhysReg::Rsp,
                            16,
                            DispSize::Auto,
                        );
                    }
                    self.emit_f16_to_f32_xmm(t1, src1_reg);
                    self.emit_f16_to_f32_xmm(t2, src2_reg);
                    {
                        let mut e = X86Emitter::new(&mut self.code);
                        e.emit_sse_mov_rr(None, compare_opcode, t1, t2); // sets the flags
                        e.emit_sse_mov_rm_disp(
                            Some(0xF3),
                            0x6F,
                            t2,
                            PhysReg::Rsp,
                            16,
                            DispSize::Auto,
                        );
                        e.emit_sse_mov_rm_disp(
                            Some(0xF3),
                            0x6F,
                            t1,
                            PhysReg::Rsp,
                            0,
                            DispSize::Auto,
                        );
                        e.emit_lea(PhysReg::Rsp, PhysReg::Rsp, 32);
                    }
                    return Ok(());
                }
                let (_, is_f64) = Self::fp_precision_prefix("FCmp", *precision)?;
                let src1_reg = Self::require_legacy_xmm("FCmp", self.get_reg(*src1)?)?;
                let src2_reg = Self::require_legacy_xmm("FCmp", self.get_reg(*src2)?)?;
                let prefix = if is_f64 { Some(0x66) } else { None };
                let mut e = X86Emitter::new(&mut self.code);
                e.emit_sse_mov_rr(prefix, compare_opcode, src1_reg, src2_reg);
                Ok(())
            }

            OpKind::FConvert { dst, src, from, to } => {
                let dst_reg = Self::require_any_xmm("FConvert", self.get_dst_reg(*dst)?)?;
                let src_reg = Self::require_any_xmm("FConvert", self.get_reg(*src)?)?;
                let needs_evex = dst_reg.encoding() >= 16 || src_reg.encoding() >= 16;
                match (from, to) {
                    (FpPrecision::F32, FpPrecision::F64) => {
                        if needs_evex {
                            self.emit_scalar_evex_rrr(
                                false,
                                X86VecMap::Map0F,
                                X86SsePrefix::Rep,
                                0x5A,
                                dst_reg,
                                dst_reg,
                                src_reg,
                            );
                        } else {
                            let mut e = X86Emitter::new(&mut self.code);
                            e.emit_sse_mov_rr(Some(0xF3), 0x5A, dst_reg, src_reg);
                        }
                    }
                    (FpPrecision::F64, FpPrecision::F32) => {
                        if needs_evex {
                            self.emit_scalar_evex_rrr(
                                true,
                                X86VecMap::Map0F,
                                X86SsePrefix::Repne,
                                0x5A,
                                dst_reg,
                                dst_reg,
                                src_reg,
                            );
                        } else {
                            let mut e = X86Emitter::new(&mut self.code);
                            e.emit_sse_mov_rr(Some(0xF2), 0x5A, dst_reg, src_reg);
                        }
                    }
                    (FpPrecision::F16, FpPrecision::F32) if !needs_evex => {
                        // F16C VCVTPH2PS xmm_dst, xmm_src (`VEX.128.66.0F38.W0 13 /r`)
                        let mut e = X86Emitter::new(&mut self.code);
                        e.emit_vex_prefix(
                            X86VecMap::Map0F38,
                            X86SsePrefix::OpSize,
                            VecWidth::V128,
                            false,
                            dst_reg.vec_ext(),
                            0,
                            src_reg.vec_ext(),
                            0,
                        );
                        e.code.emit_u8(0x13);
                        e.emit_modrm_rr(dst_reg, src_reg);
                    }
                    (FpPrecision::F32, FpPrecision::F16) if !needs_evex => {
                        // F16C VCVTPS2PH xmm_dst, xmm_src, 0x04 (`VEX.128.66.0F3A.W0 1D /r ib`, MR order!)
                        let mut e = X86Emitter::new(&mut self.code);
                        e.emit_vex_rr_imm(
                            X86VecMap::Map0F3A,
                            X86SsePrefix::OpSize,
                            VecWidth::V128,
                            false,
                            0x1D,
                            src_reg,
                            dst_reg,
                            0x04,
                        );
                    }
                    (FpPrecision::F16, FpPrecision::F64) if !needs_evex => {
                        let mut e = X86Emitter::new(&mut self.code);
                        e.emit_vex_prefix(
                            X86VecMap::Map0F38,
                            X86SsePrefix::OpSize,
                            VecWidth::V128,
                            false,
                            dst_reg.vec_ext(),
                            0,
                            src_reg.vec_ext(),
                            0,
                        );
                        e.code.emit_u8(0x13);
                        e.emit_modrm_rr(dst_reg, src_reg);
                        e.emit_sse_mov_rr(Some(0xF3), 0x5A, dst_reg, dst_reg);
                    }
                    (FpPrecision::F64, FpPrecision::F16) if !needs_evex => {
                        let mut e = X86Emitter::new(&mut self.code);
                        e.emit_sse_mov_rr(Some(0xF2), 0x5A, dst_reg, src_reg);
                        e.emit_vex_rr_imm(
                            X86VecMap::Map0F3A,
                            X86SsePrefix::OpSize,
                            VecWidth::V128,
                            false,
                            0x1D,
                            dst_reg,
                            dst_reg,
                            0x04,
                        );
                    }
                    (FpPrecision::F16, FpPrecision::F16) => {
                        if dst_reg != src_reg && !needs_evex {
                            let mut e = X86Emitter::new(&mut self.code);
                            e.emit_sse_mov_rr(Some(0xF3), 0x10, dst_reg, src_reg);
                        } else if dst_reg != src_reg {
                            self.emit_scalar_mov(0xF3, false, dst_reg, src_reg);
                        }
                    }
                    (FpPrecision::F32, FpPrecision::F32) => {
                        self.emit_scalar_mov(0xF3, false, dst_reg, src_reg);
                    }
                    (FpPrecision::F64, FpPrecision::F64) => {
                        self.emit_scalar_mov(0xF2, true, dst_reg, src_reg);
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
                let dst_reg = Self::require_legacy_xmm("FRound", self.get_dst_reg(*dst)?)?;
                let src_reg = Self::require_legacy_xmm("FRound", self.get_reg(*src)?)?;
                if *precision == FpPrecision::F16 {
                    let (t1, _) = Self::pick_two_xmm_scratch(&[dst_reg, src_reg]);
                    {
                        let mut e = X86Emitter::new(&mut self.code);
                        e.emit_lea(PhysReg::Rsp, PhysReg::Rsp, -16);
                        e.emit_sse_mov_rm_disp(
                            Some(0xF3),
                            0x7F,
                            t1,
                            PhysReg::Rsp,
                            0,
                            DispSize::Auto,
                        );
                    }
                    self.emit_f16_to_f32_xmm(t1, src_reg);
                    if *mode == FpRoundMode::RoundNearestTiesAway {
                        self.emit_round_nearest_ties_away(t1, t1, false)?;
                    } else {
                        let imm = Self::sse41_round_imm("FRound", *mode)?;
                        let mut e = X86Emitter::new(&mut self.code);
                        e.emit_sse_op3a_rr_imm(Some(0x66), 0x0A, t1, t1, imm);
                    }
                    self.emit_f32_to_f16_xmm(dst_reg, t1);
                    {
                        let mut e = X86Emitter::new(&mut self.code);
                        e.emit_sse_mov_rm_disp(
                            Some(0xF3),
                            0x6F,
                            t1,
                            PhysReg::Rsp,
                            0,
                            DispSize::Auto,
                        );
                        e.emit_lea(PhysReg::Rsp, PhysReg::Rsp, 16);
                    }
                    return Ok(());
                }
                let (_, is_f64) = Self::fp_precision_prefix("FRound", *precision)?;
                if *mode == FpRoundMode::RoundNearestTiesAway {
                    return self.emit_round_nearest_ties_away(dst_reg, src_reg, is_f64);
                }
                let imm = Self::sse41_round_imm("FRound", *mode)?;
                let opcode = if is_f64 { 0x0B } else { 0x0A };
                let mut e = X86Emitter::new(&mut self.code);
                e.emit_sse_op3a_rr_imm(Some(0x66), opcode, dst_reg, src_reg, imm);
                Ok(())
            }

            _ => self.lower_op_system(op),
        }
    }
}
