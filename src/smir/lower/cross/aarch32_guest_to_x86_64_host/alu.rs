//! W32 scalar ALU, partial-NZCV flag updates, bitfield, multiply/divide, and
//! condition-evaluation lowering for `Aarch32X86_64Lowerer`.

use crate::smir::ir::flags::{FlagSet, FlagUpdate};
use crate::smir::ir::types::{Condition, OpWidth, ShiftOp, SrcOperand, VReg};
use crate::smir::lower::LowerError;
use crate::smir::lower::regalloc::PhysReg;
use crate::smir::lower::x86_64::{X86Cond, X86Emitter};

use super::{A64_NZCV_OFFSET, ACC, Aarch32X86_64Lowerer, B0, B1, B2, B3, HI, RHS, STATE};

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum LogicOp {
    And,
    Or,
    Xor,
    AndNot,
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum CmpKind {
    Cmp,
    Cmn,
    Test,
}

impl Aarch32X86_64Lowerer {
    /// Load a W32 value (zero-extended to 64 bits in `dst`).
    pub(super) fn load_vreg_w32(&mut self, vreg: VReg, dst: PhysReg) -> Result<(), LowerError> {
        match vreg {
            VReg::Imm(imm) => {
                self.emit_mov_imm32(dst, imm as u32);
                Ok(())
            }
            VReg::Virtual(id) => {
                let slot = *self.virtual_slots.get(&id).ok_or_else(|| {
                    LowerError::RegisterAllocationFailed {
                        reason: format!("missing AArch32 virtual slot {id:?}"),
                    }
                })?;
                let mut e = X86Emitter::new(&mut self.code);
                e.emit_mov_rm(dst, PhysReg::Rbp, slot, OpWidth::W32);
                Ok(())
            }
            other => {
                let Some(off) = Self::gpr_offset(other)? else {
                    return Err(LowerError::UnsupportedOp {
                        op: format!("AArch32-to-x86 load {other:?}"),
                    });
                };
                let mut e = X86Emitter::new(&mut self.code);
                e.emit_mov_rm(dst, STATE, off, OpWidth::W32);
                Ok(())
            }
        }
    }

    /// Store the zero-extended W32 value in `src` to `dst`.
    pub(super) fn store_reg_w32(&mut self, dst: VReg, src: PhysReg) -> Result<(), LowerError> {
        match dst {
            VReg::Imm(_) => Ok(()),
            VReg::Virtual(id) => {
                let slot = *self.virtual_slots.get(&id).ok_or_else(|| {
                    LowerError::RegisterAllocationFailed {
                        reason: format!("missing AArch32 virtual slot {id:?}"),
                    }
                })?;
                let mut e = X86Emitter::new(&mut self.code);
                // Zero-extend low 32 bits before writing full 64-bit slot.
                e.emit_mov_rr(src, src, OpWidth::W32);
                e.emit_mov_mr(PhysReg::Rbp, slot, src, OpWidth::W64);
                Ok(())
            }
            other => {
                let Some(off) = Self::gpr_offset(other)? else {
                    return Err(LowerError::UnsupportedOp {
                        op: format!("AArch32-to-x86 store {other:?}"),
                    });
                };
                let mut e = X86Emitter::new(&mut self.code);
                e.emit_mov_rr(src, src, OpWidth::W32);
                e.emit_mov_mr(STATE, off, src, OpWidth::W64);
                Ok(())
            }
        }
    }

    /// Materialize a W32 `SrcOperand` (including constant immediate shifts) into `dst`.
    pub(super) fn load_src_w32(
        &mut self,
        src: &SrcOperand,
        dst: PhysReg,
    ) -> Result<(), LowerError> {
        match src {
            SrcOperand::Reg(r) => self.load_vreg_w32(*r, dst),
            SrcOperand::Imm(imm) | SrcOperand::Imm64(imm) => {
                self.emit_mov_imm32(dst, *imm as u32);
                Ok(())
            }
            SrcOperand::Shifted { reg, shift, amount } => {
                if *amount >= 32
                    || matches!(shift, ShiftOp::Rrx)
                    || (*amount == 0 && matches!(shift, ShiftOp::Lsr | ShiftOp::Asr))
                {
                    return Err(LowerError::UnsupportedOp {
                        op: format!("AArch32 shifted operand {shift:?} #{amount}"),
                    });
                }
                self.load_vreg_w32(*reg, dst)?;
                if *amount != 0 {
                    let mut e = X86Emitter::new(&mut self.code);
                    match shift {
                        ShiftOp::Lsl => e.emit_shl_ri(dst, *amount, OpWidth::W32),
                        ShiftOp::Lsr => e.emit_shr_ri(dst, *amount, OpWidth::W32),
                        ShiftOp::Asr => e.emit_sar_ri(dst, *amount, OpWidth::W32),
                        ShiftOp::Ror => e.emit_ror_ri(dst, *amount, OpWidth::W32),
                        ShiftOp::Rrx => unreachable!(),
                    }
                }
                Ok(())
            }
            SrcOperand::Extended { .. } => Err(LowerError::UnsupportedOp {
                op: "AArch32 Extended SrcOperand".into(),
            }),
        }
    }

    /// Capture full NZCV (N=31, Z=30, C=29, V=28) from live x86 flags into `state.nzcv`.
    /// When `invert_carry` is true (SUB/SBC/RSB/RSC/CMP), ARM C = !x86_CF.
    /// Clobbers `B0`, `B1`, `B2`, `B3`. Preserves `ACC`, `HI`, `RHS`.
    pub(super) fn emit_store_full_nzcv_from_flags(&mut self, invert_carry: bool) {
        let mut e = X86Emitter::new(&mut self.code);
        // Sample every flag via SETcc first — SETcc does not modify RFLAGS.
        e.emit_setcc(X86Cond::S, B0);
        e.emit_setcc(X86Cond::E, B1);
        e.emit_setcc(
            if invert_carry {
                X86Cond::Ae
            } else {
                X86Cond::B
            },
            B2,
        );
        e.emit_setcc(X86Cond::O, B3);

        e.emit_movzx(B0, B0, OpWidth::W8, OpWidth::W32);
        e.emit_shl_ri(B0, 31, OpWidth::W32);

        e.emit_movzx(B1, B1, OpWidth::W8, OpWidth::W32);
        e.emit_shl_ri(B1, 30, OpWidth::W32);
        e.emit_or_rr(B0, B1, OpWidth::W32);

        e.emit_movzx(B2, B2, OpWidth::W8, OpWidth::W32);
        e.emit_shl_ri(B2, 29, OpWidth::W32);
        e.emit_or_rr(B0, B2, OpWidth::W32);

        e.emit_movzx(B3, B3, OpWidth::W8, OpWidth::W32);
        e.emit_shl_ri(B3, 28, OpWidth::W32);
        e.emit_or_rr(B0, B3, OpWidth::W32);

        e.emit_mov_mr(STATE, A64_NZCV_OFFSET, B0, OpWidth::W64);
    }

    /// Update only N and Z in `state.nzcv` from `res_reg`, preserving C and V.
    /// Clobbers `B0`, `B1`, `B2`.
    pub(super) fn emit_update_nz_preserving_cv(&mut self, res_reg: PhysReg) {
        let mut e = X86Emitter::new(&mut self.code);
        e.emit_test_rr(res_reg, res_reg, OpWidth::W32);
        e.emit_setcc(X86Cond::S, B0);
        e.emit_setcc(X86Cond::E, B1);

        e.emit_movzx(B0, B0, OpWidth::W8, OpWidth::W32);
        e.emit_shl_ri(B0, 31, OpWidth::W32);

        e.emit_movzx(B1, B1, OpWidth::W8, OpWidth::W32);
        e.emit_shl_ri(B1, 30, OpWidth::W32);
        e.emit_or_rr(B0, B1, OpWidth::W32);

        e.emit_mov_rm(B2, STATE, A64_NZCV_OFFSET, OpWidth::W32);
        e.emit_and_ri(B2, 0x3000_0000, OpWidth::W32); // preserve C (bit 29) and V (bit 28)
        e.emit_or_rr(B0, B2, OpWidth::W32);
        e.emit_mov_mr(STATE, A64_NZCV_OFFSET, B0, OpWidth::W64);
    }

    /// Update N, Z (from `res_reg`) and C (from `carry_bit_reg` bit 0) in `state.nzcv`,
    /// preserving V (bit 28). Clobbers `B0`, `B1`, `B2`.
    /// `carry_bit_reg` must NOT be `B0` or `B1` or `B2` (or pass `HI`/`RHS`/`B3`).
    pub(super) fn emit_update_nzc_preserving_v(
        &mut self,
        res_reg: PhysReg,
        carry_bit_reg: PhysReg,
    ) {
        let mut e = X86Emitter::new(&mut self.code);
        e.emit_test_rr(res_reg, res_reg, OpWidth::W32);
        e.emit_setcc(X86Cond::S, B0);
        e.emit_setcc(X86Cond::E, B1);

        e.emit_movzx(B0, B0, OpWidth::W8, OpWidth::W32);
        e.emit_shl_ri(B0, 31, OpWidth::W32);

        e.emit_movzx(B1, B1, OpWidth::W8, OpWidth::W32);
        e.emit_shl_ri(B1, 30, OpWidth::W32);
        e.emit_or_rr(B0, B1, OpWidth::W32);

        e.emit_mov_rr(B1, carry_bit_reg, OpWidth::W32);
        e.emit_and_ri(B1, 1, OpWidth::W32);
        e.emit_shl_ri(B1, 29, OpWidth::W32);
        e.emit_or_rr(B0, B1, OpWidth::W32);

        e.emit_mov_rm(B2, STATE, A64_NZCV_OFFSET, OpWidth::W32);
        e.emit_and_ri(B2, 0x1000_0000, OpWidth::W32); // preserve V (bit 28)
        e.emit_or_rr(B0, B2, OpWidth::W32);
        e.emit_mov_mr(STATE, A64_NZCV_OFFSET, B0, OpWidth::W64);
    }

    /// Load ARM C flag (bit 29 of `state.nzcv`) into host `CF` (for ADC) or
    /// `!ARM_C` into host `CF` (for SBB/SBC/RSC when `invert_for_borrow` is true).
    /// Clobbers `B0`.
    pub(super) fn emit_load_arm_carry_to_cf(&mut self, invert_for_borrow: bool) {
        let mut e = X86Emitter::new(&mut self.code);
        e.emit_mov_rm(B0, STATE, A64_NZCV_OFFSET, OpWidth::W32);
        e.emit_shr_ri(B0, 29, OpWidth::W32);
        e.emit_and_ri(B0, 1, OpWidth::W32);
        if invert_for_borrow {
            // x86 borrow = !arm_c => CF = 1 iff B0 == 0 => CMP B0, 1 sets CF iff B0 < 1
            e.emit_cmp_ri(B0, 1, OpWidth::W32);
        } else {
            // CF = arm_c => ADD B0, 0xFFFFFFFF sets CF iff B0 != 0
            e.emit_add_ri(B0, -1, OpWidth::W32);
        }
    }

    /// Emit `Add`/`Sub` W32 with full NZCV or no flags.
    pub(super) fn lower_add_sub(
        &mut self,
        dst: VReg,
        src1: VReg,
        src2: &SrcOperand,
        flags: FlagUpdate,
        is_sub: bool,
    ) -> Result<(), LowerError> {
        if flags != FlagUpdate::None && !Self::is_full_nzcv(flags) {
            return Err(LowerError::UnsupportedOp {
                op: format!("AArch32 Add/Sub unsupported FlagUpdate {flags:?}"),
            });
        }
        self.load_vreg_w32(src1, ACC)?;
        self.load_src_w32(src2, RHS)?;
        {
            let mut e = X86Emitter::new(&mut self.code);
            if is_sub {
                e.emit_sub_rr(ACC, RHS, OpWidth::W32);
            } else {
                e.emit_add_rr(ACC, RHS, OpWidth::W32);
            }
        }
        if flags.updates_any() {
            self.emit_store_full_nzcv_from_flags(is_sub);
        }
        self.store_reg_w32(dst, ACC)
    }

    /// Emit `Adc`/`Sbb` W32 with ARM carry-in semantics.
    pub(super) fn lower_adc_sbc(
        &mut self,
        dst: VReg,
        src1: VReg,
        src2: &SrcOperand,
        flags: FlagUpdate,
        is_sbb: bool,
    ) -> Result<(), LowerError> {
        if flags != FlagUpdate::None && !Self::is_full_nzcv(flags) {
            return Err(LowerError::UnsupportedOp {
                op: format!("AArch32 Adc/Sbb unsupported FlagUpdate {flags:?}"),
            });
        }
        self.load_vreg_w32(src1, ACC)?;
        self.load_src_w32(src2, RHS)?;
        self.emit_load_arm_carry_to_cf(is_sbb);
        {
            let mut e = X86Emitter::new(&mut self.code);
            if is_sbb {
                e.emit_sbb_rr(ACC, RHS, OpWidth::W32);
            } else {
                e.emit_adc_rr(ACC, RHS, OpWidth::W32);
            }
        }
        if flags.updates_any() {
            self.emit_store_full_nzcv_from_flags(is_sbb);
        }
        self.store_reg_w32(dst, ACC)
    }

    /// Emit `Neg` W32 (`0 - src`), matching ARM `RSB Rd, Rn, #0` (C = !borrow = (src == 0)).
    pub(super) fn lower_neg(
        &mut self,
        dst: VReg,
        src: VReg,
        flags: FlagUpdate,
    ) -> Result<(), LowerError> {
        if flags != FlagUpdate::None && !Self::is_full_nzcv(flags) {
            return Err(LowerError::UnsupportedOp {
                op: format!("AArch32 Neg unsupported FlagUpdate {flags:?}"),
            });
        }
        self.load_vreg_w32(src, RHS)?;
        {
            let mut e = X86Emitter::new(&mut self.code);
            e.emit_xor_rr(ACC, ACC, OpWidth::W32);
            e.emit_sub_rr(ACC, RHS, OpWidth::W32);
        }
        if flags.updates_any() {
            self.emit_store_full_nzcv_from_flags(true);
        }
        self.store_reg_w32(dst, ACC)
    }

    /// Emit W32 logical op (`And`/`Or`/`Xor`/`AndNot`). Supports `None`,
    /// `Specific(SF|ZF)` (preserves C & V), and `All`/`Specific(NZCV)` (clears C & V).
    pub(super) fn lower_logic(
        &mut self,
        dst: VReg,
        src1: VReg,
        src2: &SrcOperand,
        flags: FlagUpdate,
        op: LogicOp,
    ) -> Result<(), LowerError> {
        let partial_nz = Self::partial_nz();
        if flags != FlagUpdate::None && flags != partial_nz && !Self::is_full_nzcv(flags) {
            return Err(LowerError::UnsupportedOp {
                op: format!("AArch32 logic unsupported FlagUpdate {flags:?}"),
            });
        }
        self.load_vreg_w32(src1, ACC)?;
        self.load_src_w32(src2, RHS)?;
        {
            let mut e = X86Emitter::new(&mut self.code);
            match op {
                LogicOp::And => e.emit_and_rr(ACC, RHS, OpWidth::W32),
                LogicOp::Or => e.emit_or_rr(ACC, RHS, OpWidth::W32),
                LogicOp::Xor => e.emit_xor_rr(ACC, RHS, OpWidth::W32),
                LogicOp::AndNot => {
                    e.emit_not(RHS, OpWidth::W32);
                    e.emit_and_rr(ACC, RHS, OpWidth::W32);
                }
            }
        }
        if flags == partial_nz {
            self.emit_update_nz_preserving_cv(ACC);
        } else if Self::is_full_nzcv(flags) {
            // Logical full NZCV clears C and V (x86 AND/OR/XOR cleared CF & OF).
            let mut e = X86Emitter::new(&mut self.code);
            e.emit_test_rr(ACC, ACC, OpWidth::W32);
            drop(e);
            self.emit_store_full_nzcv_from_flags(false);
        }
        self.store_reg_w32(dst, ACC)
    }

    pub(super) fn lower_cmp_cmn_test(
        &mut self,
        src1: VReg,
        src2: &SrcOperand,
        kind: CmpKind,
    ) -> Result<(), LowerError> {
        self.load_vreg_w32(src1, ACC)?;
        self.load_src_w32(src2, RHS)?;
        match kind {
            CmpKind::Cmp => {
                let mut e = X86Emitter::new(&mut self.code);
                e.emit_cmp_rr(ACC, RHS, OpWidth::W32);
                drop(e);
                self.emit_store_full_nzcv_from_flags(true);
            }
            CmpKind::Cmn => {
                let mut e = X86Emitter::new(&mut self.code);
                e.emit_add_rr(ACC, RHS, OpWidth::W32);
                drop(e);
                self.emit_store_full_nzcv_from_flags(false);
            }
            CmpKind::Test => {
                let mut e = X86Emitter::new(&mut self.code);
                e.emit_and_rr(ACC, RHS, OpWidth::W32);
                drop(e);
                self.emit_update_nz_preserving_cv(ACC);
            }
        }
        Ok(())
    }

    pub(super) fn lower_mul(
        &mut self,
        dst_lo: VReg,
        dst_hi: Option<VReg>,
        src1: VReg,
        src2: &SrcOperand,
        signed: bool,
        flags: FlagUpdate,
    ) -> Result<(), LowerError> {
        let partial_nz = Self::partial_nz();
        if flags != FlagUpdate::None && flags != partial_nz {
            return Err(LowerError::UnsupportedOp {
                op: format!("AArch32 Mul unsupported FlagUpdate {flags:?}"),
            });
        }
        if dst_hi.is_some() && flags.updates_any() {
            return Err(LowerError::UnsupportedOp {
                op: "AArch32 widening Mul with flags".into(),
            });
        }
        if dst_hi == Some(dst_lo) {
            return Err(LowerError::InvalidOperand {
                op: "AArch32 Mul".into(),
                operand: "dst_lo and dst_hi must be distinct".into(),
            });
        }
        self.load_vreg_w32(src1, ACC)?;
        self.load_src_w32(src2, RHS)?;
        {
            let mut e = X86Emitter::new(&mut self.code);
            if signed {
                e.emit_imul(RHS, OpWidth::W32); // EDX:EAX = EAX *s ECX
            } else {
                e.emit_mul(RHS, OpWidth::W32); // EDX:EAX = EAX *u ECX
            }
        }
        if flags == partial_nz {
            self.emit_update_nz_preserving_cv(ACC);
        }
        self.store_reg_w32(dst_lo, ACC)?;
        if let Some(hi) = dst_hi {
            self.store_reg_w32(hi, HI)?;
        }
        Ok(())
    }

    pub(super) fn lower_mul_acc(
        &mut self,
        dst: VReg,
        acc: VReg,
        src1: VReg,
        src2: VReg,
        subtract: bool,
    ) -> Result<(), LowerError> {
        self.load_vreg_w32(src1, ACC)?;
        self.load_vreg_w32(src2, RHS)?;
        self.load_vreg_w32(acc, HI)?;
        {
            let mut e = X86Emitter::new(&mut self.code);
            e.emit_imul_rr(ACC, RHS, OpWidth::W32);
            if subtract {
                e.emit_sub_rr(HI, ACC, OpWidth::W32);
                e.emit_mov_rr(ACC, HI, OpWidth::W32);
            } else {
                e.emit_add_rr(ACC, HI, OpWidth::W32);
            }
        }
        self.store_reg_w32(dst, ACC)
    }

    pub(super) fn lower_div(
        &mut self,
        quot: VReg,
        src1: VReg,
        src2: &SrcOperand,
        signed: bool,
    ) -> Result<(), LowerError> {
        // ARMv7 UDIV/SDIV: divisor == 0 yields 0; SDIV(INT32_MIN, -1) yields INT32_MIN.
        self.load_vreg_w32(src1, ACC)?;
        self.load_src_w32(src2, RHS)?;
        {
            let mut e = X86Emitter::new(&mut self.code);
            e.emit_test_rr(RHS, RHS, OpWidth::W32);
        }
        let div_zero = self.emit_jcc_placeholder(X86Cond::E);

        let overflow_skip = if signed {
            {
                let mut e = X86Emitter::new(&mut self.code);
                e.emit_cmp_ri(ACC, i32::MIN as i64, OpWidth::W32);
            }
            let not_min = self.emit_jcc_placeholder(X86Cond::Ne);
            {
                let mut e = X86Emitter::new(&mut self.code);
                e.emit_cmp_ri(RHS, -1, OpWidth::W32);
            }
            let is_ovf = self.emit_jcc_placeholder(X86Cond::E);
            self.patch_rel32_to_current(not_min)?;
            Some(is_ovf)
        } else {
            None
        };

        {
            let mut e = X86Emitter::new(&mut self.code);
            if signed {
                e.emit_cdq();
                e.emit_idiv(RHS, OpWidth::W32);
            } else {
                e.emit_xor_rr(HI, HI, OpWidth::W32);
                e.emit_div(RHS, OpWidth::W32);
            }
        }
        let done = self.emit_jmp_placeholder();

        self.patch_rel32_to_current(div_zero)?;
        {
            let mut e = X86Emitter::new(&mut self.code);
            e.emit_xor_rr(ACC, ACC, OpWidth::W32);
        }
        if let Some(ovf) = overflow_skip {
            let done2 = self.emit_jmp_placeholder();
            self.patch_rel32_to_current(ovf)?;
            // ACC already holds 0x8000_0000 (INT32_MIN).
            self.patch_rel32_to_current(done2)?;
        }
        self.patch_rel32_to_current(done)?;
        self.store_reg_w32(quot, ACC)
    }

    pub(super) fn lower_clz(&mut self, dst: VReg, src: VReg) -> Result<(), LowerError> {
        self.load_vreg_w32(src, RHS)?;
        {
            let mut e = X86Emitter::new(&mut self.code);
            e.emit_test_rr(RHS, RHS, OpWidth::W32);
        }
        let is_zero = self.emit_jcc_placeholder(X86Cond::E);
        {
            let mut e = X86Emitter::new(&mut self.code);
            e.emit_bsr(ACC, RHS, OpWidth::W32);
            e.emit_xor_ri(ACC, 31, OpWidth::W32);
        }
        let done = self.emit_jmp_placeholder();
        self.patch_rel32_to_current(is_zero)?;
        self.emit_mov_imm32(ACC, 32);
        self.patch_rel32_to_current(done)?;
        self.store_reg_w32(dst, ACC)
    }

    pub(super) fn lower_rbit(&mut self, dst: VReg, src: VReg) -> Result<(), LowerError> {
        // Portable 32-bit bit-reversal loop: 32 iterations shifting RHS right into ACC left.
        self.load_vreg_w32(src, RHS)?;
        {
            let mut e = X86Emitter::new(&mut self.code);
            e.emit_xor_rr(ACC, ACC, OpWidth::W32);
            e.emit_mov_ri(B0, 32, OpWidth::W32);
        }
        let loop_head = self.code.position();
        {
            let mut e = X86Emitter::new(&mut self.code);
            e.emit_shr_ri(RHS, 1, OpWidth::W32); // bit -> CF
            e.emit_adc_rr(ACC, ACC, OpWidth::W32); // ACC = (ACC << 1) | CF
            e.emit_sub_ri(B0, 1, OpWidth::W32);
        }
        let back_off = self.code.position();
        let rel = (loop_head as i64) - (back_off as i64 + 6);
        {
            let mut e = X86Emitter::new(&mut self.code);
            e.emit_jcc_rel32(X86Cond::Ne, rel as i32);
        }
        self.store_reg_w32(dst, ACC)
    }

    pub(super) fn lower_bfx(
        &mut self,
        dst: VReg,
        src: VReg,
        lsb: u8,
        width_bits: u8,
        sign_extend: bool,
    ) -> Result<(), LowerError> {
        if width_bits == 0 || u16::from(lsb) + u16::from(width_bits) > 32 {
            return Err(LowerError::InvalidOperand {
                op: "AArch32 Bfx".into(),
                operand: format!("lsb={lsb}, width_bits={width_bits}"),
            });
        }
        self.load_vreg_w32(src, ACC)?;
        let left = 32 - u16::from(lsb) - u16::from(width_bits);
        let right = 32 - u16::from(width_bits);
        {
            let mut e = X86Emitter::new(&mut self.code);
            if left != 0 {
                e.emit_shl_ri(ACC, left as u8, OpWidth::W32);
            }
            if right != 0 {
                if sign_extend {
                    e.emit_sar_ri(ACC, right as u8, OpWidth::W32);
                } else {
                    e.emit_shr_ri(ACC, right as u8, OpWidth::W32);
                }
            }
        }
        self.store_reg_w32(dst, ACC)
    }

    pub(super) fn lower_bfi(
        &mut self,
        dst: VReg,
        dst_in: VReg,
        src: VReg,
        lsb: u8,
        width_bits: u8,
    ) -> Result<(), LowerError> {
        if width_bits == 0 || u16::from(lsb) + u16::from(width_bits) > 32 {
            return Err(LowerError::InvalidOperand {
                op: "AArch32 Bfi".into(),
                operand: format!("lsb={lsb}, width_bits={width_bits}"),
            });
        }
        let field_mask: u32 = if width_bits == 32 {
            u32::MAX
        } else {
            (1u32 << width_bits) - 1
        };
        let positioned_mask: u32 = field_mask << lsb;
        self.load_vreg_w32(dst_in, ACC)?;
        self.load_vreg_w32(src, RHS)?;
        self.emit_mov_imm32(B0, !positioned_mask);
        self.emit_mov_imm32(B1, field_mask);
        {
            let mut e = X86Emitter::new(&mut self.code);
            e.emit_and_rr(ACC, B0, OpWidth::W32);
            e.emit_and_rr(RHS, B1, OpWidth::W32);
            if lsb != 0 {
                e.emit_shl_ri(RHS, lsb, OpWidth::W32);
            }
            e.emit_or_rr(ACC, RHS, OpWidth::W32);
        }
        self.store_reg_w32(dst, ACC)
    }

    pub(super) fn lower_extend(
        &mut self,
        dst: VReg,
        src: VReg,
        from_width: OpWidth,
        signed: bool,
    ) -> Result<(), LowerError> {
        if !matches!(from_width, OpWidth::W8 | OpWidth::W16) {
            return Err(LowerError::UnsupportedOp {
                op: format!("AArch32 extend from {from_width:?}"),
            });
        }
        self.load_vreg_w32(src, ACC)?;
        {
            let mut e = X86Emitter::new(&mut self.code);
            if signed {
                e.emit_movsx(ACC, ACC, from_width, OpWidth::W32);
            } else {
                e.emit_movzx(ACC, ACC, from_width, OpWidth::W32);
            }
        }
        self.store_reg_w32(dst, ACC)
    }

    /// Evaluate ARM `Condition` from `state.nzcv` into `dst` (0 or 1).
    /// Clobbers `B1`, `B2`.
    pub(super) fn emit_condition_to_reg(
        &mut self,
        cond: Condition,
        dst: PhysReg,
    ) -> Result<(), LowerError> {
        // NZCV in state.nzcv[31:28]: N=bit31, Z=bit30, C=bit29, V=bit28.
        let mut e = X86Emitter::new(&mut self.code);
        match cond {
            Condition::Always => {
                e.emit_mov_ri(dst, 1, OpWidth::W32);
            }
            Condition::Eq => {
                e.emit_mov_rm(dst, STATE, A64_NZCV_OFFSET, OpWidth::W32);
                e.emit_shr_ri(dst, 30, OpWidth::W32);
                e.emit_and_ri(dst, 1, OpWidth::W32);
            }
            Condition::Ne => {
                e.emit_mov_rm(dst, STATE, A64_NZCV_OFFSET, OpWidth::W32);
                e.emit_shr_ri(dst, 30, OpWidth::W32);
                e.emit_and_ri(dst, 1, OpWidth::W32);
                e.emit_xor_ri(dst, 1, OpWidth::W32);
            }
            Condition::Uge => {
                // CS / HS: C == 1
                e.emit_mov_rm(dst, STATE, A64_NZCV_OFFSET, OpWidth::W32);
                e.emit_shr_ri(dst, 29, OpWidth::W32);
                e.emit_and_ri(dst, 1, OpWidth::W32);
            }
            Condition::Ult => {
                // CC / LO: C == 0
                e.emit_mov_rm(dst, STATE, A64_NZCV_OFFSET, OpWidth::W32);
                e.emit_shr_ri(dst, 29, OpWidth::W32);
                e.emit_and_ri(dst, 1, OpWidth::W32);
                e.emit_xor_ri(dst, 1, OpWidth::W32);
            }
            Condition::Negative => {
                // MI: N == 1
                e.emit_mov_rm(dst, STATE, A64_NZCV_OFFSET, OpWidth::W32);
                e.emit_shr_ri(dst, 31, OpWidth::W32);
            }
            Condition::Positive => {
                // PL: N == 0
                e.emit_mov_rm(dst, STATE, A64_NZCV_OFFSET, OpWidth::W32);
                e.emit_shr_ri(dst, 31, OpWidth::W32);
                e.emit_xor_ri(dst, 1, OpWidth::W32);
            }
            Condition::Overflow => {
                // VS: V == 1
                e.emit_mov_rm(dst, STATE, A64_NZCV_OFFSET, OpWidth::W32);
                e.emit_shr_ri(dst, 28, OpWidth::W32);
                e.emit_and_ri(dst, 1, OpWidth::W32);
            }
            Condition::NoOverflow => {
                // VC: V == 0
                e.emit_mov_rm(dst, STATE, A64_NZCV_OFFSET, OpWidth::W32);
                e.emit_shr_ri(dst, 28, OpWidth::W32);
                e.emit_and_ri(dst, 1, OpWidth::W32);
                e.emit_xor_ri(dst, 1, OpWidth::W32);
            }
            Condition::Ugt => {
                // HI: C == 1 && Z == 0
                e.emit_mov_rm(B1, STATE, A64_NZCV_OFFSET, OpWidth::W32);
                e.emit_mov_rr(dst, B1, OpWidth::W32);
                e.emit_shr_ri(dst, 29, OpWidth::W32); // C in bit 0
                e.emit_shr_ri(B1, 30, OpWidth::W32); // Z in bit 0
                e.emit_xor_ri(B1, 1, OpWidth::W32); // !Z
                e.emit_and_rr(dst, B1, OpWidth::W32);
                e.emit_and_ri(dst, 1, OpWidth::W32);
            }
            Condition::Ule => {
                // LS: C == 0 || Z == 1
                e.emit_mov_rm(B1, STATE, A64_NZCV_OFFSET, OpWidth::W32);
                e.emit_mov_rr(dst, B1, OpWidth::W32);
                e.emit_shr_ri(dst, 29, OpWidth::W32);
                e.emit_xor_ri(dst, 1, OpWidth::W32); // !C
                e.emit_shr_ri(B1, 30, OpWidth::W32); // Z
                e.emit_or_rr(dst, B1, OpWidth::W32);
                e.emit_and_ri(dst, 1, OpWidth::W32);
            }
            Condition::Sge => {
                // GE: N == V
                e.emit_mov_rm(B1, STATE, A64_NZCV_OFFSET, OpWidth::W32);
                e.emit_mov_rr(dst, B1, OpWidth::W32);
                e.emit_shr_ri(dst, 31, OpWidth::W32); // N
                e.emit_shr_ri(B1, 28, OpWidth::W32); // V
                e.emit_xor_rr(dst, B1, OpWidth::W32); // N ^ V
                e.emit_xor_ri(dst, 1, OpWidth::W32);
                e.emit_and_ri(dst, 1, OpWidth::W32);
            }
            Condition::Slt => {
                // LT: N != V
                e.emit_mov_rm(B1, STATE, A64_NZCV_OFFSET, OpWidth::W32);
                e.emit_mov_rr(dst, B1, OpWidth::W32);
                e.emit_shr_ri(dst, 31, OpWidth::W32);
                e.emit_shr_ri(B1, 28, OpWidth::W32);
                e.emit_xor_rr(dst, B1, OpWidth::W32);
                e.emit_and_ri(dst, 1, OpWidth::W32);
            }
            Condition::Sgt => {
                // GT: Z == 0 && N == V
                e.emit_mov_rm(B1, STATE, A64_NZCV_OFFSET, OpWidth::W32);
                e.emit_mov_rr(dst, B1, OpWidth::W32);
                e.emit_shr_ri(dst, 31, OpWidth::W32); // N
                e.emit_mov_rr(B2, B1, OpWidth::W32);
                e.emit_shr_ri(B2, 28, OpWidth::W32); // V
                e.emit_xor_rr(dst, B2, OpWidth::W32);
                e.emit_xor_ri(dst, 1, OpWidth::W32); // N == V
                e.emit_shr_ri(B1, 30, OpWidth::W32); // Z
                e.emit_xor_ri(B1, 1, OpWidth::W32); // !Z
                e.emit_and_rr(dst, B1, OpWidth::W32);
                e.emit_and_ri(dst, 1, OpWidth::W32);
            }
            Condition::Sle => {
                // LE: Z == 1 || N != V
                e.emit_mov_rm(B1, STATE, A64_NZCV_OFFSET, OpWidth::W32);
                e.emit_mov_rr(dst, B1, OpWidth::W32);
                e.emit_shr_ri(dst, 31, OpWidth::W32);
                e.emit_mov_rr(B2, B1, OpWidth::W32);
                e.emit_shr_ri(B2, 28, OpWidth::W32);
                e.emit_xor_rr(dst, B2, OpWidth::W32); // N != V
                e.emit_shr_ri(B1, 30, OpWidth::W32); // Z
                e.emit_or_rr(dst, B1, OpWidth::W32);
                e.emit_and_ri(dst, 1, OpWidth::W32);
            }
            Condition::Parity | Condition::NoParity => {
                return Err(LowerError::UnsupportedOp {
                    op: format!("AArch32 unsupported condition {cond:?}"),
                });
            }
        }
        Ok(())
    }
}
