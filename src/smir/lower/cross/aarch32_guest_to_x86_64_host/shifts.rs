//! Exact AArch32 / Thumb shift lowering:
//! - Immediate `Shl`/`Shr`/`Sar`/`Ror` (including `amount == 32` carry/result rules)
//! - `ArmRegShift` (`count = amount & 0xFF`, `count == 0` preserves C, `c == 32`/`c > 32`)
//! - `ArmDpRegShift` (all 16 A32 data-processing register-shifted-register opcodes)

use crate::smir::ir::flags::FlagUpdate;
use crate::smir::ir::ops::ArmDpRegShiftKind;
use crate::smir::ir::types::{OpWidth, ShiftOp, SrcOperand, VReg};
use crate::smir::lower::LowerError;
use crate::smir::lower::x86_64::{X86Cond, X86Emitter};

use super::{A64_NZCV_OFFSET, ACC, ADDR, Aarch32X86_64Lowerer, B0, B1, B2, B3, HI, RHS, STATE};

impl Aarch32X86_64Lowerer {
    /// Lower immediate `Shl`/`Shr`/`Sar`/`Ror` with exact AArch32/Thumb carry rules.
    pub(super) fn lower_imm_shift(
        &mut self,
        dst: VReg,
        src: VReg,
        amount: &SrcOperand,
        shift: ShiftOp,
        flags: FlagUpdate,
    ) -> Result<(), LowerError> {
        let partial_nzc = Self::partial_nzc();
        let imm = match amount {
            SrcOperand::Imm(v) | SrcOperand::Imm64(v) => *v,
            _ => {
                return Err(LowerError::UnsupportedOp {
                    op: format!("AArch32 {shift:?} requires immediate shift count"),
                });
            }
        };
        if flags == FlagUpdate::None {
            if !(1..32).contains(&imm) {
                return Err(LowerError::UnsupportedOp {
                    op: format!("AArch32 {shift:?} without flags out-of-range count {imm}"),
                });
            }
            self.load_vreg_w32(src, ACC)?;
            let amt = imm as u8;
            {
                let mut e = X86Emitter::new(&mut self.code);
                match shift {
                    ShiftOp::Lsl => e.emit_shl_ri(ACC, amt, OpWidth::W32),
                    ShiftOp::Lsr => e.emit_shr_ri(ACC, amt, OpWidth::W32),
                    ShiftOp::Asr => e.emit_sar_ri(ACC, amt, OpWidth::W32),
                    ShiftOp::Ror => e.emit_ror_ri(ACC, amt, OpWidth::W32),
                    ShiftOp::Rrx => {
                        return Err(LowerError::UnsupportedOp {
                            op: "AArch32 RRX".into(),
                        });
                    }
                }
            }
            return self.store_reg_w32(dst, ACC);
        }

        if flags != partial_nzc || matches!(shift, ShiftOp::Ror | ShiftOp::Rrx) {
            return Err(LowerError::UnsupportedOp {
                op: format!("AArch32 {shift:?} unsupported FlagUpdate {flags:?}"),
            });
        }
        if !(1..=32).contains(&imm) {
            return Err(LowerError::UnsupportedOp {
                op: format!("AArch32 {shift:?} with flags out-of-range count {imm}"),
            });
        }

        self.load_vreg_w32(src, ACC)?;
        if imm == 32 {
            // Exact ARMv7 shift-by-32 rules:
            // LSL #32: result = 0, C = src[0]
            // LSR #32: result = 0, C = src[31]
            // ASR #32: result = (src as i32 >> 31), C = src[31]
            let mut e = X86Emitter::new(&mut self.code);
            match shift {
                ShiftOp::Lsl => {
                    e.emit_mov_rr(HI, ACC, OpWidth::W32);
                    e.emit_and_ri(HI, 1, OpWidth::W32);
                    e.emit_xor_rr(ACC, ACC, OpWidth::W32);
                }
                ShiftOp::Lsr => {
                    e.emit_mov_rr(HI, ACC, OpWidth::W32);
                    e.emit_shr_ri(HI, 31, OpWidth::W32);
                    e.emit_xor_rr(ACC, ACC, OpWidth::W32);
                }
                ShiftOp::Asr => {
                    e.emit_mov_rr(HI, ACC, OpWidth::W32);
                    e.emit_shr_ri(HI, 31, OpWidth::W32);
                    e.emit_sar_ri(ACC, 31, OpWidth::W32);
                }
                _ => unreachable!(),
            }
        } else {
            let amt = imm as u8;
            let mut e = X86Emitter::new(&mut self.code);
            match shift {
                ShiftOp::Lsl => {
                    e.emit_shl_ri(ACC, amt, OpWidth::W32);
                    e.emit_setcc(X86Cond::B, HI);
                    e.emit_movzx(HI, HI, OpWidth::W8, OpWidth::W32);
                }
                ShiftOp::Lsr => {
                    e.emit_shr_ri(ACC, amt, OpWidth::W32);
                    e.emit_setcc(X86Cond::B, HI);
                    e.emit_movzx(HI, HI, OpWidth::W8, OpWidth::W32);
                }
                ShiftOp::Asr => {
                    e.emit_sar_ri(ACC, amt, OpWidth::W32);
                    e.emit_setcc(X86Cond::B, HI);
                    e.emit_movzx(HI, HI, OpWidth::W8, OpWidth::W32);
                }
                _ => unreachable!(),
            }
        }
        self.emit_update_nzc_preserving_v(ACC, HI);
        self.store_reg_w32(dst, ACC)
    }

    /// Compute ARM `shift_c(value: ACC, shift, count: RHS & 0xFF, carry_in: state.nzcv[29])`
    /// leaving `(shifted_value in ACC, carry_out (0/1) in HI)`.
    /// Preserves `ADDR` and `B3` (so `ArmDpRegShift` can hold `lhs` in `ADDR`!).
    /// Clobbers `ACC`, `RHS`, `HI`, `B0`.
    pub(super) fn emit_arm_shift_c(&mut self, shift: ShiftOp) -> Result<(), LowerError> {
        if matches!(shift, ShiftOp::Rrx) {
            return Err(LowerError::UnsupportedOp {
                op: "AArch32 RRX shift".into(),
            });
        }
        // Load carry_in = (state.nzcv >> 29) & 1 into HI; mask count to low 8 bits in RHS (ECX).
        {
            let mut e = X86Emitter::new(&mut self.code);
            e.emit_mov_rm(HI, STATE, A64_NZCV_OFFSET, OpWidth::W32);
            e.emit_shr_ri(HI, 29, OpWidth::W32);
            e.emit_and_ri(HI, 1, OpWidth::W32);
            e.emit_and_ri(RHS, 0xff, OpWidth::W32);
            e.emit_test_rr(RHS, RHS, OpWidth::W32);
        }
        // count == 0: result = ACC, carry = carry_in (HI)
        let count_zero = self.emit_jcc_placeholder(X86Cond::E);

        match shift {
            ShiftOp::Lsl => {
                {
                    let mut e = X86Emitter::new(&mut self.code);
                    e.emit_cmp_ri(RHS, 32, OpWidth::W32);
                }
                let ge32 = self.emit_jcc_placeholder(X86Cond::Ae);
                // 1..=31: x86 SHL r32, cl sets CF to last bit shifted out!
                {
                    let mut e = X86Emitter::new(&mut self.code);
                    e.emit_shl_cl(ACC, OpWidth::W32);
                    e.emit_setcc(X86Cond::B, HI);
                    e.emit_movzx(HI, HI, OpWidth::W8, OpWidth::W32);
                }
                let done1 = self.emit_jmp_placeholder();

                self.patch_rel32_to_current(ge32)?;
                let gt32 = self.emit_jcc_placeholder(X86Cond::A);
                // count == 32: carry = ACC & 1, result = 0
                {
                    let mut e = X86Emitter::new(&mut self.code);
                    e.emit_mov_rr(HI, ACC, OpWidth::W32);
                    e.emit_and_ri(HI, 1, OpWidth::W32);
                    e.emit_xor_rr(ACC, ACC, OpWidth::W32);
                }
                let done2 = self.emit_jmp_placeholder();

                // count > 32: carry = 0, result = 0
                self.patch_rel32_to_current(gt32)?;
                {
                    let mut e = X86Emitter::new(&mut self.code);
                    e.emit_xor_rr(ACC, ACC, OpWidth::W32);
                    e.emit_xor_rr(HI, HI, OpWidth::W32);
                }
                self.patch_rel32_to_current(done1)?;
                self.patch_rel32_to_current(done2)?;
            }
            ShiftOp::Lsr => {
                {
                    let mut e = X86Emitter::new(&mut self.code);
                    e.emit_cmp_ri(RHS, 32, OpWidth::W32);
                }
                let ge32 = self.emit_jcc_placeholder(X86Cond::Ae);
                // 1..=31: x86 SHR r32, cl sets CF to last bit shifted out!
                {
                    let mut e = X86Emitter::new(&mut self.code);
                    e.emit_shr_cl(ACC, OpWidth::W32);
                    e.emit_setcc(X86Cond::B, HI);
                    e.emit_movzx(HI, HI, OpWidth::W8, OpWidth::W32);
                }
                let done1 = self.emit_jmp_placeholder();

                self.patch_rel32_to_current(ge32)?;
                let gt32 = self.emit_jcc_placeholder(X86Cond::A);
                // count == 32: carry = ACC[31], result = 0
                {
                    let mut e = X86Emitter::new(&mut self.code);
                    e.emit_mov_rr(HI, ACC, OpWidth::W32);
                    e.emit_shr_ri(HI, 31, OpWidth::W32);
                    e.emit_xor_rr(ACC, ACC, OpWidth::W32);
                }
                let done2 = self.emit_jmp_placeholder();

                // count > 32: carry = 0, result = 0
                self.patch_rel32_to_current(gt32)?;
                {
                    let mut e = X86Emitter::new(&mut self.code);
                    e.emit_xor_rr(ACC, ACC, OpWidth::W32);
                    e.emit_xor_rr(HI, HI, OpWidth::W32);
                }
                self.patch_rel32_to_current(done1)?;
                self.patch_rel32_to_current(done2)?;
            }
            ShiftOp::Asr => {
                {
                    let mut e = X86Emitter::new(&mut self.code);
                    e.emit_cmp_ri(RHS, 32, OpWidth::W32);
                }
                let ge32 = self.emit_jcc_placeholder(X86Cond::Ae);
                // 1..=31: x86 SAR r32, cl sets CF to last bit shifted out!
                {
                    let mut e = X86Emitter::new(&mut self.code);
                    e.emit_sar_cl(ACC, OpWidth::W32);
                    e.emit_setcc(X86Cond::B, HI);
                    e.emit_movzx(HI, HI, OpWidth::W8, OpWidth::W32);
                }
                let done1 = self.emit_jmp_placeholder();

                // count >= 32: carry = ACC[31], result = ACC >>s 31 (0 or 0xffffffff)
                self.patch_rel32_to_current(ge32)?;
                {
                    let mut e = X86Emitter::new(&mut self.code);
                    e.emit_mov_rr(HI, ACC, OpWidth::W32);
                    e.emit_shr_ri(HI, 31, OpWidth::W32);
                    e.emit_sar_ri(ACC, 31, OpWidth::W32);
                }
                self.patch_rel32_to_current(done1)?;
            }
            ShiftOp::Ror => {
                // count > 0 (since count == 0 jumped to count_zero):
                // ARM ROR: m = count & 31.
                // Note x86 ROR r32, cl already masks CL by 31 (so when m == 0,
                // ACC is unchanged, and ARM carry = result[31] for ALL count > 0!).
                // Verify: if count == 32, m = 0, result = val, carry = val[31] == result[31].
                // If 1 <= m <= 31, result = val.rotate_right(m), carry = val[m-1] == result[31].
                // So for EVERY count > 0, carry = result[31]!
                let mut e = X86Emitter::new(&mut self.code);
                e.emit_ror_cl(ACC, OpWidth::W32);
                e.emit_mov_rr(HI, ACC, OpWidth::W32);
                e.emit_shr_ri(HI, 31, OpWidth::W32);
            }
            ShiftOp::Rrx => unreachable!(),
        }

        self.patch_rel32_to_current(count_zero)?;
        Ok(())
    }

    pub(super) fn lower_arm_reg_shift(
        &mut self,
        dst: VReg,
        src: VReg,
        amount: &SrcOperand,
        shift: ShiftOp,
        flags: FlagUpdate,
    ) -> Result<(), LowerError> {
        let partial_nzc = Self::partial_nzc();
        if flags != FlagUpdate::None && flags != partial_nzc {
            return Err(LowerError::UnsupportedOp {
                op: format!("AArch32 ArmRegShift unsupported FlagUpdate {flags:?}"),
            });
        }
        match amount {
            SrcOperand::Imm(_) | SrcOperand::Imm64(_) | SrcOperand::Reg(_) => {}
            _ => {
                return Err(LowerError::UnsupportedOp {
                    op: format!("AArch32 ArmRegShift unsupported amount {amount:?}"),
                });
            }
        }
        self.load_vreg_w32(src, ACC)?;
        self.load_src_w32(amount, RHS)?;
        self.emit_arm_shift_c(shift)?;
        if flags == partial_nzc {
            self.emit_update_nzc_preserving_v(ACC, HI);
        }
        self.store_reg_w32(dst, ACC)
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn lower_arm_dp_reg_shift(
        &mut self,
        kind: ArmDpRegShiftKind,
        dst: Option<VReg>,
        rn: Option<VReg>,
        rm: VReg,
        rs: VReg,
        shift: ShiftOp,
        flags: FlagUpdate,
    ) -> Result<(), LowerError> {
        if dst.is_some() != kind.writes_result() || rn.is_some() != kind.uses_rn() {
            return Err(LowerError::InvalidOperand {
                op: format!("ArmDpRegShift {kind:?}"),
                operand: "dst/rn presence mismatch".into(),
            });
        }
        let partial_nzc = Self::partial_nzc();
        if flags != FlagUpdate::None {
            let valid = if kind.is_logical() {
                flags == partial_nzc
            } else {
                Self::is_full_nzcv(flags)
            };
            if !valid {
                return Err(LowerError::UnsupportedOp {
                    op: format!("ArmDpRegShift {kind:?} unsupported FlagUpdate {flags:?}"),
                });
            }
        }

        // Snapshot all source operands before writing any destination.
        // Hold `lhs` (rn) in `ADDR` (preserved across `emit_arm_shift_c`).
        if let Some(rn_reg) = rn {
            self.load_vreg_w32(rn_reg, ADDR)?;
        }
        self.load_vreg_w32(rm, ACC)?;
        self.load_vreg_w32(rs, RHS)?;
        self.emit_arm_shift_c(shift)?;
        // Now: ACC = shifted, HI = shifter_carry (0/1), ADDR = lhs (if used).
        // Save shifter_carry in B3 for logical flag updates.
        {
            let mut e = X86Emitter::new(&mut self.code);
            e.emit_mov_rr(B3, HI, OpWidth::W32);
        }

        match kind {
            ArmDpRegShiftKind::And | ArmDpRegShiftKind::Tst => {
                let mut e = X86Emitter::new(&mut self.code);
                e.emit_and_rr(ACC, ADDR, OpWidth::W32);
            }
            ArmDpRegShiftKind::Eor | ArmDpRegShiftKind::Teq => {
                let mut e = X86Emitter::new(&mut self.code);
                e.emit_xor_rr(ACC, ADDR, OpWidth::W32);
            }
            ArmDpRegShiftKind::Orr => {
                let mut e = X86Emitter::new(&mut self.code);
                e.emit_or_rr(ACC, ADDR, OpWidth::W32);
            }
            ArmDpRegShiftKind::Mov => {}
            ArmDpRegShiftKind::Bic => {
                let mut e = X86Emitter::new(&mut self.code);
                e.emit_not(ACC, OpWidth::W32);
                e.emit_and_rr(ACC, ADDR, OpWidth::W32);
            }
            ArmDpRegShiftKind::Mvn => {
                let mut e = X86Emitter::new(&mut self.code);
                e.emit_not(ACC, OpWidth::W32);
            }
            ArmDpRegShiftKind::Sub | ArmDpRegShiftKind::Cmp => {
                // lhs - shifted
                let mut e = X86Emitter::new(&mut self.code);
                e.emit_mov_rr(RHS, ACC, OpWidth::W32);
                e.emit_mov_rr(ACC, ADDR, OpWidth::W32);
                e.emit_sub_rr(ACC, RHS, OpWidth::W32);
                drop(e);
                if flags.updates_any() {
                    self.emit_store_full_nzcv_from_flags(true);
                }
            }
            ArmDpRegShiftKind::Rsb => {
                // shifted - lhs
                let mut e = X86Emitter::new(&mut self.code);
                e.emit_sub_rr(ACC, ADDR, OpWidth::W32);
                drop(e);
                if flags.updates_any() {
                    self.emit_store_full_nzcv_from_flags(true);
                }
            }
            ArmDpRegShiftKind::Add | ArmDpRegShiftKind::Cmn => {
                let mut e = X86Emitter::new(&mut self.code);
                e.emit_add_rr(ACC, ADDR, OpWidth::W32);
                drop(e);
                if flags.updates_any() {
                    self.emit_store_full_nzcv_from_flags(false);
                }
            }
            ArmDpRegShiftKind::Adc => {
                self.emit_load_arm_carry_to_cf(false);
                let mut e = X86Emitter::new(&mut self.code);
                e.emit_adc_rr(ACC, ADDR, OpWidth::W32);
                drop(e);
                if flags.updates_any() {
                    self.emit_store_full_nzcv_from_flags(false);
                }
            }
            ArmDpRegShiftKind::Sbc => {
                // lhs - shifted - !C
                {
                    let mut e = X86Emitter::new(&mut self.code);
                    e.emit_mov_rr(RHS, ACC, OpWidth::W32);
                    e.emit_mov_rr(ACC, ADDR, OpWidth::W32);
                }
                self.emit_load_arm_carry_to_cf(true);
                {
                    let mut e = X86Emitter::new(&mut self.code);
                    e.emit_sbb_rr(ACC, RHS, OpWidth::W32);
                }
                if flags.updates_any() {
                    self.emit_store_full_nzcv_from_flags(true);
                }
            }
            ArmDpRegShiftKind::Rsc => {
                // shifted - lhs - !C
                self.emit_load_arm_carry_to_cf(true);
                {
                    let mut e = X86Emitter::new(&mut self.code);
                    e.emit_sbb_rr(ACC, ADDR, OpWidth::W32);
                }
                if flags.updates_any() {
                    self.emit_store_full_nzcv_from_flags(true);
                }
            }
        }

        if kind.is_logical() && flags == partial_nzc {
            // Note: `emit_update_nzc_preserving_v` clobbers B0/B1/B2, reads B3.
            self.emit_update_nzc_preserving_v(ACC, B3);
        }

        if let Some(dst_reg) = dst {
            self.store_reg_w32(dst_reg, ACC)?;
        }
        Ok(())
    }
}
