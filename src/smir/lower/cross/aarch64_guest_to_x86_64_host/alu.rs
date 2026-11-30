//! Scalar ALU, shifts, multiplies, divides, bit manipulation, CRC32C,
//! conditional moves, flags, and NZCV/FPCR/FPSR system register access.

use crate::smir::ir::flags::FlagUpdate;
use crate::smir::ir::types::{Condition, ExtendOp, OpWidth, ShiftOp, SrcOperand, VReg};
use crate::smir::lower::LowerError;
use crate::smir::lower::regalloc::PhysReg;
use crate::smir::lower::x86_64::{X86Cond, X86Emitter};

use super::{
    A64_FPCR_OFFSET, A64_FPSR_OFFSET, A64_NZCV_OFFSET, ACC, Aarch64X86_64Lowerer, B0, B1, B2, B3,
    FlagForm, HI, LogicForm, NZCV_C, NZCV_N, NZCV_V, NZCV_Z, RHS, STATE,
};

const SYSREG_NZCV: u32 = (3 << 14) | (3 << 11) | (4 << 7) | (2 << 3);
const SYSREG_FPCR: u32 = (3 << 14) | (3 << 11) | (4 << 7) | (4 << 3);
const SYSREG_FPSR: u32 = SYSREG_FPCR | 1;

impl Aarch64X86_64Lowerer {
    pub(super) fn emit_add_i64_to_reg(&mut self, reg: PhysReg, imm: i64) {
        if imm == 0 {
            return;
        }
        let mut e = X86Emitter::new(&mut self.code);
        if i32::try_from(imm).is_ok() {
            e.emit_add_ri(reg, imm, OpWidth::W64);
        } else {
            drop(e);
            self.emit_mov_imm(B2, imm, OpWidth::W64);
            let mut e = X86Emitter::new(&mut self.code);
            e.emit_add_rr(reg, B2, OpWidth::W64);
        }
    }

    pub(super) fn emit_extend_in_place(
        &mut self,
        reg: PhysReg,
        extend: ExtendOp,
        width: OpWidth,
    ) -> Result<(), LowerError> {
        let mut e = X86Emitter::new(&mut self.code);
        match extend {
            ExtendOp::Uxtb => e.emit_movzx(reg, reg, OpWidth::W8, width),
            ExtendOp::Uxth => e.emit_movzx(reg, reg, OpWidth::W16, width),
            ExtendOp::Uxtw => e.emit_mov_rr(reg, reg, OpWidth::W32),
            ExtendOp::Uxtx => {}
            ExtendOp::Sxtb => e.emit_movsx(reg, reg, OpWidth::W8, width),
            ExtendOp::Sxth => e.emit_movsx(reg, reg, OpWidth::W16, width),
            ExtendOp::Sxtw => e.emit_movsx(reg, reg, OpWidth::W32, width),
            ExtendOp::Sxtx => {}
        }
        Ok(())
    }

    pub(super) fn emit_shift_imm(
        &mut self,
        reg: PhysReg,
        shift: ShiftOp,
        amount: u8,
        width: OpWidth,
    ) -> Result<(), LowerError> {
        if amount == 0 {
            return Ok(());
        }
        let mut e = X86Emitter::new(&mut self.code);
        match shift {
            ShiftOp::Lsl => e.emit_shl_ri(reg, amount, width),
            ShiftOp::Lsr => e.emit_shr_ri(reg, amount, width),
            ShiftOp::Asr => e.emit_sar_ri(reg, amount, width),
            ShiftOp::Ror | ShiftOp::Rrx => e.emit_ror_ri(reg, amount, width),
        }
        Ok(())
    }

    pub(super) fn emit_shift_src(
        &mut self,
        reg: PhysReg,
        amount: &SrcOperand,
        kind: ShiftOp,
        width: OpWidth,
    ) -> Result<(), LowerError> {
        match amount {
            SrcOperand::Imm(value) | SrcOperand::Imm64(value) => {
                self.emit_shift_imm(reg, kind, *value as u8, width)
            }
            _ => {
                self.load_src_to(amount, RHS, width)?;
                let mut e = X86Emitter::new(&mut self.code);
                match kind {
                    ShiftOp::Lsl => e.emit_shl_cl(reg, width),
                    ShiftOp::Lsr => e.emit_shr_cl(reg, width),
                    ShiftOp::Asr => e.emit_sar_cl(reg, width),
                    ShiftOp::Ror | ShiftOp::Rrx => e.emit_ror_cl(reg, width),
                }
                Ok(())
            }
        }
    }

    pub(super) fn lower_rol(
        &mut self,
        dst: VReg,
        src: VReg,
        amount: &SrcOperand,
        width: OpWidth,
        flags: FlagUpdate,
    ) -> Result<(), LowerError> {
        Self::ensure_bitmanip_width(width, "Rol")?;
        self.load_vreg_to(src, ACC, width)?;
        match amount {
            SrcOperand::Imm(value) | SrcOperand::Imm64(value) => {
                let shift = *value as u8;
                if shift != 0 {
                    let mut e = X86Emitter::new(&mut self.code);
                    e.emit_rol_ri(ACC, shift, width);
                }
            }
            _ => {
                self.load_src_to(amount, RHS, width)?;
                let mut e = X86Emitter::new(&mut self.code);
                e.emit_rol_cl(ACC, width);
            }
        }
        self.store_reg_to(dst, ACC, width)?;
        if flags.updates_any() {
            self.emit_nzcv_from_flags(FlagForm::Logic);
        }
        Ok(())
    }

    fn ensure_div_width(width: OpWidth, op: &'static str) -> Result<(), LowerError> {
        match width {
            OpWidth::W32 | OpWidth::W64 => Ok(()),
            _ => Err(LowerError::UnsupportedOp {
                op: format!("AArch64 {op} width {width:?}"),
            }),
        }
    }

    pub(super) fn lower_divu(
        &mut self,
        quot: VReg,
        rem: Option<VReg>,
        src1: VReg,
        src2: &SrcOperand,
        width: OpWidth,
    ) -> Result<(), LowerError> {
        Self::ensure_div_width(width, "DivU")?;
        self.load_src_to(src2, RHS, width)?;
        {
            let mut e = X86Emitter::new(&mut self.code);
            e.emit_test_rr(RHS, RHS, width);
        }
        let div_path = self.emit_jcc_placeholder(X86Cond::Ne);
        self.emit_mov_imm(ACC, 0, width);
        self.store_reg_to(quot, ACC, width)?;
        if let Some(rem) = rem {
            self.store_reg_to(rem, ACC, width)?;
        }
        let done = self.emit_jmp_placeholder();

        self.patch_rel32_to_current(div_path)?;
        self.load_vreg_to(src1, ACC, width)?;
        {
            let mut e = X86Emitter::new(&mut self.code);
            e.emit_zero_rdx();
            e.emit_div(RHS, width);
        }
        self.store_reg_to(quot, ACC, width)?;
        if let Some(rem) = rem {
            self.store_reg_to(rem, HI, width)?;
        }

        self.patch_rel32_to_current(done)
    }

    pub(super) fn lower_divs(
        &mut self,
        quot: VReg,
        rem: Option<VReg>,
        src1: VReg,
        src2: &SrcOperand,
        width: OpWidth,
    ) -> Result<(), LowerError> {
        Self::ensure_div_width(width, "DivS")?;
        self.load_src_to(src2, RHS, width)?;
        {
            let mut e = X86Emitter::new(&mut self.code);
            e.emit_test_rr(RHS, RHS, width);
        }
        let nonzero_path = self.emit_jcc_placeholder(X86Cond::Ne);
        self.emit_mov_imm(ACC, 0, width);
        self.store_reg_to(quot, ACC, width)?;
        if let Some(rem) = rem {
            self.store_reg_to(rem, ACC, width)?;
        }
        let zero_done = self.emit_jmp_placeholder();

        self.patch_rel32_to_current(nonzero_path)?;
        self.load_vreg_to(src1, ACC, width)?;
        let signed_min = match width {
            OpWidth::W32 => i32::MIN as i64,
            OpWidth::W64 => i64::MIN,
            _ => unreachable!(),
        };
        self.emit_mov_imm(B1, signed_min, width);
        {
            let mut e = X86Emitter::new(&mut self.code);
            e.emit_cmp_rr(ACC, B1, width);
        }
        let not_min = self.emit_jcc_placeholder(X86Cond::Ne);
        {
            let mut e = X86Emitter::new(&mut self.code);
            e.emit_cmp_ri(RHS, -1, width);
        }
        let not_overflow = self.emit_jcc_placeholder(X86Cond::Ne);
        self.store_reg_to(quot, ACC, width)?;
        if let Some(rem) = rem {
            self.emit_mov_imm(B1, 0, width);
            self.store_reg_to(rem, B1, width)?;
        }
        let overflow_done = self.emit_jmp_placeholder();

        self.patch_rel32_to_current(not_min)?;
        self.patch_rel32_to_current(not_overflow)?;
        {
            let mut e = X86Emitter::new(&mut self.code);
            match width {
                OpWidth::W32 => e.emit_cdq(),
                OpWidth::W64 => e.emit_cqo(),
                _ => unreachable!(),
            }
            e.emit_idiv(RHS, width);
        }
        self.store_reg_to(quot, ACC, width)?;
        if let Some(rem) = rem {
            self.store_reg_to(rem, HI, width)?;
        }

        self.patch_rel32_to_current(zero_done)?;
        self.patch_rel32_to_current(overflow_done)
    }

    pub(super) fn emit_nzcv_from_flags(&mut self, form: FlagForm) {
        let mut e = X86Emitter::new(&mut self.code);
        e.emit_setcc(X86Cond::S, B0);
        e.emit_setcc(X86Cond::E, B1);
        match form {
            FlagForm::Add => e.emit_setcc(X86Cond::B, B2),
            FlagForm::Sub => e.emit_setcc(X86Cond::Ae, B2),
            FlagForm::Logic => e.emit_mov_ri(B2, 0, OpWidth::W32),
        }
        match form {
            FlagForm::Add | FlagForm::Sub => e.emit_setcc(X86Cond::O, B3),
            FlagForm::Logic => e.emit_mov_ri(B3, 0, OpWidth::W32),
        }
        e.emit_movzx(B0, B0, OpWidth::W8, OpWidth::W64);
        e.emit_movzx(B1, B1, OpWidth::W8, OpWidth::W64);
        e.emit_movzx(B2, B2, OpWidth::W8, OpWidth::W64);
        e.emit_movzx(B3, B3, OpWidth::W8, OpWidth::W64);
        e.emit_shl_ri(B0, 31, OpWidth::W64);
        e.emit_shl_ri(B1, 30, OpWidth::W64);
        e.emit_shl_ri(B2, 29, OpWidth::W64);
        e.emit_shl_ri(B3, 28, OpWidth::W64);
        e.emit_or_rr(B0, B1, OpWidth::W64);
        e.emit_or_rr(B0, B2, OpWidth::W64);
        e.emit_or_rr(B0, B3, OpWidth::W64);
        e.emit_mov_mr(STATE, A64_NZCV_OFFSET, B0, OpWidth::W32);
    }

    fn emit_nzcv_test_to_bool(&mut self, mask: i64, set: bool, dst: PhysReg) {
        let mut e = X86Emitter::new(&mut self.code);
        e.emit_mov_rm(B2, STATE, A64_NZCV_OFFSET, OpWidth::W32);
        e.emit_test_ri(B2, mask, OpWidth::W32);
        e.emit_setcc(if set { X86Cond::Ne } else { X86Cond::E }, dst);
        e.emit_movzx(dst, dst, OpWidth::W8, OpWidth::W64);
    }

    fn emit_cf_from_nzcv_c(&mut self, invert: bool) -> Result<(), LowerError> {
        {
            let mut e = X86Emitter::new(&mut self.code);
            e.emit_mov_rm(B0, STATE, A64_NZCV_OFFSET, OpWidth::W32);
            e.emit_test_ri(B0, NZCV_C, OpWidth::W32);
        }
        let c_set = self.emit_jcc_placeholder(X86Cond::Ne);
        {
            let mut e = X86Emitter::new(&mut self.code);
            if invert {
                e.emit_stc();
            } else {
                e.emit_clc();
            }
        }
        let done = self.emit_jmp_placeholder();
        self.patch_rel32_to_current(c_set)?;
        {
            let mut e = X86Emitter::new(&mut self.code);
            if invert {
                e.emit_clc();
            } else {
                e.emit_stc();
            }
        }
        self.patch_rel32_to_current(done)
    }

    pub(super) fn emit_condition_to_reg(
        &mut self,
        cond: Condition,
        dst: PhysReg,
    ) -> Result<(), LowerError> {
        match cond {
            Condition::Always => {
                let mut e = X86Emitter::new(&mut self.code);
                e.emit_mov_ri(dst, 1, OpWidth::W64);
            }
            Condition::Eq => self.emit_nzcv_test_to_bool(NZCV_Z, true, dst),
            Condition::Ne => self.emit_nzcv_test_to_bool(NZCV_Z, false, dst),
            Condition::Uge => self.emit_nzcv_test_to_bool(NZCV_C, true, dst),
            Condition::Ult => self.emit_nzcv_test_to_bool(NZCV_C, false, dst),
            Condition::Negative => self.emit_nzcv_test_to_bool(NZCV_N, true, dst),
            Condition::Positive => self.emit_nzcv_test_to_bool(NZCV_N, false, dst),
            Condition::Overflow => self.emit_nzcv_test_to_bool(NZCV_V, true, dst),
            Condition::NoOverflow => self.emit_nzcv_test_to_bool(NZCV_V, false, dst),
            Condition::Ule => {
                self.emit_nzcv_test_to_bool(NZCV_C, false, B0);
                self.emit_nzcv_test_to_bool(NZCV_Z, true, B1);
                let mut e = X86Emitter::new(&mut self.code);
                e.emit_or_rr(B0, B1, OpWidth::W8);
                e.emit_movzx(dst, B0, OpWidth::W8, OpWidth::W64);
            }
            Condition::Ugt => {
                self.emit_nzcv_test_to_bool(NZCV_C, true, B0);
                self.emit_nzcv_test_to_bool(NZCV_Z, false, B1);
                let mut e = X86Emitter::new(&mut self.code);
                e.emit_and_rr(B0, B1, OpWidth::W8);
                e.emit_movzx(dst, B0, OpWidth::W8, OpWidth::W64);
            }
            Condition::Slt | Condition::Sge | Condition::Sle | Condition::Sgt => {
                self.emit_nzcv_test_to_bool(NZCV_N, true, B0);
                self.emit_nzcv_test_to_bool(NZCV_V, true, B1);
                {
                    let mut e = X86Emitter::new(&mut self.code);
                    e.emit_xor_rr(B0, B1, OpWidth::W8);
                    if matches!(cond, Condition::Sge | Condition::Sgt) {
                        e.emit_xor_ri(B0, 1, OpWidth::W8);
                    }
                }
                if matches!(cond, Condition::Sle) {
                    self.emit_nzcv_test_to_bool(NZCV_Z, true, B1);
                    let mut e = X86Emitter::new(&mut self.code);
                    e.emit_or_rr(B0, B1, OpWidth::W8);
                } else if matches!(cond, Condition::Sgt) {
                    self.emit_nzcv_test_to_bool(NZCV_Z, false, B1);
                    let mut e = X86Emitter::new(&mut self.code);
                    e.emit_and_rr(B0, B1, OpWidth::W8);
                }
                let mut e = X86Emitter::new(&mut self.code);
                e.emit_movzx(dst, B0, OpWidth::W8, OpWidth::W64);
            }
            Condition::Parity | Condition::NoParity => {
                return Err(LowerError::UnsupportedOp {
                    op: format!("AArch64 condition {:?}", cond),
                });
            }
        }
        Ok(())
    }

    pub(super) fn lower_cmove(
        &mut self,
        dst: VReg,
        src: VReg,
        cond: Condition,
        width: OpWidth,
    ) -> Result<(), LowerError> {
        let cmov_width = match width {
            OpWidth::W8 | OpWidth::W16 => OpWidth::W16,
            OpWidth::W32 | OpWidth::W64 => width,
            OpWidth::W128 => {
                return Err(LowerError::UnsupportedOp {
                    op: "AArch64 scalar CMove width W128".into(),
                });
            }
        };
        self.load_vreg_to(dst, ACC, width)?;
        self.load_vreg_to(src, RHS, width)?;
        self.emit_condition_to_reg(cond, B3)?;
        {
            let mut e = X86Emitter::new(&mut self.code);
            e.emit_test_rr(B3, B3, OpWidth::W64);
            e.emit_cmovcc(X86Cond::Ne, ACC, RHS, cmov_width);
        }
        self.store_reg_to(dst, ACC, width)
    }

    pub(super) fn lower_binop(
        &mut self,
        dst: VReg,
        src1: VReg,
        src2: &SrcOperand,
        width: OpWidth,
        flags: FlagUpdate,
        form: FlagForm,
    ) -> Result<(), LowerError> {
        self.load_vreg_to(src1, ACC, width)?;
        self.load_src_to(src2, RHS, width)?;
        {
            let mut e = X86Emitter::new(&mut self.code);
            match form {
                FlagForm::Add => e.emit_add_rr(ACC, RHS, width),
                FlagForm::Sub => e.emit_sub_rr(ACC, RHS, width),
                FlagForm::Logic => unreachable!(),
            }
        }
        self.store_reg_to(dst, ACC, width)?;
        if flags.updates_any() {
            self.emit_nzcv_from_flags(form);
        }
        Ok(())
    }

    pub(super) fn lower_carry_binop(
        &mut self,
        dst: VReg,
        src1: VReg,
        src2: &SrcOperand,
        width: OpWidth,
        flags: FlagUpdate,
        subtract: bool,
    ) -> Result<(), LowerError> {
        match width {
            OpWidth::W32 | OpWidth::W64 => {}
            _ => {
                return Err(LowerError::UnsupportedOp {
                    op: format!("AArch64 carry binop width {width:?}"),
                });
            }
        }

        self.load_vreg_to(src1, ACC, width)?;
        self.load_src_to(src2, RHS, width)?;
        self.emit_cf_from_nzcv_c(subtract)?;
        {
            let mut e = X86Emitter::new(&mut self.code);
            if subtract {
                e.emit_sbb_rr(ACC, RHS, width);
            } else {
                e.emit_adc_rr(ACC, RHS, width);
            }
        }
        self.store_reg_to(dst, ACC, width)?;
        if flags.updates_any() {
            self.emit_nzcv_from_flags(if subtract {
                FlagForm::Sub
            } else {
                FlagForm::Add
            });
        }
        Ok(())
    }

    fn ensure_bitmanip_width(width: OpWidth, op: &'static str) -> Result<(), LowerError> {
        match width {
            OpWidth::W32 | OpWidth::W64 => Ok(()),
            _ => Err(LowerError::UnsupportedOp {
                op: format!("AArch64 {op} width {width:?}"),
            }),
        }
    }

    fn validate_bitfield_args(
        op: &'static str,
        lsb: u8,
        width_bits: u8,
        op_width: OpWidth,
    ) -> Result<u8, LowerError> {
        Self::ensure_bitmanip_width(op_width, op)?;
        let op_bits = op_width.bits() as u8;
        if width_bits == 0 || u16::from(lsb) + u16::from(width_bits) > u16::from(op_bits) {
            return Err(LowerError::UnsupportedOp {
                op: format!(
                    "AArch64 {op} field lsb {lsb} width {width_bits} op_width {op_width:?}"
                ),
            });
        }
        Ok(op_bits)
    }

    fn low_bit_mask(width_bits: u8, op_width: OpWidth) -> u64 {
        let op_bits = op_width.bits() as u8;
        if width_bits >= op_bits {
            op_width.mask()
        } else {
            (1u64 << width_bits) - 1
        }
    }

    pub(super) fn lower_bswap(
        &mut self,
        dst: VReg,
        src: VReg,
        width: OpWidth,
    ) -> Result<(), LowerError> {
        Self::ensure_bitmanip_width(width, "Bswap")?;
        self.load_vreg_to(src, ACC, width)?;
        {
            let mut e = X86Emitter::new(&mut self.code);
            e.emit_bswap(ACC, width);
        }
        self.store_reg_to(dst, ACC, width)
    }

    pub(super) fn lower_bfx(
        &mut self,
        dst: VReg,
        src: VReg,
        lsb: u8,
        width_bits: u8,
        sign_extend: bool,
        op_width: OpWidth,
    ) -> Result<(), LowerError> {
        let op_bits = Self::validate_bitfield_args("Bfx", lsb, width_bits, op_width)?;
        self.load_vreg_to(src, ACC, op_width)?;
        {
            let mut e = X86Emitter::new(&mut self.code);
            if lsb != 0 {
                e.emit_shr_ri(ACC, lsb, op_width);
            }
        }

        if width_bits < op_bits {
            if sign_extend {
                let shift = op_bits - width_bits;
                let mut e = X86Emitter::new(&mut self.code);
                e.emit_shl_ri(ACC, shift, op_width);
                e.emit_sar_ri(ACC, shift, op_width);
            } else {
                self.emit_mov_imm(
                    B1,
                    Self::low_bit_mask(width_bits, op_width) as i64,
                    op_width,
                );
                let mut e = X86Emitter::new(&mut self.code);
                e.emit_and_rr(ACC, B1, op_width);
            }
        }

        self.store_reg_to(dst, ACC, op_width)
    }

    pub(super) fn lower_bfi(
        &mut self,
        dst: VReg,
        dst_in: VReg,
        src: VReg,
        lsb: u8,
        width_bits: u8,
        op_width: OpWidth,
    ) -> Result<(), LowerError> {
        let op_bits = Self::validate_bitfield_args("Bfi", lsb, width_bits, op_width)?;
        if width_bits == op_bits {
            self.load_vreg_to(src, ACC, op_width)?;
            return self.store_reg_to(dst, ACC, op_width);
        }

        let low_mask = Self::low_bit_mask(width_bits, op_width);
        let field_mask = low_mask << lsb;
        let clear_mask = (!field_mask) & op_width.mask();

        self.load_vreg_to(dst_in, ACC, op_width)?;
        self.load_vreg_to(src, RHS, op_width)?;
        self.emit_mov_imm(B1, low_mask as i64, op_width);
        {
            let mut e = X86Emitter::new(&mut self.code);
            e.emit_and_rr(RHS, B1, op_width);
            if lsb != 0 {
                e.emit_shl_ri(RHS, lsb, op_width);
            }
        }
        self.emit_mov_imm(B1, clear_mask as i64, op_width);
        {
            let mut e = X86Emitter::new(&mut self.code);
            e.emit_and_rr(ACC, B1, op_width);
            e.emit_or_rr(ACC, RHS, op_width);
        }
        self.store_reg_to(dst, ACC, op_width)
    }

    pub(super) fn lower_clz(
        &mut self,
        dst: VReg,
        src: VReg,
        width: OpWidth,
    ) -> Result<(), LowerError> {
        Self::ensure_bitmanip_width(width, "Clz")?;
        self.load_vreg_to(src, ACC, width)?;
        {
            let mut e = X86Emitter::new(&mut self.code);
            e.emit_test_rr(ACC, ACC, width);
        }
        let nonzero_path = self.emit_jcc_placeholder(X86Cond::Ne);
        self.emit_mov_imm(ACC, i64::from(width.bits()), width);
        let done = self.emit_jmp_placeholder();

        self.patch_rel32_to_current(nonzero_path)?;
        {
            let mut e = X86Emitter::new(&mut self.code);
            e.emit_bsr(ACC, ACC, width);
        }
        self.emit_mov_imm(B0, i64::from(width.bits() - 1), width);
        {
            let mut e = X86Emitter::new(&mut self.code);
            e.emit_sub_rr(B0, ACC, width);
            e.emit_mov_rr(ACC, B0, width);
        }

        self.patch_rel32_to_current(done)?;
        self.store_reg_to(dst, ACC, width)
    }

    pub(super) fn lower_ctz(
        &mut self,
        dst: VReg,
        src: VReg,
        width: OpWidth,
    ) -> Result<(), LowerError> {
        Self::ensure_bitmanip_width(width, "Ctz")?;
        self.load_vreg_to(src, ACC, width)?;
        {
            let mut e = X86Emitter::new(&mut self.code);
            e.emit_test_rr(ACC, ACC, width);
        }
        let nonzero_path = self.emit_jcc_placeholder(X86Cond::Ne);
        self.emit_mov_imm(ACC, i64::from(width.bits()), width);
        let done = self.emit_jmp_placeholder();

        self.patch_rel32_to_current(nonzero_path)?;
        {
            let mut e = X86Emitter::new(&mut self.code);
            e.emit_bsf(ACC, ACC, width);
        }
        self.patch_rel32_to_current(done)?;
        self.store_reg_to(dst, ACC, width)
    }

    pub(super) fn lower_popcnt(
        &mut self,
        dst: VReg,
        src: VReg,
        width: OpWidth,
    ) -> Result<(), LowerError> {
        Self::ensure_bitmanip_width(width, "Popcnt")?;
        self.load_vreg_to(src, ACC, width)?;
        // Portable baseline x86-64 SWAR popcount (no POPCNT feature dependency).
        self.emit_normalize_gpr_width(ACC, width)?;
        self.emit_mov_imm(B1, 0x5555_5555_5555_5555_u64 as i64, OpWidth::W64);
        {
            let mut e = X86Emitter::new(&mut self.code);
            e.emit_mov_rr(B0, ACC, OpWidth::W64);
            e.emit_shr_ri(B0, 1, OpWidth::W64);
            e.emit_and_rr(B0, B1, OpWidth::W64);
            e.emit_sub_rr(ACC, B0, OpWidth::W64);
        }
        self.emit_mov_imm(B1, 0x3333_3333_3333_3333_u64 as i64, OpWidth::W64);
        {
            let mut e = X86Emitter::new(&mut self.code);
            e.emit_mov_rr(B0, ACC, OpWidth::W64);
            e.emit_shr_ri(B0, 2, OpWidth::W64);
            e.emit_and_rr(ACC, B1, OpWidth::W64);
            e.emit_and_rr(B0, B1, OpWidth::W64);
            e.emit_add_rr(ACC, B0, OpWidth::W64);
        }
        self.emit_mov_imm(B1, 0x0f0f_0f0f_0f0f_0f0f_u64 as i64, OpWidth::W64);
        {
            let mut e = X86Emitter::new(&mut self.code);
            e.emit_mov_rr(B0, ACC, OpWidth::W64);
            e.emit_shr_ri(B0, 4, OpWidth::W64);
            e.emit_add_rr(ACC, B0, OpWidth::W64);
            e.emit_and_rr(ACC, B1, OpWidth::W64);
        }
        self.emit_mov_imm(B1, 0x0101_0101_0101_0101_u64 as i64, OpWidth::W64);
        {
            let mut e = X86Emitter::new(&mut self.code);
            e.emit_imul_rr(ACC, B1, OpWidth::W64);
            e.emit_shr_ri(ACC, 56, OpWidth::W64);
        }
        self.store_reg_to(dst, ACC, width)
    }

    pub(super) fn lower_crc32c(
        &mut self,
        dst: VReg,
        crc: VReg,
        data: VReg,
        data_width: OpWidth,
    ) -> Result<(), LowerError> {
        let bits = match data_width {
            OpWidth::W8 => 8i64,
            OpWidth::W16 => 16,
            OpWidth::W32 => 32,
            OpWidth::W64 => 64,
            OpWidth::W128 => {
                return Err(LowerError::UnsupportedOp {
                    op: "AArch64 Crc32C width W128".into(),
                });
            }
        };
        // Portable baseline x86-64 Castagnoli CRC32C bit loop (polynomial 0x82F63B78).
        self.load_vreg_to(crc, ACC, OpWidth::W32)?;
        self.emit_normalize_gpr_width(ACC, OpWidth::W32)?;
        self.load_vreg_to(data, RHS, data_width)?;
        self.emit_normalize_gpr_width(RHS, data_width)?;
        self.emit_mov_imm(B0, bits, OpWidth::W32);
        self.emit_mov_imm(B1, 0x82f6_3b78_u32 as i64, OpWidth::W32);

        let loop_head = self.code.position();
        {
            let mut e = X86Emitter::new(&mut self.code);
            // B2 = (ACC ^ RHS) & 1
            e.emit_mov_rr(B2, ACC, OpWidth::W32);
            e.emit_xor_rr(B2, RHS, OpWidth::W32);
            e.emit_and_ri(B2, 1, OpWidth::W32);
            e.emit_shr_ri(ACC, 1, OpWidth::W32);
            e.emit_shr_ri(RHS, 1, OpWidth::W64);
            // if bit != 0 { ACC ^= poly } -> B3 = ACC ^ poly; test B2, B2; cmovne ACC, B3
            e.emit_mov_rr(B3, ACC, OpWidth::W32);
            e.emit_xor_rr(B3, B1, OpWidth::W32);
            e.emit_test_rr(B2, B2, OpWidth::W32);
            e.emit_cmovcc(X86Cond::Ne, ACC, B3, OpWidth::W32);
            e.emit_sub_ri(B0, 1, OpWidth::W32);
        }
        let rel = loop_head as i64 - (self.code.position() as i64 + 6);
        {
            let mut e = X86Emitter::new(&mut self.code);
            e.emit_jcc_rel32(X86Cond::Ne, rel as i32);
        }
        self.store_reg_to(dst, ACC, OpWidth::W32)
    }

    fn emit_rbit_stage(&mut self, width: OpWidth, shift: u8, mask: u64) {
        {
            let mut e = X86Emitter::new(&mut self.code);
            e.emit_mov_rr(B0, ACC, width);
            e.emit_shr_ri(B0, shift, width);
        }
        self.emit_mov_imm(B1, mask as i64, width);
        {
            let mut e = X86Emitter::new(&mut self.code);
            e.emit_and_rr(B0, B1, width);
            e.emit_and_rr(ACC, B1, width);
            e.emit_shl_ri(ACC, shift, width);
            e.emit_or_rr(ACC, B0, width);
        }
    }

    pub(super) fn lower_rbit(
        &mut self,
        dst: VReg,
        src: VReg,
        width: OpWidth,
    ) -> Result<(), LowerError> {
        Self::ensure_bitmanip_width(width, "Rbit")?;
        self.load_vreg_to(src, ACC, width)?;
        let masks = match width {
            OpWidth::W32 => [
                (1u8, 0x5555_5555_u64),
                (2u8, 0x3333_3333_u64),
                (4u8, 0x0f0f_0f0f_u64),
            ],
            OpWidth::W64 => [
                (1u8, 0x5555_5555_5555_5555_u64),
                (2u8, 0x3333_3333_3333_3333_u64),
                (4u8, 0x0f0f_0f0f_0f0f_0f0f_u64),
            ],
            _ => unreachable!(),
        };
        for (shift, mask) in masks {
            self.emit_rbit_stage(width, shift, mask);
        }
        {
            let mut e = X86Emitter::new(&mut self.code);
            e.emit_bswap(ACC, width);
        }
        self.store_reg_to(dst, ACC, width)
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn lower_mul(
        &mut self,
        dst_lo: VReg,
        dst_hi: Option<VReg>,
        src1: VReg,
        src2: &SrcOperand,
        width: OpWidth,
        flags: FlagUpdate,
        signed: bool,
    ) -> Result<(), LowerError> {
        let op_name = if signed { "MulS" } else { "MulU" };
        if flags.updates_any() {
            return Err(LowerError::UnsupportedOp {
                op: format!("AArch64 {op_name} with flags"),
            });
        }
        match width {
            OpWidth::W32 | OpWidth::W64 => {}
            _ => {
                return Err(LowerError::UnsupportedOp {
                    op: format!("AArch64 {op_name} width {width:?}"),
                });
            }
        }
        self.load_vreg_to(src1, ACC, width)?;
        self.load_src_to(src2, RHS, width)?;
        {
            let mut e = X86Emitter::new(&mut self.code);
            if signed {
                e.emit_imul(RHS, width);
            } else {
                e.emit_mul(RHS, width);
            }
        }
        self.store_reg_to(dst_lo, ACC, width)?;
        if let Some(dst_hi) = dst_hi {
            self.store_reg_to(dst_hi, HI, width)?;
        }
        Ok(())
    }

    pub(super) fn lower_mul_acc(
        &mut self,
        dst: VReg,
        acc: VReg,
        src1: VReg,
        src2: VReg,
        width: OpWidth,
        subtract: bool,
    ) -> Result<(), LowerError> {
        match width {
            OpWidth::W32 | OpWidth::W64 => {}
            _ => {
                return Err(LowerError::UnsupportedOp {
                    op: format!("AArch64 multiply-accumulate width {width:?}"),
                });
            }
        }

        self.load_vreg_to(src1, ACC, width)?;
        self.load_vreg_to(src2, RHS, width)?;
        {
            let mut e = X86Emitter::new(&mut self.code);
            e.emit_imul_rr(ACC, RHS, width);
        }
        self.load_vreg_to(acc, RHS, width)?;
        if subtract {
            {
                let mut e = X86Emitter::new(&mut self.code);
                e.emit_sub_rr(RHS, ACC, width);
            }
            self.store_reg_to(dst, RHS, width)
        } else {
            {
                let mut e = X86Emitter::new(&mut self.code);
                e.emit_add_rr(ACC, RHS, width);
            }
            self.store_reg_to(dst, ACC, width)
        }
    }

    pub(super) fn lower_logic(
        &mut self,
        dst: VReg,
        src1: VReg,
        src2: &SrcOperand,
        width: OpWidth,
        flags: FlagUpdate,
        op: LogicForm,
    ) -> Result<(), LowerError> {
        self.load_vreg_to(src1, ACC, width)?;
        self.load_src_to(src2, RHS, width)?;
        {
            let mut e = X86Emitter::new(&mut self.code);
            match op {
                LogicForm::And => e.emit_and_rr(ACC, RHS, width),
                LogicForm::Or => e.emit_or_rr(ACC, RHS, width),
                LogicForm::Xor => e.emit_xor_rr(ACC, RHS, width),
            }
        }
        self.store_reg_to(dst, ACC, width)?;
        if flags.updates_any() {
            self.emit_nzcv_from_flags(FlagForm::Logic);
        }
        Ok(())
    }

    fn sysreg_slot(reg: u32) -> Result<(i32, u64), LowerError> {
        match reg {
            SYSREG_NZCV => Ok((A64_NZCV_OFFSET, 0xf000_0000)),
            SYSREG_FPCR => Ok((A64_FPCR_OFFSET, 0x07ff_9f00)),
            SYSREG_FPSR => Ok((A64_FPSR_OFFSET, 0xf800_009f)),
            _ => Err(LowerError::UnsupportedOp {
                op: format!("AArch64 sysreg {reg:#06x}"),
            }),
        }
    }

    pub(super) fn lower_read_sysreg(&mut self, dst: VReg, reg: u32) -> Result<(), LowerError> {
        let (off, mask) = Self::sysreg_slot(reg)?;
        {
            let mut e = X86Emitter::new(&mut self.code);
            e.emit_mov_rm(ACC, STATE, off, OpWidth::W32);
        }
        self.emit_mov_imm(B0, mask as i64, OpWidth::W64);
        {
            let mut e = X86Emitter::new(&mut self.code);
            e.emit_and_rr(ACC, B0, OpWidth::W64);
        }
        self.store_reg_to(dst, ACC, OpWidth::W64)
    }

    pub(super) fn lower_write_sysreg(&mut self, reg: u32, src: VReg) -> Result<(), LowerError> {
        let (off, mask) = Self::sysreg_slot(reg)?;
        self.load_vreg_to(src, ACC, OpWidth::W64)?;
        self.emit_mov_imm(B0, mask as i64, OpWidth::W64);
        {
            let mut e = X86Emitter::new(&mut self.code);
            e.emit_and_rr(ACC, B0, OpWidth::W64);
            e.emit_mov_mr(STATE, off, ACC, OpWidth::W32);
        }
        Ok(())
    }
}
