//! Moves, additions, logic, shifts and conditional selection.
//!
//! A lowering computes in the home of the destination where it can. It reads
//! every source before it writes there, because a source may share the home.

use crate::ir::flags::FlagUpdate;
use crate::ir::ops::X86SsePrefix;
use crate::ir::types::{ArchReg, ArmReg, Condition, DispSize, ExtendOp, OpWidth, ShiftOp};
use crate::ir::types::{SrcOperand, VReg};
use crate::lower::LowerError;
use crate::lower::regalloc::PhysReg;
use crate::lower::x86_64::X86Cond;

use super::asm::{X0, X1};
use super::flags::{FlagForm, HostCondition};
use super::region::Fused;
use super::{ACC, Aarch64X86_64Lowerer, HI, RHS};

/// An addition or subtraction.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum AddSub {
    Add,
    Sub,
}

/// A bitwise operation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Logic {
    And,
    Or,
    Xor,
}

/// One instruction of the x86 arithmetic group: opcode of the 8-bit register
/// form and ModR/M digit of the immediate form.
#[derive(Clone, Copy)]
struct Alu {
    opcode: u8,
    digit: u8,
}

const fn alu(digit: u8) -> Alu {
    Alu {
        opcode: digit << 3,
        digit,
    }
}

const CMP: Alu = alu(7);

impl AddSub {
    const fn alu(self) -> Alu {
        match self {
            Self::Add => alu(0),
            Self::Sub => alu(5),
        }
    }

    const fn with_carry(self) -> Alu {
        match self {
            Self::Add => alu(2),
            Self::Sub => alu(3),
        }
    }

    const fn flag_form(self) -> FlagForm {
        match self {
            Self::Add => FlagForm::Carry,
            Self::Sub => FlagForm::Borrow,
        }
    }

    /// The displacement with which LEA adds or subtracts a constant.
    fn displacement(self, src: &SrcOperand, width: OpWidth) -> Option<i32> {
        let value = immediate(src, width)?;
        let value = match self {
            Self::Add => value,
            Self::Sub => value.wrapping_neg(),
        };
        match width {
            OpWidth::W64 => i32::try_from(value).ok(),
            _ => Some(value as i32),
        }
    }

    /// Whether LEA computes the operation with the operand `src`, without a
    /// change of RFLAGS.
    pub(super) fn fits_lea(self, src: &SrcOperand, width: OpWidth) -> bool {
        self.displacement(src, width).is_some() || (self == Self::Add && has_lea_scale(src))
    }
}

impl Logic {
    const fn alu(self) -> Alu {
        match self {
            Self::Or => alu(1),
            Self::And => alu(4),
            Self::Xor => alu(6),
        }
    }
}

/// Whether `src` is a register that LEA can scale after a sign or zero
/// extension.
fn has_lea_scale(src: &SrcOperand) -> bool {
    match src {
        SrcOperand::Reg(_) => true,
        SrcOperand::Shifted { shift, amount, .. } => *shift == ShiftOp::Lsl && *amount <= 3,
        SrcOperand::Extended { shift, .. } => *shift <= 3,
        SrcOperand::Imm(_) | SrcOperand::Imm64(_) => false,
    }
}

/// The value of a constant operand, sign-extended from `width`.
pub(super) fn immediate(src: &SrcOperand, width: OpWidth) -> Option<i64> {
    let (SrcOperand::Imm(value) | SrcOperand::Imm64(value) | SrcOperand::Reg(VReg::Imm(value))) =
        *src
    else {
        return None;
    };
    Some(match width {
        OpWidth::W8 => i64::from(value as i8),
        OpWidth::W16 => i64::from(value as i16),
        OpWidth::W32 => i64::from(value as i32),
        OpWidth::W64 | OpWidth::W128 => value,
    })
}

fn is_zero(vreg: VReg, width: OpWidth) -> bool {
    immediate(&SrcOperand::Reg(vreg), width) == Some(0)
}

/// The width of the x86 instruction that computes a result of `width` bits. An
/// instruction of 32 bits clears the upper half of its destination.
fn wide(width: OpWidth) -> OpWidth {
    if width == OpWidth::W64 {
        OpWidth::W64
    } else {
        OpWidth::W32
    }
}

/// Second operand of an x86 instruction.
#[derive(Clone, Copy)]
pub(super) enum Operand {
    Register(PhysReg),
    Immediate(i64),
}

impl Aarch64X86_64Lowerer {
    pub(super) fn ensure_word(width: OpWidth, op: &str) -> Result<(), LowerError> {
        match width {
            OpWidth::W32 | OpWidth::W64 => Ok(()),
            _ => Err(LowerError::UnsupportedOp {
                op: format!("AArch64 {op} width {width:?}"),
            }),
        }
    }

    fn ensure_scalar(width: OpWidth, op: &str) -> Result<(), LowerError> {
        if width == OpWidth::W128 {
            return Err(LowerError::UnsupportedOp {
                op: format!("AArch64 scalar {op} width W128"),
            });
        }
        Ok(())
    }

    /// Whether loading the operand leaves RFLAGS alone.
    pub(super) fn is_plain(src: &SrcOperand) -> bool {
        matches!(
            src,
            SrcOperand::Reg(_) | SrcOperand::Imm(_) | SrcOperand::Imm64(_)
        )
    }

    pub(super) fn read_operand(
        &mut self,
        src: &SrcOperand,
        scratch: PhysReg,
        width: OpWidth,
    ) -> Result<Operand, LowerError> {
        if let Some(value) = immediate(src, width)
            && i32::try_from(value).is_ok()
        {
            return Ok(Operand::Immediate(value));
        }
        Ok(Operand::Register(self.read_src(src, scratch, width)?))
    }

    fn emit_alu(&mut self, op: Alu, dst: PhysReg, operand: Operand, width: OpWidth) {
        let mut e = self.asm();
        match operand {
            Operand::Register(src) => e.emit_alu_rr(op.opcode, dst, src, width),
            Operand::Immediate(value) => e.emit_alu_ri(op.digit, dst, value, width),
        }
    }

    /// Leave the flags of `first op second` in RFLAGS. Returns their form. Uses `ACC`.
    pub(super) fn emit_arithmetic_flags(
        &mut self,
        op: AddSub,
        first: PhysReg,
        second: Operand,
        width: OpWidth,
    ) -> FlagForm {
        if op == AddSub::Sub {
            self.emit_alu(CMP, first, second, width);
        } else {
            self.emit_copy(ACC, first, width);
            self.emit_alu(op.alu(), ACC, second, width);
        }
        op.flag_form()
    }

    /// Leave N and Z of `first AND second` in RFLAGS, and zeros for C and V. Returns
    /// their form.
    pub(super) fn emit_test_flags(
        &mut self,
        first: PhysReg,
        second: Operand,
        width: OpWidth,
    ) -> FlagForm {
        let mut e = self.asm();
        match second {
            Operand::Register(second) => e.emit_test_rr(first, second, width),
            Operand::Immediate(mask) => e.emit_test_ri(first, mask, width),
        }
        FlagForm::Carry
    }

    /// Copy the low bits of `src` that an operation of `width` reads.
    pub(super) fn emit_copy(&mut self, dst: PhysReg, src: PhysReg, width: OpWidth) {
        if dst != src {
            self.asm().emit_mov_rr(dst, src, wide(width));
        }
    }

    /// Publish a result that an x86 instruction of `width` bits left in `src`.
    /// RFLAGS keeps its value.
    fn write_result(&mut self, dst: VReg, src: PhysReg, width: OpWidth) -> Result<(), LowerError> {
        if matches!(width, OpWidth::W8 | OpWidth::W16) {
            self.store_reg_to(dst, src, width)
        } else {
            self.write_gpr(dst, src)
        }
    }

    /// Set `dst` to the extended value of `src` for an operation of `width`.
    pub(super) fn emit_extend(
        &mut self,
        dst: PhysReg,
        src: PhysReg,
        extend: ExtendOp,
        width: OpWidth,
    ) {
        let mut e = self.asm();
        match extend {
            ExtendOp::Uxtb => e.emit_movzx(dst, src, OpWidth::W8, OpWidth::W32),
            ExtendOp::Uxth => e.emit_movzx(dst, src, OpWidth::W16, OpWidth::W32),
            ExtendOp::Uxtw => e.emit_mov_rr(dst, src, OpWidth::W32),
            ExtendOp::Sxtb => e.emit_movsx(dst, src, OpWidth::W8, wide(width)),
            ExtendOp::Sxth => e.emit_movsx(dst, src, OpWidth::W16, wide(width)),
            ExtendOp::Sxtw if width == OpWidth::W64 => {
                e.emit_movsx(dst, src, OpWidth::W32, OpWidth::W64)
            }
            ExtendOp::Sxtw | ExtendOp::Uxtx | ExtendOp::Sxtx => {
                if dst != src {
                    e.emit_mov_rr(dst, src, OpWidth::W64);
                }
            }
        }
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
        let mut e = self.asm();
        match shift {
            ShiftOp::Lsl => e.emit_shl_ri(reg, amount, width),
            ShiftOp::Lsr => e.emit_shr_ri(reg, amount, width),
            ShiftOp::Asr => e.emit_sar_ri(reg, amount, width),
            ShiftOp::Ror | ShiftOp::Rrx => e.emit_ror_ri(reg, amount, width),
        }
        Ok(())
    }

    /// Whether `vreg` is a value that vector instructions produce and use.
    pub(super) fn is_vector_value(&self, vreg: VReg) -> bool {
        matches!(vreg, VReg::Arch(ArchReg::Arm(ArmReg::V(_))))
            || self.home(vreg).is_some_and(|home| home.is_xmm())
    }

    pub(super) fn lower_mov(
        &mut self,
        dst: VReg,
        src: &SrcOperand,
        width: OpWidth,
    ) -> Result<(), LowerError> {
        if let SrcOperand::Reg(source) = *src
            && self.is_vector_value(source)
            && self.is_vector_value(dst)
        {
            if width == OpWidth::W128 {
                let source = self.read_vector(source, X0)?;
                return self.write_vector(dst, source);
            }
            let source = self.read_vector(source, X0)?;
            return self.write_vector_scalar(dst, source, width, X1);
        }
        Self::ensure_scalar(width, "Mov")?;
        if let Some(value) = immediate(src, width) {
            let work = self.dst_gpr(dst, ACC);
            self.emit_mov_imm(work, value & width.mask() as i64, OpWidth::W64);
            return self.write_gpr(dst, work);
        }
        let source = self.read_src(src, ACC, width)?;
        self.store_reg_to(dst, source, width)
    }

    pub(super) fn lower_extend(
        &mut self,
        dst: VReg,
        src: VReg,
        from: OpWidth,
        to: OpWidth,
        signed: bool,
    ) -> Result<(), LowerError> {
        Self::ensure_scalar(to, "extension")?;
        let source = self.read_gpr(src, ACC)?;
        if !signed {
            let width = if from.bits() < to.bits() { from } else { to };
            return self.store_reg_to(dst, source, width);
        }
        if from.bits() >= to.bits() {
            return self.store_reg_to(dst, source, to);
        }
        let work = self.dst_gpr(dst, ACC);
        self.asm().emit_movsx(work, source, from, wide(to));
        self.write_result(dst, work, to)
    }

    pub(super) fn lower_add_sub(
        &mut self,
        op: AddSub,
        dst: VReg,
        src1: VReg,
        src2: &SrcOperand,
        width: OpWidth,
        flags: FlagUpdate,
    ) -> Result<(), LowerError> {
        Self::ensure_scalar(width, "addition")?;
        let sets_flags = flags.updates_any();
        if op == AddSub::Sub && is_zero(src1, width) && immediate(src2, width).is_none() {
            let source = self.read_src(src2, ACC, width)?;
            let work = self.dst_gpr(dst, ACC);
            self.emit_copy(work, source, width);
            self.asm().emit_neg(work, width);
            if sets_flags {
                self.set_host_nzcv(FlagForm::Borrow);
            }
            return self.write_result(dst, work, width);
        }
        let first = self.read_gpr(src1, ACC)?;
        if !sets_flags && op.fits_lea(src2, width) {
            let work = self.dst_gpr(dst, ACC);
            self.emit_lea_add(op, work, first, src2, width)?;
            return self.write_result(dst, work, width);
        }
        let second = self.read_operand(src2, RHS, width)?;
        if self.is_unread(dst) && op == AddSub::Sub {
            self.emit_alu(CMP, first, second, width);
        } else {
            let mut work = self.dst_gpr(dst, ACC);
            if work != first && matches!(second, Operand::Register(second) if second == work) {
                work = ACC;
            }
            self.emit_copy(work, first, width);
            self.emit_alu(op.alu(), work, second, width);
            self.write_result(dst, work, width)?;
        }
        if sets_flags {
            self.set_host_nzcv(op.flag_form());
        }
        Ok(())
    }

    /// Compute `dst = first op src` with LEA. Uses `RHS`.
    fn emit_lea_add(
        &mut self,
        op: AddSub,
        dst: PhysReg,
        first: PhysReg,
        src: &SrcOperand,
        width: OpWidth,
    ) -> Result<(), LowerError> {
        if let Some(displacement) = op.displacement(src, width) {
            if displacement == 0 {
                self.asm().emit_mov_rr(dst, first, wide(width));
            } else {
                self.asm().emit_lea_disp_width(
                    dst,
                    first,
                    displacement,
                    DispSize::Auto,
                    wide(width),
                );
            }
            return Ok(());
        }
        let (index, scale) = match *src {
            SrcOperand::Shifted { reg, amount, .. } => (self.read_gpr(reg, RHS)?, amount),
            SrcOperand::Extended { reg, extend, shift } => {
                let source = self.read_gpr(reg, RHS)?;
                self.emit_extend(RHS, source, extend, width);
                (RHS, shift)
            }
            _ => (self.read_src(src, RHS, width)?, 0),
        };
        self.asm().emit_lea_sib_disp_width(
            dst,
            Some(first),
            index,
            1 << scale,
            0,
            DispSize::Auto,
            wide(width),
        );
        Ok(())
    }

    pub(super) fn lower_comparison(
        &mut self,
        op: AddSub,
        src1: VReg,
        src2: &SrcOperand,
        width: OpWidth,
    ) -> Result<(), LowerError> {
        self.lower_add_sub(op, VReg::Imm(0), src1, src2, width, FlagUpdate::All)
    }

    pub(super) fn lower_add_sub_carry(
        &mut self,
        op: AddSub,
        dst: VReg,
        src1: VReg,
        src2: &SrcOperand,
        width: OpWidth,
        flags: FlagUpdate,
    ) -> Result<(), LowerError> {
        Self::ensure_word(width, "addition with carry")?;
        let sets_flags = flags.updates_any();
        if Self::is_plain(src2) {
            self.prepare_carry(sets_flags);
        } else {
            self.store_host_nzcv();
            self.host_nzcv = None;
        }
        let first = self.read_gpr(src1, ACC)?;
        let second = self.read_operand(src2, RHS, width)?;
        let mut work = self.dst_gpr(dst, ACC);
        if work != first && matches!(second, Operand::Register(second) if second == work) {
            work = ACC;
        }
        self.emit_copy(work, first, width);
        // The host subtracts CF, the guest the complement of C.
        self.emit_carry_to_host(op == AddSub::Sub);
        self.emit_alu(op.with_carry(), work, second, width);
        if sets_flags {
            self.set_host_nzcv(op.flag_form());
        }
        self.write_gpr(dst, work)
    }

    pub(super) fn lower_neg(
        &mut self,
        dst: VReg,
        src: VReg,
        width: OpWidth,
        flags: FlagUpdate,
    ) -> Result<(), LowerError> {
        let src = SrcOperand::Reg(src);
        self.lower_add_sub(AddSub::Sub, dst, VReg::Imm(0), &src, width, flags)
    }

    pub(super) fn lower_not(
        &mut self,
        dst: VReg,
        src: VReg,
        width: OpWidth,
    ) -> Result<(), LowerError> {
        Self::ensure_scalar(width, "Not")?;
        let source = self.read_gpr(src, ACC)?;
        let work = self.dst_gpr(dst, ACC);
        self.emit_copy(work, source, width);
        self.asm().emit_not(work, wide(width));
        self.write_result(dst, work, width)
    }

    pub(super) fn lower_logic(
        &mut self,
        op: Logic,
        dst: VReg,
        src1: VReg,
        src2: &SrcOperand,
        width: OpWidth,
        flags: FlagUpdate,
    ) -> Result<(), LowerError> {
        Self::ensure_scalar(width, "logical operation")?;
        let sets_flags = flags.updates_any();
        if !sets_flags {
            if op != Logic::And && is_zero(src1, width) {
                return self.lower_mov(dst, src2, width);
            }
            if op == Logic::And
                && let Some(mask) = immediate(src2, width)
                && self.lower_mask(dst, src1, mask as u64 & width.mask())?
            {
                return Ok(());
            }
        }
        let first = self.read_gpr(src1, ACC)?;
        let second = self.read_operand(src2, RHS, width)?;
        if sets_flags && op == Logic::And && self.is_unread(dst) {
            let form = self.emit_test_flags(first, second, width);
            self.set_host_nzcv(form);
            return Ok(());
        }
        let work = self.dst_gpr(dst, ACC);
        match second {
            Operand::Register(second) if second == work => {
                self.emit_alu(op.alu(), work, Operand::Register(first), width);
            }
            _ => {
                self.emit_copy(work, first, width);
                self.emit_alu(op.alu(), work, second, width);
            }
        }
        if sets_flags {
            self.set_host_nzcv(FlagForm::Carry);
        }
        self.write_result(dst, work, width)
    }

    /// Compute `dst = src & mask` with a single move if the mask selects a byte,
    /// halfword or word, or with a 32-bit instruction if its upper half is zero.
    fn lower_mask(&mut self, dst: VReg, src: VReg, mask: u64) -> Result<bool, LowerError> {
        let width = match mask {
            0xff => OpWidth::W8,
            0xffff => OpWidth::W16,
            0xffff_ffff => OpWidth::W32,
            _ => {
                if mask > u64::from(u32::MAX) {
                    return Ok(false);
                }
                let source = self.read_gpr(src, ACC)?;
                let work = self.dst_gpr(dst, ACC);
                self.emit_copy(work, source, OpWidth::W32);
                self.asm()
                    .emit_and_ri(work, i64::from(mask as i32), OpWidth::W32);
                self.write_gpr(dst, work)?;
                return Ok(true);
            }
        };
        let source = self.read_gpr(src, ACC)?;
        self.store_reg_to(dst, source, width)?;
        Ok(true)
    }

    pub(super) fn lower_and_not(
        &mut self,
        dst: VReg,
        src1: VReg,
        src2: &SrcOperand,
        width: OpWidth,
        flags: FlagUpdate,
    ) -> Result<(), LowerError> {
        Self::ensure_scalar(width, "AndNot")?;
        if let Some(value) = immediate(src2, width) {
            return self.lower_logic(
                Logic::And,
                dst,
                src1,
                &SrcOperand::Imm(!value),
                width,
                flags,
            );
        }
        let first = self.read_gpr(src1, ACC)?;
        let sets_flags = flags.updates_any();
        let work = self.dst_gpr(dst, ACC);
        if self.host.bmi1 && matches!(width, OpWidth::W32 | OpWidth::W64) {
            let second = self.read_src(src2, RHS, width)?;
            // ANDN dst, second, first
            self.asm()
                .emit_vex_bmi_rr_pp(0xF2, X86SsePrefix::None, work, first, second, width);
        } else {
            self.load_src_to(src2, RHS, width)?;
            self.emit_copy(work, first, width);
            let mut e = self.asm();
            e.emit_not(RHS, wide(width));
            e.emit_and_rr(work, RHS, width);
        }
        if sets_flags {
            self.set_host_nzcv(FlagForm::Carry);
        }
        self.write_result(dst, work, width)
    }

    pub(super) fn lower_test(
        &mut self,
        src1: VReg,
        src2: &SrcOperand,
        width: OpWidth,
    ) -> Result<(), LowerError> {
        let dst = VReg::Imm(0);
        self.lower_logic(Logic::And, dst, src1, src2, width, FlagUpdate::All)
    }

    /// Set N and Z from a shifted value and clear C and V.
    fn set_flags_of_result(&mut self, result: PhysReg, width: OpWidth, flags: FlagUpdate) {
        if flags.updates_any() {
            self.asm().emit_test_rr(result, result, width);
            self.set_host_nzcv(FlagForm::Carry);
        }
    }

    pub(super) fn lower_shift(
        &mut self,
        shift: ShiftOp,
        dst: VReg,
        src: VReg,
        amount: &SrcOperand,
        width: OpWidth,
        flags: FlagUpdate,
    ) -> Result<(), LowerError> {
        Self::ensure_scalar(width, "shift")?;
        if let Some(amount) = immediate(amount, OpWidth::W64) {
            let source = self.read_gpr(src, ACC)?;
            if amount == 0 && !flags.updates_any() {
                return self.store_reg_to(dst, source, width);
            }
            let work = self.dst_gpr(dst, ACC);
            self.emit_copy(work, source, width);
            if amount == 0 {
                // Neither the copy nor TEST clears the unused upper bits.
                self.emit_normalize_gpr_width(work, width)?;
            }
            self.emit_shift_imm(work, shift, amount as u8, width)?;
            self.set_flags_of_result(work, width, flags);
            return self.write_result(dst, work, width);
        }
        let three_operand = match shift {
            ShiftOp::Lsl => Some(X86SsePrefix::OpSize), // SHLX
            ShiftOp::Asr => Some(X86SsePrefix::Rep),    // SARX
            ShiftOp::Lsr => Some(X86SsePrefix::Repne),  // SHRX
            ShiftOp::Ror | ShiftOp::Rrx => None,
        };
        if self.host.bmi2
            && matches!(width, OpWidth::W32 | OpWidth::W64)
            && let Some(prefix) = three_operand
        {
            let source = self.read_gpr(src, ACC)?;
            let amount = self.read_src(amount, RHS, width)?;
            let work = self.dst_gpr(dst, ACC);
            self.asm()
                .emit_vex_bmi_rr_pp(0xF7, prefix, work, source, amount, width);
            self.set_flags_of_result(work, width, flags);
            return self.write_gpr(dst, work);
        }
        self.load_src_to(amount, RHS, width)?;
        let source = self.read_gpr(src, ACC)?;
        let work = self.dst_gpr(dst, ACC);
        self.emit_copy(work, source, width);
        {
            let mut e = self.asm();
            match shift {
                ShiftOp::Lsl => e.emit_shl_cl(work, width),
                ShiftOp::Lsr => e.emit_shr_cl(work, width),
                ShiftOp::Asr => e.emit_sar_cl(work, width),
                ShiftOp::Ror | ShiftOp::Rrx => e.emit_ror_cl(work, width),
            }
        }
        self.set_flags_of_result(work, width, flags);
        self.write_result(dst, work, width)
    }

    pub(super) fn lower_rol(
        &mut self,
        dst: VReg,
        src: VReg,
        amount: &SrcOperand,
        width: OpWidth,
        flags: FlagUpdate,
    ) -> Result<(), LowerError> {
        Self::ensure_word(width, "Rol")?;
        if let Some(left) = immediate(amount, OpWidth::W64) {
            let bits = i64::from(width.bits());
            let right = SrcOperand::Imm((bits - left % bits) % bits);
            return self.lower_shift(ShiftOp::Ror, dst, src, &right, width, flags);
        }
        self.load_src_to(amount, RHS, width)?;
        let source = self.read_gpr(src, ACC)?;
        let work = self.dst_gpr(dst, ACC);
        self.emit_copy(work, source, width);
        self.asm().emit_rol_cl(work, width);
        self.set_flags_of_result(work, width, flags);
        self.write_gpr(dst, work)
    }

    pub(super) fn lower_condition_value(
        &mut self,
        dst: VReg,
        cond: Condition,
    ) -> Result<(), LowerError> {
        let condition = self.emit_condition(cond)?;
        let work = self.dst_gpr(dst, ACC);
        self.emit_condition_value(condition, work);
        self.write_gpr(dst, work)
    }

    pub(super) fn lower_select(
        &mut self,
        dst: VReg,
        cond: VReg,
        src_true: VReg,
        src_false: VReg,
        width: OpWidth,
    ) -> Result<(), LowerError> {
        Self::ensure_scalar(width, "Select")?;
        let condition = match self.fused_value(cond) {
            Some(Fused::Condition(condition)) => self.emit_condition(condition)?,
            _ => {
                let cond = self.read_gpr(cond, ACC)?;
                self.asm().emit_test_rr(cond, cond, OpWidth::W64);
                HostCondition::One(X86Cond::Ne)
            }
        };
        let [src_true, src_false] =
            [src_true, src_false].map(|source| match self.fused_value(source) {
                Some(Fused::Constant(value)) => VReg::Imm(value),
                _ => source,
            });
        self.emit_select(condition, dst, src_true, src_false, width)
    }

    pub(super) fn lower_cmove(
        &mut self,
        dst: VReg,
        src: VReg,
        cond: Condition,
        width: OpWidth,
    ) -> Result<(), LowerError> {
        Self::ensure_scalar(width, "CMove")?;
        let condition = self.emit_condition(cond)?;
        self.emit_select(condition, dst, src, dst, width)
    }

    /// Write `when_true` or `when_false` to `dst`. RFLAGS keeps its value.
    fn emit_select(
        &mut self,
        condition: HostCondition,
        dst: VReg,
        when_true: VReg,
        when_false: VReg,
        width: OpWidth,
    ) -> Result<(), LowerError> {
        if condition == HostCondition::Always {
            let source = self.read_gpr(when_true, ACC)?;
            return self.store_reg_to(dst, source, width);
        }
        if self.is_unread(dst) {
            return Ok(());
        }
        let constant = |vreg| immediate(&SrcOperand::Reg(vreg), width);
        let boolean = match (constant(when_true), constant(when_false)) {
            (Some(1), Some(0)) => Some(condition),
            (Some(0), Some(1)) => Some(condition.invert()),
            _ => None,
        };
        if let Some(condition) = boolean {
            let work = self.dst_gpr(dst, ACC);
            self.emit_condition_value(condition, work);
            return self.write_gpr(dst, work);
        }
        // A pair of conditions that must both hold becomes a pair of which one
        // suffices, so that two conditional moves implement it.
        let home = self.dst_gpr(dst, HI);
        let (conditions, moved, kept) = match condition {
            HostCondition::Always => return Ok(()),
            HostCondition::One(cond) if self.home(when_true) == Some(home) => {
                (vec![cond.invert()], when_false, when_true)
            }
            HostCondition::One(cond) => (vec![cond], when_true, when_false),
            HostCondition::Either(a, b) => (vec![a, b], when_true, when_false),
            HostCondition::Both(a, b) => (vec![a.invert(), b.invert()], when_false, when_true),
        };
        let kept = self.read_gpr(kept, ACC)?;
        let moved = self.read_gpr(moved, RHS)?;
        let work = if moved == home && kept != home {
            HI
        } else {
            home
        };
        self.emit_copy(work, kept, width);
        self.emit_conditional_move(&conditions, work, moved, wide(width));
        self.write_result(dst, work, width)
    }
}
