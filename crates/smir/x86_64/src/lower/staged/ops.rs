//! Scalar register operations over staged values.
//!
//! Each operation follows the same order: prepare the host flags, load the
//! operands, compute, store the result, record the flags. Loads and stores use
//! moves only, so that the flags survive them.

use super::super::X86Cond;
use super::flags::{IMAGE_TO_LAYOUT, LAYOUT_TO_IMAGE, layout_mask};
use super::frame::{StagedBlock, VALUE, unsupported};
use crate::LowerError;
use crate::regalloc::PhysReg;
use rax_smir::ir::flags::{FlagSet, FlagUpdate};
use rax_smir::ir::ops::{OpKind, SmirOp, X86AdxKind, X86CountKind, X86OpHint};
use rax_smir::ir::types::{Condition, OpWidth, SrcOperand, VReg};
use rax_smir::lower::x86_64::BitTestRegOp;

const ROTATE_FLAGS: FlagSet = FlagSet::CF.union(FlagSet::OF);
const COUNT_FLAGS: FlagSet = FlagSet::CF.union(FlagSet::ZF);

/// Two-operand arithmetic with RAX as destination and RCX as source.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Alu {
    Add,
    Adc,
    Sub,
    Sbb,
    And,
    AndNot,
    Or,
    Xor,
    Cmp,
    Test,
}

/// Shifts and rotates of RAX.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Shift {
    Rol,
    Ror,
    Rcl,
    Rcr,
    Shl,
    Shr,
    Sar,
}

/// Operands of a double-precision shift.
struct DoubleShift<'a> {
    dst: VReg,
    base: VReg,
    fill: VReg,
    amount: &'a SrcOperand,
    width: OpWidth,
    left: bool,
}

fn scalar(width: OpWidth) -> Result<(), LowerError> {
    match width {
        OpWidth::W128 => Err(unsupported("128-bit operation")),
        _ => Ok(()),
    }
}

fn word_or_wider(width: OpWidth) -> Result<(), LowerError> {
    match width {
        OpWidth::W8 | OpWidth::W128 => Err(unsupported("operand width")),
        _ => Ok(()),
    }
}

impl StagedBlock<'_> {
    pub(super) fn operation(&mut self, op: &SmirOp) -> Result<(), LowerError> {
        let hint = op.x86_hint;
        if !matches!(
            hint,
            None | Some(
                X86OpHint::AluEncoding(_)
                    | X86OpHint::MovImmModRm
                    | X86OpHint::ImulImm8
                    | X86OpHint::ImulImm32
                    | X86OpHint::ShiftGroup6
                    | X86OpHint::RexByteReg
                    | X86OpHint::LegacyHighByteReg
            )
        ) {
            return Err(unsupported(format!("encoding hint {hint:?}")));
        }
        let high_byte = hint == Some(X86OpHint::LegacyHighByteReg);
        if high_byte
            && !matches!(
                op.kind,
                OpKind::ZeroExtend { .. } | OpKind::SignExtend { .. }
            )
        {
            return Err(unsupported("high-byte register hint"));
        }

        match &op.kind {
            OpKind::Nop => Ok(()),
            OpKind::Mov { dst, src, width } => {
                scalar(*width)?;
                self.read_operand(PhysReg::Rax, src)?;
                self.write_truncated(*dst, *width)
            }
            OpKind::Add {
                dst,
                src1,
                src2,
                width,
                flags,
            } => self.alu(Alu::Add, Some(*dst), *src1, src2, *width, *flags),
            OpKind::Adc {
                dst,
                src1,
                src2,
                width,
                flags,
            } => self.alu(Alu::Adc, Some(*dst), *src1, src2, *width, *flags),
            OpKind::Sub {
                dst,
                src1,
                src2,
                width,
                flags,
            } => self.alu(Alu::Sub, Some(*dst), *src1, src2, *width, *flags),
            OpKind::Sbb {
                dst,
                src1,
                src2,
                width,
                flags,
            } => self.alu(Alu::Sbb, Some(*dst), *src1, src2, *width, *flags),
            OpKind::And {
                dst,
                src1,
                src2,
                width,
                flags,
            } => self.alu(Alu::And, Some(*dst), *src1, src2, *width, *flags),
            OpKind::AndNot {
                dst,
                src1,
                src2,
                width,
                flags,
            } => self.alu(Alu::AndNot, Some(*dst), *src1, src2, *width, *flags),
            OpKind::Or {
                dst,
                src1,
                src2,
                width,
                flags,
            } => self.alu(Alu::Or, Some(*dst), *src1, src2, *width, *flags),
            OpKind::Xor {
                dst,
                src1,
                src2,
                width,
                flags,
            } => self.alu(Alu::Xor, Some(*dst), *src1, src2, *width, *flags),
            OpKind::Cmp { src1, src2, width } => {
                self.alu(Alu::Cmp, None, *src1, src2, *width, FlagUpdate::All)
            }
            OpKind::Test { src1, src2, width } => {
                self.alu(Alu::Test, None, *src1, src2, *width, FlagUpdate::All)
            }
            OpKind::Neg {
                dst,
                src,
                width,
                flags,
            } => {
                scalar(*width)?;
                self.before_flags(*flags, FlagSet::ALL_X86, false);
                self.read(PhysReg::Rax, *src)?;
                self.emit().emit_neg(PhysReg::Rax, *width);
                self.write(*dst, *width)?;
                self.after_flags(*flags, FlagSet::ALL_X86);
                Ok(())
            }
            OpKind::Not { dst, src, width } => {
                scalar(*width)?;
                self.read(PhysReg::Rax, *src)?;
                self.emit().emit_not(PhysReg::Rax, *width);
                self.write(*dst, *width)
            }
            OpKind::Inc {
                dst,
                src,
                width,
                flags,
            } => self.step(*dst, *src, *width, *flags, true),
            OpKind::Dec {
                dst,
                src,
                width,
                flags,
            } => self.step(*dst, *src, *width, *flags, false),
            OpKind::Shl {
                dst,
                src,
                amount,
                width,
                flags,
            } => self.shift(Shift::Shl, *dst, *src, amount, *width, *flags),
            OpKind::Shr {
                dst,
                src,
                amount,
                width,
                flags,
            } => self.shift(Shift::Shr, *dst, *src, amount, *width, *flags),
            OpKind::Sar {
                dst,
                src,
                amount,
                width,
                flags,
            } => self.shift(Shift::Sar, *dst, *src, amount, *width, *flags),
            OpKind::Rol {
                dst,
                src,
                amount,
                width,
                flags,
            } => self.shift(Shift::Rol, *dst, *src, amount, *width, *flags),
            OpKind::Ror {
                dst,
                src,
                amount,
                width,
                flags,
            } => self.shift(Shift::Ror, *dst, *src, amount, *width, *flags),
            OpKind::Rcl {
                dst,
                src,
                amount,
                width,
                flags,
            } => self.shift(Shift::Rcl, *dst, *src, amount, *width, *flags),
            OpKind::Rcr {
                dst,
                src,
                amount,
                width,
                flags,
            } => self.shift(Shift::Rcr, *dst, *src, amount, *width, *flags),
            OpKind::Shld {
                dst,
                src,
                amount,
                width,
                flags,
            } => self.double_shift(
                DoubleShift {
                    dst: *dst,
                    base: *dst,
                    fill: *src,
                    amount,
                    width: *width,
                    left: true,
                },
                *flags,
            ),
            OpKind::Shrd {
                dst,
                src,
                amount,
                width,
                flags,
            } => self.double_shift(
                DoubleShift {
                    dst: *dst,
                    base: *dst,
                    fill: *src,
                    amount,
                    width: *width,
                    left: false,
                },
                *flags,
            ),
            OpKind::X86NddDoubleShift {
                dst,
                base,
                fill,
                amount,
                width,
                left,
                flags,
            } => self.double_shift(
                DoubleShift {
                    dst: *dst,
                    base: *base,
                    fill: *fill,
                    amount,
                    width: *width,
                    left: *left,
                },
                *flags,
            ),
            OpKind::Bt { src, index, width } => {
                self.bit_test(BitTestRegOp::Test, None, *src, index, *width)
            }
            OpKind::Bts {
                dst,
                src,
                index,
                width,
            } => self.bit_test(BitTestRegOp::Set, Some(*dst), *src, index, *width),
            OpKind::Btr {
                dst,
                src,
                index,
                width,
            } => self.bit_test(BitTestRegOp::Reset, Some(*dst), *src, index, *width),
            OpKind::Btc {
                dst,
                src,
                index,
                width,
            } => self.bit_test(BitTestRegOp::Complement, Some(*dst), *src, index, *width),
            OpKind::Bsf {
                dst,
                src,
                width,
                flags,
            } => self.bit_scan(*dst, *src, *width, *flags, false),
            OpKind::Bsr {
                dst,
                src,
                width,
                flags,
            } => self.bit_scan(*dst, *src, *width, *flags, true),
            OpKind::X86Count {
                dst,
                src,
                width,
                kind,
                flags,
            } => self.count(*dst, *src, *width, *kind, *flags),
            OpKind::X86Adx {
                dst,
                src1,
                src2,
                width,
                kind,
                flags,
            } => self.carry_add(*dst, *src1, *src2, *width, *kind, *flags),
            OpKind::MulU {
                dst_lo,
                dst_hi,
                src1,
                src2,
                width,
                flags,
            } => self.multiply(*dst_lo, *dst_hi, *src1, src2, *width, *flags, false),
            OpKind::MulS {
                dst_lo,
                dst_hi,
                src1,
                src2,
                width,
                flags,
            } => self.multiply(*dst_lo, *dst_hi, *src1, src2, *width, *flags, true),
            OpKind::SetCC { dst, cond, width } => {
                scalar(*width)?;
                self.condition(*cond);
                self.write(*dst, *width)
            }
            OpKind::TestCondition { dst, cond } => {
                self.condition(*cond);
                self.write(*dst, OpWidth::W64)
            }
            OpKind::Select {
                dst,
                cond,
                src_true,
                src_false,
                width,
            } => {
                scalar(*width)?;
                self.release_flags();
                self.read(PhysReg::Rcx, *cond)?;
                self.read(PhysReg::Rax, *src_true)?;
                self.read(PhysReg::Rdx, *src_false)?;
                let mut emitter = self.emit();
                emitter.emit_test_rr(PhysReg::Rcx, PhysReg::Rcx, OpWidth::W64);
                emitter.emit_cmovcc(X86Cond::E, PhysReg::Rax, PhysReg::Rdx, OpWidth::W64);
                self.write_truncated(*dst, *width)
            }
            OpKind::CMove {
                dst,
                src,
                cond,
                width,
            } => self.conditional_move(*dst, *src, *cond, *width),
            OpKind::ZeroExtend {
                dst,
                src,
                from_width,
                to_width,
            } => {
                scalar(*to_width)?;
                self.read(PhysReg::Rax, *src)?;
                if high_byte {
                    self.high_byte(*from_width)?;
                }
                self.truncate(PhysReg::Rax, *from_width);
                self.write_truncated(*dst, *to_width)
            }
            OpKind::SignExtend {
                dst,
                src,
                from_width,
                to_width,
            } => {
                scalar(*to_width)?;
                self.read(PhysReg::Rax, *src)?;
                if high_byte {
                    self.high_byte(*from_width)?;
                }
                self.sign_extend(*from_width)?;
                self.write_truncated(*dst, *to_width)
            }
            OpKind::Truncate {
                dst, src, to_width, ..
            } => {
                scalar(*to_width)?;
                self.read(PhysReg::Rax, *src)?;
                self.truncate(PhysReg::Rax, *to_width);
                self.write(*dst, OpWidth::W64)
            }
            OpKind::Cwd { dst, src, width } => {
                scalar(*width)?;
                self.release_flags();
                self.read(PhysReg::Rax, *src)?;
                self.sign_extend(*width)?;
                self.emit().emit_sar_ri(PhysReg::Rax, 63, OpWidth::W64);
                self.write_truncated(*dst, *width)
            }
            OpKind::Lea { dst, addr } => {
                self.address(addr)?;
                self.write(*dst, OpWidth::W64)
            }
            OpKind::X86Lea { dst, addr, width } => {
                scalar(*width)?;
                self.address(addr)?;
                self.write_truncated(*dst, *width)
            }
            OpKind::Xchg { reg1, reg2, width } => {
                scalar(*width)?;
                self.read(PhysReg::Rcx, *reg1)?;
                self.read(PhysReg::Rax, *reg2)?;
                self.write_truncated(*reg1, *width)?;
                self.move_register(PhysReg::Rax, PhysReg::Rcx);
                self.write_truncated(*reg2, *width)
            }
            OpKind::Bswap { dst, src, width } => {
                word_or_wider(*width)?;
                self.read(PhysReg::Rax, *src)?;
                if *width == OpWidth::W16 {
                    self.bytes(&[0x86, 0xE0]); // xchg al, ah
                } else {
                    self.emit().emit_bswap(PhysReg::Rax, *width);
                }
                self.write(*dst, *width)
            }
            OpKind::ReadFlags { dst } => {
                self.read_flags(PhysReg::Rax);
                self.bytes(&LAYOUT_TO_IMAGE);
                self.write(*dst, OpWidth::W64)
            }
            OpKind::WriteFlags { src } => {
                self.release_flags();
                self.read(PhysReg::Rax, *src)?;
                self.bytes(&IMAGE_TO_LAYOUT);
                self.write_flags();
                Ok(())
            }
            OpKind::Load { .. }
            | OpKind::PredLoad { .. }
            | OpKind::Store { .. }
            | OpKind::PredStore { .. } => self.memory_operation(&op.kind),
            OpKind::AtomicRmw { .. } | OpKind::Cas { .. } => self.atomic_operation(&op.kind),
            _ => Err(unsupported("operation")),
        }
    }

    // ------------------------------------------------------------------
    // Flag protocol
    // ------------------------------------------------------------------

    /// Prepare the host flags for an instruction that changes `modified` and
    /// must publish only the flags in `update`. `reads` states that the
    /// instruction depends on the current flags or may leave them unchanged.
    /// Changes RAX.
    fn before_flags(&mut self, update: FlagUpdate, modified: FlagSet, reads: bool) {
        let complete = modified.difference(update.as_set()).is_empty();
        if !complete {
            self.save_flags();
        }
        if reads || (complete && modified != FlagSet::ALL_X86) {
            self.require_flags();
        }
    }

    /// Record the flag result of the instruction that [`Self::before_flags`]
    /// prepared. Its other results must already be stored. Changes RAX and
    /// RCX.
    fn after_flags(&mut self, update: FlagUpdate, modified: FlagSet) {
        let defined = update.as_set();
        if modified.difference(defined).is_empty() {
            self.define_flags();
        } else if defined.is_empty() {
            self.discard_host_flags();
        } else {
            self.bytes(&[0x9F, 0x0F, 0x90, 0xC0]); // lahf; seto al
            self.merge_flags(layout_mask(defined));
        }
    }

    // ------------------------------------------------------------------
    // Arithmetic
    // ------------------------------------------------------------------

    fn alu(
        &mut self,
        kind: Alu,
        dst: Option<VReg>,
        src1: VReg,
        src2: &SrcOperand,
        width: OpWidth,
        flags: FlagUpdate,
    ) -> Result<(), LowerError> {
        scalar(width)?;
        let reads = matches!(kind, Alu::Adc | Alu::Sbb);
        self.before_flags(flags, FlagSet::ALL_X86, reads);
        self.read(PhysReg::Rax, src1)?;
        self.read_operand(PhysReg::Rcx, src2)?;
        let (rax, rcx) = (PhysReg::Rax, PhysReg::Rcx);
        let mut emitter = self.emit();
        match kind {
            Alu::Add => emitter.emit_add_rr(rax, rcx, width),
            Alu::Adc => emitter.emit_adc_rr(rax, rcx, width),
            Alu::Sub => emitter.emit_sub_rr(rax, rcx, width),
            Alu::Sbb => emitter.emit_sbb_rr(rax, rcx, width),
            Alu::And => emitter.emit_and_rr(rax, rcx, width),
            Alu::AndNot => {
                emitter.emit_not(rcx, OpWidth::W64);
                emitter.emit_and_rr(rax, rcx, width);
            }
            Alu::Or => emitter.emit_or_rr(rax, rcx, width),
            Alu::Xor => emitter.emit_xor_rr(rax, rcx, width),
            Alu::Cmp => emitter.emit_cmp_rr(rax, rcx, width),
            Alu::Test => emitter.emit_test_rr(rax, rcx, width),
        }
        if let Some(dst) = dst {
            self.write(dst, width)?;
        }
        self.after_flags(flags, FlagSet::ALL_X86);
        Ok(())
    }

    /// INC or DEC, which keep CF.
    fn step(
        &mut self,
        dst: VReg,
        src: VReg,
        width: OpWidth,
        flags: FlagUpdate,
        increment: bool,
    ) -> Result<(), LowerError> {
        scalar(width)?;
        let modified = FlagSet::ALL_X86.difference(FlagSet::CF);
        self.before_flags(flags, modified, false);
        self.read(PhysReg::Rax, src)?;
        if increment {
            self.emit().emit_inc(PhysReg::Rax, width);
        } else {
            self.emit().emit_dec(PhysReg::Rax, width);
        }
        self.write(dst, width)?;
        self.after_flags(flags, modified);
        Ok(())
    }

    fn shift(
        &mut self,
        kind: Shift,
        dst: VReg,
        src: VReg,
        amount: &SrcOperand,
        width: OpWidth,
        flags: FlagUpdate,
    ) -> Result<(), LowerError> {
        scalar(width)?;
        let rax = PhysReg::Rax;
        let modified = match kind {
            Shift::Rol | Shift::Ror | Shift::Rcl | Shift::Rcr => ROTATE_FLAGS,
            Shift::Shl | Shift::Shr | Shift::Sar => FlagSet::ALL_X86,
        };
        if let SrcOperand::Imm(count) | SrcOperand::Imm64(count) = amount {
            let mask = if width == OpWidth::W64 { 63 } else { 31 };
            let count = (*count & mask) as u8;
            if count == 0 {
                self.read(rax, src)?;
                return self.write_truncated(dst, width);
            }
            self.before_flags(flags, modified, matches!(kind, Shift::Rcl | Shift::Rcr));
            self.read(rax, src)?;
            let mut emitter = self.emit();
            match kind {
                Shift::Rol => emitter.emit_rol_ri(rax, count, width),
                Shift::Ror => emitter.emit_ror_ri(rax, count, width),
                Shift::Rcl => emitter.emit_rcl_ri(rax, count, width),
                Shift::Rcr => emitter.emit_rcr_ri(rax, count, width),
                Shift::Shl => emitter.emit_shl_ri(rax, count, width),
                Shift::Shr => emitter.emit_shr_ri(rax, count, width),
                Shift::Sar => emitter.emit_sar_ri(rax, count, width),
            }
        } else {
            // A masked count of zero leaves all flags unchanged.
            self.before_flags(flags, modified, true);
            self.read(rax, src)?;
            self.read_operand(PhysReg::Rcx, amount)?;
            if width == OpWidth::W32 {
                self.truncate(rax, width);
            }
            let mut emitter = self.emit();
            match kind {
                Shift::Rol => emitter.emit_rol_cl(rax, width),
                Shift::Ror => emitter.emit_ror_cl(rax, width),
                Shift::Rcl => emitter.emit_rcl_cl(rax, width),
                Shift::Rcr => emitter.emit_rcr_cl(rax, width),
                Shift::Shl => emitter.emit_shl_cl(rax, width),
                Shift::Shr => emitter.emit_shr_cl(rax, width),
                Shift::Sar => emitter.emit_sar_cl(rax, width),
            }
        }
        self.write(dst, width)?;
        self.after_flags(flags, modified);
        Ok(())
    }

    /// SHLD or SHRD. The SDM leaves a 16-bit shift by more than 16 undefined.
    /// The interpreter treats it as a shift by zero, and so does this code.
    fn double_shift(
        &mut self,
        operands: DoubleShift<'_>,
        flags: FlagUpdate,
    ) -> Result<(), LowerError> {
        let DoubleShift {
            dst,
            base,
            fill,
            amount,
            width,
            left,
        } = operands;
        word_or_wider(width)?;
        let (rax, rcx, rdx) = (PhysReg::Rax, PhysReg::Rcx, PhysReg::Rdx);
        if let SrcOperand::Imm(count) | SrcOperand::Imm64(count) = amount {
            let mask = if width == OpWidth::W64 { 63 } else { 31 };
            let count = (*count & mask) as u8;
            if count == 0 || u32::from(count) > width.bits() {
                self.read(rax, base)?;
                return self.write_truncated(dst, width);
            }
            self.before_flags(flags, FlagSet::ALL_X86, false);
            self.read(rax, base)?;
            self.read(rdx, fill)?;
            if left {
                self.emit().emit_shld_rr_imm(rax, rdx, count, width);
            } else {
                self.emit().emit_shrd_rr_imm(rax, rdx, count, width);
            }
        } else {
            self.release_flags();
            self.read_operand(rcx, amount)?;
            if width == OpWidth::W16 {
                let mut emitter = self.emit();
                emitter.emit_and_ri(rcx, 31, OpWidth::W32);
                emitter.emit_cmp_ri(rcx, 17, OpWidth::W32);
                // All ones for a count below 17, otherwise zero.
                emitter.emit_sbb_rr(rdx, rdx, OpWidth::W32);
                emitter.emit_and_rr(rcx, rdx, OpWidth::W32);
            }
            self.store_slot(VALUE, rcx);
            self.before_flags(flags, FlagSet::ALL_X86, true);
            self.load_slot(rcx, VALUE);
            self.read(rax, base)?;
            self.read(rdx, fill)?;
            if width == OpWidth::W32 {
                self.truncate(rax, width);
            }
            if left {
                self.emit().emit_shld_rr_cl(rax, rdx, width);
            } else {
                self.emit().emit_shrd_rr_cl(rax, rdx, width);
            }
        }
        self.write(dst, width)?;
        self.after_flags(flags, FlagSet::ALL_X86);
        Ok(())
    }

    /// BT, BTS, BTR or BTC. Only CF is defined; the other flags keep their
    /// values.
    fn bit_test(
        &mut self,
        kind: BitTestRegOp,
        dst: Option<VReg>,
        src: VReg,
        index: &SrcOperand,
        width: OpWidth,
    ) -> Result<(), LowerError> {
        word_or_wider(width)?;
        let flags = FlagUpdate::Specific(FlagSet::CF);
        self.before_flags(flags, FlagSet::ALL_X86, false);
        self.read(PhysReg::Rax, src)?;
        self.read_operand(PhysReg::Rcx, index)?;
        self.emit()
            .emit_bit_test_rr(kind, PhysReg::Rax, PhysReg::Rcx, width);
        if let Some(dst) = dst {
            self.write(dst, width)?;
        }
        self.after_flags(flags, FlagSet::ALL_X86);
        Ok(())
    }

    /// BSF or BSR. A zero source leaves all bits of the destination unchanged.
    /// Only ZF is defined; the other flags keep their values.
    fn bit_scan(
        &mut self,
        dst: VReg,
        src: VReg,
        width: OpWidth,
        flags: FlagUpdate,
        reverse: bool,
    ) -> Result<(), LowerError> {
        word_or_wider(width)?;
        let flags = if flags.updates_any() {
            FlagUpdate::Specific(FlagSet::ZF)
        } else {
            FlagUpdate::None
        };
        self.before_flags(flags, FlagSet::ALL_X86, false);
        self.read(PhysReg::Rcx, src)?;
        self.seed(dst);
        let mut emitter = self.emit();
        if reverse {
            emitter.emit_bsr(PhysReg::Rax, PhysReg::Rcx, width);
        } else {
            emitter.emit_bsf(PhysReg::Rax, PhysReg::Rcx, width);
        }
        let unchanged = self.lowerer.emit_jcc_placeholder(X86Cond::E);
        self.write(dst, width)?;
        self.lowerer.patch_rel32_to_current(unchanged)?;
        self.after_flags(flags, FlagSet::ALL_X86);
        Ok(())
    }

    fn count(
        &mut self,
        dst: VReg,
        src: VReg,
        width: OpWidth,
        kind: X86CountKind,
        flags: FlagUpdate,
    ) -> Result<(), LowerError> {
        word_or_wider(width)?;
        let caps = self.lowerer.host_scalar_caps;
        let (available, defined) = match kind {
            X86CountKind::Popcnt => (caps.popcnt, FlagSet::ALL_X86),
            X86CountKind::Tzcnt => (caps.bmi1, COUNT_FLAGS),
            X86CountKind::Lzcnt => (caps.lzcnt, COUNT_FLAGS),
        };
        let flags = FlagUpdate::Specific(flags.as_set().intersection(defined));
        self.before_flags(flags, FlagSet::ALL_X86, false);
        self.read(PhysReg::Rcx, src)?;
        let (result, value) = (PhysReg::Rax, PhysReg::Rcx);
        if available {
            let mut emitter = self.emit();
            match kind {
                X86CountKind::Popcnt => emitter.emit_popcnt(result, value, width),
                X86CountKind::Tzcnt => emitter.emit_tzcnt(result, value, width),
                X86CountKind::Lzcnt => emitter.emit_lzcnt(result, value, width),
            }
        } else {
            self.lowerer
                .emit_sw_x86_count(result, value, width, kind, flags)?;
        }
        self.write(dst, width)?;
        self.after_flags(flags, FlagSet::ALL_X86);
        Ok(())
    }

    /// ADCX or ADOX through ADC, which every host has.
    fn carry_add(
        &mut self,
        dst: VReg,
        src1: VReg,
        src2: VReg,
        width: OpWidth,
        kind: X86AdxKind,
        flags: FlagUpdate,
    ) -> Result<(), LowerError> {
        if !matches!(width, OpWidth::W32 | OpWidth::W64) {
            return Err(unsupported("operand width"));
        }
        self.read_flags(PhysReg::Rdx);
        let carry_bit = match kind {
            X86AdxKind::Adcx => 8,
            X86AdxKind::Adox => 0,
        };
        self.emit()
            .emit_bit_test_ri(BitTestRegOp::Test, PhysReg::Rdx, carry_bit, OpWidth::W32);
        self.read(PhysReg::Rax, src1)?;
        self.read(PhysReg::Rcx, src2)?;
        self.emit().emit_adc_rr(PhysReg::Rax, PhysReg::Rcx, width);
        self.emit().emit_setcc(X86Cond::B, PhysReg::Rcx);
        self.store_slot(VALUE, PhysReg::Rcx);
        self.write(dst, width)?;
        if flags.updates_any() {
            self.load_slot(PhysReg::Rax, VALUE);
            self.truncate(PhysReg::Rax, OpWidth::W8);
            self.emit()
                .emit_shl_ri(PhysReg::Rax, carry_bit, OpWidth::W32);
            self.merge_flags(1 << carry_bit);
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn multiply(
        &mut self,
        dst_lo: VReg,
        dst_hi: Option<VReg>,
        src1: VReg,
        src2: &SrcOperand,
        width: OpWidth,
        flags: FlagUpdate,
        signed: bool,
    ) -> Result<(), LowerError> {
        scalar(width)?;
        self.before_flags(flags, FlagSet::ALL_X86, false);
        self.read(PhysReg::Rax, src1)?;
        self.read_operand(PhysReg::Rcx, src2)?;
        let mut emitter = self.emit();
        if signed && dst_hi.is_none() && width != OpWidth::W8 {
            emitter.emit_imul_rr(PhysReg::Rax, PhysReg::Rcx, width);
        } else if signed {
            emitter.emit_imul(PhysReg::Rcx, width);
        } else {
            emitter.emit_mul(PhysReg::Rcx, width);
        }
        if width == OpWidth::W8 {
            // The 16-bit product is in AX. RDX does not take part.
            self.write(dst_lo, OpWidth::W16)?;
        } else {
            if dst_hi.is_some() {
                self.store_slot(VALUE, PhysReg::Rdx);
            }
            self.write(dst_lo, width)?;
            if let Some(dst_hi) = dst_hi {
                self.load_slot(PhysReg::Rax, VALUE);
                self.write(dst_hi, width)?;
            }
        }
        self.after_flags(flags, FlagSet::ALL_X86);
        Ok(())
    }

    // ------------------------------------------------------------------
    // Conditions and extensions
    // ------------------------------------------------------------------

    /// `RAX = cond ? 1 : 0`.
    fn condition(&mut self, cond: Condition) {
        if cond == Condition::Always {
            self.load_immediate(PhysReg::Rax, 1);
            return;
        }
        self.require_flags();
        self.emit()
            .emit_setcc(X86Cond::from_condition(cond), PhysReg::Rax);
        self.truncate(PhysReg::Rax, OpWidth::W8);
    }

    /// Conditional move that leaves all 64 bits of `dst` unchanged when the
    /// condition is false.
    fn conditional_move(
        &mut self,
        dst: VReg,
        src: VReg,
        cond: Condition,
        width: OpWidth,
    ) -> Result<(), LowerError> {
        scalar(width)?;
        if cond == Condition::Always {
            self.read(PhysReg::Rax, src)?;
            return self.write_truncated(dst, width);
        }
        self.require_flags();
        self.read(PhysReg::Rax, src)?;
        self.seed(dst);
        let skip = self
            .lowerer
            .emit_jcc_placeholder(X86Cond::from_condition(cond).invert());
        self.write_truncated(dst, width)?;
        self.lowerer.patch_rel32_to_current(skip)
    }

    /// Move bits 15:8 of RAX to bits 7:0.
    fn high_byte(&mut self, from_width: OpWidth) -> Result<(), LowerError> {
        if from_width != OpWidth::W8 {
            return Err(unsupported("high-byte register width"));
        }
        self.bytes(&[0x0F, 0xB6, 0xC4]); // movzx eax, ah
        Ok(())
    }

    /// Sign-extend the low `from` bits of RAX to 64 bits.
    fn sign_extend(&mut self, from: OpWidth) -> Result<(), LowerError> {
        match from {
            OpWidth::W8 | OpWidth::W16 | OpWidth::W32 => {
                self.emit()
                    .emit_movsx(PhysReg::Rax, PhysReg::Rax, from, OpWidth::W64);
                Ok(())
            }
            OpWidth::W64 => Ok(()),
            OpWidth::W128 => Err(unsupported("128-bit operation")),
        }
    }
}
