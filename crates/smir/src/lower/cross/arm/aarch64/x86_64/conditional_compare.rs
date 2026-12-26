//! `CCMP` and `CCMN`, whose NZCV stays in RFLAGS.
//!
//! The lifter expresses them with five operations that move NZCV through general
//! registers. A branch around the comparison gives the same result.

use crate::ir::flags::FlagUpdate;
use crate::ir::ops::{OpKind, SmirOp};
use crate::ir::types::{ArchReg, ArmReg, Condition, OpWidth, SrcOperand, VReg};
use crate::lower::LowerError;
use crate::lower::regalloc::PhysReg;

use super::flags::FlagForm;
use super::integer::AddSub;
use super::{ACC, Aarch64X86_64Lowerer};

const NZCV: VReg = VReg::Arch(ArchReg::Arm(ArmReg::Nzcv));

/// Number of operations in the pattern.
const LENGTH: usize = 5;

/// Compare `first` with `second` if `condition` holds, otherwise set NZCV to
/// `otherwise`.
struct ConditionalCompare<'a> {
    condition: Condition,
    op: AddSub,
    first: VReg,
    second: &'a SrcOperand,
    width: OpWidth,
    /// NZCV in bits 31 to 28.
    otherwise: u32,
}

impl Aarch64X86_64Lowerer {
    fn match_conditional_compare<'a>(&self, ops: &'a [SmirOp]) -> Option<ConditionalCompare<'a>> {
        let [test, compare, read, select, write, ..] = ops else {
            return None;
        };
        let OpKind::TestCondition {
            dst: tested,
            cond: condition,
        } = test.kind
        else {
            return None;
        };
        let (op, result, first, second, width) = match &compare.kind {
            OpKind::Sub {
                dst,
                src1,
                src2,
                width,
                flags: FlagUpdate::All,
            } => (AddSub::Sub, *dst, *src1, src2, *width),
            OpKind::Add {
                dst,
                src1,
                src2,
                width,
                flags: FlagUpdate::All,
            } => (AddSub::Add, *dst, *src1, src2, *width),
            _ => return None,
        };
        let OpKind::Mov {
            dst: compared,
            src: SrcOperand::Reg(NZCV),
            ..
        } = read.kind
        else {
            return None;
        };
        let OpKind::Select {
            dst: selected,
            cond,
            src_true,
            src_false: VReg::Imm(otherwise),
            ..
        } = select.kind
        else {
            return None;
        };
        let OpKind::Mov {
            dst: NZCV,
            src: SrcOperand::Reg(written),
            ..
        } = write.kind
        else {
            return None;
        };
        // No other operation may need the values that the pattern does not make.
        let end = self.operation + LENGTH;
        let is_private = |vreg| {
            let VReg::Virtual(id) = vreg else {
                return false;
            };
            self.block_plan()
                .and_then(|plan| plan.temporaries.get(&id))
                .is_some_and(|range| range.last_use < end)
        };
        let matches = cond == tested
            && src_true == compared
            && written == selected
            && self.is_unread(result)
            && [tested, compared, selected].into_iter().all(is_private)
            && !matches!(condition, Condition::Parity | Condition::NoParity);
        matches.then_some(ConditionalCompare {
            condition,
            op,
            first,
            second,
            width,
            otherwise: otherwise as u32,
        })
    }

    /// Lower a conditional comparison at the start of `ops`. Returns the number
    /// of operations it consists of, or 0 if there is none.
    pub(super) fn lower_conditional_compare(
        &mut self,
        ops: &[SmirOp],
    ) -> Result<usize, LowerError> {
        let Some(compare) = self.match_conditional_compare(ops) else {
            return Ok(0);
        };
        let condition = self.emit_condition(compare.condition)?;
        let skips = self.emit_jump_unless(condition)?;
        self.lower_comparison(compare.op, compare.first, compare.second, compare.width)?;
        if !skips.is_empty() {
            let form = self.host_nzcv_form().unwrap_or(FlagForm::Carry);
            let done = self.emit_jmp_placeholder();
            self.patch_all_to_current(&skips)?;
            self.emit_constant_flags(compare.otherwise, form);
            self.patch_rel32_to_current(done)?;
            self.set_host_nzcv(form);
        }
        Ok(LENGTH)
    }

    /// Set RFLAGS to the constant NZCV `nzcv` in the given form, `Carry` or
    /// `Borrow`. Uses `ACC`.
    fn emit_constant_flags(&mut self, nzcv: u32, form: FlagForm) {
        let flag = |bit: u32, position: u32| i64::from(nzcv >> bit & 1) << position;
        let [negative, zero, carry, overflow] = [31, 30, 29, 28];
        let mut flags = flag(negative, 7) | flag(zero, 6) | flag(carry, 0);
        if form == FlagForm::Borrow {
            flags ^= 1;
        }
        if !self.host.lahf {
            let flags = flags | flag(overflow, 11);
            self.asm().emit_push_imm32(flags as i32);
            self.code.emit_u8(0x9D); // POPFQ
            return;
        }
        // SAHF does not set OF, so an 8-bit addition that overflows does.
        self.emit_mov_imm(ACC, flags << 8 | flag(overflow, 0), OpWidth::W32);
        let mut e = self.asm();
        e.emit_add_ri(PhysReg::Rax, 0x7f, OpWidth::W8);
        e.code.emit_u8(0x9E); // SAHF
    }
}
