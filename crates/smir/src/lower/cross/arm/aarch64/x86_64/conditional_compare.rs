//! `CCMP` and `CCMN`, whose NZCV stays in RFLAGS.
//!
//! The lifter expresses them with five operations that move NZCV through general
//! registers. A branch around the comparison gives the same result. In front of a
//! conditional branch, the branch around the comparison leads to its target at once.

use crate::ir::flags::FlagUpdate;
use crate::ir::ops::{OpKind, SmirOp};
use crate::ir::types::{Condition, OpWidth, SrcOperand, VReg};
use crate::ir::{SmirBlock, Terminator};
use crate::lower::LowerError;
use crate::lower::regalloc::PhysReg;

use super::flag_plan::EdgeStore;
use super::flags::{FlagForm, HostCondition, condition_holds};
use super::integer::AddSub;
use super::region::{Fused, NZCV};
use super::{ACC, Aarch64X86_64Lowerer};

/// Number of operations in the pattern.
pub(super) const LENGTH: usize = 5;

/// Compare `first` with `second` if `condition` holds, otherwise set NZCV to
/// `otherwise`.
#[derive(Clone, Debug)]
pub(super) struct ConditionalCompare {
    pub(super) condition: Condition,
    pub(super) op: AddSub,
    pub(super) first: VReg,
    pub(super) second: SrcOperand,
    pub(super) width: OpWidth,
    /// NZCV in bits 31 to 28.
    pub(super) otherwise: u32,
    /// The values that only the operations of the pattern use: the results of the
    /// comparison, of the test, of the read of NZCV and of the selection.
    result: VReg,
    temporaries: [VReg; 3],
}

impl ConditionalCompare {
    /// The one at the start of `ops`.
    pub(super) fn of(ops: &[SmirOp]) -> Option<Self> {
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
        let temporaries = [tested, compared, selected];
        let is_temporary = |register: &VReg| matches!(register, VReg::Virtual(_));
        let matches = cond == tested
            && src_true == compared
            && written == selected
            && temporaries.iter().all(is_temporary)
            && matches!(result, VReg::Virtual(_) | VReg::Imm(_))
            && !matches!(condition, Condition::Parity | Condition::NoParity);
        matches.then(|| Self {
            condition,
            op,
            first,
            second: second.clone(),
            width,
            otherwise: otherwise as u32,
            result,
            temporaries,
        })
    }

    /// Whether `cond` holds without the comparison.
    fn holds_otherwise(&self, cond: Condition) -> bool {
        condition_holds(cond, (self.otherwise >> 28) as u8)
    }
}

/// A conditional comparison that waits for the branch at the end of its block.
#[derive(Clone, Debug)]
pub(super) struct WaitingCompare {
    compare: ConditionalCompare,
    /// The first of its operations.
    operation: usize,
}

/// The jumps around a comparison in front of a branch.
#[derive(Debug, Default)]
pub(super) struct Skips {
    pub(super) jumps: Vec<usize>,
    /// Whether they follow the edge that the branch takes if its condition holds.
    pub(super) condition_holds: bool,
}

impl Aarch64X86_64Lowerer {
    /// The pattern at the current operation if no other operation needs the values
    /// that its code does not make.
    fn match_conditional_compare(&self, ops: &[SmirOp]) -> Option<ConditionalCompare> {
        let compare = ConditionalCompare::of(ops)?;
        let end = self.operation + LENGTH;
        let is_private = |vreg| {
            let VReg::Virtual(id) = vreg else {
                return false;
            };
            self.block_plan()
                .and_then(|plan| plan.temporaries.get(&id))
                .is_some_and(|range| range.last_use < end)
        };
        let is_free = self.is_unread(compare.result)
            && compare.temporaries.iter().all(|&vreg| is_private(vreg));
        is_free.then_some(compare)
    }

    /// Lower a conditional comparison at the current operation of `block`. Returns the
    /// number of operations it consists of, or 0 if there is none.
    pub(super) fn lower_conditional_compare(
        &mut self,
        block: &SmirBlock,
    ) -> Result<usize, LowerError> {
        let Some(compare) = self.match_conditional_compare(&block.ops[self.operation..]) else {
            return Ok(0);
        };
        if self.ends_with_branch_on_flags(block) {
            self.waiting_compare = Some(WaitingCompare {
                compare,
                operation: self.operation,
            });
            return Ok(LENGTH);
        }
        let condition = self.emit_condition(compare.condition)?;
        let form = self.emit_gated_flags(condition, compare.otherwise, |s| {
            s.emit_comparison(&compare)?;
            s.host_nzcv_form()
                .ok_or_else(|| LowerError::Internal("a comparison without NZCV".into()))
        })?;
        self.set_host_nzcv(form);
        Ok(LENGTH)
    }

    fn emit_comparison(&mut self, compare: &ConditionalCompare) -> Result<(), LowerError> {
        self.lower_comparison(compare.op, compare.first, &compare.second, compare.width)
    }

    /// Whether the conditional comparison at the current operation of `block` is in
    /// front of a branch that tests NZCV, and both ways do without NZCV.
    fn ends_with_branch_on_flags(&self, block: &SmirBlock) -> bool {
        let Terminator::CondBranch {
            cond,
            true_target,
            false_target,
        } = &block.terminator
        else {
            return false;
        };
        let tests_flags = matches!(
            self.fused_value(*cond),
            Some(Fused::Condition(condition)) if condition != Condition::Always
        );
        let mut others = block.ops[self.operation + LENGTH..].iter();
        let flags = &self.region.flags;
        let needs_nzcv = |target| flags.edge_store(block.id, target) == EdgeStore::Nzcv;
        let at_end = flags.blocks.get(&block.id);
        tests_flags
            && others.all(|op| op.kind.dests() == [*cond])
            && at_end.is_some_and(|flags| flags.comparison_before(block.ops.len()).is_some())
            && !needs_nzcv(*true_target)
            && !needs_nzcv(*false_target)
    }

    /// Lower the comparison that waits for the branch on `cond`. Returns the condition
    /// of the branch, and the jumps around the comparison. RFLAGS holds NZCV only behind
    /// some of the jumps, so nothing may rely on it.
    pub(super) fn emit_waiting_compare(
        &mut self,
        waiting: &WaitingCompare,
        cond: VReg,
    ) -> Result<(HostCondition, Skips), LowerError> {
        let Some(Fused::Condition(tested)) = self.fused_value(cond) else {
            return Err(LowerError::Internal(
                "a conditional comparison without a branch on NZCV".into(),
            ));
        };
        let compare = &waiting.compare;
        let end = std::mem::replace(&mut self.operation, waiting.operation);
        let gate = self.emit_condition(compare.condition)?;
        let jumps = self.emit_jump_unless(gate)?;
        self.emit_comparison(compare)?;
        self.operation = end;
        let condition = self.emit_condition(tested)?;
        self.forget_host_nzcv();
        let condition_holds = compare.holds_otherwise(tested);
        let skips = Skips {
            jumps,
            condition_holds,
        };
        Ok((condition, skips))
    }

    /// Leave in RFLAGS the NZCV that `emit` computes if `condition` holds, and
    /// `otherwise` if not. Returns the form of both. Uses `ACC`.
    pub(super) fn emit_gated_flags(
        &mut self,
        condition: HostCondition,
        otherwise: u32,
        emit: impl FnOnce(&mut Self) -> Result<FlagForm, LowerError>,
    ) -> Result<FlagForm, LowerError> {
        let skips = self.emit_jump_unless(condition)?;
        let form = emit(self)?;
        if !skips.is_empty() {
            let done = self.emit_jmp_placeholder();
            self.patch_all_to_current(&skips)?;
            self.emit_constant_flags(otherwise, form);
            self.patch_rel32_to_current(done)?;
        }
        Ok(form)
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
