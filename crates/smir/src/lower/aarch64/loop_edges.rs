//! Loop edges of linked regions.
//!
//! Native code has to stop at a loop edge if the runtime asks for it or the
//! retirement budget does not cover another pass. An edge only compares the
//! retirement count with a limit within the budget. If it does not cover a pass, a
//! routine that all edges of the region share looks for a request and raises the
//! limit by up to [`Aarch64GuestRegs::RETIREMENT_SLICE`] instructions. Only if this
//! fails, the code out of line leaves the region.
//!
//! If a conditional branch is the loop edge, it follows the check and is the only
//! branch of the pass that is taken. The check then precedes the last pass as
//! well, and the code out of line has to test the condition again.
//!
//! None of this changes NZCV.

use crate::abi::aarch64::Aarch64GuestRegs;
use crate::ir::types::{BlockId, Condition, OpWidth, VReg};
use crate::lower::LowerError;

use super::Aarch64Lowerer;
use super::linked::{LINK, Scratches, ZERO};
use super::state_regs::A64OperandBacking;

pub(super) const RETIRED: u32 = Aarch64GuestRegs::RETIRED_COUNT_OFFSET as u32;
pub(super) const BUDGET: u32 = Aarch64GuestRegs::RETIREMENT_BUDGET_OFFSET as u32;
pub(super) const LIMIT: u32 = Aarch64GuestRegs::RETIREMENT_LIMIT_OFFSET as u32;
const EXIT_REQUEST: u32 = Aarch64GuestRegs::EXIT_REQUEST_PTR_OFFSET as u32;

/// What a conditional branch at the end of a block tests.
#[derive(Clone, Copy, Debug)]
pub(super) enum BlockTest {
    /// A condition code.
    Flags(u32),
    /// Whether the register is, or is not, zero.
    Register { register: u8, nonzero: bool },
}

impl BlockTest {
    fn negated(self) -> Self {
        match self {
            Self::Flags(condition) => Self::Flags(condition ^ 1),
            Self::Register { register, nonzero } => Self::Register {
                register,
                nonzero: !nonzero,
            },
        }
    }
}

/// The branch from a loop edge to its part out of line.
#[derive(Clone, Copy)]
enum LeaveBranch {
    /// Taken if the value in the register is negative. Reaches 32 KiB.
    Negative(u8),
    /// Taken if the value in the register is not 0.
    Nonzero(u8),
    Always,
}

/// The part of a loop edge that raises the limit or leaves the region.
pub(super) struct LoopLeave {
    /// The branch to it.
    branch: LeaveBranch,
    site: usize,
    scratches: Scratches,
    /// Where the edge continues if the region can run another pass.
    resume: usize,
    /// The test for another edge than the one of the loop, and its target.
    other: Option<(BlockTest, BlockId)>,
    /// Guest address of the block at the start of the loop.
    resume_pc: u64,
}

impl Aarch64Lowerer {
    /// What `condition` at the end of a block tests, with the condition code of
    /// the operation that made it if this one was folded into the branch. `None`
    /// if a register has to be loaded first.
    fn block_test(
        &self,
        condition: VReg,
        folded: Option<Condition>,
    ) -> Result<Option<BlockTest>, LowerError> {
        if let Some(condition) = folded {
            let code = self.guest_cond_code_opt(condition)?;
            return Ok(code.filter(|&code| code < 0b1110).map(BlockTest::Flags));
        }
        let register = match self.resolve_hybrid_backing(condition) {
            Some(A64OperandBacking::Phys(register)) => register,
            Some(_) => return Ok(None),
            None if matches!(condition, VReg::Imm(_)) => return Ok(None),
            None => Self::gpr_arm_or_x86(condition)?,
        };
        Ok(Some(BlockTest::Register {
            register,
            nonzero: true,
        }))
    }

    /// Lower the conditional branch at the end of `source` if one of its edges is
    /// that of a loop in a linked region. Returns `false` otherwise.
    pub(super) fn try_lower_loop_branch(
        &mut self,
        source: BlockId,
        condition: VReg,
        folded: Option<Condition>,
        true_target: BlockId,
        false_target: BlockId,
    ) -> Result<bool, LowerError> {
        if self.linked.is_none() || !self.budgeted_native_exit_edges {
            return Ok(false);
        }
        let resume = [true_target, false_target]
            .map(|target| self.native_exit_edges.get(&(source, target)).copied());
        let Some(test) = self.block_test(condition, folded)? else {
            return Ok(false);
        };
        let (start, resume_pc, test, other) = match resume {
            [Some(resume_pc), None] => (true_target, resume_pc, test, false_target),
            [None, Some(resume_pc)] => (false_target, resume_pc, test.negated(), true_target),
            _ => return Ok(false),
        };

        let avoid = match test {
            BlockTest::Flags(_) => None,
            BlockTest::Register { register, .. } => Some(register),
        };
        let leave = Some((test.negated(), other));
        let edge = self.page_edge(start);
        if edge.is_none_or(|edge| !edge.is_fast) {
            self.emit_loop_check(avoid.as_slice(), leave, resume_pc)?;
        }
        let start = match edge {
            Some(edge) => {
                self.emit_page_count(edge, leave, resume_pc)?;
                edge.head
            }
            None => start,
        };
        self.emit_block_test(test, start);
        self.lower_branch_edge(source, other)?;
        Ok(true)
    }

    pub(super) fn emit_block_test(&mut self, test: BlockTest, target: BlockId) {
        match test {
            BlockTest::Flags(condition) => self.emit_cond_branch_placeholder(condition, target),
            BlockTest::Register { register, nonzero } => {
                self.emit_compare_branch_placeholder(register, nonzero, target);
            }
        }
    }

    /// Branch back to `target`, or leave the region at `resume_pc` if the
    /// runtime asked for it or the budget does not cover another pass. Returns
    /// `false` in an ordinary region.
    pub(super) fn emit_linked_loop_edge(
        &mut self,
        target: BlockId,
        resume_pc: u64,
    ) -> Result<bool, LowerError> {
        if self.linked.is_none() {
            return Ok(false);
        }
        let Some(edge) = self.page_edge(target) else {
            self.emit_checked_jump(target, resume_pc)?;
            return Ok(true);
        };
        if !edge.is_fast {
            self.emit_loop_check(&[], None, resume_pc)?;
        }
        self.emit_page_count(edge, None, resume_pc)?;
        self.emit_branch_placeholder(edge.head);
        Ok(true)
    }

    /// [`Self::emit_loop_check`] and a branch back to `target`, in one instruction
    /// if it reaches the block.
    fn emit_checked_jump(&mut self, target: BlockId, resume_pc: u64) -> Result<(), LowerError> {
        const REACH: usize = 1 << 15;

        let (left, scratches) = self.emit_instructions_left(&[])?;
        let site = self.code.position();
        let start = self.block_offsets.get(&target).copied();
        let start = start.filter(|&start| start < site && site - start <= REACH);
        if let Some(start) = start
            && scratches.stack_bytes() == 0
        {
            self.emit_test_branch(left, 63, false, -((site - start) as i32))?;
            self.emit_loop_leave(LeaveBranch::Always, scratches, Some(start), None, resume_pc);
            return Ok(());
        }
        let branch = self.emit_negative_test(left)?;
        self.emit_loop_leave(branch, scratches, None, None, resume_pc);
        self.emit_branch_placeholder(target);
        Ok(())
    }

    /// Branch out of line if the region cannot run another pass. Keeps the
    /// registers in `avoid`.
    pub(super) fn emit_loop_check(
        &mut self,
        avoid: &[u8],
        other: Option<(BlockTest, BlockId)>,
        resume_pc: u64,
    ) -> Result<(), LowerError> {
        let (left, scratches) = self.emit_instructions_left(avoid)?;
        let branch = self.emit_negative_test(left)?;
        self.emit_loop_leave(branch, scratches, None, other, resume_pc);
        Ok(())
    }

    /// Load the instructions that the limit leaves after another pass, which are
    /// negative if it does not cover the pass, to a register that is not in
    /// `avoid`.
    fn emit_instructions_left(&mut self, avoid: &[u8]) -> Result<(u8, Scratches), LowerError> {
        // The home of the limit is smaller by the pass.
        let is_reduced = self.slot_home(LIMIT).is_some();
        let scratches = self.take_scratches(avoid, if is_reduced { 1 } else { 2 }, true)?;
        let left = scratches.registers[0];
        let last = scratches.registers.last().copied().unwrap_or(left);
        let limit = self.emit_slot_value(LIMIT, left);
        let retired = self.emit_slot_value(RETIRED, last);
        self.emit_addsub_reg(left, limit, retired, true, false, OpWidth::W64)?;
        if !is_reduced {
            let pass = self.longest_pass().unwrap_or(0) as i64;
            self.emit_addsub_imm(left, left, pass, true, false, OpWidth::W64)?;
        }
        Ok((left, scratches))
    }

    /// Prepare to branch if the limit does not cover another pass. Returns the
    /// place of the branch, `tbnz <register>, #63`, and the register. No scratch
    /// register may be on the stack.
    pub(super) fn emit_limit_test(&mut self) -> Result<(usize, u8), LowerError> {
        let (left, scratches) = self.emit_instructions_left(&[])?;
        let site = self.code.position();
        self.emit(0);
        self.release_scratches(&scratches);
        Ok((site, left))
    }

    /// Prepare for a branch that is taken if the value in `register` is negative.
    /// May change the register.
    fn emit_negative_test(&mut self, register: u8) -> Result<LeaveBranch, LowerError> {
        if !self.has_distant_leaves() {
            return Ok(LeaveBranch::Negative(register));
        }
        // lsr register, register, #63
        self.emit_bitfield(register, register, 0b10, 63, 63, OpWidth::W64)?;
        Ok(LeaveBranch::Nonzero(register))
    }

    /// Emit the `branch` of a loop edge out of line, and end the use of its
    /// `scratches`. If the region can run another pass, the edge continues at the
    /// offset `resume` or behind the branch.
    fn emit_loop_leave(
        &mut self,
        branch: LeaveBranch,
        scratches: Scratches,
        resume: Option<usize>,
        other: Option<(BlockTest, BlockId)>,
        resume_pc: u64,
    ) {
        let site = self.code.position();
        self.emit(0); // see `patch_leave_branch`
        self.release_scratches(&scratches);
        self.defer_loop_leave(LoopLeave {
            branch,
            site,
            scratches,
            resume: resume.unwrap_or_else(|| self.code.position()),
            other,
            resume_pc,
        });
    }

    fn patch_leave_branch(&mut self, branch: LeaveBranch, site: usize) -> Result<(), LowerError> {
        match branch {
            LeaveBranch::Negative(register) => {
                // The error that `try_distant_leaves` expects.
                Self::branch_scaled_imm(site, self.code.position(), 14)?;
                self.patch_test_branch_to_current(site, register, 63, true)
            }
            LeaveBranch::Nonzero(register) => {
                self.patch_compare_branch_to_current(site, register, true)
            }
            LeaveBranch::Always => self.patch_branch_to_current(site),
        }
    }

    /// Emit the parts of the loop edges that raise the limit or leave the region,
    /// and the routine that raises it.
    pub(super) fn emit_loop_leaves(&mut self) -> Result<(), LowerError> {
        let leaves = self.take_loop_leaves();
        if leaves.is_empty() {
            return Ok(());
        }
        let mut calls = Vec::with_capacity(leaves.len());
        for leave in leaves {
            self.patch_leave_branch(leave.branch, leave.site)?;
            self.emit_saved_scratches(&leave.scratches);
            calls.push(self.code.position());
            self.emit(0); // bl <raise the limit>, which skips the next one if it fails
            let offset = self.code.position();
            let distance = Self::branch_scaled_imm(offset, leave.resume, 26)?;
            self.emit(0x1400_0000 | distance); // b <resume>
            if let Some((test, target)) = leave.other {
                self.emit_block_test(test, target);
            }
            self.emit_linked_exit(leave.resume_pc, Aarch64GuestRegs::EXIT_REASON_BUDGET)?;
        }
        let routine = self.code.position();
        for call in calls {
            let distance = Self::branch_scaled_imm(call, routine, 26)?;
            self.code.patch_i32(call, (0x9400_0000 | distance) as i32);
        }
        self.emit_raise_routine()
    }

    /// The routine that raises the limit for a loop edge. It returns to the
    /// instruction behind the call, or to the one after that if the region has to
    /// leave. It keeps every register but `X30`.
    fn emit_raise_routine(&mut self) -> Result<(), LowerError> {
        let scratches = self.take_scratches(&[], 3, false)?;
        let registers = [0, 1, 2].map(|index| scratches.registers[index]);
        let retired = self.slot_home(RETIRED);
        let failures = self.emit_raise_limit(registers, retired)?;
        if let Some(home) = self.slot_home(LIMIT) {
            let pass = self.longest_pass().unwrap_or(0) as i64;
            self.emit_addsub_imm(home, registers[0], pass, true, false, OpWidth::W64)?;
        }
        self.emit_saved_scratches(&scratches);
        self.emit(0xd65f_03c0); // ret

        for failure in failures {
            self.patch_compare_branch_to_current(failure, registers[1], true)?;
        }
        self.release_scratches(&scratches);
        self.emit_addsub_imm(LINK, LINK, 4, false, false, OpWidth::W64)?;
        self.emit(0xd65f_03c0); // ret
        Ok(())
    }

    /// Raise the limit of the retirement count, which is in `retired` or in the
    /// state, within the budget. The new limit is in the first of the `registers`,
    /// which this changes. Returns the branches for a request of the runtime and
    /// for a budget that does not cover another pass. They are taken unless the
    /// second register is 0.
    pub(super) fn emit_raise_limit(
        &mut self,
        [limit, value, count]: [u8; 3],
        retired: Option<u8>,
    ) -> Result<[usize; 2], LowerError> {
        let pass = self.longest_pass().unwrap_or(0) as i64;
        self.emit_state_access(value, EXIT_REQUEST, true);
        self.emit_ldst_unsigned(value, value, 2, 0b01, 0); // ldr w<value>, [value]
        let requested = self.code.position();
        self.emit(0xb500_0000 | u32::from(value)); // cbnz value, <failure>

        self.emit_state_access(limit, BUDGET, true);
        let retired = retired.unwrap_or_else(|| {
            self.emit_state_access(count, RETIRED, true);
            count
        });
        self.emit_addsub_reg(limit, limit, retired, true, false, OpWidth::W64)?;
        self.emit_addsub_imm(value, limit, pass, true, false, OpWidth::W64)?;
        self.emit_bitfield(value, value, 0b10, 63, 63, OpWidth::W64)?; // lsr #63
        let exhausted = self.code.position();
        self.emit(0xb500_0000 | u32::from(value)); // cbnz value, <failure>

        let slice = Aarch64GuestRegs::RETIREMENT_SLICE as i64;
        self.emit_mov_imm(value, slice, OpWidth::W64)?;
        self.emit_minimum(limit, value)?;
        self.emit_addsub_reg(limit, limit, retired, false, false, OpWidth::W64)?;
        self.emit_state_access(limit, LIMIT, false);
        Ok([requested, exhausted])
    }

    /// Let the next loop edge or region look for a request if `block` is one of
    /// [`A64LinkedRegion::request_checks`](super::A64LinkedRegion::request_checks).
    pub(super) fn emit_request_check(&mut self, block: BlockId) -> Result<(), LowerError> {
        let linked = self.linked.as_ref();
        if linked.is_none_or(|linked| !linked.region.request_checks.contains(&block)) {
            return Ok(());
        }
        self.emit_state_access(ZERO, LIMIT, false);
        match self.slot_home(LIMIT) {
            // Less than any count.
            Some(home) => self.emit_mov_imm(home, -1, OpWidth::W64),
            None => Ok(()),
        }
    }

    /// Let the next loop edge or region look for a request if somebody made one
    /// before a callback returned. Uses `X9`.
    pub(super) fn emit_request_after_callback(&mut self) -> Result<(), LowerError> {
        const S: u8 = 9;
        if self.linked.is_none() {
            return Ok(());
        }
        self.emit_state_access(S, EXIT_REQUEST, true);
        self.emit_ldst_unsigned(S, S, 2, 0b01, 0); // ldr w9, [x9]
        let skip = self.code.position();
        self.emit(0xb400_0000 | u32::from(S)); // cbz x9, <skip>
        self.emit_state_access(ZERO, LIMIT, false);
        self.patch_compare_branch_to_current(skip, S, false)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ir::flags::FlagUpdate;
    use crate::ir::ops::{OpKind, SmirOp};
    use crate::ir::types::{ArchReg, ArmReg, FunctionId, OpId, SrcOperand, VirtualId};
    use crate::ir::{SmirBlock, SmirFunction, Terminator};
    use crate::lower::aarch64::A64LinkedRegion;
    use crate::lower::{LowerResult, SmirLowerer};

    const START: BlockId = BlockId(0);
    const EXIT: BlockId = BlockId(1);

    /// The words of a block that is a loop with this end.
    fn lower(operations: &[OpKind], end: Terminator) -> Vec<u32> {
        let (result, words) = lower_region(operations, end, &[]);
        words[result.block_offsets[&START] / 4..result.block_offsets[&EXIT] / 4].to_vec()
    }

    /// The region of a loop and of the block behind it, which leaves the region
    /// after its instructions.
    fn lower_region(
        operations: &[OpKind],
        end: Terminator,
        behind: &[OpKind],
    ) -> (LowerResult, Vec<u32>) {
        const LAST: BlockId = BlockId(2);
        let block = |id, pc, operations: &[OpKind], end| {
            let mut block = SmirBlock::new(id, pc);
            for (index, kind) in operations.iter().enumerate() {
                block.push_op(SmirOp::new(OpId(index as u16), pc, kind.clone()));
            }
            block.set_terminator(end);
            block
        };
        let mut function = SmirFunction::new(FunctionId(0), START, 0x1000);
        function.blocks = vec![
            block(START, 0x1000, operations, end),
            block(EXIT, 0x2000, behind, Terminator::Branch { target: LAST }),
            SmirBlock::new(LAST, 0x3000),
        ];

        let mut lowerer = Aarch64Lowerer::new();
        lowerer.set_hybrid_state_regs(true);
        lowerer.set_budgeted_native_exit_edges(true);
        lowerer.set_native_exits([(LAST, 0x3000)].into());
        lowerer.set_native_exit_edges([((START, START), 0x1000)].into());
        lowerer.set_block_insn_counts([(START, 3)].into(), false);
        lowerer.set_linked_region(A64LinkedRegion {
            entry_pc: 0x1000,
            longest_pass: 3,
            ..Default::default()
        });
        let result = lowerer.lower_function(&function).expect("lower the loop");
        let code = lowerer.finalize().expect("finalize the code");
        let words = code.chunks_exact(4);
        let words = words.map(|word| u32::from_le_bytes(word.try_into().unwrap()));
        (result, words.collect())
    }

    /// The distance of a conditional branch in instructions.
    fn distance(word: u32) -> i32 {
        ((word << 8) as i32) >> 13
    }

    /// The distance of a branch on a bit in instructions.
    fn test_distance(word: u32) -> i32 {
        ((word << 13) as i32) >> 18
    }

    #[test]
    fn a_pass_takes_one_branch() {
        let condition = VReg::Virtual(VirtualId(0));
        let test = |cond| OpKind::TestCondition {
            dst: condition,
            cond,
        };
        let register = VReg::Arch(ArchReg::Arm(ArmReg::X(5)));
        let branch = |cond, true_target, false_target| Terminator::CondBranch {
            cond,
            true_target,
            false_target,
        };
        for (operations, end, expected) in [
            // b.eq and, with the edges exchanged, b.ne.
            (
                vec![test(Condition::Eq)],
                branch(condition, START, EXIT),
                0x5400_0000,
            ),
            (
                vec![test(Condition::Eq)],
                branch(condition, EXIT, START),
                0x5400_0001,
            ),
            // cbnz x5 and cbz x5
            (vec![], branch(register, START, EXIT), 0xb500_0005),
            (vec![], branch(register, EXIT, START), 0xb400_0005),
        ] {
            let words = lower(&operations, end);
            let [.., leave, last] = words[..] else {
                panic!("{words:#010x?}");
            };
            assert_eq!(last & 0xff00_001f, expected, "{words:#010x?}");
            assert_eq!(distance(last), 1 - words.len() as i32, "{words:#010x?}");
            // The pass counts its instructions, subtracts and has one branch, tbnz,
            // for a request and for an exhausted budget.
            assert_eq!(words.len(), 4, "{words:#010x?}");
            assert_eq!(leave & 0xfff8_0000, 0xb7f8_0000, "{words:#010x?}");
            assert!(test_distance(leave) > 1, "{words:#010x?}");
        }

        // tbz back to the start, and the way out behind it.
        let words = lower(&[], Terminator::Branch { target: START });
        let [_, _, back, leave] = words[..] else {
            panic!("{words:#010x?}");
        };
        assert_eq!(back & 0xfff8_0000, 0xb6f8_0000, "{words:#010x?}");
        assert_eq!(test_distance(back), -2, "{words:#010x?}");
        assert_eq!(leave >> 26, 0b000101, "{words:#010x?}");
    }

    /// The branch on a bit reaches 32 KiB, and the other conditional branches
    /// reach 1 MiB.
    #[test]
    fn the_way_out_of_a_loop_in_a_long_region_is_distant() {
        let register = VReg::Arch(ArchReg::Arm(ArmReg::X(5)));
        let add = OpKind::Add {
            dst: register,
            src1: register,
            src2: SrcOperand::Imm(1),
            width: OpWidth::W64,
            flags: FlagUpdate::None,
        };
        let end = Terminator::CondBranch {
            cond: register,
            true_target: START,
            false_target: EXIT,
        };
        for (length, is_distant) in [(8_000, false), (9_000, true)] {
            let behind = vec![add.clone(); length];
            let (result, words) = lower_region(&[], end.clone(), &behind);
            let start = result.block_offsets[&START] / 4;
            let words = &words[start..result.block_offsets[&EXIT] / 4];
            // An unconditional branch to the other edge can follow.
            let leave = if is_distant { words[3] } else { words[2] };
            let (opcode, distance) = if is_distant {
                (0xb500_0000, distance(leave)) // cbnz
            } else {
                (0xb700_0000, test_distance(leave)) // tbnz
            };
            assert_eq!(leave & 0xff00_0000, opcode, "{words:#010x?}");
            assert!(distance > length as i32, "{words:#010x?}");
        }

        // The branch back does not reach the start.
        let end = Terminator::Branch { target: START };
        let words = lower(&vec![add; 9_000], end);
        let [.., leave, back] = words[..] else {
            panic!("no loop");
        };
        assert_eq!(leave & 0xfff8_0000, 0xb7f8_0000);
        let distance = (1 - words.len() as i32) as u32 & 0x3ff_ffff;
        assert_eq!(back, 0x1400_0000 | distance);
    }
}
