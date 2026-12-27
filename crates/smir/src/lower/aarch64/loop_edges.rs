//! Loop edges of linked regions.
//!
//! Native code has to stop at a loop edge if the runtime asks for it or the
//! retirement budget does not cover another pass. Both show in one value, so an
//! edge has one branch for them, which leads out of line. If a conditional branch
//! is the loop edge, it follows this check and is the only branch of the pass
//! that is taken. The check then precedes the last pass as well, and the code out
//! of line has to test the condition again.
//!
//! None of this changes NZCV.

use crate::abi::aarch64::Aarch64GuestRegs;
use crate::ir::types::{BlockId, Condition, OpWidth, VReg};
use crate::lower::LowerError;

use super::Aarch64Lowerer;
use super::linked::Scratches;
use super::state_regs::A64OperandBacking;

const RETIRED: u32 = Aarch64GuestRegs::RETIRED_COUNT_OFFSET as u32;
pub(super) const BUDGET: u32 = Aarch64GuestRegs::RETIREMENT_BUDGET_OFFSET as u32;
const EXIT_REQUEST: u32 = Aarch64GuestRegs::EXIT_REQUEST_PTR_OFFSET as u32;

/// What a conditional branch at the end of a block tests.
#[derive(Clone, Copy, Debug)]
enum BlockTest {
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

/// The part of a loop edge that leaves the region.
pub(super) struct LoopLeave {
    /// The branch to it, which is taken unless `value` is 0.
    site: usize,
    value: u8,
    scratches: Scratches,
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
        self.emit_loop_check(avoid.as_slice(), Some((test.negated(), other)), resume_pc)?;
        self.emit_block_test(test, start);
        self.lower_branch_edge(source, other)?;
        Ok(true)
    }

    fn emit_block_test(&mut self, test: BlockTest, target: BlockId) {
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
        self.emit_loop_check(&[], None, resume_pc)?;
        self.emit_branch_placeholder(target);
        Ok(true)
    }

    /// Branch out of line if the region cannot run another pass. Keeps the
    /// registers in `avoid`.
    fn emit_loop_check(
        &mut self,
        avoid: &[u8],
        other: Option<(BlockTest, BlockId)>,
        resume_pc: u64,
    ) -> Result<(), LowerError> {
        let Some(pass) = self.longest_pass() else {
            return Ok(());
        };
        let scratches = self.take_scratches(avoid, 2, true)?;
        let [value, remaining] = [scratches.registers[0], scratches.registers[1]];

        // remaining = budget - retired - pass, which is negative if the budget does
        // not cover the pass.
        let is_reduced = self.slot_home(BUDGET).is_some();
        let budget = self.emit_slot_value(BUDGET, value);
        let retired = self.emit_slot_value(RETIRED, remaining);
        self.emit_addsub_reg(remaining, budget, retired, true, false, OpWidth::W64)?;
        if !is_reduced {
            self.emit_addsub_imm(remaining, remaining, pass as i64, true, false, OpWidth::W64)?;
        }
        let request = self.emit_slot_value(EXIT_REQUEST, value);
        self.emit_ldst_unsigned(value, request, 2, 0b01, 0); // ldr w<value>, [request]
        // orr value, value, remaining, lsr #63
        self.emit_logic_shifted(value, value, remaining, 0b01, false, 0b01, 63, OpWidth::W64)?;
        let site = self.code.position();
        self.emit(0xb500_0000 | u32::from(value)); // cbnz value, <leave>
        self.release_scratches(&scratches);
        self.defer_loop_leave(LoopLeave {
            site,
            value,
            scratches,
            other,
            resume_pc,
        });
        Ok(())
    }

    /// Emit the parts of the loop edges that leave the region.
    pub(super) fn emit_loop_leaves(&mut self) -> Result<(), LowerError> {
        for leave in self.take_loop_leaves() {
            self.patch_compare_branch_to_current(leave.site, leave.value, true)?;
            self.emit_saved_scratches(&leave.scratches);
            if let Some((test, target)) = leave.other {
                self.emit_block_test(test, target);
            }
            self.emit_linked_exit(leave.resume_pc, Aarch64GuestRegs::EXIT_REASON_BUDGET)?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ir::ops::{OpKind, SmirOp};
    use crate::ir::types::{ArchReg, ArmReg, FunctionId, OpId, VirtualId};
    use crate::ir::{SmirBlock, SmirFunction, Terminator};
    use crate::lower::SmirLowerer;
    use crate::lower::aarch64::A64LinkedRegion;

    const START: BlockId = BlockId(0);
    const EXIT: BlockId = BlockId(1);

    /// The words of a block that is a loop with this end.
    fn lower(operations: &[OpKind], end: Terminator) -> Vec<u32> {
        let mut block = SmirBlock::new(START, 0x1000);
        for (index, kind) in operations.iter().enumerate() {
            block.push_op(SmirOp::new(OpId(index as u16), 0x1000, kind.clone()));
        }
        block.set_terminator(end);
        let mut function = SmirFunction::new(FunctionId(0), START, 0x1000);
        function.blocks = vec![block, SmirBlock::new(EXIT, 0x2000)];

        let mut lowerer = Aarch64Lowerer::new();
        lowerer.set_hybrid_state_regs(true);
        lowerer.set_budgeted_native_exit_edges(true);
        lowerer.set_native_exits([(EXIT, 0x2000)].into());
        lowerer.set_native_exit_edges([((START, START), 0x1000)].into());
        lowerer.set_block_insn_counts([(START, 3)].into(), false);
        lowerer.set_linked_region(A64LinkedRegion {
            entry_pc: 0x1000,
            longest_pass: 3,
            ..Default::default()
        });
        let result = lowerer.lower_function(&function).expect("lower the loop");
        let code = lowerer.finalize().expect("finalize the code");
        code[result.block_offsets[&START]..result.block_offsets[&EXIT]]
            .chunks_exact(4)
            .map(|word| u32::from_le_bytes(word.try_into().unwrap()))
            .collect()
    }

    /// The distance of a conditional branch in instructions.
    fn distance(word: u32) -> i32 {
        ((word << 8) as i32) >> 13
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
            // One branch leaves for a request and for an exhausted budget.
            assert_eq!(leave & 0xff00_0000, 0xb500_0000, "{words:#010x?}");
            assert!(distance(leave) > 1, "{words:#010x?}");
            let is_branch =
                |word: &&u32| matches!(*word >> 24, 0x14..=0x17 | 0x34..=0x37 | 0x54 | 0xb4..=0xb7);
            assert_eq!(words.iter().filter(is_branch).count(), 2, "{words:#010x?}");
        }

        let words = lower(&[], Terminator::Branch { target: START });
        let expected = 0x1400_0000 | (1 - words.len() as i32) as u32 & 0x3ff_ffff;
        assert_eq!(words.last(), Some(&expected), "{words:#010x?}");
    }
}
