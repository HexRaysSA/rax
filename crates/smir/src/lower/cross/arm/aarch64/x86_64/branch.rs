//! Block ends: retirement, conditions, edges to other blocks and exits.

use crate::abi::aarch64::Aarch64GuestRegs;
use crate::ir::ops::X86AluEncoding;
use crate::ir::types::{BlockId, DispSize, OpWidth, VReg};
use crate::ir::{CallTarget, SmirBlock, Terminator};
use crate::lower::LowerError;
use crate::lower::regalloc::PhysReg;
use crate::lower::x86_64::X86Cond;

use super::conditional_compare::Skips;
use super::flag_plan::EdgeStore;
use super::flags::{HostCondition, HostNzcv};
use super::homes::StateWord;
use super::{A64_PC_OFFSET, ACC, Aarch64X86_64Lowerer, HI, RHS, STATE};

/// x86 ALU digit of ADD.
const ADD_DIGIT: u8 = 0;
/// x86 ALU digit of SUB.
const SUB_DIGIT: u8 = 5;
/// Opcode of the 8-bit form of CMP.
const CMP_OPCODE: u8 = 0x38;

/// Where an edge leads.
#[derive(Clone, Copy, Debug)]
enum Destination {
    /// To another block, after a store that lets the block find NZCV.
    Block { target: BlockId, store: EdgeStore },
    /// To another block as long as the budgets last, otherwise to the caller at
    /// the given guest PC.
    Budgeted(BlockId, u64),
    /// To the caller at the given guest PC.
    Exit(u64),
}

/// An edge at the end of a block.
#[derive(Clone, Copy, Debug)]
struct Edge {
    destination: Destination,
    /// Instructions that the edge counts.
    count: u64,
}

impl Edge {
    /// The block that the edge leads to without a condition.
    fn block(self) -> Option<BlockId> {
        match self.destination {
            Destination::Block { target, .. } => Some(target),
            _ => None,
        }
    }

    /// Whether a jump can follow the edge without further code in between, or
    /// with code that rarely runs.
    fn is_direct(self) -> bool {
        match self.destination {
            Destination::Block { store, .. } => store == EdgeStore::Nothing && self.count == 0,
            Destination::Budgeted(..) => false,
            Destination::Exit(_) => true,
        }
    }
}

impl Aarch64X86_64Lowerer {
    /// The edge between two blocks, if the first one has not counted its last
    /// `pending` instructions.
    fn edge(&self, from: BlockId, target: BlockId, pending: u64) -> Edge {
        let destination = match self.native_exit_edges.get(&(from, target)) {
            Some(&pc) if self.budgeted_native_exit_edges => Destination::Budgeted(target, pc),
            Some(&pc) => Destination::Exit(pc),
            None => Destination::Block {
                target,
                store: self.edge_store(target),
            },
        };
        Edge {
            destination,
            count: self.count_on_edge(target, pending),
        }
    }

    /// What the ordinary code of an edge from the current block to `target` stores.
    fn edge_store(&self, target: BlockId) -> EdgeStore {
        if self.lacks_stored_nzcv() {
            self.region.flags.edge_store(self.block, target)
        } else {
            EdgeStore::Nothing
        }
    }

    /// Jump to `target` unless it follows.
    pub(super) fn emit_jump_to_block(&mut self, target: BlockId, next: Option<BlockId>) {
        if next != Some(target) {
            let jump = self.emit_jmp_placeholder();
            self.pending_jumps.push((jump, target));
        }
    }

    /// Follow `edge`. `next` is the block after the code emitted here.
    fn emit_edge(&mut self, edge: Edge, next: Option<BlockId>) -> Result<(), LowerError> {
        let Edge { destination, count } = edge;
        match destination {
            Destination::Block { target, store } => {
                self.emit_edge_store(store)?;
                self.forget_host_nzcv();
                self.emit_count_instructions(count);
                self.emit_jump_to_block(target, next);
            }
            Destination::Budgeted(target, pc) => {
                self.emit_budgeted_edge(target, pc, count, next)?;
            }
            Destination::Exit(pc) => {
                self.complete_stored_nzcv()?;
                self.forget_host_nzcv();
                self.emit_count_instructions(count);
                self.emit_exit_to_guest_addr(pc);
            }
        }
        Ok(())
    }

    /// Let `jumps`, which are taken with NZCV in `flags`, follow `edge`, which is
    /// a direct one.
    fn connect_jumps(
        &mut self,
        jumps: Vec<usize>,
        edge: Edge,
        flags: Option<HostNzcv>,
    ) -> Result<(), LowerError> {
        if let Some(target) = edge.block() {
            self.pending_jumps
                .extend(jumps.into_iter().map(|jump| (jump, target)));
            return Ok(());
        }
        self.emit_cold_path(jumps, move |s| {
            s.host_nzcv = flags;
            s.emit_edge(edge, None)
        });
        Ok(())
    }

    /// Follow `when_true` if `condition` holds and `when_false` if not. The jumps of
    /// `skips`, which are in front of the test of `condition`, follow one of them too.
    fn lower_conditional_branch(
        &mut self,
        condition: HostCondition,
        skips: Skips,
        when_true: Edge,
        when_false: Edge,
        next: Option<BlockId>,
    ) -> Result<(), LowerError> {
        if condition == HostCondition::Always {
            debug_assert!(skips.jumps.is_empty());
            return self.emit_edge(when_true, next);
        }
        let flags = self.host_nzcv;
        let follows = |edge: Edge| edge.block().is_some_and(|target| next == Some(target));
        // The jump takes the edge that needs no code. If both need some, it takes
        // the one to the next block, whose code comes last.
        let jumps_if_false = match (when_true.is_direct(), when_false.is_direct()) {
            (true, true) => {
                follows(when_true) || when_true.block().is_some() && when_false.block().is_none()
            }
            (true, false) => false,
            (false, true) => true,
            (false, false) => follows(when_false),
        };
        let (condition, taken, inline) = if jumps_if_false {
            (condition.invert(), when_false, when_true)
        } else {
            (condition, when_true, when_false)
        };
        let mut jumps = self.emit_jump_if(condition)?;
        if skips.condition_holds == jumps_if_false {
            // The code of the other edge starts here.
            self.patch_all_to_current(&skips.jumps)?;
        } else {
            jumps.extend(skips.jumps);
        }
        if taken.is_direct() {
            self.connect_jumps(jumps, taken, flags)?;
            return self.emit_edge(inline, next);
        }
        self.emit_edge(inline, None)?;
        self.patch_all_to_current(&jumps)?;
        self.host_nzcv = flags;
        self.emit_edge(taken, next)
    }

    /// Continue at `target` while the budgets last and nothing asks for an exit.
    /// Otherwise leave at `resume_pc`. `loop_budget` counts the edges taken. The
    /// edge first counts `count` instructions.
    fn emit_budgeted_edge(
        &mut self,
        target: BlockId,
        resume_pc: u64,
        count: u64,
        next: Option<BlockId>,
    ) -> Result<(), LowerError> {
        let store = self.edge_store(target);
        self.emit_edge_store(store)?;
        let compares_again = store != EdgeStore::Nzcv && self.can_compare_again();
        let postponed = if compares_again {
            None
        } else {
            self.postpone_nzcv_store()
        };
        self.forget_host_nzcv();
        self.emit_count_instructions(count);
        let leave = move |s: &mut Self| {
            if compares_again {
                s.complete_stored_nzcv()?;
            } else if let Some(form) = postponed {
                s.emit_store_captured_flags(form);
            }
            s.emit_exit_to_guest_addr_with_reason(resume_pc, Aarch64GuestRegs::EXIT_REASON_BUDGET);
            Ok(())
        };
        if let Some(edge) = self.page_edge(target) {
            let guard_needs_nzcv = self.region.flags.stored_on_entry.contains(&edge.guard);
            return self.emit_page_edge(edge, compares_again && guard_needs_nzcv, leave);
        }
        if self.linked.is_some() {
            let covered = self.emit_limit_comparison();
            let exceeded = if next == Some(target) {
                self.emit_jcc_placeholder(covered.invert())
            } else {
                // The jump of a loop is the only branch that it takes.
                let jump = self.emit_jcc_placeholder(covered);
                self.pending_jumps.push((jump, target));
                self.emit_jmp_placeholder()
            };
            self.emit_cold_path(vec![exceeded], move |s| {
                s.emit_raise_or_leave(Some(target), leave)
            });
            return Ok(());
        }
        let mut exits = Vec::with_capacity(2);
        if let Some(slot) = self.pointers.exit_request {
            let mut e = self.asm();
            e.emit_mov_rm(RHS, PhysReg::Rbp, slot, OpWidth::W64);
            e.emit_alu_mi_disp(7, RHS, 0, DispSize::Auto, 0, OpWidth::W32); // CMP
            exits.push(self.emit_jcc_placeholder(X86Cond::Ne));
        }
        if self.retirement_budget_checks {
            let mut e = self.asm();
            e.emit_mov_rm(
                RHS,
                STATE,
                Aarch64GuestRegs::RETIRED_COUNT_OFFSET,
                OpWidth::W64,
            );
            e.emit_alu_mem_disp(
                CMP_OPCODE,
                RHS,
                STATE,
                Aarch64GuestRegs::RETIREMENT_BUDGET_OFFSET,
                DispSize::Auto,
                OpWidth::W64,
                X86AluEncoding::RegRm,
            );
            exits.push(self.emit_jcc_placeholder(X86Cond::Ae));
        }
        self.asm().emit_alu_mi_disp(
            SUB_DIGIT,
            STATE,
            Aarch64GuestRegs::LOOP_BUDGET_OFFSET,
            DispSize::Auto,
            1,
            OpWidth::W64,
        );
        // An edge needs a budget of at least 2, so that 1 is left.
        let exhausted = self.emit_jcc_placeholder(X86Cond::Be);
        self.emit_jump_to_block(target, next);
        self.emit_cold_path(exits, leave);
        self.emit_cold_path(vec![exhausted], move |s| {
            s.asm().emit_alu_mi_disp(
                ADD_DIGIT,
                STATE,
                Aarch64GuestRegs::LOOP_BUDGET_OFFSET,
                DispSize::Auto,
                1,
                OpWidth::W64,
            );
            leave(s)
        });
        Ok(())
    }

    fn lower_switch(
        &mut self,
        block: BlockId,
        index: VReg,
        targets: &[BlockId],
        default: BlockId,
        next: Option<BlockId>,
    ) -> Result<(), LowerError> {
        self.release_host_flags();
        let index = self.read_gpr(index, ACC)?;
        for (value, &target) in targets.iter().enumerate() {
            if i32::try_from(value).is_ok() {
                self.asm().emit_cmp_ri(index, value as i64, OpWidth::W64);
            } else {
                self.emit_mov_imm(HI, value as i64, OpWidth::W64);
                self.asm().emit_cmp_rr(index, HI, OpWidth::W64);
            }
            let jump = self.emit_jcc_placeholder(X86Cond::E);
            let edge = self.edge(block, target, 0);
            if edge.is_direct() {
                self.connect_jumps(vec![jump], edge, None)?;
            } else {
                self.emit_cold_path(vec![jump], move |s| s.emit_edge(edge, None));
            }
        }
        let edge = self.edge(block, default, 0);
        self.emit_edge(edge, next)
    }

    fn lower_exit_to_register(&mut self, target: VReg, reason: u64) -> Result<(), LowerError> {
        self.load_vreg_to(target, ACC, OpWidth::W64)?;
        self.emit_exit_to_acc_with_reason(reason, self.branch_type());
        Ok(())
    }

    /// Lower the end of `block`. Its edges count `pending` instructions.
    pub(super) fn lower_terminator(
        &mut self,
        block: &SmirBlock,
        pending: u64,
        next: Option<BlockId>,
    ) -> Result<(), LowerError> {
        match &block.terminator {
            Terminator::Branch { target } => {
                let branch_type = self.branch_type();
                if branch_type != 0 {
                    self.release_host_flags();
                    self.emit_typed_link(branch_type, self.homes.word(StateWord::RetiredCount));
                }
                let edge = self.edge(block.id, *target, pending);
                return self.emit_edge(edge, next);
            }
            Terminator::CondBranch {
                cond,
                true_target,
                false_target,
            } => {
                let (condition, skips) = match self.waiting_compare.take() {
                    Some(waiting) => self.emit_waiting_compare(&waiting, *cond)?,
                    None => (self.emit_branch_condition(*cond)?, Skips::default()),
                };
                let when_true = self.edge(block.id, *true_target, pending);
                let when_false = self.edge(block.id, *false_target, pending);
                return self
                    .lower_conditional_branch(condition, skips, when_true, when_false, next);
            }
            Terminator::Switch {
                index,
                targets,
                default,
            } => return self.lower_switch(block.id, *index, targets, *default, next),
            _ => {}
        }
        // Every other terminator leaves the function.
        self.release_host_flags();
        match &block.terminator {
            Terminator::IndirectBranch { target, .. } => {
                self.lower_exit_to_register(*target, Aarch64GuestRegs::EXIT_REASON_INDIRECT)
            }
            Terminator::Call { target, .. } | Terminator::TailCall { target, .. } => match target {
                CallTarget::GuestAddr(addr) => {
                    self.emit_exit_to_guest_addr_with_reason(
                        *addr,
                        Aarch64GuestRegs::EXIT_REASON_CALL,
                    );
                    Ok(())
                }
                CallTarget::Indirect(reg) => {
                    self.lower_exit_to_register(*reg, Aarch64GuestRegs::EXIT_REASON_CALL)
                }
                other => Err(LowerError::UnsupportedOp {
                    op: format!("AArch64 state-backed call target {other:?}"),
                }),
            },
            Terminator::Return { .. } => {
                let last = block.ops.last();
                let pc = last.map_or(block.guest_pc, |op| op.guest_pc + 4);
                self.emit_mov_imm(ACC, pc as i64, OpWidth::W64);
                self.asm()
                    .emit_mov_mr(STATE, A64_PC_OFFSET, ACC, OpWidth::W64);
                self.emit_epilogue();
                Ok(())
            }
            Terminator::Trap { .. } | Terminator::Unreachable => {
                // The interpreter raises the exception at the instruction.
                let pc = block.ops.last().map_or(block.guest_pc, |op| op.guest_pc);
                self.emit_fault_bail(pc)
            }
            other => Err(LowerError::UnsupportedOp {
                op: format!("AArch64-to-x86 terminator {other:?}"),
            }),
        }
    }
}
