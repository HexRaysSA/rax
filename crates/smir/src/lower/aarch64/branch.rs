//! Branch, call, and return lowering

use super::*;

impl Aarch64Lowerer {
    /// Lower direct, argument-free guest calls as native frontier exits.
    ///
    /// The call block's ordinary operations execute first (including guest
    /// link-register materialization), then the exit stub records the direct
    /// target PC and returns to the runtime trampoline. This requires X28 to
    /// hold the runtime state pointer. Cross-lowered AArch32/Thumb callers must
    /// validate the function with the AArch32 native clobber gate first.
    pub fn set_guest_call_exits(&mut self, enable: bool) {
        self.guest_call_exits = enable;
    }

    /// Lower structurally validated AArch32 direct/register BLX calls as
    /// interworking dispatcher exits. This mode must be paired with the
    /// AArch32 native clobber gate.
    pub fn set_guest_interworking_call_exits(&mut self, enable: bool) {
        self.guest_interworking_call_exits = enable;
    }

    /// `blr Xn` — call through a register, setting the link register (x30).
    pub(super) fn emit_blr_reg(&mut self, rn: u8) {
        self.emit(0xd63f_0000 | ((rn as u32) << 5));
    }

    pub(super) fn emit_branch_placeholder(&mut self, target: BlockId) {
        let offset = self.code.position();
        self.emit(0x1400_0000);
        self.branch_fixups.push(BranchFixup {
            offset,
            target,
            kind: BranchFixupKind::Uncond,
        });
    }

    pub(super) fn emit_cond_branch_placeholder(&mut self, cond: u32, target: BlockId) {
        let offset = self.code.position();
        self.emit(0x5400_0000 | (cond & 0xf));
        self.branch_fixups.push(BranchFixup {
            offset,
            target,
            kind: BranchFixupKind::Cond { cond: cond & 0xf },
        });
    }

    pub(super) fn emit_compare_branch_placeholder(
        &mut self,
        rt: u8,
        nonzero: bool,
        target: BlockId,
    ) {
        let offset = self.code.position();
        self.emit(if nonzero { 0xb500_0000 } else { 0xb400_0000 } | (rt as u32));
        self.branch_fixups.push(BranchFixup {
            offset,
            target,
            kind: BranchFixupKind::CompareAndBranch { rt, nonzero },
        });
    }

    pub(super) fn branch_scaled_imm(
        offset: usize,
        target_offset: usize,
        bits: u32,
    ) -> Result<u32, LowerError> {
        let delta = target_offset as i64 - offset as i64;
        if delta % 4 != 0 {
            return Err(LowerError::InvalidOperand {
                op: "AArch64 block branch".into(),
                operand: format!("unaligned target offset {target_offset}"),
            });
        }

        let scaled = delta / 4;
        let min = -(1_i64 << (bits - 1));
        let max = (1_i64 << (bits - 1)) - 1;
        if scaled < min || scaled > max {
            return Err(LowerError::RelocationOutOfRange {
                offset,
                target: target_offset,
            });
        }

        Ok((scaled as u32) & ((1_u32 << bits) - 1))
    }

    pub(super) fn fixup_branches(&mut self) -> Result<(), LowerError> {
        for fixup in self.branch_fixups.drain(..).collect::<Vec<_>>() {
            let Some(&target_offset) = self.block_offsets.get(&fixup.target) else {
                return Err(LowerError::UndefinedLabel {
                    label: format!("block_{}", fixup.target.0),
                });
            };

            let word = match fixup.kind {
                BranchFixupKind::Uncond => {
                    let imm26 = Self::branch_scaled_imm(fixup.offset, target_offset, 26)?;
                    0x1400_0000 | imm26
                }
                BranchFixupKind::Call => {
                    let imm26 = Self::branch_scaled_imm(fixup.offset, target_offset, 26)?;
                    0x9400_0000 | imm26
                }
                BranchFixupKind::Cond { cond } => {
                    let imm19 = Self::branch_scaled_imm(fixup.offset, target_offset, 19)?;
                    0x5400_0000 | (imm19 << 5) | (cond & 0xf)
                }
                BranchFixupKind::CompareAndBranch { rt, nonzero } => {
                    let imm19 = Self::branch_scaled_imm(fixup.offset, target_offset, 19)?;
                    let base = if nonzero { 0xb500_0000 } else { 0xb400_0000 };
                    base | (imm19 << 5) | (rt as u32)
                }
            };
            self.code.patch_i32(fixup.offset, word as i32);
        }
        Ok(())
    }

    pub(super) fn patch_branch_to_current(&mut self, insn_offset: usize) -> Result<(), LowerError> {
        let target = self.code.position();
        let imm26 = Self::branch_scaled_imm(insn_offset, target, 26)?;
        self.code
            .patch_i32(insn_offset, (0x1400_0000 | imm26) as i32);
        Ok(())
    }

    pub(super) fn patch_compare_branch_to_current(
        &mut self,
        insn_offset: usize,
        rt: u8,
        nonzero: bool,
    ) -> Result<(), LowerError> {
        let target = self.code.position();
        let imm19 = Self::branch_scaled_imm(insn_offset, target, 19)?;
        let base = if nonzero { 0xb500_0000 } else { 0xb400_0000 };
        self.code
            .patch_i32(insn_offset, (base | (imm19 << 5) | (rt as u32)) as i32);
        Ok(())
    }

    pub(super) fn patch_cond_branch_to_current(
        &mut self,
        insn_offset: usize,
        cond: u32,
    ) -> Result<(), LowerError> {
        let target = self.code.position();
        let imm19 = Self::branch_scaled_imm(insn_offset, target, 19)?;
        self.code.patch_i32(
            insn_offset,
            (0x5400_0000 | (imm19 << 5) | (cond & 0xf)) as i32,
        );
        Ok(())
    }

    pub(super) fn emit_branch_to_offset(&mut self, target_offset: usize) -> Result<(), LowerError> {
        let offset = self.code.position();
        let imm26 = Self::branch_scaled_imm(offset, target_offset, 26)?;
        self.emit(0x1400_0000 | imm26);
        Ok(())
    }

    pub(super) fn emit_compare_branch_to_offset(
        &mut self,
        rt: u8,
        nonzero: bool,
        target_offset: usize,
    ) -> Result<(), LowerError> {
        let offset = self.code.position();
        let imm19 = Self::branch_scaled_imm(offset, target_offset, 19)?;
        let base = if nonzero { 0xb500_0000 } else { 0xb400_0000 };
        self.emit(base | (imm19 << 5) | (rt as u32));
        Ok(())
    }

    pub(super) fn emit_test_branch(
        &mut self,
        rt: u8,
        bit: u32,
        nonzero: bool,
        offset: i32,
    ) -> Result<(), LowerError> {
        self.emit(Self::test_branch_word(rt, bit, nonzero, offset)?);
        Ok(())
    }

    pub(super) fn test_branch_word(
        rt: u8,
        bit: u32,
        nonzero: bool,
        offset: i32,
    ) -> Result<u32, LowerError> {
        if bit >= 64 {
            return Err(LowerError::InvalidOperand {
                op: "AArch64 test branch".into(),
                operand: format!("bit={bit}"),
            });
        }
        if offset % 4 != 0 {
            return Err(LowerError::InvalidOperand {
                op: "AArch64 test branch".into(),
                operand: format!("offset={offset}"),
            });
        }
        let imm14 = offset / 4;
        if !(-8192..=8191).contains(&imm14) {
            return Err(LowerError::InvalidOperand {
                op: "AArch64 test branch".into(),
                operand: format!("offset={offset}"),
            });
        }

        let b5 = bit >> 5;
        let b40 = bit & 0x1f;
        Ok((b5 << 31)
            | (0b011011 << 25)
            | ((nonzero as u32) << 24)
            | (b40 << 19)
            | (((imm14 as u32) & 0x3fff) << 5)
            | (rt as u32))
    }

    pub(super) fn patch_test_branch_to_current(
        &mut self,
        insn_offset: usize,
        rt: u8,
        bit: u32,
        nonzero: bool,
    ) -> Result<(), LowerError> {
        let target = self.code.position();
        let offset = target as i64 - insn_offset as i64;
        if offset < i32::MIN as i64 || offset > i32::MAX as i64 {
            return Err(LowerError::RelocationOutOfRange {
                offset: insn_offset,
                target,
            });
        }
        let word = Self::test_branch_word(rt, bit, nonzero, offset as i32)?;
        self.code.patch_i32(insn_offset, word as i32);
        Ok(())
    }

    pub(super) fn lower_cond_branch(
        &mut self,
        source: BlockId,
        cond: VReg,
        true_target: BlockId,
        false_target: BlockId,
        folded_cond: Option<Condition>,
    ) -> Result<(), LowerError> {
        if true_target == false_target {
            return self.lower_branch_edge(source, true_target);
        }
        if self.try_lower_loop_branch(source, cond, folded_cond, true_target, false_target)? {
            return Ok(());
        }

        if let Some(cond) = folded_cond {
            if cond == Condition::Always {
                return self.lower_branch_edge(source, true_target);
            }
            if let Some(resume_pc) = self.native_exit_edges.get(&(source, true_target)).copied() {
                let skips = self.emit_skip_if_cond_false(cond)?;
                if self.budgeted_native_exit_edges {
                    self.emit_budgeted_branch_edge(true_target, resume_pc)?;
                } else {
                    self.emit_native_exit(resume_pc)?;
                }
                for (off, inv) in skips {
                    self.patch_cond_branch_to_current(off, inv)?;
                }
            } else if let Some(native_cond) = self.guest_cond_code_opt(cond)? {
                if self.branches_around(source, true_target, false_target) {
                    self.emit_cond_branch_placeholder(native_cond ^ 1, false_target);
                    return self.lower_branch_edge(source, true_target);
                }
                self.emit_cond_branch_placeholder(native_cond, true_target);
            } else {
                // Canonical x86 CF Ugt / Ule direct branch to true_target.
                match cond {
                    Condition::Ugt => {
                        let eq_skip = self.code.position();
                        self.emit(0x5400_0000 | 0b0000); // B.EQ false_fallthrough
                        self.emit_cond_branch_placeholder(0b0011, true_target); // B.CC true_target
                        self.patch_cond_branch_to_current(eq_skip, 0b0000)?;
                    }
                    Condition::Ule => {
                        self.emit_cond_branch_placeholder(0b0000, true_target); // B.EQ true_target
                        self.emit_cond_branch_placeholder(0b0010, true_target); // B.CS true_target
                    }
                    _ => unreachable!(),
                }
            }
            return self.lower_branch_edge(source, false_target);
        }

        if let VReg::Imm(value) = cond {
            return self.lower_branch_edge(
                source,
                if value == 0 {
                    false_target
                } else {
                    true_target
                },
            );
        }

        if self.hybrid_state_regs && self.is_non_physical_gpr(cond) {
            let Some(backing) = self.resolve_hybrid_backing(cond) else {
                return Err(LowerError::UnsupportedOp {
                    op: format!("AArch64 hybrid branch condition {cond:?}"),
                });
            };
            if self.linked.is_some() {
                return self.lower_linked_cond_branch(source, backing, true_target, false_target);
            }
            const S: u8 = 9;
            self.emit_push_scratch(S);
            self.emit_load_backing(S, backing, 16)?;
            let taken = self.code.position();
            self.emit(0xb500_0000 | u32::from(S)); // cbnz x9, taken
            self.emit_pop_scratch(S);
            self.lower_branch_edge(source, false_target)?;
            self.patch_compare_branch_to_current(taken, S, true)?;
            self.emit_pop_scratch(S);
            return self.lower_branch_edge(source, true_target);
        }

        let cond_reg = Self::gpr_arm_or_x86(cond)?;
        if let Some(resume_pc) = self.native_exit_edges.get(&(source, true_target)).copied() {
            // CBZ skips the true-edge exit/budget stub when the materialized
            // condition is false.
            let skip_exit = self.code.position();
            self.emit(0xb400_0000 | (cond_reg as u32));
            if self.budgeted_native_exit_edges {
                self.emit_budgeted_branch_edge(true_target, resume_pc)?;
            } else {
                self.emit_native_exit(resume_pc)?;
            }
            self.patch_compare_branch_to_current(skip_exit, cond_reg, false)?;
        } else if self.branches_around(source, true_target, false_target) {
            self.emit_compare_branch_placeholder(cond_reg, false, false_target);
            return self.lower_branch_edge(source, true_target);
        } else {
            self.emit_compare_branch_placeholder(cond_reg, true, true_target);
        }
        self.lower_branch_edge(source, false_target)
    }

    /// Whether a conditional branch at the end of `source` should test the
    /// opposite condition: its taken target follows, and the edge to the other
    /// one is a plain branch.
    pub(super) fn branches_around(
        &self,
        source: BlockId,
        true_target: BlockId,
        false_target: BlockId,
    ) -> bool {
        self.next_block == Some(true_target)
            && !self.native_exit_edges.contains_key(&(source, false_target))
    }

    /// Remove the branch at the end of the current block if it leads to the
    /// block that follows. Labels at the branch then name the start of that
    /// block, and no label lies behind it.
    pub(super) fn drop_branch_to_next_block(&mut self) {
        let end = self.code.position();
        let next = self.next_block;
        let is_redundant = |fixup: &BranchFixup| {
            matches!(fixup.kind, BranchFixupKind::Uncond)
                && fixup.offset + 4 == end
                && Some(fixup.target) == next
        };
        if self.branch_fixups.last().is_some_and(is_redundant) {
            self.branch_fixups.pop();
            self.code.truncate(end - 4);
        }
    }

    pub(super) fn lower_branch_edge(
        &mut self,
        source: BlockId,
        target: BlockId,
    ) -> Result<(), LowerError> {
        if let Some(resume_pc) = self.native_exit_edges.get(&(source, target)).copied() {
            if self.budgeted_native_exit_edges {
                self.emit_budgeted_branch_edge(target, resume_pc)
            } else {
                self.emit_native_exit(resume_pc)
            }
        } else {
            self.emit_branch_placeholder(target);
            Ok(())
        }
    }

    pub(super) fn folded_branch_condition(block: &SmirBlock) -> (Option<usize>, Option<Condition>) {
        let Terminator::CondBranch {
            cond: branch_cond, ..
        } = &block.terminator
        else {
            return (None, None);
        };
        // Retirement does not change NZCV. A framed B.cond puts its pure
        // condition immediately before Commit; retain that Commit while
        // folding the condition into the native branch instruction.
        let Some((
            index,
            SmirOp {
                kind: OpKind::TestCondition { dst, cond },
                ..
            },
        )) = block
            .ops
            .iter()
            .enumerate()
            .rev()
            .find(|(_, op)| !matches!(op.kind, OpKind::ArmInstructionCommit { .. }))
        else {
            return (None, None);
        };
        if dst == branch_cond && matches!(dst, VReg::Virtual(_)) {
            (Some(index), Some(*cond))
        } else {
            (None, None)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ir::types::{FunctionId, OpId};

    const X0: VReg = VReg::Arch(ArchReg::Arm(ArmReg::X(0)));
    const RET: u32 = 0xd65f_03c0;

    fn block(id: u32, terminator: Terminator) -> SmirBlock {
        let mut block = SmirBlock::new(BlockId(id), 0x1000 + u64::from(id) * 4);
        block.set_terminator(terminator);
        block
    }

    fn branch(target: u32) -> Terminator {
        Terminator::Branch {
            target: BlockId(target),
        }
    }

    fn branch_if(cond: VReg, taken: u32, other: u32) -> Terminator {
        Terminator::CondBranch {
            cond,
            true_target: BlockId(taken),
            false_target: BlockId(other),
        }
    }

    fn leave() -> Terminator {
        Terminator::Return { values: Vec::new() }
    }

    fn words(blocks: Vec<SmirBlock>) -> Vec<u32> {
        let mut function = SmirFunction::new(FunctionId(0), BlockId(0), 0x1000);
        function.blocks = blocks;
        let mut lowerer = Aarch64Lowerer::new();
        lowerer.lower_function(&function).expect("lower the blocks");
        let code = lowerer.finalize().expect("finalize the code");
        code.chunks_exact(4)
            .map(|word| u32::from_le_bytes(word.try_into().unwrap()))
            .collect()
    }

    #[test]
    fn an_edge_to_the_next_block_needs_no_branch() {
        let blocks = vec![block(0, branch(1)), block(1, branch(1)), block(2, leave())];
        // Block 1 is a loop: its branch leads to itself, not to block 2.
        assert_eq!(words(blocks), [0x1400_0000, RET]);
    }

    #[test]
    fn a_conditional_branch_falls_through_to_the_next_block() {
        // cbnz x0, <2>; the edge to block 1 falls through.
        let blocks = vec![
            block(0, branch_if(X0, 2, 1)),
            block(1, leave()),
            block(2, leave()),
        ];
        assert_eq!(words(blocks), [0xb500_0040, RET, RET]);
        // cbz x0, <2>; the taken edge to block 1 falls through.
        let blocks = vec![
            block(0, branch_if(X0, 1, 2)),
            block(1, leave()),
            block(2, leave()),
        ];
        assert_eq!(words(blocks), [0xb400_0040, RET, RET]);
    }

    #[test]
    fn a_folded_condition_is_inverted_in_front_of_its_target() {
        let condition = VReg::virt(0);
        let test = |cond| {
            let mut entry = block(0, branch_if(condition, 1, 2));
            entry.push_op(SmirOp::new(
                OpId(0),
                0x1000,
                OpKind::TestCondition {
                    dst: condition,
                    cond,
                },
            ));
            words(vec![entry, block(1, leave()), block(2, leave())])
        };
        assert_eq!(test(Condition::Eq), [0x5400_0041, RET, RET]); // b.ne <2>
        assert_eq!(test(Condition::Sge), [0x5400_004b, RET, RET]); // b.lt <2>
    }
}
