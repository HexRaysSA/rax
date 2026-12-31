//! Block lowering and instruction fusion dispatch.

use crate::ir::SmirBlock;
use crate::ir::ops::SmirOp;
use crate::ir::types::VReg;
use crate::lower::{LowerError, positions};

use super::Aarch64Lowerer;

impl Aarch64Lowerer {
    pub(super) fn lower_ops(&mut self, block_ops: &[SmirOp]) -> Result<(), LowerError> {
        if !self.hybrid_state_regs {
            return self.lower_fusible_ops(block_ops);
        }

        // Peepholes encode physical register numbers directly, bypassing
        // try_lower_op_hybrid. Check the entire guest instruction: a reserved
        // source or destination can appear only in the last op of a match.
        // Keep private virtual intermediates eligible for fusion.
        self.begin_kept_values(block_ops);
        let instructions = block_ops.chunk_by(|a, b| a.guest_pc == b.guest_pc);
        for (number, insn) in instructions.enumerate() {
            let position = positions::Position::Instruction(insn[0].guest_pc);
            positions::note(self.code.position(), position);
            self.begin_kept_instruction(number, insn);
            self.begin_linked_instruction(insn);
            if self.state_backed_operands(insn).next().is_some() {
                self.lower_state_backed_ops(insn)?;
            } else {
                self.lower_fusible_ops(insn)?;
            }
        }
        Ok(())
    }

    /// The operands of `ops` that are in guest state.
    fn state_backed_operands<'a>(&'a self, ops: &'a [SmirOp]) -> impl Iterator<Item = VReg> + 'a {
        let operands = ops
            .iter()
            .flat_map(|op| op.kind.source_vregs().into_iter().chain(op.kind.dests()));
        operands.filter(|&register| self.is_state_backed_gpr(register))
    }

    /// Lower one guest instruction that names registers without a host register
    /// of their own. Its operations can be fused if all these have a home.
    fn lower_state_backed_ops(&mut self, insn: &[SmirOp]) -> Result<(), LowerError> {
        let have_homes = self
            .state_backed_operands(insn)
            .all(|register| self.register_home(register).is_some());
        if have_homes {
            let homed: Option<Vec<SmirOp>> =
                insn.iter().map(|op| self.with_register_homes(op)).collect();
            if let Some(ops) = homed {
                return self.with_host_names(|this| this.lower_fusible_ops(&ops));
            }
        }
        insn.iter().try_for_each(|op| self.lower_op(op))
    }

    fn lower_fusible_ops(&mut self, block_ops: &[SmirOp]) -> Result<(), LowerError> {
        let mut rest = block_ops;
        while let Some(op) = rest.first() {
            let start = self.code.position();
            let kept = self.kept_values().cloned();
            let fused = match self.try_lower_fused_sequence(rest) {
                // Most sequences name host registers. A temporary value of an
                // earlier instruction can be on the stack.
                Err(LowerError::InvalidRegister(_)) if self.hybrid_state_regs => None,
                fused => fused?,
            };
            let consumed = match fused {
                Some(consumed) if !self.loses_a_value(&rest[..consumed]) => consumed,
                _ => {
                    self.code.truncate(start);
                    self.abandon_operation(kept);
                    self.lower_op(op)?;
                    1
                }
            };
            rest = &rest[consumed..];
        }
        Ok(())
    }

    /// Emit the first operations of `ops` as one sequence, and return their
    /// number. Only the result of the last one is certain to be written.
    fn try_lower_fused_sequence(&mut self, ops: &[SmirOp]) -> Result<Option<usize>, LowerError> {
        type Attempt = fn(&mut Aarch64Lowerer, &[SmirOp]) -> Result<Option<usize>, LowerError>;
        // These emit INLINE native loads/stores at the raw guest address, which is
        // correct only when NOT routing memory through the MMU helpers. Skip them
        // in mem_helpers mode so Load/Store reach the call-out path in lower_op.
        const ACCESSES: [Attempt; 6] = [
            Aarch64Lowerer::try_lower_fused_signed_load_w,
            Aarch64Lowerer::try_lower_fused_ldpsw_pair,
            Aarch64Lowerer::try_lower_fused_mem_indexed,
            Aarch64Lowerer::try_lower_fused_pair_indexed,
            Aarch64Lowerer::try_lower_fused_mem_reg_offset,
            Aarch64Lowerer::try_lower_fused_ldclr,
        ];
        const COMPUTATIONS: [Attempt; 14] = [
            Aarch64Lowerer::try_lower_fused_long_multiply,
            Aarch64Lowerer::try_lower_fused_extract,
            Aarch64Lowerer::try_lower_fused_rev16,
            Aarch64Lowerer::try_lower_fused_rev32,
            Aarch64Lowerer::try_lower_fused_bitfield_insert_zero,
            Aarch64Lowerer::try_lower_fused_bitfield_insert_low,
            Aarch64Lowerer::try_lower_fused_cls,
            Aarch64Lowerer::try_lower_fused_flagm,
            Aarch64Lowerer::try_lower_fused_sysreg_access,
            Aarch64Lowerer::try_lower_fused_cond_compare,
            Aarch64Lowerer::try_lower_fused_select,
            Aarch64Lowerer::try_lower_fused_vector_inverted_logic,
            Aarch64Lowerer::try_lower_fused_inverted_reg_logic,
            Aarch64Lowerer::try_lower_fused_inverted_shifted_logic,
        ];

        if let Some(consumed) = self.try_lower_exact_fusion(ops)? {
            return Ok(Some(consumed));
        }
        let accesses: &[Attempt] = if self.mem_helpers { &[] } else { &ACCESSES };
        for attempt in accesses.iter().chain(&COMPUTATIONS) {
            if let Some(consumed) = attempt(self, ops)? {
                return Ok(Some(consumed));
            }
        }
        Ok(None)
    }

    pub(super) fn lower_block(&mut self, block: &SmirBlock) -> Result<(), LowerError> {
        self.block_offsets.insert(block.id, self.code.position());
        self.block_pc = block.guest_pc;
        let position = positions::Position::Instruction(block.guest_pc);
        positions::note(self.code.position(), position);
        self.begin_linked_block(block.id);
        // Frontier block: emit an exit stub instead of its body. Branches from
        // interior blocks land on the stub; the interpreter resumes at the
        // block's guest PC. (The block's ops are never executed natively — which
        // is why the clobber gate excludes native-exit blocks.)
        if let Some(&resume_pc) = self.native_exits.get(&block.id) {
            return self.emit_native_exit(resume_pc);
        }
        if let Some(&desc) = self.fallback_blocks.get(&block.id) {
            return self.emit_jit_insn_fallback(block.id, desc);
        }
        if self.try_lower_guest_blx_lr_exit(block)? {
            return Ok(());
        }
        let (folded_index, folded_cond) = Self::folded_branch_condition(block);
        if let Some(index) = folded_index {
            self.lower_ops(&block.ops[..index])?;
            self.lower_ops(&block.ops[index + 1..])?;
        } else {
            self.lower_ops(&block.ops)?;
        }
        if self.x86_instruction_retirement {
            // Preserve x9 and NZCV; ADD (without S) does not modify flags.
            let offset = crate::abi::aarch64::Aarch64GuestRegs::X86_RETIRED_COUNT_OFFSET as u32 / 8;
            self.emit_push_scratch(9);
            self.emit_ldst_unsigned(9, super::A64_STATE_REG, 3, 0b01, offset);
            self.emit(0x9100_0529); // add x9,x9,#1
            self.emit_ldst_unsigned(9, super::A64_STATE_REG, 3, 0b00, offset);
            self.emit_pop_scratch(9);
        }
        self.emit_block_retirement(block.id, None)?;
        self.emit_request_check(block.id)?;
        self.lower_terminator(block, folded_cond)
    }
}
