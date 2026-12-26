//! Per-instruction runtime fallback (`A64FallbackBlock`), budgeted native loops,
//! and exact per-block instruction retirement tracking for `Aarch64Lowerer`.

use std::collections::HashMap;

use crate::abi::aarch64::Aarch64GuestRegs;
use crate::ir::types::{BlockId, OpWidth};
use crate::lower::LowerError;

use super::{A64_STATE_REG, Aarch64Lowerer};

pub use crate::abi::aarch64::A64FallbackBlock;

impl Aarch64Lowerer {
    /// Register single-instruction blocks lowered through
    /// `Aarch64GuestRegs::insn_fallback_fn`. A region with fallback blocks
    /// requires the FP/SIMD entry trampoline even with memory helpers off.
    pub fn set_fallback_blocks(&mut self, blocks: HashMap<BlockId, A64FallbackBlock>) {
        self.fallback_blocks = blocks;
    }

    /// Enable `Aarch64GuestRegs::loop_budget`-guarded native loops on edges in
    /// `native_exit_edges`: while `loop_budget > 1`, decrement in place and
    /// branch to the internal target; when `loop_budget <= 1`, exit cleanly.
    pub fn set_budgeted_native_exit_edges(&mut self, enable: bool) {
        self.budgeted_native_exit_edges = enable;
    }

    /// Supply per-block guest instruction counts so the lowerer updates
    /// `Aarch64GuestRegs::retired_count` (and enforces `retirement_budget` when
    /// `enforce_budget` is true) at every non-exit block boundary.
    pub fn set_block_insn_counts(&mut self, counts: HashMap<BlockId, u64>, enforce_budget: bool) {
        self.block_insn_counts = counts;
        self.enforce_retirement_budget = enforce_budget;
    }

    /// Allow AArch64 direct/indirect `Call` and `IndirectBranch` terminators to
    /// lower as native dispatcher exits (recording target PC and `EXIT_REASON_*`)
    /// for fast region chaining.
    pub fn set_aarch64_control_exits(&mut self, enable: bool) {
        self.aarch64_control_exits = enable;
    }

    /// Emit flag-neutral `retired_count += count` (and optional budget check
    /// exiting to `exit_pc` when `retirement_budget` reaches 0) at a block end.
    pub(super) fn emit_block_retirement(
        &mut self,
        block_id: BlockId,
        next_pc_on_budget: Option<u64>,
    ) -> Result<(), LowerError> {
        let Some(&count) = self.block_insn_counts.get(&block_id) else {
            return Ok(());
        };
        if count == 0 || self.emit_linked_retirement(count)? {
            return Ok(());
        }
        const S0: u8 = 9;
        const S1: u8 = 10;
        self.emit_push_scratch(S0);
        self.emit_ldst_unsigned(
            S0,
            A64_STATE_REG,
            3,
            0b01,
            Aarch64GuestRegs::RETIRED_COUNT_OFFSET as u32 / 8,
        );
        if count <= 0xfff {
            self.emit_addsub_imm(S0, S0, count as i64, false, false, OpWidth::W64)?;
        } else {
            self.emit_push_scratch(S1);
            self.emit_mov_imm(S1, count as i64, OpWidth::W64)?;
            self.emit_addsub_reg(S0, S0, S1, false, false, OpWidth::W64)?;
            self.emit_pop_scratch(S1);
        }
        self.emit_ldst_unsigned(
            S0,
            A64_STATE_REG,
            3,
            0b00,
            Aarch64GuestRegs::RETIRED_COUNT_OFFSET as u32 / 8,
        );
        if self.enforce_retirement_budget {
            self.emit_ldst_unsigned(
                S0,
                A64_STATE_REG,
                3,
                0b01,
                Aarch64GuestRegs::RETIREMENT_BUDGET_OFFSET as u32 / 8,
            );
            if count <= 0xfff {
                self.emit_addsub_imm(S0, S0, count as i64, true, false, OpWidth::W64)?;
            } else {
                self.emit_push_scratch(S1);
                self.emit_mov_imm(S1, count as i64, OpWidth::W64)?;
                self.emit_addsub_reg(S0, S0, S1, true, false, OpWidth::W64)?;
                self.emit_pop_scratch(S1);
            }
            self.emit_ldst_unsigned(
                S0,
                A64_STATE_REG,
                3,
                0b00,
                Aarch64GuestRegs::RETIREMENT_BUDGET_OFFSET as u32 / 8,
            );
            if let Some(resume_pc) = next_pc_on_budget {
                // If budget reached 0 or underflowed (cbnz if > 0? Wait: budget
                // is clamped to >= block_insns at entry or checked at entry;
                // exact budget check is `cbnz S0, .keep_going` for budget >= 1).
                let keep_going = self.code.position();
                self.emit(0xb500_0000 | u32::from(S0)); // cbnz x9, keep_going
                self.emit_pop_scratch(S0);
                self.emit_native_exit_with_reason(resume_pc, Aarch64GuestRegs::EXIT_REASON_BUDGET)?;
                self.patch_compare_branch_to_current(keep_going, S0, true)?;
            }
        }
        self.emit_pop_scratch(S0);
        Ok(())
    }

    /// Emit a budgeted backward-edge branch: decrement `loop_budget`; if the
    /// remaining budget was `> 1`, store the decremented value and branch to
    /// `target`; otherwise exit cleanly at `exit_pc` with `EXIT_REASON_BUDGET`.
    /// 100% flag-neutral (preserves `NZCV`).
    pub(super) fn emit_budgeted_branch_edge(
        &mut self,
        target: BlockId,
        exit_pc: u64,
    ) -> Result<(), LowerError> {
        const S: u8 = 9;
        if self.emit_linked_loop_edge(target, exit_pc)? {
            return Ok(());
        }
        self.emit_push_scratch(S);
        // Flag-neutral asynchronous safepoint: exit immediately if `*exit_request_ptr != 0`.
        self.emit_ldst_unsigned(
            S,
            A64_STATE_REG,
            3,
            0b01,
            Aarch64GuestRegs::EXIT_REQUEST_PTR_OFFSET as u32 / 8,
        );
        let null_kick = self.code.position();
        self.emit(0xb400_0000 | u32::from(S)); // cbz x9, skip_kick
        self.emit_ldst_unsigned(S, S, 2, 0b01, 0); // ldr w9, [x9] (zero-extends to x9)
        let kicked_exit = self.code.position();
        self.emit(0xb500_0000 | u32::from(S)); // cbnz x9, exit
        self.patch_compare_branch_to_current(null_kick, S, false)?;

        self.emit_ldst_unsigned(
            S,
            A64_STATE_REG,
            3,
            0b01,
            Aarch64GuestRegs::LOOP_BUDGET_OFFSET as u32 / 8,
        );
        // If loop_budget == 0 -> exit immediately.
        let zero_exit = self.code.position();
        self.emit(0xb400_0000 | u32::from(S)); // cbz x9, exit
        // s = s - 1 (no flags); if s == 0 (was 1) -> exit.
        self.emit_addsub_imm(S, S, 1, true, false, OpWidth::W64)?;
        let exhausted_exit = self.code.position();
        self.emit(0xb400_0000 | u32::from(S)); // cbz x9, exit
        // Store decremented budget and jump to internal loop target!
        self.emit_ldst_unsigned(
            S,
            A64_STATE_REG,
            3,
            0b00,
            Aarch64GuestRegs::LOOP_BUDGET_OFFSET as u32 / 8,
        );
        self.emit_pop_scratch(S);
        self.emit_branch_placeholder(target);

        self.patch_compare_branch_to_current(kicked_exit, S, true)?;
        self.patch_compare_branch_to_current(zero_exit, S, false)?;
        self.patch_compare_branch_to_current(exhausted_exit, S, false)?;
        self.emit_pop_scratch(S);
        self.emit_native_exit_with_reason(exit_pc, Aarch64GuestRegs::EXIT_REASON_BUDGET)
    }

    /// Emit one state-synced, fault-precise single-instruction fallback callout
    /// through `Aarch64GuestRegs::insn_fallback_fn`.
    pub(super) fn emit_jit_insn_fallback(
        &mut self,
        source: BlockId,
        desc: A64FallbackBlock,
    ) -> Result<(), LowerError> {
        let (alt_pc, has_alt) = match desc.alt_target {
            Some((pc, _)) => (pc, 1i64),
            None => (0u64, 0i64),
        };

        self.emit_mem_helper_spill()?;
        self.emit_push_scratch(30); // save trampoline LR around blr
        self.emit_mov_reg(0, A64_STATE_REG, OpWidth::W64)?; // x0 = state
        self.emit_mov_imm(1, desc.guest_pc as i64, OpWidth::W64)?; // x1 = guest_pc
        self.emit_mov_imm(2, desc.next_pc as i64, OpWidth::W64)?; // x2 = next_pc
        self.emit_mov_imm(3, alt_pc as i64, OpWidth::W64)?; // x3 = alt_pc
        self.emit_mov_imm(4, has_alt, OpWidth::W64)?; // x4 = has_alt
        self.emit_ldst_unsigned(
            9,
            A64_STATE_REG,
            3,
            0b01,
            Aarch64GuestRegs::INSN_FALLBACK_FN_OFFSET as u32 / 8,
        );
        let null_fn = self.code.position();
        self.emit(0xb400_0000 | 9); // cbz x9, null_bail
        self.emit_blr_reg(9); // -> x0 = 0 (bail), 1 (next), 2 (alt)
        self.emit_pop_scratch(30);

        let bail_cbz = self.code.position();
        self.emit(0xb400_0000); // cbz x0, bail

        // If `alt_target` is present, check `x0 == 2` via `sub x9, x0, #2; cbz x9, alt`.
        let alt_cbz = if desc.alt_target.is_some() {
            self.emit_addsub_imm(9, 0, 2, true, false, OpWidth::W64)?;
            let pos = self.code.position();
            self.emit(0xb400_0000 | 9); // cbz x9, alt
            Some(pos)
        } else {
            None
        };

        // Primary path (rc == 1): reload updated guest state and branch to next_target.
        self.emit_mem_helper_reload()?;
        self.lower_branch_edge(source, desc.next_target)?;

        // Secondary path (rc == 2): reload updated guest state and branch to alt_target.
        if let (Some(alt_pos), Some((_, alt_block))) = (alt_cbz, desc.alt_target) {
            self.patch_compare_branch_to_current(alt_pos, 9, false)?;
            self.emit_mem_helper_reload()?;
            self.lower_branch_edge(source, alt_block)?;
        }

        // Null callback pointer bailout (must pop LR and set exit_pc = guest_pc).
        self.patch_compare_branch_to_current(null_fn, 9, false)?;
        self.emit_pop_scratch(30);
        self.emit_mem_helper_reload()?;
        self.emit_native_exit_with_reason(
            desc.guest_pc,
            Aarch64GuestRegs::EXIT_REASON_FALLBACK_BAIL,
        )?;

        // Helper-initiated bailout (rc == 0): helper already published state.pc
        // and state.exit_reason; reload live registers, tear down frame, and ret.
        self.patch_compare_branch_to_current(bail_cbz, 0, false)?;
        self.emit_mem_helper_reload()?;
        self.emit_leave_after_callback()
    }
}
