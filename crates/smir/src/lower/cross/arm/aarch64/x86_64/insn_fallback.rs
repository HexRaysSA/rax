//! Per-instruction runtime fallback (`A64FallbackBlock`), budgeted native loops,
//! and exact per-block retirement accounting for `Aarch64X86_64Lowerer`.

use std::collections::HashMap;

use crate::abi::aarch64::{A64FallbackBlock, Aarch64GuestRegs};
use crate::ir::types::{BlockId, OpWidth};
use crate::lower::x86_64::{X86Cond, X86Emitter};
use crate::lower::{LowerError, RelocKind};

use super::{ACC, ADDR, Aarch64X86_64Lowerer, B0, B3, HI, RHS, STATE};

impl Aarch64X86_64Lowerer {
    /// Register single-instruction blocks lowered through
    /// `Aarch64GuestRegs::insn_fallback_fn`.
    pub fn set_fallback_blocks(&mut self, blocks: HashMap<BlockId, A64FallbackBlock>) {
        self.fallback_blocks = blocks;
    }

    /// Enable `loop_budget`-guarded backedges on edges in `native_exit_edges`.
    pub fn set_budgeted_native_exit_edges(&mut self, enable: bool) {
        self.budgeted_native_exit_edges = enable;
    }

    /// Supply per-block guest instruction counts so the lowerer updates
    /// `Aarch64GuestRegs::retired_count` before each block's terminator.
    pub fn set_block_insn_counts(&mut self, counts: HashMap<BlockId, u64>) {
        self.block_insn_counts = counts;
    }

    /// Enable exact retirement-budget exit checks on budgeted backedges.
    pub fn set_retirement_budget_checks(&mut self, enable: bool) {
        self.retirement_budget_checks = enable;
    }

    /// Enable fault-atomic pair memory helpers (`pair_load_fn`/`pair_store_fn`,
    /// and `vec_pair_load_fn`/`vec_pair_store_fn` for V registers). Pairs of V
    /// registers are rejected without this setting.
    pub fn set_atomic_pair_helpers(&mut self, enable: bool) {
        self.atomic_pair_helpers = enable;
    }

    /// Emit an exit that sets `Aarch64GuestRegs::pc = addr`,
    /// `Aarch64GuestRegs::exit_reason = reason`, marks `EXIT_VALID`, and returns.
    pub(super) fn emit_exit_to_guest_addr_with_reason(&mut self, addr: u64, reason: u64) {
        self.emit_mov_imm(ACC, addr as i64, OpWidth::W64);
        self.emit_exit_to_acc_with_reason(reason);
    }

    /// Emit an exit using the guest resume PC already in `ACC` (`RAX`) and
    /// recording `exit_reason = reason`.
    pub(super) fn emit_exit_to_acc_with_reason(&mut self, reason: u64) {
        {
            let mut e = X86Emitter::new(&mut self.code);
            e.emit_mov_mr(STATE, Aarch64GuestRegs::PC_OFFSET, ACC, OpWidth::W64);
            e.emit_mov_ri(B3, reason as i64, OpWidth::W64);
            e.emit_mov_mr(
                STATE,
                Aarch64GuestRegs::EXIT_REASON_OFFSET,
                B3,
                OpWidth::W64,
            );
        }
        self.emit_mark_exit_valid();
        self.emit_epilogue();
    }

    /// Add `count` retired guest instructions to `Aarch64GuestRegs::retired_count`.
    pub(super) fn emit_block_retirement(&mut self, count: u64) {
        if count == 0 {
            return;
        }
        let mut e = X86Emitter::new(&mut self.code);
        e.emit_mov_rm(
            B0,
            STATE,
            Aarch64GuestRegs::RETIRED_COUNT_OFFSET,
            OpWidth::W64,
        );
        if i32::try_from(count).is_ok() {
            e.emit_add_ri(B0, count as i64, OpWidth::W64);
        } else {
            e.emit_mov_ri_imm64(B3, count as i64);
            e.emit_add_rr(B0, B3, OpWidth::W64);
        }
        e.emit_mov_mr(
            STATE,
            Aarch64GuestRegs::RETIRED_COUNT_OFFSET,
            B0,
            OpWidth::W64,
        );
    }

    /// Emit a budgeted branch edge for `(from, target) -> resume_pc`:
    /// - If `retirement_budget_checks` is enabled and `retired_count >= retirement_budget`,
    ///   exit at `resume_pc` with `EXIT_REASON_BUDGET`.
    /// - If `loop_budget <= 1`, exit at `resume_pc` with `EXIT_REASON_BUDGET`.
    /// - Otherwise decrement `loop_budget` and branch internally to `target`.
    pub(super) fn emit_budgeted_branch_edge(
        &mut self,
        target: BlockId,
        resume_pc: u64,
    ) -> Result<(), LowerError> {
        let mut budget_exits = Vec::with_capacity(3);
        {
            let mut e = X86Emitter::new(&mut self.code);
            e.emit_mov_rm(
                B0,
                STATE,
                Aarch64GuestRegs::EXIT_REQUEST_PTR_OFFSET,
                OpWidth::W64,
            );
            e.emit_test_rr(B0, B0, OpWidth::W64);
        }
        let null_kick = self.emit_jcc_placeholder(X86Cond::E);
        {
            let mut e = X86Emitter::new(&mut self.code);
            e.emit_mov_rm(B0, B0, 0, OpWidth::W32);
            e.emit_test_rr(B0, B0, OpWidth::W32);
        }
        budget_exits.push(self.emit_jcc_placeholder(X86Cond::Ne));
        self.patch_rel32_to_current(null_kick)?;

        if self.retirement_budget_checks {
            {
                let mut e = X86Emitter::new(&mut self.code);
                e.emit_mov_rm(
                    B0,
                    STATE,
                    Aarch64GuestRegs::RETIRED_COUNT_OFFSET,
                    OpWidth::W64,
                );
                e.emit_mov_rm(
                    B3,
                    STATE,
                    Aarch64GuestRegs::RETIREMENT_BUDGET_OFFSET,
                    OpWidth::W64,
                );
                e.emit_cmp_rr(B0, B3, OpWidth::W64);
            }
            budget_exits.push(self.emit_jcc_placeholder(X86Cond::Ae));
        }

        {
            let mut e = X86Emitter::new(&mut self.code);
            e.emit_mov_rm(
                B0,
                STATE,
                Aarch64GuestRegs::LOOP_BUDGET_OFFSET,
                OpWidth::W64,
            );
            e.emit_cmp_ri(B0, 1, OpWidth::W64);
        }
        budget_exits.push(self.emit_jcc_placeholder(X86Cond::Be));

        {
            let mut e = X86Emitter::new(&mut self.code);
            e.emit_sub_ri(B0, 1, OpWidth::W64);
            e.emit_mov_mr(
                STATE,
                Aarch64GuestRegs::LOOP_BUDGET_OFFSET,
                B0,
                OpWidth::W64,
            );
        }
        let off = self.code.position();
        {
            let mut e = X86Emitter::new(&mut self.code);
            e.emit_jmp_rel32(0);
        }
        self.pending_jumps
            .push((off + 1, target, RelocKind::PcRel32));

        for patch in budget_exits {
            self.patch_rel32_to_current(patch)?;
        }
        self.emit_exit_to_guest_addr_with_reason(resume_pc, Aarch64GuestRegs::EXIT_REASON_BUDGET);
        Ok(())
    }

    /// Lower one single-instruction fallback block via
    /// `insn_fallback_fn(state: RDI, guest_pc: RSI, next_pc: RDX, alt_pc: RCX, has_alt: R8) -> u64`.
    ///
    /// Return convention (shared with `Aarch64Lowerer`):
    /// - `1` -> branch internally to `fb.next_target`
    /// - `2` -> branch internally to `fb.alt_target.unwrap().1`
    /// - `0` (or null helper) -> bail out to interpreter at `state.pc`
    pub(super) fn emit_jit_insn_fallback(
        &mut self,
        fb: A64FallbackBlock,
    ) -> Result<(), LowerError> {
        self.emit_flush_cached_gprs();
        self.emit_mov_imm(ACC, fb.guest_pc as i64, OpWidth::W64);
        {
            let mut e = X86Emitter::new(&mut self.code);
            e.emit_mov_mr(STATE, Aarch64GuestRegs::PC_OFFSET, ACC, OpWidth::W64);
            e.emit_mov_rm(
                B3,
                STATE,
                Aarch64GuestRegs::INSN_FALLBACK_FN_OFFSET,
                OpWidth::W64,
            );
            e.emit_test_rr(B3, B3, OpWidth::W64);
        }
        let null_fn = self.emit_jcc_placeholder(X86Cond::E);

        let (alt_pc, has_alt) = match fb.alt_target {
            Some((pc, _)) => (pc, 1i64),
            None => (0, 0i64),
        };
        self.emit_mov_imm(ADDR, fb.guest_pc as i64, OpWidth::W64);
        self.emit_mov_imm(HI, fb.next_pc as i64, OpWidth::W64);
        self.emit_mov_imm(RHS, alt_pc as i64, OpWidth::W64);
        self.emit_mov_imm(B0, has_alt, OpWidth::W64);
        self.emit_state_helper_call(B3, false);
        self.emit_reload_cached_gprs();

        {
            let mut e = X86Emitter::new(&mut self.code);
            e.emit_cmp_ri(ACC, 1, OpWidth::W64);
        }
        let next_off = self.code.position();
        {
            let mut e = X86Emitter::new(&mut self.code);
            e.emit_jcc_rel32(X86Cond::E, 0);
        }
        self.pending_jumps
            .push((next_off + 2, fb.next_target, RelocKind::PcRel32));

        if let Some((_, alt_target)) = fb.alt_target {
            {
                let mut e = X86Emitter::new(&mut self.code);
                e.emit_cmp_ri(ACC, 2, OpWidth::W64);
            }
            let alt_off = self.code.position();
            {
                let mut e = X86Emitter::new(&mut self.code);
                e.emit_jcc_rel32(X86Cond::E, 0);
            }
            self.pending_jumps
                .push((alt_off + 2, alt_target, RelocKind::PcRel32));
        }

        // Helper returned 0 (bail / redirect / exception): state.pc already holds
        // the exact architectural resume PC.
        {
            let mut e = X86Emitter::new(&mut self.code);
            e.emit_mov_rm(ACC, STATE, Aarch64GuestRegs::PC_OFFSET, OpWidth::W64);
        }
        self.emit_exit_to_acc_with_reason(Aarch64GuestRegs::EXIT_REASON_FALLBACK_BAIL);

        self.patch_rel32_to_current(null_fn)?;
        self.emit_exit_to_guest_addr_with_reason(
            fb.guest_pc,
            Aarch64GuestRegs::EXIT_REASON_FALLBACK_BAIL,
        );
        Ok(())
    }
}
