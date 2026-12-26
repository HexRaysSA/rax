//! Blocks of one instruction that the runtime executes.

use crate::abi::aarch64::{A64FallbackBlock, Aarch64GuestRegs};
use crate::ir::types::{BlockId, OpWidth};
use crate::lower::LowerError;
use crate::lower::x86_64::X86Cond;

use super::{ACC, ADDR, Aarch64X86_64Lowerer, B0, HI, RHS, STATE};

/// `insn_fallback_fn` continues at the next instruction.
const CONTINUE: i64 = 1;
/// `insn_fallback_fn` takes the branch to the alternative target.
const TAKE_BRANCH: i64 = 2;

impl Aarch64X86_64Lowerer {
    /// Call `insn_fallback_fn(STATE, guest_pc, next_pc, alt_pc, has_alt)`, which
    /// executes one instruction on the guest state. Any result other than
    /// [`CONTINUE`] and [`TAKE_BRANCH`] leaves at the PC in the guest state.
    pub(super) fn lower_fallback(
        &mut self,
        fallback: A64FallbackBlock,
        next: Option<BlockId>,
    ) -> Result<(), LowerError> {
        {
            let mut e = self.asm();
            e.emit_mov_rm(
                ACC,
                STATE,
                Aarch64GuestRegs::INSN_FALLBACK_FN_OFFSET,
                OpWidth::W64,
            );
            e.emit_test_rr(ACC, ACC, OpWidth::W64);
        }
        let absent = self.emit_jcc_placeholder(X86Cond::E);
        self.emit_publish_guest_state();
        self.emit_mov_imm(ADDR, fallback.guest_pc as i64, OpWidth::W64);
        self.asm()
            .emit_mov_mr(STATE, Aarch64GuestRegs::PC_OFFSET, ADDR, OpWidth::W64);
        let (alt_pc, has_alt) = fallback.alt_target.map_or((0, 0), |(pc, _)| (pc, 1));
        self.emit_mov_imm(HI, fallback.next_pc as i64, OpWidth::W64);
        self.emit_mov_imm(RHS, alt_pc as i64, OpWidth::W64);
        self.emit_mov_imm(B0, has_alt, OpWidth::W64);
        self.asm().emit_mov_rm(
            ACC,
            STATE,
            Aarch64GuestRegs::INSN_FALLBACK_FN_OFFSET,
            OpWidth::W64,
        );
        self.emit_state_helper_call(ACC, false);
        self.emit_reload_guest_state();
        self.asm().emit_cmp_ri(ACC, CONTINUE, OpWidth::W64);
        let elsewhere = self.emit_jcc_placeholder(X86Cond::Ne);
        if next != Some(fallback.next_target) {
            let jump = self.emit_jmp_placeholder();
            self.pending_jumps.push((jump, fallback.next_target));
        }
        self.emit_cold_path(vec![elsewhere], move |s| {
            if let Some((_, target)) = fallback.alt_target {
                s.asm().emit_cmp_ri(ACC, TAKE_BRANCH, OpWidth::W64);
                let jump = s.emit_jcc_placeholder(X86Cond::E);
                s.pending_jumps.push((jump, target));
            }
            s.asm()
                .emit_mov_rm(ACC, STATE, Aarch64GuestRegs::PC_OFFSET, OpWidth::W64);
            s.emit_exit_to_acc_with_reason(Aarch64GuestRegs::EXIT_REASON_FALLBACK_BAIL, 0);
            Ok(())
        });
        self.emit_cold_path(vec![absent], move |s| {
            s.emit_exit_to_guest_addr_with_reason(
                fallback.guest_pc,
                Aarch64GuestRegs::EXIT_REASON_FALLBACK_BAIL,
            );
            Ok(())
        });
        Ok(())
    }
}
