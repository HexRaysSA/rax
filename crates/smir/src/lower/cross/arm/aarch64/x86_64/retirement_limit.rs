//! The limit up to which a linked region retires instructions.
//!
//! The entry of a region and each loop edge compare the retirement count, plus the
//! longest pass of the region, with `Aarch64GuestRegs::retirement_limit`. If the
//! limit does not cover a pass, a stub looks for a request of the runtime and raises
//! the limit within the budget. Only if this fails, native code returns to the
//! runtime.
//!
//! The code here runs where RFLAGS is free.

use crate::abi::aarch64::Aarch64GuestRegs;
use crate::ir::ops::X86AluEncoding;
use crate::ir::types::{BlockId, DispSize, OpWidth};
use crate::lower::LowerError;
use crate::lower::regalloc::PhysReg;
use crate::lower::x86_64::X86Cond;

use super::homes::StateWord;
use super::stubs::Stub;
use super::{ACC, Aarch64X86_64Lowerer, RHS, STATE};

/// Opcode of the 8-bit form of ADD.
const ADD_OPCODE: u8 = 0x00;
/// Opcode of the 8-bit form of SUB.
const SUB_OPCODE: u8 = 0x28;
/// Opcode of the 8-bit form of CMP.
const CMP_OPCODE: u8 = 0x38;
/// x86 ALU digit of CMP.
const CMP_DIGIT: u8 = 7;
/// Offsets in the guest state.
const COUNT: i32 = Aarch64GuestRegs::RETIRED_COUNT_OFFSET;
const LIMIT: i32 = Aarch64GuestRegs::RETIREMENT_LIMIT_OFFSET;
const BUDGET: i32 = Aarch64GuestRegs::RETIREMENT_BUDGET_OFFSET;
const EXIT_REQUEST: i32 = Aarch64GuestRegs::EXIT_REQUEST_PTR_OFFSET;

impl Aarch64X86_64Lowerer {
    /// The most instructions between two checks. No region has as many as an
    /// `i32` can hold.
    fn longest_pass(&self) -> i32 {
        let linked = self.linked.as_ref();
        let pass = linked.map_or(0, |linked| linked.region.longest_pass);
        i32::try_from(pass).unwrap_or(i32::MAX)
    }

    /// Return to the runtime from the entry of the region unless its budget covers
    /// a pass. No guest register has been loaded. Uses `ACC` and `RHS`.
    pub(super) fn emit_entry_limit(&mut self) {
        self.asm().emit_mov_rm(ACC, STATE, COUNT, OpWidth::W64);
        let covered = self.emit_pass_comparison(ACC, ACC);
        let exceeded = self.emit_jcc_placeholder(covered.invert());
        self.emit_cold_path(vec![exceeded], |s| {
            s.emit_stub_call(Stub::RaiseLimit);
            let refused = s.emit_jcc_placeholder(X86Cond::B);
            s.stub_uses.push((Stub::Refuse, refused));
            Ok(())
        });
    }

    /// Compare the retirement count and a pass with the limit. The returned
    /// condition holds if the limit covers another pass. Uses `RHS`.
    pub(super) fn emit_limit_comparison(&mut self) -> X86Cond {
        let count = self.emit_retired_count(RHS);
        self.emit_pass_comparison(count, RHS)
    }

    /// The same for the count in `count`. Uses `scratch`.
    fn emit_pass_comparison(&mut self, count: PhysReg, scratch: PhysReg) -> X86Cond {
        let pass = self.longest_pass();
        self.asm().emit_lea(scratch, count, pass);
        self.emit_state_operation(CMP_OPCODE, scratch, LIMIT);
        X86Cond::Le
    }

    /// The part of a loop edge out of line, for a limit that does not cover another
    /// pass: raise the limit and go on at `target`, or where the ordinary code of
    /// the edge continues. If that fails, `leave` returns to the runtime. It can
    /// use `ACC` as the edge has left it.
    pub(super) fn emit_raise_or_leave(
        &mut self,
        target: Option<BlockId>,
        leave: impl FnOnce(&mut Self) -> Result<(), LowerError>,
    ) -> Result<(), LowerError> {
        if let Some(count) = self.homes.word(StateWord::RetiredCount) {
            self.asm().emit_mov_mr(STATE, COUNT, count, OpWidth::W64);
        }
        self.emit_stub_call(Stub::RaiseLimit);
        let raised = self.emit_jcc_placeholder(X86Cond::Ae);
        leave(self)?;
        match target {
            Some(target) => {
                self.pending_jumps.push((raised, target));
                Ok(())
            }
            None => self.patch_rel32_to_current(raised),
        }
    }

    /// Raise the limit for the retirement count in the guest state. Sets CF if the
    /// runtime has a request or the budget does not cover another pass, and clears
    /// it otherwise. Uses `RHS`.
    pub(super) fn emit_raise_stub(&mut self) {
        const CLC: u8 = 0xF8;
        const STC: u8 = 0xF9;
        let pass = self.longest_pass();

        self.asm().emit_push(ACC);
        self.emit_request_comparison(ACC);
        let requested = self.emit_jcc_placeholder(X86Cond::Ne);
        // The budget is less than 2^63 and may be exceeded, so the comparison is a
        // signed one.
        self.asm().emit_mov_rm(ACC, STATE, BUDGET, OpWidth::W64);
        self.emit_state_operation(SUB_OPCODE, ACC, COUNT);
        self.asm().emit_cmp_ri(ACC, pass.into(), OpWidth::W64);
        let exhausted = self.emit_jcc_placeholder(X86Cond::L);

        let slice = Aarch64GuestRegs::RETIREMENT_SLICE as i64;
        self.emit_mov_imm(RHS, slice, OpWidth::W64);
        let mut e = self.asm();
        e.emit_cmp_rr(ACC, RHS, OpWidth::W64);
        e.emit_cmovcc(X86Cond::G, ACC, RHS, OpWidth::W64);
        self.emit_state_operation(ADD_OPCODE, ACC, COUNT);
        let mut e = self.asm();
        e.emit_mov_mr(STATE, LIMIT, ACC, OpWidth::W64);
        e.emit_pop(ACC);
        self.code.emit_u8(CLC);
        self.asm().emit_ret();

        let failure = self.code.position();
        for jump in [requested, exhausted] {
            self.code.patch_i32(jump, (failure - jump - 4) as i32);
        }
        self.asm().emit_pop(ACC);
        self.code.emit_u8(STC);
        self.asm().emit_ret();
    }

    /// `register = register <operation> [state + offset]`
    fn emit_state_operation(&mut self, opcode: u8, register: PhysReg, offset: i32) {
        self.asm().emit_alu_mem_disp(
            opcode,
            register,
            STATE,
            offset,
            DispSize::Auto,
            OpWidth::W64,
            X86AluEncoding::RegRm,
        );
    }

    /// Compare the requests of the runtime with 0.
    fn emit_request_comparison(&mut self, scratch: PhysReg) {
        let mut e = self.asm();
        e.emit_mov_rm(scratch, STATE, EXIT_REQUEST, OpWidth::W64);
        e.emit_alu_mi_disp(CMP_DIGIT, scratch, 0, DispSize::Auto, 0, OpWidth::W32);
    }

    /// Let the next loop edge or region look for a request.
    fn emit_drop_limit(&mut self) {
        self.asm()
            .emit_mov_mi_disp(STATE, LIMIT, DispSize::Auto, 0, OpWidth::W64);
    }

    /// Let the next loop edge or region look for a request if `block` is one of
    /// `A64LinkedRegion::request_checks`. Keeps RFLAGS.
    pub(super) fn emit_request_check(&mut self, block: BlockId) {
        let linked = self.linked.as_ref();
        if linked.is_some_and(|linked| linked.region.request_checks.contains(&block)) {
            self.emit_drop_limit();
        }
    }

    /// The same if somebody made a request before a callback returned. Uses `R11`,
    /// which no callback keeps.
    pub(super) fn emit_request_after_callback(&mut self) {
        if self.linked.is_none() {
            return;
        }
        self.emit_request_comparison(PhysReg::R11);
        let none = self.emit_jcc_placeholder(X86Cond::E);
        self.emit_drop_limit();
        let end = self.code.position();
        self.code.patch_i32(none, (end - none - 4) as i32);
    }
}
