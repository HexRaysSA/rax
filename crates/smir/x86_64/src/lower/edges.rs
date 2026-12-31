//! Edges between the blocks of a region.
//!
//! An edge adds the instructions to the retirement count that its target does not
//! expect to be pending (see `pending_count.rs`). A guarded backward edge also
//! compares the count with `GuestRegs::loop_limit`, which is at most one slice
//! ahead. An edge that reaches the limit looks for a request of the runtime and
//! moves it on, up to `GuestRegs::loop_end`, or leaves the region.
//!
//! A region in which every block can leave its count to an exit keeps the distance
//! between the limit and the count in a slot of its frame, the allowance. There,
//! one subtraction counts and compares. It changes the flags of the host, so it
//! needs an instruction that sets those of the guest again. Behind any other
//! instruction, the edge has a longer form without a change of the flags.

use super::jit::{FlagSetter, SharedCode};
use super::*;
use rax_smir::abi::x86_64::X86_LOOP_SLICE;

/// Opcode of the 8-bit form of SUB with a register as the destination.
const SUB: u8 = 0x28;
/// Numbers of ADD, SUB and CMP with an immediate.
const ADD_DIGIT: u8 = 0;
const SUB_DIGIT: u8 = 5;
const CMP_DIGIT: u8 = 7;

const RAX: PhysReg = PhysReg::Rax;
const RCX: PhysReg = PhysReg::Rcx;
const RBP: PhysReg = PhysReg::Rbp;
const W64: OpWidth = OpWidth::W64;

/// Offsets in the state.
const COUNT: i32 = crate::X86_GUEST_RETIRED_COUNT_OFFSET;
const LIMIT: i32 = crate::X86_GUEST_LOOP_LIMIT_OFFSET;
const END: i32 = crate::X86_GUEST_LOOP_END_OFFSET;
const EXIT_REQUEST: i32 = crate::X86_GUEST_EXIT_REQUEST_PTR_OFFSET;

/// A comparison of the count with the limit.
pub(super) struct LimitCheck {
    /// The `rel32` field of the jump for a count that reaches the limit.
    pub(super) refused: usize,
    /// Where the code for another pass starts. It sets the flags again.
    permitted: usize,
}

/// Registers for the count in the state.
struct StateRegisters {
    state: PhysReg,
    /// A register without a value, which can be the one of the state pointer.
    other: PhysReg,
    /// The guest RAX is on the stack.
    saves_rax: bool,
}

impl X86_64Lowerer {
    /// Continue at `target`, with the instruction of `source` counted.
    pub(crate) fn emit_branch_edge(
        &mut self,
        source: BlockId,
        target: BlockId,
    ) -> Result<(), LowerError> {
        self.emit_counted_edge(source, target, 0)
    }

    /// Add `count` instructions and continue at `target`.
    pub(super) fn emit_counted_edge(
        &mut self,
        source: BlockId,
        target: BlockId,
        count: i32,
    ) -> Result<(), LowerError> {
        if let Some(&resume_pc) = self.native_exit_edges.get(&(source, target)) {
            return self.emit_guarded_edge(source, target, resume_pc, count);
        }
        self.emit_x86_retirement_count(count);
        self.emit_phi_edge_copies(source, target)?;
        self.emit_jump_to_block(target);
        Ok(())
    }

    /// `jmp target`
    pub(super) fn emit_jump_to_block(&mut self, target: BlockId) {
        let jump = self.code.position();
        X86Emitter::new(&mut self.code).emit_jmp_rel32(0);
        self.pending_jumps
            .push((jump + 1, target, RelocKind::PcRel32));
    }

    /// Continue at `target` under the condition, and add `count` instructions on
    /// the way.
    pub(super) fn emit_cond_branch_edge(
        &mut self,
        source: BlockId,
        cond: X86Cond,
        target: BlockId,
        count: i32,
    ) -> Result<(), LowerError> {
        if self.native_exit_edges.contains_key(&(source, target)) {
            let skip_edge = self.emit_jcc_placeholder(cond.invert());
            self.emit_counted_edge(source, target, count)?;
            return self.patch_rel32_to_current(skip_edge);
        }
        if count != 0 && self.x86_instruction_retirement {
            let patch = self.emit_jcc_placeholder(cond);
            self.retirement_edge_stubs
                .push((patch, source, target, count));
            return Ok(());
        }
        if self.target_has_phis(target) {
            // Split the critical edge inline so phi copies run only when taken.
            let skip_edge = self.emit_jcc_placeholder(cond.invert());
            self.emit_phi_edge_copies(source, target)?;
            self.emit_jump_to_block(target);
            return self.patch_rel32_to_current(skip_edge);
        }
        let jump = self.emit_jcc_placeholder(cond);
        self.pending_jumps.push((jump, target, RelocKind::PcRel32));
        Ok(())
    }

    /// [`Self::emit_counted_edge`] for the edge that is physically last in the
    /// block. Interior stubs (switch, fallback, conditional spills) must still
    /// jump over their sibling paths.
    pub(super) fn emit_final_branch_edge(
        &mut self,
        source: BlockId,
        target: BlockId,
        count: i32,
    ) -> Result<(), LowerError> {
        if self.next_layout_block == Some(target)
            && !self.native_exit_edges.contains_key(&(source, target))
            && self.pending_dst_spills.is_empty()
        {
            self.emit_x86_retirement_count(count);
            self.emit_phi_edge_copies(source, target)
        } else {
            self.emit_counted_edge(source, target, count)
        }
    }

    /// Whether the guarded edges look at the limit. Without a count, nothing ends
    /// a loop, so its first edge leaves the region.
    pub(super) fn has_loop_limits(&self) -> bool {
        self.budgeted_native_exit_edges
            && self.x86_instruction_retirement
            && !self.native_exit_edges.is_empty()
    }

    /// Lower an edge of `native_exit_edges`, which can leave at `resume_pc`.
    fn emit_guarded_edge(
        &mut self,
        source: BlockId,
        target: BlockId,
        resume_pc: u64,
        count: i32,
    ) -> Result<(), LowerError> {
        let pending = self.pending_count(target);
        self.unpublished_retirement = pending;
        if !self.has_loop_limits() {
            self.emit_x86_retirement_count(count);
            self.emit_native_exit(resume_pc);
            return Ok(());
        }
        let setter = self.flag_setters.behind(source);
        let setter = setter.filter(|setter| self.can_repeat_with_carry(setter));
        if let Some(setter) = &setter
            && !self.target_has_phis(target)
            && self.emit_jump_without_flags(target, count, pending, setter)
        {
            self.emit_raised_limit(pending, Some(setter), resume_pc)?;
            self.emit_jump_to_block(target);
            return Ok(());
        }
        let check = self.emit_limit_check(count, pending, setter.as_ref())?;
        self.emit_phi_edge_copies(source, target)?;
        self.emit_jump_to_block(target);
        self.emit_refused_check(check, pending, setter.as_ref(), resume_pc)
    }

    /// Add `count` instructions, and jump to `target` if another pass can start.
    /// The flags have no value then, nor in the code behind this. Returns `false`
    /// without any code if `target` needs them.
    pub(super) fn emit_jump_without_flags(
        &mut self,
        target: BlockId,
        count: i32,
        pending: i32,
        setter: &FlagSetter,
    ) -> bool {
        if !self.blocks_without_flags.contains(&target) {
            return false;
        }
        let permitted = self.emit_limit_comparison(count, pending, setter.keeps_carry());
        let next = self.emit_jcc_placeholder(permitted);
        self.pending_jumps.push((next, target, RelocKind::PcRel32));
        true
    }

    /// Add `count` instructions, and compare the count and the `pending` ones with
    /// the limit. The code behind this executes if another pass can start, with
    /// the registers and flags of the guest. `setter` is an instruction that
    /// [`Self::can_repeat_with_carry`] permits.
    pub(super) fn emit_limit_check(
        &mut self,
        count: i32,
        pending: i32,
        setter: Option<&FlagSetter>,
    ) -> Result<LimitCheck, LowerError> {
        let Some(setter) = setter else {
            let refused = self.emit_flagless_limit_check(count, pending)?;
            return Ok(LimitCheck {
                refused,
                permitted: self.code.position(),
            });
        };
        let permitted = self.emit_limit_comparison(count, pending, setter.keeps_carry());
        let check = LimitCheck {
            refused: self.emit_jcc_placeholder(permitted.invert()),
            permitted: self.code.position(),
        };
        self.emit_flags_again(setter);
        Ok(check)
    }

    /// The code of a check for a count that reaches the limit: raise the limit and
    /// go on, or leave the region at `resume_pc`.
    pub(super) fn emit_refused_check(
        &mut self,
        check: LimitCheck,
        pending: i32,
        setter: Option<&FlagSetter>,
        resume_pc: u64,
    ) -> Result<(), LowerError> {
        self.patch_rel32_to_current(check.refused)?;
        self.emit_raised_limit(pending, setter, resume_pc)?;
        let distance = self.code.position() + 5 - check.permitted;
        X86Emitter::new(&mut self.code).emit_jmp_rel32(-(distance as i32));
        Ok(())
    }

    /// Raise the limit, or leave the region at `resume_pc`. The code behind this
    /// executes if another pass can start. `setter` has to set the flags again
    /// there. `unpublished_retirement` has the pending instructions.
    pub(super) fn emit_raised_limit(
        &mut self,
        pending: i32,
        setter: Option<&FlagSetter>,
        resume_pc: u64,
    ) -> Result<(), LowerError> {
        debug_assert_eq!(self.unpublished_retirement, pending);
        let keeps_flags = setter.is_none_or(FlagSetter::keeps_carry);
        X86Emitter::new(&mut self.code).emit_push(RCX);
        self.emit_shared_call(SharedCode::RaiseLoopLimit {
            pending,
            keeps_flags,
        });
        self.code.emit_bytes(&[0xE3, 0]); // jrcxz .raised
        let raised = self.code.position() - 1;
        X86Emitter::new(&mut self.code).emit_pop(RCX);
        if let Some(setter) = setter {
            self.emit_flags_again(setter);
        }
        self.emit_native_exit(resume_pc);
        self.patch_rel8_to_current(raised)?;
        X86Emitter::new(&mut self.code).emit_pop(RCX);
        Ok(())
    }

    /// Add `count` instructions, and compare the count and the `pending` ones with
    /// the limit. The returned condition holds if another pass can start. Only
    /// flags change, without CF if the code `keeps_carry`.
    fn emit_limit_comparison(&mut self, count: i32, pending: i32, keeps_carry: bool) -> X86Cond {
        let near = DispSize::Auto;
        if let Some(allowance) = self.allowance.filter(|_| !keeps_carry) {
            let mut e = X86Emitter::new(&mut self.code);
            if count != 0 {
                e.emit_alu_mi_disp(SUB_DIGIT, RBP, allowance, near, count.into(), W64);
            }
            if count == 0 || pending != 0 {
                e.emit_alu_mi_disp(CMP_DIGIT, RBP, allowance, near, pending.into(), W64);
            }
            return X86Cond::G;
        }

        let lent = self.lent_registers().first().copied();
        let value = lent.unwrap_or(RCX);
        if lent.is_none() {
            X86Emitter::new(&mut self.code).emit_push(value);
        }
        let condition = if keeps_carry {
            self.emit_permitted_instructions(value, count, pending, 1);
            X86Emitter::new(&mut self.code).emit_dec(value, W64);
            X86Cond::G
        } else {
            let registers = self.begin_state_registers();
            let state = registers.state;
            let mut e = X86Emitter::new(&mut self.code);
            e.emit_mov_rm(value, state, COUNT, W64);
            if count != 0 {
                e.emit_add_ri(value, count.into(), W64);
                e.emit_mov_mr(state, COUNT, value, W64);
            }
            if pending != 0 {
                e.emit_add_ri(value, pending.into(), W64);
            }
            // The count can wrap, so the difference decides.
            let encoding = X86AluEncoding::RegRm;
            e.emit_alu_mem_disp(SUB, value, state, LIMIT, near, W64, encoding);
            self.end_state_registers(&registers);
            X86Cond::S
        };
        if lent.is_none() {
            X86Emitter::new(&mut self.code).emit_pop(value);
        }
        condition
    }

    /// Add `count` instructions and jump if the count and the `pending` ones reach
    /// the limit. No register and no flag changes. Returns the `rel32` field of
    /// the jump.
    fn emit_flagless_limit_check(&mut self, count: i32, pending: i32) -> Result<usize, LowerError> {
        self.emit_free_rcx();
        self.emit_permitted_instructions(RCX, count, pending, -1);
        // The highest byte is zero if the value is not negative.
        X86Emitter::new(&mut self.code).emit_bswap(RCX, W64);
        self.code.emit_bytes(&[0x0F, 0xB6, 0xC9]); // movzx ecx, cl
        self.code.emit_bytes(&[0xE3, 0]); // jrcxz .permitted
        let permitted = self.code.position() - 1;
        self.emit_return_rcx();
        let refused = self.code.position() + 1;
        X86Emitter::new(&mut self.code).emit_jmp_rel32(0);
        self.patch_rel8_to_current(permitted)?;
        self.emit_return_rcx();
        Ok(refused)
    }

    /// Add `count` instructions, and set `value` to the instructions from the
    /// count and the `pending` ones to the limit, plus `bias`. It is RCX or the
    /// first register that the region has lent. No flag changes.
    fn emit_permitted_instructions(&mut self, value: PhysReg, count: i32, pending: i32, bias: i32) {
        if let Some(allowance) = self.allowance {
            let mut e = X86Emitter::new(&mut self.code);
            e.emit_mov_rm(value, RBP, allowance, W64);
            if count != 0 {
                e.emit_lea(value, value, -count);
                e.emit_mov_mr(RBP, allowance, value, W64);
            }
            e.emit_lea(value, value, bias - pending);
            return;
        }
        let registers = self.begin_state_registers();
        let StateRegisters { state, other, .. } = registers;
        let mut e = X86Emitter::new(&mut self.code);
        e.emit_mov_rm(value, state, COUNT, W64);
        if count != 0 {
            e.emit_lea(value, value, count);
            e.emit_mov_mr(state, COUNT, value, W64);
        }
        // limit - count = limit + !count + 1
        e.emit_not(value, W64);
        e.emit_mov_rm(other, state, LIMIT, W64);
        e.emit_lea_sib(value, Some(other), value, 1, bias - pending + 1);
        self.end_state_registers(&registers);
    }

    /// Registers besides RCX and the first one that the region has lent. No flag
    /// changes.
    fn begin_state_registers(&mut self) -> StateRegisters {
        let (state, other) = match self.lent_registers() {
            &[_, other, _, state] => (state, other),
            &[_, other, ..] => (other, other),
            _ => (RAX, RAX),
        };
        let saves_rax = other == RAX;
        let mut e = X86Emitter::new(&mut self.code);
        if saves_rax {
            e.emit_push(RAX);
        }
        if state == other {
            e.emit_mov_rm(state, RBP, X86_STATE_PTR_AT_RBP, W64);
        }
        StateRegisters {
            state,
            other,
            saves_rax,
        }
    }

    fn end_state_registers(&mut self, registers: &StateRegisters) {
        if registers.saves_rax {
            X86Emitter::new(&mut self.code).emit_pop(RAX);
        }
    }

    /// Make RCX free. No flag changes.
    pub(super) fn emit_free_rcx(&mut self) {
        match self.lent_registers().first() {
            Some(&register) => X86Emitter::new(&mut self.code).emit_mov_rr(register, RCX, W64),
            None => X86Emitter::new(&mut self.code).emit_push(RCX),
        }
    }

    /// Return RCX to the guest. No flag changes.
    pub(super) fn emit_return_rcx(&mut self) {
        match self.lent_registers().first() {
            Some(&register) => X86Emitter::new(&mut self.code).emit_mov_rr(RCX, register, W64),
            None => X86Emitter::new(&mut self.code).emit_pop(RCX),
        }
    }

    /// Point the `rel8` at `field` to the current position.
    pub(super) fn patch_rel8_to_current(&mut self, field: usize) -> Result<(), LowerError> {
        let target = self.code.position();
        let displacement =
            i8::try_from(target - (field + 1)).map_err(|_| LowerError::RelocationOutOfRange {
                offset: field,
                target,
            })?;
        self.code.patch_u8(field, displacement as u8);
        Ok(())
    }

    /// Point the `rel32` at `field` to the current position, close behind it.
    fn patch_jump_forward(&mut self, field: usize) {
        let distance = self.code.position() - (field + 4);
        self.code.patch_i32(field, distance as i32);
    }

    /// Body of [`SharedCode::RaiseLoopLimit`]. RCX is zero behind it if another
    /// pass can start, and not if the runtime has a request or if the count and
    /// the `pending` instructions reach the end of the loops. No other register
    /// changes.
    pub(super) fn emit_raise_loop_limit(&mut self, pending: i32, keeps_flags: bool) {
        const RDX: PhysReg = PhysReg::Rdx;
        let near = DispSize::Auto;
        let most = X86_LOOP_SLICE as i64 + i64::from(pending);
        let allowance = self.allowance;

        if keeps_flags {
            self.code.emit_u8(0x9C); // pushfq
        }
        let mut e = X86Emitter::new(&mut self.code);
        e.emit_push(RAX);
        e.emit_push(RDX);
        e.emit_mov_rm(RCX, RBP, X86_STATE_PTR_AT_RBP, W64);
        e.emit_mov_rm(RAX, RCX, EXIT_REQUEST, W64);
        e.emit_test_rr(RAX, RAX, W64);
        let no_word = self.emit_jcc_placeholder(X86Cond::E);
        X86Emitter::new(&mut self.code).emit_alu_mi_disp(CMP_DIGIT, RAX, 0, near, 0, OpWidth::W32);
        let requested = self.emit_jcc_placeholder(X86Cond::Ne);
        self.patch_jump_forward(no_word);

        // RAX = count, RDX = instructions from there to the end
        let mut e = X86Emitter::new(&mut self.code);
        match allowance {
            Some(allowance) => {
                e.emit_mov_rm(RAX, RCX, LIMIT, W64);
                e.emit_alu_mem_disp(SUB, RAX, RBP, allowance, near, W64, X86AluEncoding::RegRm);
            }
            None => e.emit_mov_rm(RAX, RCX, COUNT, W64),
        }
        e.emit_mov_rm(RDX, RCX, END, W64);
        e.emit_sub_rr(RDX, RAX, W64);
        e.emit_cmp_ri(RDX, pending.into(), W64);
        let exhausted = self.emit_jcc_placeholder(X86Cond::Le);
        X86Emitter::new(&mut self.code).emit_cmp_ri(RDX, most, W64);
        let is_last = self.emit_jcc_placeholder(X86Cond::Le);
        X86Emitter::new(&mut self.code).emit_mov_ri(RDX, most, OpWidth::W32);
        self.patch_jump_forward(is_last);
        let mut e = X86Emitter::new(&mut self.code);
        if let Some(allowance) = allowance {
            e.emit_mov_mr(RBP, allowance, RDX, W64);
        }
        e.emit_add_rr(RAX, RDX, W64);
        e.emit_mov_mr(RCX, LIMIT, RAX, W64);
        e.emit_mov_ri(RCX, 0, OpWidth::W32);
        self.patch_jump_forward(requested);
        self.patch_jump_forward(exhausted);
        let mut e = X86Emitter::new(&mut self.code);
        e.emit_pop(RDX);
        e.emit_pop(RAX);
        if keeps_flags {
            self.code.emit_u8(0x9D); // popfq
        }
    }

    /// Body of [`SharedCode::LookForRequest`]: let the next guarded edge leave the
    /// region if the runtime has a request. Changes R10, R11 and the flags, which
    /// have no value behind a helper.
    pub(super) fn emit_look_for_request(&mut self) {
        const VALUE: PhysReg = PhysReg::R10;
        const STATE: PhysReg = PhysReg::R11;
        let near = DispSize::Auto;
        let mut e = X86Emitter::new(&mut self.code);
        e.emit_mov_rm(STATE, RBP, X86_STATE_PTR_AT_RBP, W64);
        e.emit_mov_rm(VALUE, STATE, EXIT_REQUEST, W64);
        e.emit_test_rr(VALUE, VALUE, W64);
        let no_word = self.emit_jcc_placeholder(X86Cond::E);
        let mut e = X86Emitter::new(&mut self.code);
        e.emit_alu_mi_disp(CMP_DIGIT, VALUE, 0, near, 0, OpWidth::W32);
        let quiet = self.emit_jcc_placeholder(X86Cond::E);
        // limit = count
        let mut e = X86Emitter::new(&mut self.code);
        match self.allowance {
            Some(allowance) => {
                e.emit_mov_rm(VALUE, RBP, allowance, W64);
                let encoding = X86AluEncoding::RmReg;
                e.emit_alu_mem_disp(SUB, VALUE, STATE, LIMIT, near, W64, encoding);
                e.emit_mov_mi_disp(RBP, allowance, near, 0, W64);
            }
            None => {
                e.emit_mov_rm(VALUE, STATE, COUNT, W64);
                e.emit_mov_mr(STATE, LIMIT, VALUE, W64);
            }
        }
        self.patch_jump_forward(no_word);
        self.patch_jump_forward(quiet);
    }

    /// Check that the runtime has no request and that the count and the `pending`
    /// instructions have not reached the end of the loops. Code behind this can set
    /// a new limit. Returns the `rel32` fields of the jumps for the other cases, or
    /// `None` without any code if the region has not lent enough registers. Changes
    /// the flags.
    pub(super) fn emit_end_check(&mut self, pending: i32) -> Option<Vec<usize>> {
        const ADD: u8 = 0x00;
        let &[value, _, _, state] = self.lent_registers() else {
            return None;
        };
        let (near, encoding) = (DispSize::Auto, X86AluEncoding::RegRm);
        let mut e = X86Emitter::new(&mut self.code);
        e.emit_mov_rm(value, state, EXIT_REQUEST, W64);
        e.emit_test_rr(value, value, W64);
        let no_word = self.emit_jcc_placeholder(X86Cond::E);
        let mut e = X86Emitter::new(&mut self.code);
        e.emit_alu_mi_disp(CMP_DIGIT, value, 0, near, 0, OpWidth::W32);
        let requested = self.emit_jcc_placeholder(X86Cond::Ne);
        self.patch_jump_forward(no_word);

        // value = end - count
        let mut e = X86Emitter::new(&mut self.code);
        e.emit_mov_rm(value, state, END, W64);
        match self.allowance {
            Some(allowance) => {
                e.emit_alu_mem_disp(SUB, value, state, LIMIT, near, W64, encoding);
                e.emit_alu_mem_disp(ADD, value, RBP, allowance, near, W64, encoding);
            }
            None => e.emit_alu_mem_disp(SUB, value, state, COUNT, near, W64, encoding),
        }
        e.emit_cmp_ri(value, pending.into(), W64);
        Some(vec![requested, self.emit_jcc_placeholder(X86Cond::Le)])
    }

    /// Let the loop edges start `passes` more instructions behind the count and
    /// the pending ones, unless the end of the loops is closer. Returns the jump
    /// for an end that permits none. `free` and `passes` have no value behind
    /// this, and the flags change.
    pub(super) fn emit_loop_window(
        &mut self,
        passes: PhysReg,
        free: PhysReg,
        state: PhysReg,
    ) -> usize {
        const ADD: u8 = 0x00;
        let pending = self.unpublished_retirement;
        let (near, encoding) = (DispSize::Auto, X86AluEncoding::RegRm);
        let allowance = self.allowance;
        let mut e = X86Emitter::new(&mut self.code);
        // free = end - count - pending
        e.emit_mov_rm(free, state, END, W64);
        match allowance {
            Some(allowance) => {
                e.emit_alu_mem_disp(SUB, free, state, LIMIT, near, W64, encoding);
                e.emit_alu_mem_disp(ADD, free, RBP, allowance, near, W64, encoding);
            }
            None => e.emit_alu_mem_disp(SUB, free, state, COUNT, near, W64, encoding),
        }
        if pending != 0 {
            e.emit_sub_ri(free, pending.into(), W64);
        }
        e.emit_cmp_rr(passes, free, W64);
        e.emit_cmovcc(X86Cond::G, passes, free, W64);
        e.emit_test_rr(passes, passes, W64);
        let none = self.emit_jcc_placeholder(X86Cond::Le);
        let mut e = X86Emitter::new(&mut self.code);
        if pending != 0 {
            e.emit_add_ri(passes, pending.into(), W64);
        }
        match allowance {
            Some(allowance) => {
                e.emit_mov_rm(free, state, LIMIT, W64);
                e.emit_alu_mem_disp(SUB, free, RBP, allowance, near, W64, encoding);
                e.emit_mov_mr(RBP, allowance, passes, W64);
                e.emit_add_rr(passes, free, W64);
            }
            None => e.emit_alu_mem_disp(ADD, passes, state, COUNT, near, W64, encoding),
        }
        e.emit_mov_mr(state, LIMIT, passes, W64);
        none
    }

    /// Add to the count of completed instructions. `state` has the state pointer.
    /// Changes the flags.
    pub(super) fn emit_add_retired_count(&mut self, state: PhysReg, count: i32) {
        if count == 0 {
            return;
        }
        let (digit, base, word) = match self.allowance {
            Some(allowance) => (SUB_DIGIT, RBP, allowance),
            None => (ADD_DIGIT, state, COUNT),
        };
        let near = DispSize::Auto;
        let mut e = X86Emitter::new(&mut self.code);
        e.emit_alu_mi_disp(digit, base, word, near, count.into(), W64);
    }

    /// The same for the count in a register.
    pub(super) fn emit_add_retired_register(&mut self, state: PhysReg, count: PhysReg) {
        const ADD: u8 = 0x00;
        let (opcode, base, word) = match self.allowance {
            Some(allowance) => (SUB, RBP, allowance),
            None => (ADD, state, COUNT),
        };
        let encoding = X86AluEncoding::RmReg;
        let mut e = X86Emitter::new(&mut self.code);
        e.emit_alu_mem_disp(opcode, count, base, word, DispSize::Auto, W64, encoding);
    }

    /// Add to the count of completed instructions. No register and no flag
    /// changes.
    pub(super) fn emit_retirement_update(&mut self, count: i32) {
        let mut e = X86Emitter::new(&mut self.code);
        e.emit_push(RAX);
        if let Some(allowance) = self.allowance {
            e.emit_mov_rm(RAX, RBP, allowance, W64);
            e.emit_lea(RAX, RAX, -count);
            e.emit_mov_mr(RBP, allowance, RAX, W64);
            e.emit_pop(RAX);
            return;
        }
        e.emit_push(RCX);
        e.emit_mov_rm(RAX, RBP, X86_STATE_PTR_AT_RBP, W64);
        e.emit_mov_rm(RCX, RAX, COUNT, W64);
        e.emit_lea(RCX, RCX, count);
        e.emit_mov_mr(RAX, COUNT, RCX, W64);
        e.emit_pop(RCX);
        e.emit_pop(RAX);
    }

    /// Start to count in the frame. No flag of the guest changes.
    pub(super) fn initialize_frame_retirement(&mut self) {
        let Some(allowance) = self.allowance.filter(|_| self.has_links()) else {
            self.emit_count_transfer(false);
            return;
        };
        // The flags of the guest are in the word of the link.
        let (value, state, saves) = match self.lent_registers() {
            &[value, _, _, state] => (value, state, false),
            _ => (RAX, RCX, true),
        };
        let mut e = X86Emitter::new(&mut self.code);
        if saves {
            e.emit_push(value);
            e.emit_push(state);
            e.emit_mov_rm(state, RBP, X86_STATE_PTR_AT_RBP, W64);
        }
        let (near, encoding) = (DispSize::Auto, X86AluEncoding::RegRm);
        e.emit_mov_rm(value, state, LIMIT, W64);
        e.emit_alu_mem_disp(SUB, value, state, COUNT, near, W64, encoding);
        e.emit_mov_mr(RBP, allowance, value, W64);
        if saves {
            e.emit_pop(state);
            e.emit_pop(value);
        }
    }

    /// Store the count of the frame to the state. No flag changes. The registers
    /// that the region has borrowed are not returned yet.
    pub(super) fn publish_frame_retirement(&mut self) {
        self.emit_count_transfer(true);
    }

    /// Add the instructions in `count` where the region ends at a link, and leave
    /// the sum there and in the state. `state` has the state pointer. Changes the
    /// flags.
    pub(super) fn emit_linked_count(&mut self, state: PhysReg, count: PhysReg) {
        const ADD: u8 = 0x00;
        let (near, encoding) = (DispSize::Auto, X86AluEncoding::RegRm);
        let word = if self.allowance.is_some() {
            LIMIT
        } else {
            COUNT
        };
        let mut e = X86Emitter::new(&mut self.code);
        e.emit_alu_mem_disp(ADD, count, state, word, near, W64, encoding);
        if let Some(allowance) = self.allowance {
            e.emit_alu_mem_disp(SUB, count, RBP, allowance, near, W64, encoding);
        }
        e.emit_mov_mr(state, COUNT, count, W64);
    }

    /// Make the allowance from the count of the state, or the count from the
    /// allowance if this `publishes` it. Each is the distance of the other one
    /// from the limit.
    fn emit_count_transfer(&mut self, publishes: bool) {
        let Some(allowance) = self.allowance else {
            return;
        };
        let (registers, saves) = match self.lent_registers() {
            &[first, second, third, ..] => ([first, second, third], false),
            _ => ([RAX, RCX, PhysReg::Rdx], true),
        };
        let [state, value, limit] = registers;
        let (count, allowance) = ((state, COUNT), (RBP, allowance));
        let (from, to) = if publishes {
            (allowance, count)
        } else {
            (count, allowance)
        };
        let mut e = X86Emitter::new(&mut self.code);
        if saves {
            registers.map(|register| e.emit_push(register));
        }
        e.emit_mov_rm(state, RBP, X86_STATE_PTR_AT_RBP, W64);
        e.emit_mov_rm(value, from.0, from.1, W64);
        e.emit_mov_rm(limit, state, LIMIT, W64);
        // limit - value = limit + !value + 1
        e.emit_not(value, W64);
        e.emit_lea_sib(value, Some(limit), value, 1, 1);
        e.emit_mov_mr(to.0, to.1, value, W64);
        if saves {
            for register in registers.into_iter().rev() {
                e.emit_pop(register);
            }
        }
    }
}
