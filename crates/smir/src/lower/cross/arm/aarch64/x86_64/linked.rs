//! Linked regions: AArch64 guest regions that branch to each other.
//!
//! Without [`Aarch64X86_64Lowerer::set_linked_region`], a region returns to the
//! runtime at every exit.
//!
//! Between two regions, every guest register is in its slot of the guest state,
//! with NZCV in the form of [`nzcv_slot`](super::nzcv_slot), and `RBP` still
//! points to the frame of the first region. The entry for the runtime saves all
//! host registers that any region may change, at the same places of every frame.
//! A region that continues another one therefore keeps that frame and only gives
//! it the size that it needs itself.

use crate::abi::aarch64::Aarch64GuestRegs;
use crate::abi::aarch64::jump_table::{
    A64_JUMP_ENTRY_BYTES, A64_JUMP_TABLE_BITS, A64_JUMP_TABLE_BYTES,
};
use crate::ir::ops::X86AluEncoding;
use crate::ir::types::{BlockId, DispSize, OpWidth};
use crate::lower::aarch64::A64LinkedRegion;
use crate::lower::regalloc::PhysReg;
use crate::lower::x86_64::X86Cond;

use super::stubs::Stub;
use super::{
    A64_CTX_OFFSET, A64_PC_OFFSET, A64_SP_OFFSET, ACC, Aarch64X86_64Lowerer, HI, RHS, STATE,
};

/// Opcode of the 8-bit form of ADD.
const ADD_OPCODE: u8 = 0x00;
/// Opcode of the 8-bit form of SUB.
const SUB_OPCODE: u8 = 0x28;
/// Opcode of the 8-bit form of CMP.
const CMP_OPCODE: u8 = 0x38;
/// x86 ALU digit of CMP.
const CMP_DIGIT: u8 = 7;

/// What the lowerer knows about the linked region that it compiles.
pub(super) struct LinkedState {
    pub(super) region: A64LinkedRegion,
    entry_offset: usize,
}

impl Aarch64X86_64Lowerer {
    /// Lower functions as linked regions. The code uses the TLB pointers and
    /// `exit_request_ptr` without a check for zero, and it counts the completed
    /// instructions of a block that faults. `loop_budget` has no effect.
    pub fn set_linked_region(&mut self, region: A64LinkedRegion) {
        self.linked = Some(LinkedState {
            region,
            entry_offset: 0,
        });
    }

    /// Where another region enters the function that was lowered last. The
    /// runtime enters it at `LowerResult::entry_offset`.
    pub fn linked_entry_offset(&self) -> Option<usize> {
        self.linked.as_ref().map(|linked| linked.entry_offset)
    }

    /// Whether an exit for `reason` continues in the region at its guest PC. The
    /// runtime has to act on the other reasons, or to run an instruction that no
    /// region can run now.
    pub(super) fn is_linked_exit(&self, reason: u64) -> bool {
        let ends = matches!(
            reason,
            Aarch64GuestRegs::EXIT_REASON_BUDGET
                | Aarch64GuestRegs::EXIT_REASON_FAULT
                | Aarch64GuestRegs::EXIT_REASON_FALLBACK_BAIL
        );
        self.linked
            .as_ref()
            .is_some_and(|linked| !ends && !linked.region.returning_exits.contains(&self.block))
    }

    /// The PSTATE.BTYPE that the indirect branch at the end of the current block,
    /// or the branch that this block completes, sets.
    pub(super) fn branch_type(&self) -> u8 {
        self.branch_type_of(self.block)
    }

    /// [`Self::branch_type`] for another block.
    pub(super) fn branch_type_of(&self, block: BlockId) -> u8 {
        let linked = self.linked.as_ref();
        linked
            .and_then(|linked| linked.region.branch_types.get(&block).copied())
            .unwrap_or(0)
    }

    /// Emit the entry for other regions and the checks of both entries. The
    /// frame has been set up and nothing else has changed.
    pub(super) fn emit_linked_entry(&mut self) {
        let Some(linked) = &self.linked else { return };
        let needs_aligned_sp = linked.region.needs_aligned_sp;
        let branch_type_field = linked.region.branch_type_field;

        // The runtime runs one pass even if it has a request itself, so that a
        // request that stays does not keep native code from running.
        self.emit_accept_nzcv(ACC);
        let started = self.emit_jmp_placeholder();
        let entry_offset = self.code.position();
        self.asm()
            .emit_mov_rr(PhysReg::Rsp, PhysReg::Rbp, OpWidth::W64);
        self.emit_reserve_frame();
        let mut refusals = vec![self.emit_exit_request_check(ACC)];

        self.code
            .patch_i32(started, (self.code.position() - started - 4) as i32);
        // No guest register has been loaded.
        let covered = self.emit_pass_check(ACC, None);
        refusals.push(self.emit_jcc_placeholder(covered.invert()));
        if needs_aligned_sp {
            self.asm()
                .emit_test_mi_disp(STATE, A64_SP_OFFSET, DispSize::Auto, 0xF, OpWidth::W8);
            refusals.push(self.emit_jcc_placeholder(X86Cond::Ne));
        }
        let refusals = refusals.into_iter().map(|jump| (Stub::Refuse, jump));
        self.stub_uses.extend(refusals);

        if let Some(field) = branch_type_field {
            let width = if field.bytes == 1 {
                OpWidth::W8
            } else {
                OpWidth::W64
            };
            let mut e = self.asm();
            e.emit_mov_rm(ACC, STATE, A64_CTX_OFFSET, OpWidth::W64);
            e.emit_mov_mi_disp(ACC, field.offset as i32, DispSize::Auto, 0, width);
        }
        if let Some(linked) = &mut self.linked {
            linked.entry_offset = entry_offset;
        }
    }

    /// Check whether another thread asks native code to return. Returns the jump
    /// that is taken in that case.
    pub(super) fn emit_exit_request_check(&mut self, scratch: PhysReg) -> usize {
        let mut e = self.asm();
        e.emit_mov_rm(
            scratch,
            STATE,
            Aarch64GuestRegs::EXIT_REQUEST_PTR_OFFSET,
            OpWidth::W64,
        );
        e.emit_alu_mi_disp(CMP_DIGIT, scratch, 0, DispSize::Auto, 0, OpWidth::W32);
        self.emit_jcc_placeholder(X86Cond::Ne)
    }

    /// Check whether the retirement budget covers the longest path to the next
    /// check, with the retirement count in `count` or in the guest state. Sets
    /// RFLAGS for the returned condition, which holds if the budget does. It is
    /// less than 2^63 and may be exceeded, so the comparison is a signed one.
    pub(super) fn emit_pass_check(&mut self, scratch: PhysReg, count: Option<PhysReg>) -> X86Cond {
        let linked = self.linked.as_ref();
        let pass = linked.map_or(0, |linked| linked.region.longest_pass);
        // The budget cannot cover a pass that is longer than any budget.
        let pass = i64::try_from(pass).unwrap_or(i64::MAX);
        // The count is far from the largest number, so the sum does not wrap.
        if let Some(count) = count
            && let Ok(pass) = i32::try_from(pass)
        {
            let mut e = self.asm();
            e.emit_lea(scratch, count, pass);
            e.emit_alu_mem_disp(
                CMP_OPCODE,
                scratch,
                STATE,
                Aarch64GuestRegs::RETIREMENT_BUDGET_OFFSET,
                DispSize::Auto,
                OpWidth::W64,
                X86AluEncoding::RegRm,
            );
            return X86Cond::Le;
        }
        if let Some(count) = count {
            self.asm().emit_mov_mr(
                STATE,
                Aarch64GuestRegs::RETIRED_COUNT_OFFSET,
                count,
                OpWidth::W64,
            );
        }
        let mut e = self.asm();
        e.emit_mov_rm(
            scratch,
            STATE,
            Aarch64GuestRegs::RETIREMENT_BUDGET_OFFSET,
            OpWidth::W64,
        );
        e.emit_alu_mem_disp(
            SUB_OPCODE,
            scratch,
            STATE,
            Aarch64GuestRegs::RETIRED_COUNT_OFFSET,
            DispSize::Auto,
            OpWidth::W64,
            X86AluEncoding::RegRm,
        );
        if i32::try_from(pass).is_ok() {
            e.emit_cmp_ri(scratch, pass, OpWidth::W64);
        } else {
            self.emit_mov_imm(HI, pass, OpWidth::W64);
            self.asm().emit_cmp_rr(scratch, HI, OpWidth::W64);
        }
        X86Cond::Ge
    }

    /// Return to the runtime from an entry that must not start the region. The
    /// guest state has not changed.
    pub(super) fn emit_refuse_stub(&mut self) {
        let linked = self.linked.as_ref();
        let entry_pc = linked.map_or(0, |linked| linked.region.entry_pc);
        self.emit_mov_imm(ACC, entry_pc as i64, OpWidth::W64);
        self.emit_mov_imm(
            RHS,
            Aarch64GuestRegs::EXIT_REASON_BUDGET as i64,
            OpWidth::W64,
        );
        self.emit_store_exit();
        self.emit_publish_nzcv(ACC);
        self.emit_leave();
    }

    /// Record that the last instruction was a branch that set PSTATE.BTYPE to
    /// `branch_type`, for an instruction at its target that does not complete.
    /// The retirement count is in `count` or in the guest state. Changes `ACC`
    /// and RFLAGS.
    pub(super) fn emit_typed_link(&mut self, branch_type: u8, count: Option<PhysReg>) {
        let mut e = self.asm();
        match count {
            Some(count) => e.emit_mov_rr(ACC, count, OpWidth::W64),
            None => e.emit_mov_rm(
                ACC,
                STATE,
                Aarch64GuestRegs::RETIRED_COUNT_OFFSET,
                OpWidth::W64,
            ),
        }
        e.emit_shl_ri(ACC, 2, OpWidth::W64);
        e.emit_add_ri(ACC, branch_type.into(), OpWidth::W64);
        e.emit_mov_mr(
            STATE,
            Aarch64GuestRegs::TYPED_LINK_OFFSET,
            ACC,
            OpWidth::W64,
        );
    }

    /// Continue in the region at the guest address in `ACC`, if the jump table
    /// has one for a branch that sets PSTATE.BTYPE to `branch_type`. Otherwise
    /// return to the runtime.
    pub(super) fn emit_link_stub(&mut self, branch_type: u8) {
        const { assert!(A64_JUMP_ENTRY_BYTES == 16 && A64_JUMP_TABLE_BYTES <= 1 << 28) };
        // The instruction number in the PC selects the entry.
        const ENTRY_SHIFT: u8 = 4 - 2;
        const ENTRY_MASK: i64 = ((1 << A64_JUMP_TABLE_BITS) - 1) << 4;
        let entry = i32::from(branch_type) * A64_JUMP_TABLE_BYTES as i32;

        self.asm()
            .emit_mov_mr(STATE, A64_PC_OFFSET, ACC, OpWidth::W64);
        self.emit_publish_at_exit();
        let mut e = self.asm();
        e.emit_mov_rm(ACC, STATE, A64_PC_OFFSET, OpWidth::W64);
        e.emit_mov_rr(RHS, ACC, OpWidth::W32);
        e.emit_shl_ri(RHS, ENTRY_SHIFT, OpWidth::W32);
        e.emit_and_ri(RHS, ENTRY_MASK, OpWidth::W32);
        e.emit_alu_mem_disp(
            ADD_OPCODE,
            RHS,
            STATE,
            Aarch64GuestRegs::JUMP_TABLE_PTR_OFFSET,
            DispSize::Auto,
            OpWidth::W64,
            X86AluEncoding::RegRm,
        );
        e.emit_alu_mem_disp(
            CMP_OPCODE,
            ACC,
            RHS,
            entry,
            DispSize::Auto,
            OpWidth::W64,
            X86AluEncoding::RegRm,
        );
        let missing = self.emit_jcc_placeholder(X86Cond::Ne);
        if branch_type != 0 {
            // The region at the target clears PSTATE.BTYPE before it executes an
            // instruction. The code before this has stored the count.
            self.emit_typed_link(branch_type, None);
        }
        // JMP [RHS + entry + 8]
        self.code.emit_u8(0xFF);
        self.asm().emit_modrm_mem(PhysReg::Rsp, RHS, entry + 8); // digit 4
        self.code
            .patch_i32(missing, (self.code.position() - missing - 4) as i32);
        self.emit_publish_nzcv(ACC);
        self.emit_leave();
    }
}
