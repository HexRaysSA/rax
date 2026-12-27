//! Exits that can continue in another region without the run loop.
//!
//! The entry trampoline keeps an address for these exits on the host stack (see
//! `runtime/x86_64/chain.rs` in `rax-smir`). The code there continues in the
//! region that starts at `exit_pc`, or returns to the run loop. An exit takes
//! this way only if the region has completed an instruction since its entry.
//! A region that resumes where it has started would otherwise repeat forever.

use std::collections::{HashMap, HashSet};
use std::mem::offset_of;

use super::super::{X86_64Lowerer, X86Emitter};
use super::host_supports_lahf_lm;
use super::shared::SharedCode;
use crate::regalloc::PhysReg;
use rax_smir::abi::x86_64::{
    X86_CHAINED_CALL_AT_RBP, X86_CHAINED_CALL32_AT_RBP, X86_CHAINED_EXIT_AT_RBP,
    X86_CHAINED_JUMP_AT_RBP, X86_CHAINED_RETURN_AT_RBP, X86_CHAINED_RETURN32_AT_RBP,
    X86ChainedCall, X86ChainedReturn, x86_chain_slot_offset,
};
use rax_smir::ir::types::{BlockId, DispSize, MemWidth, OpWidth};
use rax_smir::ir::{SmirFunction, X86LiftMode};

impl X86_64Lowerer {
    /// Permit the region to continue in another one where it ends at a branch.
    /// The caller has to enter it through the trampoline of `ExecMem` and to set
    /// `GuestRegs::chain_limit`. A host without LAHF returns to the run loop.
    pub fn set_native_chaining(&mut self, on: bool) {
        self.native_chaining = on && host_supports_lahf_lm();
    }

    /// Exits that resume at the instruction that branches to them, because the
    /// native code cannot complete it.
    pub(in super::super) fn find_refusal_exits(
        func: &SmirFunction,
        exits: &HashMap<BlockId, u64>,
    ) -> HashSet<BlockId> {
        func.blocks
            .iter()
            .filter(|block| !exits.contains_key(&block.id))
            .flat_map(|block| {
                let targets = block.successors().into_iter();
                targets.filter(|target| exits.get(target) == Some(&block.guest_pc))
            })
            .collect()
    }

    /// Whether routines of the runtime complete the transfers of the region (see
    /// `runtime/x86_64/chain_transfer.rs` in `rax-smir`). They expect no guest
    /// value in a vector register of the host.
    fn has_chain_transfers(&self) -> bool {
        cfg!(not(windows))
            && self.native_chaining
            && self.x86_instruction_retirement
            && !self.exits_with_vectors()
    }

    /// Whether the routines for CALL and RET apply to a guest stack of this
    /// width and to operands of `width`.
    pub(in super::super) fn has_stack_transfers(
        &self,
        width: MemWidth,
        stack_width: OpWidth,
    ) -> bool {
        let widths = match self.x86_lift_mode() {
            X86LiftMode::Mode64 => (MemWidth::B8, OpWidth::W64),
            X86LiftMode::Mode32 if !self.x86_segmented => (MemWidth::B4, OpWidth::W32),
            X86LiftMode::Mode32 | X86LiftMode::Mode16 => return false,
        };
        self.has_chain_transfers() && (width, stack_width) == widths
    }

    /// Leave the region through the routine whose address is `routine` bytes
    /// from the frame pointer. Its operands have to follow.
    fn emit_chain_transfer(&mut self, routine: i32) {
        self.publish_frame_retirement();
        self.emit_region_registers(true);
        self.code.emit_bytes(&[0xFF, 0x55, routine as u8]); // call [rbp + disp8]
    }

    /// CALL from `call_pc` to `target`, which returns to `return_pc`. Requires
    /// [`Self::has_stack_transfers`].
    pub(super) fn emit_call_transfer(&mut self, target: u64, return_pc: u64, call_pc: u64) {
        self.emit_chain_transfer(match self.x86_lift_mode() {
            X86LiftMode::Mode64 => X86_CHAINED_CALL_AT_RBP,
            _ => X86_CHAINED_CALL32_AT_RBP,
        });
        self.emit_target_operands(target, self.unpublished_retirement + 1);
        self.code.emit_u64(call_pc);
        self.code.emit_u64(return_pc);
    }

    /// RET at `guest_pc` without an immediate. Requires
    /// [`Self::has_stack_transfers`].
    pub(in super::super) fn emit_return_transfer(&mut self, guest_pc: u64) {
        self.emit_chain_transfer(match self.x86_lift_mode() {
            X86LiftMode::Mode64 => X86_CHAINED_RETURN_AT_RBP,
            _ => X86_CHAINED_RETURN32_AT_RBP,
        });
        const _: () = {
            assert!(offset_of!(X86ChainedReturn, guest_pc) == 0);
            assert!(offset_of!(X86ChainedReturn, retired) == 8);
        };
        self.code.emit_u64(guest_pc);
        self.code.emit_u32(self.unpublished_retirement as u32 + 1);
    }

    /// Complete a transfer to the valid target in RDX through the routine for
    /// computed targets, which counts `retired` instructions. RAX holds the state
    /// pointer, and the near control scratch is on the stack. Returns false
    /// without any code if the region contains its transfers.
    pub(in super::super) fn emit_jump_transfer(&mut self, retired: i32) -> bool {
        if !self.has_chain_transfers() {
            return false;
        }
        self.publish_frame_retirement();
        self.emit_region_registers(true);
        self.code.emit_u8(0xB9); // mov ecx, imm32
        self.code.emit_u32(retired as u32);
        let routine = X86_CHAINED_JUMP_AT_RBP as u8;
        self.code.emit_bytes(&[0xFF, 0x65, routine]); // jmp [rbp + disp8]
        true
    }

    /// First fields of [`X86ChainedCall`].
    fn emit_target_operands(&mut self, target: u64, retired: i32) {
        const _: () = {
            assert!(offset_of!(X86ChainedCall, target) == 0);
            assert!(offset_of!(X86ChainedCall, retired) == 8);
            assert!(offset_of!(X86ChainedCall, slot_offset) == 12);
            assert!(offset_of!(X86ChainedCall, guest_pc) == 16);
            assert!(offset_of!(X86ChainedCall, return_pc) == 24);
        };
        self.code.emit_u64(target);
        self.code.emit_u32(retired as u32);
        self.code.emit_u32(x86_chain_slot_offset(target));
    }

    /// Lower an exit block, which resumes at `resume_pc`.
    pub(in super::super) fn emit_exit_block(&mut self, block: BlockId, resume_pc: u64) {
        let chained = self.native_chaining && !self.refusal_exits.contains(&block);
        if chained && self.has_chain_transfers() {
            self.emit_chain_transfer(X86_CHAINED_EXIT_AT_RBP);
            self.emit_target_operands(resume_pc, self.unpublished_retirement);
            return;
        }
        self.code.emit_u8(0x50); // push rax
        self.emit_exit_pc_low(resume_pc);
        self.emit_shared_jump(SharedCode::NativeExit {
            high: (resume_pc >> 32) as u32,
            retired: self.unpublished_retirement,
            chained,
        });
    }

    /// Leave the region at a transfer that has completed. `exit_pc` and the
    /// retirement count are up to date.
    pub(in super::super) fn emit_chained_epilogue(&mut self) {
        if !self.native_chaining {
            self.emit_epilogue_with_ret(None);
            return;
        }
        self.publish_frame_retirement();
        self.emit_region_registers(true);
        let mut emitter = X86Emitter::new(&mut self.code);
        emitter.emit_lea_disp(PhysReg::Rsp, PhysReg::Rsp, 0, DispSize::Disp32);
        self.epilogue_stack_patches.push(self.code.position() - 4);
        X86Emitter::new(&mut self.code).emit_pop(PhysReg::Rbp);
        self.code.emit_bytes(&[0xFF, 0x64, 0x24, 0x18]); // jmp [rsp + 24]
    }
}
