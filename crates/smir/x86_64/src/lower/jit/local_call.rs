//! CALLs whose target is in the same region, and the RETs behind them.
//!
//! Such a transfer has the effects and the checks of a linked one (see
//! `jit/chain.rs`), which would continue at an entry of the same region. The
//! registers and the frame of the region stay as they are, and a jump of the host
//! replaces the search for the entry. A RET compares its target with the addresses
//! behind these CALLs. Everything that this code does not complete, such as an
//! access without an entry in the inline table, goes to the linked transfer behind
//! it, which starts again: nothing has changed by then except the place of the
//! flags.

use super::super::{X86_64Lowerer, X86Cond, X86Emitter};
use super::chain::pointer_width;
use super::host_operand::LentElement;
use crate::{RelocKind, X86_GUEST_RETIRED_COUNT_OFFSET};
use rax_smir::abi::x86_64::GuestRegs;
use rax_smir::hash::FastHashMap;
use rax_smir::ir::ops::X86AluEncoding;
use rax_smir::ir::types::{BlockId, DispSize, GuestAddr, OpWidth};
use rax_smir::ir::{CallTarget, SmirBlock, SmirFunction, Terminator};
use std::mem::offset_of;

/// Addresses that a RET compares its target with.
const MAX_RETURNS: usize = 4;

/// Registers that these transfers need.
const NEEDED_REGISTERS: usize = 4;

/// The CALLs of a region that stay in it.
#[derive(Default)]
pub(in super::super) struct LocalCalls {
    /// Block at each target.
    targets: FastHashMap<GuestAddr, BlockId>,
    /// Block behind each of the CALLs, with its address.
    returns: Vec<(GuestAddr, BlockId)>,
}

impl LocalCalls {
    pub(super) fn is_empty(&self) -> bool {
        self.targets.is_empty()
    }

    /// Blocks that the end of `block` can continue at because of these CALLs.
    pub(super) fn successors(&self, block: &SmirBlock) -> Vec<BlockId> {
        match block.terminator {
            Terminator::Call {
                target: CallTarget::GuestAddr(target),
                ..
            } => self.targets.get(&target).copied().into_iter().collect(),
            Terminator::Return { .. } => self.returns.iter().map(|&(_, block)| block).collect(),
            _ => Vec::new(),
        }
    }
}

/// End of a transfer that the limits of the chain do not permit to stay.
struct StoppedTransfer {
    /// `rel32` fields of the jumps for this.
    jumps: [usize; 2],
    target: GuestAddr,
}

impl X86_64Lowerer {
    /// Find the CALLs whose target is the start of the region.
    pub(super) fn find_local_calls(&mut self, func: &SmirFunction) {
        self.local_calls = LocalCalls::default();
        let entry = func.get_block(func.entry);
        let Some(entry) = entry.filter(|entry| self.lowers_operations(entry.id)) else {
            return;
        };
        for block in &func.blocks {
            let Terminator::Call {
                target: CallTarget::GuestAddr(target),
                continuation,
                ..
            } = block.terminator
            else {
                continue;
            };
            let returns = !self.native_exits.contains_key(&continuation);
            if target != entry.guest_pc
                || !returns
                || !self.lowers_operations(block.id)
                || !self.leaves_through_link(block)
            {
                continue;
            }
            let Some(return_pc) = func.get_block(continuation).map(|block| block.guest_pc) else {
                continue;
            };
            let calls = &mut self.local_calls;
            calls.targets.insert(target, entry.id);
            let place = (return_pc, continuation);
            if calls.returns.len() < MAX_RETURNS && !calls.returns.contains(&place) {
                calls.returns.push(place);
            }
        }
    }

    /// Give up these CALLs in a region whose guest code names too many registers.
    pub(super) fn check_local_calls(&mut self) {
        if self.lent_registers().len() < NEEDED_REGISTERS {
            self.local_calls = LocalCalls::default();
        }
    }

    /// Continue at `target`, if it is in the region, and at `return_pc` behind the
    /// RET. `size` is the width of the return address in bytes, and `pin` as in
    /// [`Self::emit_transfer_element`]. The code behind this has to complete the
    /// CALL if this returns `false`.
    pub(super) fn emit_local_call(
        &mut self,
        target: GuestAddr,
        return_pc: GuestAddr,
        size: u8,
        pin: Option<i32>,
    ) -> bool {
        let Some(&start) = self.local_calls.targets.get(&target) else {
            return false;
        };
        self.use_stack_home();
        let element = self
            .emit_lent_stack_element(-i32::from(size), size, true, pin)
            .expect("the region has lent registers");
        self.emit_push_return_address(&element, return_pc, size);
        let stopped = self.emit_local_transfer(&element, target, start);
        self.emit_stopped_transfer(&stopped);
        let Some(miss) = element.miss else {
            return true;
        };
        self.patch_jump_to_current(miss);
        self.begin_parked_code();
        false
    }

    /// Store the address behind a CALL in its element of the stack, and complete
    /// the change of RSP. Changes the flags of the host.
    pub(super) fn emit_push_return_address(
        &mut self,
        element: &LentElement,
        return_pc: GuestAddr,
        size: u8,
    ) {
        let width = pointer_width(size);
        let mut emitter = X86Emitter::new(&mut self.code);
        if width == OpWidth::W32 || i32::try_from(return_pc as i64).is_ok() {
            let value = return_pc as i64;
            emitter.emit_mov_mi_disp(element.address, 0, DispSize::Auto, value, width);
        } else {
            let [value, _] = element.free;
            self.emit_movabs(value.encoding(), return_pc);
            X86Emitter::new(&mut self.code).emit_mov_mr(element.address, 0, value, width);
        }
        self.emit_stack_change(element.state, -i64::from(size), width);
    }

    /// Continue behind one of the CALLs if the RET leads there. `size` is the
    /// width of the return address in bytes, and `pin` as in
    /// [`Self::emit_transfer_element`]. The code behind this has to complete the
    /// RET otherwise.
    pub(in super::super) fn emit_local_return(&mut self, size: u8, pin: Option<i32>) {
        let returns = std::mem::take(&mut self.local_calls.returns);
        if returns.is_empty() {
            return;
        }
        self.use_stack_home();
        let element = self
            .emit_lent_stack_element(0, size, false, pin)
            .expect("the region has lent registers");
        let width = pointer_width(size);
        let [target, free] = element.free;
        X86Emitter::new(&mut self.code).emit_mov_rm(target, element.address, 0, width);
        let mut stopped = Vec::with_capacity(returns.len());
        let mut differs = None;
        for &(return_pc, block) in &returns {
            if let Some(jump) = differs.take() {
                self.patch_jump_to_current(jump);
            }
            if width == OpWidth::W32 || i32::try_from(return_pc as i64).is_ok() {
                let value = i64::from(return_pc as i32);
                X86Emitter::new(&mut self.code).emit_cmp_ri(target, value, width);
            } else {
                self.emit_movabs(free.encoding(), return_pc);
                X86Emitter::new(&mut self.code).emit_cmp_rr(target, free, width);
            }
            differs = Some(self.emit_jcc_placeholder(X86Cond::Ne));
            self.emit_stack_change(element.state, i64::from(size), width);
            stopped.push(self.emit_local_transfer(&element, return_pc, block));
        }
        for transfer in &stopped {
            self.emit_stopped_transfer(transfer);
        }
        for jump in differs.into_iter().chain(element.miss) {
            self.patch_jump_to_current(jump);
        }
        self.begin_parked_code();
        self.local_calls.returns = returns;
    }

    /// Count the transfer and the instructions in front of it, and continue in
    /// `block`, which is at `target`.
    fn emit_local_transfer(
        &mut self,
        element: &LentElement,
        target: GuestAddr,
        block: BlockId,
    ) -> StoppedTransfer {
        const ADD: u8 = 0x00;
        const CMP: u8 = 0x38;
        let (near, width, encoding) = (DispSize::Auto, OpWidth::W64, X86AluEncoding::RegRm);
        let (state, [count, _]) = (element.state, element.free);
        let retired = X86_GUEST_RETIRED_COUNT_OFFSET;
        let limit = offset_of!(GuestRegs, chain_limit) as i32;
        let stop = offset_of!(GuestRegs, chain_stop) as i32;

        self.emit_movabs(count.encoding(), self.unpublished_retirement as u64 + 1);
        let mut emitter = X86Emitter::new(&mut self.code);
        emitter.emit_alu_mem_disp(ADD, count, state, retired, near, width, encoding);
        emitter.emit_mov_mr(state, retired, count, width);
        emitter.emit_alu_mem_disp(CMP, count, state, limit, near, width, encoding);
        let at_limit = self.emit_jcc_placeholder(X86Cond::Ae);
        let mut emitter = X86Emitter::new(&mut self.code);
        emitter.emit_mov_rm(count, state, stop, width);
        emitter.emit_alu_mi_disp(7, count, 0, near, 0, width); // cmp
        let asked = self.emit_jcc_placeholder(X86Cond::Ne);

        self.begin_parked_code();
        if !self.parked_entries.contains(&block) {
            self.emit_unpark_known_flags();
        }
        self.code.emit_u8(0xE9); // jmp .block
        let field = self.code.position();
        self.code.emit_u32(0);
        self.pending_jumps.push((field, block, RelocKind::PcRel32));
        StoppedTransfer {
            jumps: [at_limit, asked],
            target,
        }
    }

    /// Leave the region at the target of a transfer that has completed.
    fn emit_stopped_transfer(&mut self, transfer: &StoppedTransfer) {
        for jump in transfer.jumps {
            self.patch_jump_to_current(jump);
        }
        self.begin_parked_code();
        self.emit_exit_link(transfer.target, 0);
    }
}
