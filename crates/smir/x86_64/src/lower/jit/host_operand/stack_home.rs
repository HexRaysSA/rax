//! The guest stack pointer in a register of the host.
//!
//! RSP is a word of the state, so every PUSH, POP, CALL and RET would wait for
//! the store of the one in front of it. A region with a CALL of itself keeps a
//! copy in a fifth register without a guest value, if there is one. The word in
//! the state has the same value at the end of each instruction, so exits,
//! helpers and code that does not know the copy need nothing. The three moves at
//! the entry and the exit of any other region cost more than the copy saves.
//!
//! An instruction that changes RSP in one of several operations reads the word,
//! because the copy can be behind it in the middle of the instruction.

use super::super::super::{X86_64Lowerer, X86Emitter};
use super::super::flag_places::FlagUse;
use super::borrowed::CANDIDATES;
use crate::regalloc::PhysReg;
use rax_smir::ir::ops::OpKind;
use rax_smir::ir::types::{ArchReg, DispSize, OpWidth, VReg, X86Reg};
use rax_smir::ir::{SmirBlock, SmirFunction};

const RSP: VReg = VReg::Arch(ArchReg::X86(X86Reg::Rsp));
/// RSP in the state.
const GUEST_RSP: i32 = 4 * 8;

/// The register of a region with the guest RSP.
#[derive(Default)]
pub(super) struct StackHome {
    /// The register, and the slot of the frame with its guest value.
    register: Option<(PhysReg, i32)>,
    /// The current instruction can read and change it.
    is_usable: bool,
    /// The code of the current instruction has changed it like the state.
    has_followed: bool,
}

/// Whether the operation can change RSP. One that is not known here can.
fn can_change_stack_pointer(kind: &OpKind) -> bool {
    let computes_operands = matches!(
        kind,
        OpKind::Adc { .. }
            | OpKind::Sbb { .. }
            | OpKind::Shl { .. }
            | OpKind::Shr { .. }
            | OpKind::Sar { .. }
            | OpKind::Neg { .. }
            | OpKind::MulS { .. }
            | OpKind::MulU { .. }
            | OpKind::CMove { .. }
            | OpKind::SetCC { .. }
    );
    let is_known = computes_operands || FlagUse::of_operation(kind) != FlagUse::Reads;
    !is_known || kind.dests().contains(&RSP)
}

impl X86_64Lowerer {
    /// Choose the register for a region that has borrowed those of its probes.
    /// `named` has a bit for each register from R8 that the region uses. No code
    /// looks at the state behind a helper that executes other guest instructions,
    /// and a region with linked transfers has none.
    pub(super) fn choose_stack_home(&mut self, func: &SmirFunction, named: u8) {
        let has_calls = self.has_links() && !self.local_calls.is_empty();
        if !has_calls || !self.lends_state_pointer() {
            return;
        }
        // Code that is not made from the operations ends without a look at it.
        let is_hidden = |block: &SmirBlock| {
            let mut kinds = block.ops.iter().map(|op| &op.kind);
            !self.native_exits.contains_key(&block.id)
                && !self.lowers_operations(block.id)
                && kinds.any(can_change_stack_pointer)
        };
        if func.blocks.iter().any(is_hidden) {
            return;
        }
        let free = CANDIDATES.into_iter().find(|&register| {
            let is_named = named >> (register.encoding() - 8) & 1 != 0;
            !is_named && self.regalloc.reserve_register(register)
        });
        if let Some(register) = free {
            let slot = self.regalloc.alloc_stack_slot();
            self.host_operands.stack_home.register = Some((register, slot));
        }
    }

    /// Whether the last function has a register for it.
    #[cfg(test)]
    pub(in super::super::super) fn has_stack_home(&self) -> bool {
        self.host_operands.stack_home.register.is_some()
    }

    /// Load the copy at an entry of the region, or return the register to the
    /// guest at an exit. `state` is the state pointer.
    pub(super) fn emit_stack_home_transfer(&mut self, state: PhysReg, leaves: bool) {
        let Some((register, slot)) = self.host_operands.stack_home.register else {
            return;
        };
        let (rbp, width) = (PhysReg::Rbp, OpWidth::W64);
        let mut emitter = X86Emitter::new(&mut self.code);
        if leaves {
            emitter.emit_mov_rm(register, rbp, slot, width);
        } else {
            emitter.emit_mov_mr(rbp, slot, register, width);
            emitter.emit_mov_rm(register, state, GUEST_RSP, width);
        }
    }

    /// Start with the code of an instruction, or of several that execute together.
    pub(in super::super::super) fn begin_stack_home(&mut self, blocks: &[&SmirBlock]) {
        let changes = |block: &&SmirBlock| {
            let mut kinds = block.ops.iter().map(|op| &op.kind);
            kinds.any(can_change_stack_pointer)
        };
        let is_single = blocks.iter().all(|block| block.ops.len() == 1);
        let changes = blocks.iter().any(changes);
        let home = &mut self.host_operands.stack_home;
        home.is_usable = home.register.is_some() && (is_single || !changes);
        home.has_followed = !changes;
    }

    /// Permit the current code to use the copy, which the code in front of it has
    /// not left behind. It has to treat its operations as one.
    pub(in super::super) fn use_stack_home(&mut self) {
        let home = &mut self.host_operands.stack_home;
        home.is_usable = home.register.is_some();
    }

    /// End the instructions. Only a load of the copy can be necessary, so no flag
    /// changes.
    pub(in super::super::super) fn end_stack_home(&mut self) {
        let home = &mut self.host_operands.stack_home;
        home.is_usable = false;
        if let Some((register, _)) = home.register
            && !std::mem::replace(&mut home.has_followed, true)
        {
            let [_, _, _, state] = *self.lent_registers() else {
                unreachable!("a region with a copy of RSP lends the state pointer");
            };
            let mut emitter = X86Emitter::new(&mut self.code);
            emitter.emit_mov_rm(register, state, GUEST_RSP, OpWidth::W64);
        }
    }

    /// The register with the guest RSP, if the current code can read it.
    pub(in super::super::super) fn stack_home(&self) -> Option<PhysReg> {
        let home = &self.host_operands.stack_home;
        let (register, _) = home.register?;
        home.is_usable.then_some(register)
    }

    /// The code of the instruction stores RSP from `value` and copies it.
    pub(in super::super::super) fn emit_stack_home_copy(&mut self, value: PhysReg) {
        let Some(home) = self.stack_home() else {
            return;
        };
        if home != value {
            X86Emitter::new(&mut self.code).emit_mov_rr(home, value, OpWidth::W64);
        }
        self.host_operands.stack_home.has_followed = true;
    }

    /// Add `change` to the guest RSP, whose size is `width`. `state` is the state
    /// pointer. Changes the flags of the host without a copy of RSP.
    pub(in super::super) fn emit_stack_change(
        &mut self,
        state: PhysReg,
        change: i64,
        width: OpWidth,
    ) {
        let near = DispSize::Auto;
        let home = self.stack_home();
        let mut emitter = X86Emitter::new(&mut self.code);
        match (home, i32::try_from(change)) {
            (Some(home), Ok(change)) => {
                emitter.emit_lea_disp_width(home, home, change, near, width);
                emitter.emit_mov_mr(state, GUEST_RSP, home, OpWidth::W64);
                self.emit_stack_home_copy(home);
            }
            _ => emitter.emit_alu_mi_disp(0, state, GUEST_RSP, near, change, width),
        }
    }
}
