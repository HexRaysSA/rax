//! Jumps to guest addresses through the jump cache.
//!
//! The [target](crate::abi::aarch32::region::a32_jump_target) is in RAX. Its
//! lower half selects the entry, and the entry has all of it. The code uses RCX.

use super::super::emit::Label;
use super::asm::{Arith, Assembler, Cond, RAX, RCX, Rm, ShiftOp, mem};
use super::state;
use crate::abi::aarch32::region::{
    A32_FAR_JUMP_ENTRIES, A32_FAR_JUMP_FOLD, A32_JUMP_ENTRIES, A32_JUMP_FOLD, A32_JUMP_SHIFT,
    A32NativeState,
};

/// Goes on at the target if the first part of the jump cache has it, and jumps
/// to `miss` otherwise.
pub(super) fn jump_near(asm: &mut Assembler, miss: Label) {
    jump_to_entry(asm, A32_JUMP_FOLD, A32_JUMP_ENTRIES, 0, miss);
}

/// The same for the second part, which has targets that others have replaced in
/// the first one.
pub(super) fn jump_far(asm: &mut Assembler, miss: Label) {
    jump_to_entry(
        asm,
        A32_FAR_JUMP_FOLD,
        A32_FAR_JUMP_ENTRIES,
        A32_JUMP_ENTRIES,
        miss,
    );
}

/// Jumps to the code for the target if it is in the part of the jump cache
/// that starts at the entry `first`, and to `miss` otherwise.
fn jump_to_entry(asm: &mut Assembler, fold: u32, entries: usize, first: usize, miss: Label) {
    let code = find_entry(asm, fold, entries, first, miss);
    asm.jmp_indirect(code);
}

/// Returns where the code for the target is in the first part of the jump cache. Jumps to
/// `miss` if it is not there.
pub(super) fn find_near(asm: &mut Assembler, miss: Label) -> Rm {
    find_entry(asm, A32_JUMP_FOLD, A32_JUMP_ENTRIES, 0, miss)
}

fn find_entry(asm: &mut Assembler, fold: u32, entries: usize, first: usize, miss: Label) -> Rm {
    const SLOT: Rm = Rm::Reg(RCX);
    let part = first as u32 * 16;
    asm.mov(RCX, Rm::Reg(RAX));
    asm.shift_imm(ShiftOp::Shr, SLOT, fold as u8);
    asm.arith(Arith::Xor, RCX, Rm::Reg(RAX));
    asm.shift_imm(ShiftOp::Shr, SLOT, A32_JUMP_SHIFT as u8);
    asm.arith_imm(Arith::And, SLOT, entries as u32 - 1);
    asm.shift_imm(ShiftOp::Shl, SLOT, 4);
    asm.arith_64(Arith::Add, RCX, state(A32NativeState::JUMP_TABLE_OFFSET));
    asm.cmp_mem_64(mem(RCX, part), RAX);
    asm.jcc(Cond::NotEqual, miss);
    mem(RCX, part + 8)
}
