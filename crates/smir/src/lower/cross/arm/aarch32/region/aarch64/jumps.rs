//! Jumps to guest addresses through the jump cache.
//!
//! The [target](crate::abi::aarch32::region::a32_jump_target) is in [`T1`]. Its
//! lower half selects the entry, and the entry has all of it.

use super::super::emit::Label;
use super::asm::{AddImmediate, Assembler, Pair, Shift, Shifted};
use super::{JUMP_TABLE, T0, T1, T2};
use crate::abi::aarch32::region::{
    A32_FAR_JUMP_ENTRIES, A32_FAR_JUMP_FOLD, A32_JUMP_ENTRIES, A32_JUMP_FOLD, A32_JUMP_SHIFT,
};

/// Jumps to the code in [`T2`] if the jump cache entry in [`T0`] is for the
/// target, and to `miss` otherwise.
pub(super) fn jump_to_match(asm: &mut Assembler, miss: Label) {
    asm.shifted_x(Shifted::Sub, T0, T0, T1, Shift::Lsl, 0);
    asm.cbnz_x(T0, miss);
    asm.br(T2);
}

/// Goes on at the target if the first part of the jump cache has it, and jumps
/// to `miss` otherwise.
pub(super) fn jump_near(asm: &mut Assembler, miss: Label) {
    load_entry(asm, A32_JUMP_FOLD, A32_JUMP_ENTRIES, 0);
    jump_to_match(asm, miss);
}

/// The same for the second part, which has targets that others have replaced in
/// the first one.
pub(super) fn jump_far(asm: &mut Assembler, miss: Label) {
    load_entry(
        asm,
        A32_FAR_JUMP_FOLD,
        A32_FAR_JUMP_ENTRIES,
        A32_JUMP_ENTRIES,
    );
    jump_to_match(asm, miss);
}

/// Loads the entry for the target from the part of the jump cache that starts
/// at the entry `first`. The address of the entry goes to [`T0`] and the code
/// to [`T2`].
fn load_entry(asm: &mut Assembler, fold: u32, entries: usize, first: usize) {
    asm.shifted(Shifted::Eor, T2, T1, T1, Shift::Lsr, fold as u8);
    asm.ubfx(T2, T2, A32_JUMP_SHIFT, entries.ilog2());
    if first != 0 {
        asm.add_immediate(AddImmediate::Add, T2, T2, first as u32);
    }
    asm.shifted_x(Shifted::Add, T2, JUMP_TABLE, T2, Shift::Lsl, 4);
    asm.pair(Pair::LdpX, T0, T2, T2, 0);
}
