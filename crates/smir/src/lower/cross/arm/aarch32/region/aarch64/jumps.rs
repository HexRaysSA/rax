//! Jumps to guest addresses through the jump cache.
//!
//! The [target](crate::abi::aarch32::region::a32_jump_target) is in [`T1`]. Its
//! lower half selects the entry, and the entry has all of it.

use super::super::calls::Flow;
use super::super::emit::Label;
use super::asm::{AddImmediate, Assembler, Pair, Shift, Shifted};
use super::{Emitter, JUMP_TABLE, Stub, T0, T1, T2};
use crate::abi::aarch32::region::{
    A32_FAR_JUMP_ENTRIES, A32_FAR_JUMP_FOLD, A32_JUMP_ENTRIES, A32_JUMP_FOLD, A32_JUMP_SHIFT,
    A32_SITE_FIND,
};

/// Goes on at the target if the first part of the jump cache has it, and jumps
/// to `miss` otherwise.
pub(super) fn jump_near(asm: &mut Assembler, miss: Label) {
    load_near_entry(asm);
    compare_target(asm, miss);
    asm.br(T2);
}

/// The same for the second part, which has targets that others have replaced in
/// the first one.
pub(super) fn jump_far(asm: &mut Assembler, miss: Label) {
    load_far_entry(asm);
    compare_target(asm, miss);
    asm.br(T2);
}

fn load_near_entry(asm: &mut Assembler) {
    load_entry(asm, A32_JUMP_FOLD, A32_JUMP_ENTRIES, 0);
}

fn load_far_entry(asm: &mut Assembler) {
    load_entry(
        asm,
        A32_FAR_JUMP_FOLD,
        A32_FAR_JUMP_ENTRIES,
        A32_JUMP_ENTRIES,
    );
}

/// Jumps to `miss` unless the jump cache entry in [`T0`] is for the target.
fn compare_target(asm: &mut Assembler, miss: Label) {
    asm.shifted_x(Shifted::Sub, T0, T0, T1, Shift::Lsl, 0);
    asm.cbnz_x(T0, miss);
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

impl Emitter {
    /// Goes on at the target.
    pub(super) fn leave_to_target(&mut self, flow: Flow) {
        load_near_entry(&mut self.asm);
        self.leave_to_entry(flow);
    }

    /// Goes on at the target, whose entry in the first part of the jump cache is in
    /// [`T0`] and [`T2`].
    ///
    /// The second part of the jump cache has to keep the calls and returns of the
    /// host in pairs as well. A new target, which only the runtime knows, does not.
    pub(super) fn leave_to_entry(&mut self, flow: Flow) {
        match flow {
            Flow::Jump => {
                compare_target(&mut self.asm, self.miss);
                self.asm.br(T2);
            }
            Flow::Return => {
                let miss = self.asm.new_label();
                let miss = *self.return_miss.get_or_insert(miss);
                compare_target(&mut self.asm, miss);
                self.asm.ret_to(T2);
            }
            Flow::Call => {
                let entry = self.asm.new_label();
                let call = self.asm.new_label();
                compare_target(&mut self.asm, entry);
                self.asm.bind(call);
                self.asm.blr(T2);
                self.push_stub(Stub::FarCall { entry, call });
            }
        }
        self.falls_through = false;
    }

    /// The rest of a call whose target is not in the first part of the jump cache.
    /// The code at the return address follows `call`.
    pub(super) fn call_far(&mut self, entry: Label, call: Label) {
        self.asm.bind(entry);
        load_far_entry(&mut self.asm);
        compare_target(&mut self.asm, self.miss);
        self.asm.b(call);
    }

    /// The code for targets that are not in the first part of the jump cache.
    pub(super) fn find_target(&mut self) {
        let unknown = self.asm.new_label();
        if let Some(miss) = self.return_miss {
            self.asm.bind(miss);
            load_far_entry(&mut self.asm);
            compare_target(&mut self.asm, unknown);
            self.asm.ret_to(T2);
        }
        self.asm.bind(self.miss);
        jump_far(&mut self.asm, unknown);
        self.asm.bind(unknown);
        self.call_service(A32_SITE_FIND);
    }
}
