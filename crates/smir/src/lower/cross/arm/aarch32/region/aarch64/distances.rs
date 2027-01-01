//! Loads with the host address that the last ones let expect.
//!
//! A [load that decides a branch](super::super::deciding_loads) takes the distance
//! between guest and host addresses from [`A32NativeState::distances`] and compares
//! it with the one in the translation table, so that the host can start the load
//! before it has the entry of the table. The comparison precedes the load, so a wrong
//! distance has no effect. Code out of line replaces it.

use super::super::emit::Label;
use super::asm::{Reg, Shift, Shifted, Transfer};
use super::{Emitter, STATE, Stub, T0, T2, T3};
use crate::abi::aarch32::region::A32NativeState;

/// A load that found another distance than it expected.
pub(super) struct OtherDistance {
    entry: Label,
    resume: Label,
    /// The offset of the distance in the state.
    slot: u32,
}

impl Emitter {
    /// Replaces the distance that [`Self::probe`] has found in [`T2`] by the expected
    /// one with the given number, if there is one. Returns its register. Uses
    /// [`T0`] and [`T3`].
    pub(super) fn expect_distance(&mut self, number: Option<usize>) -> Reg {
        let Some(number) = number else {
            return T2;
        };
        let slot = A32NativeState::DISTANCES_OFFSET + 8 * number as u32;
        let entry = self.asm.new_label();
        let resume = self.asm.new_label();
        self.asm.transfer(Transfer::LdrX, T0, STATE, slot);
        self.asm.shifted_x(Shifted::Eor, T3, T2, T0, Shift::Lsl, 0);
        self.asm.cbnz_x(T3, entry);
        self.asm.bind(resume);
        self.push_stub(Stub::OtherDistance(OtherDistance {
            entry,
            resume,
            slot,
        }));
        T0
    }

    /// Emits the code out of line for another distance.
    pub(super) fn replace_distance(&mut self, other: OtherDistance) {
        self.asm.bind(other.entry);
        self.asm.mov_x(T0, T2);
        self.asm.transfer(Transfer::StrX, T2, STATE, other.slot);
        self.asm.b(other.resume);
    }
}
