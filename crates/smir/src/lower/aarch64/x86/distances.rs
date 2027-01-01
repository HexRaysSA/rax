//! Loads with the host address that the last accesses let expect.
//!
//! The entry of the fast TLB has the distance between the guest and the host
//! address of a page. A load that waits for its entry completes about 7 cycles
//! later than one with a known address on an Apple M4. That matters where the
//! value decides a branch, because the host learns that much later that it has
//! guessed the wrong direction. Most loads know the distance from their
//! [recent page](super::recent_pages). One that seldom finds its page there uses the
//! distance in [`Aarch64GuestRegs::distances`] that belongs to its base register,
//! and compares it with the entry while the load is under way.
//!
//! The comparison precedes the load in the program. So a wrong distance has no
//! effect: the code out of line replaces it before the load. It counts these
//! cases in [`X86A64ExtState::distance_mistakes`], and the runtime gives up
//! [`X86A64RegionOptions::expects_distances`] if there are many.
//!
//! Accesses through RSP and RBP seldom decide a branch that is hard to guess.
//! They wait for their entry like all other accesses.
//!
//! [`X86A64RegionOptions::expects_distances`]: super::X86A64RegionOptions::expects_distances

use crate::abi::aarch64::Aarch64GuestRegs;
use crate::abi::aarch64::x86_guest::X86A64ExtState;

use super::asm::Label;
use super::entry::extension;
use super::memory::EffectiveAddress;
use super::{ColdKind, RegionEmitter, S1, S2, STATE};

/// Encodings of RSP and RBP.
const FRAME_REGISTERS: [u8; 2] = [4, 5];

impl RegionEmitter<'_> {
    /// Offset in the state of the distance that a load from `address` expects, if
    /// the instruction decides a branch.
    pub(super) fn expected_distance(&self, address: &EffectiveAddress) -> Option<usize> {
        let block = self.insn.block?;
        let register = address.object_register()?;
        if !self.deciding.contains(&block) || FRAME_REGISTERS.contains(&register) {
            return None;
        }
        let number = usize::from(register) % Aarch64GuestRegs::DISTANCES;
        Some(Aarch64GuestRegs::DISTANCES_OFFSET as usize + 8 * number)
    }

    /// Replace the distance in `S2`, which comes from the entry, by the expected
    /// one from `slot`. Writes `S1`.
    pub(super) fn emit_expected_distance(&mut self, slot: usize) {
        self.asm.ldr(3, S1, STATE, slot);
        self.asm.eor(true, S2, S2, S1);
        let resume = self.asm.label();
        let other = self.cold_stub(ColdKind::OtherDistance {
            slot,
            pointer: None,
            resume,
        });
        self.asm.cbnz(true, S2, other);
        self.asm.mov(true, S2, S1);
        self.asm.bind(resume);
    }

    /// Correct `pointer`, the sum of a guest address and the expected distance from
    /// `slot`, unless `S2` is 0. This is the difference of that distance and the
    /// one of the entry, an exclusive OR. The scratch registers are free
    /// afterwards.
    pub(super) fn emit_distance_test(&mut self, slot: usize, pointer: u8) {
        let resume = self.asm.label();
        let other = self.cold_stub(ColdKind::OtherDistance {
            slot,
            pointer: Some(pointer),
            resume,
        });
        self.asm.cbnz(true, S2, other);
        self.asm.bind(resume);
    }

    /// The entry has another distance than the expected one from `slot`. `S2` has
    /// their difference, an exclusive OR, and gets the distance of the entry.
    pub(super) fn emit_other_distance(&mut self, slot: usize, pointer: Option<u8>, resume: Label) {
        let asm = &mut self.asm;
        asm.ldr(3, S1, STATE, slot);
        asm.eor(true, S2, S2, S1);
        asm.str(3, S2, STATE, slot);
        if let Some(pointer) = pointer {
            asm.sub(true, pointer, pointer, S1);
            asm.add(true, pointer, pointer, S2);
        }

        let mistakes = extension(X86A64ExtState::DISTANCE_MISTAKES_OFFSET);
        asm.ldr(3, S1, STATE, mistakes);
        asm.add_imm(true, S1, S1, 1, S1);
        asm.str(3, S1, STATE, mistakes);
        asm.b(resume);
    }
}
