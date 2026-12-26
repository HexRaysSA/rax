//! Copies of extension registers in V16-V31.
//!
//! The register file in memory is always current, since [`Emitter::result`]
//! stores a result at once. A copy saves the load that would follow. The
//! [`CopyState`] tracks which copies are valid.
//!
//! An operation reads its operands from the registers that
//! [`Emitter::operand`] names and leaves its result in one of V0-V7, or in
//! the register that [`Emitter::update`] names if it also reads the old
//! value.

use super::asm::{Reg, Transfer};
use super::{Emitter, VECTOR};
use crate::lower::cross::arm::aarch32::region::copies::{Access, View};
use crate::lower::cross::arm::aarch32::region::copy_state::{CopyState, Fill, ServiceFills};
use crate::lower::cross::arm::aarch32::region::emit::Label;

/// The first host register for copies, and their number.
const FIRST: Reg = 16;
pub(super) const COUNT: usize = 16;

pub(super) type Copies = CopyState<COUNT>;

/// ORR (vector) of a register with itself, for 8 and 16 bytes.
const MOVE_D: u32 = 0x0ea0_1c00;
const MOVE_Q: u32 = 0x4ea0_1c00;

fn register(slot: usize) -> Reg {
    FIRST + slot as Reg
}

/// The load and the store of a register.
fn transfers(view: View) -> (Transfer, Transfer) {
    match view.words {
        1 => (Transfer::LdrS, Transfer::StrS),
        2 => (Transfer::LdrD, Transfer::StrD),
        _ => (Transfer::LdrQ, Transfer::StrQ),
    }
}

/// The field that selects an element of `1 << size` bytes.
fn element(size: u8, index: u8) -> u32 {
    (u32::from(index) << 1 | 1) << size << 16
}

impl Emitter {
    /// Starts an instruction, whose operands can use any host register.
    pub(super) fn begin_operands(&mut self) {
        self.copies.begin_operands();
    }

    /// The accesses since the last call.
    pub(super) fn take_accesses(&mut self) -> Vec<Access> {
        self.copies.take_accesses()
    }

    /// A host register with the value of `view`. The bits above it are
    /// undefined, and the code must not change the register.
    pub(super) fn operand(&mut self, view: View) -> Reg {
        self.copies.note_read(view);
        let slot = match self.copies.holding(view) {
            Some(slot) => slot,
            None => {
                let slot = self.copies.allocate(view);
                self.fetch(register(slot), view);
                self.copies.loaded(slot, view);
                slot
            }
        };
        self.copies.hold(slot);
        register(slot)
    }

    /// Like [`Self::operand`], but loads a register without a copy into
    /// `scratch`. For values that later code is not likely to use.
    pub(super) fn operand_once(&mut self, scratch: Reg, view: View) -> Reg {
        self.copies.note_read(view);
        if let Some(slot) = self.copies.holding(view) {
            self.copies.hold(slot);
            return register(slot);
        }
        self.fetch(scratch, view);
        scratch
    }

    /// Copies `view` to `vt` and clears the bits above it.
    pub(super) fn load_operand(&mut self, vt: Reg, view: View) {
        self.copies.note_read(view);
        let Some(slot) = self.copies.holding(view) else {
            self.fetch(vt, view);
            return;
        };
        self.copies.touch(slot);
        let is_whole = self
            .copies
            .get(slot)
            .is_some_and(|copy| copy.view == view && copy.is_extended);
        match view.words {
            _ if is_whole => self.move_register(MOVE_Q, vt, register(slot)),
            1 => self.duplicate_scalar(vt, register(slot), 2, 0),
            _ => self.move_register(MOVE_D, vt, register(slot)),
        }
    }

    /// A host register with the value of `view`, which the code replaces by
    /// the result. [`Self::result`] has to follow.
    pub(super) fn update(&mut self, view: View) -> Reg {
        let slot = match self.copies.exactly(view) {
            Some(slot) => {
                self.copies.note_read(view);
                slot
            }
            None => {
                let slot = self.copies.allocate(view);
                self.load_operand(register(slot), view);
                self.copies.loaded(slot, view);
                slot
            }
        };
        self.copies.hold(slot);
        register(slot)
    }

    /// Stores the result of an instruction, whose upper bits are zero.
    pub(super) fn result(&mut self, vt: Reg, view: View) {
        self.finish_result(vt, view, true);
    }

    /// Stores a result whose bits above the view are undefined.
    pub(super) fn result_with_garbage(&mut self, vt: Reg, view: View) {
        self.finish_result(vt, view, false);
    }

    fn finish_result(&mut self, vt: Reg, view: View, is_extended: bool) {
        let (_, store) = transfers(view);
        self.store_view(store, vt, view);
        let updated = usize::from(vt.wrapping_sub(FIRST));
        let updated = (updated < COUNT).then_some(updated);
        let slot = self.copies.place_result(view, updated);
        if register(slot) != vt {
            self.move_register(MOVE_Q, register(slot), vt);
        }
        self.copies.finish_result(slot, view, is_extended);
    }

    /// Stores one or two words from a core register.
    pub(super) fn result_from_core(&mut self, rt: Reg, view: View) {
        const FMOV_S: u32 = 0x1e27_0000;
        const FMOV_D: u32 = 0x9e67_0000;
        let (store, copy) = if view.words == 1 {
            (Transfer::Str, FMOV_S)
        } else {
            (Transfer::StrX, FMOV_D)
        };
        self.store_view(store, rt, view);
        let slot = self.copies.place_result(view, None);
        self.asm
            .word(copy | u32::from(rt) << 5 | u32::from(register(slot)));
        self.copies.finish_result(slot, view, true);
    }

    /// Ends the copies that share a word with `view`, which the code has
    /// written in memory only.
    pub(super) fn written(&mut self, view: View) {
        self.copies.written(view);
    }

    /// Copies `1 << size` bytes at a byte offset of the register file to a
    /// core register.
    pub(super) fn element_to_core(&mut self, rt: Reg, byte: u8, size: u8, signed: bool) {
        const UMOV: u32 = 0x0e00_3c00;
        const SMOV: u32 = 0x0e00_2c00;
        let word = View::word_at(byte);
        self.copies.note_read(word);
        if let Some((slot, view)) = self.copies.containing(word) {
            self.copies.touch(slot);
            let position = (byte - view.first * 4) >> size;
            let op = if signed { SMOV } else { UMOV };
            self.asm.word(
                op | element(size, position) | u32::from(register(slot)) << 5 | u32::from(rt),
            );
            return;
        }
        let load = match (size, signed) {
            (0, false) => Transfer::Ldrb,
            (0, true) => Transfer::LdrsbW,
            (1, false) => Transfer::Ldrh,
            (1, true) => Transfer::LdrshW,
            _ => Transfer::Ldr,
        };
        self.asm.transfer(load, rt, VECTOR, u32::from(byte));
    }

    /// Copies two words to a 64-bit core register.
    pub(super) fn doubleword_to_core(&mut self, rt: Reg, view: View) {
        const FMOV_X: u32 = 0x9e66_0000;
        self.copies.note_read(view);
        if let Some(slot) = self.copies.holding(view) {
            self.copies.touch(slot);
            self.asm
                .word(FMOV_X | u32::from(register(slot)) << 5 | u32::from(rt));
            return;
        }
        self.store_view(Transfer::LdrX, rt, view);
    }

    /// Writes `1 << size` bytes at a byte offset of the register file from a
    /// core register, and into the copies of the register that has them.
    pub(super) fn element_from_core(&mut self, rt: Reg, byte: u8, size: u8) {
        const INS: u32 = 0x4e00_1c00;
        let store = match size {
            0 => Transfer::Strb,
            1 => Transfer::Strh,
            _ => Transfer::Str,
        };
        self.asm.transfer(store, rt, VECTOR, u32::from(byte));
        let word = View::word_at(byte);
        for slot in 0..COUNT {
            let Some(copy) = self
                .copies
                .get(slot)
                .filter(|copy| copy.view.contains(word))
            else {
                continue;
            };
            let position = (byte - copy.view.first * 4) >> size;
            self.asm.word(
                INS | element(size, position) | u32::from(rt) << 5 | u32::from(register(slot)),
            );
        }
    }

    /// Loads a register that has no copy of its own.
    fn fetch(&mut self, vt: Reg, view: View) {
        if let Some((slot, larger)) = self.copies.containing(view)
            && view.words < 4
        {
            self.copies.touch(slot);
            let size = 1 + view.words;
            let position = (view.first - larger.first) / view.words;
            self.duplicate_scalar(vt, register(slot), size, position);
            return;
        }
        let (load, _) = transfers(view);
        self.store_view(load, vt, view);
    }

    /// A transfer between a register and the place of `view` in memory.
    fn store_view(&mut self, op: Transfer, rt: Reg, view: View) {
        self.asm
            .transfer_near(op, rt, VECTOR, u32::from(view.first) * 4);
    }

    fn move_register(&mut self, op: u32, vd: Reg, vn: Reg) {
        let vn = u32::from(vn);
        self.asm.word(op | vn << 16 | vn << 5 | u32::from(vd));
    }

    /// DUP (element, scalar) of an element of `1 << size` bytes.
    fn duplicate_scalar(&mut self, vd: Reg, vn: Reg, size: u8, index: u8) {
        const DUP: u32 = 0x5e00_0400;
        self.asm
            .word(DUP | element(size, index) | u32::from(vn) << 5 | u32::from(vd));
    }

    /// Ends all copies, because the code has called the runtime.
    pub(super) fn lose_copies(&mut self) {
        self.copies.lose_all();
    }

    /// Emits the loads that a jump to `label` needs before it.
    pub(super) fn provide_copies(&mut self, label: Label) {
        let fills = self.copies.provide(label);
        self.fill(&fills);
    }

    /// Starts the code at `label`, which has not been bound yet.
    pub(super) fn arrive_at_label(&mut self, label: Label, falls_through: bool) {
        let fills = self.copies.arrive(label, falls_through);
        self.fill(&fills);
    }

    fn fill(&mut self, fills: &[Fill]) {
        for fill in fills {
            match fill.source {
                Some(source) => self.move_register(MOVE_Q, register(fill.slot), register(source)),
                None => {
                    let (load, _) = transfers(fill.view);
                    self.store_view(load, register(fill.slot), fill.view);
                }
            }
        }
    }

    /// Emits the code after a service call. Bit 1 of the reply in `reply`
    /// distinguishes RETRY from CONTINUE.
    pub(super) fn reload_after_service(&mut self, reply: Reg, retry: Label, resume: Label) {
        let ServiceFills {
            shared,
            retry: at_retry,
            resume: at_resume,
        } = self.copies.after_service(retry, resume);
        self.fill(&shared);
        let continues = self.asm.new_label();
        self.asm.tbz(reply, 1, continues);
        self.fill(&at_retry);
        self.asm.b(retry);
        self.asm.bind(continues);
        self.fill(&at_resume);
        self.asm.b(resume);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Expected words are from `llvm-mc -triple=aarch64`.
    #[test]
    fn encodings_match_the_reference_assembler() {
        for (word, expected) in [
            // mov v16.16b, v3.16b
            (MOVE_Q | 3 << 16 | 3 << 5 | 16, 0x4ea3_1c70),
            // mov v16.8b, v3.8b
            (MOVE_D | 3 << 16 | 3 << 5 | 16, 0x0ea3_1c70),
            // mov s1, v20.s[3]
            (0x5e00_0400 | element(2, 3) | 20 << 5 | 1, 0x5e1c_0681),
            // mov d1, v20.d[1]
            (0x5e00_0400 | element(3, 1) | 20 << 5 | 1, 0x5e18_0681),
            // umov w5, v31.b[9]
            (0x0e00_3c00 | element(0, 9) | 31 << 5 | 5, 0x0e13_3fe5),
            // smov w5, v31.h[2]
            (0x0e00_2c00 | element(1, 2) | 31 << 5 | 5, 0x0e0a_2fe5),
            // mov v17.s[1], w9
            (0x4e00_1c00 | element(2, 1) | 9 << 5 | 17, 0x4e0c_1d31),
        ] {
            assert_eq!(word, expected, "{word:#010x}");
        }
    }
}
