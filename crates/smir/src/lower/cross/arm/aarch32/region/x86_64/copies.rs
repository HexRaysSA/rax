//! Copies of extension registers in XMM8-XMM15.
//!
//! The register file in memory is always current, since
//! [`Emitter::store_view`] stores a result at once. A copy saves the load
//! that would follow. The [`CopyState`] tracks which copies are valid.
//!
//! Operations compute in XMM0-XMM7. The few that need more registers call
//! [`Emitter::lose_copies`] before they use the others. A result always gets
//! a copy. A register that is only read gets one where a loop starts with it.
//!
//! Every function here finds the vector pointer in RCX, unless it says
//! otherwise. Core registers read the register file in memory.

use super::super::copies::{Access, View};
use super::super::copy_state::{CopyState, Fill, ServiceFills};
use super::super::emit::Label;
use super::Emitter;
use super::asm::{Cond, RAX, RCX, Reg, Rm, mem};
use super::sse::PackedShift;

/// The first host register for copies, and their number.
const FIRST: Reg = 8;
pub(super) const COUNT: usize = 8;

pub(super) type Copies = CopyState<COUNT>;

/// Selectors of a shuffle that move the upper doubleword to the lower one,
/// and a word to all places.
pub(super) const UPPER_DOUBLEWORD: u8 = 0b11_10_11_10;
const EVERY_WORD: u8 = 0b01_01_01_01;

fn register(slot: usize) -> Reg {
    FIRST + slot as Reg
}

/// The place of a register in memory.
fn location(view: View) -> Rm {
    mem(RCX, u32::from(view.first) * 4)
}

impl Emitter {
    /// The accesses since the last call.
    pub(super) fn take_accesses(&mut self) -> Vec<Access> {
        self.copies.take_accesses()
    }

    /// Where a scalar instruction finds the value of `view`: a copy, whose
    /// bits above it are undefined, or memory.
    pub(super) fn scalar_operand(&mut self, view: View) -> Rm {
        self.copies.note_read(view);
        match self.copies.holding(view) {
            Some(slot) => {
                self.copies.touch(slot);
                Rm::Reg(register(slot))
            }
            None => location(view),
        }
    }

    /// Loads `view` and clears the bits above it.
    pub(super) fn load_view(&mut self, xmm: Reg, view: View) {
        self.copies.note_read(view);
        let Some((slot, position)) = self.copy_with(view) else {
            self.load_from_memory(xmm, view);
            return;
        };
        let source = register(slot);
        let is_whole = self
            .copies
            .get(slot)
            .is_some_and(|copy| copy.view == view && copy.is_extended);
        match view.words {
            _ if is_whole => self.asm.mov_xmm(xmm, source),
            1 => self.asm.select_doubleword(xmm, source, position),
            _ if position == 0 => self.asm.movq_load(xmm, Rm::Reg(source)),
            _ => {
                self.asm.mov_xmm(xmm, source);
                self.asm.packed_shift(PackedShift::RightBytes, xmm, 8);
            }
        }
    }

    /// Loads `view`. The bits above it are undefined.
    pub(super) fn load_low(&mut self, xmm: Reg, view: View) {
        self.copies.note_read(view);
        match self.copy_with(view) {
            Some((slot, 0)) => self.asm.mov_xmm(xmm, register(slot)),
            Some((slot, position)) if view.words == 1 => {
                self.asm
                    .shuffle_words_32(xmm, register(slot), position * EVERY_WORD);
            }
            Some((slot, _)) => {
                self.asm
                    .shuffle_words_32(xmm, register(slot), UPPER_DOUBLEWORD);
            }
            None => self.load_from_memory(xmm, view),
        }
    }

    /// Copies a word of the D register `d` to all words of `xmm`.
    pub(super) fn load_every_word(&mut self, xmm: Reg, d: View, word: u8) {
        self.copies.note_read(d);
        let source = View {
            first: d.first + word,
            words: 1,
        };
        match self.copy_with(source) {
            Some((slot, position)) => {
                self.asm
                    .shuffle_words_32(xmm, register(slot), position * EVERY_WORD);
            }
            None => {
                self.load_from_memory(xmm, source);
                self.asm.shuffle_words_32(xmm, xmm, 0);
            }
        }
    }

    /// The slot with a copy that contains `view`, and the position of `view`
    /// in it in units of its size.
    fn copy_with(&mut self, view: View) -> Option<(usize, u8)> {
        let (slot, first) = match self.copies.holding(view) {
            Some(slot) => (slot, view.first),
            None => {
                let (slot, larger) = self.copies.containing(view)?;
                (slot, larger.first)
            }
        };
        self.copies.touch(slot);
        Some((slot, (view.first - first) / view.words))
    }

    /// Loads a register of 1, 2 or 4 words, extended by zeros.
    fn load_from_memory(&mut self, xmm: Reg, view: View) {
        match view.words {
            1 => self.asm.movd_to_xmm(xmm, location(view)),
            2 => self.asm.movq_load(xmm, location(view)),
            _ => self.asm.movups_load(xmm, location(view)),
        }
    }

    /// Stores the result of an instruction. `is_extended` tells whether the
    /// bits above the view are zero.
    pub(super) fn store_view(&mut self, view: View, xmm: Reg, is_extended: bool) {
        match view.words {
            1 => self.asm.movd_from_xmm(location(view), xmm),
            2 => self.asm.movq_store(location(view), xmm),
            _ => self.asm.movups_store(location(view), xmm),
        }
        let slot = self.copies.place_result(view, None);
        self.asm.mov_xmm(register(slot), xmm);
        self.copies.finish_result(slot, view, is_extended);
    }

    /// Stores one or two words from a core register.
    pub(super) fn store_view_from_core(&mut self, view: View, source: Reg) {
        let slot = self.copies.place_result(view, None);
        if view.words == 1 {
            self.asm.store(location(view), source);
            self.asm.movd_to_xmm(register(slot), Rm::Reg(source));
        } else {
            self.asm.store_64(location(view), source);
            self.asm.movq_to_xmm(register(slot), source);
        }
        self.copies.finish_result(slot, view, true);
    }

    /// Writes `1 << size` bytes at a byte offset of the register file from a
    /// core register, and into the copies of the register that has them.
    pub(super) fn store_element(&mut self, byte: u8, size: u8, source: Reg) {
        let destination = mem(RCX, u32::from(byte));
        match size {
            0 => self.asm.store_8(destination, source),
            1 => self.asm.store_16(destination, source),
            _ => self.asm.store(destination, source),
        }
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
            match size {
                0 => self.asm.insert_byte(register(slot), source, position),
                1 => self.asm.insert_word(register(slot), source, position),
                _ => {
                    self.asm
                        .insert_doubleword(register(slot), Rm::Reg(source), position);
                }
            }
        }
    }

    /// Ends the copies that share a word with `view`, which the code has
    /// written in memory only.
    pub(super) fn written(&mut self, view: View) {
        self.copies.written(view);
    }

    /// Ends all copies, because the code has called the runtime or is about
    /// to use XMM8-XMM15 for something else. Emits nothing.
    pub(super) fn lose_copies(&mut self) {
        self.copies.lose_all();
    }

    /// Emits the loads that a jump to `label` needs before it. They leave
    /// EFLAGS alone and change RCX.
    pub(super) fn provide_copies(&mut self, label: Label) {
        let fills = self.copies.provide(label);
        self.fill(&fills);
    }

    /// Emits the loads before the code at `label`, which has not been bound
    /// yet. They change RCX.
    pub(super) fn arrive_at_label(&mut self, label: Label, falls_through: bool) {
        let fills = self.copies.arrive(label, falls_through);
        self.fill(&fills);
    }

    fn fill(&mut self, fills: &[Fill]) {
        if fills.iter().any(|fill| fill.source.is_none()) {
            self.vector_pointer();
        }
        for fill in fills {
            match fill.source {
                Some(source) => self.asm.mov_xmm(register(fill.slot), register(source)),
                None => self.load_from_memory(register(fill.slot), fill.view),
            }
        }
    }

    /// Emits the code after a service call. Bit 1 of the reply in EAX
    /// distinguishes RETRY from CONTINUE. Changes RCX.
    pub(super) fn reload_after_service(&mut self, retry: Label, resume: Label) {
        let ServiceFills {
            shared,
            retry: at_retry,
            resume: at_resume,
        } = self.copies.after_service(retry, resume);
        self.fill(&shared);
        self.asm.test_imm_8(Rm::Reg(RAX), 2);
        if at_retry.is_empty() {
            self.asm.jcc(Cond::NotEqual, retry);
        } else {
            let continues = self.asm.new_label();
            self.asm.jcc(Cond::Equal, continues);
            self.fill(&at_retry);
            self.asm.jmp(retry);
            self.asm.bind(continues);
        }
        self.fill(&at_resume);
        self.asm.jmp(resume);
    }
}
