//! Copies of extension registers in XMM8-XMM15.
//!
//! [`Emitter::store_view`] keeps a result in such a register alone. The
//! [`CopyState`] tracks which copies are valid and which of them the register
//! file in memory does not have yet. Everything that leaves the main path, calls
//! the runtime or reads the register file itself stores those first.
//!
//! Operations compute in XMM0-XMM7. The few that need more registers call
//! [`Emitter::lose_copies`] before they use the others. A result always gets
//! a copy. A register that is only read gets one where a loop starts with it.
//!
//! Every function here can load the vector pointer into RCX, for which
//! [`Emitter::vector_pointer`] has to reserve it.

use super::super::copies::{Access, HostCopies, View};
use super::super::copy_state::{Arrival, CopyState, Fill, ServiceFills, Store, Transition};
use super::super::emit::Label;
use super::asm::{Cond, RAX, Reg, Rm};
use super::sse::{Packed, PackedShift};
use super::{Emitter, Stub};

/// The first host register for copies, and their number.
const FIRST: Reg = 8;
const COUNT: usize = 8;

pub(super) const HOST: HostCopies = HostCopies {
    slots: COUNT,
    delays_stores: true,
};

pub(super) type Copies = CopyState<COUNT>;

/// Selectors of a shuffle that move the upper doubleword to the lower one,
/// and a word to all places.
pub(super) const UPPER_DOUBLEWORD: u8 = 0b11_10_11_10;
const EVERY_WORD: u8 = 0b01_01_01_01;

fn register(slot: usize) -> Reg {
    FIRST + slot as Reg
}

impl Emitter {
    /// The place of a register in memory.
    fn location(&mut self, view: View) -> Rm {
        self.in_file(u32::from(view.first) * 4)
    }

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
            None => self.place(view),
        }
    }

    /// The place of `view` in memory, which has its current value.
    pub(super) fn place(&mut self, view: View) -> Rm {
        let stores = self.copies.settle(view);
        self.store_copies(&stores);
        self.location(view)
    }

    /// Loads `view` and clears the bits above it.
    pub(super) fn load_view(&mut self, xmm: Reg, view: View) {
        self.copies.note_read(view);
        let Some((slot, position)) = self.copy_with(view) else {
            self.fetch(xmm, view);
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
            None => self.fetch(xmm, view),
        }
    }

    /// A register with the value of `view`, which the code must not change:
    /// a copy that starts with it, or `xmm`. The bits above it are undefined.
    pub(super) fn low_operand(&mut self, xmm: Reg, view: View) -> Reg {
        if let Some(slot) = self.copies.holding(view) {
            self.copies.note_read(view);
            self.copies.touch(slot);
            return register(slot);
        }
        self.load_low(xmm, view);
        xmm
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
                self.fetch(xmm, source);
                self.asm.shuffle_words_32(xmm, xmm, 0);
            }
        }
    }

    /// Loads `1 << size` bytes at a byte offset of the register file into a
    /// core register and extends them.
    pub(super) fn load_element(&mut self, rd: Reg, byte: u8, size: u8, signed: bool) {
        let word = View::word_at(byte);
        self.copies.note_read(word);
        let value = Rm::Reg(rd);
        let source = match self.copy_with(word) {
            Some((slot, position)) => {
                let xmm = register(slot);
                let position = position << (2 - size) | (byte & 3) >> size;
                match size {
                    // These two clear the other bits.
                    0 => self.asm.extract_byte(rd, xmm, position),
                    1 => self.asm.extract_word(rd, xmm, position),
                    _ if position == 0 => self.asm.movd_from_xmm(value, xmm),
                    _ => self.asm.extract_doubleword(value, xmm, position),
                }
                if size == 2 || !signed {
                    return;
                }
                value
            }
            None => {
                self.place(word);
                self.in_file(u32::from(byte))
            }
        };
        match (size, signed) {
            (0, false) => self.asm.zero_extend_8(rd, source),
            (0, true) => self.asm.sign_extend_8(rd, source),
            (1, false) => self.asm.zero_extend_16(rd, source),
            (1, true) => self.asm.sign_extend_16(rd, source),
            _ => self.asm.mov(rd, source),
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

    /// Loads a register that has no copy of its own, extended by zeros.
    fn fetch(&mut self, xmm: Reg, view: View) {
        if let Some((lower, upper)) = view.halves()
            && let Some(lower) = self.copies.holding(lower)
            && let Some(upper) = self.copies.holding(upper)
        {
            self.copies.touch(lower);
            self.copies.touch(upper);
            self.asm.mov_xmm(xmm, register(lower));
            if view.words == 4 {
                self.asm
                    .packed(Packed::UnpackLowQwords, xmm, register(upper));
            } else {
                self.asm
                    .packed(Packed::UnpackLowDwords, xmm, register(upper));
                self.asm.movq_load(xmm, Rm::Reg(xmm));
            }
            return;
        }
        self.place(view);
        self.load_from_memory(xmm, view);
    }

    /// Loads a register of 1, 2 or 4 words, extended by zeros.
    fn load_from_memory(&mut self, xmm: Reg, view: View) {
        let source = self.location(view);
        match view.words {
            1 => self.asm.movd_to_xmm(xmm, source),
            2 => self.asm.movq_load(xmm, source),
            _ => self.asm.movups_load(xmm, source),
        }
    }

    /// Keeps the result of an instruction. `is_extended` tells whether the
    /// bits above the view are zero.
    pub(super) fn store_view(&mut self, view: View, xmm: Reg, is_extended: bool) {
        let slot = self.place_of_result(view);
        self.asm.mov_xmm(register(slot), xmm);
        self.copies.finish_result(slot, view, is_extended, true);
    }

    /// Writes one or two words from a core register.
    pub(super) fn store_view_from_core(&mut self, view: View, source: Reg) {
        let slot = self.place_of_result(view);
        if view.words == 1 {
            self.asm.movd_to_xmm(register(slot), Rm::Reg(source));
        } else {
            self.asm.movq_to_xmm(register(slot), source);
        }
        self.copies.finish_result(slot, view, true, true);
    }

    fn place_of_result(&mut self, view: View) -> usize {
        self.begin_write(view);
        let (slot, store) = self.copies.place_result(view, None);
        self.store_copies(store.as_slice());
        slot
    }

    /// Writes `1 << size` bytes at a byte offset of the register file from a
    /// core register: into the copies of the register that has them, or into
    /// memory.
    pub(super) fn store_element(&mut self, byte: u8, size: u8, source: Reg) {
        let slots = self.copies.update(View::word_at(byte));
        if slots.is_empty() {
            let destination = self.in_file(u32::from(byte));
            match size {
                0 => self.asm.store_8(destination, source),
                1 => self.asm.store_16(destination, source),
                _ => self.asm.store(destination, source),
            }
        }
        for slot in slots {
            let Some(copy) = self.copies.get(slot) else {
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

    /// Prepares a write of `view` in memory only. [`Self::written`] has to
    /// follow.
    pub(super) fn begin_write(&mut self, view: View) {
        let stores = self.copies.make_room(view);
        self.store_copies(&stores);
    }

    /// Ends the copies that share a word with `view`, which the code has
    /// written in memory only.
    pub(super) fn written(&mut self, view: View) {
        self.copies.written(view);
    }

    /// Has the register file in memory show the values of all registers.
    /// Leaves EFLAGS alone and changes RCX.
    pub(super) fn settle_all(&mut self) {
        let stores = self.copies.settle_all();
        self.change_copies(&stores.into());
    }

    /// Ends all copies, because the code has called the runtime or is about
    /// to use XMM8-XMM15 for something else.
    pub(super) fn lose_copies(&mut self) {
        self.settle_all();
        self.copies.lose_all();
    }

    /// The label for a jump to `label` from here. The code that it needs comes
    /// before it, leaves EFLAGS alone and changes RCX.
    pub(super) fn provide_copies(&mut self, label: Label) -> Label {
        if self.copies.is_undecided(label) {
            let jump = self.asm.new_label();
            self.copies.note_jump(label, jump);
            return jump;
        }
        self.provide_copies_for_all(label);
        label
    }

    /// Like [`Self::provide_copies`] for a jump that depends on a condition.
    /// Unless it is likely, the code that it needs is on its own way.
    pub(super) fn provide_copies_aside(&mut self, label: Label) -> Label {
        if self.copies.is_undecided(label) || self.copies.is_likely(label) {
            return self.provide_copies(label);
        }
        let transition = self.copies.provide_aside(label);
        if transition.is_empty() {
            return label;
        }
        self.detour(label, transition)
    }

    /// Emits what jumps from here to `label` need before them. They go straight
    /// to the label.
    pub(super) fn provide_copies_for_all(&mut self, label: Label) {
        let transition = self.copies.provide(label);
        self.change_copies(&transition);
    }

    /// The label for jumps from here to `label`, the code of which has no
    /// copies.
    pub(super) fn provide_no_copies(&mut self, label: Label) -> Label {
        self.copies.provide_nothing(label);
        let stores = self.copies.ahead();
        if stores.is_empty() {
            return label;
        }
        self.detour(label, stores.into())
    }

    /// A label for out-of-line code that changes the copies and goes on at
    /// `target`.
    fn detour(&mut self, target: Label, transition: Transition) -> Label {
        let entry = self.asm.new_label();
        self.stubs.push(Stub::Jump {
            entry,
            target,
            transition,
        });
        entry
    }

    /// Starts the code at `label`, which has not been bound yet. What the
    /// preceding code needs changes RCX.
    pub(super) fn arrive_at_label(&mut self, label: Label, falls_through: bool) {
        let Arrival {
            transition,
            here,
            detours,
        } = self.copies.arrive(label, falls_through);
        self.change_copies(&transition);
        for jump in here {
            self.asm.bind(jump);
        }
        for (entry, stores) in detours {
            self.stubs.push(Stub::Jump {
                entry,
                target: label,
                transition: stores.into(),
            });
        }
    }

    /// Emits stores and loads. Leaves EFLAGS alone and changes RCX.
    pub(super) fn change_copies(&mut self, transition: &Transition) {
        let Transition { stores, fills } = transition;
        self.vector_pointer();
        self.store_copies(stores);
        self.fill(fills);
    }

    /// Stores copies in the register file. Changes no other register.
    fn store_copies(&mut self, stores: &[Store]) {
        for &Store { slot, view } in stores {
            let destination = self.location(view);
            match view.words {
                1 => self.asm.movd_from_xmm(destination, register(slot)),
                2 => self.asm.movq_store(destination, register(slot)),
                _ => self.asm.movups_store(destination, register(slot)),
            }
        }
    }

    fn fill(&mut self, fills: &[Fill]) {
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
        let loads = |fills: Vec<Fill>| Transition {
            stores: Vec::new(),
            fills,
        };
        self.change_copies(&loads(shared));
        self.asm.test_imm_8(Rm::Reg(RAX), 2);
        if at_retry.is_empty() {
            self.asm.jcc(Cond::NotEqual, retry);
        } else {
            let continues = self.asm.new_label();
            self.asm.jcc(Cond::Equal, continues);
            self.change_copies(&loads(at_retry));
            self.asm.jmp(retry);
            self.asm.bind(continues);
        }
        self.change_copies(&loads(at_resume));
        self.asm.jmp(resume);
    }
}
