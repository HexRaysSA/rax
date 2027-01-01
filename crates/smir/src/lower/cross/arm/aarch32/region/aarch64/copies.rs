//! Copies of extension registers in V8-V31.
//!
//! [`Emitter::result`] keeps a result in such a register alone. The
//! [`CopyState`] tracks which copies are valid and which of them the register
//! file in memory does not have yet. Everything that leaves the main path, calls
//! the runtime or uses the register file itself stores those first.
//!
//! An operation reads its operands from the registers that
//! [`Emitter::operand`] names. It leaves its result in one of V0-V7, in the
//! register that [`Emitter::destination`] names, or in the one that
//! [`Emitter::update`] names if it also reads the old value.

use super::asm::{Pair, Reg, Transfer};
use super::{Emitter, Stub, VECTOR};
use crate::lower::cross::arm::aarch32::region::copies::{Access, HostCopies, View};
use crate::lower::cross::arm::aarch32::region::copy_state::{
    Arrival, CopyState, Fill, ServiceFills, Store, Transition,
};
use crate::lower::cross::arm::aarch32::region::emit::Label;

/// The first host register for copies, and their number.
const FIRST: Reg = 8;
const COUNT: usize = 24;

pub(super) const HOST: HostCopies = HostCopies {
    slots: COUNT,
    delays_stores: true,
};

pub(super) type Copies = CopyState<COUNT>;

/// ORR (vector) of a register with itself, for 8 and 16 bytes.
const MOVE_D: u32 = 0x0ea0_1c00;
const MOVE_Q: u32 = 0x4ea0_1c00;

fn register(slot: usize) -> Reg {
    FIRST + slot as Reg
}

/// The slot of a host register for copies.
fn slot_of(register: Reg) -> Option<usize> {
    let slot = usize::from(register.wrapping_sub(FIRST));
    (slot < COUNT).then_some(slot)
}

/// The load and the store of a register.
fn transfers(view: View) -> (Transfer, Transfer) {
    match view.words {
        1 => (Transfer::LdrS, Transfer::StrS),
        2 => (Transfer::LdrD, Transfer::StrD),
        _ => (Transfer::LdrQ, Transfer::StrQ),
    }
}

/// The load and the store of two registers like `view`.
pub(super) fn pairs_of(view: View) -> (Pair, Pair) {
    match view.words {
        1 => (Pair::LdpS, Pair::StpS),
        2 => (Pair::LdpD, Pair::StpD),
        _ => (Pair::LdpQ, Pair::StpQ),
    }
}

/// The field that selects an element of `1 << size` bytes.
fn element(size: u8, index: u8) -> u32 {
    (u32::from(index) << 1 | 1) << size << 16
}

/// ZIP1 of the lower halves of two registers with `words` words together.
fn join_halves(words: u8, vd: Reg, vn: Reg, vm: Reg) -> u32 {
    const ZIP1_2S: u32 = 0x0e80_3800;
    const ZIP1_2D: u32 = 0x4ec0_3800;
    let base = if words == 2 { ZIP1_2S } else { ZIP1_2D };
    base | u32::from(vm) << 16 | u32::from(vn) << 5 | u32::from(vd)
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
            None => self.load_copy(view),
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
                if let Some(larger) = self.copies.holding(view) {
                    self.copies.hold(larger);
                }
                let slot = self.allocate(view);
                self.load_operand(register(slot), view);
                self.copies.loaded(slot, view);
                slot
            }
        };
        self.copies.hold(slot);
        register(slot)
    }

    /// The host register for the result of an instruction that is a single host
    /// instruction, so that an operand can be in the same register.
    /// [`Self::result`] has to follow.
    pub(super) fn destination(&mut self, view: View) -> Reg {
        let stores = self.copies.make_room(view);
        self.store_copies(&stores);
        let (slot, store) = self.copies.place_result(view, None);
        self.store_copies(store.as_slice());
        register(slot)
    }

    /// The host registers for the results of a load of two registers. Nothing
    /// has to follow, because no code comes between this and the load.
    pub(super) fn loaded_pair(&mut self, first: View, second: View) -> (Reg, Reg) {
        let vt = self.destination(first);
        self.result(vt, first);
        let (slot, store) = self
            .copies
            .place_second_result(second, usize::from(vt - FIRST));
        self.store_copies(store.as_slice());
        self.result(register(slot), second);
        (vt, register(slot))
    }

    /// Keeps the result of an instruction, whose upper bits are zero.
    pub(super) fn result(&mut self, vt: Reg, view: View) {
        self.finish_result(vt, view, true);
    }

    /// Keeps a result whose bits above the view are undefined.
    pub(super) fn result_with_garbage(&mut self, vt: Reg, view: View) {
        self.finish_result(vt, view, false);
    }

    fn finish_result(&mut self, vt: Reg, view: View, is_extended: bool) {
        let stores = self.copies.make_room(view);
        self.store_copies(&stores);
        let (slot, store) = self.copies.place_result(view, slot_of(vt));
        self.store_copies(store.as_slice());
        if register(slot) != vt {
            self.move_register(MOVE_Q, register(slot), vt);
        }
        self.copies.finish_result(slot, view, is_extended, true);
    }

    /// Writes one or two words from a core register.
    pub(super) fn result_from_core(&mut self, rt: Reg, view: View) {
        const FMOV_S: u32 = 0x1e27_0000;
        const FMOV_D: u32 = 0x9e67_0000;
        let copy = if view.words == 1 { FMOV_S } else { FMOV_D };
        let vd = self.destination(view);
        self.asm.word(copy | u32::from(rt) << 5 | u32::from(vd));
        self.result(vd, view);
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

    /// Has the register file in memory show `view`, which the code reads there.
    pub(super) fn settle(&mut self, view: View) {
        let stores = self.copies.settle(view);
        self.store_copies(&stores);
    }

    /// Has the register file in memory show the values of all registers.
    pub(super) fn settle_all(&mut self) {
        let stores = self.copies.settle_all();
        self.store_copies(&stores);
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
        const UMOV_X: u32 = 0x4e00_3c00;
        self.copies.note_read(view);
        if let Some((slot, larger)) = self.copies.containing(view) {
            self.copies.touch(slot);
            let position = (view.first - larger.first) / view.words;
            self.asm.word(
                UMOV_X | element(3, position) | u32::from(register(slot)) << 5 | u32::from(rt),
            );
            return;
        }
        self.settle(view);
        self.transfer_view(Transfer::LdrX, rt, view);
    }

    /// Writes `1 << size` bytes at a byte offset of the register file from a
    /// core register: into the copies of the register that has them, or into
    /// memory.
    pub(super) fn element_from_core(&mut self, rt: Reg, byte: u8, size: u8) {
        const INS: u32 = 0x4e00_1c00;
        let slots = self.copies.update(View::word_at(byte));
        if slots.is_empty() {
            let store = match size {
                0 => Transfer::Strb,
                1 => Transfer::Strh,
                _ => Transfer::Str,
            };
            self.asm.transfer(store, rt, VECTOR, u32::from(byte));
        }
        for slot in slots {
            let Some(copy) = self.copies.get(slot) else {
                continue;
            };
            let position = (byte - copy.view.first * 4) >> size;
            self.asm.word(
                INS | element(size, position) | u32::from(rt) << 5 | u32::from(register(slot)),
            );
        }
    }

    /// Makes a copy of a register that has none.
    fn load_copy(&mut self, view: View) -> usize {
        let slot = self.allocate(view);
        self.fetch(register(slot), view);
        self.copies.loaded(slot, view);
        slot
    }

    fn allocate(&mut self, view: View) -> usize {
        let (slot, store) = self.copies.allocate(view);
        self.store_copies(store.as_slice());
        slot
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
        if let Some((lower, upper)) = view.halves()
            && let Some(lower) = self.copies.holding(lower)
            && let Some(upper) = self.copies.holding(upper)
        {
            self.copies.touch(lower);
            self.copies.touch(upper);
            let word = join_halves(view.words, vt, register(lower), register(upper));
            self.asm.word(word);
            return;
        }
        self.settle(view);
        let (load, _) = transfers(view);
        self.transfer_view(load, vt, view);
    }

    /// A transfer between a register and the place of `view` in memory.
    fn transfer_view(&mut self, op: Transfer, rt: Reg, view: View) {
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

    /// Ends all copies, because the code has called the runtime. Everything has
    /// been [settled](Self::settle_all) before.
    pub(super) fn lose_copies(&mut self) {
        self.copies.lose_all();
    }

    /// The label for a jump to `label` from here. The code that it needs comes
    /// before it.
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
    pub(super) fn detour(&mut self, target: Label, transition: Transition) -> Label {
        let entry = self.asm.new_label();
        self.push_stub(Stub::Jump {
            entry,
            target,
            transition,
        });
        entry
    }

    /// Starts the code at `label`, which has not been bound yet.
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
            self.push_stub(Stub::Jump {
                entry,
                target: label,
                transition: stores.into(),
            });
        }
    }

    pub(super) fn change_copies(&mut self, transition: &Transition) {
        self.store_copies(&transition.stores);
        self.fill(&transition.fills);
    }

    /// Stores copies in the register file, neighbors as a pair. Changes no
    /// other register.
    pub(super) fn store_copies(&mut self, stores: &[Store]) {
        let mut stores = stores.to_vec();
        stores.sort_by_key(|store| store.view.first);
        let mut rest = &stores[..];
        while let [first, following @ ..] = rest {
            rest = following;
            let view = first.view;
            let offset = u32::from(view.first) * 4;
            let is_neighbor = |second: &Store| {
                second.view.words == view.words && second.view.first == view.first + view.words
            };
            // The offset of a pair is a multiple of the size.
            if view.first % view.words == 0
                && let [second, others @ ..] = following
                && is_neighbor(second)
            {
                rest = others;
                let (_, store) = pairs_of(view);
                let (first, second) = (register(first.slot), register(second.slot));
                self.asm.pair(store, first, second, VECTOR, offset as i32);
                continue;
            }
            let (_, store) = transfers(view);
            self.transfer_view(store, register(first.slot), view);
        }
    }

    fn fill(&mut self, fills: &[Fill]) {
        for fill in fills {
            match fill.source {
                Some(source) => self.move_register(MOVE_Q, register(fill.slot), register(source)),
                None => {
                    let (load, _) = transfers(fill.view);
                    self.transfer_view(load, register(fill.slot), fill.view);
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
            // umov x5, v31.d[1]
            (0x4e00_3c00 | element(3, 1) | 31 << 5 | 5, 0x4e18_3fe5),
            // smov w5, v31.h[2]
            (0x0e00_2c00 | element(1, 2) | 31 << 5 | 5, 0x0e0a_2fe5),
            // mov v17.s[1], w9
            (0x4e00_1c00 | element(2, 1) | 9 << 5 | 17, 0x4e0c_1d31),
            // zip1 v1.2s, v20.2s, v31.2s
            (join_halves(2, 1, 20, 31), 0x0e9f_3a81),
            // zip1 v1.2d, v20.2d, v31.2d
            (join_halves(4, 1, 20, 31), 0x4edf_3a81),
        ] {
            assert_eq!(word, expected, "{word:#010x}");
        }
    }
}
