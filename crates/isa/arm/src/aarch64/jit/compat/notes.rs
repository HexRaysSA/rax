//! What native code for AArch32 state has to learn from the rest of the CPU.
//!
//! The regions of AArch32 state have their own cache and their own translations,
//! which they only look at while they run. Meanwhile the kernel stores to code,
//! maintains the instruction cache and ends translations. [`CompatNotes`] keeps
//! that for the next stay in AArch32 state.
//!
//! A page with such code is watched like one with A64 code: no TLB has a pointer
//! for stores to it. A kernel that fills the page anew would then store slowly, so
//! the first store outside of AArch32 state ends the watch. The page counts as
//! changed, and it is watched again before the next stay compares its code.

use crate::aarch32::jit::{CodeChanges, StaleAddresses};
use crate::aarch32::memory::tlb::EndedTranslations;
use rax_smir::hash::FastHashSet;

const PAGE_SIZE: u64 = 0x1000;
const PAGE_MASK: u64 = !(PAGE_SIZE - 1);

/// Changes of a kind that are kept one by one. With more of them, everything
/// counts as changed.
const MOST_CHANGES: usize = 64;

/// The largest block of memory whose translations end together with that of one of
/// its pages, see `views::SECTION_SHIFT` in the runtime of A32 code.
const LARGEST_BLOCK: u64 = 1 << 24;

/// Changes since native code for AArch32 state ran last.
#[derive(Debug, Default)]
pub(crate) struct CompatNotes {
    /// Whether there are regions or translations. Without them, nothing is noted.
    is_in_use: bool,
    /// Whether the CPU executes AArch32 state in native code now.
    is_running: bool,
    /// Physical pages with compiled code, which no TLB lets stores reach.
    watched: FastHashSet<u64>,
    /// Physical pages with compiled code that are not watched any more.
    unwatched: Vec<u64>,
    /// Start and length of the physical ranges that have changed.
    changes: Vec<(u64, u64)>,
    /// Whether all code has to be compared with the memory.
    recheck: bool,
    /// Translations that a `TLBI` or a change of the controls has ended.
    ended: Vec<EndedTranslations>,
    /// Whether one of the translations is that of a block above
    /// [`LARGEST_BLOCK`].
    has_huge_blocks: bool,
    /// Whether the pointers for all data accesses are invalid.
    are_pointers_stale: bool,
    /// Whether those for stores are.
    are_stores_stale: bool,
}

impl CompatNotes {
    /// The CPU enters native code for AArch32 state.
    pub(super) fn start(&mut self) {
        self.is_in_use = true;
        self.is_running = true;
    }

    /// The CPU has left it.
    pub(super) fn stop(&mut self) {
        self.is_running = false;
    }

    /// Nothing that native code for AArch32 state knows is valid any more.
    pub(in crate::aarch64) fn forget_everything(&mut self) {
        *self = Self {
            is_in_use: self.is_running,
            is_running: self.is_running,
            recheck: true,
            ended: vec![EndedTranslations::All],
            ..Self::default()
        };
    }

    /// Whether the physical `page` has compiled code that stores must report.
    #[inline]
    pub(in crate::aarch64) fn watches(&self, page: u64) -> bool {
        self.watched.contains(&page)
    }

    /// Watch the physical `page`. Returns whether it was not watched before, in
    /// which case pointers for stores to it can exist.
    pub(super) fn watch(&mut self, page: u64) -> bool {
        self.unwatched.retain(|&other| other != page);
        self.watched.insert(page)
    }

    /// The physical `page` has no compiled code any more.
    pub(super) fn forget_page(&mut self, page: u64) {
        self.unwatched.retain(|&other| other != page);
        self.watched.remove(&page);
    }

    /// The CPU has stored `width` bytes at the physical address `start`.
    #[inline]
    pub(in crate::aarch64) fn note_store(&mut self, start: u64, width: usize) {
        if !self.watched.is_empty() {
            self.note_change(start, width as u64);
        }
    }

    /// The code in the physical `page` can have changed.
    pub(in crate::aarch64) fn note_changed_page(&mut self, page: u64) {
        if !self.watched.is_empty() {
            self.note_change(page & PAGE_MASK, PAGE_SIZE);
        }
    }

    /// At least one byte of the range has changed.
    fn note_change(&mut self, start: u64, length: u64) {
        let first = start & PAGE_MASK;
        let last = start.saturating_add(length.saturating_sub(1)) & PAGE_MASK;
        for page in (first..=last).step_by(PAGE_SIZE as usize) {
            if !self.watched.contains(&page) {
                continue;
            }
            if self.is_running {
                // The code is compared at once, and only what has changed.
                self.push_change(start, length);
                return;
            }
            self.watched.remove(&page);
            self.unwatched.push(page);
        }
    }

    /// The owner of the memory has changed any number of bytes.
    pub(in crate::aarch64) fn note_changed_range(&mut self, start: u64, length: u64) {
        if self.is_in_use && length != 0 {
            self.push_change(start, length);
        }
    }

    fn push_change(&mut self, start: u64, length: u64) {
        if self.changes.len() >= MOST_CHANGES {
            self.changes.clear();
            self.recheck = true;
        }
        if !self.recheck {
            self.changes.push((start, length));
        }
    }

    /// Any code can have changed.
    pub(in crate::aarch64) fn note_changed_code(&mut self) {
        self.recheck |= self.is_in_use;
        self.changes.clear();
    }

    /// Take the changes of the code. The second result tells whether pages are
    /// watched again, to which pointers for stores can exist.
    pub(super) fn take_changes(&mut self) -> (CodeChanges, bool) {
        let mut changes = std::mem::take(&mut self.changes);
        let is_watch_new = !self.unwatched.is_empty();
        for page in self.unwatched.drain(..) {
            self.watched.insert(page);
            changes.push((page, PAGE_SIZE));
        }
        if std::mem::take(&mut self.recheck) {
            // All code is compared, but what is the same stays.
            changes = vec![(0, u64::MAX)];
        }
        let changes = if changes.is_empty() {
            CodeChanges::None
        } else {
            CodeChanges::Ranges(changes)
        };
        (changes, is_watch_new)
    }

    /// The CPU relies on a translation from a page or block of `size` bytes.
    pub(super) fn note_block(&mut self, size: u64) {
        self.has_huge_blocks |= size > LARGEST_BLOCK;
    }

    /// All translations have ended.
    pub(in crate::aarch64) fn end_translations(&mut self) {
        if self.is_in_use {
            self.ended = vec![EndedTranslations::All];
            self.has_huge_blocks = false;
        }
    }

    /// The translations of `asid` have ended that are not global.
    pub(in crate::aarch64) fn end_address_space(&mut self, asid: u16) {
        // The runtime of A32 code knows eight bits of it. Others with the same ones
        // end as well.
        self.end(EndedTranslations::Space(asid as u8));
    }

    /// The translation of `address` has ended, for whichever address space.
    pub(in crate::aarch64) fn end_page(&mut self, address: u64) {
        let Ok(address) = u32::try_from(address) else {
            return;
        };
        if self.has_huge_blocks {
            self.end_translations();
        } else {
            self.end(EndedTranslations::Address(address));
        }
    }

    fn end(&mut self, ended: EndedTranslations) {
        if !self.is_in_use || self.ended == [EndedTranslations::All] {
            return;
        }
        if self.ended.len() >= MOST_CHANGES {
            self.end_translations();
        } else if self.ended.last() != Some(&ended) {
            self.ended.push(ended);
        }
    }

    /// Whether translations have ended that [`Self::take_ended`] has not returned.
    pub(super) fn has_ended(&self) -> bool {
        !self.ended.is_empty()
    }

    /// Take the translations that have ended.
    pub(super) fn take_ended(&mut self) -> Vec<EndedTranslations> {
        std::mem::take(&mut self.ended)
    }

    /// The pointers for data accesses are invalid.
    pub(in crate::aarch64) fn note_stale_pointers(&mut self) {
        self.are_pointers_stale = true;
    }

    /// Those for stores are invalid.
    pub(in crate::aarch64) fn note_stale_stores(&mut self) {
        self.are_stores_stale = true;
    }

    /// Take which pointers native code must not use any more.
    pub(super) fn take_stale_pointers(&mut self) -> StaleAddresses {
        let all = std::mem::take(&mut self.are_pointers_stale);
        let stores = std::mem::take(&mut self.are_stores_stale);
        match (all, stores) {
            (true, _) => StaleAddresses::All,
            (false, true) => StaleAddresses::Writes,
            (false, false) => StaleAddresses::None,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const CODE: u64 = 0x4000_5000;

    /// Notes of a CPU that has left native code with a region in the page
    /// [`CODE`].
    fn notes() -> CompatNotes {
        let mut notes = CompatNotes::default();
        notes.start();
        assert!(notes.watch(CODE));
        assert!(!notes.watch(CODE));
        notes.stop();
        notes
    }

    #[test]
    fn a_store_to_code_ends_the_watch_until_the_code_is_compared() {
        let mut notes = notes();
        notes.note_store(CODE - 8, 8);
        notes.note_store(CODE + 0x1000, 8);
        assert_eq!(notes.take_changes(), (CodeChanges::None, false));
        // The last byte is in the page.
        notes.note_store(CODE - 7, 8);
        assert!(!notes.watches(CODE), "further stores are fast");
        let changes = CodeChanges::Ranges(vec![(CODE, 0x1000)]);
        assert_eq!(notes.take_changes(), (changes, true));
        assert!(notes.watches(CODE));
        assert_eq!(notes.take_changes(), (CodeChanges::None, false));

        // A page without code any more is not watched again.
        notes.note_store(CODE, 1);
        notes.forget_page(CODE);
        assert_eq!(notes.take_changes(), (CodeChanges::None, false));
        assert!(!notes.watches(CODE));
    }

    #[test]
    fn a_store_of_the_code_itself_is_exact() {
        let mut notes = notes();
        notes.start();
        notes.note_store(CODE + 0x40, 4);
        assert!(notes.watches(CODE));
        let changes = CodeChanges::Ranges(vec![(CODE + 0x40, 4)]);
        assert_eq!(notes.take_changes(), (changes, false));

        // Any number of them stays bounded.
        for offset in 0..=MOST_CHANGES as u64 {
            notes.note_store(CODE + 4 * offset, 4);
        }
        let changes = CodeChanges::Ranges(vec![(0, u64::MAX)]);
        assert_eq!(notes.take_changes(), (changes, false));
        assert!(notes.watches(CODE));
    }

    #[test]
    fn maintenance_and_owners_change_code() {
        type Change = fn(&mut CompatNotes);
        let everything = vec![(0, u64::MAX)];
        let cases: [(&str, Change, Vec<(u64, u64)>); 4] = [
            (
                "a page",
                |notes| notes.note_changed_page(CODE + 0x123),
                vec![(CODE, 0x1000)],
            ),
            (
                "a range",
                |notes| notes.note_changed_range(CODE + 0x10, 0x2_0000),
                vec![(CODE + 0x10, 0x2_0000)],
            ),
            (
                "all code",
                CompatNotes::note_changed_code,
                everything.clone(),
            ),
            ("everything", CompatNotes::forget_everything, everything),
        ];
        for (name, change, expected) in cases {
            let mut notes = notes();
            change(&mut notes);
            let (changes, _) = notes.take_changes();
            assert_eq!(changes, CodeChanges::Ranges(expected), "{name}");
        }
    }

    #[test]
    fn translations_end_in_their_order() {
        let mut notes = notes();
        notes.end_page(0x7000);
        notes.end_page(0x7000);
        notes.end_page(0x1_0000_7000);
        notes.end_page(0xffff_8000_0000_7000);
        notes.end_address_space(0x102);
        assert!(notes.has_ended());
        let expected = [
            EndedTranslations::Address(0x7000),
            EndedTranslations::Space(2),
        ];
        assert_eq!(notes.take_ended(), expected);
        assert!(!notes.has_ended());

        for page in 0..=MOST_CHANGES as u64 {
            notes.end_page(page << 12);
        }
        notes.end_page(0x7000);
        assert_eq!(notes.take_ended(), [EndedTranslations::All], "too many");

        notes.note_block(LARGEST_BLOCK);
        notes.end_page(0x7000);
        assert_eq!(notes.take_ended(), [EndedTranslations::Address(0x7000)]);
        notes.note_block(1 << 30);
        notes.end_page(0x7000);
        assert_eq!(
            notes.take_ended(),
            [EndedTranslations::All],
            "a block of 1 GiB"
        );
        notes.end_page(0x7000);
        assert_eq!(notes.take_ended(), [EndedTranslations::Address(0x7000)]);
    }

    #[test]
    fn nothing_is_noted_without_native_code() {
        let mut notes = CompatNotes::default();
        notes.note_store(CODE, 8);
        notes.note_changed_page(CODE);
        notes.note_changed_range(CODE, 8);
        notes.note_changed_code();
        notes.end_page(CODE);
        notes.end_address_space(1);
        notes.end_translations();
        assert_eq!(notes.take_changes(), (CodeChanges::None, false));
        assert!(!notes.has_ended());
    }

    #[test]
    fn stale_pointers_are_taken_once() {
        let mut notes = notes();
        assert_eq!(notes.take_stale_pointers(), StaleAddresses::None);
        notes.note_stale_stores();
        assert_eq!(notes.take_stale_pointers(), StaleAddresses::Writes);
        notes.note_stale_stores();
        notes.note_stale_pointers();
        assert_eq!(notes.take_stale_pointers(), StaleAddresses::All);
        assert_eq!(notes.take_stale_pointers(), StaleAddresses::None);
    }
}
