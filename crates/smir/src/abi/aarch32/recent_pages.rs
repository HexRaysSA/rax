//! The last pages that native code has found in a translation table.
//!
//! A program often accesses the same page through a register for a while. Native
//! code first compares the address with that page, whose entry it finds without
//! the address: the entry of a base register has a fixed place in front of the
//! table. An access to another page looks into the table and copies the entry that
//! it finds there. [`crate::abi::recent_pages`] has the same for other guests.
//!
//! The table can lose a page that is still recent, for example to another page with
//! the same slot. Whoever removes translations from the table therefore has to
//! remove them here as well, whatever the table contains.

use super::region::A32_PAGE_SHIFT;
use std::sync::atomic::{AtomicU64, Ordering};

/// Changes of a recent page between two reports, a prime number like
/// [that of other guests](crate::runtime::page_changes::CHANGES_PER_REPORT). It is smaller,
/// because the code of these guests has more accesses that change their page together,
/// and a program should not run for long until all of them are known.
pub const CHANGES_PER_REPORT: u64 = 8191;

/// Entries of the last pages, each with the address of a guest page and what has to
/// be added to a guest address there for the host address.
///
/// Native code writes them while nothing in Rust uses them. They are atomic because
/// it has their address from a shared reference.
#[repr(C)]
#[derive(Debug)]
pub struct A32RecentPages {
    entries: [[AtomicU64; 2]; Self::COUNT],
}

impl A32RecentPages {
    /// The first entry for accesses at constant addresses. The base registers have those
    /// in front of it.
    const FIRST_CONSTANT: usize = 15;
    /// The code of a program has its constants in the pages of its functions, which take
    /// turns.
    const CONSTANTS: usize = 16;
    pub const COUNT: usize = Self::FIRST_CONSTANT + Self::CONSTANTS;
    const ENTRY_SIZE: usize = 16;

    /// The address in an unused entry. It differs from every guest address in a bit
    /// above those, also after the addition of a few bytes to the difference.
    const NO_PAGE: u64 = 1 << 40;

    pub const EMPTY: Self = Self {
        entries: [const { [AtomicU64::new(Self::NO_PAGE), AtomicU64::new(0)] }; Self::COUNT],
    };

    /// The entry for accesses through R0 to R14.
    pub const fn of_register(register: u8) -> usize {
        assert!((register as usize) < Self::FIRST_CONSTANT);
        register as usize
    }

    /// The entry for accesses at a constant address, or at an index from it.
    pub const fn of_constant(address: u32) -> usize {
        Self::FIRST_CONSTANT + (address >> A32_PAGE_SHIFT) as usize % Self::CONSTANTS
    }

    /// Offset of an entry in bytes.
    pub const fn offset(index: usize) -> u32 {
        assert!(index < Self::COUNT);
        (index * Self::ENTRY_SIZE) as u32
    }

    /// Forgets the pages for which `is_stale` holds. It receives the address of the
    /// guest page and that of its host page.
    pub fn forget(&mut self, is_stale: impl Fn(u32, u64) -> bool) {
        for [page, addend] in &mut self.entries {
            let host = page.get_mut().wrapping_add(*addend.get_mut());
            let page = page.get_mut();
            if *page != Self::NO_PAGE && is_stale(*page as u32, host) {
                *page = Self::NO_PAGE;
            }
        }
    }

    pub fn clear(&mut self) {
        self.forget(|_, _| true);
    }

    /// Puts the guest page at `page` with the host page at `host` into an entry, as
    /// native code does when it has found them in the table.
    pub fn set(&mut self, index: usize, page: u32, host: u64) {
        let [entry, addend] = &mut self.entries[index];
        *entry.get_mut() = page.into();
        *addend.get_mut() = host.wrapping_sub(page.into());
    }

    /// The guest page in an entry.
    pub fn page(&self, index: usize) -> Option<u32> {
        let page = self.entries[index][0].load(Ordering::Relaxed);
        (page != Self::NO_PAGE).then_some(page as u32)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeSet;

    const PAGE: u32 = 0x1000;

    #[test]
    fn offsets_match_the_layout() {
        let pages = A32RecentPages::EMPTY;
        let start = &raw const pages as usize;
        for index in [0, 1, A32RecentPages::COUNT - 1] {
            let entry = &raw const pages.entries[index] as usize;
            let offset = A32RecentPages::offset(index);
            assert_eq!(entry - start, offset as usize);
            // The offsets of LDP are multiples of 8 bytes in 7 bits.
            assert!(offset <= 504 && offset % 8 == 0);
        }
    }

    #[test]
    fn registers_and_constants_have_entries_of_their_own() {
        let registers = (0..15).map(A32RecentPages::of_register);
        let constants = (0..16).map(|page| A32RecentPages::of_constant(0x8000 + page * PAGE));
        let entries: BTreeSet<_> = registers.chain(constants).collect();
        assert!(entries.into_iter().eq(0..A32RecentPages::COUNT));
        assert_eq!(
            A32RecentPages::of_constant(0x8000),
            A32RecentPages::of_constant(0x8fff)
        );
    }

    /// Whether native code would use an unused entry for an address, by each of its
    /// comparisons.
    #[test]
    fn an_unused_entry_matches_no_address() {
        for address in [0, 1, PAGE - 1, PAGE, 0x8000_0000, u32::MAX] {
            for size in [1, 2, 4, 8, 64, PAGE] {
                let kept = !(PAGE - 1) | (size - 1);
                assert_ne!(u64::from(address & kept), A32RecentPages::NO_PAGE);
                let difference = u64::from(address) ^ A32RecentPages::NO_PAGE;
                assert_ne!((difference + u64::from(size - 1)) >> 12, 0);
            }
        }
    }

    #[test]
    fn a_page_is_forgotten_wherever_it_is() {
        let known = |pages: &A32RecentPages, indices: [usize; 3]| indices.map(|i| pages.page(i));
        let mut pages = A32RecentPages::EMPTY;
        pages.set(0, PAGE, 0x7000);
        pages.set(3, 0, 0x8000);
        pages.set(15, PAGE, 0x7000);
        pages.forget(|page, _| page == PAGE);
        assert_eq!(known(&pages, [0, 3, 15]), [None, Some(0), None]);

        // Two guest pages can lead to the same host page.
        pages.set(4, 5 * PAGE, 0x8000);
        pages.set(5, 6 * PAGE, 0x9000);
        pages.forget(|_, host| host == 0x8000);
        assert_eq!(known(&pages, [3, 4, 5]), [None, None, Some(6 * PAGE)]);
        pages.clear();
        assert!((0..A32RecentPages::COUNT).all(|index| pages.page(index).is_none()));
    }
}
