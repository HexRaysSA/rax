//! The last pages that native code has found in a fast TLB.
//!
//! A program often accesses the same page through a register for a while. Native
//! code first compares the address with that page, whose entry it finds without
//! the address: the entry has a fixed place in front of the table. An access then
//! needs fewer instructions, and it waits for its address only.
//!
//! The lowerer decides which accesses have an entry in common, usually those with
//! the same base register. An access to another page looks into the table and
//! copies the entry that it finds there.
//!
//! The table can lose a page that is still recent, for example to another page with
//! the same index. Whoever removes translations from the table therefore has to
//! remove them here as well, whatever the table contains.
//!
//! AArch64 guests have [another form](super::aarch64::recent_pages) for the rules of
//! their code.

use std::sync::atomic::AtomicU64;

/// Entries of the last pages, each with the address of a guest page and the distance
/// from there to the host page, like those of the table.
///
/// Native code writes them while nothing in Rust uses them. They are atomic because
/// it has their address from a shared reference.
#[repr(C, align(16))]
#[derive(Debug)]
pub struct RecentPages {
    entries: [[AtomicU64; 2]; Self::COUNT],
}

impl RecentPages {
    /// Number of entries. `LDP` with an immediate operand reaches all of them from
    /// the end.
    pub const COUNT: usize = 32;
    /// Size of an entry in bytes.
    pub const ENTRY_SIZE: usize = 16;

    /// Address of an unused entry. No page has it, so that it differs from every
    /// address without its page offset.
    const NO_PAGE: u64 = u64::MAX;
    /// Distance of an unused entry. That of a page is a multiple of 4096. Code that
    /// removes the page offset only after its comparison has to look at these bits.
    const NO_DISTANCE: u64 = 0xFFF;

    pub const EMPTY: Self = Self {
        entries: [const {
            [
                AtomicU64::new(Self::NO_PAGE),
                AtomicU64::new(Self::NO_DISTANCE),
            ]
        }; Self::COUNT],
    };

    /// Offset of entry `index` from the table behind the recent pages.
    pub const fn offset(index: usize) -> i32 {
        assert!(index < Self::COUNT);
        (index as i32 - Self::COUNT as i32) * Self::ENTRY_SIZE as i32
    }

    /// Forget the pages for which `is_stale` holds. It receives the address of a guest
    /// page and the distance to its host page.
    #[inline]
    fn forget(&mut self, is_stale: impl Fn(u64, u64) -> bool) {
        for [page, distance] in &mut self.entries {
            let (page, distance) = (page.get_mut(), distance.get_mut());
            if is_stale(*page, *distance) {
                (*page, *distance) = (Self::NO_PAGE, Self::NO_DISTANCE);
            }
        }
    }

    pub fn clear(&mut self) {
        self.forget(|_, _| true);
    }

    /// Forget the page at the guest address `page`.
    pub fn remove(&mut self, page: u64) {
        self.forget(|other, _| other == page);
    }

    /// Forget all pages that lead to the host page at `page`.
    pub fn remove_host_page(&mut self, page: u64) {
        self.forget(|other, distance| other.wrapping_add(distance) == page);
    }

    /// Put the guest page at `page` with its host page into entry `index`, as native
    /// code does when it has found them in the table.
    pub fn set(&mut self, index: usize, page: u64, host_page: u64) {
        let [entry, distance] = &mut self.entries[index];
        *entry.get_mut() = page;
        *distance.get_mut() = host_page.wrapping_sub(page);
    }

    /// Guest and host address of the page in entry `index`.
    pub fn page(&self, index: usize) -> Option<[u64; 2]> {
        let [page, distance] = &self.entries[index];
        let load = |value: &AtomicU64| value.load(std::sync::atomic::Ordering::Relaxed);
        let (page, distance) = (load(page), load(distance));
        (page != Self::NO_PAGE).then(|| [page, page.wrapping_add(distance)])
    }
}

/// A table of native code with the recent pages in front of it.
#[repr(C)]
#[derive(Debug)]
pub struct RecentPagesTable<T> {
    pub recent: RecentPages,
    pub table: T,
}

impl<T> RecentPagesTable<T> {
    /// The address that native code gets: that of `table`.
    pub fn address(&self) -> u64 {
        const { assert!(align_of::<T>() <= align_of::<RecentPages>()) };
        std::ptr::from_ref(self) as u64 + size_of::<RecentPages>() as u64
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const PAGE: u64 = 0x1000;

    #[test]
    fn the_entries_end_at_the_table() {
        let table = RecentPagesTable {
            recent: RecentPages::EMPTY,
            table: [0u64; 4],
        };
        assert_eq!(table.address(), table.table.as_ptr() as u64);
        for index in [0, 1, RecentPages::COUNT - 1] {
            let entry = &raw const table.recent.entries[index] as u64;
            let offset = RecentPages::offset(index);
            assert_eq!(table.address().wrapping_add_signed(offset.into()), entry);
            // The offsets of LDP are multiples of 8 bytes in 7 bits.
            assert!((-512..=504).contains(&offset) && offset % 8 == 0);
        }
        assert_eq!(
            size_of_val(&table.recent.entries[0]),
            RecentPages::ENTRY_SIZE
        );
    }

    /// Whether native code would use an unused entry for an address, by each of its
    /// comparisons.
    #[test]
    fn an_unused_entry_matches_no_address() {
        let (tag, distance) = (RecentPages::NO_PAGE, RecentPages::NO_DISTANCE);
        for address in [0, 1, PAGE, 0xFFF, u64::MAX, u64::MAX - 0xFFF, 1 << 63] {
            for size in [1, 2, 4, 8, 16] {
                let kept = !0xFFF | (size - 1);
                assert_ne!(address & kept, tag, "{address:#x} with {size} bytes");
                let first = address ^ tag | distance << 52;
                let last = first.wrapping_add(size - 1);
                assert_ne!((first | last) >> 12, 0, "{address:#x} with {size} bytes");
            }
        }
    }

    #[test]
    fn a_page_is_forgotten_wherever_it_is() {
        let mut pages = RecentPages::EMPTY;
        pages.set(0, PAGE, 0x7000);
        pages.set(3, 2 * PAGE, 0x8000);
        pages.set(31, PAGE, 0x7000);
        pages.remove(PAGE);
        assert_eq!(
            [0, 3, 31].map(|index| pages.page(index)),
            [None, Some([2 * PAGE, 0x8000]), None]
        );

        // Two guest pages can lead to the same host page.
        pages.set(4, 5 * PAGE, 0x8000);
        pages.set(5, 6 * PAGE, 0x9000);
        pages.remove_host_page(0x8000);
        assert_eq!(
            [3, 4, 5].map(|index| pages.page(index)),
            [None, None, Some([6 * PAGE, 0x9000])]
        );
        pages.clear();
        assert!((0..RecentPages::COUNT).all(|index| pages.page(index).is_none()));
    }
}
