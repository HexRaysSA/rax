//! The fast TLB with the last page that each base register accessed.
//!
//! A program often accesses the same page through a register for a while. Native
//! code first compares the address with that page, whose entry it finds without
//! the address. A processor that predicts the comparison can therefore start
//! the access as soon as it knows the address.

use super::{A64_FAST_TLB_MASK, A64_FAST_TLB_SIZE, A64FastTlbEntry};

const PAGE_BYTES: u64 = 4096;

/// The last page of each base register, with SP as number 31.
///
/// Every page is valid as long as the limits are not 0.
#[repr(C)]
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct A64RecentPages {
    /// An access at a page offset below a limit stays in its page if it has at
    /// most as many bytes as [`Self::SPANS`] at the same index. No offset is
    /// below a limit of 0.
    limits: [u64; 2],
    pages: [A64FastTlbEntry; 32],
}

impl A64RecentPages {
    /// The sizes of accesses that have a limit.
    pub const SPANS: [u32; 2] = [16, 256];

    pub const EMPTY: Self = Self {
        limits: [0; 2],
        pages: [A64FastTlbEntry::INVALID; 32],
    };

    const VALID: [u64; 2] = [
        PAGE_BYTES - Self::SPANS[0] as u64 + 1,
        PAGE_BYTES - Self::SPANS[1] as u64 + 1,
    ];

    /// Offset of the limit for an access of `bytes` bytes, which are at most as
    /// many as the last one of [`Self::SPANS`].
    pub const fn limit_offset(bytes: u32) -> i32 {
        if bytes <= Self::SPANS[0] { 0 } else { 8 }
    }

    /// Offset of the entry for base register `register`.
    pub const fn page_offset(register: u8) -> i32 {
        16 + (register as i32 & 31) * A64FastTlbEntry::SIZE as i32
    }

    /// Give every register the page of `entry` if no page is valid.
    fn seed(&mut self, entry: A64FastTlbEntry) {
        if self.limits == [0; 2] {
            self.pages.fill(entry);
            self.limits = Self::VALID;
        }
    }

    /// Forget the pages for whose address `keep` does not hold.
    fn retain(&mut self, keep: impl Fn(u64) -> bool) {
        if self.limits == [0; 2] {
            return;
        }
        let kept = |page: &A64FastTlbEntry| keep(page.vpage_tag);
        match self.pages.iter().copied().find(|page| kept(page)) {
            Some(valid) => {
                for page in self.pages.iter_mut().filter(|page| !kept(page)) {
                    *page = valid;
                }
            }
            None => self.limits = [0; 2],
        }
    }
}

/// A fast TLB for native code that also uses [`A64RecentPages`].
#[repr(C)]
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct A64FastTlbTable {
    entries: [A64FastTlbEntry; A64_FAST_TLB_SIZE],
    recent: A64RecentPages,
}

impl A64FastTlbTable {
    pub const EMPTY: Self = Self {
        entries: [A64FastTlbEntry::INVALID; A64_FAST_TLB_SIZE],
        recent: A64RecentPages::EMPTY,
    };

    pub const RECENT_OFFSET: i32 = (A64_FAST_TLB_SIZE * A64FastTlbEntry::SIZE) as i32;

    /// `Aarch64GuestRegs::read_tlb_ptr` or `write_tlb_ptr` for this table.
    pub fn address(&self) -> u64 {
        std::ptr::from_ref(self) as u64
    }

    /// Number of the entry for the page of `va`. Native code on x86-64 finds
    /// most pages without it, and avoids conflicts between the stack, the heap
    /// and the image of a program for the others.
    ///
    /// Two consecutive pages never have the same one: native code selects the
    /// entry with the first byte of an access and compares its page with that of
    /// the last byte.
    #[inline]
    const fn index(va: u64) -> usize {
        let number = if cfg!(target_arch = "x86_64") {
            (va >> 12) + (va >> 22)
        } else {
            va >> 12
        };
        (number & A64_FAST_TLB_MASK) as usize
    }

    /// The entry that applies if it is valid for the page of `va`.
    #[inline]
    pub fn entry(&self, va: u64) -> A64FastTlbEntry {
        self.entries[Self::index(va)]
    }

    /// Add a valid entry.
    pub fn insert(&mut self, entry: A64FastTlbEntry) {
        self.entries[Self::index(entry.vpage_tag)] = entry;
        self.recent.seed(entry);
    }

    pub fn clear(&mut self) {
        self.entries.fill(A64FastTlbEntry::INVALID);
        self.recent.limits = [0; 2];
    }

    /// Remove the entries for whose page address `keep` does not hold.
    pub fn retain(&mut self, keep: impl Fn(u64) -> bool) {
        for entry in &mut self.entries {
            if !keep(entry.vpage_tag) {
                *entry = A64FastTlbEntry::INVALID;
            }
        }
        self.recent.retain(keep);
    }

    /// Remove the entry for the page at `page`. The page may be recent although
    /// another one replaced its entry.
    pub fn remove(&mut self, page: u64) {
        let entry = &mut self.entries[Self::index(page)];
        if entry.vpage_tag == page {
            *entry = A64FastTlbEntry::INVALID;
        }
        self.recent.retain(|recent| recent != page);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn entry(page: u64) -> A64FastTlbEntry {
        A64FastTlbEntry {
            vpage_tag: page,
            host_addend: 0x7000_0000,
        }
    }

    fn pages(table: &A64FastTlbTable) -> Option<&[A64FastTlbEntry; 32]> {
        (table.recent.limits != [0; 2]).then_some(&table.recent.pages)
    }

    #[test]
    fn offsets_match_the_layout() {
        use std::mem::offset_of;
        let recent = offset_of!(A64FastTlbTable, recent);
        assert_eq!(recent, A64FastTlbTable::RECENT_OFFSET as usize);
        assert_eq!(offset_of!(A64FastTlbTable, entries), 0);
        assert_eq!(offset_of!(A64RecentPages, limits), 0);
        for (bytes, offset) in [(1, 0), (16, 0), (17, 8), (256, 8)] {
            assert_eq!(A64RecentPages::limit_offset(bytes), offset);
        }
        let pages = offset_of!(A64RecentPages, pages) as i32;
        for register in [0, 1, 31] {
            let offset = pages + 16 * i32::from(register);
            assert_eq!(A64RecentPages::page_offset(register), offset);
        }
    }

    #[test]
    fn consecutive_pages_have_different_entries() {
        // The index depends on 32 bits of the address, so this includes the page
        // at 0 after the last one.
        for page in 0..1 << 20 {
            let va = page << 12;
            let next = va + PAGE_BYTES;
            assert_ne!(
                A64FastTlbTable::index(va),
                A64FastTlbTable::index(next),
                "{va:#x}"
            );
        }
    }

    #[test]
    fn recent_pages_are_valid_or_have_no_limit() {
        let mut table = A64FastTlbTable::EMPTY;
        assert_eq!(pages(&table), None);

        table.insert(entry(0x1000));
        assert_eq!(pages(&table), Some(&[entry(0x1000); 32]));
        table.insert(entry(0x2000));
        assert_eq!(pages(&table), Some(&[entry(0x1000); 32]));

        // Native code gave two registers other pages, and the entry of one of
        // them was replaced later.
        table.recent.pages[3] = entry(0x2000);
        table.recent.pages[4] = entry(0x9000);
        table.remove(0x1000);
        assert_eq!(table.entry(0x1000), A64FastTlbEntry::INVALID);
        let mut expected = [entry(0x2000); 32];
        expected[4] = entry(0x9000);
        assert_eq!(pages(&table), Some(&expected));
        table.remove(0x9000);
        assert_eq!(pages(&table), Some(&[entry(0x2000); 32]));

        table.insert(entry(0x9000));
        table.retain(|page| page >= 0x9000);
        assert_eq!(pages(&table), None);
        assert_eq!(table.entry(0x2fff), A64FastTlbEntry::INVALID);
        assert_eq!(table.entry(0x9000), entry(0x9000));

        table.insert(entry(0x9000));
        table.clear();
        assert_eq!(table, {
            let mut empty = A64FastTlbTable::EMPTY;
            empty.recent.pages = [entry(0x9000); 32];
            empty
        });
    }

    #[test]
    fn a_limit_keeps_an_access_in_its_page() {
        for (limit, span) in A64RecentPages::VALID.into_iter().zip(A64RecentPages::SPANS) {
            let last_offset = limit - 1;
            assert_eq!(last_offset + u64::from(span), PAGE_BYTES);
        }
    }
}
