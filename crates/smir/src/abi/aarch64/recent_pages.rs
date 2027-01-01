//! The fast TLB with the last page that each base register accessed.
//!
//! A program often accesses the same page through a register for a while. Native
//! code first compares the address with that page, whose entry it finds without
//! the address. A processor that predicts the comparison can therefore start
//! the access as soon as it knows the address.
//!
//! An access that changes its page most of the time, for example one to a hash
//! table, is faster without the comparison. To find these, native code counts
//! `Aarch64GuestRegs::page_changes_left` down whenever an access finds another
//! page, and leaves the guest PC of the access that reaches 0 in
//! `Aarch64GuestRegs::page_change_pc`. The runtime can compile the code again
//! with the access in `set_scattered_accesses` of the lowerer.

use super::open_pages::{A64OpenPage, A64OpenPages};
use super::tagged_pages::{A64TaggedPage, A64TaggedPages};
use super::{A64_FAST_TLB_MASK, A64_FAST_TLB_SIZE, A64FastTlbEntry};

const PAGE_BYTES: u64 = 4096;

/// The last page of each base register, with SP as number 31.
///
/// Every page is valid as long as the limits are not 0. Otherwise a page is valid
/// or [`A64FastTlbEntry::INVALID`]: native code gives a register a page from the
/// table without a look at the limits. Code can therefore compare the distance of
/// an address from its page with a limit, or the page of an address with its
/// page: that of an invalid entry is not aligned.
#[repr(C)]
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct A64RecentPages {
    /// An access at a page offset below a limit stays in its page if it has at
    /// most as many bytes as [`Self::SPANS`] at the same index. No offset is
    /// below a limit of 0.
    limits: Limits,
    pages: [A64FastTlbEntry; 32],
}

type Limits = [u64; A64RecentPages::SPANS.len()];

impl A64RecentPages {
    /// The sizes of accesses that have a limit. An access of another size uses
    /// the next one, which refuses some addresses at the end of the page.
    pub const SPANS: [u32; 4] = [16, 32, 64, 256];
    /// Most bytes of an access that has a limit.
    pub const LONGEST: u32 = Self::SPANS[Self::SPANS.len() - 1];

    pub const EMPTY: Self = Self {
        limits: Self::NONE_VALID,
        pages: [A64FastTlbEntry::INVALID; 32],
    };

    const NONE_VALID: Limits = [0; Self::SPANS.len()];

    const VALID: Limits = {
        let mut limits = Self::NONE_VALID;
        let mut index = 0;
        while index < limits.len() {
            limits[index] = PAGE_BYTES - Self::SPANS[index] as u64 + 1;
            index += 1;
        }
        limits
    };

    /// Offset of the limit for an access of `bytes` bytes, which are at most
    /// [`Self::LONGEST`].
    pub const fn limit_offset(bytes: u32) -> i32 {
        assert!(bytes <= Self::LONGEST);
        let mut index = 0;
        while bytes > Self::SPANS[index] {
            index += 1;
        }
        index as i32 * size_of::<u64>() as i32
    }

    /// Offset of the entry for base register `register`.
    pub const fn page_offset(register: u8) -> i32 {
        size_of::<Limits>() as i32 + (register as i32 & 31) * A64FastTlbEntry::SIZE as i32
    }

    /// Give every register the page of `entry` if no page is valid.
    fn seed(&mut self, entry: A64FastTlbEntry) {
        if self.limits == Self::NONE_VALID {
            self.pages.fill(entry);
            self.limits = Self::VALID;
        }
    }

    /// Forget all pages.
    fn clear(&mut self) {
        *self = Self::EMPTY;
    }

    /// Forget the pages for whose address `keep` does not hold.
    fn retain(&mut self, keep: impl Fn(u64) -> bool) {
        let kept = |page: &A64FastTlbEntry| keep(page.vpage_tag);
        // While the limits are 0, a page that is kept does not make them apply:
        // other registers have none.
        let valid = match self.limits {
            Self::NONE_VALID => None,
            _ => self.pages.iter().copied().find(|page| kept(page)),
        };
        if valid.is_none() {
            self.limits = Self::NONE_VALID;
        }
        let replacement = valid.unwrap_or(A64FastTlbEntry::INVALID);
        for page in self.pages.iter_mut().filter(|page| !kept(page)) {
            *page = replacement;
        }
    }
}

/// A fast TLB for native code that also uses [`A64RecentPages`], or
/// [`A64TaggedPages`] for a memory with allocation tags. The one for stores has
/// [`A64OpenPages`] as well.
#[repr(C)]
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct A64FastTlbTable {
    recent: A64RecentPages,
    entries: [A64FastTlbEntry; A64_FAST_TLB_SIZE],
    tagged: A64TaggedPages,
    open: A64OpenPages,
}

impl A64FastTlbTable {
    pub const EMPTY: Self = Self {
        recent: A64RecentPages::EMPTY,
        entries: [A64FastTlbEntry::INVALID; A64_FAST_TLB_SIZE],
        tagged: A64TaggedPages::EMPTY,
        open: A64OpenPages::EMPTY,
    };

    /// Distance of the recent pages from [`Self::address`]. The pages end there,
    /// so that `LDP` with an immediate offset reaches all of them.
    pub const RECENT_OFFSET: i32 = -(size_of::<A64RecentPages>() as i32);
    /// Distance of the pages with tags from [`Self::address`]. It is a multiple of
    /// 4096, which an AArch64 `ADD` with an immediate operand can add.
    pub const TAGGED_OFFSET: i32 = (A64_FAST_TLB_SIZE * A64FastTlbEntry::SIZE) as i32;
    /// Distance of the pages with open granules from [`Self::address`].
    pub const OPEN_OFFSET: i32 = Self::TAGGED_OFFSET + size_of::<A64TaggedPages>() as i32;

    /// `Aarch64GuestRegs::read_tlb_ptr` or `write_tlb_ptr` for this table: the
    /// address of its first entry.
    pub fn address(&self) -> u64 {
        let entries = std::mem::offset_of!(Self, entries);
        std::ptr::from_ref(self) as u64 + entries as u64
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

    /// Add a valid entry of a memory with tags. If its accesses are checked, the page
    /// has no other one.
    pub fn insert_tagged(&mut self, entry: A64TaggedPage) {
        self.tagged.insert(entry);
    }

    /// The entry of a memory with tags for the page of `va`.
    pub fn tagged_page(&self, va: u64) -> Option<A64TaggedPage> {
        self.tagged.find(va)
    }

    /// Add a page with open granules, whose ordinary stores have no entry.
    pub fn insert_open(&mut self, entry: A64OpenPage) {
        self.open.insert(entry);
    }

    /// The entry for the open granules in the page of `va`.
    pub fn open_page(&self, va: u64) -> Option<A64OpenPage> {
        self.open.find(va)
    }

    pub fn clear(&mut self) {
        self.entries.fill(A64FastTlbEntry::INVALID);
        self.recent.clear();
        self.tagged.clear();
        self.open.clear();
    }

    /// Remove the entries for whose page address `keep` does not hold.
    pub fn retain(&mut self, keep: impl Fn(u64) -> bool) {
        for entry in &mut self.entries {
            if !keep(entry.vpage_tag) {
                *entry = A64FastTlbEntry::INVALID;
            }
        }
        self.tagged.retain(&keep);
        self.open.retain(&keep);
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
        self.tagged.remove(page);
        self.open.retain(|open| open != page);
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
        (table.recent.limits != A64RecentPages::NONE_VALID).then_some(&table.recent.pages)
    }

    #[test]
    fn offsets_match_the_layout() {
        use std::mem::offset_of;
        assert_eq!(offset_of!(A64FastTlbTable, recent), 0);
        let entries = offset_of!(A64FastTlbTable, entries) as i32;
        assert_eq!(A64FastTlbTable::RECENT_OFFSET, -entries);
        let tagged = offset_of!(A64FastTlbTable, tagged) as i32;
        assert_eq!(A64FastTlbTable::TAGGED_OFFSET, tagged - entries);
        assert_eq!(A64FastTlbTable::TAGGED_OFFSET % 4096, 0);
        let open = offset_of!(A64FastTlbTable, open) as i32;
        assert_eq!(A64FastTlbTable::OPEN_OFFSET, open - entries);
        assert_eq!(offset_of!(A64RecentPages, limits), 0);
        for (bytes, offset) in [
            (1, 0),
            (16, 0),
            (17, 8),
            (32, 8),
            (33, 16),
            (64, 16),
            (65, 24),
            (256, 24),
        ] {
            assert_eq!(A64RecentPages::limit_offset(bytes), offset, "{bytes} bytes");
        }
        let pages = offset_of!(A64RecentPages, pages) as i32;
        for register in [0, 1, 31] {
            let offset = pages + 16 * i32::from(register);
            assert_eq!(A64RecentPages::page_offset(register), offset);
            // The offsets of LDP are multiples of 8 bytes in 7 bits.
            let distance = A64FastTlbTable::RECENT_OFFSET + offset;
            assert!((-512..=504).contains(&distance) && distance % 8 == 0);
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
        assert_eq!(table.recent, A64RecentPages::EMPTY);
        assert_eq!(table.entry(0x2fff), A64FastTlbEntry::INVALID);
        assert_eq!(table.entry(0x9000), entry(0x9000));

        table.insert(entry(0x9000));
        assert_eq!(pages(&table), Some(&[entry(0x9000); 32]));
        table.clear();
        assert_eq!(table, A64FastTlbTable::EMPTY);
    }

    #[test]
    fn pages_that_native_code_added_without_limits_are_forgotten() {
        // Every recent page is gone, but the table has others, which native code
        // gives to registers.
        let after_native_code = || {
            let mut table = A64FastTlbTable::EMPTY;
            table.insert(entry(0x1000));
            table.remove(0x1000);
            table.recent.pages[3] = entry(0x2000);
            table.recent.pages[4] = entry(0x9000);
            assert_eq!(pages(&table), None);
            table
        };

        let mut table = after_native_code();
        table.remove(0x2000);
        assert_eq!(table.recent.pages[3], A64FastTlbEntry::INVALID);
        assert_eq!(table.recent.pages[4], entry(0x9000));
        assert_eq!(pages(&table), None);

        let mut table = after_native_code();
        table.retain(|page| page < 0x9000);
        assert_eq!(table.recent.pages[3], entry(0x2000));
        assert_eq!(table.recent.pages[4], A64FastTlbEntry::INVALID);
        assert_eq!(pages(&table), None);

        let mut table = after_native_code();
        table.clear();
        assert_eq!(table, A64FastTlbTable::EMPTY);
    }

    #[test]
    fn pages_with_open_granules_are_removed_like_the_others() {
        let open = |page| A64OpenPage {
            page,
            host_addend: 0x7000_0000,
            granules: 0x1000,
            reserved: 0,
        };
        let removals: [fn(&mut A64FastTlbTable); 3] = [
            A64FastTlbTable::clear,
            |table| table.remove(0x1000),
            |table| table.retain(|page| page != 0x1000),
        ];
        for (index, remove) in removals.into_iter().enumerate() {
            let mut table = A64FastTlbTable::EMPTY;
            table.insert_open(open(0x1000));
            table.insert_open(open(0x2000));
            assert_eq!(table.open_page(0x1ff8), Some(open(0x1000)));
            assert_eq!(table.entry(0x1000), A64FastTlbEntry::INVALID);
            remove(&mut table);
            assert_eq!(table.open_page(0x1000), None, "removal {index}");
            assert_eq!(table.open_page(0x2000).is_some(), index != 0);
        }
    }

    #[test]
    fn a_limit_keeps_an_access_in_its_page() {
        for (limit, span) in A64RecentPages::VALID.into_iter().zip(A64RecentPages::SPANS) {
            let last_offset = limit - 1;
            assert_eq!(last_offset + u64::from(span), PAGE_BYTES);
        }
    }
}
