//! Pages of a memory with allocation tags, for inline accesses.
//!
//! An access with a tag in its address misses the entries of the fast TLB, which
//! hold whole addresses. Native code for a memory with tags then looks at the entry
//! for its page here, which knows the bits that the translation ignores and the tags
//! of the page. An access that has to have a matching tag compares it with that of
//! each granule that it touches. Pages whose accesses are checked have no entry in the
//! ordinary table.

/// Bytes that share an allocation tag.
pub const A64_TAG_GRANULE: u64 = 16;

/// One page of 4 KiB.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct A64TaggedPage {
    /// Its virtual address without a tag.
    pub page: u64,
    /// The bits of an address that have to be those of `page`: all but the page offset
    /// and the ignored ones.
    pub compared: u64,
    /// The host address of the page, a multiple of 4096. [`Self::CHECKED`] is also set
    /// if an access needs the tag of each granule.
    pub host: u64,
    /// The host address of the 256 bytes with the tags of its granules, which is a
    /// multiple of 256. A byte has the tag in its low 4 bits and zeros above.
    pub tags: u64,
}

impl A64TaggedPage {
    pub const SIZE: usize = 32;
    pub const PAGE_OFFSET: i32 = 0;
    pub const COMPARED_OFFSET: i32 = 8;
    pub const HOST_OFFSET: i32 = 16;
    pub const TAGS_OFFSET: i32 = 24;
    /// The bit of `host` for pages whose accesses are checked.
    pub const CHECKED: u64 = 1;

    /// An entry for slot `index` with the address of a page that belongs to another
    /// slot, so that no access finds it.
    const fn empty(index: usize) -> Self {
        Self {
            page: ((index ^ 1) as u64) << 12,
            compared: !0xfff,
            host: 0,
            tags: 0,
        }
    }
}

/// A direct-mapped table.
#[repr(C)]
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct A64TaggedPages {
    entries: [A64TaggedPage; Self::ENTRIES],
}

impl A64TaggedPages {
    /// The number of the page selects the entry with its low bits.
    pub const INDEX_BITS: u32 = 6;
    pub const ENTRIES: usize = 1 << Self::INDEX_BITS;

    pub const EMPTY: Self = {
        let mut entries = [A64TaggedPage::empty(0); Self::ENTRIES];
        let mut index = 0;
        while index < Self::ENTRIES {
            entries[index] = A64TaggedPage::empty(index);
            index += 1;
        }
        Self { entries }
    };

    const fn index(va: u64) -> usize {
        (va >> 12) as usize % Self::ENTRIES
    }

    /// The entry for the page of `va`, if there is one.
    pub fn find(&self, va: u64) -> Option<A64TaggedPage> {
        let entry = self.entries[Self::index(va)];
        ((va ^ entry.page) & entry.compared == 0).then_some(entry)
    }

    pub fn insert(&mut self, entry: A64TaggedPage) {
        self.entries[Self::index(entry.page)] = entry;
    }

    /// Remove the entry for the page at `page`, an address without a tag.
    pub fn remove(&mut self, page: u64) {
        let index = Self::index(page);
        if self.entries[index].page == page {
            self.entries[index] = A64TaggedPage::empty(index);
        }
    }

    /// Remove the entries for whose page address `keep` does not hold.
    pub fn retain(&mut self, keep: impl Fn(u64) -> bool) {
        for (index, entry) in self.entries.iter_mut().enumerate() {
            if !keep(entry.page) {
                *entry = A64TaggedPage::empty(index);
            }
        }
    }

    pub fn clear(&mut self) {
        *self = Self::EMPTY;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::mem::offset_of;

    const TOP_BYTE: u64 = 0xff << 56;

    fn entry(page: u64, ignored: u64) -> A64TaggedPage {
        A64TaggedPage {
            page,
            compared: !(ignored | 0xfff),
            host: 0x7000_0000 | A64TaggedPage::CHECKED,
            tags: 0x100,
        }
    }

    #[test]
    fn offsets_match_the_layout() {
        assert_eq!(size_of::<A64TaggedPage>(), A64TaggedPage::SIZE);
        for (offset, expected) in [
            (offset_of!(A64TaggedPage, page), A64TaggedPage::PAGE_OFFSET),
            (
                offset_of!(A64TaggedPage, compared),
                A64TaggedPage::COMPARED_OFFSET,
            ),
            (offset_of!(A64TaggedPage, host), A64TaggedPage::HOST_OFFSET),
            (offset_of!(A64TaggedPage, tags), A64TaggedPage::TAGS_OFFSET),
        ] {
            assert_eq!(offset as i32, expected);
        }
    }

    #[test]
    fn an_empty_table_has_no_page() {
        let table = A64TaggedPages::EMPTY;
        for number in 0..3 * A64TaggedPages::ENTRIES as u64 {
            for va in [number << 12, !(number << 12), number << 12 | TOP_BYTE] {
                assert_eq!(table.find(va), None, "{va:#x}");
            }
        }
    }

    #[test]
    fn an_entry_ignores_only_the_bits_of_its_page() {
        let mut table = A64TaggedPages::EMPTY;
        let [user, kernel] = [0x1000, 0xffff_8000_0000_2000];
        let expected = [entry(user, TOP_BYTE), entry(kernel, 0)];
        expected.map(|entry| table.insert(entry));
        for (va, found) in [
            (user, Some(expected[0])),
            (user | 0xab << 56 | 0xfff, Some(expected[0])),
            (user | 1 << 55, None),
            (user + 0x1000, None),
            (user + ((A64TaggedPages::ENTRIES as u64) << 12), None),
            (kernel | 0x10, Some(expected[1])),
            (kernel ^ 0xf << 56, None),
        ] {
            assert_eq!(table.find(va), found, "{va:#x}");
        }
    }

    #[test]
    fn removed_pages_leave_the_others() {
        let pages = [0x1000, 0x2000, 0x3000];
        let filled = || {
            let mut table = A64TaggedPages::EMPTY;
            for page in pages {
                table.insert(entry(page, TOP_BYTE));
            }
            table
        };
        let present =
            |table: &A64TaggedPages| pages.map(|page| table.find(page | 0x5 << 56).is_some());

        let mut table = filled();
        table.remove(0x2000);
        // The page belongs to the slot of the first one.
        table.remove(0x1000 + ((A64TaggedPages::ENTRIES as u64) << 12));
        assert_eq!(present(&table), [true, false, true]);

        let mut table = filled();
        table.retain(|page| page >= 0x2000);
        assert_eq!(present(&table), [false, true, true]);

        let mut table = filled();
        table.clear();
        assert_eq!(table, A64TaggedPages::EMPTY);
    }
}
