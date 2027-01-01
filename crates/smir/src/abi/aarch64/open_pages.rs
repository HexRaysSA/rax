//! Pages in which native code makes exclusive accesses without a call.
//!
//! The runtime adds a page after it has opened a granule there, see [`OpenGranule`]. A
//! load-exclusive finds the host address of its operand and the version of the granule
//! through the entry, and still has to find out whether the granule is open.
//!
//! [`OpenGranule`]: rax_memory::reservations::OpenGranule

/// One page of 4 KiB that is not in the ordinary table for stores.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct A64OpenPage {
    /// Its virtual address.
    pub page: u64,
    /// The host address of a byte minus its virtual address.
    pub host_addend: u64,
    /// The address of the `OpenGranule` for the first granule of the page.
    pub granules: u64,
    pub reserved: u64,
}

impl A64OpenPage {
    pub const SIZE: usize = 32;
    pub const PAGE_OFFSET: i32 = 0;
    pub const HOST_ADDEND_OFFSET: i32 = 8;
    pub const GRANULES_OFFSET: i32 = 16;

    /// The page address is not aligned, so no access finds it.
    const EMPTY: Self = Self {
        page: u64::MAX,
        host_addend: 0,
        granules: 0,
        reserved: 0,
    };
}

/// A direct-mapped table.
#[repr(C)]
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct A64OpenPages {
    entries: [A64OpenPage; Self::ENTRIES],
}

impl A64OpenPages {
    /// The number of the page selects the entry with its low bits.
    pub const INDEX_BITS: u32 = 2;
    pub const ENTRIES: usize = 1 << Self::INDEX_BITS;

    pub const EMPTY: Self = Self {
        entries: [A64OpenPage::EMPTY; Self::ENTRIES],
    };

    const fn index(va: u64) -> usize {
        (va >> 12) as usize % Self::ENTRIES
    }

    /// The entry for the page of `va`, if there is one.
    pub fn find(&self, va: u64) -> Option<A64OpenPage> {
        let entry = self.entries[Self::index(va)];
        (entry.page == va & !0xfff).then_some(entry)
    }

    pub fn insert(&mut self, entry: A64OpenPage) {
        self.entries[Self::index(entry.page)] = entry;
    }

    /// Remove the entries for whose page address `keep` does not hold.
    pub fn retain(&mut self, keep: impl Fn(u64) -> bool) {
        for entry in &mut self.entries {
            if !keep(entry.page) {
                *entry = A64OpenPage::EMPTY;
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

    fn entry(page: u64) -> A64OpenPage {
        A64OpenPage {
            page,
            host_addend: 0x7000_0000,
            granules: 0x1000,
            reserved: 0,
        }
    }

    #[test]
    fn offsets_match_the_layout() {
        assert_eq!(size_of::<A64OpenPage>(), A64OpenPage::SIZE);
        for (offset, expected) in [
            (offset_of!(A64OpenPage, page), A64OpenPage::PAGE_OFFSET),
            (
                offset_of!(A64OpenPage, host_addend),
                A64OpenPage::HOST_ADDEND_OFFSET,
            ),
            (
                offset_of!(A64OpenPage, granules),
                A64OpenPage::GRANULES_OFFSET,
            ),
        ] {
            assert_eq!(offset as i32, expected);
        }
    }

    #[test]
    fn a_table_forgets_the_pages_that_are_not_kept() {
        let mut table = A64OpenPages::EMPTY;
        for va in [0, 0x1fff, u64::MAX] {
            assert_eq!(table.find(va), None, "{va:#x}");
        }
        for page in [0x1000, 0x2000, 0x7000] {
            table.insert(entry(page));
        }
        assert_eq!(table.find(0x1fff), Some(entry(0x1000)));
        assert_eq!(table.find(0x5000), None, "other page of the entry");
        table.insert(entry(0x5000));
        assert_eq!(table.find(0x1000), None, "replaced");
        table.retain(|page| page != 0x2000);
        assert_eq!(table.find(0x2000), None);
        assert_eq!(table.find(0x7008), Some(entry(0x7000)));
        table.clear();
        assert_eq!(table, A64OpenPages::EMPTY);
    }
}
