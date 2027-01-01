//! Known translations of pages with a Device memory type.
//!
//! Native code leaves every access to such a page to the interpreter, which makes it
//! through the memory system at the exact instruction. These entries only spare the
//! callback and the interpreter the walks of the translation tables that show what the
//! page is and where it maps to. Everything else about the access stays as it was: its
//! alignment check, the handler of the device, and the end of code in RAM that has a
//! Device memory type.
//!
//! The entries belong to a [`LevelTlb`](super::tlb::LevelTlb), have the permissions of
//! its exception level and leave it together with the entries for RAM.

/// Entries for each of loads and stores. The registers of a device are in one page or
/// in neighbours.
const ENTRIES: usize = 16;

/// The page of an entry without a translation.
const NO_PAGE: u64 = u64::MAX;

#[derive(Clone, Copy)]
struct DevicePage {
    page: u64,
    physical: u64,
}

impl DevicePage {
    const NONE: Self = Self {
        page: NO_PAGE,
        physical: 0,
    };
}

/// The Device pages of one exception level for loads and for stores.
pub(super) struct DevicePages {
    kinds: [[DevicePage; ENTRIES]; 2],
    is_empty: bool,
}

impl DevicePages {
    pub(super) const EMPTY: Self = Self {
        kinds: [[DevicePage::NONE; ENTRIES]; 2],
        is_empty: true,
    };

    fn slot(va: u64) -> usize {
        (va >> 12) as usize % ENTRIES
    }

    /// Physical address of the `bytes` bytes at `va`, an address without a tag, if the
    /// exception level may load or store them and they are in one known Device page.
    #[inline]
    pub(super) fn address(&self, va: u64, bytes: usize, write: bool) -> Option<u64> {
        let entry = self.kinds[usize::from(write)][Self::slot(va)];
        let offset = va & 0xfff;
        (entry.page == va & !0xfff && offset + bytes as u64 <= 4096)
            .then_some(entry.physical + offset)
    }

    /// Map the page `va_page` to the one at `physical`.
    pub(super) fn insert(&mut self, va_page: u64, physical: u64, write: bool) {
        debug_assert_eq!((va_page | physical) & 0xfff, 0);
        self.kinds[usize::from(write)][Self::slot(va_page)] = DevicePage {
            page: va_page,
            physical,
        };
        self.is_empty = false;
    }

    pub(super) fn clear(&mut self) {
        if !self.is_empty {
            *self = Self::EMPTY;
        }
    }

    /// Drop the page of `va`.
    pub(super) fn remove(&mut self, va: u64) {
        for kind in &mut self.kinds {
            let entry = &mut kind[Self::slot(va)];
            if entry.page == va & !0xfff {
                *entry = DevicePage::NONE;
            }
        }
    }

    /// Drop the pages for whose address `keep` does not hold.
    pub(super) fn retain(&mut self, keep: impl Fn(u64) -> bool) {
        if self.is_empty {
            return;
        }
        for entry in self.kinds.iter_mut().flatten() {
            if entry.page != NO_PAGE && !keep(entry.page) {
                *entry = DevicePage::NONE;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const PAGE: u64 = 0xffff_8000_1234_5000;
    const PHYSICAL: u64 = 0x0900_0000;

    #[test]
    fn an_entry_serves_the_accesses_inside_its_page() {
        let mut pages = DevicePages::EMPTY;
        assert_eq!(pages.address(PAGE, 4, false), None);
        assert_eq!(pages.address(u64::MAX, 1, false), None);

        pages.insert(PAGE, PHYSICAL, false);
        assert_eq!(pages.address(PAGE + 0x18, 4, false), Some(PHYSICAL + 0x18));
        assert!(pages.address(PAGE + 0xffc, 4, false).is_some());
        assert_eq!(pages.address(PAGE + 0xffd, 4, false), None);
        assert_eq!(pages.address(PAGE + 0x18, 4, true), None);
        // The next page with the same place in the table.
        assert_eq!(pages.address(PAGE + 0x1_0000, 4, false), None);
    }

    #[test]
    fn pages_leave_on_their_own_or_together() {
        let mut pages = DevicePages::EMPTY;
        for write in [false, true] {
            pages.insert(PAGE, PHYSICAL, write);
            pages.insert(PAGE + 0x1000, PHYSICAL + 0x1000, write);
        }

        pages.retain(|page| page != PAGE);
        for write in [false, true] {
            assert_eq!(pages.address(PAGE, 1, write), None);
            let next = pages.address(PAGE + 0x1000, 1, write);
            assert_eq!(next, Some(PHYSICAL + 0x1000));
        }

        // Another page with the same place stays.
        pages.remove(PAGE + 0x1_1000);
        assert!(pages.address(PAGE + 0x1000, 1, false).is_some());
        pages.remove(PAGE + 0x1000);
        for write in [false, true] {
            assert_eq!(pages.address(PAGE + 0x1000, 1, write), None);
            pages.insert(PAGE + 0x1000, PHYSICAL + 0x1000, write);
        }

        pages.clear();
        for write in [false, true] {
            assert_eq!(pages.address(PAGE + 0x1000, 1, write), None);
        }
    }
}
