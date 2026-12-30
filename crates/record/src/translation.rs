//! Where the virtual pages of a machine are, according to its recording.

use crate::system::{PAGE_BITS, Page, Reach, SystemEvent, Tables};
use std::collections::HashMap;

/// The tables to which a translation belongs: their kind and physical address.
/// Everything that does not depend on the current tables has the address zero.
pub(crate) type Key = (Reach, u64);

/// Stands for the root of a CPU that does not translate addresses.
pub(crate) const IDENTITY: u64 = u64::MAX;

/// The keys of all translations that a CPU can use with these tables. A page has
/// a translation under one of them. While it moves from one to another, the first
/// one counts.
#[inline]
pub(crate) fn keys(tables: Option<Tables>) -> [Key; 3] {
    let (root, upper) = tables.map_or((IDENTITY, 0), |tables| (tables.root, tables.upper));
    [
        (Reach::Root, root),
        (Reach::Upper, upper),
        (Reach::Everywhere, 0),
    ]
}

/// The offset of an address in its page.
#[inline]
pub(crate) fn offset(address: u64) -> u64 {
    address & ((1 << PAGE_BITS) - 1)
}

/// The parts of a range of addresses that lie in one page each, as address and
/// length. The range can wrap around at the end of the address space.
#[inline]
pub(crate) fn in_pages(address: u64, length: u64) -> impl Iterator<Item = (u64, u64)> {
    let mut done = 0;
    std::iter::from_fn(move || {
        let start = address.wrapping_add(done);
        let part = ((1 << PAGE_BITS) - offset(start)).min(length - done);
        done += part;
        (part != 0).then_some((start, part))
    })
}

/// What a reader of a lane knows about the pages of a machine.
#[derive(Debug, Default)]
pub struct Translations {
    /// Those of the CPU that runs.
    tables: Option<Tables>,
    pages: HashMap<Key, HashMap<u64, Page>>,
    /// The last page that was looked up, and where it is.
    last: Option<(u64, Option<Page>)>,
}

impl Translations {
    /// Takes `event` into account, which can be of any kind.
    pub fn apply(&mut self, event: &SystemEvent) {
        match event {
            SystemEvent::Space(tables) => self.tables = *tables,
            SystemEvent::Translated {
                number,
                reach,
                page,
            } => {
                let keys = keys(self.tables);
                let key = keys.into_iter().find(|key| key.0 == *reach);
                let pages = self.pages.entry(key.expect("all kinds have a key"));
                let pages = pages.or_default();
                match page {
                    Some(page) => pages.insert(*number, *page),
                    None => pages.remove(number),
                };
            }
            _ => return,
        }
        self.last = None;
    }

    /// Forgets where the pages are. This happens at a window or a gap, and when
    /// all of the memory becomes unknown.
    pub fn clear(&mut self) {
        self.pages.clear();
        self.last = None;
    }

    /// The page of the virtual `address`, if it is known.
    pub fn page(&mut self, address: u64) -> Option<Page> {
        let number = address >> PAGE_BITS;
        if let Some((last, page)) = self.last
            && last == number
        {
            return page;
        }
        let find = |key| self.pages.get(&key)?.get(&number).copied();
        let page = keys(self.tables).into_iter().find_map(find);
        self.last = Some((number, page));
        page
    }

    /// The physical address of the virtual `address`, if it is known and is that
    /// of memory.
    pub fn memory(&mut self, address: u64) -> Option<u64> {
        let page = self.page(address).filter(|page| !page.is_device)?;
        Some(page.frame << PAGE_BITS | offset(address))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn translated(number: u64, reach: Reach, frame: Option<u64>) -> SystemEvent {
        let page = frame.map(|frame| Page {
            frame,
            is_device: frame == 0xfee00,
        });
        SystemEvent::Translated {
            number,
            reach,
            page,
        }
    }

    fn space(root: u64, upper: u64) -> SystemEvent {
        let tag = 0;
        SystemEvent::Space(Some(Tables { root, upper, tag }))
    }

    #[test]
    fn a_page_belongs_to_the_tables_that_are_in_use() {
        let mut pages = Translations::default();
        pages.apply(&translated(1, Reach::Root, Some(1)));
        assert_eq!(
            (pages.memory(0x1fff), pages.memory(0x2000)),
            (Some(0x1fff), None)
        );
        pages.apply(&space(0x5000, 0x8000));
        assert_eq!(pages.memory(0x1000), None);
        pages.apply(&translated(1, Reach::Root, Some(7)));
        pages.apply(&translated(2, Reach::Upper, Some(8)));
        pages.apply(&translated(3, Reach::Everywhere, Some(9)));
        pages.apply(&translated(4, Reach::Everywhere, Some(0xfee00)));
        let mut find = |pages: &mut Translations| {
            [0x1001, 0x2002, 0x3003, 0x4004].map(|address| pages.memory(address))
        };
        let all = [Some(0x7001), Some(0x8002), Some(0x9003), None];
        assert_eq!(find(&mut pages), all);
        assert!(pages.page(0x4004).unwrap().is_device);
        // Another process with the same tables for the upper addresses.
        pages.apply(&space(0x6000, 0x8000));
        assert_eq!(find(&mut pages), [None, all[1], all[2], None]);
        pages.apply(&translated(2, Reach::Upper, None));
        pages.apply(&space(0x5000, 0x8000));
        assert_eq!(find(&mut pages), [all[0], None, all[2], None]);
        pages.apply(&SystemEvent::Space(None));
        assert_eq!(pages.memory(0x1234), Some(0x1234));
        pages.clear();
        assert_eq!(pages.page(0x1234), None);
    }

    #[test]
    fn ranges_are_split_at_pages() {
        let parts = |address, length| in_pages(address, length).collect::<Vec<_>>();
        assert_eq!(parts(0x1ff8, 8), [(0x1ff8, 8)]);
        assert_eq!(
            parts(0x1ff8, 0x1010),
            [(0x1ff8, 8), (0x2000, 0x1000), (0x3000, 8)]
        );
        assert_eq!(parts(u64::MAX, 2), [(u64::MAX, 1), (0, 1)]);
        assert_eq!(parts(5, 0), []);
    }
}
