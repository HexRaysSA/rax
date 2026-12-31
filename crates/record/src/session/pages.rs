//! Where the memory is that the recorded instructions of a machine use.
//!
//! Their loads and stores have virtual addresses, and so do the instructions. A
//! lane also reports the physical page behind each virtual one, when an
//! instruction is in it or uses it for the first time, and whenever the tables put
//! it somewhere else. For the second part it looks up the pages again that it
//! knows, after each instruction that makes the CPU give up cached translations:
//! until then, the CPU could use the old ones. If the CPU can use new ones without
//! that, the lane looks up the page of each access, and that of an instruction when
//! the one before it was in another page.

use crate::system::{Page, SystemEvent, Tables};
use crate::translation::{Key, keys};
use rax_core::attempt::{Flush, Frame, PAGE_BITS, Reach};
use std::collections::{BTreeMap, HashMap};

/// How a CPU translates addresses after it has run an instruction.
pub trait Translation {
    /// The tables that it uses.
    fn tables(&self) -> Option<Tables>;
    /// Where they put the page of `address`, or `None` if it is not mapped.
    fn find(&self, address: u64) -> Option<Frame>;
}

/// Number of pages in a block that one flush can concern, see [`Flush::Page`].
const BLOCK: u64 = 1 << 9;

/// Entries of [`Pages::recent`], a power of two.
const RECENT: usize = 1 << 8;

/// Flushes of single pages that a lane remembers for tables that are not in use.
const FLUSHED: usize = 1 << 16;

/// The known pages of one [`Key`].
#[derive(Default)]
struct Group {
    /// Number of the last flush of everything for which the pages were looked up.
    epoch: u64,
    /// The same for the flushes of single pages.
    flushed: usize,
    /// [`Tables::tag`] at that time. Another one can belong to new contents of
    /// the same tables.
    tag: u64,
    /// Where each virtual page is.
    pages: BTreeMap<u64, Page>,
}

pub(super) struct Pages {
    is_recorded: bool,
    /// Whether an access can find its page somewhere else although the CPU has not
    /// given up any translations. Then each one has to be looked up.
    is_volatile: bool,
    tables: Option<Tables>,
    groups: HashMap<Key, Group>,
    /// Virtual pages of the current tables that are known, plus one, and where
    /// they are.
    recent: Vec<(u64, Frame)>,
    /// The virtual page of the last instruction, plus one, or zero if it has to be
    /// looked up.
    code: u64,
    /// Flushes of all translations, and of those of single address spaces.
    flushes: (u64, u64),
    /// Addresses of single pages in the order of their flushes.
    flushed: Vec<u64>,
    /// Whether known pages of the current tables have to be looked up again.
    is_stale: bool,
}

impl Pages {
    pub fn new(is_recorded: bool, is_volatile: bool) -> Self {
        Self {
            is_recorded,
            is_volatile,
            tables: None,
            groups: HashMap::new(),
            recent: vec![Default::default(); if is_recorded { RECENT } else { 0 }],
            code: 0,
            flushes: (0, 0),
            flushed: Vec::new(),
            is_stale: false,
        }
    }

    /// Nothing is known any more.
    pub fn forget(&mut self) {
        if self.is_recorded {
            self.groups.clear();
            self.flushed.clear();
            self.recent.fill(Default::default());
            self.code = 0;
            self.is_stale = false;
        }
    }

    /// The next instruction uses `tables`.
    pub fn activate(&mut self, tables: Option<Tables>) {
        self.tables = tables;
        self.recent.fill(Default::default());
        self.code = 0;
        self.is_stale = self.is_recorded;
    }

    /// The CPU has given up these translations before or during the current
    /// instruction.
    #[inline]
    pub fn flush(&mut self, flushes: &[Flush]) {
        if !flushes.is_empty() && self.is_recorded {
            self.flush_now(flushes);
        }
    }

    #[cold]
    fn flush_now(&mut self, flushes: &[Flush]) {
        self.is_stale = true;
        for flush in flushes {
            match flush {
                Flush::Page(address) if self.flushed.len() < FLUSHED => {
                    self.flushed.push(*address);
                }
                Flush::Private => self.flushes.1 += 1,
                Flush::Page(_) | Flush::All => {
                    self.flushes = (self.flushes.0 + 1, self.flushes.1 + 1);
                    self.flushed.clear();
                    let groups = self.groups.values_mut();
                    groups.for_each(|group| group.flushed = 0);
                }
            }
        }
    }

    /// Which flushes the pages of a group have to take into account, and which tag
    /// their tables have now.
    fn state(&self, reach: Reach) -> (u64, u64) {
        match reach {
            Reach::Root => (self.flushes.1, self.tables.map_or(0, |tables| tables.tag)),
            Reach::Upper | Reach::Everywhere => (self.flushes.0, 0),
        }
    }

    /// Looks up everything again that a flush or other tables can have changed,
    /// and tells what has. The CPU has not run an instruction since then.
    #[inline]
    pub fn refresh(&mut self, translation: &dyn Translation, tell: impl FnMut(SystemEvent)) {
        if self.is_stale {
            self.is_stale = false;
            self.look_again(|address| translation.find(address), tell);
        }
    }

    /// The same after an instruction whose pages are not reported yet, if there
    /// was no opportunity before it. If it `can_change` the tables, there is none
    /// any more, and nothing is known about these pages.
    #[inline]
    pub fn catch_up(
        &mut self,
        can_change: bool,
        translation: &dyn Translation,
        tell: impl FnMut(SystemEvent),
    ) {
        if self.is_stale {
            self.is_stale = false;
            match can_change || translation.tables() != self.tables {
                true => self.look_again(|_| None, tell),
                false => self.look_again(|address| translation.find(address), tell),
            }
        }
    }

    #[cold]
    fn look_again(
        &mut self,
        find: impl Fn(u64) -> Option<Frame>,
        mut tell: impl FnMut(SystemEvent),
    ) {
        self.recent.fill(Default::default());
        self.code = 0;
        for key in keys(self.tables) {
            let state = self.state(key.0);
            let Some(group) = self.groups.get_mut(&key) else {
                continue;
            };
            let mut found = Vec::new();
            let mut look = |(page, known): (&u64, &Page)| {
                let frame = find(page << PAGE_BITS);
                // One of another kind belongs to another group.
                let now = frame.filter(|frame| frame.reach == key.0).map(Page::of);
                if now != Some(*known) {
                    found.push((*page, now));
                }
            };
            if (group.epoch, group.tag) != state {
                group.pages.iter().for_each(&mut look);
            } else {
                for address in &self.flushed[group.flushed..] {
                    let first = (address >> PAGE_BITS) & !(BLOCK - 1);
                    let block = first..=first + (BLOCK - 1);
                    group.pages.range(block).for_each(&mut look);
                }
            }
            (group.epoch, group.tag) = state;
            group.flushed = self.flushed.len();
            for (number, page) in found {
                let is_new = match page {
                    Some(page) => group.pages.insert(number, page) != Some(page),
                    None => group.pages.remove(&number).is_some(),
                };
                // A page can be in several flushed blocks.
                if is_new {
                    tell(SystemEvent::Translated {
                        number,
                        reach: key.0,
                        page,
                    });
                }
            }
        }
    }

    /// The current instruction uses the page of `address`. Tells where it is
    /// unless that is known. Returns false if it cannot be found out.
    #[inline]
    pub fn use_page(
        &mut self,
        address: u64,
        translation: &dyn Translation,
        tell: impl FnMut(SystemEvent),
    ) -> bool {
        let number = address >> PAGE_BITS;
        let (known, frame) = self.recent[number as usize % RECENT];
        let is_there = || {
            translation.tables() == self.tables
                && translation.find(number << PAGE_BITS) == Some(frame)
        };
        let is_known = known == number + 1 && (!self.is_volatile || is_there());
        is_known || self.use_page_now(number, translation, tell)
    }

    /// The same for the current instruction itself, which has `length` bytes at
    /// `address`.
    #[inline]
    pub fn use_code(
        &mut self,
        (address, length): (u64, u64),
        translation: &dyn Translation,
        mut tell: impl FnMut(SystemEvent),
    ) {
        let number = address >> PAGE_BITS;
        if self.code != number + 1 {
            let is_known = self.use_page(address, translation, &mut tell);
            self.code = if is_known { number + 1 } else { 0 };
        }
        let last = address.wrapping_add(length.saturating_sub(1));
        if last >> PAGE_BITS != number {
            self.use_page(last, translation, tell);
        }
    }

    #[cold]
    fn use_page_now(
        &mut self,
        number: u64,
        translation: &dyn Translation,
        mut tell: impl FnMut(SystemEvent),
    ) -> bool {
        let known = keys(self.tables).into_iter().find_map(|key| {
            let page = self.groups.get(&key)?.pages.get(&number)?;
            Some((key, *page))
        });
        let mut frame = known.map_or_else(Default::default, |(key, page)| Frame {
            number: page.frame,
            reach: key.0,
            is_device: page.is_device,
        });
        if known.is_none() || self.is_volatile {
            // The instruction can have selected other tables.
            if translation.tables() != self.tables {
                return false;
            }
            frame = match translation.find(number << PAGE_BITS) {
                Some(frame) => frame,
                None => return false,
            };
            let (reach, page) = (frame.reach, Page::of(frame));
            if known.map(|(key, page)| (key.0, page)) != Some((reach, page)) {
                if let Some((key, _)) = known.filter(|(key, _)| key.0 != reach) {
                    let group = self.groups.get_mut(&key).expect("it has the page");
                    group.pages.remove(&number);
                    tell(SystemEvent::Translated {
                        number,
                        reach: key.0,
                        page: None,
                    });
                }
                self.add(number, reach, page);
                tell(SystemEvent::Translated {
                    number,
                    reach,
                    page: Some(page),
                });
            }
        }
        self.recent[number as usize % RECENT] = (number + 1, frame);
        true
    }

    fn add(&mut self, number: u64, reach: Reach, page: Page) {
        let mut keys = keys(self.tables).into_iter();
        let key = keys.find(|key| key.0 == reach);
        let (epoch, tag) = self.state(reach);
        let flushed = self.flushed.len();
        let group = self.groups.entry(key.expect("all kinds have a key"));
        let group = group.or_insert_with(|| Group {
            epoch,
            flushed,
            tag,
            pages: BTreeMap::new(),
        });
        group.pages.insert(number, page);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::translation::IDENTITY;
    use std::cell::RefCell;

    /// Tables that map each page of `pages`, some of them for every root.
    #[derive(Default)]
    struct Guest {
        tables: Option<Tables>,
        pages: RefCell<HashMap<(u64, u64), Frame>>,
        lookups: RefCell<u32>,
    }

    impl Guest {
        fn select(&mut self, root: u64, tag: u64) -> Option<Tables> {
            let upper = 0;
            self.tables = Some(Tables { root, upper, tag });
            self.tables
        }

        fn map(&self, root: u64, page: u64, number: u64, reach: Reach) {
            let frame = Frame {
                number,
                reach,
                is_device: false,
            };
            self.pages.borrow_mut().insert((root, page), frame);
        }

        fn unmap(&self, root: u64, page: u64) {
            self.pages.borrow_mut().remove(&(root, page));
        }
    }

    impl Translation for Guest {
        fn tables(&self) -> Option<Tables> {
            self.tables
        }

        fn find(&self, address: u64) -> Option<Frame> {
            *self.lookups.borrow_mut() += 1;
            let page = address >> PAGE_BITS;
            let root = self.tables.map_or(IDENTITY, |tables| tables.root);
            let pages = self.pages.borrow();
            let everywhere = pages.get(&(0, page));
            pages.get(&(root, page)).or(everywhere).copied()
        }
    }

    /// The number of each page that was told, and of its frame.
    #[derive(Default)]
    struct Told(Vec<(u64, Option<u64>)>);

    impl Told {
        fn add(&mut self, event: SystemEvent) {
            let SystemEvent::Translated { number, page, .. } = event else {
                panic!("unexpected {event:?}");
            };
            self.0.push((number, page.map(|page| page.frame)));
        }

        fn take(&mut self) -> Vec<(u64, Option<u64>)> {
            std::mem::take(&mut self.0)
        }
    }

    fn use_all(pages: &mut Pages, guest: &Guest, told: &mut Told, numbers: &[u64]) {
        for number in numbers {
            assert!(pages.use_page((number << PAGE_BITS) + 5, guest, |event| told.add(event)));
        }
    }

    #[test]
    fn a_page_is_told_once_and_when_it_moves() {
        let (mut pages, mut told) = (Pages::new(true, false), Told::default());
        let mut guest = Guest::default();
        guest.map(IDENTITY, 1, 1, Reach::Root);
        pages.activate(None);
        pages.refresh(&guest, |event| told.add(event));
        use_all(&mut pages, &guest, &mut told, &[1, 1]);
        assert_eq!(told.take(), [(1, Some(1))]);

        pages.activate(guest.select(0x5000, 0));
        guest.map(0x5000, 1, 7, Reach::Root);
        guest.map(0x5000, 2, 8, Reach::Root);
        guest.map(0, 3, 9, Reach::Everywhere);
        pages.refresh(&guest, |event| told.add(event));
        use_all(&mut pages, &guest, &mut told, &[1, 2, 3, 1]);
        assert_eq!(told.take(), [(1, Some(7)), (2, Some(8)), (3, Some(9))]);
        assert!(!pages.use_page(0x4000, &guest, |event| told.add(event)));

        // The guest changes its tables, but the CPU can use the old ones until it
        // is told to give them up.
        guest.map(0x5000, 1, 70, Reach::Root);
        guest.unmap(0x5000, 2);
        guest.map(0, 3, 90, Reach::Everywhere);
        use_all(&mut pages, &guest, &mut told, &[1, 2, 3]);
        assert_eq!(told.take(), []);
        pages.flush(&[Flush::Private]);
        pages.refresh(&guest, |event| told.add(event));
        assert_eq!(told.take(), [(1, Some(70)), (2, None)]);
        pages.flush(&[Flush::All]);
        pages.refresh(&guest, |event| told.add(event));
        assert_eq!(told.take(), [(3, Some(90))]);
        guest.map(0x5000, 2, 80, Reach::Root);
        use_all(&mut pages, &guest, &mut told, &[2]);
        assert_eq!(told.take(), [(2, Some(80))]);
    }

    #[test]
    fn tables_that_are_not_in_use_are_looked_up_when_they_are() {
        let (mut pages, mut told) = (Pages::new(true, false), Told::default());
        let mut guest = Guest::default();
        for root in [0x5000, 0x6000] {
            for page in 0..2000 {
                guest.map(root, page, root + page, Reach::Root);
            }
            pages.activate(guest.select(root, root));
            pages.refresh(&guest, |event| told.add(event));
            use_all(&mut pages, &guest, &mut told, &[0, 511, 512, 1999]);
        }
        assert_eq!(told.take().len(), 8);
        guest.map(0x5000, 511, 1, Reach::Root);
        guest.map(0x5000, 1999, 2, Reach::Root);
        guest.map(0x6000, 511, 3, Reach::Root);
        // Only this block is looked up, in the current tables now and in the
        // others when they are used again.
        pages.flush(&[Flush::Page(0x3000), Flush::Page(0x4000)]);
        *guest.lookups.borrow_mut() = 0;
        pages.refresh(&guest, |event| told.add(event));
        assert_eq!(told.take(), [(511, Some(3))]);
        assert_eq!(*guest.lookups.borrow(), 4);
        pages.activate(guest.select(0x5000, 0x5000));
        pages.refresh(&guest, |event| told.add(event));
        assert_eq!(told.take(), [(511, Some(1))]);
        // The same tables with another tag can have other contents.
        pages.activate(guest.select(0x5000, 1));
        pages.refresh(&guest, |event| told.add(event));
        assert_eq!(told.take(), [(1999, Some(2))]);
        // Nothing has changed since then.
        *guest.lookups.borrow_mut() = 0;
        pages.activate(guest.select(0x6000, 0x6000));
        pages.refresh(&guest, |event| told.add(event));
        assert_eq!((told.take(), *guest.lookups.borrow()), (vec![], 0));
        pages.forget();
        use_all(&mut pages, &guest, &mut told, &[0]);
        assert_eq!(told.take(), [(0, Some(0x6000))]);
    }

    #[test]
    fn pages_that_were_not_looked_up_in_time_are_unknown() {
        // The CPU changes to these tables. Whether it has changed something in
        // them since then is not known.
        for (can_change, expected) in [(false, Some(70)), (true, None)] {
            let (mut pages, mut told) = (Pages::new(true, false), Told::default());
            let mut guest = Guest::default();
            guest.map(0x5000, 1, 7, Reach::Root);
            guest.map(0, 2, 9, Reach::Everywhere);
            pages.activate(guest.select(0x5000, 0));
            pages.refresh(&guest, |event| told.add(event));
            use_all(&mut pages, &guest, &mut told, &[1, 2]);
            told.take();
            pages.activate(guest.select(0x6000, 0));
            pages.refresh(&guest, |event| told.add(event));
            pages.flush(&[Flush::Private]);
            guest.map(0x5000, 1, 70, Reach::Root);
            pages.activate(guest.select(0x5000, 0));
            pages.catch_up(can_change, &guest, |event| told.add(event));
            assert_eq!(told.take(), [(1, expected)]);
            pages.catch_up(true, &guest, |event| told.add(event));
            assert_eq!(told.take(), []);
            // An instruction that selects other tables does not use a page with
            // them.
            pages.flush(&[Flush::All]);
            guest.select(0x6000, 0);
            pages.catch_up(false, &guest, |event| told.add(event));
            let known = expected.map(|_| (1, None));
            let expected: Vec<_> = known.into_iter().chain([(2, None)]).collect();
            assert_eq!(told.take(), expected);
            assert!(!pages.use_page(0x1000, &guest, |event| told.add(event)));
        }
    }

    #[test]
    fn a_page_can_get_another_reach() {
        let (mut pages, mut told) = (Pages::new(true, true), Vec::new());
        let mut guest = Guest::default();
        guest.map(0x5000, 1, 7, Reach::Root);
        pages.activate(guest.select(0x5000, 0));
        pages.refresh(&guest, |_| unreachable!());
        assert!(pages.use_page(0x1000, &guest, |event| told.push(event)));
        guest.map(0x5000, 1, 7, Reach::Everywhere);
        assert!(pages.use_page(0x1000, &guest, |event| told.push(event)));
        let page = Page {
            frame: 7,
            is_device: false,
        };
        let translated = |reach, page| SystemEvent::Translated {
            number: 1,
            reach,
            page,
        };
        let expected = [
            translated(Reach::Root, Some(page)),
            translated(Reach::Root, None),
            translated(Reach::Everywhere, Some(page)),
        ];
        assert_eq!(told, expected);
    }

    #[test]
    fn tables_that_others_change_are_always_looked_up() {
        let (mut pages, mut told) = (Pages::new(true, true), Told::default());
        let mut guest = Guest::default();
        guest.map(0x5000, 1, 7, Reach::Root);
        pages.activate(guest.select(0x5000, 0));
        pages.refresh(&guest, |event| told.add(event));
        use_all(&mut pages, &guest, &mut told, &[1, 1]);
        guest.map(0x5000, 1, 8, Reach::Root);
        use_all(&mut pages, &guest, &mut told, &[1, 1]);
        assert_eq!(told.take(), [(1, Some(7)), (1, Some(8))]);
        guest.unmap(0x5000, 1);
        assert!(!pages.use_page(0x1000, &guest, |event| told.add(event)));
        guest.map(0x5000, 1, 8, Reach::Root);
        guest.map(0x6000, 1, 8, Reach::Root);
        use_all(&mut pages, &guest, &mut told, &[1]);
        // The instruction has selected other tables.
        guest.select(0x6000, 0);
        assert!(!pages.use_page(0x1000, &guest, |event| told.add(event)));
        assert_eq!(told.take(), []);
    }

    #[test]
    fn the_page_of_instructions_is_looked_up_when_they_enter_it() {
        for is_volatile in [false, true] {
            let (mut pages, mut told) = (Pages::new(true, is_volatile), Told::default());
            let mut guest = Guest::default();
            guest.map(0x5000, 1, 7, Reach::Root);
            guest.map(0x5000, 2, 8, Reach::Root);
            guest.map(0, 3, 9, Reach::Everywhere);
            pages.activate(guest.select(0x5000, 0));
            pages.refresh(&guest, |event| told.add(event));
            for address in [0x1000, 0x1ffc, 0x1ffe, 0x2002] {
                pages.use_code((address, 4), &guest, |event| told.add(event));
            }
            assert_eq!(told.take(), [(1, Some(7)), (2, Some(8))]);
            *guest.lookups.borrow_mut() = 0;
            for address in [0x2004, 0x2ffc, 0x2000] {
                pages.use_code((address, 4), &guest, |event| told.add(event));
            }
            assert_eq!((told.take(), *guest.lookups.borrow()), (vec![], 0));
            // The page moves.
            guest.map(0x5000, 2, 80, Reach::Root);
            pages.flush(&[Flush::Page(0x2000)]);
            pages.refresh(&guest, |event| told.add(event));
            pages.use_code((0x2004, 4), &guest, |event| told.add(event));
            assert_eq!(told.take(), [(2, Some(80))]);
            // This instruction selects other tables, so that only the next one can
            // tell where its page is.
            let old = guest.tables;
            guest.select(0x6000, 0);
            pages.use_code((0x3000, 0), &guest, |event| told.add(event));
            assert_eq!(told.take(), []);
            guest.tables = old;
            pages.use_code((0x3004, 4), &guest, |event| told.add(event));
            assert_eq!(told.take(), [(3, Some(9))]);
            pages.forget();
            pages.use_code((0x3008, 4), &guest, |event| told.add(event));
            assert_eq!(told.take(), [(3, Some(9))]);
        }
    }

    #[test]
    fn many_flushes_of_single_pages_look_up_everything() {
        let (mut pages, mut told) = (Pages::new(true, false), Told::default());
        let mut guest = Guest::default();
        guest.map(0x5000, 1, 7, Reach::Root);
        guest.map(0, 5000, 9, Reach::Everywhere);
        pages.activate(guest.select(0x5000, 0));
        pages.refresh(&guest, |event| told.add(event));
        use_all(&mut pages, &guest, &mut told, &[1, 5000]);
        told.take();
        guest.unmap(0x5000, 1);
        guest.unmap(0, 5000);
        let far = Flush::Page(0x7000_0000);
        for _ in 0..FLUSHED {
            pages.flush(&[far]);
        }
        pages.refresh(&guest, |event| told.add(event));
        assert_eq!(told.take(), []);
        pages.flush(&[far]);
        pages.refresh(&guest, |event| told.add(event));
        assert_eq!(told.take(), [(1, None), (5000, None)]);
    }
}
