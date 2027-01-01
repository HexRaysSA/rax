//! Direct-mapped host pointers for native loads and stores.
//!
//! One [`FastTlb`] holds the translations of one data address space. Entries
//! are added only after the architectural access they stand for succeeded, so a
//! hit already has the permissions and the A and D bits of that access.

use rax_smir::abi::recent_pages::RecentPages;
use rax_smir::abi::riscv::address_space::RV_SPACES;
use rax_smir::abi::riscv::{RV_FAST_TLB_MASK, RV_FAST_TLB_SIZE, RvFastTlbEntry, RvFastTlbTable};

use super::hash::NumberMap;
use crate::memory::Sv39;

pub(super) const PAGE_SIZE: u64 = 4096;
pub(super) const PAGE_OFFSET: u64 = PAGE_SIZE - 1;

/// Number of data address spaces that keep their entries across switches. One
/// process has three of them: user mode, and supervisor mode without and with
/// SUM. Another one is for untranslated accesses. The arrays of one take 32 KiB
/// and exist only after its first use.
const CONTEXTS: usize = 3 * RV_SPACES + 1;
/// Above this number of entries it is faster to clear both arrays.
const TRACKED_SLOTS: usize = 256;
/// Words of a set with one bit for each slot of both arrays.
const SLOT_WORDS: usize = 2 * RV_FAST_TLB_SIZE / 64;

fn empty_table() -> Box<RvFastTlbTable> {
    Box::new(RvFastTlbTable {
        recent: RecentPages::EMPTY,
        table: [RvFastTlbEntry::INVALID; RV_FAST_TLB_SIZE],
    })
}

fn slot(page: u64) -> usize {
    ((page >> 12) & RV_FAST_TLB_MASK) as usize
}

/// Read and write entries of one data address space.
///
/// Native code copies entries to the recent pages in front of each array. A page can
/// be there although another one has taken its slot. So whatever drops an entry also
/// drops the page there, without a look at the array. The recent pages are empty when
/// no slot is filled.
struct FastTlb {
    read: Box<RvFastTlbTable>,
    write: Box<RvFastTlbTable>,
    /// Slots filled since the last flush in either array. More than
    /// [`TRACKED_SLOTS`] stands for an unknown set.
    filled: Vec<u16>,
    /// Slots with an entry that every address space has. Those of the write array
    /// follow those of the read array.
    global: [u64; SLOT_WORDS],
}

/// Position of a slot in [`FastTlb::global`].
fn global_position(index: usize, write: bool) -> (usize, u64) {
    let position = index + usize::from(write) * RV_FAST_TLB_SIZE;
    (position / 64, 1 << (position % 64))
}

impl FastTlb {
    fn new() -> Self {
        Self {
            read: empty_table(),
            write: empty_table(),
            filled: Vec::with_capacity(TRACKED_SLOTS + 1),
            global: [0; SLOT_WORDS],
        }
    }

    /// Addresses of the read and write arrays.
    fn addresses(&self) -> (u64, u64) {
        (self.read.address(), self.write.address())
    }

    fn flush(&mut self) {
        for table in [&mut self.read, &mut self.write] {
            table.recent.clear();
            if self.filled.len() > TRACKED_SLOTS {
                table.table.fill(RvFastTlbEntry::INVALID);
            } else {
                for &index in &self.filled {
                    table.table[usize::from(index)] = RvFastTlbEntry::INVALID;
                }
            }
        }
        self.filled.clear();
    }

    /// Drop the entries that not every address space has.
    fn flush_own(&mut self) {
        // Which of the recent pages every address space has is not known.
        self.read.recent.clear();
        self.write.recent.clear();
        let drop_own = |tlb: &mut Self, index: usize| {
            for write in [false, true] {
                let (word, bit) = global_position(index, write);
                if tlb.global[word] & bit == 0 {
                    tlb.table(write).table[index] = RvFastTlbEntry::INVALID;
                }
            }
        };
        if self.filled.len() > TRACKED_SLOTS {
            (0..RV_FAST_TLB_SIZE).for_each(|index| drop_own(self, index));
            return;
        }
        let mut filled = std::mem::take(&mut self.filled);
        filled.retain(|&index| {
            let index = usize::from(index);
            drop_own(self, index);
            [&self.read, &self.write]
                .iter()
                .any(|table| table.table[index] != RvFastTlbEntry::INVALID)
        });
        self.filled = filled;
    }

    /// Drop the entries for `page`, without `global` only those that not every
    /// address space has.
    fn flush_page(&mut self, page: u64, global: bool) {
        let index = slot(page);
        for write in [false, true] {
            let (word, bit) = global_position(index, write);
            let is_global = self.global[word] & bit != 0;
            let table = self.table(write);
            table.recent.remove(page);
            let entry = &mut table.table[index];
            if entry.vpage_tag == page && (global || !is_global) {
                *entry = RvFastTlbEntry::INVALID;
            }
        }
    }

    fn table(&mut self, write: bool) -> &mut RvFastTlbTable {
        if write {
            &mut self.write
        } else {
            &mut self.read
        }
    }

    fn insert(&mut self, page: u64, host_page: *mut u8, write: bool, is_global: bool) {
        debug_assert_eq!(page & PAGE_OFFSET, 0);
        let index = slot(page);
        let (word, bit) = global_position(index, write);
        if is_global {
            self.global[word] |= bit;
        } else {
            self.global[word] &= !bit;
        }
        let entry = RvFastTlbEntry {
            vpage_tag: page,
            host_addend: (host_page as u64).wrapping_sub(page),
        };
        let table = self.table(write);
        if table.table[index] != entry {
            // The page can lead to another host page than before.
            table.recent.remove(page);
        }
        table.table[index] = entry;
        if self.filled.len() <= TRACKED_SLOTS {
            self.filled.push(index as u16);
        }
    }

    fn flush_writes(&mut self) {
        self.write.recent.clear();
        if self.filled.len() > TRACKED_SLOTS {
            self.write.table.fill(RvFastTlbEntry::INVALID);
        } else {
            for &index in &self.filled {
                self.write.table[usize::from(index)] = RvFastTlbEntry::INVALID;
            }
        }
    }

    /// Drop the write entries for the page at `host_page`.
    fn evict_writes(&mut self, host_page: u64) {
        self.write.recent.remove_host_page(host_page);
        let evict = |entry: &mut RvFastTlbEntry| {
            if entry.vpage_tag.wrapping_add(entry.host_addend) == host_page {
                *entry = RvFastTlbEntry::INVALID;
            }
        };
        if self.filled.len() > TRACKED_SLOTS {
            self.write.table.iter_mut().for_each(evict);
        } else {
            for &index in &self.filled {
                evict(&mut self.write.table[usize::from(index)]);
            }
        }
    }
}

/// A 4 KiB page and the size of the page table entry that maps it.
#[derive(Clone, Copy)]
pub(super) struct MappedPage {
    pub address: u64,
    pub size_log2: u32,
    /// Whether every address space has the page.
    pub is_global: bool,
}

/// Virtual ranges that one page table entry maps to more than 4 KiB. A fence for
/// any address of such a range affects all of it.
#[derive(Default)]
pub(super) struct LargePages {
    /// Base address and binary logarithm of the size.
    ranges: Vec<(u64, u32)>,
    /// There were too many ranges, and every address counts as part of one.
    is_full: bool,
}

impl LargePages {
    const MAX_RANGES: usize = 64;

    pub fn insert(&mut self, page: MappedPage) {
        let range = (
            page.address >> page.size_log2 << page.size_log2,
            page.size_log2,
        );
        let is_small = page.size_log2 <= PAGE_SIZE.trailing_zeros();
        if is_small || self.is_full || self.ranges.contains(&range) {
            return;
        }
        if self.ranges.len() == Self::MAX_RANGES {
            self.is_full = true;
        } else {
            self.ranges.push(range);
        }
    }

    pub fn contains(&self, address: u64) -> bool {
        self.is_full
            || self
                .ranges
                .iter()
                .any(|&(base, size_log2)| (address ^ base) >> size_log2 == 0)
    }

    pub fn clear(&mut self) {
        self.ranges.clear();
        self.is_full = false;
    }
}

/// The fast TLBs of a hart's recent data address spaces.
#[derive(Default)]
pub(crate) struct DataTlbs {
    contexts: Vec<(Option<Sv39>, FastTlb)>,
    /// Positions in `contexts` of the data address spaces by [`Sv39::key`].
    positions: NumberMap<u64, usize>,
    /// The position for untranslated accesses.
    untranslated: Option<usize>,
    /// Bit `n` is set while the arrays of context `n` can have entries.
    filled: [u64; CONTEXTS.div_ceil(64)],
    /// The address space that gets new entries.
    selected: Option<Sv39>,
    /// Where `selected` was found last.
    current: usize,
    next_victim: usize,
    /// Large pages behind entries of any address space.
    large_pages: LargePages,
    /// The host page of the last [`Self::evict_writes`] while it still has no
    /// write entry.
    evicted: Option<usize>,
}

impl DataTlbs {
    /// Position of the arrays of `translation`, if it has some.
    fn position(&self, translation: Option<Sv39>) -> Option<usize> {
        match (translation, self.contexts.get(self.current)) {
            (None, _) => self.untranslated,
            (_, Some((owner, _))) if *owner == translation => Some(self.current),
            (Some(space), _) => self.positions.get(&space.key()).copied(),
        }
    }

    fn set_position(&mut self, translation: Option<Sv39>, position: usize) {
        match translation {
            None => self.untranslated = Some(position),
            Some(space) => {
                self.positions.insert(space.key(), position);
            }
        }
    }

    /// Change the arrays that can have entries.
    fn change_filled(&mut self, change: impl Fn(Option<Sv39>, &mut FastTlb)) {
        for (index, word) in self.filled.iter_mut().enumerate() {
            let mut rest = *word;
            while rest != 0 {
                let bit = rest & rest.wrapping_neg();
                rest ^= bit;
                let position = 64 * index + bit.trailing_zeros() as usize;
                let (owner, tlb) = &mut self.contexts[position];
                change(*owner, tlb);
                if tlb.filled.is_empty() {
                    *word ^= bit;
                }
            }
        }
    }

    /// Add new entries to the arrays of `translation` while it has some.
    pub(super) fn select(&mut self, translation: Option<Sv39>) {
        self.selected = translation;
    }

    /// Addresses of the read and write arrays of `translation`, if it has them
    /// already. They stay valid until [`Self::allocate`] returns another owner.
    pub(super) fn find(&self, translation: Option<Sv39>) -> Option<(u64, u64)> {
        self.position(translation)
            .map(|position| self.contexts[position].1.addresses())
    }

    /// Give `translation`, which has none, arrays without entries. Returns their
    /// addresses and the `satp` of the address space that lost them. It is not
    /// `satp`, and untranslated accesses keep theirs as well.
    pub(super) fn allocate(
        &mut self,
        translation: Option<Sv39>,
        satp: u64,
    ) -> ((u64, u64), Option<u64>) {
        debug_assert!(self.position(translation).is_none());
        if self.contexts.len() < CONTEXTS {
            let tlb = FastTlb::new();
            let addresses = tlb.addresses();
            self.set_position(translation, self.contexts.len());
            self.contexts.push((translation, tlb));
            return (addresses, None);
        }
        // An address space has fewer arrays than there are.
        let mut position = self.next_victim;
        let displaced = loop {
            match self.contexts[position].0 {
                Some(owner) if owner.satp() != satp => break owner,
                _ => position = (position + 1) % CONTEXTS,
            }
        };
        self.next_victim = (position + 1) % CONTEXTS;
        self.positions.remove(&displaced.key());
        self.set_position(translation, position);
        let (owner, tlb) = &mut self.contexts[position];
        *owner = translation;
        tlb.flush();
        (tlb.addresses(), Some(displaced.satp()))
    }

    /// Record that `page` of the selected address space is backed by `host_page`
    /// and permits the access.
    pub(super) fn insert(&mut self, page: MappedPage, host_page: *mut u8, write: bool) {
        let Some(position) = self.position(self.selected) else {
            return;
        };
        if write && self.evicted == Some(host_page as usize) {
            self.evicted = None;
        }
        self.current = position;
        let tlb = &mut self.contexts[position].1;
        tlb.insert(page.address, host_page, write, page.is_global);
        self.filled[position / 64] |= 1 << (position % 64);
        self.large_pages.insert(page);
    }

    /// Drop every entry of every address space.
    pub(super) fn flush(&mut self) {
        self.change_filled(|_, tlb| tlb.flush());
        self.large_pages.clear();
    }

    /// Drop the entries that depend on the page table entry for `address`, with
    /// `asid` only those that no address space with another identifier has.
    pub(super) fn flush_address(&mut self, address: u64, asid: Option<u16>) {
        if self.large_pages.contains(address) {
            match asid {
                Some(asid) => self.flush_space(asid),
                None => self.flush_translated(),
            }
            return;
        }
        let page = address & !PAGE_OFFSET;
        self.change_filled(|owner, tlb| {
            let is_affected = |owner: Sv39| asid.is_none_or(|asid| owner.asid() == asid);
            if owner.is_some_and(is_affected) {
                tlb.flush_page(page, asid.is_none());
            }
        });
    }

    /// Drop the entries of the address spaces with the identifier `asid` that
    /// not every address space has.
    pub(super) fn flush_space(&mut self, asid: u16) {
        self.change_filled(|owner, tlb| {
            if owner.is_some_and(|space| space.asid() == asid) {
                tlb.flush_own();
            }
        });
    }

    /// Drop the entries that come from page tables.
    pub(super) fn flush_translated(&mut self) {
        self.change_filled(|owner, tlb| {
            if owner.is_some() {
                tlb.flush();
            }
        });
        self.large_pages.clear();
    }

    /// Drop the write entries for `host_page` at every guest address.
    pub(super) fn evict_writes(&mut self, host_page: *mut u8) {
        // Harts keep reservations that they do not use for a long time.
        if self.evicted == Some(host_page as usize) {
            return;
        }
        self.evicted = Some(host_page as usize);
        self.change_filled(|_, tlb| tlb.evict_writes(host_page as u64));
    }

    /// Drop the write entries of every address space. Any of them can alias a
    /// page that must now report its stores.
    pub(super) fn flush_writes(&mut self) {
        self.change_filled(|_, tlb| tlb.flush_writes());
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rax_model_riscv::Priv;

    fn space(root: u64) -> Option<Sv39> {
        Some(Sv39::for_test(root, Priv::Supervisor))
    }

    fn tag(array: u64, page: u64) -> u64 {
        // SAFETY: The tests pass an array address returned by `enter`, whose
        // owner outlives the read.
        unsafe { (*(array as *const RvFastTlbEntry).add(slot(page))).vpage_tag }
    }

    fn small(address: u64) -> MappedPage {
        MappedPage {
            address,
            size_log2: 12,
            is_global: false,
        }
    }

    /// Make the arrays of `space` current, which it gets if it has none.
    fn enter(tlbs: &mut DataTlbs, space: Option<Sv39>) -> (u64, u64) {
        let arrays = match tlbs.find(space) {
            Some(arrays) => arrays,
            None => tlbs.allocate(space, space.map_or(0, Sv39::satp)).0,
        };
        tlbs.select(space);
        arrays
    }

    /// `SFENCE.VMA` for an address affects every 4 KiB page that was filled from
    /// the same page table entry, and no other.
    #[test]
    fn a_flushed_address_takes_its_whole_large_page() {
        let mut page = [0u8; 1];
        let host = page.as_mut_ptr();
        let mut tlbs = DataTlbs::default();
        let (read, write) = enter(&mut tlbs, space(1));
        tlbs.insert(small(0x5000), host, false);
        tlbs.insert(small(0x5000), host, true);
        tlbs.insert(small(0x6000), host, false);
        tlbs.flush_address(0x5abc, None);
        assert_eq!(
            (tag(read, 0x5000), tag(write, 0x5000)),
            (u64::MAX, u64::MAX)
        );
        assert_eq!(tag(read, 0x6000), 0x6000);

        let large = MappedPage {
            address: 0x4020_7000,
            size_log2: 21,
            is_global: false,
        };
        tlbs.insert(large, host, true);
        tlbs.flush_address(0x4040_0000, None);
        assert_eq!(tag(write, 0x4020_7000), 0x4020_7000);
        tlbs.flush_address(0x403f_f000, None);
        assert_eq!(tag(write, 0x4020_7000), u64::MAX);
    }

    /// `SFENCE.VMA` with an identifier leaves other address spaces and what all
    /// of them have.
    #[test]
    fn a_flushed_space_leaves_the_others_and_global_pages() {
        let mut page = [0u8; 1];
        let host = page.as_mut_ptr();
        let global = |address| MappedPage {
            is_global: true,
            ..small(address)
        };
        // Both with a known and with an unknown set of filled slots.
        for repetitions in [1, TRACKED_SLOTS + 1] {
            let mut tlbs = DataTlbs::default();
            let arrays = [3u64, 4].map(|asid| {
                let arrays = enter(&mut tlbs, space(asid << 44 | 1));
                for _ in 0..repetitions {
                    tlbs.insert(small(0x5000), host, false);
                    tlbs.insert(global(0x5000), host, true);
                    tlbs.insert(global(0x6000), host, false);
                    tlbs.insert(small(0x7000), host, true);
                }
                arrays
            });
            let tags = |(read, write)| {
                [
                    (read, 0x5000),
                    (write, 0x5000),
                    (read, 0x6000),
                    (write, 0x7000),
                ]
                .map(|(array, page)| tag(array, page) == page)
            };
            tlbs.flush_address(0x5000, Some(3));
            assert_eq!(tags(arrays[0]), [false, true, true, true]);
            assert_eq!(tags(arrays[1]), [true; 4]);
            tlbs.flush_space(3);
            assert_eq!(tags(arrays[0]), [false, true, true, false]);
            assert_eq!(tags(arrays[1]), [true; 4]);
            tlbs.flush_address(0x6000, None);
            for array in arrays {
                assert!(!tags(array)[2]);
            }
            // The slot has another page now.
            tlbs.insert(small(0x6000), host, false);
            tlbs.flush_space(4);
            assert_eq!(tags(arrays[1]), [false, true, false, false]);
            tlbs.flush();
            for array in arrays {
                assert_eq!(tags(array), [false; 4]);
            }
        }
    }

    #[test]
    fn address_spaces_keep_separate_entries_until_a_flush() {
        let mut page = [0u8; 1];
        let host = page.as_mut_ptr();
        let mut tlbs = DataTlbs::default();
        enter(&mut tlbs, space(1));
        tlbs.insert(small(0x5000), host, false);
        tlbs.insert(small(0x5000), host, true);
        let (read, _) = enter(&mut tlbs, space(2));
        assert_eq!(tag(read, 0x5000), u64::MAX);
        tlbs.insert(small(0x6000), host, true);
        let (read, write) = enter(&mut tlbs, space(1));
        assert_eq!((tag(read, 0x5000), tag(write, 0x5000)), (0x5000, 0x5000));

        tlbs.flush_writes();
        let (read, write) = enter(&mut tlbs, space(1));
        assert_eq!((tag(read, 0x5000), tag(write, 0x5000)), (0x5000, u64::MAX));
        let (_, write) = enter(&mut tlbs, space(2));
        assert_eq!(tag(write, 0x6000), u64::MAX);

        let (untranslated, _) = enter(&mut tlbs, None);
        tlbs.insert(small(0x7000), host, false);
        tlbs.flush_translated();
        let (read, _) = enter(&mut tlbs, space(1));
        assert_eq!(tag(read, 0x5000), u64::MAX);
        assert_eq!(tag(untranslated, 0x7000), 0x7000);
        tlbs.flush();
        assert_eq!(tag(untranslated, 0x7000), u64::MAX);
    }

    /// Whatever drops an entry also drops the page that native code has copied from
    /// it, even if another page has taken the slot of the entry since.
    #[test]
    fn recent_pages_leave_with_their_entries() {
        const NEAR: u64 = 0x5000;
        const FAR: u64 = NEAR + RV_FAST_TLB_SIZE as u64 * PAGE_SIZE;
        const OTHER: u64 = 0x6000;
        let mut pages = [0u8; 3];
        let host = |index: usize, pages: &mut [u8; 3]| &raw mut pages[index];
        let kept = |tlb: &FastTlb, write: bool| {
            let table = if write { &tlb.write } else { &tlb.read };
            [0, 1].map(|index| table.recent.page(index).is_some())
        };
        type Change = fn(&mut FastTlb, *mut u8);
        // What remains of NEAR and OTHER among the reads and the writes.
        let changes: [(&str, Change, [[bool; 2]; 2]); 8] = [
            ("flush", |tlb, _| tlb.flush(), [[false; 2]; 2]),
            ("flush_own", |tlb, _| tlb.flush_own(), [[false; 2]; 2]),
            (
                "flush_page",
                |tlb, _| tlb.flush_page(NEAR, true),
                [[false, true]; 2],
            ),
            (
                "flush_page of one address space",
                |tlb, _| tlb.flush_page(NEAR, false),
                [[false, true]; 2],
            ),
            (
                "flush_writes",
                |tlb, _| tlb.flush_writes(),
                [[true; 2], [false; 2]],
            ),
            (
                "evict_writes",
                |tlb, near| tlb.evict_writes(near as u64),
                [[true; 2], [false, true]],
            ),
            (
                "insert of another host page",
                |tlb, near| {
                    tlb.insert(NEAR, near.wrapping_add(1 << 20), false, false);
                },
                [[false, true], [true; 2]],
            ),
            (
                "insert of a page in another slot",
                |tlb, near| tlb.insert(OTHER + PAGE_SIZE, near, true, false),
                [[true; 2]; 2],
            ),
        ];
        for repetitions in [1, TRACKED_SLOTS + 1] {
            for is_displaced in [false, true] {
                for (name, change, expected) in &changes {
                    let mut tlb = FastTlb::new();
                    let near = host(0, &mut pages);
                    let other = host(1, &mut pages);
                    for write in [false, true] {
                        for _ in 0..repetitions {
                            tlb.insert(NEAR, near, write, false);
                            tlb.insert(OTHER, other, write, false);
                        }
                        let recent = &mut tlb.table(write).recent;
                        recent.set(0, NEAR, near as u64);
                        recent.set(1, OTHER, other as u64);
                        if is_displaced {
                            tlb.insert(FAR, host(2, &mut pages), write, false);
                        }
                    }
                    change(&mut tlb, near);
                    assert_eq!(
                        [kept(&tlb, false), kept(&tlb, true)],
                        *expected,
                        "{name}, {repetitions} repetitions, displaced {is_displaced}"
                    );
                }
            }
        }
    }

    #[test]
    fn a_reused_context_starts_empty_and_a_full_array_is_flushed() {
        let mut page = [0u8; 1];
        let host = page.as_mut_ptr();
        let mut tlbs = DataTlbs::default();
        enter(&mut tlbs, None);
        enter(&mut tlbs, space(1));
        for index in 0..RV_FAST_TLB_SIZE as u64 {
            tlbs.insert(small(index * PAGE_SIZE), host, index % 2 == 0);
        }
        for root in 2..CONTEXTS as u64 {
            enter(&mut tlbs, space(root));
        }
        // The next new space takes the place of the first one that translates.
        let ((read, write), displaced) = tlbs.allocate(space(CONTEXTS as u64), 2);
        assert_eq!(displaced, Some(1));
        for index in 0..RV_FAST_TLB_SIZE as u64 {
            let page = index * PAGE_SIZE;
            assert_eq!((tag(read, page), tag(write, page)), (u64::MAX, u64::MAX));
        }
        // The hart keeps the arrays of its own address space.
        let (_, displaced) = tlbs.allocate(space(CONTEXTS as u64 + 1), 2);
        assert_eq!(displaced, Some(3));
        assert!(tlbs.find(None).is_some() && tlbs.find(space(2)).is_some());
        assert!(tlbs.find(space(3)).is_none());
    }
}
