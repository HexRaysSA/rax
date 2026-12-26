//! Direct-mapped host pointers for native loads and stores.
//!
//! One [`FastTlb`] holds the translations of one data address space. Entries
//! are added only after the architectural access they stand for succeeded, so a
//! hit already has the permissions and the A and D bits of that access.

use rax_smir::abi::riscv::{RV_FAST_TLB_MASK, RV_FAST_TLB_SIZE, RvFastTlbEntry};

use crate::memory::Sv39;

pub(super) const PAGE_SIZE: u64 = 4096;
pub(super) const PAGE_OFFSET: u64 = PAGE_SIZE - 1;

/// Number of data address spaces that keep their entries across switches. One
/// process has three of them: user mode, and supervisor mode without and with
/// SUM.
const CONTEXTS: usize = 8;
/// Above this number of entries it is faster to clear both arrays.
const TRACKED_SLOTS: usize = 256;

type Entries = Box<[RvFastTlbEntry; RV_FAST_TLB_SIZE]>;

fn empty_entries() -> Entries {
    vec![RvFastTlbEntry::INVALID; RV_FAST_TLB_SIZE]
        .into_boxed_slice()
        .try_into()
        .expect("fast TLB size matches constant")
}

fn slot(page: u64) -> usize {
    ((page >> 12) & RV_FAST_TLB_MASK) as usize
}

/// Read and write entries of one data address space.
struct FastTlb {
    read: Entries,
    write: Entries,
    /// Slots filled since the last flush in either array. More than
    /// [`TRACKED_SLOTS`] stands for an unknown set.
    filled: Vec<u16>,
}

impl FastTlb {
    fn new() -> Self {
        Self {
            read: empty_entries(),
            write: empty_entries(),
            filled: Vec::with_capacity(TRACKED_SLOTS + 1),
        }
    }

    /// Addresses of the read and write arrays.
    fn addresses(&self) -> (u64, u64) {
        (self.read.as_ptr() as u64, self.write.as_ptr() as u64)
    }

    fn flush(&mut self) {
        if self.filled.len() > TRACKED_SLOTS {
            self.read.fill(RvFastTlbEntry::INVALID);
            self.write.fill(RvFastTlbEntry::INVALID);
        } else {
            for &index in &self.filled {
                self.read[usize::from(index)] = RvFastTlbEntry::INVALID;
                self.write[usize::from(index)] = RvFastTlbEntry::INVALID;
            }
        }
        self.filled.clear();
    }

    fn insert(&mut self, page: u64, host_page: *mut u8, write: bool) {
        debug_assert_eq!(page & PAGE_OFFSET, 0);
        let index = slot(page);
        let entry = RvFastTlbEntry {
            vpage_tag: page,
            host_addend: (host_page as u64).wrapping_sub(page),
        };
        if write {
            self.write[index] = entry;
        } else {
            self.read[index] = entry;
        }
        if self.filled.len() <= TRACKED_SLOTS {
            self.filled.push(index as u16);
        }
    }

    /// Drop the write entries for the page at `host_page`.
    fn evict_writes(&mut self, host_page: u64) {
        let evict = |entry: &mut RvFastTlbEntry| {
            if entry.vpage_tag.wrapping_add(entry.host_addend) == host_page {
                *entry = RvFastTlbEntry::INVALID;
            }
        };
        if self.filled.len() > TRACKED_SLOTS {
            self.write.iter_mut().for_each(evict);
        } else {
            for &index in &self.filled {
                evict(&mut self.write[usize::from(index)]);
            }
        }
    }
}

/// A 4 KiB page and the size of the page table entry that maps it.
#[derive(Clone, Copy)]
pub(super) struct MappedPage {
    pub address: u64,
    pub size_log2: u32,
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
pub(crate) struct DataTlbs {
    contexts: Vec<(Option<Sv39>, FastTlb)>,
    current: usize,
    next_victim: usize,
    /// Large pages behind entries of any address space.
    large_pages: LargePages,
    /// The host page of the last [`Self::evict_writes`] while it still has no
    /// write entry.
    evicted: Option<usize>,
}

impl Default for DataTlbs {
    fn default() -> Self {
        Self {
            contexts: Vec::new(),
            current: 0,
            next_victim: 0,
            large_pages: LargePages::default(),
            evicted: None,
        }
    }
}

impl DataTlbs {
    /// Make the entries of `translation` current and return the addresses of
    /// its read and write arrays.
    pub(super) fn select(&mut self, translation: Option<Sv39>) -> (u64, u64) {
        let hit = self
            .contexts
            .get(self.current)
            .is_some_and(|(owner, _)| *owner == translation);
        if !hit {
            self.current = match self
                .contexts
                .iter()
                .position(|(owner, _)| *owner == translation)
            {
                Some(index) => index,
                None => self.allocate(translation),
            };
        }
        self.contexts[self.current].1.addresses()
    }

    /// Addresses of the arrays of `translation`, if it has entries already. They
    /// stay valid until the next [`Self::select`].
    pub(super) fn find(&self, translation: Sv39) -> Option<(u64, u64)> {
        self.contexts
            .iter()
            .find(|(owner, _)| *owner == Some(translation))
            .map(|(_, tlb)| tlb.addresses())
    }

    fn allocate(&mut self, translation: Option<Sv39>) -> usize {
        if self.contexts.len() < CONTEXTS {
            self.contexts.push((translation, FastTlb::new()));
            return self.contexts.len() - 1;
        }
        let index = self.next_victim;
        self.next_victim = (index + 1) % CONTEXTS;
        let (owner, tlb) = &mut self.contexts[index];
        *owner = translation;
        tlb.flush();
        index
    }

    /// Record that `page` of the current address space is backed by `host_page`
    /// and permits the access.
    pub(super) fn insert(&mut self, page: MappedPage, host_page: *mut u8, write: bool) {
        if write && self.evicted == Some(host_page as usize) {
            self.evicted = None;
        }
        if let Some((_, tlb)) = self.contexts.get_mut(self.current) {
            tlb.insert(page.address, host_page, write);
            self.large_pages.insert(page);
        }
    }

    /// Drop every entry of every address space.
    pub(super) fn flush(&mut self) {
        for (_, tlb) in &mut self.contexts {
            tlb.flush();
        }
        self.large_pages.clear();
    }

    /// Drop the entries that depend on the page table entry for `address`.
    pub(super) fn flush_address(&mut self, address: u64) {
        if self.large_pages.contains(address) {
            self.flush();
            return;
        }
        let page = address & !PAGE_OFFSET;
        for (_, tlb) in &mut self.contexts {
            for entry in [&mut tlb.read[slot(page)], &mut tlb.write[slot(page)]] {
                if entry.vpage_tag == page {
                    *entry = RvFastTlbEntry::INVALID;
                }
            }
        }
    }

    /// Drop the entries of the address spaces with the identifier `asid`.
    pub(super) fn flush_space(&mut self, asid: u16) {
        for (owner, tlb) in &mut self.contexts {
            if owner.is_some_and(|space| space.asid() == asid) {
                tlb.flush();
            }
        }
    }

    /// Drop the write entries for `host_page` at every guest address.
    pub(super) fn evict_writes(&mut self, host_page: *mut u8) {
        // Harts keep reservations that they do not use for a long time.
        if self.evicted == Some(host_page as usize) {
            return;
        }
        self.evicted = Some(host_page as usize);
        for (_, tlb) in &mut self.contexts {
            tlb.evict_writes(host_page as u64);
        }
    }

    /// Drop the write entries of every address space. Any of them can alias a
    /// page that must now report its stores.
    pub(super) fn flush_writes(&mut self) {
        for (_, tlb) in &mut self.contexts {
            if tlb.filled.len() > TRACKED_SLOTS {
                tlb.write.fill(RvFastTlbEntry::INVALID);
            } else {
                for &index in &tlb.filled {
                    tlb.write[usize::from(index)] = RvFastTlbEntry::INVALID;
                }
            }
        }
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
        // SAFETY: The tests pass an array address returned by `select`, whose
        // owner outlives the read.
        unsafe { (*(array as *const RvFastTlbEntry).add(slot(page))).vpage_tag }
    }

    fn small(address: u64) -> MappedPage {
        MappedPage {
            address,
            size_log2: 12,
        }
    }

    /// `SFENCE.VMA` for an address affects every 4 KiB page that was filled from
    /// the same page table entry, and no other.
    #[test]
    fn a_flushed_address_takes_its_whole_large_page() {
        let mut page = [0u8; 1];
        let host = page.as_mut_ptr();
        let mut tlbs = DataTlbs::default();
        let (read, write) = tlbs.select(space(1));
        tlbs.insert(small(0x5000), host, false);
        tlbs.insert(small(0x5000), host, true);
        tlbs.insert(small(0x6000), host, false);
        tlbs.flush_address(0x5abc);
        assert_eq!(
            (tag(read, 0x5000), tag(write, 0x5000)),
            (u64::MAX, u64::MAX)
        );
        assert_eq!(tag(read, 0x6000), 0x6000);

        let large = MappedPage {
            address: 0x4020_7000,
            size_log2: 21,
        };
        tlbs.insert(large, host, true);
        tlbs.flush_address(0x4040_0000);
        assert_eq!(tag(write, 0x4020_7000), 0x4020_7000);
        tlbs.flush_address(0x403f_f000);
        assert_eq!(tag(write, 0x4020_7000), u64::MAX);
    }

    #[test]
    fn a_flushed_space_leaves_the_others() {
        let mut page = [0u8; 1];
        let host = page.as_mut_ptr();
        let mut tlbs = DataTlbs::default();
        let arrays = [3u64, 4].map(|asid| {
            let (read, _) = tlbs.select(space(asid << 44 | 1));
            tlbs.insert(small(0x5000), host, false);
            read
        });
        tlbs.flush_space(3);
        assert_eq!(arrays.map(|read| tag(read, 0x5000)), [u64::MAX, 0x5000]);
    }

    #[test]
    fn address_spaces_keep_separate_entries_until_a_flush() {
        let mut page = [0u8; 1];
        let host = page.as_mut_ptr();
        let mut tlbs = DataTlbs::default();
        tlbs.select(space(1));
        tlbs.insert(small(0x5000), host, false);
        tlbs.insert(small(0x5000), host, true);
        let (read, _) = tlbs.select(space(2));
        assert_eq!(tag(read, 0x5000), u64::MAX);
        tlbs.insert(small(0x6000), host, true);
        let (read, write) = tlbs.select(space(1));
        assert_eq!((tag(read, 0x5000), tag(write, 0x5000)), (0x5000, 0x5000));

        tlbs.flush_writes();
        let (read, write) = tlbs.select(space(1));
        assert_eq!((tag(read, 0x5000), tag(write, 0x5000)), (0x5000, u64::MAX));
        let (_, write) = tlbs.select(space(2));
        assert_eq!(tag(write, 0x6000), u64::MAX);

        tlbs.flush();
        let (read, _) = tlbs.select(space(1));
        assert_eq!(tag(read, 0x5000), u64::MAX);
    }

    #[test]
    fn a_reused_context_starts_empty_and_a_full_array_is_flushed() {
        let mut page = [0u8; 1];
        let host = page.as_mut_ptr();
        let mut tlbs = DataTlbs::default();
        tlbs.select(None);
        for index in 0..RV_FAST_TLB_SIZE as u64 {
            tlbs.insert(small(index * PAGE_SIZE), host, index % 2 == 0);
        }
        for root in 1..CONTEXTS as u64 {
            tlbs.select(space(root));
        }
        // The next new space takes the place of the first one.
        let (read, write) = tlbs.select(space(CONTEXTS as u64));
        for index in 0..RV_FAST_TLB_SIZE as u64 {
            let page = index * PAGE_SIZE;
            assert_eq!((tag(read, page), tag(write, page)), (u64::MAX, u64::MAX));
        }
    }
}
