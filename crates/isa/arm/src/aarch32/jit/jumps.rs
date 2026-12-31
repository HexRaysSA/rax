//! The jump cache of native code.
//!
//! A target is an [`a32_jump_target`](rax_smir::abi::aarch32::region::a32_jump_target):
//! the same address inside and outside of an IT block has two.

use super::PAGE_SIZE;
use super::cache::page_of;
use super::views::is_same_section;
use rax_smir::abi::aarch32::region::{A32JumpEntry, A32JumpTable};

/// Pages that can have code, by the low bits of their number.
struct CodePages([u64; Self::BITS / 64]);

impl CodePages {
    const BITS: usize = 4096;

    fn new() -> Self {
        CodePages([0; Self::BITS / 64])
    }

    fn position(page: u32) -> (usize, u64) {
        let bit = page as usize / PAGE_SIZE % Self::BITS;
        (bit / 64, 1 << (bit % 64))
    }

    fn insert(&mut self, page: u32) {
        let (word, bit) = Self::position(page);
        self.0[word] |= bit;
    }

    fn can_have(&self, page: u32) -> bool {
        let (word, bit) = Self::position(page);
        self.0[word] & bit != 0
    }
}

/// Jump targets whose code is on several pages that are remembered.
const SPREAD_LIMIT: usize = 1024;

/// The guest address of a jump target with the T bit.
fn address_of(target: u64) -> u32 {
    target as u32
}

/// The jump cache with the slots in use.
pub(super) struct Jumps {
    table: Box<A32JumpTable>,
    filled: Vec<u16>,
    /// Counts the targets inserted.
    insertions: u64,
    /// The pages with code behind the targets.
    pages: CodePages,
    /// A page with code of a target on another page, and this target.
    spread: Vec<(u32, u64)>,
}

impl Jumps {
    pub(super) fn new() -> Self {
        Jumps {
            table: Box::new(A32JumpTable {
                entries: [A32JumpEntry::EMPTY; _],
            }),
            filled: Vec::new(),
            insertions: 0,
            pages: CodePages::new(),
            spread: Vec::new(),
        }
    }

    pub(super) fn table(&self) -> *const A32JumpTable {
        &*self.table
    }

    pub(super) fn insertions(&self) -> u64 {
        self.insertions
    }

    /// The slots of a target in the two parts of the table.
    fn slots(target: u64) -> [usize; 2] {
        let address = address_of(target);
        [
            A32JumpTable::index(address),
            A32JumpTable::far_index(address),
        ]
    }

    pub(super) fn code(&self, target: u64) -> Option<u64> {
        let entries = Self::slots(target).map(|slot| self.table.entries[slot]);
        let known = entries.into_iter().find(|entry| entry.target == target);
        known.map(|entry| entry.code)
    }

    /// Enters `code` for `target`. The code can reach the blocks on all of
    /// `pages`.
    pub(super) fn insert(&mut self, target: u64, code: u64, pages: impl Iterator<Item = u32>) {
        if self.spread.len() >= SPREAD_LIMIT {
            self.flush();
        }
        let own_page = page_of(address_of(target));
        self.pages.insert(own_page);
        for page in pages.filter(|&page| page != own_page) {
            self.pages.insert(page);
            self.spread.push((page, target));
        }
        for slot in Self::slots(target) {
            let entry = &mut self.table.entries[slot];
            if *entry == A32JumpEntry::EMPTY {
                self.filled.push(slot as u16);
            }
            *entry = A32JumpEntry { target, code };
        }
        self.insertions += 1;
        if self.filled.len() > 2 * self.table.entries.len() {
            self.filled.sort_unstable();
            self.filled.dedup();
        }
    }

    pub(super) fn remove(&mut self, target: u64) {
        for slot in Self::slots(target) {
            let entry = &mut self.table.entries[slot];
            if entry.target == target {
                // The slot stays in the list of used slots, which may hold it
                // twice after the next insertion.
                *entry = A32JumpEntry::EMPTY;
            }
        }
    }

    pub(super) fn flush(&mut self) {
        for index in self.filled.drain(..) {
            self.table.entries[usize::from(index)] = A32JumpEntry::EMPTY;
        }
        self.pages = CodePages::new();
        self.spread.clear();
    }

    /// Drops the targets at the addresses that `is_ended` accepts.
    fn flush_where(&mut self, is_ended: impl Fn(u32) -> bool) {
        let entries = &mut self.table.entries;
        self.filled.retain(|&index| {
            let entry = &mut entries[usize::from(index)];
            let is_dropped = *entry == A32JumpEntry::EMPTY || is_ended(address_of(entry.target));
            if is_dropped {
                *entry = A32JumpEntry::EMPTY;
            }
            !is_dropped
        });
        self.spread
            .retain(|&(_, target)| !is_ended(address_of(target)));
    }

    /// Drops the targets with code on the page at `page`.
    pub(super) fn flush_page(&mut self, page: u32) {
        if !self.pages.can_have(page) {
            return;
        }
        for index in 0..self.spread.len() {
            let (known, target) = self.spread[index];
            if known == page {
                self.remove(target);
            }
        }
        self.spread.retain(|&(known, _)| known != page);
        self.flush_where(|address| page_of(address) == page);
    }

    /// Drops the targets in the section of `address`. All code of a region is
    /// in one section.
    pub(super) fn flush_section(&mut self, address: u32) {
        self.flush_where(|known| is_same_section(known, address));
    }

    /// Copies the targets of `source` at the addresses that `is_shared` accepts
    /// to the empty table.
    pub(super) fn inherit(&mut self, source: &Self, is_shared: impl Fn(u32) -> bool) {
        for &index in &source.filled {
            let entry = source.table.entries[usize::from(index)];
            if entry != A32JumpEntry::EMPTY && is_shared(address_of(entry.target)) {
                self.table.entries[usize::from(index)] = entry;
                self.filled.push(index);
            }
        }
        let spread = source.spread.iter();
        self.spread
            .extend(spread.filter(|&&(_, target)| is_shared(address_of(target))));
        self.pages = CodePages(source.pages.0);
        self.insertions += 1;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rax_smir::abi::aarch32::region::a32_jump_target;
    use rax_smir::lower::cross::arm::aarch32::region::op::ItState;

    #[test]
    fn jumps_to_code_on_many_pages_do_not_grow_without_bound() {
        let mut jumps = Jumps::new();
        for _ in 0..3 * SPREAD_LIMIT {
            jumps.insert(0x1f00, 7, [0x1000, 0x2000].into_iter());
            assert!(jumps.spread.len() <= SPREAD_LIMIT);
            assert_eq!(jumps.code(0x1f00), Some(7));
        }
    }

    #[test]
    fn the_end_of_a_page_is_the_end_of_the_jumps_to_its_code() {
        let mut jumps = Jumps::new();
        let [start, other] = [0x0120_1f00, 0x0120_4400];
        jumps.insert(start, 7, [0x0120_1000, 0x0120_2000].into_iter());
        jumps.insert(other, 8, std::iter::once(0x0120_4000));
        jumps.flush_page(0x0120_3000);
        assert_eq!(jumps.code(start), Some(7));
        jumps.flush_page(0x0120_2000);
        assert_eq!(jumps.code(start), None);
        assert_eq!(jumps.code(other), Some(8));
        assert!(jumps.spread.is_empty());
    }

    #[test]
    fn an_address_has_a_target_for_each_state_of_an_it_block() {
        const ADDRESS: u32 = 0x0120_1f01;
        let target = |it: u8| a32_jump_target(ADDRESS, ItState(it).status());
        let pages = || [0x0120_1000, 0x0120_2000].into_iter();
        let mut jumps = Jumps::new();
        jumps.insert(target(0), 7, pages());
        assert_eq!(jumps.code(target(0x08)), None);
        // The two share their slots.
        jumps.insert(target(0x08), 8, pages());
        assert_eq!(jumps.code(target(0x08)), Some(8));
        assert_eq!(jumps.code(target(0)), None);
        jumps.remove(target(0));
        assert_eq!(jumps.code(target(0x08)), Some(8));

        type Flush = fn(&mut Jumps);
        let endings: [Flush; 5] = [
            |jumps| jumps.remove(a32_jump_target(ADDRESS, ItState(0x08).status())),
            |jumps| jumps.flush_page(0x0120_1000),
            |jumps| jumps.flush_page(0x0120_2000),
            |jumps| jumps.flush_section(0x0120_0000),
            Jumps::flush,
        ];
        for flush in endings {
            jumps.insert(target(0x08), 8, pages());
            let mut copy = Jumps::new();
            copy.inherit(&jumps, |address| address == ADDRESS);
            for jumps in [&mut jumps, &mut copy] {
                assert_eq!(jumps.code(target(0x08)), Some(8));
                flush(jumps);
                assert_eq!(jumps.code(target(0x08)), None);
            }
        }
    }
}
