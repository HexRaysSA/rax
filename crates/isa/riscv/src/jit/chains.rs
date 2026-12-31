//! Table of the regions that native code enters without a return to the runtime.
//!
//! The PC and the context select an entry. A region that another one displaces
//! from its entry moves to the next entry, which generated code searches second.

use rax_smir::abi::riscv::{RV_CHAIN_ENTRIES, RvChainEntry};

pub(super) struct ChainTable(Box<[RvChainEntry]>);

impl Default for ChainTable {
    fn default() -> Self {
        Self(vec![RvChainEntry::INVALID; RV_CHAIN_ENTRIES].into_boxed_slice())
    }
}

impl ChainTable {
    /// The value of `RiscVGuestRegs::chain_table_ptr`.
    pub fn address(&self) -> u64 {
        self.0.as_ptr() as u64
    }

    /// Position of the only entry for `pc` that exits in `context` search. The
    /// entry can be one for another context.
    fn position(&self, pc: u64, context: u64) -> Option<usize> {
        let first = RvChainEntry::index(pc, context);
        (first..=first + 1).find(|&index| self.0[index].pc == pc && self.0[index].region != 0)
    }

    /// That entry.
    pub fn get(&self, pc: u64, context: u64) -> Option<&RvChainEntry> {
        self.position(pc, context).map(|index| &self.0[index])
    }

    /// Record a region for exits in the context of `entry`, or in every context
    /// that searches the same entries if that is the global one.
    pub fn insert(&mut self, entry: RvChainEntry) -> &RvChainEntry {
        if let Some(index) = self.position(entry.pc, entry.context) {
            self.0[index] = entry;
            return &self.0[index];
        }
        let first = RvChainEntry::index(entry.pc, entry.context);
        let previous = std::mem::replace(&mut self.0[first], entry);
        // An entry that was already moved here has no other place.
        if previous.region != 0 && RvChainEntry::index(previous.pc, previous.context) == first {
            self.0[first + 1] = previous;
        }
        &self.0[first]
    }

    /// Drop the entry for `pc` that exits in `context` search if it is one for
    /// `region`.
    pub fn remove(&mut self, pc: u64, context: u64, region: u64) {
        if let Some(index) = self.position(pc, context)
            && self.0[index].region == region
        {
            self.0[index] = RvChainEntry::INVALID;
        }
    }

    pub fn clear(&mut self) {
        self.0.fill(RvChainEntry::INVALID);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rax_smir::abi::riscv::{RV_CHAIN_INDEX_SHIFT, RV_CHAIN_SIZE};

    const DISTANCE: u64 = 2 * RV_CHAIN_SIZE as u64;

    fn entry(pc: u64, context: u64, region: u64) -> RvChainEntry {
        RvChainEntry {
            pc,
            context,
            code: region,
            region,
        }
    }

    fn regions<const N: usize>(table: &ChainTable, places: [(u64, u64); N]) -> [u64; N] {
        places.map(|(pc, context)| table.get(pc, context).map_or(0, |entry| entry.region))
    }

    #[test]
    fn two_regions_share_a_position() {
        // The last position has a neighbor too.
        for base in [0x1_0000, 0x1_0000 + DISTANCE - 2] {
            let places = [base, base + DISTANCE, base + 2 * DISTANCE].map(|pc| (pc, 1));
            let [first, second, third] = places.map(|(pc, _)| pc);
            let mut table = ChainTable::default();
            assert_eq!(regions(&table, places), [0; 3]);
            table.insert(entry(first, 1, 1));
            table.insert(entry(second, 1, 2));
            assert_eq!(regions(&table, places), [1, 2, 0]);
            // A new region for a known address keeps its place.
            assert_eq!(table.insert(entry(first, 1, 3)).region, 3);
            assert_eq!(regions(&table, places), [3, 2, 0]);
            // The third region displaces the one that moved first.
            table.insert(entry(third, 1, 4));
            assert_eq!(regions(&table, places), [0, 2, 4]);
            // The entry is one for another region.
            table.remove(second, 1, 3);
            assert_eq!(regions(&table, places), [0, 2, 4]);
            table.remove(second, 1, 2);
            assert_eq!(regions(&table, places), [0, 0, 4]);
            table.clear();
            assert_eq!(regions(&table, places), [0; 3]);
        }
    }

    #[test]
    fn a_displaced_region_gives_way_to_the_owner_of_its_place() {
        let places = [0x1_0000, 0x1_0000 + DISTANCE, 0x1_0002, 0x1_0004].map(|pc| (pc, 1));
        let mut table = ChainTable::default();
        for (index, region) in [(0, 1), (1, 2), (3, 4), (2, 3)] {
            // `places[0]` is in the place of `places[2]` and does not move on.
            table.insert(entry(places[index].0, 1, region));
        }
        assert_eq!(regions(&table, places), [0, 2, 3, 4]);
    }

    #[test]
    fn contexts_with_other_high_bits_keep_their_regions() {
        const PC: u64 = 0x1_0000;
        let contexts = [
            5,
            9,
            13 | 0x100 << RV_CHAIN_INDEX_SHIFT,
            17 | 0x200 << RV_CHAIN_INDEX_SHIFT,
        ];
        let places = contexts.map(|context| (PC, context));
        let mut table = ChainTable::default();
        for (region, context) in (1..).zip(contexts) {
            table.insert(entry(PC, context, region));
        }
        // The first two have the same place.
        assert_eq!(regions(&table, places), [2, 2, 3, 4]);
        table.remove(PC, contexts[2], 3);
        assert_eq!(regions(&table, places), [2, 2, 0, 4]);
    }
}
