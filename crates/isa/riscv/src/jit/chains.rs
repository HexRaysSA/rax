//! Table of the regions that native code enters without a return to the runtime.
//!
//! The PC selects an entry. A region that another one displaces from its entry
//! moves to the next entry, which generated code searches second.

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

    /// Position of the only entry for `pc`.
    fn position(&self, pc: u64) -> Option<usize> {
        let first = RvChainEntry::index(pc);
        (first..=first + 1).find(|&index| self.0[index].pc == pc && self.0[index].region != 0)
    }

    /// The entry for `pc`, in whatever context.
    pub fn get(&self, pc: u64) -> Option<&RvChainEntry> {
        self.position(pc).map(|index| &self.0[index])
    }

    /// Address of the entry for `pc`, which generated code reads.
    pub fn entry_address(&self, pc: u64) -> Option<u64> {
        let entry: *const RvChainEntry = self.get(pc)?;
        Some(entry as usize as u64)
    }

    pub fn insert(&mut self, entry: RvChainEntry) {
        if let Some(index) = self.position(entry.pc) {
            self.0[index] = entry;
            return;
        }
        let first = RvChainEntry::index(entry.pc);
        let previous = std::mem::replace(&mut self.0[first], entry);
        // An entry that was already moved here has no other place.
        if previous.region != 0 && RvChainEntry::index(previous.pc) == first {
            self.0[first + 1] = previous;
        }
    }

    pub fn remove(&mut self, pc: u64) {
        if let Some(index) = self.position(pc) {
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
    use rax_smir::abi::riscv::RV_CHAIN_SIZE;

    const DISTANCE: u64 = 2 * RV_CHAIN_SIZE as u64;

    fn entry(pc: u64, region: u64) -> RvChainEntry {
        RvChainEntry {
            pc,
            context: 1,
            code: region,
            region,
        }
    }

    fn regions<const N: usize>(table: &ChainTable, pcs: [u64; N]) -> [u64; N] {
        pcs.map(|pc| table.get(pc).map_or(0, |entry| entry.region))
    }

    #[test]
    fn two_regions_share_a_position() {
        // The last position has a neighbor too.
        for base in [0x1_0000, 0x1_0000 + DISTANCE - 2] {
            let pcs = [base, base + DISTANCE, base + 2 * DISTANCE];
            let mut table = ChainTable::default();
            assert_eq!(regions(&table, pcs), [0; 3]);
            table.insert(entry(pcs[0], 1));
            table.insert(entry(pcs[1], 2));
            assert_eq!(regions(&table, pcs), [1, 2, 0]);
            // A new region for a known address keeps its place.
            table.insert(entry(pcs[0], 3));
            assert_eq!(regions(&table, pcs), [3, 2, 0]);
            // The third region displaces the one that moved first.
            table.insert(entry(pcs[2], 4));
            assert_eq!(regions(&table, pcs), [0, 2, 4]);
            table.remove(pcs[1]);
            assert_eq!(regions(&table, pcs), [0, 0, 4]);
            table.clear();
            assert_eq!(regions(&table, pcs), [0; 3]);
        }
    }

    #[test]
    fn a_displaced_region_gives_way_to_the_owner_of_its_place() {
        let pcs = [0x1_0000, 0x1_0000 + DISTANCE, 0x1_0002, 0x1_0004];
        let mut table = ChainTable::default();
        table.insert(entry(pcs[0], 1));
        table.insert(entry(pcs[1], 2));
        table.insert(entry(pcs[3], 4));
        // `pcs[0]` is in the place of `pcs[2]` and does not move on.
        table.insert(entry(pcs[2], 3));
        assert_eq!(regions(&table, pcs), [0, 2, 3, 4]);
    }
}
