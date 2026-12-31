//! Tables that lead a return of the guest to the native code behind its call.
//!
//! A call that is a `BL` instruction of the host returns to the instruction behind
//! it. The guest has the address of its own instruction there. A table with a few
//! entries connects the two, and a return needs one load and one comparison to
//! find its place or to see that it has none.

/// Bytes of an entry: the guest address, and the distance from the entry to the
/// native code.
pub(super) const ENTRY_BYTES: usize = 16;
/// Most index bits of a table.
const MAX_INDEX_BITS: u32 = 6;

/// How a table finds the entry of an address: it takes `bits` bits from `shift`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct TableIndex {
    pub shift: u32,
    pub bits: u32,
}

impl TableIndex {
    /// The smallest table in which each of `addresses` has an entry of its own.
    pub fn of(addresses: &[u64]) -> Option<Self> {
        let candidates = (1..=MAX_INDEX_BITS)
            .flat_map(|bits| (1..=48 - bits).map(move |shift| TableIndex { shift, bits }));
        candidates.into_iter().find(|index| {
            let mut seen = 0u64;
            addresses.iter().all(|&address| {
                let bit = 1u64 << index.slot(address);
                let is_new = seen & bit == 0;
                seen |= bit;
                is_new
            })
        })
    }

    fn slot(self, address: u64) -> usize {
        (address >> self.shift) as usize & self.slots() - 1
    }

    fn slots(self) -> usize {
        1 << self.bits
    }

    /// An address that belongs to another slot, for a `slot` without a call.
    fn foreign_address(self, slot: usize) -> u64 {
        !(slot as u64) << self.shift
    }

    /// The entries of the table at the code offset `table` for the guest addresses
    /// in `places`, each with the code offset behind the call.
    pub fn entries(
        self,
        table: usize,
        places: impl IntoIterator<Item = (u64, usize)>,
    ) -> Vec<[u64; 2]> {
        let mut entries: Vec<[u64; 2]> = (0..self.slots())
            .map(|slot| [self.foreign_address(slot), 0])
            .collect();
        for (address, offset) in places {
            let slot = self.slot(address);
            let entry = table + slot * ENTRY_BYTES;
            entries[slot] = [address, (offset as u64).wrapping_sub(entry as u64)];
        }
        entries
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_table_has_an_entry_for_each_address() {
        for (addresses, slots) in [
            (vec![0x1004, 0x1008], 2),
            (vec![0x1004, 0x100c], 2),
            // Two bytes can be the distance of compressed instructions.
            (vec![0x1002, 0x1004], 2),
            (vec![0x1000, 0x2000, 0x3000, 0x4000], 4),
            (vec![0x1004, 0x1024, 0x1044, 0x1064, 0x7fff_0000_1084], 8),
        ] {
            let index = TableIndex::of(&addresses).expect("a table");
            assert_eq!(index.slots(), slots, "{addresses:#x?}");
            let table = 0x400;
            let places = addresses.iter().zip([0x40, 0x800, 0x80, 0x90, 0xa0]);
            let places = places.map(|(&address, offset)| (address, offset));
            let entries = index.entries(table, places.clone());
            assert_eq!(entries.len(), slots);
            for (address, offset) in places {
                let slot = index.slot(address);
                let entry = (table + slot * ENTRY_BYTES) as u64;
                let [known, distance] = entries[slot];
                assert_eq!(known, address);
                assert_eq!(entry.wrapping_add(distance), offset as u64);
            }
            for slot in 0..slots {
                assert_ne!(index.slot(index.foreign_address(slot)), slot);
            }
        }
        // Addresses that differ in bits that a table does not use have none.
        assert_eq!(TableIndex::of(&[0x1000, 0xff00_0000_0000_1000]), None);
    }
}
