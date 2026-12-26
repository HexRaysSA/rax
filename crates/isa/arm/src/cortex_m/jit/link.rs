//! The regions that native code branches to without returning.
//!
//! Where a region ends, it looks up the next address in a table and continues
//! in the region it finds. The processor enters every region itself once before
//! that, and then adds it here. What it has checked holds until the tables are
//! emptied:
//!
//! - A table belongs to one [`Mode`](super::plan::Mode), which cannot change
//!   while native code continues from region to region.
//! - Only regions whose source was compared with memory in the current code
//!   generation are in the tables.
//!
//! The regions check the instruction budget and the requests of other
//! processors themselves.

use std::sync::OnceLock;

use rax_smir::abi::aarch64::jump_table::A64JumpTables;

use super::plan::Loc;

/// The regions for one mode.
struct Table {
    /// The key of the mode.
    mode: u64,
    jumps: A64JumpTables,
    /// The entries in use.
    slots: Vec<usize>,
}

#[derive(Default)]
pub(super) struct Links {
    tables: Vec<Table>,
    /// The code generation the regions were checked in.
    generation: u64,
}

/// The address of a table without regions, for native code that returns at
/// every exit.
pub(super) fn no_links() -> u64 {
    static NONE: OnceLock<A64JumpTables> = OnceLock::new();
    NONE.get_or_init(A64JumpTables::default).address()
}

impl Links {
    /// Removes all regions.
    pub fn clear(&mut self) {
        for table in &mut self.tables {
            for slot in table.slots.drain(..) {
                table.jumps.remove(slot);
            }
        }
    }

    /// Lets regions for `mode` continue at `loc` with the host code at `code`,
    /// which was checked in `generation`. Returns the address of their table.
    pub fn insert(&mut self, mode: u64, loc: Loc, code: u64, generation: u64) -> u64 {
        if self.generation != generation {
            self.clear();
            self.generation = generation;
        }
        let index = self.tables.iter().position(|table| table.mode == mode);
        let index = index.unwrap_or_else(|| {
            self.tables.push(Table {
                mode,
                jumps: A64JumpTables::default(),
                slots: Vec::new(),
            });
            self.tables.len() - 1
        });
        let table = &mut self.tables[index];
        let slot = A64JumpTables::slot(loc.key(), 0);
        let present = table.jumps.pc(slot);
        if present != loc.key() {
            table.jumps.insert(slot, loc.key(), code);
            // An entry without a region holds the address of another entry.
            if A64JumpTables::slot(present, 0) != slot {
                table.slots.push(slot);
            }
        }
        table.jumps.address()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn regions_are_found_until_the_code_changes() {
        let mut links = Links::default();
        let (first, second) = (Loc::new(0x1000, 0), Loc::new(0x1000, 0x18));
        let slot = A64JumpTables::slot(first.key(), 0);
        assert_eq!(slot, A64JumpTables::slot(second.key(), 0));
        let address = links.insert(7, first, 0x100, 1);
        assert_eq!(links.tables[0].jumps.pc(slot), first.key());
        // The same address with another ITSTATE replaces it.
        assert_eq!(links.insert(7, second, 0x200, 1), address);
        assert_eq!(links.tables[0].jumps.pc(slot), second.key());
        assert_eq!(links.tables[0].slots, [slot]);
        assert_ne!(links.insert(8, first, 0x300, 1), address);

        let other = Loc::new(0x2004, 0);
        assert_eq!(links.insert(7, other, 0x400, 2), address);
        assert_ne!(links.tables[0].jumps.pc(slot), second.key());
        assert_ne!(links.tables[1].jumps.pc(slot), first.key());
        assert_ne!(no_links(), address);
    }
}
