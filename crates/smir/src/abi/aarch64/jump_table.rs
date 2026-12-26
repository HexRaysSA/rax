//! The table in which native code looks up the region that it continues in.

/// Number of index bits of the entries for one branch type. Two regions exclude
/// each other if their addresses only differ above these bits, so the table
/// covers 64 KiB of code.
pub const A64_JUMP_TABLE_BITS: u32 = 14;
/// Number of entries for one branch type.
pub const A64_JUMP_TABLE_SIZE: usize = 1 << A64_JUMP_TABLE_BITS;
/// Number of values of PSTATE.BTYPE.
const BRANCH_TYPES: usize = 4;
/// Bytes of one entry: the guest PC of a region, then the host address of its
/// linked entry.
pub const A64_JUMP_ENTRY_BYTES: usize = 16;
/// Bytes of the entries for one branch type.
pub const A64_JUMP_TABLE_BYTES: usize = A64_JUMP_TABLE_SIZE * A64_JUMP_ENTRY_BYTES;

/// Direct-mapped tables of the regions that native code may branch to, one for
/// each PSTATE.BTYPE that the branch sets.
///
/// Most programs fill a small part of them, so an entry without a region is all
/// zero and its page stays unallocated. PC 0 belongs to the first entry, which
/// holds another PC when it has no region.
pub struct A64JumpTables(Box<[[u64; 2]]>);

/// The PC of the first entry of a table while it has no region. It belongs to
/// the second one.
const NO_PC: u64 = 4;

impl Default for A64JumpTables {
    fn default() -> Self {
        let entries = vec![[0u64; 2]; BRANCH_TYPES * A64_JUMP_TABLE_SIZE];
        let mut tables = Self(entries.into_boxed_slice());
        for branch_type in 0..BRANCH_TYPES {
            tables.remove(branch_type * A64_JUMP_TABLE_SIZE);
        }
        tables
    }
}

impl A64JumpTables {
    /// The number of the entry for branches of type `branch_type` to `pc`.
    #[inline]
    pub fn slot(pc: u64, branch_type: u8) -> usize {
        let index = (pc >> 2) as usize & (A64_JUMP_TABLE_SIZE - 1);
        usize::from(branch_type & 3) * A64_JUMP_TABLE_SIZE + index
    }

    /// The guest PC in the entry `slot`, which belongs to another entry if there
    /// is no region.
    #[inline]
    pub fn pc(&self, slot: usize) -> u64 {
        self.0[slot][0]
    }

    /// Let native code continue at the host address `code` when a branch leads
    /// to `pc`, whose entry is `slot`.
    pub fn insert(&mut self, slot: usize, pc: u64, code: u64) {
        self.0[slot] = [pc, code];
    }

    /// Remove the region of the entry `slot`.
    pub fn remove(&mut self, slot: usize) {
        let is_first = slot % A64_JUMP_TABLE_SIZE == 0;
        self.0[slot] = [if is_first { NO_PC } else { 0 }, 0];
    }

    /// The value for `Aarch64GuestRegs::jump_table_ptr`.
    #[inline]
    pub fn address(&self) -> u64 {
        self.0.as_ptr() as u64
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn no_pc_matches_an_entry_without_a_region() {
        let mut tables = A64JumpTables::default();
        assert_eq!(size_of::<[u64; 2]>(), A64_JUMP_ENTRY_BYTES);
        let pcs = [0, 1, 4, 0xfffc, 0x1_0000, u64::MAX, 0xffff_8000_0008_0000];
        for branch_type in 0..4 {
            for pc in pcs {
                let slot = A64JumpTables::slot(pc, branch_type);
                let before = tables.pc(slot);
                assert_ne!(before, pc, "{pc:#x}");
                tables.insert(slot, pc, 0x1000);
                assert_eq!(tables.pc(slot), pc);
                tables.remove(slot);
                assert_eq!(tables.pc(slot), before);
            }
        }
        for (slot, entry) in tables.0.iter().enumerate() {
            let owner = A64JumpTables::slot(entry[0], (slot / A64_JUMP_TABLE_SIZE) as u8);
            assert_ne!(owner, slot);
        }
    }
}
