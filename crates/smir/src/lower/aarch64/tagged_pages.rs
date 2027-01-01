//! Inline accesses to a memory with allocation tags, see [`A64TaggedPages`].
//!
//! With [`Aarch64Lowerer::set_tagged_memory`], an access that misses the ordinary
//! table looks at the entry with the tags of its page. If the page needs that, each
//! granule of the access has to have the tag of the address. The host loads tags like
//! data, so its barriers and its accesses with acquire and release semantics order
//! them as those of the guest do.

use crate::abi::aarch64::recent_pages::A64FastTlbTable;
use crate::abi::aarch64::tagged_pages::{A64_TAG_GRANULE, A64TaggedPage, A64TaggedPages};
use crate::hash::FastHashSet;
use crate::ir::types::{Address, OpWidth, VReg};
use crate::lower::LowerError;

use super::Aarch64Lowerer;
use super::fast_tlb::{FastTlbProbe, SlowBranchKind};

/// Position of the logical tag in an address.
const TAG_SHIFT: u32 = 56;
/// Bits of the number of a granule in its page.
const GRANULE_BITS: u32 = 8;
/// `UBFM` and `BFM` as operations of `emit_bitfield`.
const UBFM: u32 = 0b10;
const BFM: u32 = 0b01;

/// A lookup of the `bytes` bytes at the guest address in `va`.
#[derive(Clone, Copy, Debug)]
pub(super) struct TaggedLookup {
    pub(super) guest_pc: u64,
    /// Offset of the pointer to the table in the state.
    pub(super) table: i32,
    pub(super) va: u8,
    pub(super) bytes: u32,
    /// The address is a multiple of `bytes`.
    pub(super) aligned: bool,
    /// Free registers, none of which is `va`.
    pub(super) work: [u8; 3],
}

/// The registers with the results of [`Aarch64Lowerer::emit_tagged_entry`].
#[derive(Clone, Copy, Debug)]
struct TaggedEntry {
    /// `A64TaggedPage::host`.
    host: u8,
    /// `A64TaggedPage::tags`.
    tags: u8,
    free: u8,
}

/// Distances from the address of an access of `bytes` bytes to an address in each of
/// its granules but the first one, some of which can be the same granule.
fn later_granules(bytes: u32, aligned: bool) -> Vec<u32> {
    let granule = A64_TAG_GRANULE as u32;
    let mut distances: Vec<u32> = (granule..bytes).step_by(granule as usize).collect();
    if bytes > 1 && !aligned {
        distances.push(bytes - 1);
    }
    distances
}

impl Aarch64Lowerer {
    /// The memory has allocation tags, and the TLB pointers of the state are those of
    /// [`A64FastTlbTable`]. The accesses of the instructions at the guest PCs in
    /// `unchecked` compare no tags.
    pub fn set_tagged_memory(&mut self, unchecked: FastHashSet<u64>) {
        self.tagged_memory = Some(unchecked);
    }

    pub(super) fn has_tagged_memory(&self) -> bool {
        self.tagged_memory.is_some()
    }

    /// Branch to the slow path unless `register` is 0.
    fn emit_miss_unless_zero(&mut self, register: u8, misses: &mut Vec<(usize, SlowBranchKind)>) {
        misses.push((self.code.position(), SlowBranchKind::Cbnz(register)));
        self.emit(0xb500_0000 | u32::from(register)); // cbnz register, <miss>
    }

    /// Find the entry for the page of `lookup`. A failed lookup takes one of the
    /// branches in `misses`.
    fn emit_tagged_entry(
        &mut self,
        lookup: TaggedLookup,
        misses: &mut Vec<(usize, SlowBranchKind)>,
    ) -> Result<TaggedEntry, LowerError> {
        let TaggedLookup { va, bytes, .. } = lookup;
        let [entry, first, second] = lookup.work;

        let table = self.emit_slot_value(lookup.table as u32, entry);
        let last_bit = 12 + A64TaggedPages::INDEX_BITS - 1;
        self.emit_bitfield(first, va, UBFM, 12, last_bit, OpWidth::W64)?;
        const { assert!(A64TaggedPage::SIZE == 1 << 5) };
        self.emit_addsub_shifted(entry, table, first, false, false, 0, 5, OpWidth::W64)?;
        let distance = i64::from(A64FastTlbTable::TAGGED_OFFSET);
        self.emit_addsub_imm(entry, entry, distance, false, false, OpWidth::W64)?;

        const { assert!(A64TaggedPage::COMPARED_OFFSET == A64TaggedPage::PAGE_OFFSET + 8) };
        self.emit_page_entry(first, second, entry, A64TaggedPage::PAGE_OFFSET, true);
        self.emit_logic_reg_n(first, first, va, 0b10, false, OpWidth::W64)?; // eor
        self.emit_logic_reg_n(first, first, second, 0b00, false, OpWidth::W64)?; // and
        self.emit_miss_unless_zero(first, misses);
        if bytes > 1 && !lookup.aligned {
            // The last byte has to be in the same page.
            let beyond = i64::from(bytes - 1);
            self.emit_logic_imm_mask(first, va, 0b00, 0xfff, OpWidth::W64)?;
            self.emit_addsub_imm(first, first, beyond, false, false, OpWidth::W64)?;
            self.emit_bitfield(first, first, UBFM, 12, 63, OpWidth::W64)?;
            self.emit_miss_unless_zero(first, misses);
        }

        const { assert!(A64TaggedPage::TAGS_OFFSET == A64TaggedPage::HOST_OFFSET + 8) };
        self.emit_page_entry(first, second, entry, A64TaggedPage::HOST_OFFSET, true);
        Ok(TaggedEntry {
            host: first,
            tags: second,
            free: entry,
        })
    }

    /// Turn `page`, which has the host address of a page, into that of the guest
    /// address in `va`.
    fn emit_data_address(&mut self, page: u8, va: u8) -> Result<(), LowerError> {
        self.emit_bitfield(page, va, BFM, 0, 11, OpWidth::W64)
    }

    /// Turn `tags`, which has an address in the tags of a page, into that of the
    /// granule at the guest address in `va`.
    fn emit_tag_address(&mut self, tags: u8, va: u8) -> Result<(), LowerError> {
        let first_bit = A64_TAG_GRANULE.ilog2();
        let last_bit = first_bit + GRANULE_BITS - 1;
        self.emit_bitfield(tags, va, BFM, first_bit, last_bit, OpWidth::W64)
    }

    /// Find the host address of an access whose page is not in the ordinary table. The
    /// returned register, the second one of `lookup.work`, has it unless one of the
    /// branches in `misses` is taken. Keeps NZCV and `lookup.va`.
    pub(super) fn emit_tagged_lookup(
        &mut self,
        lookup: TaggedLookup,
        misses: &mut Vec<(usize, SlowBranchKind)>,
    ) -> Result<u8, LowerError> {
        let va = lookup.va;
        let TaggedEntry { host, tags, free } = self.emit_tagged_entry(lookup, misses)?;
        let compares = self
            .tagged_memory
            .as_ref()
            .is_some_and(|unchecked| !unchecked.contains(&lookup.guest_pc));
        if compares {
            const { assert!(A64TaggedPage::CHECKED == 1) };
            const TBZ_BIT_0: u32 = 0x3600_0000;
            let unchecked = self.code.position();
            self.emit(TBZ_BIT_0 | u32::from(host)); // tbz host, #0, <unchecked>
            let distances = later_granules(lookup.bytes, lookup.aligned);
            for distance in [0].into_iter().chain(distances) {
                let mut address = va;
                if distance != 0 {
                    let distance = i64::from(distance);
                    self.emit_addsub_imm(free, va, distance, false, false, OpWidth::W64)?;
                    address = free;
                }
                self.emit_tag_address(tags, address)?;
                self.emit_ldst_unsigned(free, tags, 0, 0b01, 0); // ldrb
                // eor free, free, va, lsr #56
                self.emit_logic_shifted(
                    free,
                    free,
                    va,
                    0b10,
                    false,
                    0b01,
                    TAG_SHIFT,
                    OpWidth::W64,
                )?;
                self.emit_logic_imm_mask(free, free, 0b00, 0xf, OpWidth::W64)?;
                self.emit_miss_unless_zero(free, misses);
            }
            let distance = Self::branch_scaled_imm(unchecked, self.code.position(), 14)?;
            let word = TBZ_BIT_0 | distance << 5 | u32::from(host);
            self.code.patch_u32(unchecked, word);
        }
        self.emit_data_address(host, va)?;
        Ok(host)
    }

    /// Look up `bytes` bytes of data and their tags for an instruction that compares
    /// none. The host address of the data is that of the probe, and its second free
    /// register has the one of the first tag. A page without an [`A64TaggedPage`]
    /// misses.
    pub(super) fn emit_tag_probe(
        &mut self,
        guest_pc: u64,
        table: i32,
        addr: &Address,
        operands: &[VReg],
        bytes: u32,
    ) -> Result<FastTlbProbe, LowerError> {
        let avoid = self.access_registers(addr, operands);
        let scratches = self.take_scratches(&avoid, 4, true)?;
        let [address, host_addr, value, spare] = [0, 1, 2, 3].map(|at| scratches.registers[at]);
        let mut branch_sites = Vec::new();
        if self.linked.is_none() {
            let table = self.emit_slot_value(table as u32, host_addr);
            branch_sites.push((self.code.position(), SlowBranchKind::Cbz(table)));
            self.emit(0xb400_0000 | u32::from(table)); // cbz table, <miss>
        }
        let held = self.held_address_register(addr);
        if held.is_none() {
            self.emit_fast_tlb_addr(addr, address, value, scratches.stack_bytes())?;
        }
        let va = held.unwrap_or(address);
        let lookup = TaggedLookup {
            guest_pc,
            table,
            va,
            bytes,
            aligned: false,
            work: [spare, host_addr, value],
        };
        let found = self.emit_tagged_entry(lookup, &mut branch_sites)?;
        debug_assert_eq!(found.host, host_addr);
        self.emit_data_address(found.host, va)?;
        self.emit_tag_address(found.tags, va)?;
        Ok(FastTlbProbe {
            scratches,
            host_addr,
            index: None,
            index_is_scaled: false,
            offset: 0,
            free: [found.free, found.tags],
            branch_sites,
            shared: None,
            recent: None,
            lookup: None,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_granule_of_an_access_has_a_distance() {
        let granule = A64_TAG_GRANULE as u32;
        for bytes in 1..=256_u32 {
            for start in 0..granule {
                let aligned = bytes.is_power_of_two() && start % bytes == 0;
                for aligned in [Some(false), aligned.then_some(true)].into_iter().flatten() {
                    let mut found: Vec<u32> = later_granules(bytes, aligned)
                        .into_iter()
                        .chain([0])
                        .map(|distance| (start + distance) / granule)
                        .collect();
                    found.sort_unstable();
                    found.dedup();
                    let expected: Vec<u32> = (0..=(start + bytes - 1) / granule).collect();
                    assert_eq!(found, expected, "{bytes} bytes at {start}, {aligned}");
                }
            }
        }
    }
}
