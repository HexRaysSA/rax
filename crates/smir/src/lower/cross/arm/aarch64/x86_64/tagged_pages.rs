//! Inline accesses to a memory with allocation tags, see [`A64TaggedPages`].
//!
//! With [`Aarch64X86_64Lowerer::set_tagged_memory`], an access that misses the
//! ordinary table looks at the entry with the tags of its page. If the page needs
//! that, each granule of the access has to have the tag of the address. The host does
//! not reorder the loads of tags with other ones, nor with earlier stores if the guest
//! has a barrier between them.

use crate::abi::aarch64::recent_pages::A64FastTlbTable;
use crate::abi::aarch64::tagged_pages::{A64_TAG_GRANULE, A64TaggedPage, A64TaggedPages};
use crate::hash::FastHashSet;
use crate::ir::types::{DispSize, OpWidth, VReg};
use crate::lower::LowerError;
use crate::lower::regalloc::PhysReg;
use crate::lower::x86_64::X86Cond;

use super::asm::Mem;
use super::tlb::{ADD_OPCODE, AND_OPCODE, GuestRange, XOR_OPCODE};
use super::{ACC, Aarch64X86_64Lowerer, RHS};

/// Position of the logical tag in an address.
const TAG_SHIFT: u8 = 56;
/// Mask of the number of a granule in its page.
const GRANULE_MASK: i64 = 4096 / A64_TAG_GRANULE as i64 - 1;
/// Mask of the number of a page.
const PAGE_MASK: i64 = -4096;

/// Distances from the address of an access of `bytes` bytes to an address in each of
/// its granules, some of which can be the same one.
fn granules(bytes: i64, aligned: bool) -> Vec<i64> {
    let granule = A64_TAG_GRANULE as i64;
    let mut distances: Vec<i64> = (0..bytes).step_by(granule as usize).collect();
    if bytes > 1 && !aligned {
        distances.push(bytes - 1);
    }
    distances
}

/// A field of the entry in `ACC`.
fn field(offset: i32) -> Mem {
    Mem::at(ACC, A64FastTlbTable::TAGGED_OFFSET + offset)
}

impl Aarch64X86_64Lowerer {
    /// The memory has allocation tags, and the TLB pointers lead to
    /// [`A64FastTlbTable`]s. The accesses of the instructions at the guest PCs in
    /// `unchecked` compare no tags.
    pub fn set_tagged_memory(&mut self, unchecked: FastHashSet<u64>) {
        self.tagged_memory = Some(unchecked);
    }

    /// Set `ACC` so that [`field`] is in the entry for the page of `range`. A failed
    /// lookup takes one of the jumps in `misses`. Uses `RHS`.
    fn emit_tagged_entry(&mut self, range: GuestRange, misses: &mut Vec<usize>) {
        let address = range.address;
        const { assert!(A64TaggedPage::SIZE == 1 << 5) };
        const OFFSET_MASK: i64 = (A64TaggedPages::ENTRIES as i64 - 1) << 5;
        let mut e = self.asm();
        e.emit_mov_rr(ACC, address, OpWidth::W32);
        e.emit_shr_ri(ACC, 12 - 5, OpWidth::W32);
        e.emit_and_ri(ACC, OFFSET_MASK, OpWidth::W32);
        self.emit_add_table(ACC, range.table);

        self.asm().emit_mov_rr(RHS, address, OpWidth::W64);
        self.emit_alu_operand(XOR_OPCODE, RHS, field(A64TaggedPage::PAGE_OFFSET));
        self.emit_alu_operand(AND_OPCODE, RHS, field(A64TaggedPage::COMPARED_OFFSET));
        misses.push(self.emit_jcc_placeholder(X86Cond::Ne));
        if range.size > 1 && !range.aligned {
            // The last byte is in another page if this bit changes.
            const LOWEST_PAGE_BIT: i64 = 1 << 12;
            let beyond = range.size as i32 - 1;
            let mut e = self.asm();
            e.emit_lea_disp(RHS, address, beyond, DispSize::Auto);
            e.emit_xor_rr(RHS, address, OpWidth::W64);
            e.emit_test_ri(RHS, LOWEST_PAGE_BIT, OpWidth::W32);
            misses.push(self.emit_jcc_placeholder(X86Cond::Ne));
        }
    }

    /// Set `ACC`, which has the entry, to the distance from the guest address in
    /// `address` to its host address. Uses `RHS`.
    fn emit_tagged_distance(&mut self, address: PhysReg) {
        const { assert!(A64TaggedPage::CHECKED < 4096) };
        let host = field(A64TaggedPage::HOST_OFFSET);
        let mut e = self.asm();
        e.emit_mov_rr(RHS, address, OpWidth::W64);
        e.emit_and_ri(RHS, PAGE_MASK, OpWidth::W64);
        e.emit_mov_rm(ACC, host.base, host.disp, OpWidth::W64);
        e.emit_sub_rr(ACC, RHS, OpWidth::W64);
        // Both are pages, apart from the bit for checked accesses.
        e.emit_and_ri(ACC, PAGE_MASK, OpWidth::W64);
    }

    /// Set `RHS` to the host address of the tag for the byte `distance` bytes behind
    /// `address`. `ACC` has the entry.
    fn emit_tag_address(&mut self, address: PhysReg, distance: i64) {
        const { assert!(A64_TAG_GRANULE == 1 << 4) };
        let mut e = self.asm();
        if distance == 0 {
            e.emit_mov_rr(RHS, address, OpWidth::W32);
        } else {
            e.emit_lea_disp(RHS, address, distance as i32, DispSize::Auto);
        }
        e.emit_shr_ri(RHS, 4, OpWidth::W32);
        e.emit_and_ri(RHS, GRANULE_MASK, OpWidth::W32);
        self.emit_alu_operand(ADD_OPCODE, RHS, field(A64TaggedPage::TAGS_OFFSET));
    }

    /// Find the host address of an access whose page is not in the ordinary table. The
    /// distance to it from the guest address is in `ACC` unless one of the jumps in
    /// `misses` is taken. Uses `RHS`.
    pub(super) fn emit_tagged_lookup(
        &mut self,
        range: GuestRange,
        misses: &mut Vec<usize>,
    ) -> Result<(), LowerError> {
        self.emit_tagged_entry(range, misses);
        let compares = self
            .tagged_memory
            .as_ref()
            .is_some_and(|unchecked| !unchecked.contains(&range.guest_pc));
        if compares {
            let host = field(A64TaggedPage::HOST_OFFSET);
            self.asm().emit_test_mi_disp(
                host.base,
                host.disp,
                DispSize::Auto,
                A64TaggedPage::CHECKED as i64,
                OpWidth::W8,
            );
            let unchecked = self.emit_jcc_placeholder(X86Cond::E);
            for distance in granules(range.size, range.aligned) {
                self.emit_tag_address(range.address, distance);
                self.emit_host_load(RHS, Mem::at(RHS, 0), 1, false);
                let mut e = self.asm();
                e.emit_shl_ri(RHS, TAG_SHIFT, OpWidth::W64);
                e.emit_xor_rr(RHS, range.address, OpWidth::W64);
                e.emit_shr_ri(RHS, TAG_SHIFT, OpWidth::W64);
                e.emit_test_ri(RHS, 0xf, OpWidth::W32);
                misses.push(self.emit_jcc_placeholder(X86Cond::Ne));
            }
            self.patch_rel32_to_current(unchecked)?;
        }
        self.emit_tagged_distance(range.address);
        Ok(())
    }

    /// Look up data and their tags for an instruction that compares none. Puts the host
    /// address of the data in `data` and that of the first tag in `tags`, if there are
    /// such registers. A page without an [`A64TaggedPage`] takes one of the jumps in
    /// `misses`. Uses `ACC` and `RHS`.
    pub(super) fn emit_tag_lookup(
        &mut self,
        range: GuestRange,
        data: Option<VReg>,
        tags: Option<VReg>,
        misses: &mut Vec<usize>,
    ) -> Result<(), LowerError> {
        self.emit_tagged_entry(range, misses);
        if let Some(tags) = tags {
            self.emit_tag_address(range.address, 0);
            self.write_gpr(tags, RHS)?;
        }
        if let Some(data) = data {
            self.emit_tagged_distance(range.address);
            self.asm().emit_add_rr(ACC, range.address, OpWidth::W64);
            self.write_gpr(data, ACC)?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_granule_of_an_access_has_a_distance() {
        let granule = A64_TAG_GRANULE as i64;
        for bytes in 1..=256_i64 {
            for start in 0..granule {
                let aligned = bytes.count_ones() == 1 && start % bytes == 0;
                for aligned in [Some(false), aligned.then_some(true)].into_iter().flatten() {
                    let mut found: Vec<i64> = granules(bytes, aligned)
                        .into_iter()
                        .map(|distance| (start + distance) / granule)
                        .collect();
                    found.sort_unstable();
                    found.dedup();
                    let expected: Vec<i64> = (0..=(start + bytes - 1) / granule).collect();
                    assert_eq!(found, expected, "{bytes} bytes at {start}, {aligned}");
                }
            }
        }
    }
}
