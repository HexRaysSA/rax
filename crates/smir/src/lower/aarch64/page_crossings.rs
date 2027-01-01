//! Accesses that start in one page and end in the next one.
//!
//! A probe looks at one page, so an access to two of them misses even if the fast
//! TLB has both. A loop with pairs of Q registers does that once for each page that
//! it walks if its data is aligned to 16 bytes only. The callback of such an access
//! costs as much as hundreds of hits: it saves all registers, and to read FPSR, the
//! host waits for every floating-point operation in front of it.
//!
//! If the entries of both pages have the same distance to the host addresses, the
//! access is in one piece in the memory of the host as well. The instruction of the
//! fast path then performs it, under the conditions under which it accesses one
//! page. If the pages are apart in the host, an access to whole Q registers has the
//! forms of `split_vectors`. Another pair whose second register starts the second page
//! becomes one access for each register, which is what the architecture promises of
//! it. Every other access calls back.

use crate::abi::aarch64::{A64_FAST_TLB_BITS, A64FastTlbEntry};
use crate::ir::types::{Address, MemWidth, OpWidth, VReg, VecWidth};
use crate::lower::LowerError;

use super::Aarch64Lowerer;
use super::fast_tlb::{FastTlbAccess, FastTlbProbe};
use super::linked::Scratches;
use super::split_vectors::SplitVectors;

/// Accesses of fewer bytes cross a page so rarely that they are not worth the code.
const LEAST_BYTES: u32 = 16;
/// Offset of the distance to the host address in an entry of the TLB, as the
/// immediate of a load of 8 bytes.
const ADDEND: u32 = A64FastTlbEntry::HOST_ADDEND_OFFSET as u32 / 8;

/// A lookup in the table of the fast TLB whose access can still use the fast path.
#[derive(Clone, Debug)]
pub(super) struct PageLookup {
    /// Where the access continues with its host address.
    pub(super) resume: usize,
    /// Offset of the pointer to the table in the state.
    pub(super) table: i32,
    pub(super) addr: Address,
    pub(super) bytes: u32,
    /// The register that holds the guest address, if there is one.
    pub(super) held: Option<u8>,
    /// The register for the host address. The access adds the two parts itself
    /// if there is none.
    pub(super) host_addr: Option<u8>,
    /// The scratch registers for the address, the distance and the tag, and the
    /// bytes on the stack.
    pub(super) scratches: [u8; 3],
    pub(super) stack_bytes: u32,
}

impl PageLookup {
    /// Whether the slow path of the access looks for a second page.
    pub(super) fn can_cross(&self) -> bool {
        self.bytes >= LEAST_BYTES
    }
}

/// How an access continues if its pages are apart in the host.
#[derive(Clone, Copy, Debug)]
enum Apart {
    /// As one access for each register of a pair, `bytes` bytes long. The words of
    /// the two accesses have offset 0 and no base register.
    Halves {
        words: [u32; 2],
        bytes: u32,
    },
    Vectors(SplitVectors),
}

/// An access that can end as several others.
#[derive(Clone, Copy)]
pub(super) struct SplitAccess<'a> {
    pub(super) access: FastTlbAccess,
    /// The scratch registers to restore, and where the code continues then.
    pub(super) scratches: &'a Scratches,
    pub(super) end: usize,
}

impl Aarch64Lowerer {
    /// The lookup of `probe`, which has just been emitted by `emit_range_probe` for
    /// the TLB at `table` of the state. `None` if a second page needs other checks.
    /// Nothing but a miss of this probe may lead to its slow path.
    pub(super) fn completed_lookup(
        &self,
        probe: &FastTlbProbe,
        table: i32,
        addr: &Address,
        bytes: u32,
    ) -> Option<PageLookup> {
        // Other regions can have no table, and a page with tags has other entries.
        if self.linked.is_none() || self.has_tagged_memory() {
            return None;
        }
        let &[own, addend, tag] = probe.scratches.registers.first_chunk()?;
        Some(PageLookup {
            resume: self.code.position(),
            table,
            addr: addr.clone(),
            bytes,
            held: self.held_address_register(addr),
            host_addr: Some(probe.host_addr),
            scratches: [own, addend, tag],
            stack_bytes: probe.stack_bytes(),
        })
    }

    /// How `access` continues if its pages are apart. `None` if it calls back, for
    /// example because a register needs more than a load or store of a host register.
    fn form_across_pages(&self, access: FastTlbAccess) -> Option<Apart> {
        let vectors = |first: VReg, second: Option<VReg>, is_load| {
            let second = match second {
                Some(second) => Some(Self::fp_reg(second).ok()?),
                None => None,
            };
            Some(Apart::Vectors(SplitVectors {
                first: Self::fp_reg(first).ok()?,
                second,
                is_load,
            }))
        };
        match access {
            FastTlbAccess::VectorLoad {
                dst,
                width: VecWidth::V128,
            } => vectors(dst, None, true),
            FastTlbAccess::VectorStore {
                src,
                width: VecWidth::V128,
            } => vectors(src, None, false),
            FastTlbAccess::VectorPair {
                registers: [first, second],
                width: MemWidth::B16,
                is_load,
            } => vectors(first, Some(second), is_load),
            FastTlbAccess::VectorPair {
                registers,
                width,
                is_load,
            } => Self::halves(
                registers.map(|it| Self::fp_reg(it).ok()),
                width,
                true,
                is_load,
            ),
            FastTlbAccess::LoadPair { dsts, width } => {
                Self::halves(dsts.map(|it| self.host_register(it)), width, false, true)
            }
            FastTlbAccess::StorePair { srcs, width } => {
                Self::halves(srcs.map(|it| self.stored_register(it)), width, false, false)
            }
            _ => None,
        }
    }

    /// The two accesses that a pair of registers of 4 or 8 bytes consists of.
    fn halves(
        registers: [Option<u8>; 2],
        width: MemWidth,
        is_vector: bool,
        is_load: bool,
    ) -> Option<Apart> {
        let size = match width {
            MemWidth::B4 => 0b10,
            MemWidth::B8 => 0b11,
            _ => return None,
        };
        // LDR and STR (immediate, unsigned offset).
        let common =
            0x3900_0000 | size << 30 | u32::from(is_vector) << 26 | u32::from(is_load) << 22;
        let [first, second] = registers;
        Some(Apart::Halves {
            words: [common | u32::from(first?), common | u32::from(second?)],
            bytes: width.bytes(),
        })
    }

    /// Continue the access of `lookup` with its host address if its first and its
    /// last byte are in two pages that follow each other in the host. If the pages
    /// are apart, perform `split` as several accesses if it has such a form. In every
    /// other case, the code continues behind this one, with the scratch registers
    /// undefined.
    ///
    /// The lookup has missed, so the access is not in a page that has an entry.
    pub(super) fn emit_lookup_of_two_pages(
        &mut self,
        lookup: &PageLookup,
        split: Option<SplitAccess<'_>>,
    ) -> Result<(), LowerError> {
        let [own, addend, tag] = lookup.scratches;
        if lookup.held.is_none() {
            self.emit_fast_tlb_addr(&lookup.addr, own, tag, lookup.stack_bytes)?;
        }
        let va = lookup.held.unwrap_or(own);

        let slot = lookup.table as u32;
        let (table, saved) = match self.slot_home(slot) {
            Some(home) => (home, None),
            None => {
                let used = lookup.scratches.into_iter().chain(lookup.held);
                let free = Self::scratch_regs(&used.collect::<Vec<_>>(), 1)?[0];
                self.emit_push_scratch(free);
                self.emit_state_access(free, slot, true);
                (free, Some(free))
            }
        };

        let [first_missing, second_missing, apart] =
            self.emit_two_entries(lookup.scratches, table, va, lookup.bytes)?;
        if let Some(saved) = saved {
            self.emit_pop_scratch(saved);
        }
        if lookup.held.is_none() {
            let beyond = i64::from(lookup.bytes - 1);
            self.emit_addsub_imm(own, own, beyond, true, false, OpWidth::W64)?;
        }
        if let Some(host_addr) = lookup.host_addr {
            self.emit_addsub_reg(host_addr, va, addend, false, false, OpWidth::W64)?;
        }
        self.emit_branch_to_offset(lookup.resume)?;

        let form = split.and_then(|split| Some((self.form_across_pages(split.access)?, split)));
        let refused = match form {
            Some((form, split)) => {
                self.patch_compare_branch_to_current(apart, tag, true)?;
                self.emit_logic_reg_n(tag, tag, addend, 0b10, false, OpWidth::W64)?; // eor
                let refused = self.emit_parts(lookup, form, saved)?;
                self.emit_saved_scratches(split.scratches);
                self.emit_branch_to_offset(split.end)?;
                refused
            }
            None => (apart, tag, true),
        };
        let missing = [(first_missing, tag, true), (second_missing, tag, true)];
        for (site, register, nonzero) in missing.into_iter().chain([refused]) {
            self.patch_compare_branch_to_current(site, register, nonzero)?;
        }
        if let Some(saved) = saved {
            self.emit_pop_scratch(saved);
        }
        Ok(())
    }

    /// Perform an access of the form `form` through the two entries that
    /// `emit_lookup_of_two_pages` has compared. Returns the branch to code that calls
    /// back: its position, its register, and whether it is a `cbnz` and not a `cbz`.
    ///
    /// The scratch registers hold the address of the last byte and the distances of
    /// the first and of the second page. `saved` is on top of the stack.
    fn emit_parts(
        &mut self,
        lookup: &PageLookup,
        form: Apart,
        saved: Option<u8>,
    ) -> Result<(usize, u8, bool), LowerError> {
        let [last, first, second] = lookup.scratches;
        match form {
            Apart::Halves { words, bytes } => {
                debug_assert_eq!(lookup.bytes, 2 * bytes);
                let bytes = i64::from(bytes);
                self.emit_addsub_reg(second, second, last, false, false, OpWidth::W64)?;
                self.emit_addsub_imm(second, second, bytes - 1, true, false, OpWidth::W64)?;
                self.emit_addsub_reg(first, first, last, false, false, OpWidth::W64)?;
                self.emit_addsub_imm(first, first, 2 * bytes - 1, true, false, OpWidth::W64)?;
                // Pages of the guest and of the host start at the same places.
                self.emit_logic_imm_mask(last, second, 0b00, 0xfff, OpWidth::W64)?;
                let crosses = self.code.position();
                self.emit(0xb500_0000 | u32::from(last)); // cbnz last, <refused>

                if let Some(saved) = saved {
                    self.emit_pop_scratch(saved);
                }
                for (word, base) in words.into_iter().zip([first, second]) {
                    self.emit(word | u32::from(base) << 5);
                }
                Ok((crosses, last, true))
            }
            Apart::Vectors(vectors) => {
                debug_assert_eq!(lookup.bytes, vectors.bytes());
                let without_page = self.emit_branch_without_page(first);
                if let Some(saved) = saved {
                    self.emit_pop_scratch(saved);
                }
                self.emit_split_vectors(vectors, lookup.scratches)?;
                Ok((without_page, first, false))
            }
        }
    }

    /// Compare the first and the last of the `bytes` bytes at the guest address in `va`
    /// with their entries in the TLB whose address is in `table`. Returns the positions
    /// of three branches, each a `cbnz` of the last scratch register: for a missing
    /// first page, for a missing second page, and for pages that are apart in the host.
    ///
    /// Behind the code, the scratch registers hold the address of the last byte, the
    /// distance of the first page to the host, and its bits that differ from those of
    /// the second page. The first of these registers can be `va`.
    pub(super) fn emit_two_entries(
        &mut self,
        [last, first, tag]: [u8; 3],
        table: u8,
        va: u8,
        bytes: u32,
    ) -> Result<[usize; 3], LowerError> {
        self.emit_entry_address(first, table, va, tag)?;
        self.emit_page_entry(tag, first, first, 0, true);
        let first_missing = self.emit_branch_to_other_page(tag, va)?;

        self.emit_addsub_imm(last, va, i64::from(bytes - 1), false, false, OpWidth::W64)?;
        self.emit_entry_address(tag, table, last, tag)?;
        self.emit_ldst_unsigned(tag, tag, 3, 0b01, 0);
        let second_missing = self.emit_branch_to_other_page(tag, last)?;

        self.emit_entry_address(tag, table, last, tag)?;
        self.emit_ldst_unsigned(tag, tag, 3, 0b01, ADDEND);
        self.emit_logic_reg_n(tag, tag, first, 0b10, false, OpWidth::W64)?; // eor
        let apart = self.code.position();
        self.emit(0xb500_0000 | u32::from(tag)); // cbnz tag, <apart>
        Ok([first_missing, second_missing, apart])
    }

    /// Branch if the distance of the first page, in the register `first`, is 0, as in an
    /// entry without a page. `emit_two_entries` accepts no such entry, so this is a
    /// second guard. Returns the position of the branch, a `cbz` of `first`.
    pub(super) fn emit_branch_without_page(&mut self, first: u8) -> usize {
        let site = self.code.position();
        self.emit(0xb400_0000 | u32::from(first)); // cbz first, <refused>
        site
    }

    /// Access `vectors` in two pages that are apart. `scratches` hold the address of
    /// the last byte and the distances of both pages to the host.
    pub(super) fn emit_split_vectors(
        &mut self,
        vectors: SplitVectors,
        scratches: [u8; 3],
    ) -> Result<(), LowerError> {
        let pointer = Self::scratch_regs(&scratches, 1)?[0];
        for word in vectors.words(scratches, pointer) {
            self.emit(word);
        }
        Ok(())
    }

    /// Put the address of the entry for the guest address `va` into `dst`, given the
    /// register with the address of the table. `index` can be `dst`.
    fn emit_entry_address(
        &mut self,
        dst: u8,
        table: u8,
        va: u8,
        index: u8,
    ) -> Result<(), LowerError> {
        let last_bit = 12 + A64_FAST_TLB_BITS - 1;
        self.emit_bitfield(index, va, 0b10, 12, last_bit, OpWidth::W64)?; // ubfx
        self.emit_addsub_shifted(dst, table, index, false, false, 0, 4, OpWidth::W64)
    }

    /// Branch if `tag`, which this changes, is not the page of the address `va`.
    /// Returns the position of the branch, a `cbnz` of `tag`.
    ///
    /// The rotation moves the lowest 12 bits of the tag to where the number of a page
    /// has zeros. They are ones in an entry without a page, so it matches no address.
    /// The distance from the tag to `va` would not do: the first page of all
    /// addresses follows that tag.
    fn emit_branch_to_other_page(&mut self, tag: u8, va: u8) -> Result<usize, LowerError> {
        const { assert!(A64FastTlbEntry::INVALID.vpage_tag & 0xfff != 0) };
        let register = u32::from(tag);
        self.emit(0x93c0_0000 | register << 16 | 12 << 10 | register << 5 | register); // ror #12
        // eor tag, tag, va, lsr #12
        self.emit_logic_shifted(tag, tag, va, 0b10, false, 0b01, 12, OpWidth::W64)?;
        let site = self.code.position();
        self.emit(0xb500_0000 | u32::from(tag)); // cbnz tag, <missing>
        Ok(site)
    }
}
