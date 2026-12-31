//! Paging access checks and four-level translation and access checks (Intel SDM Vol. 3A, chapter 5).

use super::address_spaces::Walk;
use super::{
    AccessType, Mmu, PTE_RSVD_MASK, SystemRegisters, TlbEntry, cr0, cr4, efer, flags, privilege,
};
use rax_core::attempt::{Frame, PAGE_BITS, Reach};
use rax_core::error::{Error, Result};
use std::sync::atomic::{AtomicU64, Ordering};
use vm_memory::bitmap::Bitmap;
use vm_memory::{GuestAddress, GuestMemory, VolatileMemory};

const ADDRESS_MASK: u64 = 0x000f_ffff_ffff_f000;

impl Mmu {
    #[inline(always)]
    pub(super) fn paging_fault_bits(access: AccessType, sregs: &SystemRegisters) -> u64 {
        let user = privilege::is_user(sregs);
        let instruction = matches!(access, AccessType::Execute)
            && (sregs.cr4 & cr4::SMEP != 0
                || (sregs.cr4 & cr4::PAE != 0 && sregs.efer & efer::NXE != 0));
        ((matches!(access, AccessType::Write) as u64) << 1)
            | ((user as u64) << 2)
            | ((instruction as u64) << 4)
    }

    #[inline(always)]
    pub(super) fn check_paging_access(
        &self,
        vaddr: u64,
        access: AccessType,
        sregs: &SystemRegisters,
        mapping: &TlbEntry,
    ) -> Result<()> {
        let user = privilege::is_user(sregs);
        // Fast path: supervisor access with no SMEP/SMAP/PKE enabled (or non-user page),
        // valid NXE state, and permitted read/write/execute rights.
        let nxe_reserved = mapping.no_execute && (sregs.efer & efer::NXE == 0);
        let denied_basic = nxe_reserved
            || (user && !mapping.user)
            || (matches!(access, AccessType::Write)
                && !mapping.writable
                && (user || sregs.cr0 & cr0::WP != 0))
            || (matches!(access, AccessType::Execute) && mapping.no_execute);
        let has_cr4_prot = mapping.user && (sregs.cr4 & ((1 << 20) | (1 << 21) | (1 << 22)) != 0);
        if !denied_basic && !has_cr4_prot {
            return Ok(());
        }
        self.check_paging_access_slow(vaddr, access, sregs, mapping)
    }

    #[cold]
    fn check_paging_access_slow(
        &self,
        vaddr: u64,
        access: AccessType,
        sregs: &SystemRegisters,
        mapping: &TlbEntry,
    ) -> Result<()> {
        let bits = Self::paging_fault_bits(access, sregs);
        if mapping.no_execute && sregs.efer & efer::NXE == 0 {
            return Err(Error::PageFault {
                vaddr,
                error_code: bits | 9,
            });
        }
        let user = privilege::is_user(sregs);
        let protection = self.protection_error_flags(access, sregs, mapping);
        let denied = protection != 0
            || (user && !mapping.user)
            || (matches!(access, AccessType::Write)
                && !mapping.writable
                && (user || sregs.cr0 & cr0::WP != 0))
            || (matches!(access, AccessType::Execute) && mapping.no_execute);
        if denied {
            return Err(Error::PageFault {
                vaddr,
                error_code: bits | 1 | protection,
            });
        }
        Ok(())
    }

    /// Set paging status bits atomically without losing concurrent guest bits.
    #[inline(always)]
    fn set_paging_status(&mut self, address: u64, flags: u64) -> Result<()> {
        if let Some(ptr) = self.ram_write_ptr::<8>(address)
            && (ptr & 7) == 0
        {
            // SAFETY: `ram_write_ptr::<8>` guarantees `[address, address + 8)`
            // is plain contiguous RAM with no active write watches, and `ptr`
            // is 8-byte aligned.
            let entry = unsafe { &*(ptr as *const AtomicU64) };
            let old = u64::from_le(entry.fetch_or(flags.to_le(), Ordering::AcqRel));
            self.access_log.table_entry(address, 8, old | flags);
            return Ok(());
        }
        let slice = self
            .memory
            .get_slice(GuestAddress(address), 8)
            .map_err(|error| {
                Error::Emulator(format!("page-table status at {address:#x}: {error}"))
            })?;
        let entry = slice.get_atomic_ref::<AtomicU64>(0).map_err(|error| {
            Error::Emulator(format!("page-table status at {address:#x}: {error}"))
        })?;
        let old = u64::from_le(entry.fetch_or(flags.to_le(), Ordering::AcqRel));
        slice.bitmap().mark_dirty(0, 8);
        self.access_log.table_entry(address, 8, old | flags);
        Ok(())
    }

    /// Where the tables of `sregs` put the page of a data access to `vaddr`. This
    /// has none of the effects of an access, and it does not check its rights.
    /// Returns `None` if the page is not mapped, or if this kind of paging is not
    /// supported.
    pub(crate) fn find_frame(&self, vaddr: u64, sregs: &SystemRegisters) -> Option<Frame> {
        let (physical, is_global) = match self.paging_enabled(sregs) {
            // User mode has no physical addresses.
            _ if self.flat.is_some() => return None,
            false => (vaddr, false),
            true if self.long_mode(sregs) => self.find_page(vaddr, sregs)?,
            true if sregs.cr4 & cr4::PAE == 0 => self.find_legacy_page(vaddr as u32, sregs)?,
            true => return None,
        };
        let page = physical & ADDRESS_MASK;
        let backing = self.backing_page(page);
        Some(Frame {
            number: backing.unwrap_or(page) >> PAGE_BITS,
            reach: match is_global && sregs.cr4 & cr4::PGE != 0 {
                true => Reach::Everywhere,
                false => Reach::Root,
            },
            is_device: backing.is_none() || self.page_has_device(page),
        })
    }

    /// The physical address for `vaddr` in long mode, and whether the page is
    /// marked as global.
    fn find_page(&self, vaddr: u64, sregs: &SystemRegisters) -> Option<(u64, bool)> {
        if !Self::is_canonical(vaddr) {
            return None;
        }
        let mut table = sregs.cr3 & ADDRESS_MASK;
        for (level, shift) in [39, 30, 21, 12].into_iter().enumerate() {
            let entry = self.read_pte(table + ((vaddr >> shift) & 511) * 8).ok()?;
            if entry & flags::PRESENT == 0 {
                return None;
            }
            if level == 3 || (level != 0 && entry & flags::HUGE_PAGE != 0) {
                let offset = (1u64 << shift) - 1;
                let base = entry & ADDRESS_MASK & !offset;
                return Some((base | (vaddr & offset), entry & flags::GLOBAL != 0));
            }
            table = entry & ADDRESS_MASK;
        }
        None
    }

    #[cold]
    pub(super) fn translate_slow(
        &mut self,
        vaddr: u64,
        access: AccessType,
        sregs: &SystemRegisters,
        tlb_index: usize,
        tlb_vpn: u64,
    ) -> Result<u64> {
        if !self.long_mode(sregs) {
            if sregs.cr4 & cr4::PAE == 0 {
                return self.translate_legacy32(vaddr, access, sregs, tlb_index, tlb_vpn);
            }
            return Err(Error::Emulator(
                "only 64-bit long mode paging is supported".to_string(),
            ));
        }
        let fault_bits = Self::paging_fault_bits(access, sregs);
        let mut table = sregs.cr3 & ADDRESS_MASK;
        let mut writable = true;
        let mut user = true;
        let mut no_execute = false;
        let mut walk = Walk::default();
        for (level, shift) in [39, 30, 21, 12].into_iter().enumerate() {
            let address = table + ((vaddr >> shift) & 511) * 8;
            let entry = self.read_pte(address)?;
            if entry & flags::PRESENT == 0 {
                return Err(Error::PageFault {
                    vaddr,
                    error_code: fault_bits,
                });
            }
            let leaf = level == 3 || (level != 0 && entry & flags::HUGE_PAGE != 0);
            let mut reserved = PTE_RSVD_MASK;
            if sregs.efer & efer::NXE == 0 {
                reserved |= flags::NO_EXECUTE;
            }
            if level == 0 {
                reserved |= flags::HUGE_PAGE;
            }
            if leaf && shift > 12 {
                // A large-page PAT bit is bit 12; lower address bits above it
                // must be zero. At level 3 bit 7 is PAT, not a PS selector.
                reserved |= ((1u64 << shift) - 1) & ADDRESS_MASK & !(1 << 12);
            }
            if entry & reserved != 0 {
                return Err(Error::PageFault {
                    vaddr,
                    error_code: fault_bits | 9,
                });
            }
            writable &= entry & flags::WRITABLE != 0;
            user &= entry & flags::USER != 0;
            no_execute |= entry & flags::NO_EXECUTE != 0;
            if entry & flags::ACCESSED == 0 {
                self.set_paging_status(address, flags::ACCESSED)?;
            }
            if leaf {
                let offset_mask = (1u64 << shift) - 1;
                let mut dirty = entry & flags::DIRTY != 0;
                let mapping = TlbEntry {
                    vpn: tlb_vpn,
                    phys_base: entry & ADDRESS_MASK & !offset_mask,
                    generation: self.generation_of(entry, sregs),
                    page_shift: shift as u8,
                    writable,
                    user,
                    no_execute,
                    dirty,
                    protection_key: ((entry >> 59) & 15) as u8,
                };
                self.check_paging_access(vaddr, access, sregs, &mapping)?;
                if matches!(access, AccessType::Write) && !dirty {
                    self.set_paging_status(address, flags::DIRTY)?;
                    dirty = true;
                }
                if shift > 12 {
                    self.large_pages.insert(vaddr, shift as u8);
                }
                self.tlb[tlb_index] = TlbEntry { dirty, ..mapping };
                if mapping.generation == self.tlb_generation {
                    let status = flags::ACCESSED | if dirty { flags::DIRTY } else { 0 };
                    walk.push(address, entry | status);
                    self.address_spaces.record(&walk);
                }
                return Ok(mapping.phys_base | (vaddr & offset_mask));
            }
            walk.push(address, entry | flags::ACCESSED);
            table = entry & ADDRESS_MASK;
        }
        Err(Error::Emulator(
            "four-level walk ended without a leaf".to_string(),
        ))
    }

    #[inline(always)]
    pub(super) fn read_pte(&self, paddr: u64) -> Result<u64> {
        if let Some(ptr) = self.ram_ptr::<8>(paddr)
            && (ptr & 7) == 0
        {
            // SAFETY: `ram_ptr::<8>` guarantees `[paddr, paddr + 8)` lies in
            // contiguous plain RAM, and `ptr` is 8-byte aligned.
            let entry = unsafe { &*(ptr as *const AtomicU64) };
            return Ok(u64::from_le(entry.load(Ordering::Acquire)));
        }
        let slice = self
            .memory
            .get_slice(GuestAddress(paddr), 8)
            .map_err(|error| {
                Error::Emulator(format!("failed to read PTE at {paddr:#x}: {error}"))
            })?;
        let entry = slice.get_atomic_ref::<AtomicU64>(0).map_err(|error| {
            Error::Emulator(format!("failed to read PTE at {paddr:#x}: {error}"))
        })?;
        Ok(u64::from_le(entry.load(Ordering::Acquire)))
    }
}
