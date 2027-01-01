//! Host addresses of an area in plain RAM that one instruction accesses in many
//! parts, such as the save area of XSAVE. The checks of the pages take place
//! once for all parts.

use super::{AccessType, LAPIC_BASE, LAPIC_SIZE, MemoryAccessKind, Mmu, crossing_next};
use rax_state::snapshot::SystemRegisters;

const PAGE_SIZE: usize = 0x1000;

/// Consecutive bytes of guest RAM in one page or in two.
pub(crate) struct AreaWindow {
    /// Host addresses of the first byte and of the first byte in the second
    /// page.
    pages: [*mut u8; 2],
    /// Number of bytes from the first one to the end of its page.
    split: usize,
    len: usize,
}

impl AreaWindow {
    /// Host address of the `len` bytes at `offset` if they lie in one page.
    #[inline]
    fn contiguous(&self, offset: usize, len: usize) -> Option<*mut u8> {
        let end = offset.checked_add(len)?;
        if end > self.len {
            None
        } else if end <= self.split {
            Some(self.pages[0].wrapping_add(offset))
        } else if offset >= self.split {
            Some(self.pages[1].wrapping_add(offset - self.split))
        } else {
            None
        }
    }

    /// Host addresses and sizes of the `len` bytes at `offset` in both pages.
    #[inline]
    fn parts(&self, offset: usize, len: usize) -> [(*mut u8, usize); 2] {
        assert!(offset <= self.len && len <= self.len - offset);
        let first = self.split.saturating_sub(offset).min(len);
        let second = (offset + first).saturating_sub(self.split);
        [
            (self.pages[0].wrapping_add(offset), first),
            (self.pages[1].wrapping_add(second), len - first),
        ]
    }

    /// Copy the bytes at `offset` into `bytes`.
    ///
    /// # Safety
    /// The guest memory must be mapped as it was when [`Mmu::area_window`]
    /// returned the window.
    #[inline]
    pub(crate) unsafe fn read(&self, offset: usize, bytes: &mut [u8]) {
        if let Some(source) = self.contiguous(offset, bytes.len()) {
            // SAFETY: the bytes are readable RAM of the guest. Other CPUs can
            // change them at the same time.
            unsafe { std::ptr::copy_nonoverlapping(source, bytes.as_mut_ptr(), bytes.len()) };
            return;
        }
        let parts = self.parts(offset, bytes.len());
        let mut destination = bytes.as_mut_ptr();
        for (source, len) in parts {
            // SAFETY: as above, and the parts are as long as `bytes` together.
            unsafe {
                std::ptr::copy_nonoverlapping(source, destination, len);
                destination = destination.add(len);
            }
        }
    }

    /// Copy `bytes` to `offset`. The caller reports the stores with
    /// [`Mmu::report_area_store`] afterwards.
    ///
    /// # Safety
    /// The guest memory must be mapped as it was when [`Mmu::area_window`]
    /// returned the window, which must have been opened for writes.
    #[inline]
    pub(crate) unsafe fn write(&self, offset: usize, bytes: &[u8]) {
        if let Some(destination) = self.contiguous(offset, bytes.len()) {
            // SAFETY: the bytes are writable RAM of the guest.
            unsafe { std::ptr::copy_nonoverlapping(bytes.as_ptr(), destination, bytes.len()) };
            return;
        }
        let parts = self.parts(offset, bytes.len());
        let mut source = bytes.as_ptr();
        for (destination, len) in parts {
            // SAFETY: as above, and the parts are as long as `bytes` together.
            unsafe {
                std::ptr::copy_nonoverlapping(source, destination, len);
                source = source.add(len);
            }
        }
    }

    /// Copy the quadwords at `offset` into `words`.
    ///
    /// # Safety
    /// As for [`Self::read`].
    #[inline]
    pub(crate) unsafe fn read_words(&self, offset: usize, words: &mut [u64]) {
        let len = size_of_val(words);
        // SAFETY: the bytes belong to `words`, and each value is valid for them.
        let bytes = unsafe { std::slice::from_raw_parts_mut(words.as_mut_ptr().cast(), len) };
        // SAFETY: the caller fulfills the contract.
        unsafe { self.read(offset, bytes) };
        if cfg!(target_endian = "big") {
            for word in words {
                *word = u64::from_le(*word);
            }
        }
    }

    /// Copy `words` to `offset`, as [`Self::write`] does.
    ///
    /// # Safety
    /// As for [`Self::write`].
    #[inline]
    pub(crate) unsafe fn write_words(&self, offset: usize, words: &[u64]) {
        if cfg!(target_endian = "big") {
            for (index, word) in words.iter().enumerate() {
                // SAFETY: the caller fulfills the contract.
                unsafe { self.write(offset + index * 8, &word.to_le_bytes()) };
            }
            return;
        }
        // SAFETY: the bytes belong to `words`, and all of them have a value.
        let bytes =
            unsafe { std::slice::from_raw_parts(words.as_ptr().cast(), size_of_val(words)) };
        // SAFETY: the caller fulfills the contract.
        unsafe { self.write(offset, bytes) };
    }
}

impl Mmu {
    /// Check that an entire translated access resolves to ordinary RAM without
    /// performing the data access. Native helpers that may subsequently deopt
    /// use this fail-closed probe to avoid speculatively touching MMIO and then
    /// repeating a device access during direct replay. Handlers that can leave
    /// an instruction to the evaluation of its lifted operations use it for the
    /// same reason.
    pub(super) fn range_is_plain_ram(
        &mut self,
        vaddr: u64,
        len: usize,
        access: AccessType,
        sregs: &SystemRegisters,
    ) -> bool {
        if len == 0 {
            return true;
        }
        if !self.can_access_as_plain_ram(vaddr, len, sregs) {
            return false;
        }
        let mut current = vaddr;
        let mut remaining = len;
        loop {
            let chunk = remaining.min(PAGE_SIZE - (current as usize & (PAGE_SIZE - 1)));
            if self
                .translate_plain_ram(current, chunk, access, sregs)
                .is_none()
            {
                return false;
            }
            remaining -= chunk;
            if remaining == 0 {
                return true;
            }
            // `can_access_as_plain_ram` has checked the end of the range.
            current += chunk as u64;
        }
    }

    /// Whether the `len` bytes at `vaddr` do not wrap, nobody watches them, and
    /// no access to them raises #AC. Outside 64-bit mode, the address behind
    /// 4 GiB - 1 is 0. The size does not tell the alignment of every operand, so
    /// the strictest one with that size decides.
    fn can_access_as_plain_ram(&self, vaddr: u64, len: usize, sregs: &SystemRegisters) -> bool {
        if crossing_next(vaddr, vaddr, len as u64 - 1, sregs) < vaddr {
            return false;
        }
        #[cfg(feature = "smir-jit")]
        if self.is_watched(vaddr, len as u64) {
            return false;
        }
        let alignment = len.min(8).next_power_of_two() as u64;
        self.check_alignment(vaddr, alignment, MemoryAccessKind::Read, sregs)
            .is_ok()
    }

    /// Physical address of the `len` bytes at `vaddr`, which are in one page.
    /// `None` if the access faults, if a part of them is not ordinary RAM or, for
    /// a write, if the page has code of this CPU.
    fn translate_plain_ram(
        &mut self,
        vaddr: u64,
        len: usize,
        access: AccessType,
        sregs: &SystemRegisters,
    ) -> Option<u64> {
        let paddr = self.translate(vaddr, access, sregs).ok()?;
        let end = paddr.checked_add(len as u64)?;
        let overlaps_lapic = paddr < LAPIC_BASE + LAPIC_SIZE && end > LAPIC_BASE;
        let overlaps_pci = paddr < self.pci_ap_hi && end > self.pci_ap_lo;
        if !self.in_ram(paddr, len)
            || overlaps_lapic
            || overlaps_pci
            || self.overlaps_ioapic(paddr, len as u64)
            || self.overlaps_hpet(paddr, len as u64)
        {
            return None;
        }
        #[cfg(feature = "smir-jit")]
        if matches!(access, AccessType::Write)
            && self.has_own_code(self.ram_host_base + paddr as usize)
        {
            return None;
        }
        Some(paddr)
    }

    /// Translate the `len` bytes at `address`, at most one page. Returns `None`
    /// if a page is not plain RAM, faults or, for a write, holds code of this
    /// CPU, or if somebody observes each access. The caller has checked that the
    /// addresses are canonical and that the bytes do not wrap.
    pub(crate) fn area_window(
        &mut self,
        address: u64,
        len: usize,
        access: AccessType,
        sregs: &SystemRegisters,
    ) -> Option<AreaWindow> {
        let last = address.wrapping_add(len as u64).wrapping_sub(1);
        let is_observed = self.observes_accesses()
            || matches!(access, AccessType::Write)
                && (rax_memory::reservations::write_watches_active()
                    || self.is_code_page(address)
                    || self.is_code_page(last));
        if is_observed
            || self.protection.is_implicit()
            || (self.flat.is_none() && self.user_tables.is_some())
            || len == 0
            || len > PAGE_SIZE
            || !self.can_access_as_plain_ram(address, len, sregs)
        {
            return None;
        }
        let split = PAGE_SIZE - (address as usize & (PAGE_SIZE - 1));
        let mut page = |address: u64, len: usize| {
            let physical = self.translate_plain_ram(address, len, access, sregs)?;
            Some(self.ram_ptr::<1>(physical)? as *mut u8)
        };
        let first = page(address, len.min(split))?;
        let second = if len > split {
            page(address + split as u64, len - split)?
        } else {
            std::ptr::null_mut()
        };
        Some(AreaWindow {
            pages: [first, second],
            split,
            len,
        })
    }

    /// Report the stores to `window` to the other CPUs.
    pub(crate) fn report_area_store(&mut self, window: &AreaWindow) {
        for (host, len) in window.parts(0, window.len) {
            if len != 0 {
                self.memory_domain.notify_host_write(host as usize, len);
                self.notify_code_write(host as usize, len);
            }
        }
    }
}
