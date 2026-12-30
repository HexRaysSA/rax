//! Host addresses of an area in plain RAM that one instruction accesses in many
//! parts, such as the save area of XSAVE. The checks of the pages take place
//! once for all parts.

use super::{AccessType, Mmu};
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
    #[cfg(all(feature = "smir-jit", target_arch = "x86_64"))]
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
}

impl Mmu {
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
            || !self.range_is_plain_ram(address, len, access, sregs)
        {
            return None;
        }
        let split = PAGE_SIZE - (address as usize & (PAGE_SIZE - 1));
        let mut page = |address: u64| {
            let physical = self.translate(address, access, sregs).ok()?;
            Some(self.ram_ptr::<1>(physical)? as *mut u8)
        };
        let first = page(address)?;
        let second = if len > split {
            page(address + split as u64)?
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
