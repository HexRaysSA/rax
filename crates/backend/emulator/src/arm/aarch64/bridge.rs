//! Access of a [`GuestBridge`] through the translation of a user-mode embedder,
//! and the RAM pages which native code reads and writes itself.

use super::*;

/// The core's memory error for a user-mode translation fault. `size` is the
/// number of bytes of the access from the first inaccessible byte onward.
fn user_fault(fault: GuestMemoryFault, size: usize) -> MemoryError {
    let access = match fault.access {
        MemoryAccessKind::Read => AccessType::Read,
        MemoryAccessKind::Write => AccessType::Write,
        MemoryAccessKind::Fetch => AccessType::InstructionFetch,
    };
    match fault.kind {
        MemoryFaultKind::Unmapped => MemoryError::Unmapped {
            addr: fault.address,
            size,
            access,
        },
        MemoryFaultKind::Permission => MemoryError::Permission {
            addr: fault.address,
            access,
            reason: String::new(),
        },
        MemoryFaultKind::Other => MemoryError::BusError {
            addr: fault.address,
        },
    }
}

/// Translates `[addr, addr + len)` one 4 KiB page at a time and calls `f`
/// with each chunk's guest-memory address and its byte range within the
/// access. Stops at the first translation fault or `f` error.
pub(super) fn for_each_user_page(
    translation: &dyn FlatTranslation,
    addr: u64,
    len: usize,
    access: MemoryAccessKind,
    mut f: impl FnMut(u64, std::ops::Range<usize>) -> MemResult<()>,
) -> MemResult<()> {
    let mut done = 0usize;
    while done < len {
        let linear = addr.wrapping_add(done as u64);
        let chunk = ((0x1000 - (linear & 0xFFF)) as usize).min(len - done);
        let target = translation
            .translate(linear, access)
            .map_err(|fault| user_fault(fault, len - done))?;
        f(target, done..done + chunk)?;
        done += chunk;
    }
    Ok(())
}

impl GuestBridge {
    /// A user-mode load or fetch through the installed translation.
    pub(super) fn user_read(
        &self,
        translation: &dyn FlatTranslation,
        addr: u64,
        buf: &mut [u8],
        access: MemoryAccessKind,
    ) -> MemResult<()> {
        let len = buf.len();
        let arm_access = match access {
            MemoryAccessKind::Fetch => AccessType::InstructionFetch,
            _ => AccessType::Read,
        };
        for_each_user_page(translation, addr, len, access, |target, range| {
            self.mem
                .read_slice(&mut buf[range], GuestAddress(target))
                .map_err(|error| MemoryError::Unmapped {
                    addr: Self::failed_address(target, error),
                    size: len,
                    access: arm_access,
                })
        })
    }

    /// A user-mode store through the installed translation. Every page is
    /// translated and checked before any byte is written, so a store that
    /// faults on a later page publishes nothing.
    pub(super) fn user_write(
        &self,
        translation: &dyn FlatTranslation,
        addr: u64,
        data: &[u8],
    ) -> MemResult<()> {
        let len = data.len();
        for_each_user_page(
            translation,
            addr,
            len,
            MemoryAccessKind::Write,
            |target, range| {
                if self
                    .mem
                    .check_range(GuestAddress(target), range.end - range.start)
                {
                    Ok(())
                } else {
                    Err(MemoryError::Unmapped {
                        addr: target,
                        size: len - range.start,
                        access: AccessType::Write,
                    })
                }
            },
        )?;
        for_each_user_page(
            translation,
            addr,
            len,
            MemoryAccessKind::Write,
            |target, range| {
                rax_memory::reservations::write(&self.mem, target, &data[range]).map_err(|error| {
                    MemoryError::Unmapped {
                        addr: Self::failed_address(target, error),
                        size: len,
                        access: AccessType::Write,
                    }
                })
            },
        )
    }

    /// The host address of `width` bytes at `address`, if one host instruction
    /// can access them and all of `kinds` are permitted. Native code of other
    /// vCPUs accesses them in the same way, so only such accesses are atomic for
    /// it.
    pub(super) fn atomic_host_ptr(
        &self,
        address: u64,
        width: usize,
        kinds: &[MemoryAccessKind],
    ) -> Option<*mut u8> {
        if self.devices_enabled_for_range(address, width) {
            return None;
        }
        let mut physical = address;
        if let Some(translation) = self.translation.as_deref() {
            if (address & 0xFFF) as usize + width > 0x1000 {
                return None;
            }
            for &kind in kinds {
                physical = translation.translate(address, kind).ok()?;
            }
        }
        rax_memory::atomic_ram::contiguous_host_ptr(&self.mem, physical, width)
    }

    /// The host address of the page at `page` for native accesses of the kind
    /// `access`, or `None` if each of them has to come to the bridge. That is
    /// so for pages whose accesses are recorded, for devices, for pages which
    /// the embedder refuses, and for stores to pages with instructions or a
    /// reservation.
    pub(super) fn host_page(&self, page: u64, access: MemoryAccessKind) -> Option<*mut u8> {
        if page & 0xFFF != 0 || self.recorder.observes_page(page, access) {
            return None;
        }
        let is_write = access == MemoryAccessKind::Write;
        if is_write && rax_memory::reservations::write_watches_active() {
            return None;
        }
        if self.devices_enabled && self.has_device_in_page(page) {
            return None;
        }
        let physical = match self.translation.as_deref() {
            Some(translation) => translation.translate(page, access).ok()?,
            None => page,
        };
        let region = self.mem.find_region(GuestAddress(physical))?;
        let offset = physical.checked_sub(region.start_addr().0)?;
        if physical & 0xFFF != 0 || offset.checked_add(4096)? > region.len() {
            return None;
        }
        let host_ptr = self.mem.get_host_address(GuestAddress(physical)).ok()?;
        if is_write {
            let host_addr = host_ptr as usize;
            if self.exclusive.domain().has_page_reservation(host_addr)
                || self.code_pages.is_code_page(host_addr)
            {
                return None;
            }
        }
        Some(host_ptr)
    }

    fn has_device_in_page(&self, page: u64) -> bool {
        let end = page.saturating_add(4096);
        let overlaps =
            |base: u64, size: u64| size != 0 && base < end && page < base.saturating_add(size);
        overlaps(UART_BASE, UART_SIZE)
            || overlaps(AARCH64_GICD_BASE, GICD_SIZE)
            || aarch64_redist_regions(self.gic_cpus, self.gic_high_base)
                .into_iter()
                .any(|(base, size)| overlaps(base, size))
    }
}
