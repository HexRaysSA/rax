//! Cached physical RAM access and native range admission.
use std::sync::atomic::{Ordering, fence};

use super::*;

#[cfg(feature = "smir-jit")]
#[derive(Default)]
pub(super) struct FetchPage {
    virtual_base: u64,
    physical_base: u64,
    exec_key: (u64, u64, u64),
}

#[cfg(feature = "smir-jit")]
impl FetchPage {
    /// Drop the translation of the page at `page`.
    pub(super) fn forget(&mut self, page: u64) {
        if self.virtual_base == page {
            *self = Self::default();
        }
    }
}

impl Mmu {
    #[cfg(feature = "smir-jit")]
    #[inline]
    pub(crate) fn plain_instruction_window(
        &mut self,
        rip: u64,
        sregs: &SystemRegisters,
    ) -> Option<[u8; crate::cpu::MAX_INSN_LEN]> {
        use crate::cpu::MAX_INSN_LEN;
        const LEN: u64 = MAX_INSN_LEN as u64;
        let offset = rip & 0xfff;
        if offset > 4096 - LEN {
            return None;
        }
        if self.flat.is_some() || self.observes_fetches(rip) {
            return None;
        }
        let key = self.jit_exec_validation_key(sregs)?;
        let page = rip & !0xfff;
        let paddr = if self.fetch_page.virtual_base == page && self.fetch_page.exec_key == key {
            self.fetch_page.physical_base | offset
        } else {
            let paddr = self.translate(rip, AccessType::Execute, sregs).ok()?;
            // translate() may have advanced the generation on a CR3 change.
            self.fetch_page = FetchPage {
                virtual_base: page,
                physical_base: paddr & !0xfff,
                exec_key: (self.tlb_generation, key.1, key.2),
            };
            paddr
        };
        // Recheck the live contiguous low-RAM limit and backing policy on every
        // hit. Device or fragmented ranges stay on the ordinary fetch path.
        if paddr > self.ram_fast_len.checked_sub(LEN)?
            || self.pc_firmware_blocks_fast_ram(paddr, LEN)
            || !self.admit_ram_range(paddr, MAX_INSN_LEN)
        {
            return None;
        }
        let mut out = [0u8; MAX_INSN_LEN];
        unsafe {
            rax_memory::atomic_ram::read_bytes_relaxed_ptr(
                (self.ram_host_base + paddr as usize) as *const u8,
                &mut out,
            );
        }
        Some(out)
    }

    #[inline(always)]
    pub(super) fn admit_ram_range(&self, _address: u64, _bytes: usize) -> bool {
        #[cfg(windows)]
        {
            // External Windows regions can reserve address space without
            // commitment. Admit the complete span before any cached dereference.
            self.memory
                .get_slice(GuestAddress(_address), _bytes)
                .is_ok()
        }
        #[cfg(not(windows))]
        {
            true
        }
    }
    /// True when `[paddr, paddr+len)` lies entirely within the cached RAM region.
    #[inline(always)]
    pub(super) fn in_ram(&self, paddr: u64, len: usize) -> bool {
        self.ram_len != 0
            && !self.pc_firmware_blocks_fast_ram(paddr, len as u64)
            && paddr
                .checked_add(len as u64)
                .map_or(false, |end| end <= self.ram_len)
            && self.admit_ram_range(paddr, len)
    }

    /// Host pointer for `[paddr, paddr+LEN)` when it lies wholly within RAM and
    /// outside the LAPIC MMIO window, else `None`.
    ///
    /// Common case is a single comparison: `paddr <= ram_fast_len - LEN`, where
    /// `ram_fast_len` bounds the MMIO-free RAM window, so a pass guarantees the
    /// access is plain RAM. `LEN` is a const so the typed accessors inline to a
    /// bounds-test + pointer read/write. The cold branch handles guests whose
    /// RAM extends past the LAPIC window (access at/above `ram_fast_len`).
    #[inline(always)]
    pub(super) fn ram_ptr<const LEN: u64>(&self, paddr: u64) -> Option<usize> {
        if self.pc_firmware.is_some() && self.pc_firmware_blocks_fast_ram(paddr, LEN) {
            return None;
        }
        // `checked_sub` yields None when ram_fast_len < LEN (zero/tiny RAM), so an
        // empty or sub-width RAM window can never spuriously pass the bound and
        // hand out a near-null host pointer — the unsafe accessors below rely on
        // this rather than on a non-local invariant (e.g. translate() failing
        // first). For real RAM this is a single compare on the hot path.
        let pointer = match self.ram_fast_len.checked_sub(LEN) {
            Some(bound) if paddr <= bound => Some(self.ram_host_base + paddr as usize),
            _ => self.ram_ptr_high::<LEN>(paddr),
        }?;
        self.admit_ram_range(paddr, LEN as usize).then_some(pointer)
    }

    #[inline(always)]
    pub(super) fn ram_write_ptr<const LEN: u64>(&self, paddr: u64) -> Option<usize> {
        if rax_memory::reservations::write_watches_active() {
            None
        } else {
            self.ram_ptr::<LEN>(paddr)
        }
    }

    /// Cold fallback of `ram_ptr` for accesses at or above the fast window:
    /// either above the LAPIC hole (still RAM) or genuinely out of RAM/in MMIO.
    #[cold]
    #[inline(never)]
    fn ram_ptr_high<const LEN: u64>(&self, paddr: u64) -> Option<usize> {
        // Aperture and fixed PC MMIO addresses are not RAM: returning None
        // routes the typed accessor through read_phys/write_phys.
        if self.overlaps_pci_aperture(paddr, LEN)
            || self.overlaps_ioapic(paddr, LEN)
            || self.overlaps_hpet(paddr, LEN)
            || self.pc_firmware_blocks_fast_ram(paddr, LEN)
        {
            return None;
        }
        match self.ram_len.checked_sub(LEN) {
            Some(bound)
                if paddr <= bound
                    && !(paddr < LAPIC_BASE + LAPIC_SIZE
                        && paddr.wrapping_add(LEN) > LAPIC_BASE) =>
            {
                Some(self.ram_host_base + paddr as usize)
            }
            _ => None,
        }
    }

    /// True when a device answers at the page of `paddr`. Each element of a
    /// string instruction has to reach a device as an access of its own.
    #[inline]
    pub(crate) fn page_has_device(&self, paddr: u64) -> bool {
        const PAGE_SIZE: u64 = 0x1000;
        let page = paddr & !(PAGE_SIZE - 1);
        Self::is_lapic_addr(page)
            || self.in_pci_aperture(page)
            || self.overlaps_ioapic(page, PAGE_SIZE)
            || self.overlaps_hpet(page, PAGE_SIZE)
            || self.pc_firmware_page_has_device(page)
    }

    /// Keep later accesses behind a load that has completed.
    #[inline(always)]
    pub(super) fn order_after_load(&self) {
        if cfg!(target_arch = "aarch64") && self.host_ordering.is_software() {
            fence(Ordering::Acquire);
        }
    }

    /// Keep a store that follows behind all earlier accesses.
    #[inline(always)]
    pub(super) fn order_before_store(&self) {
        if cfg!(target_arch = "aarch64") && self.host_ordering.is_software() {
            fence(Ordering::Release);
        }
    }

    /// Read bytes from guest memory (physical address).
    #[inline(always)]
    pub fn read_phys(&self, paddr: u64, buf: &mut [u8]) -> Result<()> {
        if let Some(ref fw) = self.pc_firmware {
            return self.read_phys_pc_firmware(fw, paddr, buf);
        }
        if self.read_shared_ioapic(paddr, buf)? {
            return Ok(());
        }
        if self.read_shared_hpet(paddr, buf)? {
            return Ok(());
        }
        if self.read_shared_lapic(paddr, buf)? {
            return Ok(());
        }
        // Handle LAPIC MMIO
        if Self::is_lapic_addr(paddr) {
            let offset = paddr - LAPIC_BASE;
            let aligned_offset = offset & !0x3;
            let lapic = self
                .lapic
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            let value = lapic.read(aligned_offset);
            // LAPIC reads are always 32-bit aligned
            match buf.len() {
                1 => {
                    let byte_offset = (offset & 0x3) as usize;
                    buf[0] = ((value >> (byte_offset * 8)) & 0xFF) as u8;
                }
                2 => {
                    let byte_offset = (offset & 0x2) as usize;
                    let word = ((value >> (byte_offset * 8)) & 0xFFFF) as u16;
                    buf[0] = (word & 0xFF) as u8;
                    buf[1] = ((word >> 8) & 0xFF) as u8;
                }
                4 => {
                    buf[0] = (value & 0xFF) as u8;
                    buf[1] = ((value >> 8) & 0xFF) as u8;
                    buf[2] = ((value >> 16) & 0xFF) as u8;
                    buf[3] = ((value >> 24) & 0xFF) as u8;
                }
                8 => {
                    // 64-bit read: read two consecutive 32-bit registers
                    buf[0] = (value & 0xFF) as u8;
                    buf[1] = ((value >> 8) & 0xFF) as u8;
                    buf[2] = ((value >> 16) & 0xFF) as u8;
                    buf[3] = ((value >> 24) & 0xFF) as u8;
                    let value2 = lapic.read(aligned_offset + 0x10);
                    buf[4] = (value2 & 0xFF) as u8;
                    buf[5] = ((value2 >> 8) & 0xFF) as u8;
                    buf[6] = ((value2 >> 16) & 0xFF) as u8;
                    buf[7] = ((value2 >> 24) & 0xFF) as u8;
                }
                _ => buf.fill(0),
            }
            return Ok(());
        }

        // PCI MMIO aperture: route to the device whose BAR covers paddr, else
        // open-bus (0xFF). Releases the PCI bridge lock before entering the
        // target endpoint so parallel vCPUs never serialize across devices.
        if self.in_pci_aperture(paddr) {
            if let Some(ref pci) = self.pci {
                if rax_devices_core::pci::PciStub::mmio_read_via(pci, paddr, buf).unwrap_or(false) {
                    return Ok(());
                }
            }
            buf.fill(0xFF);
            return Ok(());
        }

        // Fast path: data-race-free atomic copy for in-RAM physical addresses.
        if self.in_ram(paddr, buf.len()) {
            unsafe {
                rax_memory::atomic_ram::read_bytes_relaxed_ptr(
                    (self.ram_host_base + paddr as usize) as *const u8,
                    buf,
                );
            }
            self.order_after_load();
            return Ok(());
        }

        rax_memory::atomic_ram::read_bytes_relaxed(&self.memory, paddr, buf).map_err(|source| {
            fault::guest_access_fault(MemoryAccessKind::Read, paddr, buf.len(), source)
        })?;
        self.order_after_load();
        Ok(())
    }

    /// Write bytes to guest memory (physical address).
    #[inline(always)]
    pub fn write_phys(&mut self, paddr: u64, buf: &[u8]) -> Result<()> {
        if let Some(fw) = self.pc_firmware.clone() {
            return self.write_phys_pc_firmware(&fw, paddr, buf);
        }
        if self.write_shared_ioapic(paddr, buf)? {
            return Ok(());
        }
        if self.write_shared_hpet(paddr, buf)? {
            return Ok(());
        }
        if self.write_shared_lapic(paddr, buf)? {
            return Ok(());
        }
        // Handle LAPIC MMIO
        if Self::is_lapic_addr(paddr) {
            let offset = paddr - LAPIC_BASE;
            let aligned_offset = offset & !0x3;
            let value = match buf.len() {
                1 => buf[0] as u32,
                2 => (buf[0] as u32) | ((buf[1] as u32) << 8),
                4 => {
                    (buf[0] as u32)
                        | ((buf[1] as u32) << 8)
                        | ((buf[2] as u32) << 16)
                        | ((buf[3] as u32) << 24)
                }
                8 => {
                    // 64-bit write: write two consecutive 32-bit registers
                    let lo = (buf[0] as u32)
                        | ((buf[1] as u32) << 8)
                        | ((buf[2] as u32) << 16)
                        | ((buf[3] as u32) << 24);
                    let hi = (buf[4] as u32)
                        | ((buf[5] as u32) << 8)
                        | ((buf[6] as u32) << 16)
                        | ((buf[7] as u32) << 24);
                    let mut lapic = self
                        .lapic
                        .lock()
                        .unwrap_or_else(std::sync::PoisonError::into_inner);
                    lapic.write(aligned_offset, lo);
                    lapic.write(aligned_offset + 0x10, hi);
                    return Ok(());
                }
                _ => return Ok(()),
            };
            self.lapic
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .write(aligned_offset, value);
            return Ok(());
        }

        // PCI MMIO aperture: route to the device whose BAR covers paddr, else
        // drop the write (open bus). Releases the PCI bridge lock before
        // entering the target endpoint.
        if self.in_pci_aperture(paddr) {
            if let Some(ref pci) = self.pci {
                let _ = rax_devices_core::pci::PciStub::mmio_write_via(pci, paddr, buf);
            }
            return Ok(());
        }

        self.order_before_store();
        // Fast path: data-race-free atomic copy for in-RAM physical addresses.
        if self.in_ram(paddr, buf.len()) {
            if rax_memory::reservations::write_watches_active() {
                return self.write_observed_ram(paddr, buf);
            }
            let host = self.ram_host_base + paddr as usize;
            unsafe {
                rax_memory::atomic_ram::write_bytes_relaxed_ptr(host as *mut u8, buf);
            }
            self.memory_domain.notify_host_write(host, buf.len());
            self.notify_code_write(host, buf.len());
            return Ok(());
        }

        if rax_memory::reservations::write_watches_active() {
            return self.write_observed_ram(paddr, buf);
        }
        rax_memory::atomic_ram::write_bytes_relaxed(&self.memory, paddr, buf).map_err(
            |source| fault::guest_access_fault(MemoryAccessKind::Write, paddr, buf.len(), source),
        )?;
        self.code_pages
            .notify_write_memory(&self.memory, paddr, buf.len(), self.kick.as_ref());
        Ok(())
    }

    /// Copy `len` bytes from `source` to `destination` in one pass, if they do
    /// not overlap and are RAM. Returns false without an effect otherwise, or if
    /// something needs the loads in front of the stores: the watch of a device,
    /// or another CPU, for which the host has to order them.
    ///
    /// The caller has established that no device answers at the two ranges.
    #[cfg(feature = "smir-jit")]
    pub(crate) fn copy_ram(&mut self, source: u64, destination: u64, len: usize) -> bool {
        if source.abs_diff(destination) < len as u64
            || !self.in_ram(source, len)
            || !self.in_ram(destination, len)
            || self.host_ordering.is_software()
            || rax_memory::reservations::write_watches_active()
        {
            return false;
        }
        let host = self.ram_host_base + destination as usize;
        // SAFETY: Both ranges are in the RAM that `ram_host_base` maps, which
        // `memory` keeps alive, and they do not overlap.
        unsafe {
            rax_memory::atomic_ram::copy_bytes_relaxed_ptr(
                (self.ram_host_base + source as usize) as *const u8,
                host as *mut u8,
                len,
            );
        }
        self.memory_domain.notify_host_write(host, len);
        self.notify_code_write(host, len);
        true
    }

    pub(super) fn write_observed_ram(&self, paddr: u64, buf: &[u8]) -> Result<()> {
        rax_memory::reservations::write(&self.memory, paddr, buf).map_err(|source| {
            fault::guest_access_fault(MemoryAccessKind::Write, paddr, buf.len(), source)
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn test_memory() -> Arc<GuestMemoryMmap<()>> {
        let ranges = [(GuestAddress(0), 65536)];
        Arc::new(GuestMemoryMmap::from_ranges(&ranges).unwrap())
    }

    #[test]
    fn live_write_watch_observes_typed_bulk_and_physical_stores_without_changing_reads() {
        let memory = test_memory();
        let domain = rax_memory::reservations::MemoryDomain::for_memory(&memory);
        let watch = domain.watch_writes(0x5000, 64).unwrap();
        let mut mmu = Mmu::new(memory.clone());
        let registers = SystemRegisters::default();
        let mut untouched = [0xff; 64];
        mmu.read_phys(0x5000, &mut untouched).unwrap();
        assert_eq!(untouched, [0; 64]);
        assert!(watch.snapshot().unwrap().is_none());
        mmu.write_u8(0x5001, 0, &registers).unwrap();
        mmu.write_u16(0x5004, 0, &registers).unwrap();
        mmu.write_u32(0x5008, 0, &registers).unwrap();
        mmu.write_u64(0x5010, 0, &registers).unwrap();
        mmu.write(0x501c, &[0; 4], &registers).unwrap();
        mmu.write_aligned_u64_pair(0x5020, 0, 0, &registers)
            .unwrap();
        mmu.write_phys(0x503c, &[0; 4]).unwrap();
        mmu.write_u8(0x5050, 1, &registers).unwrap();
        let snapshot = watch.snapshot().unwrap().unwrap();
        let mut expected = vec![0; 64];
        for range in [1..2, 4..6, 8..12, 16..24, 28..48, 60..64] {
            expected[range].fill(1);
        }
        assert_eq!(snapshot.written, expected);
        assert_eq!(snapshot.bytes, vec![0; 64]);
        assert_eq!(mmu.read_u8(0x5050, &registers).unwrap(), 1);
    }

    #[test]
    fn cached_ram_accesses_commit_complete_spans_and_remain_visible_to_snapshots() {
        let memory = test_memory();
        let mut mmu = Mmu::new(memory.clone());
        let registers = SystemRegisters::default();
        let mut bytes = [0xff; 8];
        mmu.read_phys(0x4321, &mut bytes).unwrap();
        assert_eq!(bytes, [0; 8]);
        mmu.write_phys(4094, &[1, 2, 3, 4, 5, 6]).unwrap();
        mmu.read_phys(4094, &mut bytes[..6]).unwrap();
        assert_eq!(bytes[..6], [1, 2, 3, 4, 5, 6]);
        mmu.write_u8(0x5001, 0x53, &registers).unwrap();
        mmu.write_u16(0x6002, 0x1234, &registers).unwrap();
        mmu.write_u32(0x7003, 0x12345678, &registers).unwrap();
        mmu.write_u64(0x8fff, 0x123456789abcdef0, &registers)
            .unwrap();
        assert_eq!(mmu.read_u8(0x5001, &registers).unwrap(), 0x53);
        assert_eq!(mmu.read_u16(0x6002, &registers).unwrap(), 0x1234);
        assert_eq!(mmu.read_u32(0x7003, &registers).unwrap(), 0x12345678);
        assert_eq!(
            mmu.read_u64(0x8fff, &registers).unwrap(),
            0x123456789abcdef0
        );
        rax_memory::read_checkpoint_memory(&memory, 0x8fff, &mut bytes).unwrap();
        assert_eq!(bytes, 0x123456789abcdef0u64.to_le_bytes());
    }
}
