//! Real-firmware PC physical memory routing (High BIOS ROM, i440FX PAM shadow
//! windows, legacy VGA aperture, A20 gate, and invalidation epoch sync).

use std::sync::Arc;

use rax_core::error::{MemoryAccessKind, Result};
use rax_devices_core::pc_firmware::{
    PAM_READ_ENABLE, PAM_WRITE_ENABLE, PcFirmwareMap, VGA_APERTURE_BASE,
};

use super::{LAPIC_BASE, Mmu, fault};

impl Mmu {
    /// Attach shared PC firmware physical address map state to this vCPU's MMU.
    pub fn attach_pc_firmware(&mut self, firmware: Arc<PcFirmwareMap>) {
        self.seen_firmware_epoch = firmware.map_epoch();
        self.pc_firmware = Some(firmware);
        self.refresh_ram_fast_limit();
        self.flush_tlb();
        #[cfg(all(
            feature = "smir-jit",
            any(target_arch = "x86_64", target_arch = "aarch64")
        ))]
        self.serialize_native_code();
    }

    #[inline(always)]
    pub(crate) fn pc_firmware(&self) -> Option<&Arc<PcFirmwareMap>> {
        self.pc_firmware.as_ref()
    }

    /// Check whether PAM or A20 state changed since this MMU last synchronized.
    /// When changed, flushes TLB, FastTlb, FetchPage, and bumps native source
    /// check generations, returning `true` so the vCPU clears decode/JIT caches.
    #[inline(always)]
    pub(crate) fn sync_firmware_epoch(&mut self) -> bool {
        let Some(ref fw) = self.pc_firmware else {
            return false;
        };
        let current = fw.map_epoch();
        if current == self.seen_firmware_epoch {
            return false;
        }
        self.sync_firmware_epoch_slow(current)
    }

    #[cold]
    #[inline(never)]
    fn sync_firmware_epoch_slow(&mut self, current: u64) -> bool {
        self.seen_firmware_epoch = current;
        self.flush_tlb();
        #[cfg(all(
            feature = "smir-jit",
            any(target_arch = "x86_64", target_arch = "aarch64")
        ))]
        self.serialize_native_code();
        true
    }

    /// True when `[paddr, paddr + len)` cannot use the direct contiguous-RAM
    /// pointer shortcut because PC firmware routing applies (A20 disabled,
    /// legacy VGA `0xA0000..0xBFFFF`, PAM `0xC0000..0xFFFFF`, the 32-bit hole
    /// `[low_end, 4 GiB)` / High ROM, or past reported `high_end`).
    #[inline(always)]
    pub(super) fn pc_firmware_blocks_fast_ram(&self, paddr: u64, len: u64) -> bool {
        let Some(ref fw) = self.pc_firmware else {
            return false;
        };
        if !fw.a20_enabled() {
            return true;
        }
        let end = match paddr.checked_add(len) {
            Some(end) => end,
            None => return true,
        };
        if paddr < rax_devices_core::pc_firmware::PAM_END && end > VGA_APERTURE_BASE {
            return true;
        }
        let layout = fw.layout();
        if paddr < rax_memory::pc::HIGH_START && end > layout.low_end {
            return true;
        }
        end > layout.high_end
    }

    /// Resolve a direct host RAM pointer for hardware atomics (`LOCK` RMW / CAS)
    /// under PC firmware routing when `[paddr, paddr + size)` maps cleanly to
    /// readable+writable backing RAM (including A20-masked addresses and
    /// PAM-shadowed RW windows such as `0xF0000..0xFFFFF` used by SeaBIOS `SMPLock`).
    pub(super) fn pc_firmware_atomic_ram_ptr(&self, paddr: u64, size: u8) -> Option<usize> {
        let fw = self.pc_firmware.as_ref()?;
        let len = u64::from(size);
        let eff = fw.mask_a20(paddr);
        // Reject if A20 wrap crosses a 1 MiB boundary mid-access.
        if !fw.a20_enabled() && ((paddr ^ paddr.wrapping_add(len - 1)) & (1 << 20)) != 0 {
            return None;
        }
        let end = eff.checked_add(len)?;
        // Never allow VGA aperture or PCI/IOAPIC/HPET/LAPIC/ROM hole.
        if eff < rax_devices_core::pc_firmware::VGA_APERTURE_END && end > VGA_APERTURE_BASE {
            return None;
        }
        let layout = fw.layout();
        if eff < rax_memory::pc::HIGH_START && end > layout.low_end {
            return None;
        }
        if end > layout.high_end {
            return None;
        }
        // If inside PAM (0xC0000..0x100000), both read and write must target RAM.
        if eff < rax_devices_core::pc_firmware::PAM_END
            && end > rax_devices_core::pc_firmware::PAM_BASE
        {
            for addr in eff..end {
                if PcFirmwareMap::is_pam_region(addr)
                    && (fw.pam_mode(addr) & (PAM_READ_ENABLE | PAM_WRITE_ENABLE))
                        != (PAM_READ_ENABLE | PAM_WRITE_ENABLE)
                {
                    return None;
                }
            }
        }
        if self.ram_len != 0 && end <= self.ram_len && self.admit_ram_range(eff, usize::from(size))
        {
            Some(self.ram_host_base + eff as usize)
        } else {
            None
        }
    }

    /// True when `page` has side-effecting PC firmware MMIO (legacy VGA).
    /// High BIOS ROM and PAM regions intentionally return `false` so JIT code
    /// lifting and `holds_code` validation work without recompile thrashing.
    #[inline(always)]
    pub(super) fn pc_firmware_page_has_device(&self, page: u64) -> bool {
        self.pc_firmware.is_some() && PcFirmwareMap::is_vga_aperture(page)
    }

    /// The page of RAM that loads and stores at the physical `page` reach, or
    /// `None` if the firmware map has something else there.
    pub(super) fn backing_page(&self, page: u64) -> Option<u64> {
        let Some(fw) = &self.pc_firmware else {
            return Some(page);
        };
        let page = fw.mask_a20(page);
        let is_ram = !PcFirmwareMap::is_vga_aperture(page)
            && !fw.is_outside_ram(page)
            && fw.pam_mode(page) == PAM_READ_ENABLE | PAM_WRITE_ENABLE;
        is_ram.then_some(page)
    }

    fn read_backing_ram(&self, paddr: u64, buf: &mut [u8]) -> Result<()> {
        let in_cached = self.ram_len != 0
            && paddr
                .checked_add(buf.len() as u64)
                .is_some_and(|end| end <= self.ram_len)
            && self.admit_ram_range(paddr, buf.len());
        if in_cached {
            // SAFETY: `in_cached` verified `[paddr, paddr + buf.len())` lies
            // within the live contiguous `GuestMemoryMmap` mapping at `ram_host_base`.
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

    fn write_backing_ram(&mut self, paddr: u64, buf: &[u8]) -> Result<()> {
        self.order_before_store();
        if rax_memory::reservations::write_watches_active() {
            return self.write_observed_ram(paddr, buf);
        }
        let in_cached = self.ram_len != 0
            && paddr
                .checked_add(buf.len() as u64)
                .is_some_and(|end| end <= self.ram_len)
            && self.admit_ram_range(paddr, buf.len());
        if in_cached {
            let host = self.ram_host_base + paddr as usize;
            // SAFETY: `in_cached` verified `[paddr, paddr + buf.len())` lies
            // within the live contiguous `GuestMemoryMmap` mapping at `ram_host_base`.
            unsafe {
                rax_memory::atomic_ram::write_bytes_relaxed_ptr(host as *mut u8, buf);
            }
            self.memory_domain.notify_host_write(host, buf.len());
            self.notify_code_write(host, buf.len());
            return Ok(());
        }
        rax_memory::atomic_ram::write_bytes_relaxed(&self.memory, paddr, buf).map_err(
            |source| fault::guest_access_fault(MemoryAccessKind::Write, paddr, buf.len(), source),
        )?;
        self.code_pages
            .notify_write_memory(&self.memory, paddr, buf.len(), self.kick.as_ref());
        Ok(())
    }

    fn chunk_len(fw: &PcFirmwareMap, addr: u64, remaining: usize) -> usize {
        let mut next = fw.next_boundary(addr);
        if !fw.a20_enabled() {
            // When A20 is disabled, bit 20 aliases at every 1 MiB boundary.
            let next_mib = ((addr >> 20) + 1) << 20;
            next = next.min(next_mib);
        }
        let span = next.saturating_sub(addr);
        (remaining as u64).min(span.max(1)) as usize
    }

    pub(super) fn read_phys_pc_firmware(
        &self,
        fw: &PcFirmwareMap,
        paddr: u64,
        buf: &mut [u8],
    ) -> Result<()> {
        let mut offset = 0usize;
        while offset < buf.len() {
            let raw_addr = paddr.wrapping_add(offset as u64);
            let addr = fw.mask_a20(raw_addr);
            let len = Self::chunk_len(fw, addr, buf.len() - offset);
            let chunk = &mut buf[offset..offset + len];

            if PcFirmwareMap::is_vga_aperture(addr) {
                fw.read_vga(addr, chunk);
            } else if PcFirmwareMap::is_pam_region(addr) {
                if (fw.pam_mode(addr) & PAM_READ_ENABLE) != 0 {
                    self.read_backing_ram(addr, chunk)?;
                } else {
                    fw.read_rom_low(addr, chunk);
                }
            } else if self.read_shared_ioapic(addr, chunk)? {
                // Handled by VM-owned I/O APIC.
            } else if self.read_shared_hpet(addr, chunk)? {
                // Handled by VM-owned HPET.
            } else if self.read_shared_lapic(addr, chunk)? {
                // Handled by VM-owned Local APIC.
            } else if Self::is_lapic_addr(addr) {
                self.read_inline_lapic(addr, chunk);
            } else if fw.is_high_bios(addr) {
                fw.read_rom_high(addr, chunk);
            } else if self.overlaps_pci_aperture(addr, len as u64) {
                let handled = self
                    .pci
                    .as_ref()
                    .and_then(|pci| {
                        rax_devices_core::pci::PciStub::mmio_read_via(pci, addr, chunk).ok()
                    })
                    .unwrap_or(false);
                if !handled {
                    chunk.fill(0xFF);
                }
            } else if fw.is_outside_ram(addr) {
                chunk.fill(0xFF);
            } else {
                self.read_backing_ram(addr, chunk)?;
            }

            offset += len;
        }
        Ok(())
    }

    pub(super) fn write_phys_pc_firmware(
        &mut self,
        fw: &PcFirmwareMap,
        paddr: u64,
        buf: &[u8],
    ) -> Result<()> {
        let mut offset = 0usize;
        while offset < buf.len() {
            let raw_addr = paddr.wrapping_add(offset as u64);
            let addr = fw.mask_a20(raw_addr);
            let len = Self::chunk_len(fw, addr, buf.len() - offset);
            let chunk = &buf[offset..offset + len];

            if PcFirmwareMap::is_vga_aperture(addr) {
                fw.write_vga(addr, chunk);
            } else if PcFirmwareMap::is_pam_region(addr) {
                if (fw.pam_mode(addr) & PAM_WRITE_ENABLE) != 0 {
                    self.write_backing_ram(addr, chunk)?;
                }
            } else if self.write_shared_ioapic(addr, chunk)? {
                // Handled by VM-owned I/O APIC.
            } else if self.write_shared_hpet(addr, chunk)? {
                // Handled by VM-owned HPET.
            } else if self.write_shared_lapic(addr, chunk)? {
                // Handled by VM-owned Local APIC.
            } else if Self::is_lapic_addr(addr) {
                self.write_inline_lapic(addr, chunk);
            } else if fw.is_high_bios(addr) {
                // High BIOS ROM is read-only; writes are ignored.
            } else if self.overlaps_pci_aperture(addr, len as u64) {
                if let Some(ref pci) = self.pci {
                    let _ = rax_devices_core::pci::PciStub::mmio_write_via(pci, addr, chunk);
                }
            } else if fw.is_outside_ram(addr) {
                // Open-bus 32-bit hole or past reported high RAM: writes are ignored.
            } else {
                self.write_backing_ram(addr, chunk)?;
            }

            offset += len;
        }
        Ok(())
    }

    fn read_inline_lapic(&self, paddr: u64, buf: &mut [u8]) {
        let offset = paddr - LAPIC_BASE;
        let aligned_offset = offset & !0x3;
        let lapic = self
            .lapic
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let value = lapic.read(aligned_offset);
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
                buf.copy_from_slice(&value.to_le_bytes());
            }
            8 => {
                buf[..4].copy_from_slice(&value.to_le_bytes());
                let value2 = lapic.read(aligned_offset + 0x10);
                buf[4..].copy_from_slice(&value2.to_le_bytes());
            }
            _ => buf.fill(0),
        }
    }

    fn write_inline_lapic(&self, paddr: u64, buf: &[u8]) {
        let offset = paddr - LAPIC_BASE;
        let aligned_offset = offset & !0x3;
        let mut lapic = self
            .lapic
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        match buf.len() {
            1 => lapic.write(aligned_offset, u32::from(buf[0])),
            2 => lapic.write(
                aligned_offset,
                u32::from(u16::from_le_bytes([buf[0], buf[1]])),
            ),
            4 => lapic.write(
                aligned_offset,
                u32::from_le_bytes([buf[0], buf[1], buf[2], buf[3]]),
            ),
            8 => {
                let lo = u32::from_le_bytes([buf[0], buf[1], buf[2], buf[3]]);
                let hi = u32::from_le_bytes([buf[4], buf[5], buf[6], buf[7]]);
                lapic.write(aligned_offset, lo);
                lapic.write(aligned_offset + 0x10, hi);
            }
            _ => {}
        }
    }
}

#[cfg(all(test, target_pointer_width = "64"))]
mod tests {
    use super::*;
    use rax_devices_core::bus::MmioDevice;
    use rax_state::snapshot::SystemRegisters;
    use std::sync::Mutex;
    use vm_memory::{Bytes, GuestAddress, GuestMemoryMmap};

    struct DummyVga([u8; 0x2_0000]);

    impl MmioDevice for DummyVga {
        fn read(&mut self, addr: u64, data: &mut [u8]) {
            let off = (addr - VGA_APERTURE_BASE) as usize;
            data.copy_from_slice(&self.0[off..off + data.len()]);
        }

        fn write(&mut self, addr: u64, data: &[u8]) {
            let off = (addr - VGA_APERTURE_BASE) as usize;
            self.0[off..off + data.len()].copy_from_slice(data);
        }
    }

    fn firmware_mmu() -> (Mmu, Arc<PcFirmwareMap>) {
        // 16 MiB reported RAM + 4 GiB backing padding (mirrors GuestMemoryWrapper::new).
        let reported = 16 * 1024 * 1024u64;
        let layout = rax_memory::pc::Layout::new(reported).unwrap();
        let backing_len = (0x1_0000_0000u64 + 0x10_0000) as usize;
        let memory =
            Arc::new(GuestMemoryMmap::from_ranges(&[(GuestAddress(0), backing_len)]).unwrap());
        let mut rom = vec![0x90u8; 256 * 1024];
        rom[0] = 0x11;
        rom[0x2_0000] = 0x22; // 0xE0000
        rom[0x3_0000] = 0x33; // 0xF0000
        rom[0x3_FFF0] = 0xEA; // reset vector 0xFFFF_FFF0 / 0xF_FFF0
        let vga = Arc::new(Mutex::new(DummyVga([0x5Au8; 0x2_0000])));
        let fw = Arc::new(PcFirmwareMap::new(Arc::new(rom), layout, Some(vga)));
        let mut mmu = Mmu::new(memory);
        mmu.attach_pc_firmware(fw.clone());
        (mmu, fw)
    }

    #[test]
    fn high_bios_rom_is_readable_and_write_protected_over_backing_padding() {
        let (mut mmu, _) = firmware_mmu();
        let sregs = SystemRegisters::default();
        assert_eq!(mmu.read_u8(0xFFFC_0000, &sregs).unwrap(), 0x11);
        assert_eq!(mmu.read_u8(0xFFFF_FFF0, &sregs).unwrap(), 0xEA);
        // Writes to High ROM are ignored and do not mutate ROM or backing RAM.
        mmu.write_u8(0xFFFF_FFF0, 0x00, &sregs).unwrap();
        assert_eq!(mmu.read_u8(0xFFFF_FFF0, &sregs).unwrap(), 0xEA);
        // Unclaimed 32-bit hole returns 0xFF instead of zeroed padding RAM.
        assert_eq!(mmu.read_u32(0x8000_0000, &sregs).unwrap(), 0xFFFF_FFFF);
        mmu.write_u32(0x8000_0000, 0x1234_5678, &sregs).unwrap();
        assert_eq!(mmu.read_u32(0x8000_0000, &sregs).unwrap(), 0xFFFF_FFFF);
        // Plain RAM above 1 MiB and below low_end stays writable.
        mmu.write_u32(0x0020_0000, 0xCAFE_BABE, &sregs).unwrap();
        assert_eq!(mmu.read_u32(0x0020_0000, &sregs).unwrap(), 0xCAFE_BABE);
    }

    #[test]
    fn pam_modes_switch_read_and_write_targets_independently() {
        let (mut mmu, fw) = firmware_mmu();
        let sregs = SystemRegisters::default();

        // Reset (0b00): F-seg reads ROM, writes are dropped.
        assert_eq!(mmu.read_u8(0x000F_0000, &sregs).unwrap(), 0x33);
        mmu.write_u8(0x000F_0000, 0x77, &sregs).unwrap();
        assert_eq!(mmu.read_u8(0x000F_0000, &sregs).unwrap(), 0x33);
        assert_eq!(
            mmu.memory
                .read_obj::<u8>(GuestAddress(0x000F_0000))
                .unwrap(),
            0
        );

        // Mode 0b10 (WE only — SeaBIOS shadow copy): reads still come from ROM, writes go to RAM!
        assert!(fw.update_pam_from_i440fx(&[0x20, 0, 0, 0, 0, 0, 0]));
        assert!(mmu.sync_firmware_epoch());
        assert_eq!(mmu.read_u8(0x000F_0000, &sregs).unwrap(), 0x33);
        mmu.write_u8(0x000F_0000, 0x77, &sregs).unwrap();
        assert_eq!(mmu.read_u8(0x000F_0000, &sregs).unwrap(), 0x33);
        assert_eq!(
            mmu.memory
                .read_obj::<u8>(GuestAddress(0x000F_0000))
                .unwrap(),
            0x77
        );

        // Mode 0b01 (RE only — locked shadowed BIOS): reads see RAM, writes are ignored!
        assert!(fw.update_pam_from_i440fx(&[0x10, 0, 0, 0, 0, 0, 0]));
        assert!(mmu.sync_firmware_epoch());
        assert_eq!(mmu.read_u8(0x000F_0000, &sregs).unwrap(), 0x77);
        mmu.write_u8(0x000F_0000, 0x99, &sregs).unwrap();
        assert_eq!(mmu.read_u8(0x000F_0000, &sregs).unwrap(), 0x77);

        // Mode 0b11 (RE | WE): reads and writes both hit shadow RAM.
        assert!(fw.update_pam_from_i440fx(&[0x30, 0, 0, 0, 0, 0, 0]));
        assert!(mmu.sync_firmware_epoch());
        mmu.write_u8(0x000F_0000, 0x99, &sregs).unwrap();
        assert_eq!(mmu.read_u8(0x000F_0000, &sregs).unwrap(), 0x99);
    }

    #[test]
    fn vga_aperture_and_a20_masking_route_correctly() {
        let (mut mmu, fw) = firmware_mmu();
        let sregs = SystemRegisters::default();

        // Legacy VGA window at 0xA0000..0xBFFFF routes to DummyVga, not RAM.
        assert_eq!(mmu.read_u8(0x000B_8000, &sregs).unwrap(), 0x5A);
        mmu.write_u16(0x000B_8000, 0x0741, &sregs).unwrap();
        assert_eq!(mmu.read_u16(0x000B_8000, &sregs).unwrap(), 0x0741);
        assert_eq!(
            mmu.memory
                .read_obj::<u16>(GuestAddress(0x000B_8000))
                .unwrap(),
            0
        );
        assert!(mmu.page_has_device(0x000B_8000));
        // ROM/PAM pages must NOT report page_has_device so JIT holds_code stays valid.
        assert!(!mmu.page_has_device(0x000F_0000));
        assert!(!mmu.page_has_device(0xFFFF_F000));

        // A20 disabled aliases 0x100000 onto 0x0.
        mmu.write_u32(0x0000_0040, 0x1122_3344, &sregs).unwrap();
        mmu.write_u32(0x0010_0040, 0xAABB_CCDD, &sregs).unwrap();
        assert_eq!(mmu.read_u32(0x0010_0040, &sregs).unwrap(), 0xAABB_CCDD);
        fw.set_a20(false);
        assert!(mmu.sync_firmware_epoch());
        assert_eq!(mmu.read_u32(0x0010_0040, &sregs).unwrap(), 0x1122_3344);
        fw.set_a20(true);
        assert!(mmu.sync_firmware_epoch());
        assert_eq!(mmu.read_u32(0x0010_0040, &sregs).unwrap(), 0xAABB_CCDD);
    }
}
