//! Shared PC firmware physical address map (High BIOS ROM, i440FX PAM shadow
//! windows, legacy VGA aperture, A20 gate, and invalidation epoch).
//!
//! Lives in `rax-devices-core` so `rax-contracts`, `rax-isa-x86_64`, and
//! `rax-vm` share the exact same lock-free handle with zero additional crate
//! dependency edges.

use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

use crate::bus::MmioDevice;

/// Legacy VGA memory aperture (`0x000A_0000..0x000C_0000`).
pub const VGA_APERTURE_BASE: u64 = 0x000A_0000;
pub const VGA_APERTURE_END: u64 = 0x000C_0000;

/// i440FX Programmable Attribute Map (PAM) range (`0x000C_0000..0x0010_0000`).
pub const PAM_BASE: u64 = 0x000C_0000;
pub const PAM_FSEG_BASE: u64 = 0x000F_0000;
pub const PAM_END: u64 = 0x0010_0000;

/// Exclusive top of the 32-bit physical address space where High BIOS ROM ends.
pub const HIGH_BIOS_END: u64 = 0x1_0000_0000;

/// Minimum and maximum supported firmware ROM sizes (64 KiB ..= 4 MiB).
pub const MIN_BIOS_ROM_BYTES: usize = 64 * 1024;
pub const MAX_BIOS_ROM_BYTES: usize = 4 * 1024 * 1024;

/// PAM 2-bit mode bits per region: bit 0 = Read Enable (RAM), bit 1 = Write Enable (RAM).
pub const PAM_READ_ENABLE: u8 = 0b01;
pub const PAM_WRITE_ENABLE: u8 = 0b10;

/// Number of independent i440FX PAM regions:
/// - Regions `0..12`: twelve 16 KiB slices covering `0x000C_0000..0x000F_0000` (`PAM1..PAM6`).
/// - Region `12`: one 64 KiB slice covering `0x000F_0000..0x0010_0000` (`PAM0` high nibble).
pub const PAM_REGION_COUNT: usize = 13;

/// Shared lock-free firmware address-space state attached to every x86 vCPU MMU.
pub struct PcFirmwareMap {
    bios_rom: Arc<Vec<u8>>,
    pam_state: Arc<AtomicU32>,
    a20_enabled: Arc<AtomicBool>,
    map_epoch: Arc<AtomicU64>,
    vga_aperture: Option<Arc<Mutex<dyn MmioDevice>>>,
    layout: rax_memory::pc::Layout,
}

impl std::fmt::Debug for PcFirmwareMap {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("PcFirmwareMap")
            .field("bios_rom_len", &self.bios_rom.len())
            .field("pam_state", &format_args!("{:#010x}", self.pam_raw()))
            .field("a20_enabled", &self.a20_enabled())
            .field("map_epoch", &self.map_epoch())
            .field("has_vga_aperture", &self.vga_aperture.is_some())
            .field("layout", &self.layout)
            .finish()
    }
}

impl PcFirmwareMap {
    /// Construct a new firmware map for `bios_rom` (must be power-of-two in
    /// `[MIN_BIOS_ROM_BYTES, MAX_BIOS_ROM_BYTES]`).
    pub fn new(
        bios_rom: Arc<Vec<u8>>,
        layout: rax_memory::pc::Layout,
        vga_aperture: Option<Arc<Mutex<dyn MmioDevice>>>,
    ) -> Self {
        debug_assert!(
            bios_rom.len().is_power_of_two()
                && (MIN_BIOS_ROM_BYTES..=MAX_BIOS_ROM_BYTES).contains(&bios_rom.len())
        );
        Self {
            bios_rom,
            pam_state: Arc::new(AtomicU32::new(0)),
            a20_enabled: Arc::new(AtomicBool::new(true)),
            map_epoch: Arc::new(AtomicU64::new(1)),
            vga_aperture,
            layout,
        }
    }

    pub fn bios_rom(&self) -> &Arc<Vec<u8>> {
        &self.bios_rom
    }

    /// Physical start address of High BIOS ROM (`4 GiB - bios_rom.len()`).
    #[inline(always)]
    pub fn bios_high_base(&self) -> u64 {
        HIGH_BIOS_END - self.bios_rom.len() as u64
    }

    #[inline(always)]
    pub fn layout(&self) -> rax_memory::pc::Layout {
        self.layout
    }

    #[inline(always)]
    pub fn pam_raw(&self) -> u32 {
        self.pam_state.load(Ordering::Acquire)
    }

    /// Restore raw packed 26-bit PAM state (e.g. from checkpoint), bumping the epoch.
    pub fn restore_pam_raw(&self, packed: u32) {
        let masked = packed & ((1u32 << (PAM_REGION_COUNT * 2)) - 1);
        let prev = self.pam_state.swap(masked, Ordering::AcqRel);
        if prev != masked {
            self.map_epoch.fetch_add(1, Ordering::AcqRel);
        }
    }

    /// Pack i440FX `PAM0..=PAM6` (PCI `00:00.0` config bytes `0x59..=0x5F`) into
    /// the 26-bit region mode vector and publish it atomically.
    ///
    /// Returns `true` if any PAM mode bit changed (caller should broadcast
    /// `kick_bits::TLB | kick_bits::SMC`).
    pub fn update_pam_from_i440fx(&self, regs: &[u8; 7]) -> bool {
        let packed = pack_i440fx_pam(regs);
        let prev = self.pam_state.swap(packed, Ordering::AcqRel);
        if prev != packed {
            self.map_epoch.fetch_add(1, Ordering::AcqRel);
            true
        } else {
            false
        }
    }

    /// Reset all PAM regions to ROM read / write-ignored (`0b00`).
    pub fn reset_pam(&self) -> bool {
        let prev = self.pam_state.swap(0, Ordering::AcqRel);
        if prev != 0 {
            self.map_epoch.fetch_add(1, Ordering::AcqRel);
            true
        } else {
            false
        }
    }

    #[inline(always)]
    pub fn a20_enabled(&self) -> bool {
        self.a20_enabled.load(Ordering::Acquire)
    }

    /// Update the effective A20 gate state. Returns `true` if the state changed.
    pub fn set_a20(&self, enabled: bool) -> bool {
        let prev = self.a20_enabled.swap(enabled, Ordering::AcqRel);
        if prev != enabled {
            self.map_epoch.fetch_add(1, Ordering::AcqRel);
            true
        } else {
            false
        }
    }

    #[inline(always)]
    pub fn map_epoch(&self) -> u64 {
        self.map_epoch.load(Ordering::Acquire)
    }

    /// Apply A20 masking to a guest physical address.
    #[inline(always)]
    pub fn mask_a20(&self, paddr: u64) -> u64 {
        if self.a20_enabled.load(Ordering::Acquire) {
            paddr
        } else {
            paddr & !(1u64 << 20)
        }
    }

    /// Map an address in `0x000C_0000..0x0010_0000` to its PAM region index (`0..13`).
    #[inline(always)]
    pub fn pam_region_index(paddr: u64) -> Option<usize> {
        if !(PAM_BASE..PAM_END).contains(&paddr) {
            return None;
        }
        if paddr >= PAM_FSEG_BASE {
            Some(12)
        } else {
            Some(((paddr - PAM_BASE) >> 14) as usize)
        }
    }

    /// Current 2-bit PAM mode (`RE | WE`) for `paddr` inside `0xC0000..0xFFFFF`.
    #[inline(always)]
    pub fn pam_mode(&self, paddr: u64) -> u8 {
        let Some(index) = Self::pam_region_index(paddr) else {
            return PAM_READ_ENABLE | PAM_WRITE_ENABLE;
        };
        ((self.pam_state.load(Ordering::Acquire) >> (index * 2)) & 0b11) as u8
    }

    #[inline(always)]
    pub fn is_vga_aperture(paddr: u64) -> bool {
        (VGA_APERTURE_BASE..VGA_APERTURE_END).contains(&paddr)
    }

    #[inline(always)]
    pub fn is_pam_region(paddr: u64) -> bool {
        (PAM_BASE..PAM_END).contains(&paddr)
    }

    #[inline(always)]
    pub fn is_high_bios(&self, paddr: u64) -> bool {
        paddr >= self.bios_high_base() && paddr < HIGH_BIOS_END
    }

    /// True if `paddr` lies in the 32-bit PC hole (`[low_end, 4 GiB)`) or past
    /// reported high RAM (`>= high_end`).
    #[inline(always)]
    pub fn is_outside_ram(&self, paddr: u64) -> bool {
        (paddr >= self.layout.low_end && paddr < rax_memory::pc::HIGH_START)
            || paddr >= self.layout.high_end
    }

    /// Read bytes from the low BIOS ROM alias (`0xE0000..0xFFFFF`) or open bus
    /// (`0xC0000..0xDFFFF`). Caller guarantees the span does not cross region boundaries.
    pub fn read_rom_low(&self, paddr: u64, buf: &mut [u8]) {
        let rom_len = self.bios_rom.len() as u64;
        let low_window = rom_len.min(0x2_0000);
        let low_rom_start = PAM_END - low_window;
        for (i, slot) in buf.iter_mut().enumerate() {
            let addr = paddr.wrapping_add(i as u64);
            if addr >= low_rom_start && addr < PAM_END {
                let rom_offset = (rom_len - (PAM_END - addr)) as usize;
                *slot = self.bios_rom[rom_offset];
            } else {
                *slot = 0xFF;
            }
        }
    }

    /// Read bytes from High BIOS ROM (`[4 GiB - len, 4 GiB)`).
    pub fn read_rom_high(&self, paddr: u64, buf: &mut [u8]) {
        let base = self.bios_high_base();
        for (i, slot) in buf.iter_mut().enumerate() {
            let addr = paddr.wrapping_add(i as u64);
            if addr >= base && addr < HIGH_BIOS_END {
                *slot = self.bios_rom[(addr - base) as usize];
            } else {
                *slot = 0xFF;
            }
        }
    }

    /// Dispatch a read in the legacy VGA aperture (`0x000A_0000..0x000B_FFFF`).
    pub fn read_vga(&self, paddr: u64, buf: &mut [u8]) {
        if let Some(ref vga) = self.vga_aperture {
            let mut guard = vga
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            guard.read(paddr, buf);
        } else {
            buf.fill(0xFF);
        }
    }

    /// Dispatch a write in the legacy VGA aperture (`0x000A_0000..0x000B_FFFF`).
    pub fn write_vga(&self, paddr: u64, buf: &[u8]) {
        if let Some(ref vga) = self.vga_aperture {
            let mut guard = vga
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            guard.write(paddr, buf);
        }
    }

    /// Next sub-region boundary strictly greater than `paddr` so cross-boundary
    /// physical reads/writes split cleanly into homogeneous chunks.
    pub fn next_boundary(&self, paddr: u64) -> u64 {
        if paddr < VGA_APERTURE_BASE {
            VGA_APERTURE_BASE
        } else if paddr < VGA_APERTURE_END {
            VGA_APERTURE_END
        } else if paddr < PAM_FSEG_BASE {
            // 16 KiB PAM granularity across 0xC0000..0xEFFFF.
            ((paddr >> 14) + 1) << 14
        } else if paddr < PAM_END {
            PAM_END
        } else if paddr < self.layout.low_end {
            self.layout.low_end
        } else if paddr < self.bios_high_base() {
            self.bios_high_base()
        } else if paddr < HIGH_BIOS_END {
            HIGH_BIOS_END
        } else if paddr < self.layout.high_end {
            self.layout.high_end
        } else {
            u64::MAX
        }
    }
}

/// Pack i440FX `PAM0..=PAM6` (`0x59..=0x5F`) into our 26-bit mode vector.
pub fn pack_i440fx_pam(regs: &[u8; 7]) -> u32 {
    let mut packed = 0u32;
    // PAM1..PAM6 cover regions 0..12 (low nibble bits [1:0], high nibble bits [5:4]).
    for i in 0..6 {
        let reg = regs[i + 1];
        let lo = u32::from(reg & 0b11);
        let hi = u32::from((reg >> 4) & 0b11);
        packed |= lo << ((i * 2) * 2);
        packed |= hi << ((i * 2 + 1) * 2);
    }
    // PAM0 high nibble covers region 12 (0x000F_0000..0x000F_FFFF).
    let fseg = u32::from((regs[0] >> 4) & 0b11);
    packed |= fseg << (12 * 2);
    packed
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pam_packing_and_region_lookup_match_i440fx_datasheet() {
        let rom = Arc::new(vec![0x90u8; 256 * 1024]);
        let layout = rax_memory::pc::Layout::new(2 * 1024 * 1024 * 1024).unwrap();
        let fw = PcFirmwareMap::new(rom, layout, None);

        // Reset: all PAM modes are 0b00 (ROM read, write ignored).
        assert_eq!(fw.pam_mode(0x000C_0000), 0b00);
        assert_eq!(fw.pam_mode(0x000E_0000), 0b00);
        assert_eq!(fw.pam_mode(0x000F_FFF0), 0b00);
        assert_eq!(fw.map_epoch(), 1);

        // PAM0=0x30 (F-seg RE|WE), PAM1=0x21 (C0000 RE, C4000 WE), PAM5=0x10 (E4000 RE).
        let changed = fw.update_pam_from_i440fx(&[0x30, 0x21, 0x00, 0x00, 0x00, 0x10, 0x00]);
        assert!(changed);
        assert_eq!(fw.map_epoch(), 2);
        assert_eq!(fw.pam_mode(0x000C_0000), PAM_READ_ENABLE);
        assert_eq!(fw.pam_mode(0x000C_3FFF), PAM_READ_ENABLE);
        assert_eq!(fw.pam_mode(0x000C_4000), PAM_WRITE_ENABLE);
        assert_eq!(fw.pam_mode(0x000E_0000), 0b00);
        assert_eq!(fw.pam_mode(0x000E_4000), PAM_READ_ENABLE);
        assert_eq!(fw.pam_mode(0x000F_0000), PAM_READ_ENABLE | PAM_WRITE_ENABLE);
        assert_eq!(fw.pam_mode(0x000F_FFFF), PAM_READ_ENABLE | PAM_WRITE_ENABLE);

        // Idempotent update does not bump epoch.
        assert!(!fw.update_pam_from_i440fx(&[0x30, 0x21, 0x00, 0x00, 0x00, 0x10, 0x00]));
        assert_eq!(fw.map_epoch(), 2);
    }

    #[test]
    fn rom_aliases_map_top_128k_at_e0000_and_full_rom_at_4gib() {
        let mut rom = vec![0u8; 256 * 1024];
        rom[0] = 0xAA;
        rom[0x2_0000] = 0xBB; // start of top 128 KiB -> 0xE0000
        rom[0x3_FFF0] = 0xEA; // reset vector -> 0xFFFF_FFF0 & 0x000F_FFF0
        let layout = rax_memory::pc::Layout::new(2 * 1024 * 1024 * 1024).unwrap();
        let fw = PcFirmwareMap::new(Arc::new(rom), layout, None);

        assert_eq!(fw.bios_high_base(), 0xFFFC_0000);
        let mut b = [0u8; 1];
        fw.read_rom_high(0xFFFC_0000, &mut b);
        assert_eq!(b[0], 0xAA);
        fw.read_rom_high(0xFFFF_FFF0, &mut b);
        assert_eq!(b[0], 0xEA);
        fw.read_rom_low(0x000E_0000, &mut b);
        assert_eq!(b[0], 0xBB);
        fw.read_rom_low(0x000F_FFF0, &mut b);
        assert_eq!(b[0], 0xEA);
        fw.read_rom_low(0x000C_0000, &mut b);
        assert_eq!(b[0], 0xFF);
    }

    #[test]
    fn a20_toggle_masks_bit_20_and_bumps_epoch() {
        let rom = Arc::new(vec![0u8; 128 * 1024]);
        let layout = rax_memory::pc::Layout::new(256 * 1024 * 1024).unwrap();
        let fw = PcFirmwareMap::new(rom, layout, None);
        assert_eq!(fw.mask_a20(0x0010_1234), 0x0010_1234);
        assert!(fw.set_a20(false));
        assert_eq!(fw.map_epoch(), 2);
        assert_eq!(fw.mask_a20(0x0010_1234), 0x0000_1234);
        assert_eq!(fw.mask_a20(0xFFFF_FFF0), 0xFFEF_FFF0);
        assert!(fw.set_a20(true));
        assert_eq!(fw.map_epoch(), 3);
    }
}
