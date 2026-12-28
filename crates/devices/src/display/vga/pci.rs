//! QEMU/Bochs Standard VGA PCI device (`00:02.0`, `1234:1111`) BAR0 LFB,
//! BAR2 MMIO registers, and Expansion ROM configuration helper.

use std::sync::{Arc, Mutex};

use crate::bus::{IoDevice, MmioDevice};
use crate::pci::{Bar, ConfigSpace};

use super::Vga;

pub const STDVGA_VENDOR_ID: u16 = 0x1234;
pub const STDVGA_DEVICE_ID: u16 = 0x1111;
pub const STDVGA_CLASS_CODE: u32 = 0x03_00_00;
/// 16 MiB Linear Framebuffer (BAR0) and VRAM capacity.
pub const STDVGA_VRAM_SIZE: usize = 16 * 1024 * 1024;
/// 4 KiB PCI BAR2 MMIO register aperture.
pub const STDVGA_MMIO_SIZE: u32 = 0x1000;

/// Build canonical QEMU `stdvga` (`1234:1111`) PCI Type-0 configuration space.
pub fn stdvga_config_space(vga_rom: Option<Arc<Vec<u8>>>) -> ConfigSpace {
    let mut cfg = ConfigSpace::device(STDVGA_VENDOR_ID, STDVGA_DEVICE_ID, STDVGA_CLASS_CODE, 0x00);
    cfg.set_u8(0x08, 0x02); // Revision 2 (QEMU stdvga with BAR2 MMIO)
    cfg.set_u16(0x2C, 0x1AF4); // Subsys vendor
    cfg.set_u16(0x2E, 0x1100); // Subsys ID
    cfg.set_bar(0, Bar::mem32_prefetch(STDVGA_VRAM_SIZE as u32));
    cfg.set_bar(2, Bar::mem32(STDVGA_MMIO_SIZE));
    if let Some(rom) = vga_rom {
        cfg.set_rom_bar(rom);
    }
    cfg
}

/// PCI BAR0 (16 MiB Linear Framebuffer) MMIO adapter.
pub struct StdVgaLfbMmio(pub Arc<Mutex<Vga>>);

impl MmioDevice for StdVgaLfbMmio {
    fn read(&mut self, addr: u64, data: &mut [u8]) {
        let Ok(vga) = self.0.lock() else {
            data.fill(0xFF);
            return;
        };
        let vram = vga.vram();
        let off = addr as usize;
        if off < vram.len() {
            let avail = (vram.len() - off).min(data.len());
            data[..avail].copy_from_slice(&vram[off..off + avail]);
            data[avail..].fill(0xFF);
        } else {
            data.fill(0xFF);
        }
    }

    fn write(&mut self, addr: u64, data: &[u8]) {
        let Ok(mut vga) = self.0.lock() else {
            return;
        };
        let vram = vga.vram_mut();
        let off = addr as usize;
        if off < vram.len() {
            let avail = (vram.len() - off).min(data.len());
            vram[off..off + avail].copy_from_slice(&data[..avail]);
        }
    }
}

/// PCI BAR2 (4 KiB QEMU stdvga MMIO register window):
/// - `+0x400..=0x41F`: VGA I/O registers (`0x3C0..=0x3DF`)
/// - `+0x500..=0x51F`: Bochs VBE DISPI registers (`index = (off - 0x500) >> 1`, 16-bit LE)
/// - `+0x600..=0x607`: QEMU extended registers (`+0x604` endianness = `0x1E1E_1E1E` LE)
pub struct StdVgaRegMmio(pub Arc<Mutex<Vga>>);

impl MmioDevice for StdVgaRegMmio {
    fn read(&mut self, addr: u64, data: &mut [u8]) {
        let Ok(mut vga) = self.0.lock() else {
            data.fill(0xFF);
            return;
        };
        let off = addr as usize;
        if (0x400..0x420).contains(&off) {
            for (i, b) in data.iter_mut().enumerate() {
                let port = 0x3C0u16.wrapping_add(((off - 0x400) + i) as u16);
                *b = IoDevice::read(&mut *vga, port);
            }
        } else if (0x500..0x520).contains(&off) {
            if data.len() == 2 && (off & 1) == 0 {
                let idx = (off - 0x500) >> 1;
                let val = vga.vbe_read_reg(idx);
                data.copy_from_slice(&val.to_le_bytes());
            } else {
                for (i, b) in data.iter_mut().enumerate() {
                    let cur = off + i;
                    let idx = (cur - 0x500) >> 1;
                    let val = vga.vbe_read_reg(idx).to_le_bytes();
                    *b = val[cur & 1];
                }
            }
        } else if (0x600..0x608).contains(&off) {
            let ext: [u8; 8] = [0x08, 0x00, 0x00, 0x00, 0x1E, 0x1E, 0x1E, 0x1E];
            for (i, b) in data.iter_mut().enumerate() {
                *b = ext.get((off - 0x600) + i).copied().unwrap_or(0);
            }
        } else {
            data.fill(0);
        }
    }

    fn write(&mut self, addr: u64, data: &[u8]) {
        let Ok(mut vga) = self.0.lock() else {
            return;
        };
        let off = addr as usize;
        if (0x400..0x420).contains(&off) {
            for (i, &b) in data.iter().enumerate() {
                let port = 0x3C0u16.wrapping_add(((off - 0x400) + i) as u16);
                IoDevice::write(&mut *vga, port, b);
            }
        } else if (0x500..0x520).contains(&off) && data.len() >= 2 && (off & 1) == 0 {
            for (pair, chunk) in data.chunks_exact(2).enumerate() {
                let idx = ((off - 0x500) >> 1) + pair;
                let val = u16::from_le_bytes([chunk[0], chunk[1]]);
                vga.vbe_write_reg(idx, val);
            }
        }
    }
}
