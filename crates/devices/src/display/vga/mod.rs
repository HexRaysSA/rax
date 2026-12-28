//! Standard VGA (IBM VGA) + QEMU/Bochs StdVGA (`1234:1111`) with Bochs VBE DISPI.
//!
//! Supports:
//! - Legacy VGA PIO registers (`0x3B4`/`0x3B5`/`0x3BA` monochrome, `0x3C0..=0x3DA` color)
//! - Bochs VBE DISPI 16-bit PIO registers (`0x01CE`/`0x01CF`/`0x01D0`)
//! - Full 4-plane latch/ALU addressing in `0xA0000..0xBFFFF` when created via [`Vga::new_stdvga`]
//! - PCI `00:02.0` (`1234:1111`) 16 MiB LFB (BAR0), 4 KiB MMIO (BAR2), and Expansion ROM (`0x30`)

pub mod checkpoint;
pub mod pci;
mod planes;
pub mod vbe;

use serde::{Deserialize, Serialize};

use crate::bus::{IoDevice, MmioDevice};

pub use checkpoint::VgaCheckpoint;
pub use pci::{
    STDVGA_CLASS_CODE, STDVGA_DEVICE_ID, STDVGA_MMIO_SIZE, STDVGA_VENDOR_ID, STDVGA_VRAM_SIZE,
    StdVgaLfbMmio, StdVgaRegMmio, stdvga_config_space,
};
pub use vbe::{
    VBE_DISPI_ID5, VBE_DISPI_INDEX_BANK, VBE_DISPI_INDEX_BPP, VBE_DISPI_INDEX_ENABLE,
    VBE_DISPI_INDEX_ID, VBE_DISPI_INDEX_VIDEO_MEMORY_64K, VBE_DISPI_INDEX_XRES,
    VBE_DISPI_INDEX_YRES, VBE_DISPI_IOPORT_DATA, VBE_DISPI_IOPORT_DATA_ALT, VBE_DISPI_IOPORT_INDEX,
    VbeDispi,
};

/// Number of CRT Controller indexed registers (0x00..=0x18).
pub const CRTC_REG_COUNT: usize = 0x19;
/// Number of Sequencer indexed registers (0x00..=0x04).
pub const SEQ_REG_COUNT: usize = 0x05;
/// Number of Graphics Controller indexed registers (0x00..=0x08).
pub const GC_REG_COUNT: usize = 0x09;
/// Number of Attribute Controller indexed registers (0x00..=0x14).
pub const ATTR_REG_COUNT: usize = 0x15;
/// Number of DAC palette entries.
pub const DAC_ENTRIES: usize = 256;

/// Base address of the legacy VGA memory aperture.
pub const VGA_MEM_BASE: u64 = 0xA_0000;
/// End (exclusive) of the legacy VGA memory aperture.
pub const VGA_MEM_END: u64 = 0xC_0000;
/// Size of the legacy aperture (0xA0000..0xC0000 == 128 KiB).
pub const VGA_MEM_SIZE: usize = (VGA_MEM_END - VGA_MEM_BASE) as usize;

/// Offset within the aperture of the text-mode buffer (0xB8000).
pub const TEXT_BUFFER_OFFSET: usize = (0xB_8000 - VGA_MEM_BASE) as usize;

// PIO port addresses.
const PORT_MONO_CRTC_ADDR: u16 = 0x3B4;
const PORT_MONO_CRTC_DATA: u16 = 0x3B5;
const PORT_MONO_INPUT_STATUS_1: u16 = 0x3BA;
const PORT_ATTR_ADDR_DATA: u16 = 0x3C0;
const PORT_ATTR_DATA_READ: u16 = 0x3C1;
const PORT_INPUT_STATUS_0: u16 = 0x3C2; // read
const PORT_MISC_OUTPUT_WRITE: u16 = 0x3C2; // write
const PORT_VGA_ENABLE: u16 = 0x3C3;
const PORT_SEQ_ADDR: u16 = 0x3C4;
const PORT_SEQ_DATA: u16 = 0x3C5;
const PORT_DAC_PEL_MASK: u16 = 0x3C6;
const PORT_DAC_READ_INDEX: u16 = 0x3C7;
const PORT_DAC_WRITE_INDEX: u16 = 0x3C8;
const PORT_DAC_DATA: u16 = 0x3C9;
const PORT_MISC_OUTPUT_READ: u16 = 0x3CC;
const PORT_GC_ADDR: u16 = 0x3CE;
const PORT_GC_DATA: u16 = 0x3CF;
const PORT_CRTC_ADDR: u16 = 0x3D4;
const PORT_CRTC_DATA: u16 = 0x3D5;
const PORT_INPUT_STATUS_1: u16 = 0x3DA;

/// Legacy color VGA PIO range (`0x3C0..=0x3DA`).
pub const VGA_IO_BASE: u16 = 0x3C0;
pub const VGA_IO_LEN: u16 = 0x3DB - 0x3C0;

/// Monochrome VGA PIO ports (`0x3B4..=0x3BA`).
pub const VGA_MONO_IO_BASE: u16 = 0x3B4;
pub const VGA_MONO_IO_LEN: u16 = 0x3BB - 0x3B4;

/// One DAC palette entry: red, green, blue (6-bit standard VGA, or 8-bit in VBE 8-bit DAC mode).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct DacEntry {
    pub r: u8,
    pub g: u8,
    pub b: u8,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum DacComponent {
    Red,
    Green,
    Blue,
}

pub struct Vga {
    pub(super) stdvga_mode: bool,

    // CRT Controller
    pub(super) crtc_index: u8,
    pub(super) crtc_regs: [u8; CRTC_REG_COUNT],

    // Sequencer
    pub(super) seq_index: u8,
    pub(super) seq_regs: [u8; SEQ_REG_COUNT],

    // Graphics Controller
    pub(super) gc_index: u8,
    pub(super) gc_regs: [u8; GC_REG_COUNT],

    // Attribute Controller
    pub(super) attr_index: u8,
    pub(super) attr_regs: [u8; ATTR_REG_COUNT],
    pub(super) attr_flip_flop: bool,
    pub(super) attr_palette_enable: bool,

    // Miscellaneous / Feature / Enable registers
    pub(super) misc_output: u8,
    pub(super) feature_control: u8,
    pub(super) vga_enable: u8,

    // DAC palette state
    pub(super) dac_palette: [DacEntry; DAC_ENTRIES],
    pub(super) dac_pel_mask: u8,
    pub(super) dac_write_index: u8,
    pub(super) dac_read_index: u8,
    pub(super) dac_write_component: DacComponent,
    pub(super) dac_read_component: DacComponent,
    pub(super) dac_write_latch: DacEntry,

    // Input Status Register 1 toggle counter
    pub(super) input_status_1_toggle: u8,

    // 4-plane latch for VGA planar read/write modes
    pub(super) latch: [u8; 4],

    // Bochs VBE DISPI state
    pub(super) vbe: VbeDispi,

    // Backing VRAM (128 KiB for lightweight Vga::new(), 16 MiB for Vga::new_stdvga())
    pub(super) vram: Vec<u8>,
}

impl Vga {
    /// Lightweight 128 KiB linear VGA model (preserves legacy unit-test semantics).
    pub fn new() -> Self {
        Self::with_vram(VGA_MEM_SIZE, false)
    }

    /// Full 16 MiB QEMU/Bochs Standard VGA (`1234:1111`) with Bochs VBE DISPI
    /// and 4-plane VGA legacy aperture semantics.
    pub fn new_stdvga() -> Self {
        Self::with_vram(STDVGA_VRAM_SIZE, true)
    }

    fn with_vram(vram_bytes: usize, stdvga_mode: bool) -> Self {
        let mut seq_regs = [0u8; SEQ_REG_COUNT];
        let mut gc_regs = [0u8; GC_REG_COUNT];
        if stdvga_mode {
            // Sensible text-mode reset defaults before SeaVGABIOS initializes.
            seq_regs[2] = 0x03; // Map Mask planes 0 & 1
            seq_regs[4] = 0x03; // Odd/Even + Extended Memory
            gc_regs[6] = 0x0E; // 0xB8000..0xBFFFF text window
            gc_regs[8] = 0xFF; // Bit Mask all bits
        }
        Vga {
            stdvga_mode,
            crtc_index: 0,
            crtc_regs: [0; CRTC_REG_COUNT],
            seq_index: 0,
            seq_regs,
            gc_index: 0,
            gc_regs,
            attr_index: 0,
            attr_regs: [0; ATTR_REG_COUNT],
            attr_flip_flop: false,
            attr_palette_enable: false,
            misc_output: 0x01,
            feature_control: 0,
            vga_enable: 0x01,
            dac_palette: [DacEntry::default(); DAC_ENTRIES],
            dac_pel_mask: 0xFF,
            dac_write_index: 0,
            dac_read_index: 0,
            dac_write_component: DacComponent::Red,
            dac_read_component: DacComponent::Red,
            dac_write_latch: DacEntry::default(),
            input_status_1_toggle: 0,
            latch: [0; 4],
            vbe: VbeDispi::new(vram_bytes),
            vram: vec![0u8; vram_bytes],
        }
    }

    /// Reset VGA + VBE registers on hard platform reset.
    pub fn reset(&mut self) {
        let len = self.vram.len();
        let mode = self.stdvga_mode;
        *self = Self::with_vram(len, mode);
    }

    /// Returns the legacy 128 KiB framebuffer view (`0xA0000..0xBFFFF`).
    pub fn framebuffer(&self) -> &[u8] {
        &self.vram[..VGA_MEM_SIZE.min(self.vram.len())]
    }

    /// Returns a mutable reference to the legacy 128 KiB framebuffer view.
    pub fn framebuffer_mut(&mut self) -> &mut [u8] {
        let end = VGA_MEM_SIZE.min(self.vram.len());
        &mut self.vram[..end]
    }

    /// Returns the full backing VRAM slice (16 MiB in `stdvga` mode).
    pub fn vram(&self) -> &[u8] {
        &self.vram
    }

    /// Returns a mutable reference to the full backing VRAM slice.
    pub fn vram_mut(&mut self) -> &mut [u8] {
        &mut self.vram
    }

    /// Returns the current DAC palette (256 RGB entries).
    pub fn palette(&self) -> &[DacEntry; DAC_ENTRIES] {
        &self.dac_palette
    }

    /// Bochs VBE DISPI state accessor.
    pub fn vbe(&self) -> &VbeDispi {
        &self.vbe
    }

    /// Read a Bochs VBE DISPI register by index.
    pub fn vbe_read_reg(&self, idx: usize) -> u16 {
        self.vbe.read_reg(idx, self.vram.len())
    }

    /// Write a Bochs VBE DISPI register by index.
    pub fn vbe_write_reg(&mut self, idx: usize, value: u16) {
        let vram_len = self.vram.len();
        if self.vbe.write_reg(idx, value, vram_len) {
            let clear_len = self.vbe.visible_bytes().min(self.vram.len());
            self.vram[..clear_len].fill(0);
        }
    }

    /// Width-preserving 16-bit Bochs VBE PIO read (`0x01CE` / `0x01CF` / `0x01D0`).
    pub fn vbe_read_u16(&self, port: u16) -> u16 {
        match port {
            VBE_DISPI_IOPORT_INDEX => self.vbe.index,
            VBE_DISPI_IOPORT_DATA | VBE_DISPI_IOPORT_DATA_ALT => {
                self.vbe_read_reg(usize::from(self.vbe.index))
            }
            _ => 0xFFFF,
        }
    }

    /// Width-preserving 16-bit Bochs VBE PIO write (`0x01CE` / `0x01CF` / `0x01D0`).
    pub fn vbe_write_u16(&mut self, port: u16, value: u16) {
        match port {
            VBE_DISPI_IOPORT_INDEX => self.vbe.index = value,
            VBE_DISPI_IOPORT_DATA | VBE_DISPI_IOPORT_DATA_ALT => {
                self.vbe_write_reg(usize::from(self.vbe.index), value);
            }
            _ => {}
        }
    }

    /// Reads a single byte from the legacy VGA aperture `0xA0000..0xBFFFF`.
    pub fn mem_read(&self, addr: u64) -> u8 {
        if (VGA_MEM_BASE..VGA_MEM_END).contains(&addr) {
            self.vram[(addr - VGA_MEM_BASE) as usize]
        } else {
            0xFF
        }
    }

    /// Writes a single byte to the legacy VGA aperture `0xA0000..0xBFFFF`.
    pub fn mem_write(&mut self, addr: u64, value: u8) {
        if (VGA_MEM_BASE..VGA_MEM_END).contains(&addr) {
            self.vram[(addr - VGA_MEM_BASE) as usize] = value;
        }
    }

    pub fn text_read_cell(&self, cell: usize) -> (u8, u8) {
        let off = TEXT_BUFFER_OFFSET + cell * 2;
        if off + 1 < self.vram.len() {
            (self.vram[off], self.vram[off + 1])
        } else {
            (0, 0)
        }
    }

    pub fn text_write_cell(&mut self, cell: usize, ch: u8, attr: u8) {
        let off = TEXT_BUFFER_OFFSET + cell * 2;
        if off + 1 < self.vram.len() {
            self.vram[off] = ch;
            self.vram[off + 1] = attr;
        }
    }

    // ---- Indexed register helpers ----

    fn crtc_read(&self) -> u8 {
        self.crtc_regs
            .get(self.crtc_index as usize)
            .copied()
            .unwrap_or(0)
    }

    fn crtc_write(&mut self, value: u8) {
        if let Some(slot) = self.crtc_regs.get_mut(self.crtc_index as usize) {
            *slot = value;
        }
    }

    fn seq_read(&self) -> u8 {
        self.seq_regs
            .get(self.seq_index as usize)
            .copied()
            .unwrap_or(0)
    }

    fn seq_write(&mut self, value: u8) {
        if let Some(slot) = self.seq_regs.get_mut(self.seq_index as usize) {
            *slot = value;
        }
    }

    fn gc_read(&self) -> u8 {
        self.gc_regs
            .get(self.gc_index as usize)
            .copied()
            .unwrap_or(0)
    }

    fn gc_write(&mut self, value: u8) {
        if let Some(slot) = self.gc_regs.get_mut(self.gc_index as usize) {
            *slot = value;
        }
    }

    fn attr_data_read(&self) -> u8 {
        self.attr_regs
            .get(self.attr_index as usize)
            .copied()
            .unwrap_or(0)
    }

    fn attr_write(&mut self, value: u8) {
        if !self.attr_flip_flop {
            self.attr_index = value & 0x1F;
            self.attr_palette_enable = (value & 0x20) != 0;
        } else if let Some(slot) = self.attr_regs.get_mut(self.attr_index as usize) {
            *slot = value;
        }
        self.attr_flip_flop = !self.attr_flip_flop;
    }

    fn attr_addr_read(&self) -> u8 {
        (self.attr_index & 0x1F) | if self.attr_palette_enable { 0x20 } else { 0 }
    }

    fn read_input_status_1(&mut self) -> u8 {
        self.attr_flip_flop = false;
        self.input_status_1_toggle = self.input_status_1_toggle.wrapping_add(1);
        let de = (self.input_status_1_toggle & 0x01) != 0;
        let vr = (self.input_status_1_toggle & 0x08) != 0;
        let mut status = 0u8;
        if de {
            status |= 0x01;
        }
        if vr {
            status |= 0x08;
        }
        status
    }

    fn dac_mask(&self) -> u8 {
        if self.vbe.is_8bit_dac() { 0xFF } else { 0x3F }
    }

    fn dac_data_write(&mut self, value: u8) {
        let v = value & self.dac_mask();
        match self.dac_write_component {
            DacComponent::Red => {
                self.dac_write_latch.r = v;
                self.dac_write_component = DacComponent::Green;
            }
            DacComponent::Green => {
                self.dac_write_latch.g = v;
                self.dac_write_component = DacComponent::Blue;
            }
            DacComponent::Blue => {
                self.dac_write_latch.b = v;
                self.dac_palette[self.dac_write_index as usize] = self.dac_write_latch;
                self.dac_write_index = self.dac_write_index.wrapping_add(1);
                self.dac_write_component = DacComponent::Red;
            }
        }
    }

    fn dac_data_read(&mut self) -> u8 {
        let entry = self.dac_palette[self.dac_read_index as usize];
        let value = match self.dac_read_component {
            DacComponent::Red => {
                self.dac_read_component = DacComponent::Green;
                entry.r
            }
            DacComponent::Green => {
                self.dac_read_component = DacComponent::Blue;
                entry.g
            }
            DacComponent::Blue => {
                self.dac_read_index = self.dac_read_index.wrapping_add(1);
                self.dac_read_component = DacComponent::Red;
                entry.b
            }
        };
        value & self.dac_mask()
    }
}

impl Default for Vga {
    fn default() -> Self {
        Vga::new()
    }
}

impl IoDevice for Vga {
    fn read(&mut self, port: u16) -> u8 {
        match port {
            PORT_MONO_CRTC_ADDR => self.crtc_index,
            PORT_MONO_CRTC_DATA => self.crtc_read(),
            PORT_MONO_INPUT_STATUS_1 => self.read_input_status_1(),
            PORT_ATTR_ADDR_DATA => self.attr_addr_read(),
            PORT_ATTR_DATA_READ => self.attr_data_read(),
            PORT_INPUT_STATUS_0 => 0x00,
            PORT_VGA_ENABLE => self.vga_enable,
            PORT_SEQ_ADDR => self.seq_index,
            PORT_SEQ_DATA => self.seq_read(),
            PORT_DAC_PEL_MASK => self.dac_pel_mask,
            PORT_DAC_READ_INDEX => 0x03,
            PORT_DAC_WRITE_INDEX => self.dac_write_index,
            PORT_DAC_DATA => self.dac_data_read(),
            PORT_MISC_OUTPUT_READ => self.misc_output,
            0x3CA => self.feature_control,
            PORT_GC_ADDR => self.gc_index,
            PORT_GC_DATA => self.gc_read(),
            PORT_CRTC_ADDR => self.crtc_index,
            PORT_CRTC_DATA => self.crtc_read(),
            PORT_INPUT_STATUS_1 => self.read_input_status_1(),
            _ => 0xFF,
        }
    }

    fn write(&mut self, port: u16, value: u8) {
        match port {
            PORT_MONO_CRTC_ADDR => self.crtc_index = value,
            PORT_MONO_CRTC_DATA => self.crtc_write(value),
            PORT_MONO_INPUT_STATUS_1 => self.feature_control = value,
            PORT_ATTR_ADDR_DATA => self.attr_write(value),
            PORT_MISC_OUTPUT_WRITE => self.misc_output = value,
            PORT_VGA_ENABLE => self.vga_enable = value,
            PORT_SEQ_ADDR => self.seq_index = value,
            PORT_SEQ_DATA => self.seq_write(value),
            PORT_DAC_PEL_MASK => self.dac_pel_mask = value,
            PORT_DAC_READ_INDEX => {
                self.dac_read_index = value;
                self.dac_read_component = DacComponent::Red;
            }
            PORT_DAC_WRITE_INDEX => {
                self.dac_write_index = value;
                self.dac_write_component = DacComponent::Red;
                self.dac_write_latch = DacEntry::default();
            }
            PORT_DAC_DATA => self.dac_data_write(value),
            0x3CA => self.feature_control = value,
            PORT_GC_ADDR => self.gc_index = value,
            PORT_GC_DATA => self.gc_write(value),
            PORT_CRTC_ADDR => self.crtc_index = value,
            PORT_CRTC_DATA => self.crtc_write(value),
            PORT_INPUT_STATUS_1 => self.feature_control = value,
            _ => {}
        }
    }
}

/// MMIO hookup for the legacy VGA aperture (`0xA0000..0xBFFFF`).
impl MmioDevice for Vga {
    fn read(&mut self, addr: u64, data: &mut [u8]) {
        for (i, byte) in data.iter_mut().enumerate() {
            *byte = self.read_aperture_byte(addr.wrapping_add(i as u64));
        }
    }

    fn write(&mut self, addr: u64, data: &[u8]) {
        for (i, &byte) in data.iter().enumerate() {
            self.write_aperture_byte(addr.wrapping_add(i as u64), byte);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::{Arc, Mutex};

    fn pio_write(vga: &mut Vga, port: u16, value: u8) {
        IoDevice::write(vga, port, value);
    }

    fn pio_read(vga: &mut Vga, port: u16) -> u8 {
        IoDevice::read(vga, port)
    }

    #[test]
    fn crtc_seq_gc_attr_dac_and_linear_compat() {
        let mut vga = Vga::new();
        pio_write(&mut vga, PORT_CRTC_ADDR, 0x0C);
        pio_write(&mut vga, PORT_CRTC_DATA, 0xAB);
        assert_eq!(pio_read(&mut vga, PORT_CRTC_DATA), 0xAB);

        pio_write(&mut vga, PORT_SEQ_ADDR, 0x02);
        pio_write(&mut vga, PORT_SEQ_DATA, 0x0F);
        assert_eq!(pio_read(&mut vga, PORT_SEQ_DATA), 0x0F);

        pio_write(&mut vga, PORT_GC_ADDR, 0x05);
        pio_write(&mut vga, PORT_GC_DATA, 0x40);
        assert_eq!(pio_read(&mut vga, PORT_GC_DATA), 0x40);

        pio_read(&mut vga, PORT_INPUT_STATUS_1);
        pio_write(&mut vga, PORT_ATTR_ADDR_DATA, 0x30);
        pio_write(&mut vga, PORT_ATTR_ADDR_DATA, 0x41);
        assert_eq!(pio_read(&mut vga, PORT_ATTR_DATA_READ), 0x41);

        pio_write(&mut vga, PORT_DAC_WRITE_INDEX, 5);
        pio_write(&mut vga, PORT_DAC_DATA, 0x10);
        pio_write(&mut vga, PORT_DAC_DATA, 0x20);
        pio_write(&mut vga, PORT_DAC_DATA, 0x30);
        pio_write(&mut vga, PORT_DAC_READ_INDEX, 5);
        assert_eq!(pio_read(&mut vga, PORT_DAC_DATA), 0x10);
        assert_eq!(pio_read(&mut vga, PORT_DAC_DATA), 0x20);
        assert_eq!(pio_read(&mut vga, PORT_DAC_DATA), 0x30);

        assert_eq!(vga.framebuffer().len(), VGA_MEM_SIZE);
        vga.text_write_cell(0, b'A', 0x0F);
        assert_eq!(vga.text_read_cell(0), (b'A', 0x0F));
        MmioDevice::write(&mut vga, 0xB_8000, &[b'H', 0x07, b'i', 0x07]);
        let mut buf = [0u8; 4];
        MmioDevice::read(&mut vga, 0xB_8000, &mut buf);
        assert_eq!(buf, [b'H', 0x07, b'i', 0x07]);
    }

    #[test]
    fn stdvga_vbe_dispi_lfb_and_planar_font_isolation() {
        let vga = Arc::new(Mutex::new(Vga::new_stdvga()));

        // Planar font upload to plane 2 at 0xA0000 does not collide with text at 0xB8000.
        {
            let mut v = vga.lock().unwrap();
            // Text mode write at 0xB8000 (planes 0 & 1).
            MmioDevice::write(&mut *v, 0xB_8000, &[b'X', 0x0F]);
            // Switch to planar font load on plane 2 at 0xA0000.
            pio_write(&mut v, PORT_SEQ_ADDR, 0x02);
            pio_write(&mut v, PORT_SEQ_DATA, 0x04); // plane 2 only
            pio_write(&mut v, PORT_SEQ_ADDR, 0x04);
            pio_write(&mut v, PORT_SEQ_DATA, 0x07); // sequential planar
            pio_write(&mut v, PORT_GC_ADDR, 0x04);
            pio_write(&mut v, PORT_GC_DATA, 0x02); // read plane 2
            pio_write(&mut v, PORT_GC_ADDR, 0x05);
            pio_write(&mut v, PORT_GC_DATA, 0x00); // write mode 0
            pio_write(&mut v, PORT_GC_ADDR, 0x06);
            pio_write(&mut v, PORT_GC_DATA, 0x04); // 0xA0000..0xAFFFF
            MmioDevice::write(&mut *v, 0xA_0000, &[0xAA, 0x55]);
            let mut font = [0u8; 2];
            MmioDevice::read(&mut *v, 0xA_0000, &mut font);
            assert_eq!(font, [0xAA, 0x55]);
            // Restore text mode -> original text cell still intact.
            pio_write(&mut v, PORT_SEQ_ADDR, 0x02);
            pio_write(&mut v, PORT_SEQ_DATA, 0x03);
            pio_write(&mut v, PORT_SEQ_ADDR, 0x04);
            pio_write(&mut v, PORT_SEQ_DATA, 0x03);
            pio_write(&mut v, PORT_GC_ADDR, 0x06);
            pio_write(&mut v, PORT_GC_DATA, 0x0E);
            let mut cell = [0u8; 2];
            MmioDevice::read(&mut *v, 0xB_8000, &mut cell);
            assert_eq!(cell, [b'X', 0x0F]);
        }

        // Bochs VBE mode set (1024x768x32 LFB) and BAR0/BAR2 MMIO access.
        {
            let mut v = vga.lock().unwrap();
            v.vbe_write_u16(VBE_DISPI_IOPORT_INDEX, VBE_DISPI_INDEX_ID as u16);
            assert_eq!(v.vbe_read_u16(VBE_DISPI_IOPORT_DATA), VBE_DISPI_ID5);
            v.vbe_write_u16(
                VBE_DISPI_IOPORT_INDEX,
                VBE_DISPI_INDEX_VIDEO_MEMORY_64K as u16,
            );
            assert_eq!(v.vbe_read_u16(VBE_DISPI_IOPORT_DATA), 256); // 16 MiB
            v.vbe_write_u16(VBE_DISPI_IOPORT_INDEX, VBE_DISPI_INDEX_XRES as u16);
            v.vbe_write_u16(VBE_DISPI_IOPORT_DATA, 1024);
            v.vbe_write_u16(VBE_DISPI_IOPORT_INDEX, VBE_DISPI_INDEX_YRES as u16);
            v.vbe_write_u16(VBE_DISPI_IOPORT_DATA, 768);
            v.vbe_write_u16(VBE_DISPI_IOPORT_INDEX, VBE_DISPI_INDEX_BPP as u16);
            v.vbe_write_u16(VBE_DISPI_IOPORT_DATA, 32);
            v.vbe_write_u16(VBE_DISPI_IOPORT_INDEX, VBE_DISPI_INDEX_ENABLE as u16);
            v.vbe_write_u16(
                VBE_DISPI_IOPORT_DATA,
                vbe::VBE_DISPI_ENABLED | vbe::VBE_DISPI_LFB_ENABLED,
            );
        }

        let mut lfb = StdVgaLfbMmio(vga.clone());
        let mut regs = StdVgaRegMmio(vga.clone());
        let pixel = [0x11, 0x22, 0x33, 0xFF];
        lfb.write(0x10_0000, &pixel);
        let mut got = [0u8; 4];
        lfb.read(0x10_0000, &mut got);
        assert_eq!(got, pixel);

        // BAR2 +0x502 reads VBE XRES (1024).
        let mut xres = [0u8; 2];
        regs.read(0x502, &mut xres);
        assert_eq!(u16::from_le_bytes(xres), 1024);
    }
}
