//! Bochs VBE DISPI extension registers (PIO `0x01CE..=0x01D0` and BAR2 MMIO `+0x500`).

use serde::{Deserialize, Serialize};

pub const VBE_DISPI_IOPORT_INDEX: u16 = 0x01CE;
pub const VBE_DISPI_IOPORT_DATA: u16 = 0x01CF;
pub const VBE_DISPI_IOPORT_DATA_ALT: u16 = 0x01D0;

pub const VBE_DISPI_INDEX_ID: usize = 0;
pub const VBE_DISPI_INDEX_XRES: usize = 1;
pub const VBE_DISPI_INDEX_YRES: usize = 2;
pub const VBE_DISPI_INDEX_BPP: usize = 3;
pub const VBE_DISPI_INDEX_ENABLE: usize = 4;
pub const VBE_DISPI_INDEX_BANK: usize = 5;
pub const VBE_DISPI_INDEX_VIRT_WIDTH: usize = 6;
pub const VBE_DISPI_INDEX_VIRT_HEIGHT: usize = 7;
pub const VBE_DISPI_INDEX_X_OFFSET: usize = 8;
pub const VBE_DISPI_INDEX_Y_OFFSET: usize = 9;
pub const VBE_DISPI_INDEX_VIDEO_MEMORY_64K: usize = 10;
pub const VBE_DISPI_REG_COUNT: usize = 11;

pub const VBE_DISPI_ID0: u16 = 0xB0C0;
pub const VBE_DISPI_ID5: u16 = 0xB0C5;

pub const VBE_DISPI_ENABLED: u16 = 0x0001;
pub const VBE_DISPI_GETCAPS: u16 = 0x0002;
pub const VBE_DISPI_8BIT_DAC: u16 = 0x0020;
pub const VBE_DISPI_LFB_ENABLED: u16 = 0x0040;
pub const VBE_DISPI_NOCLEARMEM: u16 = 0x0080;

const VBE_DISPI_MAX_XRES: u16 = 16000;
const VBE_DISPI_MAX_YRES: u16 = 12000;
const VBE_DISPI_MAX_BPP: u16 = 32;

/// Bochs VBE DISPI register file state.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct VbeDispi {
    pub index: u16,
    pub regs: [u16; VBE_DISPI_REG_COUNT],
}

impl Default for VbeDispi {
    fn default() -> Self {
        Self::new(0)
    }
}

impl VbeDispi {
    pub fn new(vram_bytes: usize) -> Self {
        let mut regs = [0u16; VBE_DISPI_REG_COUNT];
        regs[VBE_DISPI_INDEX_ID] = VBE_DISPI_ID5;
        regs[VBE_DISPI_INDEX_VIDEO_MEMORY_64K] = (vram_bytes >> 16) as u16;
        Self { index: 0, regs }
    }

    pub fn is_enabled(&self) -> bool {
        (self.regs[VBE_DISPI_INDEX_ENABLE] & VBE_DISPI_ENABLED) != 0
    }

    pub fn is_8bit_dac(&self) -> bool {
        self.is_enabled() && (self.regs[VBE_DISPI_INDEX_ENABLE] & VBE_DISPI_8BIT_DAC) != 0
    }

    pub fn bank(&self) -> usize {
        usize::from(self.regs[VBE_DISPI_INDEX_BANK])
    }

    pub fn read_reg(&self, idx: usize, vram_bytes: usize) -> u16 {
        if idx >= VBE_DISPI_REG_COUNT {
            return 0;
        }
        if idx == VBE_DISPI_INDEX_VIDEO_MEMORY_64K {
            return (vram_bytes >> 16) as u16;
        }
        if (self.regs[VBE_DISPI_INDEX_ENABLE] & VBE_DISPI_GETCAPS) != 0 {
            match idx {
                VBE_DISPI_INDEX_XRES => return VBE_DISPI_MAX_XRES,
                VBE_DISPI_INDEX_YRES => return VBE_DISPI_MAX_YRES,
                VBE_DISPI_INDEX_BPP => return VBE_DISPI_MAX_BPP,
                _ => {}
            }
        }
        self.regs[idx]
    }

    /// Write VBE register `idx`. Returns `true` when VRAM should be cleared
    /// (ENABLE transitioning `0 -> 1` without `NOCLEARMEM`).
    pub fn write_reg(&mut self, idx: usize, value: u16, vram_bytes: usize) -> bool {
        match idx {
            VBE_DISPI_INDEX_ID => {
                if (VBE_DISPI_ID0..=VBE_DISPI_ID5).contains(&value) {
                    self.regs[VBE_DISPI_INDEX_ID] = value;
                }
                false
            }
            VBE_DISPI_INDEX_XRES => {
                self.regs[VBE_DISPI_INDEX_XRES] = value.min(VBE_DISPI_MAX_XRES) & !7;
                if self.regs[VBE_DISPI_INDEX_VIRT_WIDTH] < self.regs[VBE_DISPI_INDEX_XRES] {
                    self.regs[VBE_DISPI_INDEX_VIRT_WIDTH] = self.regs[VBE_DISPI_INDEX_XRES];
                }
                false
            }
            VBE_DISPI_INDEX_YRES => {
                self.regs[VBE_DISPI_INDEX_YRES] = value.min(VBE_DISPI_MAX_YRES);
                false
            }
            VBE_DISPI_INDEX_BPP => {
                self.regs[VBE_DISPI_INDEX_BPP] = value.min(VBE_DISPI_MAX_BPP);
                false
            }
            VBE_DISPI_INDEX_ENABLE => {
                let was_enabled = (self.regs[VBE_DISPI_INDEX_ENABLE] & VBE_DISPI_ENABLED) != 0;
                let now_enabled = (value & VBE_DISPI_ENABLED) != 0;
                self.regs[VBE_DISPI_INDEX_ENABLE] = value;
                if !was_enabled && now_enabled {
                    self.regs[VBE_DISPI_INDEX_VIRT_WIDTH] = self.regs[VBE_DISPI_INDEX_XRES];
                    self.regs[VBE_DISPI_INDEX_X_OFFSET] = 0;
                    self.regs[VBE_DISPI_INDEX_Y_OFFSET] = 0;
                    self.regs[VBE_DISPI_INDEX_BANK] = 0;
                    let stride = self.bytes_per_line().max(1);
                    self.regs[VBE_DISPI_INDEX_VIRT_HEIGHT] =
                        (vram_bytes / stride).min(usize::from(u16::MAX)) as u16;
                    return (value & VBE_DISPI_NOCLEARMEM) == 0;
                }
                false
            }
            VBE_DISPI_INDEX_BANK => {
                let max_bank = (vram_bytes >> 16).saturating_sub(1);
                self.regs[VBE_DISPI_INDEX_BANK] =
                    (usize::from(value) & 0xFFFF).min(max_bank) as u16;
                false
            }
            VBE_DISPI_INDEX_VIRT_WIDTH => {
                self.regs[VBE_DISPI_INDEX_VIRT_WIDTH] = value.max(self.regs[VBE_DISPI_INDEX_XRES]);
                false
            }
            VBE_DISPI_INDEX_VIRT_HEIGHT | VBE_DISPI_INDEX_X_OFFSET | VBE_DISPI_INDEX_Y_OFFSET => {
                self.regs[idx] = value;
                false
            }
            VBE_DISPI_INDEX_VIDEO_MEMORY_64K => false, // read-only
            _ => false,
        }
    }

    pub fn bytes_per_line(&self) -> usize {
        let bpp = usize::from(self.regs[VBE_DISPI_INDEX_BPP]);
        let bytes_per_pixel = if bpp == 4 { 1 } else { bpp.div_ceil(8) }.max(1);
        let width =
            usize::from(self.regs[VBE_DISPI_INDEX_VIRT_WIDTH].max(self.regs[VBE_DISPI_INDEX_XRES]));
        width.saturating_mul(bytes_per_pixel)
    }

    pub fn visible_bytes(&self) -> usize {
        self.bytes_per_line()
            .saturating_mul(usize::from(self.regs[VBE_DISPI_INDEX_YRES]))
    }
}
