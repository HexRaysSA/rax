//! Legacy VGA `0xA0000..0xBFFFF` memory aperture addressing: VBE banked,
//! Chain-4 linear, Odd/Even alphanumeric text, and full 4-plane latch/ALU modes.

use super::{VGA_MEM_BASE, VGA_MEM_END, Vga};

/// Expand bit `plane` of `val` into `0x00` or `0xFF`.
#[inline]
fn expand_bit(val: u8, plane: usize) -> u8 {
    if ((val >> plane) & 1) != 0 {
        0xFF
    } else {
        0x00
    }
}

/// Apply Graphics Controller register 3 ALU function to `(src, latch)`.
#[inline]
fn apply_alu(op: u8, src: u8, latch: u8) -> u8 {
    match op & 0x03 {
        0 => src,
        1 => src & latch,
        2 => src | latch,
        _ => src ^ latch,
    }
}

impl Vga {
    /// Decode legacy `0xA0000..0xBFFFF` memory map select (`GC[6]` bits [3:2]).
    fn decode_vga_window(&self, addr: u64) -> Option<usize> {
        let map_sel = (self.gc_regs[6] >> 2) & 0x03;
        match map_sel {
            0 => (VGA_MEM_BASE..VGA_MEM_END)
                .contains(&addr)
                .then(|| (addr - VGA_MEM_BASE) as usize),
            1 => (0xA_0000..0xB_0000)
                .contains(&addr)
                .then(|| (addr - 0xA_0000) as usize),
            2 => (0xB_0000..0xB_8000)
                .contains(&addr)
                .then(|| (addr - 0xB_0000) as usize),
            _ => (0xB_8000..0xC_0000)
                .contains(&addr)
                .then(|| (addr - 0xB_8000) as usize),
        }
    }

    pub(super) fn read_aperture_byte(&mut self, addr: u64) -> u8 {
        if !self.stdvga_mode {
            return if (VGA_MEM_BASE..VGA_MEM_END).contains(&addr) {
                self.vram[(addr - VGA_MEM_BASE) as usize]
            } else {
                0xFF
            };
        }

        // Bochs VBE banked window at 0xA0000..0xAFFFF.
        if self.vbe.is_enabled() {
            if (0xA_0000..0xB_0000).contains(&addr) {
                let off = self
                    .vbe
                    .bank()
                    .saturating_mul(0x1_0000)
                    .saturating_add((addr - 0xA_0000) as usize);
                return self.vram.get(off).copied().unwrap_or(0xFF);
            }
            return 0xFF;
        }

        let Some(offset) = self.decode_vga_window(addr) else {
            return 0xFF;
        };

        // Chain-4 mode (SEQ[4] bit 3): linear byte addressing into first 64 KiB.
        if (self.seq_regs[4] & 0x08) != 0 {
            return self.vram.get(offset & 0xFFFF).copied().unwrap_or(0xFF);
        }

        // Odd/Even mode (GC[6] bit 0 == 0 alpha text OR SEQ[4] bit 2 == 0).
        if (self.gc_regs[6] & 0x01) == 0 && (self.seq_regs[4] & 0x04) == 0 {
            let plane_addr = (offset >> 1) & 0xFFFF;
            let plane = offset & 1;
            return self
                .vram
                .get(plane_addr * 4 + plane)
                .copied()
                .unwrap_or(0xFF);
        }

        // Planar mode: latch all 4 planes at `plane_addr`.
        let plane_addr = offset & 0xFFFF;
        let base = plane_addr * 4;
        if base + 4 > self.vram.len() {
            return 0xFF;
        }
        for p in 0..4 {
            self.latch[p] = self.vram[base + p];
        }

        let read_mode = (self.gc_regs[5] >> 3) & 1;
        if read_mode == 0 {
            let plane = (self.gc_regs[4] & 0x03) as usize;
            self.latch[plane]
        } else {
            // Read Mode 1: color compare against GC[2] masked by GC[7].
            let color_cmp = self.gc_regs[2];
            let color_dont_care = self.gc_regs[7];
            let mut result = 0xFFu8;
            for p in 0..4 {
                if ((color_dont_care >> p) & 1) != 0 {
                    let expected = expand_bit(color_cmp, p);
                    result &= !(self.latch[p] ^ expected);
                }
            }
            result
        }
    }

    pub(super) fn write_aperture_byte(&mut self, addr: u64, value: u8) {
        if !self.stdvga_mode {
            if (VGA_MEM_BASE..VGA_MEM_END).contains(&addr) {
                self.vram[(addr - VGA_MEM_BASE) as usize] = value;
            }
            return;
        }

        // Bochs VBE banked window at 0xA0000..0xAFFFF.
        if self.vbe.is_enabled() {
            if (0xA_0000..0xB_0000).contains(&addr) {
                let off = self
                    .vbe
                    .bank()
                    .saturating_mul(0x1_0000)
                    .saturating_add((addr - 0xA_0000) as usize);
                if let Some(slot) = self.vram.get_mut(off) {
                    *slot = value;
                }
            }
            return;
        }

        let Some(offset) = self.decode_vga_window(addr) else {
            return;
        };

        // Chain-4 mode (SEQ[4] bit 3): linear byte write into selected plane.
        if (self.seq_regs[4] & 0x08) != 0 {
            let plane = offset & 3;
            if (self.seq_regs[2] & (1 << plane)) != 0 {
                if let Some(slot) = self.vram.get_mut(offset & 0xFFFF) {
                    *slot = value;
                }
            }
            return;
        }

        // Odd/Even text mode: even offset -> plane 0, odd offset -> plane 1.
        if (self.gc_regs[6] & 0x01) == 0 && (self.seq_regs[4] & 0x04) == 0 {
            let plane_addr = (offset >> 1) & 0xFFFF;
            let plane = offset & 1;
            if (self.seq_regs[2] & (1 << plane)) != 0 {
                if let Some(slot) = self.vram.get_mut(plane_addr * 4 + plane) {
                    *slot = value;
                }
            }
            return;
        }

        // Full 4-plane VGA Write Modes 0..=3.
        let plane_addr = offset & 0xFFFF;
        let base = plane_addr * 4;
        if base + 4 > self.vram.len() {
            return;
        }

        let map_mask = self.seq_regs[2] & 0x0F;
        let write_mode = self.gc_regs[5] & 0x03;
        let rotate = self.gc_regs[3] & 0x07;
        let alu_op = (self.gc_regs[3] >> 3) & 0x03;
        let bit_mask = self.gc_regs[8];
        let set_reset = self.gc_regs[0];
        let enable_sr = self.gc_regs[1];

        let rotated = value.rotate_right(u32::from(rotate));

        for p in 0..4 {
            if (map_mask & (1 << p)) == 0 {
                continue;
            }
            let latch_byte = self.latch[p];
            let new_byte = match write_mode {
                0 => {
                    let src = if ((enable_sr >> p) & 1) != 0 {
                        expand_bit(set_reset, p)
                    } else {
                        rotated
                    };
                    let alu = apply_alu(alu_op, src, latch_byte);
                    (alu & bit_mask) | (latch_byte & !bit_mask)
                }
                1 => latch_byte,
                2 => {
                    let src = expand_bit(value, p);
                    let alu = apply_alu(alu_op, src, latch_byte);
                    (alu & bit_mask) | (latch_byte & !bit_mask)
                }
                _ => {
                    let mask = rotated & bit_mask;
                    let src = expand_bit(set_reset, p);
                    (src & mask) | (latch_byte & !mask)
                }
            };
            self.vram[base + p] = new_byte;
        }
    }
}
