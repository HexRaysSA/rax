//! ATA (fixed-disk) command handlers: PIO, LBA28/LBA48, DMA staging, and IDENTIFY.

use super::*;

impl IdeController {
    /// Load one sector at `self.current_lba` into the transfer buffer.
    /// Returns false (and aborts) if the LBA is out of range.
    pub(super) fn load_sector_into_buffer(&mut self) -> bool {
        let lba = self.current_lba;
        let cap = self.capacity_sectors();
        if lba >= cap {
            self.abort(ERR_IDNF);
            return false;
        }
        let start = (lba as usize) * SECTOR_SIZE;
        self.buffer[..SECTOR_SIZE].copy_from_slice(&self.disk[start..start + SECTOR_SIZE]);
        self.buf_pos = 0;
        self.buf_len = SECTOR_SIZE;
        true
    }

    /// Flush the just-filled transfer buffer to `self.current_lba` (and host file if RW).
    /// Returns false (and aborts) if the LBA is out of range or read-only.
    pub(super) fn flush_buffer_to_sector(&mut self) -> bool {
        let lba = self.current_lba;
        let cap = self.capacity_sectors();
        if lba >= cap {
            self.abort(ERR_IDNF);
            return false;
        }
        if self.disk_read_only {
            self.abort(0);
            return false;
        }
        let start = (lba as usize) * SECTOR_SIZE;
        let sector = self.buffer[..SECTOR_SIZE].to_vec();
        if !self.write_disk_range(start, &sector) {
            self.abort(0);
            return false;
        }
        true
    }

    /// Begin a multi-sector ATA PIO READ command.
    pub(super) fn start_read(&mut self, lba48: bool) {
        if !self.master_selected() {
            self.abort(0);
            return;
        }
        let lba = self.compute_lba(lba48);
        let count = self.requested_sectors(lba48);
        if lba >= self.capacity_sectors() {
            self.current_lba = lba;
            self.abort(ERR_IDNF);
            return;
        }
        self.lba48 = lba48;
        self.current_lba = lba;
        self.sectors_left = count;
        self.error = 0;
        self.status &= !ST_ERR;
        if !self.load_sector_into_buffer() {
            return;
        }
        self.transfer = Transfer::PioIn;
        self.status = (self.status & !ST_BSY) | ST_DRDY | ST_DRQ | ST_DSC;
        self.raise_irq();
    }

    /// Begin a multi-sector ATA PIO WRITE command.
    pub(super) fn start_write(&mut self, lba48: bool) {
        if !self.master_selected() || self.disk_read_only {
            self.abort(0);
            return;
        }
        let lba = self.compute_lba(lba48);
        let count = self.requested_sectors(lba48);
        if lba >= self.capacity_sectors() {
            self.current_lba = lba;
            self.abort(ERR_IDNF);
            return;
        }
        self.lba48 = lba48;
        self.current_lba = lba;
        self.sectors_left = count;
        self.error = 0;
        self.status &= !ST_ERR;
        self.buf_pos = 0;
        self.buf_len = SECTOR_SIZE;
        self.transfer = Transfer::PioOut;
        self.status = (self.status & !ST_BSY) | ST_DRDY | ST_DRQ | ST_DSC;
    }

    /// Stage an ATA READ DMA (`0xC8`/`0xC9`/`0x25`) or WRITE DMA (`0xCA`/`0xCB`/`0x35`)
    /// transfer for PIIX3 BMDMA BAR4 execution.
    pub(super) fn start_dma(&mut self, is_write: bool, lba48: bool) {
        if !self.master_selected() || (is_write && self.disk_read_only) {
            self.abort(0);
            return;
        }
        let lba = self.compute_lba(lba48);
        let count = self.requested_sectors(lba48);
        let cap = self.capacity_sectors();
        if lba >= cap || lba.saturating_add(u64::from(count)) > cap {
            self.current_lba = lba;
            self.abort(ERR_IDNF);
            return;
        }
        self.lba48 = lba48;
        self.current_lba = lba;
        self.sectors_left = count;
        self.transfer = Transfer::None;
        self.error = 0;
        self.pending_dma = Some(if is_write {
            PendingIdeDma::AtaWrite {
                lba,
                sectors: count,
            }
        } else {
            PendingIdeDma::AtaRead {
                lba,
                sectors: count,
            }
        });
        // Ready for BMDMA Start; clear ERR/BSY and assert DRQ+DRDY+DSC.
        self.status = (self.status & !(ST_BSY | ST_ERR)) | ST_DRDY | ST_DRQ | ST_DSC;
    }

    /// Handle ATA `SET FEATURES` (`0xEF`), updating active DMA mode when `0x03`.
    pub(super) fn handle_set_features(&mut self) {
        if !self.master_selected() {
            self.abort(0);
            return;
        }
        if self.features == 0x03 {
            let mode = (self.sector_count & 0xFF) as u8;
            if (0x20..=0x22).contains(&mode) {
                self.dma_mode_mwdma = mode - 0x20;
                self.dma_mode_udma = None;
            } else if (0x40..=0x45).contains(&mode) {
                self.dma_mode_udma = Some(mode - 0x40);
            }
        }
        self.status = (self.status & !(ST_BSY | ST_DRQ)) | ST_DRDY | ST_DSC;
        self.raise_irq();
    }

    /// Handle `READ NATIVE MAX ADDRESS` (`0xF8`) and `READ NATIVE MAX ADDRESS EXT` (`0x27`).
    pub(super) fn handle_read_native_max(&mut self, lba48: bool) {
        if !self.master_selected() {
            self.abort(0);
            return;
        }
        let max_lba = self.capacity_sectors().saturating_sub(1);
        if lba48 {
            self.lba_low = (((max_lba >> 24) & 0xFF) << 8) as u16 | (max_lba & 0xFF) as u16;
            self.lba_mid = (((max_lba >> 32) & 0xFF) << 8) as u16 | ((max_lba >> 8) & 0xFF) as u16;
            self.lba_high =
                (((max_lba >> 40) & 0xFF) << 8) as u16 | ((max_lba >> 16) & 0xFF) as u16;
        } else {
            let capped = max_lba.min(0x0FFF_FFFF);
            self.lba_low = (capped & 0xFF) as u16;
            self.lba_mid = ((capped >> 8) & 0xFF) as u16;
            self.lba_high = ((capped >> 16) & 0xFF) as u16;
            self.drive_head = (self.drive_head & !0x0F) | (((capped >> 24) & 0x0F) as u8);
        }
        self.status = (self.status & !(ST_BSY | ST_DRQ | ST_ERR)) | ST_DRDY | ST_DSC;
        self.raise_irq();
    }

    /// Build the 256-word IDENTIFY DEVICE block into the transfer buffer.
    pub(super) fn start_identify(&mut self) {
        if !self.master_selected() {
            self.abort(0);
            return;
        }
        let mut words = [0u16; SECTOR_WORDS];

        let total = self.capacity_sectors();
        let lba28 = total.min(0x0FFF_FFFF) as u32;

        // Word 0: fixed (non-removable) ATA disk.
        words[0] = 0x0040;
        let cyls = (total / (16 * 63)).clamp(1, 16383) as u16;
        words[1] = cyls;
        words[3] = 16;
        words[6] = 63;

        put_ata_string(&mut words[10..20], "RAX-IDE-0000000001  ");
        put_ata_string(&mut words[23..27], "1.0     ");
        put_ata_string(
            &mut words[27..47],
            "RAX Virtual ATA Disk                    ",
        );

        words[47] = 0x8000 | 16;
        // Word 49: LBA (bit 9) + DMA (bit 8) supported.
        words[49] = (1 << 9) | (1 << 8);
        words[50] = 0x4000;
        words[51] = 0x0200;
        words[53] = 0x0007;
        words[54] = cyls;
        words[55] = 16;
        words[56] = 63;
        let chs_cap = u32::from(cyls) * 16 * 63;
        words[57] = (chs_cap & 0xFFFF) as u16;
        words[58] = (chs_cap >> 16) as u16;
        if self.multiple_sectors != 0 {
            words[59] = 0x0100 | u16::from(self.multiple_sectors);
        }
        words[60] = (lba28 & 0xFFFF) as u16;
        words[61] = (lba28 >> 16) as u16;
        // Word 63: MWDMA modes 0..2 supported; active bit set if UDMA not selected.
        words[63] = 0x0007
            | if self.dma_mode_udma.is_none() {
                1u16 << (8 + self.dma_mode_mwdma.min(2))
            } else {
                0
            };
        words[64] = 0x0003; // PIO modes 3 & 4
        words[65] = 120;
        words[66] = 120;
        words[67] = 120;
        words[68] = 120;
        words[80] = 0x00F0; // ATA-4 .. ATA-7
        words[81] = 0x0000;
        words[82] = (1 << 14) | (1 << 12) | (1 << 5); // NOP + write cache + volatile WC
        words[83] = (1 << 14) | (1 << 13) | (1 << 12) | (1 << 10); // FLUSH_EXT + FLUSH + LBA48
        words[84] = 1 << 14;
        words[85] = (1 << 14) | (1 << 12) | (1 << 5);
        words[86] = (1 << 13) | (1 << 12) | (1 << 10);
        words[87] = 1 << 14;
        // Word 88: UDMA modes 0..5 supported + active mode if selected.
        words[88] = 0x003F | self.dma_mode_udma.map_or(0, |m| 1u16 << (8 + m.min(5)));
        words[100] = (total & 0xFFFF) as u16;
        words[101] = ((total >> 16) & 0xFFFF) as u16;
        words[102] = ((total >> 32) & 0xFFFF) as u16;
        words[103] = ((total >> 48) & 0xFFFF) as u16;

        if self.buffer.len() < SECTOR_SIZE {
            self.buffer.resize(SECTOR_SIZE, 0);
        }
        for (i, w) in words.iter().enumerate() {
            let b = w.to_le_bytes();
            self.buffer[i * 2] = b[0];
            self.buffer[i * 2 + 1] = b[1];
        }
        self.buf_pos = 0;
        self.buf_len = SECTOR_SIZE;
        self.sectors_left = 0;
        self.transfer = Transfer::PioIn;
        self.error = 0;
        self.status = (self.status & !(ST_BSY | ST_ERR)) | ST_DRDY | ST_DRQ | ST_DSC;
        self.raise_irq();
    }
}
