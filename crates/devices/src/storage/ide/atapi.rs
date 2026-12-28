//! ATAPI CD-ROM packet command engine (PIO and BMDMA, stateful SCSI sense,
//! MMC-3 TOC/MSF, event/status notification, and mode pages for Windows `cdrom.sys`).

use super::*;

// ---- SCSI / MMC packet opcodes (byte 0 of the 12-byte command packet) ----
pub(super) const SCSI_TEST_UNIT_READY: u8 = 0x00;
pub(super) const SCSI_REQUEST_SENSE: u8 = 0x03;
pub(super) const SCSI_INQUIRY: u8 = 0x12;
pub(super) const SCSI_MODE_SENSE_6: u8 = 0x1A;
pub(super) const SCSI_START_STOP_UNIT: u8 = 0x1B;
pub(super) const SCSI_PREVENT_ALLOW: u8 = 0x1E;
pub(super) const SCSI_READ_CAPACITY: u8 = 0x25;
pub(super) const SCSI_READ_10: u8 = 0x28;
pub(super) const SCSI_SEEK_10: u8 = 0x2B;
pub(super) const SCSI_READ_TOC: u8 = 0x43;
pub(super) const SCSI_GET_CONFIGURATION: u8 = 0x46;
pub(super) const SCSI_GET_EVENT_STATUS: u8 = 0x4A;
pub(super) const SCSI_READ_DISC_INFO: u8 = 0x51;
pub(super) const SCSI_MODE_SENSE_10: u8 = 0x5A;
pub(super) const SCSI_READ_12: u8 = 0xA8;
pub(super) const SCSI_MECHANISM_STATUS: u8 = 0xBD;

/// Encode a CD-ROM LBA as either 4-byte big-endian LBA or `[0, M, S, F]` MSF
/// (adding the 150-frame pregap per MMC-3).
fn encode_toc_addr(lba: u32, msf: bool) -> [u8; 4] {
    if !msf {
        return lba.to_be_bytes();
    }
    let frames = lba.saturating_add(150);
    let m = (frames / (75 * 60)).min(99) as u8;
    let s = ((frames / 75) % 60) as u8;
    let f = (frames % 75) as u8;
    [0, m, s, f]
}

/// MMC-3 Mode Page `0x2A` (CD/DVD Capabilities & Mechanical Status).
const MODE_PAGE_2A: [u8; 26] = [
    0x2A, 0x18, // Page code 0x2A, page length 24
    0x3B, 0x00, // CD-R/CD-RW/DVD-ROM read supported; write none
    0x70, 0x60, // Audio/multi-session/Mode 2 Form 1&2; lock supported
    0x29, 0x00, // Tray loading mechanism (1<<5), eject, lock
    0x02, 0xC2, // Max read speed (~706 KB/s, 4x)
    0x00, 0x02, // Number of volume levels
    0x08, 0x00, // Buffer size (2048 KiB)
    0x02, 0xC2, // Current read speed
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
];

impl IdeController {
    /// Build the 256-word IDENTIFY PACKET DEVICE block for the ATAPI CD-ROM.
    pub(super) fn start_atapi_identify(&mut self) {
        let mut words = [0u16; SECTOR_WORDS];
        // Word 0: ATAPI (10b<<14), CD-ROM (0x05<<8), removable (bit 7), 12-byte cmd.
        words[0] = 0x8580;
        put_ata_string(&mut words[10..20], "RAX-CDROM-00000001  ");
        put_ata_string(&mut words[23..27], "1.0     ");
        put_ata_string(
            &mut words[27..47],
            "RAX Virtual CD-ROM                      ",
        );
        // Word 49: LBA (bit 9) + DMA (bit 8) supported.
        words[49] = (1 << 9) | (1 << 8);
        words[50] = 0x4000;
        words[53] = 0x0006; // words 64-70 and 88 valid
        words[63] = 0x0007
            | if self.dma_mode_udma.is_none() {
                1u16 << (8 + self.dma_mode_mwdma.min(2))
            } else {
                0
            };
        words[64] = 0x0003; // PIO modes 3, 4
        words[65] = 120;
        words[66] = 120;
        words[67] = 120;
        words[68] = 120;
        words[80] = 0x003E; // ATA-1..ATA-5
        words[82] = (1 << 9) | (1 << 4); // DEVICE RESET + PACKET feature set
        words[83] = 1 << 14;
        words[84] = 1 << 14;
        words[85] = (1 << 9) | (1 << 4);
        words[86] = 0;
        words[87] = 1 << 14;
        words[88] = 0x003F | self.dma_mode_udma.map_or(0, |m| 1u16 << (8 + m.min(5)));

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
        self.atapi_in = false;
        self.transfer = Transfer::PioIn;
        self.error = 0;
        self.sector_count = 0x02; // C/D=0, IO=1 (data to host)
        self.status = (self.status & !(ST_BSY | ST_ERR)) | ST_DRDY | ST_DRQ | ST_DSC;
        self.raise_irq();
    }

    /// Begin a PACKET (`0xA0`) command: request the 12-byte command packet via PIO-out.
    pub(super) fn begin_packet(&mut self) {
        self.error = 0;
        self.packet = [0u8; 12];
        self.packet_dma = (self.features & 0x01) != 0;
        self.pending_dma = None;
        self.buf_pos = 0;
        self.buf_len = 12;
        self.awaiting_packet = true;
        self.transfer = Transfer::PioOut;
        // Interrupt reason: C/D=1 (command), IO=0 (from host).
        self.sector_count = 0x01;
        self.status = (self.status & !(ST_BSY | ST_ERR)) | ST_DRDY | ST_DRQ;
        // Per ATAPI, no interrupt is raised for the command-packet request.
    }

    /// Terminate an ATAPI command with SCSI CHECK CONDITION, recording sense key/ASC/ASCQ.
    pub(super) fn atapi_check_condition(&mut self, sense_key: u8, asc: u8, ascq: u8) {
        self.clear_atapi_transfer();
        self.transfer = Transfer::None;
        self.pending_dma = None;
        self.sense_key = sense_key & 0x0F;
        self.sense_asc = asc;
        self.sense_ascq = ascq;
        self.error = (self.sense_key << 4) | ERR_ABRT;
        self.sector_count = 0x03; // C/D=1, IO=1 (status/complete)
        self.status = (self.status & !(ST_BSY | ST_DRQ)) | ST_DRDY | ST_ERR | ST_DSC;
        self.raise_irq();
    }

    /// Execute the 12-byte SCSI command packet now in `self.packet` and stage its result.
    pub(super) fn execute_packet(&mut self) {
        self.awaiting_packet = false;
        self.transfer = Transfer::None;
        self.buf_pos = 0;
        self.buf_len = 0;
        let pkt = self.packet;
        let total_blocks = self
            .cdrom
            .as_ref()
            .map_or(0, |c| (c.len() / CD_BLOCK) as u64);

        match pkt[0] {
            SCSI_TEST_UNIT_READY | SCSI_START_STOP_UNIT | SCSI_PREVENT_ALLOW | SCSI_SEEK_10 => {
                if total_blocks == 0 && pkt[0] == SCSI_TEST_UNIT_READY {
                    self.atapi_check_condition(0x02, 0x3A, 0x00); // NOT READY / MEDIUM NOT PRESENT
                } else {
                    self.atapi_complete_ok();
                }
            }
            SCSI_REQUEST_SENSE => {
                let alloc = pkt[4] as usize;
                let mut sense = vec![0u8; 18];
                sense[0] = 0x70; // current error, fixed format
                sense[2] = self.sense_key & 0x0F;
                sense[7] = 10; // additional sense length
                sense[12] = self.sense_asc;
                sense[13] = self.sense_ascq;
                // Reading sense clears the latched condition per SPC-3.
                self.sense_key = 0;
                self.sense_asc = 0;
                self.sense_ascq = 0;
                sense.truncate(alloc.min(18));
                self.atapi_start_data(sense);
            }
            SCSI_INQUIRY => {
                let alloc = pkt[4] as usize;
                let mut inq = vec![0u8; 36];
                inq[0] = 0x05; // peripheral device type: CD-ROM
                inq[1] = 0x80; // RMB: removable medium
                inq[2] = 0x00; // version
                inq[3] = 0x21; // response data format (2) + ATAPI
                inq[4] = 31; // additional length
                inq[8..16].copy_from_slice(b"RAX     ");
                inq[16..32].copy_from_slice(b"Virtual CD-ROM  ");
                inq[32..36].copy_from_slice(b"1.0 ");
                let n = if alloc == 0 { 36 } else { alloc.min(36) };
                inq.truncate(n);
                self.atapi_start_data(inq);
            }
            SCSI_READ_CAPACITY => {
                if total_blocks == 0 {
                    self.atapi_check_condition(0x02, 0x3A, 0x00);
                    return;
                }
                let last = total_blocks.saturating_sub(1) as u32;
                let mut cap = vec![0u8; 8];
                cap[0..4].copy_from_slice(&last.to_be_bytes());
                cap[4..8].copy_from_slice(&(CD_BLOCK as u32).to_be_bytes());
                self.atapi_start_data(cap);
            }
            SCSI_READ_10 => {
                let lba = u32::from_be_bytes([pkt[2], pkt[3], pkt[4], pkt[5]]) as u64;
                let len = u16::from_be_bytes([pkt[7], pkt[8]]) as u64;
                self.atapi_read(lba, len, total_blocks);
            }
            SCSI_READ_12 => {
                let lba = u32::from_be_bytes([pkt[2], pkt[3], pkt[4], pkt[5]]) as u64;
                let len = u32::from_be_bytes([pkt[6], pkt[7], pkt[8], pkt[9]]) as u64;
                self.atapi_read(lba, len, total_blocks);
            }
            SCSI_READ_TOC => self.atapi_read_toc(pkt, total_blocks),
            SCSI_MODE_SENSE_6 => {
                let page = pkt[2] & 0x3F;
                let alloc = pkt[4] as usize;
                let mut data = vec![0u8, 0x70, 0x00, 0x00]; // medium type 0x70 (CD-ROM data)
                if page == 0x2A || page == 0x3F {
                    data.extend_from_slice(&MODE_PAGE_2A);
                }
                data[0] = (data.len() - 1) as u8;
                let n = if alloc == 0 {
                    data.len()
                } else {
                    alloc.min(data.len())
                };
                data.truncate(n);
                self.atapi_start_data(data);
            }
            SCSI_MODE_SENSE_10 => {
                let page = pkt[2] & 0x3F;
                let alloc = u16::from_be_bytes([pkt[7], pkt[8]]) as usize;
                let mut data = vec![0u8, 0x00, 0x70, 0x00, 0x00, 0x00, 0x00, 0x00];
                if page == 0x2A || page == 0x3F {
                    data.extend_from_slice(&MODE_PAGE_2A);
                }
                let l = (data.len() - 2) as u16;
                data[0..2].copy_from_slice(&l.to_be_bytes());
                let n = if alloc == 0 {
                    data.len()
                } else {
                    alloc.min(data.len())
                };
                data.truncate(n);
                self.atapi_start_data(data);
            }
            SCSI_GET_EVENT_STATUS => {
                let polled = (pkt[1] & 0x01) != 0;
                if !polled {
                    // Asynchronous notification is unsupported per MMC-3.
                    self.atapi_check_condition(0x05, 0x24, 0x00);
                    return;
                }
                let req_classes = pkt[4];
                let alloc = u16::from_be_bytes([pkt[7], pkt[8]]) as usize;
                let mut data = if (req_classes & 0x10) != 0 {
                    // Media event class (4): No Change (0x00), Media Present (0x02).
                    let media_status = if total_blocks > 0 { 0x02 } else { 0x00 };
                    vec![0x00, 0x06, 0x04, 0x10, 0x00, media_status, 0x00, 0x00]
                } else {
                    // NEA = 1 (bit 7), supported event class mask = Media (0x10).
                    vec![0x00, 0x02, 0x80, 0x10]
                };
                if alloc > 0 {
                    data.truncate(alloc.min(data.len()));
                }
                self.atapi_start_data(data);
            }
            SCSI_GET_CONFIGURATION => {
                let alloc = u16::from_be_bytes([pkt[7], pkt[8]]) as usize;
                // Feature header (8 B) + Profile List (0x0000, 8 B): current profile = CD-ROM (0x0008).
                let mut data = vec![
                    0x00, 0x00, 0x00, 0x0C, // Data length (12 bytes following)
                    0x00, 0x00, // Reserved
                    0x00, 0x08, // Current Profile: CD-ROM (0x0008)
                    0x00, 0x00, 0x03, 0x04, // Feature 0x0000 (Profile List), current, len 4
                    0x00, 0x08, 0x01, 0x00, // Profile 0x0008 (CD-ROM), currentP=1
                ];
                if alloc > 0 {
                    data.truncate(alloc.min(data.len()));
                }
                self.atapi_start_data(data);
            }
            SCSI_READ_DISC_INFO => {
                let alloc = u16::from_be_bytes([pkt[7], pkt[8]]) as usize;
                let mut data = vec![0u8; 34];
                data[0..2].copy_from_slice(&32u16.to_be_bytes());
                data[2] = 0x0E; // Complete disc, complete last session
                data[3] = 0x01; // First track
                data[4] = 0x01; // Number of sessions (LSB)
                data[5] = 0x01; // First track in last session (LSB)
                data[6] = 0x01; // Last track in last session (LSB)
                if alloc > 0 {
                    data.truncate(alloc.min(data.len()));
                }
                self.atapi_start_data(data);
            }
            SCSI_MECHANISM_STATUS => {
                let alloc = u16::from_be_bytes([pkt[8], pkt[9]]) as usize;
                let data = vec![0u8; alloc.min(8)];
                if data.is_empty() {
                    self.atapi_complete_ok();
                } else {
                    self.atapi_start_data(data);
                }
            }
            _ => {
                // Unknown SCSI opcode -> CHECK CONDITION (ILLEGAL REQUEST / INVALID COMMAND).
                self.atapi_check_condition(0x05, 0x20, 0x00);
            }
        }
    }

    /// MMC-3 `READ TOC/PMA/ATIP` (`0x43`) supporting formats 0, 1, and 2, MSF/LBA
    /// encoding, and `total_blocks` lead-out address.
    fn atapi_read_toc(&mut self, pkt: [u8; 12], total_blocks: u64) {
        if total_blocks == 0 {
            self.atapi_check_condition(0x02, 0x3A, 0x00);
            return;
        }
        let msf = (pkt[1] & 0x02) != 0;
        let mut format = pkt[2] & 0x0F;
        if format == 0 {
            format = (pkt[9] >> 6) & 0x03;
        }
        let start_track = pkt[6];
        let alloc = u16::from_be_bytes([pkt[7], pkt[8]]) as usize;
        let leadout = total_blocks as u32;

        let mut toc = match format {
            0 => {
                // Standard formatted TOC.
                if start_track > 1 && start_track != 0xAA {
                    self.atapi_check_condition(0x05, 0x24, 0x00);
                    return;
                }
                let mut buf = Vec::with_capacity(20);
                buf.extend_from_slice(&[0x00, 0x00, 0x01, 0x01]);
                if start_track <= 1 {
                    let t1 = encode_toc_addr(0, msf);
                    buf.extend_from_slice(&[0x00, 0x14, 0x01, 0x00, t1[0], t1[1], t1[2], t1[3]]);
                }
                let lo = encode_toc_addr(leadout, msf);
                buf.extend_from_slice(&[0x00, 0x14, 0xAA, 0x00, lo[0], lo[1], lo[2], lo[3]]);
                let len = (buf.len() - 2) as u16;
                buf[0..2].copy_from_slice(&len.to_be_bytes());
                buf
            }
            1 => {
                // Multi-session info (1 session starting at track 1, LBA 0).
                let t1 = encode_toc_addr(0, msf);
                vec![
                    0x00, 0x0A, 0x01, 0x01, 0x00, 0x14, 0x01, 0x00, t1[0], t1[1], t1[2], t1[3],
                ]
            }
            2 => {
                // Raw TOC (session 1: points 0xA0, 0xA1, 0xA2 lead-out, 0x01 track 1).
                let lo = encode_toc_addr(leadout, true);
                let t1 = encode_toc_addr(0, true);
                vec![
                    0x00, 0x2E, 0x01, 0x01, // length 46, first/last session 1
                    0x01, 0x14, 0x00, 0xA0, 0x00, 0x00, 0x00, 0x00, 0x01, 0x00,
                    0x00, // first track=1
                    0x01, 0x14, 0x00, 0xA1, 0x00, 0x00, 0x00, 0x00, 0x01, 0x00,
                    0x00, // last track=1
                    0x01, 0x14, 0x00, 0xA2, 0x00, 0x00, 0x00, 0x00, lo[1], lo[2],
                    lo[3], // lead-out
                    0x01, 0x14, 0x00, 0x01, 0x00, 0x00, 0x00, 0x00, t1[1], t1[2],
                    t1[3], // track 1
                ]
            }
            _ => {
                self.atapi_check_condition(0x05, 0x24, 0x00);
                return;
            }
        };

        let n = if alloc == 0 {
            toc.len()
        } else {
            alloc.min(toc.len())
        };
        toc.truncate(n);
        self.atapi_start_data(toc);
    }

    /// READ(10)/READ(12): stage `len` 2048-byte blocks from `lba` of the medium.
    pub(super) fn atapi_read(&mut self, lba: u64, len: u64, total_blocks: u64) {
        if len == 0 {
            self.atapi_complete_ok();
            return;
        }
        if lba.saturating_add(len) > total_blocks {
            // ILLEGAL REQUEST / LBA OUT OF RANGE (ASC = 0x21, ASCQ = 0x00).
            self.atapi_check_condition(0x05, 0x21, 0x00);
            return;
        }
        let start = (lba as usize) * CD_BLOCK;
        let bytes = (len as usize) * CD_BLOCK;
        if self.packet_dma {
            self.atapi_data.clear();
            self.atapi_pos = 0;
            self.atapi_media_offset = start;
            self.atapi_media_remaining = bytes;
            self.atapi_in = false;
            self.error = 0;
            self.pending_dma = Some(PendingIdeDma::AtapiRead {
                media_offset: start,
                bytes,
            });
            self.sector_count = 0x02;
            self.status = (self.status & !(ST_BSY | ST_ERR)) | ST_DRDY | ST_DRQ | ST_DSC;
            return;
        }
        self.atapi_start_media_read(start, bytes);
    }

    /// Complete an ATAPI command that returns no data (status only).
    pub(super) fn atapi_complete_ok(&mut self) {
        self.transfer = Transfer::None;
        self.clear_atapi_transfer();
        self.pending_dma = None;
        self.error = 0;
        self.sector_count = 0x03; // C/D=1, IO=1 (command complete)
        self.status = (self.status & !(ST_BSY | ST_DRQ | ST_ERR)) | ST_DRDY | ST_DSC;
        self.raise_irq();
    }

    /// Begin a data-in phase returning `data` to the host via either BMDMA
    /// (when `Features[0] = 1`) or chunked PIO-in.
    pub(super) fn atapi_start_data(&mut self, data: Vec<u8>) {
        if data.is_empty() {
            self.atapi_complete_ok();
            return;
        }
        if self.packet_dma {
            self.atapi_media_offset = 0;
            self.atapi_media_remaining = 0;
            self.atapi_data.clear();
            self.atapi_pos = 0;
            self.atapi_in = false;
            self.error = 0;
            self.pending_dma = Some(PendingIdeDma::AtapiBuffer { data });
            self.sector_count = 0x02;
            self.status = (self.status & !(ST_BSY | ST_ERR)) | ST_DRDY | ST_DRQ | ST_DSC;
            return;
        }
        self.atapi_media_offset = 0;
        self.atapi_media_remaining = 0;
        self.atapi_data = data;
        self.atapi_pos = 0;
        self.atapi_in = true;
        self.error = 0;
        self.stage_atapi_chunk();
    }

    pub(super) fn atapi_start_media_read(&mut self, start: usize, bytes: usize) {
        if bytes == 0 {
            self.atapi_complete_ok();
            return;
        }
        self.atapi_data.clear();
        self.atapi_pos = 0;
        self.atapi_media_offset = start;
        self.atapi_media_remaining = bytes;
        self.atapi_in = true;
        self.error = 0;
        self.stage_atapi_chunk();
    }

    /// Stage the next DRQ block into the PIO transfer buffer.
    pub(super) fn stage_atapi_chunk(&mut self) {
        let remaining = if self.atapi_media_remaining != 0 {
            self.atapi_media_remaining
        } else {
            self.atapi_data.len() - self.atapi_pos
        };
        let mut limit = ((self.lba_high & 0xFF) as usize) << 8 | (self.lba_mid & 0xFF) as usize;
        if limit == 0 {
            limit = 0xFFFE;
        }
        let mut chunk = remaining.min(limit);
        if chunk % 2 != 0 && chunk < remaining {
            chunk -= 1; // keep DRQ blocks word-aligned
        }
        if chunk == 0 {
            chunk = remaining;
        }
        if self.buffer.len() < chunk {
            self.buffer.resize(chunk, 0);
        }
        if self.atapi_media_remaining != 0 {
            let cdrom = self.cdrom.as_ref().expect("ATAPI READ requires a CD-ROM");
            let end = self.atapi_media_offset + chunk;
            self.buffer[..chunk].copy_from_slice(&cdrom[self.atapi_media_offset..end]);
        } else {
            self.buffer[..chunk]
                .copy_from_slice(&self.atapi_data[self.atapi_pos..self.atapi_pos + chunk]);
        }
        self.buf_pos = 0;
        self.buf_len = chunk;
        self.lba_mid = (chunk & 0xFF) as u16;
        self.lba_high = ((chunk >> 8) & 0xFF) as u16;
        self.sector_count = 0x02; // C/D=0, IO=1 (data to host)
        self.transfer = Transfer::PioIn;
        self.status = (self.status & !(ST_BSY | ST_ERR)) | ST_DRDY | ST_DRQ | ST_DSC;
        self.raise_irq();
    }

    /// Advance to the next ATAPI DRQ block (or complete the transfer).
    pub(super) fn atapi_in_block_complete(&mut self) {
        if self.atapi_media_remaining != 0 {
            self.atapi_media_offset += self.buf_len;
            self.atapi_media_remaining -= self.buf_len;
            if self.atapi_media_remaining != 0 {
                self.stage_atapi_chunk();
                return;
            }
        } else {
            self.atapi_pos += self.buf_len;
            if self.atapi_pos < self.atapi_data.len() {
                self.stage_atapi_chunk();
                return;
            }
        }
        self.atapi_complete_ok();
    }
}
