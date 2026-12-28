//! Legacy IDE/ATA/ATAPI (PIIX3-style) disk and CD-ROM controller.
//!
//! Supports primary (`0x1F0`/`0x3F6`, IRQ 14) and secondary (`0x170`/`0x376`,
//! IRQ 15) channels, LBA28/LBA48 PIO and PIIX3 Bus Master DMA (`bmdma`),
//! host-backed persistent raw disks via [`BlockImage`], and ATAPI CD-ROM media.

mod ata;
mod atapi;
pub mod bmdma;
// Private PC checkpoint wire layout; changing fields requires a new PC image tag.
mod checkpoint;

use std::io::{Seek, SeekFrom, Write};
use std::sync::{Arc, Mutex};

use crate::bus::IoDevice;
use crate::storage::image::BlockImage;

pub use bmdma::{BmdmaChannelState, Piix3IdeBmdma};

/// Logical sector size in bytes.
pub const SECTOR_SIZE: usize = 512;
/// Words per sector (PIO data port is 16-bit).
pub(super) const SECTOR_WORDS: usize = SECTOR_SIZE / 2;
/// CD/DVD logical block size in bytes (ATAPI medium).
pub(super) const CD_BLOCK: usize = 2048;

// ---- Status register bits (0x1F7 read / 0x3F6 alt-status) ----
pub(super) const ST_ERR: u8 = 0x01; // Error
pub(super) const ST_DSC: u8 = 0x10; // Drive Seek Complete (a.k.a. service)
#[allow(dead_code)]
pub(super) const ST_DF: u8 = 0x20; // Device Fault
pub(super) const ST_DRDY: u8 = 0x40; // Device Ready
pub(super) const ST_BSY: u8 = 0x80; // Busy
pub(super) const ST_DRQ: u8 = 0x08; // Data Request (buffer ready for transfer)

// ---- Error register bits (0x1F1 read) ----
pub(super) const ERR_ABRT: u8 = 0x04; // Command aborted
pub(super) const ERR_IDNF: u8 = 0x10; // ID (sector) not found

// ---- Device Control register bits (0x3F6 write) ----
pub(super) const DC_NIEN: u8 = 0x02; // Interrupt disable (when set)
pub(super) const DC_SRST: u8 = 0x04; // Software reset (when set)

// ---- Drive/Head register bits (0x1F6) ----
pub(super) const DH_LBA: u8 = 0x40; // LBA addressing mode (vs CHS)
pub(super) const DH_DEV: u8 = 0x10; // Drive select (0 = master, 1 = slave)

// ---- ATA commands ----
const CMD_NOP: u8 = 0x00;
const CMD_DEVICE_RESET: u8 = 0x08;
const CMD_READ_SECTORS: u8 = 0x20;
const CMD_READ_SECTORS_NR: u8 = 0x21;
const CMD_READ_SECTORS_EXT: u8 = 0x24;
const CMD_READ_DMA_EXT: u8 = 0x25;
const CMD_READ_NATIVE_MAX_EXT: u8 = 0x27;
const CMD_WRITE_SECTORS: u8 = 0x30;
const CMD_WRITE_SECTORS_NR: u8 = 0x31;
const CMD_WRITE_SECTORS_EXT: u8 = 0x34;
const CMD_WRITE_DMA_EXT: u8 = 0x35;
const CMD_VERIFY: u8 = 0x40;
const CMD_VERIFY_NR: u8 = 0x41;
const CMD_VERIFY_EXT: u8 = 0x42;
const CMD_INIT_PARAMS: u8 = 0x91;
const CMD_PACKET: u8 = 0xA0;
const CMD_IDENTIFY_PACKET: u8 = 0xA1;
const CMD_READ_MULTIPLE: u8 = 0xC4;
const CMD_WRITE_MULTIPLE: u8 = 0xC5;
const CMD_SET_MULTIPLE: u8 = 0xC6;
const CMD_READ_DMA: u8 = 0xC8;
const CMD_READ_DMA_NR: u8 = 0xC9;
const CMD_WRITE_DMA: u8 = 0xCA;
const CMD_WRITE_DMA_NR: u8 = 0xCB;
const CMD_STANDBY_IMMEDIATE: u8 = 0xE0;
const CMD_IDLE_IMMEDIATE: u8 = 0xE1;
const CMD_STANDBY: u8 = 0xE2;
const CMD_IDLE: u8 = 0xE3;
const CMD_CHECK_POWER_MODE: u8 = 0xE5;
const CMD_SLEEP: u8 = 0xE6;
const CMD_FLUSH_CACHE: u8 = 0xE7;
const CMD_FLUSH_CACHE_EXT: u8 = 0xEA;
const CMD_IDENTIFY: u8 = 0xEC;
const CMD_SET_FEATURES: u8 = 0xEF;
const CMD_READ_NATIVE_MAX: u8 = 0xF8;

/// What the PIO buffer is being used for, which determines the transfer
/// direction and what to do once the buffer is drained/filled.
#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub(super) enum Transfer {
    None,
    PioIn,
    PioOut,
}

/// Staged DMA command waiting for PIIX3 BMDMA BAR4 Start.
#[derive(Clone, Debug)]
pub(crate) enum PendingIdeDma {
    AtaRead { lba: u64, sectors: u32 },
    AtaWrite { lba: u64, sectors: u32 },
    AtapiRead { media_offset: usize, bytes: usize },
    AtapiBuffer { data: Vec<u8> },
}

/// A legacy IDE/ATA/ATAPI controller channel.
///
/// Serialized fields preserve exact wire compatibility with `RAXPCD01..05`.
#[derive(Clone, serde::Serialize, serde::Deserialize)]
pub struct IdeController {
    /// Command-block base port (`0x1F0` primary, `0x170` secondary).
    pub(super) cmd_base: u16,
    /// Control-block base port (`0x3F6` primary, `0x376` secondary).
    pub(super) ctrl_base: u16,

    // ---- Backing disk (master / device 0) ----
    #[serde(skip)]
    pub(super) disk: Vec<u8>,

    // ---- Task-file registers ----
    pub(super) features: u8,
    pub(super) error: u8,
    pub(super) sector_count: u16,
    pub(super) lba_low: u16,
    pub(super) lba_mid: u16,
    pub(super) lba_high: u16,
    pub(super) drive_head: u8,
    pub(super) status: u8,
    pub(super) device_control: u8,
    pub(super) hob: bool,

    // ---- PIO transfer state ----
    #[serde(skip)]
    pub(super) buffer: Vec<u8>,
    pub(super) buf_pos: usize,
    pub(super) buf_len: usize,
    pub(super) transfer: Transfer,
    pub(super) sectors_left: u32,
    pub(super) current_lba: u64,
    pub(super) lba48: bool,
    pub(super) multiple_sectors: u8,

    // ---- Interrupt latch (poll convention) ----
    pub(super) irq_pending: bool,

    // ---- ATAPI CD-ROM (master device) ----
    #[serde(skip)]
    pub(super) cdrom: Option<Arc<Vec<u8>>>,
    pub(super) awaiting_packet: bool,
    pub(super) packet: [u8; 12],
    #[serde(skip)]
    pub(super) atapi_data: Vec<u8>,
    pub(super) atapi_pos: usize,
    pub(super) atapi_media_offset: usize,
    pub(super) atapi_media_remaining: usize,
    pub(super) atapi_in: bool,

    // ---- Extended runtime state (skipped in legacy RAXPCD01..05 wire format) ----
    #[serde(skip)]
    pub(super) host_file: Option<Arc<Mutex<std::fs::File>>>,
    #[serde(skip)]
    pub(super) disk_read_only: bool,
    #[serde(skip)]
    pub(super) slave_aborted: bool,
    #[serde(skip)]
    pub(super) sense_key: u8,
    #[serde(skip)]
    pub(super) sense_asc: u8,
    #[serde(skip)]
    pub(super) sense_ascq: u8,
    #[serde(skip)]
    pub(super) packet_dma: bool,
    #[serde(skip)]
    pub(super) pending_dma: Option<PendingIdeDma>,
    #[serde(skip)]
    pub(super) dma_mode_mwdma: u8,
    #[serde(skip)]
    pub(super) dma_mode_udma: Option<u8>,
}

impl IdeController {
    pub fn new_primary(disk: Vec<u8>) -> Self {
        Self::new(0x1F0, 0x3F6, disk)
    }

    pub fn new_secondary(disk: Vec<u8>) -> Self {
        Self::new(0x170, 0x376, disk)
    }

    pub fn with_sectors(sectors: u64) -> Self {
        Self::new_primary(vec![0u8; (sectors as usize) * SECTOR_SIZE])
    }

    pub fn new(cmd_base: u16, ctrl_base: u16, disk: Vec<u8>) -> Self {
        let status = if disk.is_empty() { 0 } else { ST_DRDY | ST_DSC };
        IdeController {
            cmd_base,
            ctrl_base,
            disk,
            features: 0,
            error: 0,
            sector_count: 0,
            lba_low: 0,
            lba_mid: 0,
            lba_high: 0,
            drive_head: 0,
            status,
            device_control: 0,
            hob: false,
            buffer: vec![0u8; SECTOR_SIZE],
            buf_pos: 0,
            buf_len: 0,
            transfer: Transfer::None,
            sectors_left: 0,
            current_lba: 0,
            lba48: false,
            multiple_sectors: 0,
            irq_pending: false,
            cdrom: None,
            awaiting_packet: false,
            packet: [0u8; 12],
            atapi_data: Vec::new(),
            atapi_pos: 0,
            atapi_media_offset: 0,
            atapi_media_remaining: 0,
            atapi_in: false,
            host_file: None,
            disk_read_only: false,
            slave_aborted: false,
            sense_key: 0,
            sense_asc: 0,
            sense_ascq: 0,
            packet_dma: false,
            pending_dma: None,
            dma_mode_mwdma: 2,
            dma_mode_udma: None,
        }
    }

    /// Attach a host-backed or in-memory [`BlockImage`] as the master ATA disk.
    pub fn attach_disk_image(&mut self, image: BlockImage) {
        let (bytes, read_only, file) = image.into_ide_backing();
        self.disk = bytes;
        self.disk_read_only = read_only;
        self.host_file = file.map(|f| Arc::new(Mutex::new(f)));
        self.cdrom = None;
        self.sector_count = 0x01;
        self.lba_low = 0x01;
        self.lba_mid = 0x00;
        self.lba_high = 0x00;
        self.status = if self.disk.is_empty() {
            0
        } else {
            ST_DRDY | ST_DSC
        };
    }

    /// Attach an ATAPI CD-ROM medium (ISO image) to the master device.
    pub fn attach_cdrom(&mut self, iso: Arc<Vec<u8>>) {
        self.cdrom = Some(iso);
        self.host_file = None;
        self.lba_mid = 0x14;
        self.lba_high = 0xEB;
        self.sector_count = 0x01;
        self.lba_low = 0x01;
        self.status = ST_DRDY | ST_DSC;
    }

    /// Flush persistent host writes (no-op for in-memory, COW, or read-only disks).
    pub fn flush(&mut self) -> std::io::Result<()> {
        if let Some(ref file) = self.host_file {
            let guard = file
                .lock()
                .map_err(|_| std::io::Error::other("IDE backing file lock poisoned"))?;
            guard.sync_all()?;
        }
        Ok(())
    }

    /// True if a master device (ATA disk or ATAPI CD-ROM) is attached.
    pub fn has_master(&self) -> bool {
        self.cdrom.is_some() || !self.disk.is_empty()
    }

    pub(super) fn is_atapi(&self) -> bool {
        self.cdrom.is_some()
    }

    pub fn capacity_sectors(&self) -> u64 {
        (self.disk.len() / SECTOR_SIZE) as u64
    }

    pub fn disk(&self) -> &[u8] {
        &self.disk
    }

    pub fn disk_mut(&mut self) -> &mut [u8] {
        &mut self.disk
    }

    pub fn status(&self) -> u8 {
        self.status
    }

    pub fn has_pending_interrupt(&self) -> bool {
        self.irq_pending && (self.device_control & DC_NIEN) == 0
    }

    pub fn clear_interrupt(&mut self) {
        self.irq_pending = false;
    }

    pub fn is_primary(&self) -> bool {
        self.cmd_base == 0x1F0
    }

    pub fn has_pending_dma(&self) -> bool {
        self.pending_dma.is_some()
    }

    pub(super) fn take_pending_dma(&mut self) -> Option<PendingIdeDma> {
        self.pending_dma.take()
    }

    pub(super) fn complete_dma_ok(&mut self) {
        self.transfer = Transfer::None;
        self.clear_atapi_transfer();
        self.sectors_left = 0;
        self.error = 0;
        if self.is_atapi() {
            self.sector_count = 0x03; // C/D=1, IO=1 (complete)
        }
        self.status = (self.status & !(ST_BSY | ST_DRQ | ST_ERR)) | ST_DRDY | ST_DSC;
        self.raise_irq();
    }

    pub(super) fn complete_dma_error(&mut self) {
        self.abort(0);
    }

    /// Write `data` into the backing disk and mirror immediately to the writable
    /// host file when attached in `ReadWrite` mode.
    pub(super) fn write_disk_range(&mut self, start: usize, data: &[u8]) -> bool {
        if self.disk_read_only {
            return false;
        }
        let Some(end) = start.checked_add(data.len()) else {
            return false;
        };
        if end > self.disk.len() {
            return false;
        }
        self.disk[start..end].copy_from_slice(data);
        if let Some(ref file) = self.host_file {
            let Ok(mut f) = file.lock() else {
                return false;
            };
            if f.seek(SeekFrom::Start(start as u64)).is_err() || f.write_all(data).is_err() {
                return false;
            }
        }
        true
    }

    pub(super) fn raise_irq(&mut self) {
        self.irq_pending = true;
    }

    pub(super) fn master_selected(&self) -> bool {
        (self.drive_head & DH_DEV) == 0
    }

    pub(super) fn abort(&mut self, extra_err: u8) {
        if !self.master_selected() {
            self.slave_aborted = true;
        }
        self.transfer = Transfer::None;
        self.sectors_left = 0;
        self.buf_pos = 0;
        self.buf_len = 0;
        self.pending_dma = None;
        self.clear_atapi_transfer();
        self.error = ERR_ABRT | extra_err;
        self.status = (self.status & !(ST_BSY | ST_DRQ | ST_DSC)) | ST_DRDY | ST_ERR;
        self.raise_irq();
    }

    pub(super) fn clear_atapi_transfer(&mut self) {
        self.awaiting_packet = false;
        self.atapi_in = false;
        self.atapi_data.clear();
        self.atapi_pos = 0;
        self.atapi_media_offset = 0;
        self.atapi_media_remaining = 0;
    }

    pub(super) fn compute_lba(&self, lba48: bool) -> u64 {
        if lba48 {
            let low = u64::from(self.lba_low & 0xFF);
            let mid = u64::from(self.lba_mid & 0xFF);
            let high = u64::from(self.lba_high & 0xFF);
            let low_p = u64::from((self.lba_low >> 8) & 0xFF);
            let mid_p = u64::from((self.lba_mid >> 8) & 0xFF);
            let high_p = u64::from((self.lba_high >> 8) & 0xFF);
            low | (mid << 8) | (high << 16) | (low_p << 24) | (mid_p << 32) | (high_p << 40)
        } else {
            let low = u64::from(self.lba_low & 0xFF);
            let mid = u64::from(self.lba_mid & 0xFF);
            let high = u64::from(self.lba_high & 0xFF);
            let top = u64::from(self.drive_head & 0x0F);
            low | (mid << 8) | (high << 16) | (top << 24)
        }
    }

    pub(super) fn requested_sectors(&self, lba48: bool) -> u32 {
        if lba48 {
            let n = self.sector_count;
            if n == 0 { 65536 } else { u32::from(n) }
        } else {
            let n = self.sector_count & 0xFF;
            if n == 0 { 256 } else { u32::from(n) }
        }
    }

    /// Perform a software reset (SRST) or hard reset.
    pub fn software_reset(&mut self) {
        self.transfer = Transfer::None;
        self.sectors_left = 0;
        self.buf_pos = 0;
        self.buf_len = 0;
        self.features = 0;
        self.drive_head = 0;
        self.hob = false;
        self.slave_aborted = false;
        self.pending_dma = None;
        self.clear_atapi_transfer();
        if !self.has_master() {
            self.error = 0;
            self.sector_count = 0;
            self.lba_low = 0;
            self.lba_mid = 0;
            self.lba_high = 0;
            self.status = 0;
            return;
        }
        self.error = 0x01; // diagnostic code: device 0 passed
        self.sector_count = 0x01;
        self.lba_low = 0x01;
        if self.is_atapi() {
            self.lba_mid = 0x14;
            self.lba_high = 0xEB;
        } else {
            self.lba_mid = 0x00;
            self.lba_high = 0x00;
        }
        self.status = ST_DRDY | ST_DSC;
    }

    /// Dispatch a command written to the command register (`0x1F7` / `0x177`).
    fn execute_command(&mut self, cmd: u8) {
        if !self.has_master() {
            self.status = 0;
            return;
        }
        self.error = 0;
        self.status &= !ST_ERR;
        self.hob = false;
        self.pending_dma = None;

        if self.is_atapi() && self.master_selected() {
            match cmd {
                CMD_IDENTIFY => {
                    self.lba_mid = 0x14;
                    self.lba_high = 0xEB;
                    self.abort(0);
                    return;
                }
                CMD_IDENTIFY_PACKET => {
                    self.start_atapi_identify();
                    return;
                }
                CMD_PACKET => {
                    self.begin_packet();
                    return;
                }
                CMD_DEVICE_RESET => {
                    self.software_reset();
                    return;
                }
                CMD_SET_FEATURES => {
                    self.handle_set_features();
                    return;
                }
                CMD_CHECK_POWER_MODE => {
                    self.sector_count = 0xFF;
                    self.status = (self.status & !(ST_BSY | ST_DRQ | ST_ERR)) | ST_DRDY | ST_DSC;
                    self.raise_irq();
                    return;
                }
                CMD_STANDBY_IMMEDIATE
                | CMD_IDLE_IMMEDIATE
                | CMD_STANDBY
                | CMD_IDLE
                | CMD_SLEEP
                | CMD_FLUSH_CACHE
                | CMD_FLUSH_CACHE_EXT => {
                    self.status = (self.status & !(ST_BSY | ST_DRQ | ST_ERR)) | ST_DRDY | ST_DSC;
                    self.raise_irq();
                    return;
                }
                _ => {
                    self.abort(0);
                    return;
                }
            }
        }

        match cmd {
            CMD_READ_SECTORS | CMD_READ_SECTORS_NR | CMD_READ_MULTIPLE => self.start_read(false),
            CMD_READ_SECTORS_EXT => self.start_read(true),
            CMD_WRITE_SECTORS | CMD_WRITE_SECTORS_NR | CMD_WRITE_MULTIPLE => {
                self.start_write(false)
            }
            CMD_WRITE_SECTORS_EXT => self.start_write(true),
            CMD_READ_DMA | CMD_READ_DMA_NR => self.start_dma(false, false),
            CMD_READ_DMA_EXT => self.start_dma(false, true),
            CMD_WRITE_DMA | CMD_WRITE_DMA_NR => self.start_dma(true, false),
            CMD_WRITE_DMA_EXT => self.start_dma(true, true),
            CMD_IDENTIFY => self.start_identify(),
            CMD_SET_FEATURES => self.handle_set_features(),
            CMD_SET_MULTIPLE => {
                if !self.master_selected() {
                    self.abort(0);
                    return;
                }
                self.multiple_sectors = (self.sector_count & 0xFF) as u8;
                self.status = (self.status & !(ST_BSY | ST_DRQ)) | ST_DRDY | ST_DSC;
                self.raise_irq();
            }
            CMD_FLUSH_CACHE | CMD_FLUSH_CACHE_EXT => {
                if !self.master_selected() {
                    self.abort(0);
                    return;
                }
                let _ = self.flush();
                self.status = (self.status & !(ST_BSY | ST_DRQ)) | ST_DRDY | ST_DSC;
                self.raise_irq();
            }
            CMD_CHECK_POWER_MODE => {
                if !self.master_selected() {
                    self.abort(0);
                    return;
                }
                self.sector_count = 0xFF; // active or idle
                self.status = (self.status & !(ST_BSY | ST_DRQ)) | ST_DRDY | ST_DSC;
                self.raise_irq();
            }
            CMD_READ_NATIVE_MAX => self.handle_read_native_max(false),
            CMD_READ_NATIVE_MAX_EXT => self.handle_read_native_max(true),
            CMD_VERIFY
            | CMD_VERIFY_NR
            | CMD_VERIFY_EXT
            | CMD_INIT_PARAMS
            | CMD_NOP
            | CMD_STANDBY_IMMEDIATE
            | CMD_IDLE_IMMEDIATE
            | CMD_STANDBY
            | CMD_IDLE
            | CMD_SLEEP => {
                if !self.master_selected() {
                    self.abort(0);
                    return;
                }
                self.status = (self.status & !(ST_BSY | ST_DRQ)) | ST_DRDY | ST_DSC;
                self.raise_irq();
            }
            _ => self.abort(0),
        }
    }

    // ---- PIO data port (0x1F0 / 0x170) -------------------------------------

    fn read_data_word(&mut self) -> u16 {
        if self.transfer != Transfer::PioIn || self.buf_pos + 2 > self.buf_len {
            return 0xFFFF;
        }
        let lo = u16::from(self.buffer[self.buf_pos]);
        let hi = u16::from(self.buffer[self.buf_pos + 1]);
        self.buf_pos += 2;
        if self.buf_pos >= self.buf_len {
            self.on_pio_in_sector_complete();
        }
        lo | (hi << 8)
    }

    fn read_data_byte(&mut self) -> u8 {
        if self.transfer != Transfer::PioIn || self.buf_pos >= self.buf_len {
            return 0xFF;
        }
        let b = self.buffer[self.buf_pos];
        self.buf_pos += 1;
        if self.buf_pos >= self.buf_len {
            self.on_pio_in_sector_complete();
        }
        b
    }

    /// Bulk-read bytes from the IDE PIO data FIFO (`0x1F0`/`0x170`), advancing
    /// sector and ATAPI chunk boundaries identically to repeated byte reads.
    pub fn read_data_block(&mut self, mut out: &mut [u8]) {
        while !out.is_empty() {
            if self.transfer != Transfer::PioIn || self.buf_pos >= self.buf_len {
                out.fill(0xFF);
                return;
            }
            let avail = (self.buf_len - self.buf_pos).min(out.len());
            out[..avail].copy_from_slice(&self.buffer[self.buf_pos..self.buf_pos + avail]);
            self.buf_pos += avail;
            out = &mut out[avail..];
            if self.buf_pos >= self.buf_len {
                self.on_pio_in_sector_complete();
            }
        }
    }

    fn write_data_byte(&mut self, b: u8) {
        if self.transfer != Transfer::PioOut || self.buf_pos >= self.buf_len {
            return;
        }
        self.buffer[self.buf_pos] = b;
        self.buf_pos += 1;
        if self.buf_pos >= self.buf_len {
            self.on_pio_out_sector_complete();
        }
    }

    fn write_data_word(&mut self, word: u16) {
        if self.transfer != Transfer::PioOut || self.buf_pos + 2 > self.buf_len {
            return;
        }
        self.buffer[self.buf_pos] = (word & 0xFF) as u8;
        self.buffer[self.buf_pos + 1] = (word >> 8) as u8;
        self.buf_pos += 2;
        if self.buf_pos >= self.buf_len {
            self.on_pio_out_sector_complete();
        }
    }

    fn on_pio_in_sector_complete(&mut self) {
        if self.atapi_in {
            self.atapi_in_block_complete();
            return;
        }
        if self.sectors_left > 0 {
            self.sectors_left -= 1;
        }
        if self.sectors_left == 0 {
            self.transfer = Transfer::None;
            self.status = (self.status & !(ST_DRQ | ST_BSY)) | ST_DRDY | ST_DSC;
        } else {
            self.current_lba += 1;
            if self.load_sector_into_buffer() {
                self.status = (self.status & !ST_BSY) | ST_DRDY | ST_DRQ | ST_DSC;
                self.raise_irq();
            }
        }
    }

    fn on_pio_out_sector_complete(&mut self) {
        if self.awaiting_packet {
            self.packet.copy_from_slice(&self.buffer[..12]);
            self.execute_packet();
            return;
        }
        if !self.flush_buffer_to_sector() {
            return;
        }
        if self.sectors_left > 0 {
            self.sectors_left -= 1;
        }
        if self.sectors_left == 0 {
            self.transfer = Transfer::None;
            self.status = (self.status & !(ST_DRQ | ST_BSY)) | ST_DRDY | ST_DSC;
            self.raise_irq();
        } else {
            self.current_lba += 1;
            self.buf_pos = 0;
            self.buf_len = SECTOR_SIZE;
            self.status = (self.status & !ST_BSY) | ST_DRDY | ST_DRQ | ST_DSC;
            self.raise_irq();
        }
    }

    // ---- Register read/write dispatch --------------------------------------

    fn selected_drive_absent(&self) -> bool {
        !self.has_master() || (!self.master_selected() && !self.slave_aborted)
    }

    fn read_register(&mut self, port: u16) -> u8 {
        if port == self.ctrl_base {
            return if self.selected_drive_absent() {
                0x00
            } else {
                self.status
            };
        }
        let off = port.wrapping_sub(self.cmd_base);
        if off == 0x6 {
            return self.drive_head | 0xA0;
        }
        if self.selected_drive_absent() {
            return 0x00;
        }
        match off {
            0x1 => self.error,
            0x2 => {
                if self.hob {
                    ((self.sector_count >> 8) & 0xFF) as u8
                } else {
                    (self.sector_count & 0xFF) as u8
                }
            }
            0x3 => {
                if self.hob {
                    ((self.lba_low >> 8) & 0xFF) as u8
                } else {
                    (self.lba_low & 0xFF) as u8
                }
            }
            0x4 => {
                if self.hob {
                    ((self.lba_mid >> 8) & 0xFF) as u8
                } else {
                    (self.lba_mid & 0xFF) as u8
                }
            }
            0x5 => {
                if self.hob {
                    ((self.lba_high >> 8) & 0xFF) as u8
                } else {
                    (self.lba_high & 0xFF) as u8
                }
            }
            0x7 => {
                self.irq_pending = false;
                self.status
            }
            _ => 0xFF,
        }
    }

    fn write_register(&mut self, port: u16, value: u8) {
        if port == self.ctrl_base {
            let was_srst = (self.device_control & DC_SRST) != 0;
            self.device_control = value;
            let now_srst = (value & DC_SRST) != 0;
            if !was_srst && now_srst {
                self.software_reset();
            }
            self.hob = (value & 0x80) != 0;
            return;
        }
        let off = port.wrapping_sub(self.cmd_base);
        match off {
            0x1 => self.features = value,
            0x2 => self.sector_count = (self.sector_count << 8) | u16::from(value),
            0x3 => self.lba_low = (self.lba_low << 8) | u16::from(value),
            0x4 => self.lba_mid = (self.lba_mid << 8) | u16::from(value),
            0x5 => self.lba_high = (self.lba_high << 8) | u16::from(value),
            0x6 => {
                self.drive_head = value & (0x0F | DH_DEV | DH_LBA);
                self.slave_aborted = false;
            }
            0x7 => self.execute_command(value),
            _ => {}
        }
    }

    /// 16-bit read of the data port (PIO `insw`).
    pub fn read16(&mut self, port: u16) -> u16 {
        if port == self.cmd_base {
            self.read_data_word()
        } else {
            u16::from(self.read_register(port))
        }
    }

    /// 16-bit write of the data port (PIO `outsw`).
    pub fn write16(&mut self, port: u16, value: u16) {
        if port == self.cmd_base {
            self.write_data_word(value);
        } else {
            self.write_register(port, (value & 0xFF) as u8);
        }
    }
}

impl IoDevice for IdeController {
    fn read(&mut self, port: u16) -> u8 {
        if port == self.cmd_base {
            self.read_data_byte()
        } else {
            self.read_register(port)
        }
    }

    fn write(&mut self, port: u16, value: u8) {
        if port == self.cmd_base {
            self.write_data_byte(value);
        } else {
            self.write_register(port, value);
        }
    }
}

/// Encode an ASCII string into big-endian byte-swapped ATA string words.
pub(super) fn put_ata_string(words: &mut [u16], s: &str) {
    let bytes = s.as_bytes();
    for (i, w) in words.iter_mut().enumerate() {
        let hi = bytes.get(i * 2).copied().unwrap_or(b' ');
        let lo = bytes.get(i * 2 + 1).copied().unwrap_or(b' ');
        *w = (u16::from(hi) << 8) | u16::from(lo);
    }
}

#[cfg(test)]
mod tests {
    use super::atapi::*;
    use super::*;

    fn make_ide() -> IdeController {
        IdeController::with_sectors(16)
    }

    fn drain_words(ide: &mut IdeController, n: usize) -> Vec<u16> {
        (0..n).map(|_| ide.read16(0x1F0)).collect()
    }

    fn drain_bytes(ide: &mut IdeController, n: usize) -> Vec<u8> {
        assert_eq!(n % 2, 0, "PIO word drains must be even-sized");
        let mut out = Vec::with_capacity(n);
        for word in drain_words(ide, n / 2) {
            out.push((word & 0xFF) as u8);
            out.push((word >> 8) as u8);
        }
        out
    }

    fn send_atapi_packet(ide: &mut IdeController, packet: [u8; 12], byte_count: u16) {
        ide.write(0x1F6, DH_LBA);
        ide.write(0x1F1, 0);
        ide.write(0x1F4, (byte_count & 0xFF) as u8);
        ide.write(0x1F5, (byte_count >> 8) as u8);
        ide.write(0x1F7, CMD_PACKET);
        assert_ne!(ide.status() & ST_DRQ, 0, "PACKET requests command bytes");
        assert_eq!(ide.status() & ST_ERR, 0, "PACKET accepted");
        for chunk in packet.chunks_exact(2) {
            ide.write16(0x1F0, u16::from_le_bytes([chunk[0], chunk[1]]));
        }
    }

    fn ata_string_bytes(words: &[u16]) -> Vec<u8> {
        let mut out = Vec::new();
        for w in words {
            out.push((w >> 8) as u8);
            out.push((w & 0xFF) as u8);
        }
        out
    }

    #[test]
    fn empty_channel_and_absent_slave_report_zero_status() {
        let mut empty = IdeController::new_primary(Vec::new());
        assert_eq!(empty.read(0x1F7), 0x00);
        assert_eq!(empty.read(0x3F6), 0x00);
        empty.write(0x1F2, 0x55);
        assert_eq!(empty.read(0x1F2), 0x00);

        let mut ide = make_ide();
        assert_eq!(ide.read(0x1F7), ST_DRDY | ST_DSC);
        ide.write(0x1F6, DH_LBA | DH_DEV);
        assert_eq!(ide.read(0x1F7), 0x00);
        assert_eq!(ide.read(0x3F6), 0x00);
        ide.write(0x1F2, 0x55);
        assert_eq!(ide.read(0x1F2), 0x00);
        ide.write(0x1F6, DH_LBA);
        assert_eq!(ide.read(0x1F7), ST_DRDY | ST_DSC);
    }

    #[test]
    fn capacity_from_disk_length() {
        let ide = IdeController::with_sectors(2048);
        assert_eq!(ide.capacity_sectors(), 2048);
        assert_eq!(ide.disk().len(), 2048 * SECTOR_SIZE);
    }

    #[test]
    fn initial_status_drdy() {
        let ide = make_ide();
        assert_eq!(ide.status() & ST_BSY, 0);
        assert_ne!(ide.status() & ST_DRDY, 0);
        assert_eq!(ide.status() & ST_DRQ, 0);
    }

    #[test]
    fn identify_returns_sane_block() {
        let mut ide = IdeController::with_sectors(2048);
        ide.write(0x1F6, DH_LBA);
        ide.write(0x1F7, CMD_IDENTIFY);
        assert_ne!(ide.status() & ST_DRQ, 0);
        assert_eq!(ide.status() & ST_ERR, 0);
        let words = drain_words(&mut ide, SECTOR_WORDS);
        assert_eq!(ide.status() & ST_DRQ, 0);
        assert_eq!(words[0], 0x0040);
        let lba28 = u32::from(words[60]) | (u32::from(words[61]) << 16);
        assert_eq!(lba28, 2048);
        let lba48 = u64::from(words[100])
            | (u64::from(words[101]) << 16)
            | (u64::from(words[102]) << 32)
            | (u64::from(words[103]) << 48);
        assert_eq!(lba48, 2048);
        let model = ata_string_bytes(&words[27..47]);
        assert!(String::from_utf8_lossy(&model).contains("RAX"));
        assert_ne!(words[49] & (1 << 9), 0);
        assert_ne!(words[63] & 0x0007, 0);
        assert_ne!(words[83] & (1 << 10), 0);
    }

    #[test]
    fn identify_on_slave_aborts() {
        let mut ide = make_ide();
        ide.write(0x1F6, DH_DEV);
        ide.write(0x1F7, CMD_IDENTIFY);
        assert_ne!(ide.status() & ST_ERR, 0);
        assert_ne!(ide.error & ERR_ABRT, 0);
    }

    #[test]
    fn atapi_read12_large_request_buffers_only_current_drq_chunk() {
        let blocks = 96usize;
        let requested_bytes = blocks * CD_BLOCK;
        let mut iso = vec![0u8; requested_bytes];
        for block in 0..blocks {
            let start = block * CD_BLOCK;
            for (i, byte) in iso[start..start + CD_BLOCK].iter_mut().enumerate() {
                *byte = (block as u8).wrapping_mul(17) ^ (i as u8);
            }
        }
        let expected = iso.clone();

        let mut ide = IdeController::new_primary(Vec::new());
        ide.attach_cdrom(Arc::new(iso));
        let mut packet = [0u8; 12];
        packet[0] = SCSI_READ_12;
        packet[6..10].copy_from_slice(&(blocks as u32).to_be_bytes());
        send_atapi_packet(&mut ide, packet, CD_BLOCK as u16);

        assert_ne!(ide.status() & ST_DRQ, 0);
        assert_eq!(ide.status() & ST_ERR, 0);
        assert_eq!(ide.buf_len, CD_BLOCK);
        assert_eq!(ide.atapi_data.len(), 0);
        assert_eq!(ide.atapi_media_remaining, requested_bytes);

        let first = drain_bytes(&mut ide, CD_BLOCK);
        assert_eq!(&first[..], &expected[..CD_BLOCK]);
        let second = drain_bytes(&mut ide, CD_BLOCK);
        assert_eq!(&second[..], &expected[CD_BLOCK..CD_BLOCK * 2]);
    }

    #[test]
    fn atapi_toc_msf_event_status_and_stateful_sense() {
        let mut ide = IdeController::new_primary(Vec::new());
        ide.attach_cdrom(Arc::new(vec![0u8; 300 * CD_BLOCK]));

        // READ TOC in LBA mode: lead-out must equal total_blocks (300), not 299.
        let mut toc_pkt = [0u8; 12];
        toc_pkt[0] = SCSI_READ_TOC;
        toc_pkt[8] = 20;
        send_atapi_packet(&mut ide, toc_pkt, 20);
        let toc = drain_bytes(&mut ide, 20);
        assert_eq!(
            u32::from_be_bytes([toc[16], toc[17], toc[18], toc[19]]),
            300
        );

        // READ TOC in MSF mode: 300 + 150 = 450 frames = 00:06:00.
        toc_pkt[1] = 0x02;
        send_atapi_packet(&mut ide, toc_pkt, 20);
        let toc_msf = drain_bytes(&mut ide, 20);
        assert_eq!(&toc_msf[16..20], &[0, 0, 6, 0]);

        // GET EVENT/STATUS NOTIFICATION polled media class -> media present (0x02).
        let mut gesn = [0u8; 12];
        gesn[0] = SCSI_GET_EVENT_STATUS;
        gesn[1] = 0x01; // polled
        gesn[4] = 0x10; // media class
        gesn[8] = 8;
        send_atapi_packet(&mut ide, gesn, 8);
        let ev = drain_bytes(&mut ide, 8);
        assert_eq!(ev, [0x00, 0x06, 0x04, 0x10, 0x00, 0x02, 0x00, 0x00]);

        // Unknown SCSI opcode -> CHECK CONDITION + stateful REQUEST SENSE clears after read.
        let bad_pkt = [0xFE, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0];
        send_atapi_packet(&mut ide, bad_pkt, 0);
        assert_ne!(ide.status() & ST_ERR, 0);
        assert_eq!(ide.error >> 4, 0x05);

        let mut req_sense = [0u8; 12];
        req_sense[0] = SCSI_REQUEST_SENSE;
        req_sense[4] = 18;
        send_atapi_packet(&mut ide, req_sense, 18);
        let sense = drain_bytes(&mut ide, 18);
        assert_eq!(sense[2], 0x05);
        assert_eq!(sense[12], 0x20);

        // Second REQUEST SENSE returns NO SENSE (0).
        send_atapi_packet(&mut ide, req_sense, 18);
        let sense2 = drain_bytes(&mut ide, 18);
        assert_eq!(sense2[2], 0x00);
        assert_eq!(sense2[12], 0x00);
    }

    #[test]
    fn lba28_read_write_and_lba48_round_trip() {
        let mut ide = IdeController::with_sectors(64);
        let pattern: Vec<u8> = (0..SECTOR_SIZE).map(|i| (i as u8) ^ 0xA5).collect();

        // LBA28 write at LBA 7.
        ide.write(0x1F6, DH_LBA);
        ide.write(0x1F2, 1);
        ide.write(0x1F3, 7);
        ide.write(0x1F4, 0);
        ide.write(0x1F5, 0);
        ide.write(0x1F7, CMD_WRITE_SECTORS);
        for chunk in pattern.chunks_exact(2) {
            ide.write16(0x1F0, u16::from_le_bytes([chunk[0], chunk[1]]));
        }
        assert!(ide.has_pending_interrupt());

        // LBA48 read back at LBA 7.
        let _ = ide.read(0x1F7);
        ide.write(0x1F6, DH_LBA);
        ide.write(0x1F2, 0);
        ide.write(0x1F2, 1);
        ide.write(0x1F3, 0);
        ide.write(0x1F4, 0);
        ide.write(0x1F5, 0);
        ide.write(0x1F3, 7);
        ide.write(0x1F4, 0);
        ide.write(0x1F5, 0);
        ide.write(0x1F7, CMD_READ_SECTORS_EXT);
        assert_eq!(drain_bytes(&mut ide, SECTOR_SIZE), pattern);
    }

    #[test]
    fn srst_nien_and_secondary_ports() {
        let mut ide = make_ide();
        ide.write(0x3F6, DC_SRST);
        ide.write(0x3F6, 0);
        assert_eq!(ide.read(0x1F2), 0x01);
        assert_eq!(ide.read(0x1F3), 0x01);
        assert_eq!(ide.read(0x1F4), 0x00);
        assert_eq!(ide.read(0x1F5), 0x00);

        ide.write(0x3F6, DC_NIEN);
        ide.write(0x1F6, DH_LBA);
        ide.write(0x1F2, 1);
        ide.write(0x1F3, 0);
        ide.write(0x1F7, CMD_READ_SECTORS);
        assert!(!ide.has_pending_interrupt());
        ide.write(0x3F6, 0);
        assert!(ide.has_pending_interrupt());
        let _ = ide.read(0x1F7);
        assert!(!ide.has_pending_interrupt());

        let mut sec = IdeController::new_secondary(vec![0u8; 16 * SECTOR_SIZE]);
        assert!(!sec.is_primary());
        sec.write(0x176, DH_LBA);
        sec.write(0x177, CMD_IDENTIFY);
        assert_eq!(sec.read16(0x170), 0x0040);
    }
}
