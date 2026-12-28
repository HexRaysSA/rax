//! PIIX3 IDE Bus Master DMA (SFF-8038i) controller exposed on `00:01.1` BAR4 (16 bytes).
//!
//! Layout (relative to BAR4 base, 0x00..=0x07 primary, 0x08..=0x0F secondary):
//! - `+0x0`: Command (`bit 0 = Start/Stop`, `bit 3 = Read/Write direction (1 = write to RAM)`)
//! - `+0x2`: Status (`bit 0 = Active RO`, `bit 1 = Error W1C`, `bit 2 = Interrupt W1C`,
//!   `bit 5 = Drive 0 DMA capable`, `bit 6 = Drive 1 DMA capable`)
//! - `+0x4..=0x7`: 32-bit PRDT physical base address (dword-aligned)

use std::sync::{Arc, Mutex};

use crate::bus::IoDevice;
use crate::virtio::Mem;

use super::{IdeController, PendingIdeDma, SECTOR_SIZE};

const BM_CMD_START: u8 = 0x01;
const BM_CMD_TO_MEM: u8 = 0x08;

const BM_STATUS_ACTIVE: u8 = 0x01;
const BM_STATUS_ERROR: u8 = 0x02;
const BM_STATUS_IRQ: u8 = 0x04;
const BM_STATUS_DMA_CAPS: u8 = 0x60;

const MAX_PRD_ENTRIES: usize = 4096;

/// Serializable snapshot of one BMDMA channel for VM checkpoints.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct BmdmaChannelState {
    pub cmd: u8,
    pub status: u8,
    pub prdt_addr: u32,
}

/// PIIX3 Dual-Channel Bus Master IDE DMA engine (BAR4, 16 I/O ports).
pub struct Piix3IdeBmdma<M: Mem> {
    mem: M,
    channels: [BmdmaChannelState; 2],
    ide: [Arc<Mutex<IdeController>>; 2],
}

impl<M: Mem> Piix3IdeBmdma<M> {
    pub fn new(
        mem: M,
        primary: Arc<Mutex<IdeController>>,
        secondary: Arc<Mutex<IdeController>>,
    ) -> Self {
        Self {
            mem,
            channels: [BmdmaChannelState::default(); 2],
            ide: [primary, secondary],
        }
    }

    /// Snapshot both BMDMA channels for VM checkpoints.
    pub fn checkpoint_state(&self) -> [BmdmaChannelState; 2] {
        self.channels
    }

    /// Restore both BMDMA channels from a VM checkpoint.
    pub fn restore_state(&mut self, channels: [BmdmaChannelState; 2]) {
        self.channels = channels;
    }

    /// Reset BMDMA registers on hard platform reset.
    pub fn reset(&mut self) {
        self.channels = [BmdmaChannelState::default(); 2];
    }

    /// Execute any pending DMA command on `channel` (`0 = primary`, `1 = secondary`)
    /// if the guest has already armed `BMCMD.Start` (`BM_STATUS_ACTIVE`).
    pub fn poll_channel(&mut self, channel: usize) {
        if channel >= 2 || (self.channels[channel].status & BM_STATUS_ACTIVE) == 0 {
            return;
        }
        self.try_execute_dma(channel);
    }

    fn try_execute_dma(&mut self, ch_idx: usize) {
        let Ok(mut ide) = self.ide[ch_idx].lock() else {
            return;
        };
        let Some(dma) = ide.take_pending_dma() else {
            return;
        };

        let to_mem = (self.channels[ch_idx].cmd & BM_CMD_TO_MEM) != 0;
        let prdt_base = u64::from(self.channels[ch_idx].prdt_addr & 0xFFFF_FFFC);

        // Direction check: reads from disk/CD write into host RAM (to_mem = true);
        // writes to disk read from host RAM (to_mem = false).
        let expect_to_mem = !matches!(dma, PendingIdeDma::AtaWrite { .. });
        if to_mem != expect_to_mem {
            self.channels[ch_idx].status &= !BM_STATUS_ACTIVE;
            self.channels[ch_idx].status |= BM_STATUS_ERROR | BM_STATUS_IRQ;
            ide.complete_dma_error();
            return;
        }

        let ok = match dma {
            PendingIdeDma::AtaRead { lba, sectors } => {
                let start = (lba as usize) * SECTOR_SIZE;
                let total = (sectors as usize) * SECTOR_SIZE;
                if start
                    .checked_add(total)
                    .is_some_and(|end| end <= ide.disk().len())
                {
                    let payload = ide.disk()[start..start + total].to_vec();
                    Self::scatter_to_prdt(&mut self.mem, prdt_base, &payload)
                } else {
                    false
                }
            }
            PendingIdeDma::AtaWrite { lba, sectors } => {
                let start = (lba as usize) * SECTOR_SIZE;
                let total = (sectors as usize) * SECTOR_SIZE;
                match Self::gather_from_prdt(&self.mem, prdt_base, total) {
                    Some(payload) => ide.write_disk_range(start, &payload),
                    None => false,
                }
            }
            PendingIdeDma::AtapiRead {
                media_offset,
                bytes,
            } => {
                if let Some(cd) = ide.checkpoint_cdrom()
                    && media_offset
                        .checked_add(bytes)
                        .is_some_and(|end| end <= cd.len())
                {
                    Self::scatter_to_prdt(
                        &mut self.mem,
                        prdt_base,
                        &cd[media_offset..media_offset + bytes],
                    )
                } else {
                    false
                }
            }
            PendingIdeDma::AtapiBuffer { data } => {
                Self::scatter_to_prdt(&mut self.mem, prdt_base, &data)
            }
        };

        self.channels[ch_idx].status &= !BM_STATUS_ACTIVE;
        if ok {
            self.channels[ch_idx].status |= BM_STATUS_IRQ;
            ide.complete_dma_ok();
        } else {
            self.channels[ch_idx].status |= BM_STATUS_ERROR | BM_STATUS_IRQ;
            ide.complete_dma_error();
        }
    }

    fn scatter_to_prdt(mem: &mut M, prdt_base: u64, data: &[u8]) -> bool {
        let mut offset = 0usize;
        for idx in 0..MAX_PRD_ENTRIES {
            let entry_addr = match prdt_base.checked_add((idx as u64) * 8) {
                Some(addr) => addr,
                None => return false,
            };
            let mut raw = [0u8; 8];
            if !mem.read(entry_addr, &mut raw) {
                return false;
            }
            let phys =
                u64::from(u32::from_le_bytes([raw[0], raw[1], raw[2], raw[3]]) & 0xFFFF_FFFE);
            let raw_len = u16::from_le_bytes([raw[4], raw[5]]);
            let byte_count = if raw_len == 0 {
                65536usize
            } else {
                usize::from(raw_len)
            };
            let eot = (raw[7] & 0x80) != 0;

            if offset < data.len() {
                let n = byte_count.min(data.len() - offset);
                if !mem.write(phys, &data[offset..offset + n]) {
                    return false;
                }
                offset += n;
            }
            if offset >= data.len() || eot {
                return offset >= data.len();
            }
        }
        false
    }

    fn gather_from_prdt(mem: &M, prdt_base: u64, total: usize) -> Option<Vec<u8>> {
        let mut out = vec![0u8; total];
        let mut offset = 0usize;
        for idx in 0..MAX_PRD_ENTRIES {
            let entry_addr = prdt_base.checked_add((idx as u64) * 8)?;
            let mut raw = [0u8; 8];
            if !mem.read(entry_addr, &mut raw) {
                return None;
            }
            let phys =
                u64::from(u32::from_le_bytes([raw[0], raw[1], raw[2], raw[3]]) & 0xFFFF_FFFE);
            let raw_len = u16::from_le_bytes([raw[4], raw[5]]);
            let byte_count = if raw_len == 0 {
                65536usize
            } else {
                usize::from(raw_len)
            };
            let eot = (raw[7] & 0x80) != 0;

            if offset < total {
                let n = byte_count.min(total - offset);
                if !mem.read(phys, &mut out[offset..offset + n]) {
                    return None;
                }
                offset += n;
            }
            if offset >= total || eot {
                return (offset >= total).then_some(out);
            }
        }
        None
    }
}

impl<M: Mem + Send> IoDevice for Piix3IdeBmdma<M> {
    fn read(&mut self, port: u16) -> u8 {
        let ch_idx = ((port >> 3) & 1) as usize;
        let reg = port & 7;
        let ch = &self.channels[ch_idx];
        match reg {
            0 => ch.cmd & (BM_CMD_START | BM_CMD_TO_MEM),
            2 => ch.status,
            4..=7 => ch.prdt_addr.to_le_bytes()[(reg - 4) as usize],
            _ => 0,
        }
    }

    fn write(&mut self, port: u16, value: u8) {
        let ch_idx = ((port >> 3) & 1) as usize;
        let reg = port & 7;
        match reg {
            0 => {
                let prev_start = (self.channels[ch_idx].cmd & BM_CMD_START) != 0;
                let now_start = (value & BM_CMD_START) != 0;
                self.channels[ch_idx].cmd = value & (BM_CMD_START | BM_CMD_TO_MEM);
                if !now_start {
                    self.channels[ch_idx].status &= !BM_STATUS_ACTIVE;
                } else if !prev_start {
                    self.channels[ch_idx].status |= BM_STATUS_ACTIVE;
                    self.try_execute_dma(ch_idx);
                }
            }
            2 => {
                // Bits 5..6 writable; bit 0 (Active) read-only; bits 1..2 (Error/IRQ) W1C.
                let cur = self.channels[ch_idx].status;
                self.channels[ch_idx].status = (value & BM_STATUS_DMA_CAPS)
                    | (cur & BM_STATUS_ACTIVE)
                    | (cur & !value & (BM_STATUS_ERROR | BM_STATUS_IRQ));
            }
            4..=7 => {
                let mut bytes = self.channels[ch_idx].prdt_addr.to_le_bytes();
                bytes[(reg - 4) as usize] = value;
                self.channels[ch_idx].prdt_addr = u32::from_le_bytes(bytes) & 0xFFFF_FFFC;
            }
            _ => {}
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::virtio::VecMem;

    fn write_prd(mem: &mut VecMem, addr: u64, phys: u32, len: u16, eot: bool) {
        let mut raw = [0u8; 8];
        raw[0..4].copy_from_slice(&phys.to_le_bytes());
        raw[4..6].copy_from_slice(&len.to_le_bytes());
        raw[7] = if eot { 0x80 } else { 0x00 };
        assert!(mem.write(addr, &raw));
    }

    #[test]
    fn ata_dma_write_and_read_roundtrip_across_split_prds() {
        let primary = Arc::new(Mutex::new(IdeController::with_sectors(16)));
        let secondary = Arc::new(Mutex::new(IdeController::new_secondary(Vec::new())));
        let mut mem = VecMem::new(0x10_0000);

        // Two 512-byte sectors split across two 512-byte PRDs.
        let prdt_addr = 0x1000u32;
        let src_a = 0x2000u32;
        let src_b = 0x3000u32;
        let dst_a = 0x4000u32;
        let dst_b = 0x5000u32;
        let pat_a: Vec<u8> = (0..512).map(|i| (i as u8) ^ 0xA5).collect();
        let pat_b: Vec<u8> = (0..512).map(|i| (i as u8).wrapping_mul(7)).collect();
        mem.write(u64::from(src_a), &pat_a);
        mem.write(u64::from(src_b), &pat_b);
        write_prd(&mut mem, u64::from(prdt_addr), src_a, 512, false);
        write_prd(&mut mem, u64::from(prdt_addr + 8), src_b, 512, true);

        let mut bmdma = Piix3IdeBmdma::new(mem, primary.clone(), secondary);

        // Program PRDT base for primary channel.
        for (i, b) in prdt_addr.to_le_bytes().iter().enumerate() {
            bmdma.write(4 + i as u16, *b);
        }

        // Issue ATA WRITE DMA (0xCA) for 2 sectors at LBA 4.
        {
            let mut ide = primary.lock().unwrap();
            ide.write(0x1F6, 0xE0);
            ide.write(0x1F2, 2);
            ide.write(0x1F3, 4);
            ide.write(0x1F4, 0);
            ide.write(0x1F5, 0);
            ide.write(0x1F7, 0xCA);
        }
        // Start BMDMA (direction = 0: host RAM -> disk).
        bmdma.write(0, BM_CMD_START);
        assert_eq!(
            bmdma.read(2) & (BM_STATUS_ACTIVE | BM_STATUS_ERROR | BM_STATUS_IRQ),
            BM_STATUS_IRQ
        );
        assert!(primary.lock().unwrap().has_pending_interrupt());
        // Clear IRQ bit (W1C) and stop BMDMA.
        bmdma.write(2, BM_STATUS_IRQ);
        bmdma.write(0, 0);
        assert_eq!(bmdma.read(2) & BM_STATUS_IRQ, 0);

        // Now set up PRDs for READ DMA (0xC8) into dst_a / dst_b.
        write_prd(&mut bmdma.mem, u64::from(prdt_addr), dst_a, 512, false);
        write_prd(&mut bmdma.mem, u64::from(prdt_addr + 8), dst_b, 512, true);
        {
            let mut ide = primary.lock().unwrap();
            let _ = ide.read(0x1F7); // ack prior IRQ
            ide.write(0x1F6, 0xE0);
            ide.write(0x1F2, 2);
            ide.write(0x1F3, 4);
            ide.write(0x1F4, 0);
            ide.write(0x1F5, 0);
            ide.write(0x1F7, 0xC8);
        }
        bmdma.write(0, BM_CMD_START | BM_CMD_TO_MEM);
        assert_eq!(
            bmdma.read(2) & (BM_STATUS_ACTIVE | BM_STATUS_ERROR | BM_STATUS_IRQ),
            BM_STATUS_IRQ
        );

        let mut got_a = vec![0u8; 512];
        let mut got_b = vec![0u8; 512];
        assert!(bmdma.mem.read(u64::from(dst_a), &mut got_a));
        assert!(bmdma.mem.read(u64::from(dst_b), &mut got_b));
        assert_eq!(got_a, pat_a);
        assert_eq!(got_b, pat_b);
    }

    #[test]
    fn atapi_packet_dma_reads_cdrom_sector_into_prdt() {
        let primary = Arc::new(Mutex::new(IdeController::new_primary(Vec::new())));
        let secondary = Arc::new(Mutex::new(IdeController::new_secondary(Vec::new())));
        let mut iso = vec![0u8; 4 * 2048];
        for (i, b) in iso[2048..4096].iter_mut().enumerate() {
            *b = (i as u8).wrapping_mul(11) ^ 0x3C;
        }
        let expected = iso[2048..4096].to_vec();
        secondary.lock().unwrap().attach_cdrom(Arc::new(iso));

        let mut mem = VecMem::new(0x10_0000);
        write_prd(&mut mem, 0x1000, 0x8000, 2048, true);
        let mut bmdma = Piix3IdeBmdma::new(mem, primary, secondary.clone());
        for (i, b) in 0x1000u32.to_le_bytes().iter().enumerate() {
            bmdma.write(8 + 4 + i as u16, *b);
        }

        // Issue ATAPI PACKET with Features = 0x01 (DMA) and READ(10) LBA=1, len=1.
        {
            let mut ide = secondary.lock().unwrap();
            ide.write(0x176, 0xE0);
            ide.write(0x171, 0x01); // DMA bit
            ide.write(0x177, 0xA0); // CMD_PACKET
            let pkt: [u8; 12] = [0x28, 0, 0, 0, 0, 1, 0, 0, 1, 0, 0, 0];
            for chunk in pkt.chunks_exact(2) {
                ide.write16(0x170, u16::from_le_bytes([chunk[0], chunk[1]]));
            }
        }
        bmdma.write(8, BM_CMD_START | BM_CMD_TO_MEM);
        assert_eq!(
            bmdma.read(10) & (BM_STATUS_ACTIVE | BM_STATUS_ERROR | BM_STATUS_IRQ),
            BM_STATUS_IRQ
        );
        let mut got = vec![0u8; 2048];
        assert!(bmdma.mem.read(0x8000, &mut got));
        assert_eq!(got, expected);
    }
}
