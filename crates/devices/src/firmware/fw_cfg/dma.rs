//! QEMU fw_cfg DMA interface (`0x0514..=0x051B`) operating over `DeviceMemory`.

use super::{FW_CFG_PORT_DMA_HI, FW_CFG_PORT_DMA_LO_END, FwCfg};

/// DMA control register flags (big-endian `u32` at descriptor offset 0).
pub const FW_CFG_DMA_CTL_ERROR: u32 = 1 << 0;
pub const FW_CFG_DMA_CTL_READ: u32 = 1 << 1;
pub const FW_CFG_DMA_CTL_SKIP: u32 = 1 << 2;
pub const FW_CFG_DMA_CTL_SELECT: u32 = 1 << 3;
pub const FW_CFG_DMA_CTL_WRITE: u32 = 1 << 4;

/// 8-byte ASCII signature returned by reading `0x0514..=0x051B`.
const DMA_SIGNATURE: &[u8; 8] = b"QEMU CFG";

/// Bounded chunk size for DMA reads into guest RAM (64 KiB).
const DMA_CHUNK_BYTES: usize = 64 * 1024;

impl FwCfg {
    pub(super) fn read_dma_port(&self, port: u16) -> u8 {
        if self.id & super::FW_CFG_FEATURE_DMA == 0 {
            return 0xFF;
        }
        let idx = (port - FW_CFG_PORT_DMA_HI) as usize;
        DMA_SIGNATURE.get(idx).copied().unwrap_or(0xFF)
    }

    pub(super) fn write_dma_port(&mut self, port: u16, value: u8) {
        if self.id & super::FW_CFG_FEATURE_DMA == 0 {
            return;
        }
        let byte_idx = (port - FW_CFG_PORT_DMA_HI) as u32;
        let shift = (7 - byte_idx) * 8;
        self.dma_addr = (self.dma_addr & !(0xFFu64 << shift)) | (u64::from(value) << shift);
        if port == FW_CFG_PORT_DMA_LO_END {
            let desc_addr = std::mem::take(&mut self.dma_addr);
            self.execute_dma(desc_addr);
        }
    }

    fn execute_dma(&mut self, desc_addr: u64) {
        let Some(memory) = self.memory.clone() else {
            return;
        };
        let mut raw_desc = [0u8; 16];
        if memory.read(desc_addr, &mut raw_desc).is_err() {
            return;
        }
        let control = u32::from_be_bytes([raw_desc[0], raw_desc[1], raw_desc[2], raw_desc[3]]);
        let length = u32::from_be_bytes([raw_desc[4], raw_desc[5], raw_desc[6], raw_desc[7]]);
        let guest_addr = u64::from_be_bytes([
            raw_desc[8],
            raw_desc[9],
            raw_desc[10],
            raw_desc[11],
            raw_desc[12],
            raw_desc[13],
            raw_desc[14],
            raw_desc[15],
        ]);

        if control & FW_CFG_DMA_CTL_SELECT != 0 {
            self.select((control >> 16) as u16);
        }

        let mut status = 0u32;
        let total = length as usize;

        if control & FW_CFG_DMA_CTL_READ != 0 {
            let mut remaining = total;
            let mut dst = guest_addr;
            let mut scratch = vec![0u8; remaining.min(DMA_CHUNK_BYTES)];
            while remaining > 0 {
                let chunk_len = remaining.min(scratch.len());
                let slice = &mut scratch[..chunk_len];
                if let Some(item) = self.items.get(&self.selector) {
                    let avail = item.len().saturating_sub(self.offset).min(chunk_len);
                    if avail > 0 {
                        slice[..avail].copy_from_slice(&item[self.offset..self.offset + avail]);
                    }
                    if avail < chunk_len {
                        slice[avail..].fill(0);
                    }
                } else {
                    slice.fill(0);
                }
                if memory.write(dst, slice).is_err() {
                    status = FW_CFG_DMA_CTL_ERROR;
                    break;
                }
                self.offset = self.offset.saturating_add(chunk_len);
                dst = dst.wrapping_add(chunk_len as u64);
                remaining -= chunk_len;
            }
        } else if control & FW_CFG_DMA_CTL_SKIP != 0 {
            self.offset = self.offset.saturating_add(total);
        } else if control & FW_CFG_DMA_CTL_WRITE != 0 {
            // Read-only fw_cfg items report DMA error per QEMU fw_cfg specification.
            status = FW_CFG_DMA_CTL_ERROR;
        }

        let _ = memory.write(desc_addr, &status.to_be_bytes());
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bus::IoDevice;
    use rax_memory::reservations::DeviceMemory;
    use std::sync::Arc;
    use vm_memory::{Bytes, GuestAddress, GuestMemoryMmap};

    fn write_be32(dev: &mut FwCfg, base_port: u16, val: u32) {
        let bytes = val.to_be_bytes();
        for (i, b) in bytes.into_iter().enumerate() {
            dev.write(base_port + i as u16, b);
        }
    }

    #[test]
    fn dma_signature_select_read_skip_and_write_error() {
        let mem = Arc::new(GuestMemoryMmap::from_ranges(&[(GuestAddress(0), 65536)]).unwrap());
        let dev_mem = DeviceMemory::new(mem.clone());
        let mut cfg = FwCfg::new();
        cfg.attach_memory(dev_mem);
        let sel = cfg.add_file("etc/test", b"HelloDMAWorld!".to_vec());

        // Signature on 0x514..=0x51B reads "QEMU CFG".
        let sig: Vec<u8> = (0x514..=0x51B).map(|p| cfg.read(p)).collect();
        assert_eq!(&sig, b"QEMU CFG");

        // Descriptor at 0x1000: SELECT(sel) | READ, length 5 -> 0x2000.
        let mut desc = [0u8; 16];
        let ctl = (u32::from(sel) << 16) | FW_CFG_DMA_CTL_SELECT | FW_CFG_DMA_CTL_READ;
        desc[0..4].copy_from_slice(&ctl.to_be_bytes());
        desc[4..8].copy_from_slice(&5u32.to_be_bytes());
        desc[8..16].copy_from_slice(&0x2000u64.to_be_bytes());
        mem.write_slice(&desc, GuestAddress(0x1000)).unwrap();

        write_be32(&mut cfg, 0x518, 0x1000);

        let mut ctl_after = [0u8; 4];
        mem.read_slice(&mut ctl_after, GuestAddress(0x1000))
            .unwrap();
        assert_eq!(u32::from_be_bytes(ctl_after), 0);

        let mut out = [0u8; 5];
        mem.read_slice(&mut out, GuestAddress(0x2000)).unwrap();
        assert_eq!(&out, b"Hello");

        // SKIP 3 bytes ("DMA"), then READ 6 bytes ("World!") + 2 zero-padded bytes.
        desc[0..4].copy_from_slice(&FW_CFG_DMA_CTL_SKIP.to_be_bytes());
        desc[4..8].copy_from_slice(&3u32.to_be_bytes());
        desc[8..16].copy_from_slice(&0u64.to_be_bytes());
        mem.write_slice(&desc, GuestAddress(0x1000)).unwrap();
        write_be32(&mut cfg, 0x518, 0x1000);

        desc[0..4].copy_from_slice(&FW_CFG_DMA_CTL_READ.to_be_bytes());
        desc[4..8].copy_from_slice(&8u32.to_be_bytes());
        desc[8..16].copy_from_slice(&0x2100u64.to_be_bytes());
        mem.write_slice(&desc, GuestAddress(0x1000)).unwrap();
        write_be32(&mut cfg, 0x518, 0x1000);

        let mut out2 = [0xAAu8; 8];
        mem.read_slice(&mut out2, GuestAddress(0x2100)).unwrap();
        assert_eq!(&out2, b"World!\0\0");

        // WRITE returns FW_CFG_DMA_CTL_ERROR.
        desc[0..4].copy_from_slice(&FW_CFG_DMA_CTL_WRITE.to_be_bytes());
        desc[4..8].copy_from_slice(&4u32.to_be_bytes());
        desc[8..16].copy_from_slice(&0x2200u64.to_be_bytes());
        mem.write_slice(&desc, GuestAddress(0x1000)).unwrap();
        write_be32(&mut cfg, 0x518, 0x1000);
        mem.read_slice(&mut ctl_after, GuestAddress(0x1000))
            .unwrap();
        assert_eq!(u32::from_be_bytes(ctl_after), FW_CFG_DMA_CTL_ERROR);
    }
}
