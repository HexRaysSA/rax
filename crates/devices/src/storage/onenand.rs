//! Synchronous Samsung OneNAND. Optional spare bytes follow the entire main
//! area, 16 bytes per 512-byte sector in ascending order. Register numbers are
//! 16-bit word indexes from Linux include/linux/mtd/onenand_regs.h.
//! XEKC1 OSBL 0x034ba460 selects SA1, SA2, SA8 and a 2 KiB data buffer.
use super::block::BlockBackend;
use crate::interconnect::bus::MmioDevice;
use rax_core::error::{Error, Result};
use serde::{Deserialize, Serialize};
use std::sync::{Arc, Mutex};

pub type Medium = Arc<Mutex<Box<dyn BlockBackend>>>;
const PAGE: usize = 2048;
const BLOCK: usize = 64 * PAGE;
pub const WINDOW: u64 = 0x20000;

#[derive(Clone, Serialize, Deserialize)]
pub struct State {
    data: Vec<u8>,
    spare: Vec<u8>,
    block: u16,
    unlock_block: u16,
    page: u16,
    buffer: u16,
    config: u16,
    status: u16,
    interrupt: u16,
}
impl Default for State {
    fn default() -> Self {
        Self {
            data: vec![0xff; 2 * PAGE],
            spare: vec![0xff; 128],
            block: 0,
            unlock_block: 0,
            page: 0,
            buffer: 0x800,
            config: 0,
            status: 0,
            interrupt: 0x8010,
        }
    }
}
pub struct OneNand {
    base: u64,
    media: Medium,
    id: u16,
    main: u64,
    pub state: State,
}

impl OneNand {
    pub fn media_identity(&self) -> Result<[u8; 32]> {
        let mut disk = self.media.lock().map_err(|_| fault())?;
        disk.flush()?;
        Ok(disk.identity()?)
    }
}

fn fault() -> Error {
    Error::Emulator("unsupported OneNAND transaction".into())
}

impl OneNand {
    pub fn new(base: u64, media: Medium, state: State) -> Result<Self> {
        if state.data.len() != 2 * PAGE
            || state.spare.len() != 128
            || base.checked_add(WINDOW).is_none()
        {
            return Err(fault());
        }
        // IDs from the Samsung part table at XEKC1 OSBL +0x61b68 and +0x61c18.
        let (id, main) = match media.lock().map_err(|_| fault())?.capacity() {
            0x0800_0000 | 0x0840_0000 => (0x34, 0x0800_0000),
            0x1000_0000 | 0x1080_0000 => (0x44, 0x1000_0000),
            _ => {
                return Err(Error::InvalidConfig(
                    "OneNAND requires 128 or 256 MiB main area".into(),
                ));
            }
        };
        Ok(Self {
            base,
            media,
            id,
            main,
            state,
        })
    }
    fn command(&mut self, cmd: u16) -> Result<()> {
        if cmd == 0xf0 {
            self.state = State::default();
            return Ok(());
        }
        let s = &mut self.state;
        let mut disk = self.media.lock().map_err(|_| fault())?;
        let block = u64::from(s.block) * BLOCK as u64;
        // SLC sectors are 512 bytes. A zero BSC encodes four sectors.
        let sectors = match s.buffer & 3 {
            0 => 4,
            n => n,
        };
        let pos = block + u64::from(s.page) * 512;
        let event = match cmd {
            0 | 0x13 => 0x80,
            0x80 | 0x1a => 0x40,
            0x23 => 0, // Already unlocked.
            0x94 => 0x20,
            _ => return Err(fault()),
        };
        let has_spare = disk.capacity() > self.main;
        let target = if cmd == 0x23 {
            u64::from(s.unlock_block) * BLOCK as u64
        } else {
            block
        };
        if target >= self.main
            || (cmd == 0x1a && !has_spare)
            || (!matches!(cmd, 0x94 | 0x23)
                && (s.page > 0xff
                    || s.buffer & !0x703 != 0x800
                    || (s.page & 3) + sectors > 4
                    || ((s.buffer >> 8) & 3) + sectors > 4))
        {
            s.status = 0x400;
            s.interrupt = 0x8000 | event;
            return Ok(());
        }
        let result = (|| -> std::io::Result<()> {
            if cmd == 0x23 {
                return Ok(());
            }
            if cmd == 0x94 {
                disk.write_at(block, &vec![0xff; BLOCK])?;
                if has_spare {
                    disk.write_at(self.main + block / 32, &[0xff; BLOCK / 32])?;
                }
                return Ok(());
            }
            let first = usize::from((s.buffer >> 8) & 7);
            let end = first + usize::from(sectors);
            let program = matches!(cmd, 0x80 | 0x1a);
            let mut transfer = |at, bank: &mut [u8]| {
                if !program {
                    return disk.read_at(at, bank);
                }
                let old = &mut [0; PAGE][..bank.len()];
                disk.read_at(at, old)?;
                for (dst, src) in old.iter_mut().zip(bank.iter()) {
                    *dst &= *src;
                }
                disk.write_at(at, old)
            };
            if matches!(cmd, 0 | 0x80) {
                transfer(pos, &mut s.data[first * 512..end * 512])?;
            }
            let spare = &mut s.spare[first * 16..end * 16];
            if has_spare {
                transfer(self.main + pos / 32, spare)?;
            } else if !program {
                spare.fill(0xff);
            }
            Ok(())
        })();
        s.status = if result.is_err() { 0x400 } else { 0 };
        s.interrupt = 0x8000 | event;
        Ok(())
    }

    fn offset(&self, address: u64, n: usize) -> Result<usize> {
        let off = address.checked_sub(self.base).ok_or_else(fault)?;
        if off >= WINDOW || !matches!(n, 1 | 2 | 4) || off % n as u64 != 0 {
            return Err(fault());
        }
        Ok(off as usize)
    }
}
impl MmioDevice for OneNand {
    fn read(&mut self, addr: u64, data: &mut [u8]) {
        if self.try_read(addr, data).is_err() {
            data.fill(0xff);
        }
    }
    fn write(&mut self, addr: u64, data: &[u8]) {
        let _ = self.try_write(addr, data);
    }
    fn try_read(&mut self, addr: u64, data: &mut [u8]) -> Result<()> {
        let off = self.offset(addr, data.len())?;
        let s = &self.state;
        if (0x10020..0x100a0).contains(&off) {
            data.copy_from_slice(&s.spare[off - 0x10020..off - 0x10020 + data.len()]);
            return Ok(());
        }
        if (0x400..0x1400).contains(&off) {
            data.copy_from_slice(&s.data[off - 0x400..off - 0x400 + data.len()]);
            return Ok(());
        }
        if data.len() != 2 {
            return Err(fault());
        }
        let value = match off / 2 {
            0xf000 => 0xec,
            0xf001 => self.id,
            0xf002 => 0,
            0xf003 => 0x400,
            0xf004 => 0x100,
            0xf005 => 0x201,
            0xf006 => 0,
            0xf100 => s.block,
            0xf101 => 0,
            0xf107 => s.page,
            0xf200 => s.buffer,
            0xf221 => s.config,
            0xf240 => s.status,
            0xf241 => s.interrupt,
            0xf24c => s.unlock_block,
            0xf24e => 4,
            0xff00 => 0,
            _ => return Err(fault()),
        };
        data.copy_from_slice(&value.to_le_bytes());
        Ok(())
    }
    fn try_write(&mut self, addr: u64, data: &[u8]) -> Result<()> {
        let off = self.offset(addr, data.len())?;
        if (0x10020..0x100a0).contains(&off) {
            self.state.spare[off - 0x10020..off - 0x10020 + data.len()].copy_from_slice(data);
            return Ok(());
        }
        if (0x400..0x1400).contains(&off) {
            self.state.data[off - 0x400..off - 0x400 + data.len()].copy_from_slice(data);
            return Ok(());
        }
        let value = u16::from_le_bytes(data.try_into().map_err(|_| fault())?);
        match off / 2 {
            // Both advertised parts are single-die. XEKC1 0x00a63612
            // still drives DDP select on SA2 and SA1 during probing.
            0xf100 => self.state.block = value & 0x7fff,
            0xf101 if value & 0x7fff == 0 => (),
            0xf107 => self.state.page = value,
            0xf200 => self.state.buffer = value,
            0xf220 => return self.command(value),
            0xf221 => self.state.config = value,
            0xf241 if value == 0 => self.state.interrupt = 0,
            0xf24c => self.state.unlock_block = value,
            _ => return Err(fault()),
        }
        Ok(())
    }
}
