//! XEKC1 maps these ports at 0xf9200000 and 0xf9300000 (table at
//! 0x001199a4). The panel probe at 0x0026f38c reads a dummy halfword
//! before each ID. The 0xac/0x11 variant selects table 0x003c32e8.
use std::sync::Arc;

use rax_core::{Error, Result};
use serde::{Deserialize, Serialize};

use crate::bus::MmioDevice;

/// Physical address of the command port.
pub const COMMAND: u64 = 0x3000_0000;
/// Physical address of the data port.
pub const DATA: u64 = 0x3010_0000;
const WIDTH: u16 = 240;
const HEIGHT: u16 = 320;
const PIXELS: usize = WIDTH as usize * HEIGHT as usize;

#[derive(Serialize, Deserialize)]
pub struct Panel {
    command: u8,
    dummy: bool,
    awake: bool,
    enabled: bool,
    mode: u8,
    params: [u8; 4],
    count: u8,
    cols: [u16; 2],
    rows: [u16; 2],
    x: u16,
    y: u16,
    ram: Vec<u16>,
    ready: bool,
}

impl Default for Panel {
    fn default() -> Self {
        Self {
            command: 0,
            dummy: false,
            awake: false,
            enabled: false,
            mode: 0,
            params: [0; 4],
            count: 0,
            cols: [0, WIDTH - 1],
            rows: [0, HEIGHT - 1],
            x: 0,
            y: 0,
            ram: vec![0; PIXELS],
            ready: false,
        }
    }
}

fn invalid() -> Error {
    Error::Emulator("unsupported GT-B2710 LCD transaction".into())
}

impl Panel {
    /// Reject invalid saved state and schedule a frame for the host.
    pub fn prepare_restore(&mut self) -> Result<()> {
        if self.ram.len() != PIXELS
            || self.count > 4
            || self.mode & 0x20 != 0
            || self.cols[0] > self.cols[1]
            || self.cols[1] >= WIDTH
            || self.rows[0] > self.rows[1]
            || self.rows[1] >= HEIGHT
            || self.x >= WIDTH
            || self.y >= HEIGHT
        {
            return Err(invalid());
        }
        // Host frames are invalidated on restore. Republish on the first tick.
        self.ready |= self.enabled && self.awake;
        Ok(())
    }
    /// Take the completed frame as packed little-endian XRGB8888, if one is due.
    pub fn frame(&mut self) -> Option<Arc<[u8]>> {
        if !std::mem::take(&mut self.ready) {
            return None;
        }
        let mut pixels = vec![0; PIXELS * 4];
        if self.enabled && self.awake {
            for (dst, &word) in pixels.chunks_exact_mut(4).zip(&self.ram) {
                let r = (word >> 11) as u8;
                let g = ((word >> 5) & 63) as u8;
                let b = (word & 31) as u8;
                dst[0] = (b << 3) | (b >> 2);
                dst[1] = (g << 2) | (g >> 4);
                dst[2] = (r << 3) | (r >> 2);
            }
        }
        Some(pixels.into())
    }
    fn select(&mut self, cmd: u8) -> Result<()> {
        match cmd {
            0x01 => *self = Self::default(),
            0x10 | 0x11 => self.awake = cmd == 0x11,
            0x28 | 0x29 => self.enabled = cmd == 0x29,
            0x2c => {
                self.x = self.cols[0];
                self.y = self.rows[0];
            }
            0xdb | 0xdc => self.dummy = true,
            0x2a | 0x2b | 0x35 | 0x36 | 0x3a | 0x3c | 0xf0 | 0xf2 | 0xf4..=0xf7 | 0xf9..=0xfb => (),
            _ => return Err(invalid()),
        }
        if matches!(cmd, 0x01 | 0x10 | 0x11 | 0x28 | 0x29) {
            self.ready = true;
        }
        self.command = cmd;
        self.count = 0;
        Ok(())
    }
    fn data(&mut self, value: u16) -> Result<()> {
        match self.command {
            0x2a | 0x2b if self.count < 4 => {
                self.params[self.count as usize] = value.try_into().map_err(|_| invalid())?;
                if self.count == 3 {
                    let [a, b, c, d] = self.params;
                    let range = [u16::from_be_bytes([a, b]), u16::from_be_bytes([c, d])];
                    let column = self.command == 0x2a;
                    if range[0] > range[1] || range[1] >= if column { WIDTH } else { HEIGHT } {
                        return Err(invalid());
                    }
                    if column {
                        self.cols = range;
                    } else {
                        self.rows = range;
                    }
                }
                self.count += 1;
            }
            0x36 if value <= 255 && value & 0x20 == 0 => self.mode = value as u8,
            0x3a if matches!(value, 0x05 | 0x55) => (),
            // No analog, gamma or tearing-effect timing model.
            0x35 | 0xf0 | 0xf2 | 0xf4..=0xf7 | 0xf9..=0xfb if value <= 255 => (),
            0x2c | 0x3c => {
                let x = if self.mode & 0x40 != 0 {
                    WIDTH - 1 - self.x
                } else {
                    self.x
                };
                let y = if self.mode & 0x80 != 0 {
                    HEIGHT - 1 - self.y
                } else {
                    self.y
                };
                self.ram[y as usize * WIDTH as usize + x as usize] = if self.mode & 8 != 0 {
                    (value << 11) | (value & 0x07e0) | (value >> 11)
                } else {
                    value
                };
                if self.x >= self.cols[1] {
                    self.x = self.cols[0];
                    if self.y >= self.rows[1] {
                        self.y = self.rows[0];
                        self.ready = self.awake && self.enabled;
                    } else {
                        self.y += 1;
                    }
                } else {
                    self.x += 1;
                }
            }
            _ => return Err(invalid()),
        }
        Ok(())
    }
}

impl MmioDevice for Panel {
    fn read(&mut self, addr: u64, data: &mut [u8]) {
        if self.try_read(addr, data).is_err() {
            data.fill(0xff);
        }
    }
    fn write(&mut self, addr: u64, data: &[u8]) {
        let _ = self.try_write(addr, data);
    }
    fn try_read(&mut self, addr: u64, data: &mut [u8]) -> Result<()> {
        if addr != DATA || data.len() != 2 {
            return Err(invalid());
        }
        let id: u16 = match self.command {
            0xdb => 0xac,
            0xdc => 0x11,
            _ => return Err(invalid()),
        };
        let result = if std::mem::take(&mut self.dummy) {
            0
        } else {
            id
        };
        data.copy_from_slice(&result.to_le_bytes());
        Ok(())
    }
    fn try_write(&mut self, addr: u64, data: &[u8]) -> Result<()> {
        let value = u16::from_le_bytes(data.try_into().map_err(|_| invalid())?);
        match addr {
            COMMAND => self.select(value.try_into().map_err(|_| invalid())?),
            DATA => self.data(value),
            _ => Err(invalid()),
        }
    }
}
