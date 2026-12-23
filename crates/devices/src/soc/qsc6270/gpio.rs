//! XEKC1 bank descriptors at 0x01a04610 (24 bytes each). The driver
//! saves OUT at 0x00968c52, reads IN at 0x00968ca0, and updates OE and
//! indexed pin configuration at 0x00968dd6..0x00968e96.
use rax_core::{Error, Result};
use serde::{Deserialize, Serialize};

use crate::bus::MmioDevice;

/// Physical address of each register block.
pub const BASES: [u64; 2] = [0x8000_a000, 0x8402_2000];
const MASKS: [u32; 5] = [0x01f8_01fe, 0xffff_e1c0, 0x3fff, 0xfe07_fe01, 0x1e3f];

#[derive(Default, Serialize, Deserialize)]
pub struct Gpio {
    output: [u32; 5],
    enabled: [u32; 5],
    select: [u8; 2],
    config: [[u8; 32]; 3],
}

fn fault() -> Error {
    Error::Emulator("unsupported QSC GPIO register".into())
}

fn decode(addr: u64) -> Result<(usize, usize)> {
    if addr % 4 == 0 {
        for (port, base) in BASES.into_iter().enumerate() {
            if let Some(offset @ 0..=0x28) = addr.checked_sub(base) {
                return Ok((port, offset as usize));
            }
        }
    }
    Err(fault())
}

impl Gpio {
    /// Reject saved latches of missing pins, and pin selectors or configuration
    /// values out of range.
    pub fn validate(&self) -> Result<()> {
        for (i, mask) in MASKS.into_iter().enumerate() {
            if (self.output[i] | self.enabled[i]) & !mask != 0 {
                return Err(fault());
            }
        }
        if self.select.iter().any(|&v| v >= 78) || self.config.iter().flatten().any(|&v| v > 63) {
            return Err(fault());
        }
        Ok(())
    }

    fn selected(&mut self, port: usize) -> &mut u8 {
        let pin = usize::from(self.select[port]);
        &mut self.config[pin / 32][pin % 32]
    }
}

impl MmioDevice for Gpio {
    fn read(&mut self, addr: u64, data: &mut [u8]) {
        if self.try_read(addr, data).is_err() {
            data.fill(0xff);
        }
    }
    fn write(&mut self, addr: u64, data: &[u8]) {
        let _ = self.try_write(addr, data);
    }
    fn try_read(&mut self, addr: u64, data: &mut [u8]) -> Result<()> {
        if data.len() != 4 {
            return Err(fault());
        }
        let (port, off) = decode(addr)?;
        let bank = port * 3;
        let value = match off {
            0..=8 if bank + off / 4 < 5 => self.output[bank + off / 4],
            0x0c..=0x14 if bank + (off - 12) / 4 < 5 => self.enabled[bank + (off - 12) / 4],
            0x18 => u32::from(self.select[port]),
            0x1c => u32::from(*self.selected(port)),
            0x20..=0x28 if bank + (off - 32) / 4 < 5 => {
                // Undriven external pins are low. Driven pins read back the latch.
                let i = bank + (off - 32) / 4;
                self.output[i] & self.enabled[i]
            }
            _ => return Err(fault()),
        };
        data.copy_from_slice(&value.to_le_bytes());
        Ok(())
    }
    fn try_write(&mut self, addr: u64, data: &[u8]) -> Result<()> {
        let word = u32::from_le_bytes(data.try_into().map_err(|_| fault())?);
        let (port, off) = decode(addr)?;
        let bank = port * 3;
        match off {
            0..=8 if bank + off / 4 < 5 => {
                let i = bank + off / 4;
                self.output[i] = word & MASKS[i];
            }
            0x0c..=0x14 if bank + (off - 12) / 4 < 5 => {
                let i = bank + (off - 12) / 4;
                self.enabled[i] = word & MASKS[i];
            }
            0x18 if word < 78 => self.select[port] = word as u8,
            0x1c => *self.selected(port) = (word & 63) as u8,
            _ => return Err(fault()),
        }
        Ok(())
    }
}

#[test]
fn banks_and_pin_select_are_independent() {
    let mut gpio = Gpio::default();
    let mut data = [0; 4];
    for (port, base) in BASES.into_iter().enumerate() {
        gpio.try_read(base + 12, &mut data).unwrap();
        assert_eq!(data, [0; 4]);
        gpio.try_write(base, &u32::MAX.to_le_bytes()).unwrap();
        gpio.try_write(base + 12, &u32::MAX.to_le_bytes()).unwrap();
        gpio.try_read(base + 32, &mut data).unwrap();
        assert_eq!(u32::from_le_bytes(data), MASKS[port * 3]);
        gpio.try_write(base + 24, &[port as u8 + 1, 0, 0, 0])
            .unwrap();
        gpio.try_write(base + 28, &[port as u8 + 5, 0, 0, 0])
            .unwrap();
        assert!(gpio.try_write(base + 32, &data).is_err());
    }
    gpio.try_read(BASES[0] + 28, &mut data).unwrap();
    assert_eq!(data, [5, 0, 0, 0]);
    assert!(gpio.try_read(BASES[1] + 20, &mut data).is_err());
    assert!(gpio.try_write(BASES[0] + 24, &[78, 0, 0, 0]).is_err());
    gpio.validate().unwrap();
}
