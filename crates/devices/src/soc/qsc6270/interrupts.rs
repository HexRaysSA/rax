//! Interrupt controller, sampled slow clock and watchdog kick.

use rax_core::{Error, Result};
use serde::{Deserialize, Serialize};

use crate::bus::MmioDevice;

// OKL4 XEKC1 0xf000e108 and 0xf000e234 split the two enable/clear
// banks at source 25. 0xf000e0a0 programs the trampoline priority word.
#[derive(Default, Serialize, Deserialize)]
pub struct Interrupts {
    enabled: [u32; 2],
    pending: [u32; 2],
    priority: u32,
    last_kick: u64,
    timer_control: u32,
    now: u64,
}
impl Interrupts {
    /// Set the virtual time in nanoseconds that the slow clock reports.
    pub fn set_time(&mut self, now: u64) {
        self.now = now;
    }

    pub fn irq(&self) -> bool {
        self.pending
            .iter()
            .zip(self.enabled)
            .any(|(p, mask)| *p & mask != 0)
    }
}
impl MmioDevice for Interrupts {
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
            return Err(Error::Emulator("expected word".into()));
        }
        let value = match addr {
            0x80006030 => self.enabled[0],
            0x80006034 => self.enabled[1],
            0x80006594 => self.priority,
            0x80010034 => self.timer_control,
            // Slow clock counter sampled twice at 0xf000e344.
            0x80034008 => ((u128::from(self.now) * 32768) / 1_000_000_000) as u32,
            _ => return Err(Error::Emulator("unmodeled QSC6270 register".into())),
        };
        data.copy_from_slice(&value.to_le_bytes());
        Ok(())
    }
    fn try_write(&mut self, addr: u64, data: &[u8]) -> Result<()> {
        let word = u32::from_le_bytes(
            data.try_into()
                .map_err(|_| Error::Emulator("expected word".into()))?,
        );
        match addr {
            0x80006000 => self.pending[0] &= !word,
            0x80006004 => self.pending[1] &= !word,
            0x80006030 => self.enabled[0] = word,
            0x80006034 => self.enabled[1] = word,
            0x80006594 => self.priority = word,
            0x80010034 => self.timer_control = word,
            0x8003400c if word & 1 != 0 => self.last_kick = self.now,
            _ => return Err(Error::Emulator("unmodeled QSC6270 register".into())),
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The clear and enable words of each bank.
    const BANKS: [(u64, u64); 2] = [(0x8000_6000, 0x8000_6030), (0x8000_6004, 0x8000_6034)];

    #[test]
    fn irq_follows_the_enable_and_clear_words_of_each_bank() {
        for (bank, (clear, enable)) in BANKS.into_iter().enumerate() {
            let mut interrupts = Interrupts::default();
            interrupts.pending[bank] = 0b11;
            assert!(!interrupts.irq());

            interrupts
                .try_write(BANKS[1 - bank].1, &u32::MAX.to_le_bytes())
                .unwrap();
            assert!(!interrupts.irq(), "bank={bank}");

            interrupts.try_write(enable, &[0b10, 0, 0, 0]).unwrap();
            let mut data = [0; 4];
            interrupts.try_read(enable, &mut data).unwrap();
            assert_eq!(data, [0b10, 0, 0, 0]);
            assert!(interrupts.irq(), "bank={bank}");

            // A one clears its source. A zero leaves the source pending.
            interrupts.try_write(clear, &[0b01, 0, 0, 0]).unwrap();
            assert!(interrupts.irq(), "bank={bank}");
            interrupts.try_write(clear, &[0b10, 0, 0, 0]).unwrap();
            assert!(!interrupts.irq(), "bank={bank}");
        }
    }

    #[test]
    fn slow_clock_counts_32768_ticks_per_second() {
        let mut interrupts = Interrupts::default();
        let mut data = [0; 4];
        for (now, ticks) in [
            (0, 0),
            (30_517, 0),
            (30_518, 1),
            (1_000_000_000, 32_768),
            // 2^17 seconds hold 2^32 ticks, where the counter wraps.
            (131_072_000_000_000, 0),
        ] {
            interrupts.set_time(now);
            interrupts.try_read(0x8003_4008, &mut data).unwrap();
            assert_eq!(u32::from_le_bytes(data), ticks, "now={now}");
        }
    }

    #[test]
    fn unmodeled_registers_and_widths_fault() {
        let mut interrupts = Interrupts::default();
        assert!(interrupts.try_read(0x8000_6030, &mut [0; 2]).is_err());
        assert!(interrupts.try_write(0x8000_6030, &[0; 2]).is_err());
        assert!(interrupts.try_read(0x8000_6000, &mut [0; 4]).is_err());
        assert!(interrupts.try_write(0x8003_4008, &[0; 4]).is_err());
        assert_eq!(interrupts.enabled, [0; 2]);
    }
}
