//! ARM PrimeCell Real Time Clock (`PL031`, `ARM DDI 0224B`).

use serde::{Deserialize, Serialize};

const PERIPH_AND_PCELL_ID: [u8; 8] = [0x31, 0x10, 0x14, 0x00, 0x0D, 0xF0, 0x05, 0xB1];

/// Deterministic 1 Hz Real Time Clock peripheral.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Pl031Rtc {
    pub counter_sec: u32,
    pub match_sec: u32,
    pub load_sec: u32,
    pub cr: u32,
    pub imsc: u32,
    pub ris: bool,
    pub subsec_cycles: u32,
}

impl Default for Pl031Rtc {
    fn default() -> Self {
        Self::new()
    }
}

impl Pl031Rtc {
    /// Nominal ticks per simulated 1 Hz RTC second (`1_000_000` 1 MHz timer ticks).
    pub const CYCLES_PER_SEC: u32 = 1_000_000;

    pub const fn new() -> Self {
        Self {
            counter_sec: 1_700_000_000,
            match_sec: 0,
            load_sec: 0,
            cr: 1,
            imsc: 0,
            ris: false,
            subsec_cycles: 0,
        }
    }

    #[inline]
    pub const fn irq_pending(&self) -> bool {
        self.ris && (self.imsc & 1) != 0
    }

    pub fn tick(&mut self, cycles: u32) {
        if (self.cr & 1) == 0 || cycles == 0 {
            return;
        }
        let total = self.subsec_cycles.saturating_add(cycles);
        let secs = total / Self::CYCLES_PER_SEC;
        self.subsec_cycles = total % Self::CYCLES_PER_SEC;
        for _ in 0..secs {
            self.counter_sec = self.counter_sec.wrapping_add(1);
            if self.counter_sec == self.match_sec {
                self.ris = true;
            }
        }
    }

    pub fn read(&self, offset: u32) -> u32 {
        let off = offset & 0xFFC;
        match off {
            0x000 => self.counter_sec,
            0x004 => self.match_sec,
            0x008 => self.load_sec,
            0x00C => self.cr & 1,
            0x010 => self.imsc & 1,
            0x014 => u32::from(self.ris),
            0x018 => u32::from(self.irq_pending()),
            0xFE0..=0xFFC => u32::from(PERIPH_AND_PCELL_ID[((off - 0xFE0) >> 2) as usize]),
            _ => 0,
        }
    }

    pub fn write(&mut self, offset: u32, value: u32) {
        match offset & 0xFFC {
            0x004 => self.match_sec = value,
            0x008 => {
                self.load_sec = value;
                self.counter_sec = value;
            }
            0x00C => self.cr = value & 1,
            0x010 => self.imsc = value & 1,
            0x01C => {
                if (value & 1) != 0 {
                    self.ris = false;
                }
            }
            _ => {}
        }
    }
}
