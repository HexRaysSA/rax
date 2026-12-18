//! ARM Dual-Timer Module (`SP804`, `ARM DDI 0271D`).
//!
//! Models two independent 16/32-bit down-counters (`0x00..=0x1C` and `0x20..=0x3C`)
//! supporting free-running, periodic, and one-shot modes, `/1`, `/16`, and `/256`
//! prescalers, background reload (`TimerXBGLoad`), interrupt masking, and PrimeCell IDs.

use serde::{Deserialize, Serialize};

const PERIPH_AND_PCELL_ID: [u8; 8] = [0x04, 0x18, 0x14, 0x00, 0x0D, 0xF0, 0x05, 0xB1];

const CTRL_ONESHOT: u32 = 1 << 0;
const CTRL_SIZE_32: u32 = 1 << 1;
const CTRL_INT_EN: u32 = 1 << 5;
const CTRL_PERIODIC: u32 = 1 << 6;
const CTRL_ENABLE: u32 = 1 << 7;

/// Single SP804 / Integrator timer channel.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Sp804Channel {
    pub load: u32,
    pub value: u32,
    pub control: u32,
    pub ris: bool,
    pub prescale_rem: u32,
    pub halted_oneshot: bool,
}

impl Default for Sp804Channel {
    fn default() -> Self {
        Self::new()
    }
}

impl Sp804Channel {
    pub const fn new() -> Self {
        Self {
            load: 0,
            value: 0xFFFF_FFFF,
            // ARM DDI 0271D Table 3-1: IntEnable (bit 5) resets to 1.
            control: CTRL_INT_EN,
            ris: false,
            prescale_rem: 0,
            halted_oneshot: false,
        }
    }

    #[inline]
    pub const fn irq_pending(&self) -> bool {
        self.ris && (self.control & CTRL_INT_EN) != 0
    }

    #[inline]
    const fn prescale_div(&self) -> u32 {
        match (self.control >> 2) & 0x3 {
            0 => 1,
            1 => 16,
            _ => 256,
        }
    }

    #[inline]
    const fn mask(&self) -> u32 {
        if (self.control & CTRL_SIZE_32) != 0 {
            0xFFFF_FFFF
        } else {
            0x0000_FFFF
        }
    }

    pub fn tick(&mut self, cycles: u32) {
        if (self.control & CTRL_ENABLE) == 0 || self.halted_oneshot || cycles == 0 {
            return;
        }
        let div = self.prescale_div();
        let total = self.prescale_rem.saturating_add(cycles);
        let mut steps = total / div;
        self.prescale_rem = total % div;
        if steps == 0 {
            return;
        }

        let mask = self.mask();
        let cur = self.value & mask;
        if steps <= cur {
            self.value = (cur - steps) & mask;
            if self.value == 0 {
                self.ris = true;
                if (self.control & CTRL_ONESHOT) != 0 {
                    self.halted_oneshot = true;
                }
            }
            return;
        }

        // Crossed zero at least once!
        self.ris = true;
        if (self.control & CTRL_ONESHOT) != 0 {
            self.value = 0;
            self.halted_oneshot = true;
            return;
        }

        steps -= cur + 1;
        let reload = if (self.control & CTRL_PERIODIC) != 0 {
            self.load & mask
        } else {
            mask
        };
        if reload == 0 {
            self.value = 0;
        } else {
            let period = u64::from(reload) + 1;
            let rem = (u64::from(steps) % period) as u32;
            self.value = (reload - rem) & mask;
        }
    }

    pub fn read_reg(&self, reg_off: u32) -> u32 {
        match reg_off {
            0x00 | 0x18 => self.load,
            0x04 => self.value & self.mask(),
            0x08 => self.control & 0xEF,
            0x10 => u32::from(self.ris),
            0x14 => u32::from(self.irq_pending()),
            _ => 0,
        }
    }

    pub fn write_reg(&mut self, reg_off: u32, value: u32) {
        match reg_off {
            0x00 => {
                self.load = value;
                self.value = value;
                self.halted_oneshot = false;
            }
            0x08 => {
                let was_enabled = (self.control & CTRL_ENABLE) != 0;
                self.control = value & 0xEF;
                if !was_enabled && (self.control & CTRL_ENABLE) != 0 {
                    self.halted_oneshot = false;
                }
            }
            0x0C => {
                self.ris = false;
            }
            0x18 => {
                self.load = value;
            }
            _ => {}
        }
    }
}

/// Complete SP804 Dual-Timer APB peripheral (`4 KiB` window).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct Sp804DualTimer {
    pub timer1: Sp804Channel,
    pub timer2: Sp804Channel,
}

impl Sp804DualTimer {
    pub const fn new() -> Self {
        Self {
            timer1: Sp804Channel::new(),
            timer2: Sp804Channel::new(),
        }
    }

    #[inline]
    pub const fn irq_pending(&self) -> bool {
        self.timer1.irq_pending() || self.timer2.irq_pending()
    }

    pub fn tick(&mut self, cycles: u32) {
        self.timer1.tick(cycles);
        self.timer2.tick(cycles);
    }

    pub fn read(&self, offset: u32) -> u32 {
        let off = offset & 0xFFC;
        match off {
            0x000..=0x01C => self.timer1.read_reg(off),
            0x020..=0x03C => self.timer2.read_reg(off - 0x20),
            0xFE0..=0xFFC => u32::from(PERIPH_AND_PCELL_ID[((off - 0xFE0) >> 2) as usize]),
            _ => 0,
        }
    }

    pub fn write(&mut self, offset: u32, value: u32) {
        let off = offset & 0xFFC;
        match off {
            0x000..=0x01C => self.timer1.write_reg(off, value),
            0x020..=0x03C => self.timer2.write_reg(off - 0x20, value),
            _ => {}
        }
    }
}
