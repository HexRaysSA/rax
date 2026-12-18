//! ARM Integrator/CP + CM926EJ-S Core Module (`0x1000_0000`), Primary Interrupt
//! Controller (`PIC`, `0x1400_0000`), Triple Counter-Timers (`0x1300_0000`), and
//! CP Control Field (`0xCB00_0000`) (`ARM DUI 0159B` & `ARM DUI 0221B`).

use serde::{Deserialize, Serialize};

use crate::timer::sp804_timer::Sp804Channel;

/// CM926EJ-S Core Module ID (`0x1000_0000`).
pub const INTEGRATOR_CM926_ID: u32 = 0x4113_9261;
/// Integrator/CP Board Control ID (`0xCB00_0000`).
pub const INTEGRATOR_CP_ID: u32 = 0x3103_4011;
/// `CM_CTRL` bit 2 (`REMAP`): when `0` (reset), `0x0000_0000..0x0003_FFFF` maps boot ROM/flash;
/// when `1`, `0x0000_0000` maps SDRAM directly!
pub const CM_CTRL_REMAP: u32 = 1 << 2;
/// `CM_CTRL` bit 3 (`RESET`): triggers clean board reset/shutdown.
pub const CM_CTRL_RESET: u32 = 1 << 3;
/// `CM_LOCK` unlock magic (`0xA05F`).
pub const CM_LOCK_MAGIC: u32 = 0x0000_A05F;

/// Integrator/CM926EJ-S Core Module registers (`0x1000_0000..0x1000_0FFF`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct IntegratorCmRegs {
    pub osc: u32,
    pub ctrl: u32,
    pub unlocked: bool,
    pub irq_enable: u32,
    pub irq_raw: u32,
    pub soft_int: u32,
    pub reset_requested: bool,
}

impl Default for IntegratorCmRegs {
    fn default() -> Self {
        Self::new()
    }
}

impl IntegratorCmRegs {
    pub const fn new() -> Self {
        Self {
            osc: 0x0102_0028,
            // Default REMAP = 1 for direct SDRAM kernel boot; bare-metal firmware can clear
            // or set REMAP dynamically to test boot-ROM-to-SDRAM remapping!
            ctrl: CM_CTRL_REMAP,
            unlocked: false,
            irq_enable: 0,
            irq_raw: 0,
            soft_int: 0,
            reset_requested: false,
        }
    }

    #[inline]
    pub const fn remap_enabled(&self) -> bool {
        (self.ctrl & CM_CTRL_REMAP) != 0
    }

    pub fn read(&self, offset: u32) -> u32 {
        match offset & 0xFFC {
            0x000 => INTEGRATOR_CM926_ID,
            0x004 => 0x0000_0000, // CM_PROC
            0x008 => self.osc,
            0x00C => self.ctrl,
            0x010 => 0x0005_0000, // CM_STAT
            0x014 => u32::from(self.unlocked),
            0x020 => (self.irq_raw | self.soft_int) & self.irq_enable,
            0x024 => self.irq_raw | self.soft_int,
            0x028 => self.irq_enable,
            0x040 => 0x0000_0022, // CM_SDRAM (128 MiB)
            _ => 0,
        }
    }

    pub fn write(&mut self, offset: u32, value: u32) {
        match offset & 0xFFC {
            0x008 if self.unlocked => self.osc = value,
            0x00C => {
                if (value & CM_CTRL_RESET) != 0 {
                    self.reset_requested = true;
                }
                self.ctrl = value & !CM_CTRL_RESET;
            }
            0x014 => {
                self.unlocked = (value & 0xFFFF) == CM_LOCK_MAGIC;
            }
            0x028 => self.irq_enable |= value,
            0x02C => self.irq_enable &= !value,
            0x030 => self.soft_int |= value,
            0x034 => self.soft_int &= !value,
            _ => {}
        }
    }
}

/// Integrator/CP Primary Interrupt Controller (`PIC`, `0x1400_0000`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct IntegratorPic {
    pub raw_stat: u32,
    pub soft_int: u32,
    pub irq_enable: u32,
    pub fiq_enable: u32,
}

impl IntegratorPic {
    pub const fn new() -> Self {
        Self {
            raw_stat: 0,
            soft_int: 0,
            irq_enable: 0,
            fiq_enable: 0,
        }
    }

    #[inline]
    pub fn set_raw_lines(&mut self, lines: u32) {
        self.raw_stat = lines;
    }

    #[inline]
    pub const fn combined_raw(&self) -> u32 {
        self.raw_stat | self.soft_int
    }

    #[inline]
    pub const fn irq_status(&self) -> u32 {
        self.combined_raw() & self.irq_enable
    }

    #[inline]
    pub const fn fiq_status(&self) -> u32 {
        self.combined_raw() & self.fiq_enable
    }

    #[inline]
    pub const fn irq_pending(&self) -> bool {
        self.irq_status() != 0
    }

    #[inline]
    pub const fn fiq_pending(&self) -> bool {
        self.fiq_status() != 0
    }

    pub fn read(&self, offset: u32) -> u32 {
        match offset & 0xFFC {
            0x000 => self.irq_status(),
            0x004 => self.combined_raw(),
            0x008 => self.irq_enable,
            0x010 => self.soft_int,
            0x020 => self.fiq_status(),
            0x024 => self.combined_raw(),
            0x028 => self.fiq_enable,
            _ => 0,
        }
    }

    pub fn write(&mut self, offset: u32, value: u32) {
        match offset & 0xFFC {
            0x008 => self.irq_enable |= value,
            0x00C => self.irq_enable &= !value,
            0x010 => self.soft_int |= value,
            0x014 => self.soft_int &= !value,
            0x028 => self.fiq_enable |= value,
            0x02C => self.fiq_enable &= !value,
            _ => {}
        }
    }
}

/// Integrator/CP Triple Counter-Timer block (`0x1300_0000`, channels at `0x000`, `0x100`, `0x200`
/// driving PIC IRQs `5, 6, 7`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct IntegratorTimers {
    pub channels: [Sp804Channel; 3],
}

impl IntegratorTimers {
    pub const fn new() -> Self {
        Self {
            channels: [
                Sp804Channel::new(),
                Sp804Channel::new(),
                Sp804Channel::new(),
            ],
        }
    }

    pub fn tick(&mut self, cycles: u32) {
        for ch in &mut self.channels {
            ch.tick(cycles);
        }
    }

    pub fn read(&self, offset: u32) -> u32 {
        let off = offset & 0xFFC;
        let idx = (off >> 8) as usize;
        if idx < 3 {
            self.channels[idx].read_reg(off & 0xFF)
        } else {
            0
        }
    }

    pub fn write(&mut self, offset: u32, value: u32) {
        let off = offset & 0xFFC;
        let idx = (off >> 8) as usize;
        if idx < 3 {
            self.channels[idx].write_reg(off & 0xFF, value);
        }
    }
}

/// Integrator/CP Board Control Field (`0xCB00_0000`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct IntegratorCpCtrl {
    pub flash_prog: u32,
    pub intreg: u32,
    pub decode: u32,
}

impl IntegratorCpCtrl {
    pub const fn new() -> Self {
        Self {
            flash_prog: 0,
            intreg: 0,
            decode: 0x0000_0011,
        }
    }

    pub fn read(&self, offset: u32) -> u32 {
        match offset & 0xFFC {
            0x000 => INTEGRATOR_CP_ID,
            0x004 => self.flash_prog,
            0x008 => self.intreg,
            0x00C => self.decode,
            _ => 0,
        }
    }

    pub fn write(&mut self, offset: u32, value: u32) {
        match offset & 0xFFC {
            0x004 => self.flash_prog = value & 0xFF,
            0x008 => self.intreg &= !value,
            _ => {}
        }
    }
}
