//! RealView Versatile/PB926EJ-S system registers (`SYSREGS`, `0x1000_0000`),
//! Secondary Interrupt Controller (`SIC`, `0x1000_3000`), and serializable
//! board-embedded `BoardPl011` UART (`ARM DUI 0225D`).

use std::collections::VecDeque;
use std::io::{self, Write};

use serde::{Deserialize, Serialize};

const PL011_AMBA_IDS: [u8; 8] = [0x11, 0x10, 0x14, 0x00, 0x0D, 0xF0, 0x05, 0xB1];
const MAX_TX_CAPTURE: usize = 256 * 1024;

/// Versatile/PB926EJ-S `SYS_ID` (`HBI-0118`, ARM926EJ-S).
pub const VERSATILE_SYS_ID: u32 = 0x4100_7004;
/// Versatile/PB926EJ-S `SYS_PROCID0`.
pub const VERSATILE_PROCID0: u32 = 0x0200_0000;
/// Unlock magic value for `SYS_LOCK` (`0x20`).
pub const VERSATILE_LOCK_MAGIC: u32 = 0x0000_A05F;

/// RealView Versatile/PB System Controller (`0x1000_0000..0x1000_0FFF`).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct VersatileSysRegs {
    pub sw: u32,
    pub led: u32,
    pub osc: [u32; 5],
    pub unlocked: bool,
    pub ticks_100hz: u32,
    pub sub_100hz: u32,
    pub ticks_24mhz: u32,
    pub flags: u32,
    pub nvflags: u32,
    pub resetctl: u32,
    pub clcd: u32,
    pub reset_requested: bool,
}

impl Default for VersatileSysRegs {
    fn default() -> Self {
        Self::new()
    }
}

impl VersatileSysRegs {
    pub const fn new() -> Self {
        Self {
            sw: 0,
            led: 0,
            osc: [
                0x0001_2C5C,
                0x0000_2CC0,
                0x0000_2C75,
                0x0002_0211,
                0x0000_2C75,
            ],
            unlocked: false,
            ticks_100hz: 0,
            sub_100hz: 0,
            ticks_24mhz: 0,
            flags: 0,
            nvflags: 0,
            resetctl: 0,
            clcd: 0x1F00,
            reset_requested: false,
        }
    }

    /// Advance `SYS_24MHZ` (24 ticks per 1 MHz timer tick) and `SYS_100HZ` (1 tick per 10,000 us).
    pub fn tick(&mut self, timer_1mhz_ticks: u32) {
        self.ticks_24mhz = self
            .ticks_24mhz
            .wrapping_add(timer_1mhz_ticks.wrapping_mul(24));
        let acc = self.sub_100hz.saturating_add(timer_1mhz_ticks);
        self.ticks_100hz = self.ticks_100hz.wrapping_add(acc / 10_000);
        self.sub_100hz = acc % 10_000;
    }

    pub fn read(&self, offset: u32) -> u32 {
        match offset & 0xFFC {
            0x000 => VERSATILE_SYS_ID,
            0x004 => self.sw,
            0x008 => self.led,
            0x00C..=0x01C => self.osc[((offset - 0x00C) >> 2) as usize],
            0x020 => u32::from(self.unlocked),
            0x024 => self.ticks_100hz,
            0x030 => self.flags,
            0x038 => self.nvflags,
            0x040 => self.resetctl,
            0x048 => 0, // SYS_MCI (no card detect)
            0x04C => 0, // SYS_FLASH
            0x050 => self.clcd,
            0x05C => self.ticks_24mhz,
            0x060 => 0x0000_0001, // SYS_MISC
            0x084 => VERSATILE_PROCID0,
            _ => 0,
        }
    }

    pub fn write(&mut self, offset: u32, value: u32) {
        match offset & 0xFFC {
            0x004 => self.sw = value,
            0x008 => self.led = value & 0xFF,
            0x00C..=0x01C if self.unlocked => {
                self.osc[((offset - 0x00C) >> 2) as usize] = value;
            }
            0x020 => {
                self.unlocked = (value & 0xFFFF) == VERSATILE_LOCK_MAGIC;
            }
            0x030 => self.flags |= value,
            0x034 => self.flags &= !value,
            0x038 => self.nvflags |= value,
            0x03C => self.nvflags &= !value,
            0x040 if self.unlocked => {
                self.resetctl = value;
                if (value & 0x07) != 0 || (value & 0x100) != 0 {
                    self.reset_requested = true;
                }
            }
            0x050 => self.clcd = value,
            _ => {}
        }
    }
}

/// Versatile/PB Secondary Interrupt Controller (`SIC`, `0x1000_3000`, chained to PL190 VIC IRQ 31).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct VersatileSic {
    pub raw_stat: u32,
    pub soft_int: u32,
    pub enable: u32,
    pub pic_enable: u32,
}

impl VersatileSic {
    pub const fn new() -> Self {
        Self {
            raw_stat: 0,
            soft_int: 0,
            enable: 0,
            pic_enable: 0,
        }
    }

    #[inline]
    pub const fn combined_raw(&self) -> u32 {
        self.raw_stat | self.soft_int
    }

    #[inline]
    pub const fn status(&self) -> u32 {
        self.combined_raw() & self.enable
    }

    #[inline]
    pub const fn irq_pending(&self) -> bool {
        self.status() != 0
    }

    pub fn read(&self, offset: u32) -> u32 {
        match offset & 0xFFC {
            0x000 => self.status(),
            0x004 => self.combined_raw(),
            0x008 => self.enable,
            0x010 => self.soft_int,
            0x020 => self.pic_enable,
            _ => 0,
        }
    }

    pub fn write(&mut self, offset: u32, value: u32) {
        match offset & 0xFFC {
            0x008 => self.enable |= value,
            0x00C => self.enable &= !value,
            0x010 => self.soft_int |= value,
            0x014 => self.soft_int &= !value,
            0x020 => self.pic_enable |= value,
            0x024 => self.pic_enable &= !value,
            _ => {}
        }
    }
}

/// Serializable board-embedded ARM PrimeCell PL011 UART (`ARM DDI 0183G`) with optional
/// stdout emission and bounded TX capture buffer for differential board verification.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct BoardPl011 {
    #[serde(
        deserialize_with = "crate::checkpoint::checkpoint_serde::byte_queue::<_, {16*1024*1024}>"
    )]
    pub rx_queue: VecDeque<u8>,
    pub tx_log: Vec<u8>,
    pub emit_stdout: bool,
    pub imsc: u32,
    pub cr: u32,
    pub lcr_h: u32,
    pub ibrd: u32,
    pub fbrd: u32,
    pub ifls: u32,
    pub dmacr: u32,
    /// Latched TX interrupt pending flag (set on TX/unmask, cleared by `UARTICR` bit 5!).
    pub tx_ris: bool,
}

impl Default for BoardPl011 {
    fn default() -> Self {
        Self::new(true)
    }
}

impl BoardPl011 {
    pub fn new(emit_stdout: bool) -> Self {
        Self {
            rx_queue: VecDeque::new(),
            tx_log: Vec::new(),
            emit_stdout,
            imsc: 0,
            cr: 0x0300,
            lcr_h: 0,
            ibrd: 0,
            fbrd: 0,
            ifls: 0x12,
            dmacr: 0,
            tx_ris: true,
        }
    }

    pub fn queue_input(&mut self, bytes: &[u8]) {
        self.rx_queue.extend(bytes);
    }

    #[inline]
    pub fn ris(&self) -> u32 {
        let mut r = 0u32;
        if !self.rx_queue.is_empty() {
            r |= 1 << 4; // RXRIS
        }
        if self.tx_ris {
            r |= 1 << 5; // TXRIS
        }
        r
    }

    #[inline]
    pub fn irq_pending(&self) -> bool {
        (self.ris() & self.imsc) != 0
    }

    pub fn read(&mut self, offset: u32) -> u32 {
        let off = offset & 0xFFC;
        match off {
            0x000 => self.rx_queue.pop_front().map(u32::from).unwrap_or(0),
            0x004 => 0,
            0x018 => {
                let mut fr = 1 << 7; // TXFE
                if self.rx_queue.is_empty() {
                    fr |= 1 << 4; // RXFE
                }
                fr
            }
            0x024 => self.ibrd,
            0x028 => self.fbrd,
            0x02C => self.lcr_h,
            0x030 => self.cr,
            0x034 => self.ifls,
            0x038 => self.imsc,
            0x03C => self.ris(),
            0x040 => self.ris() & self.imsc,
            0x048 => self.dmacr,
            0xFE0..=0xFFC => u32::from(PL011_AMBA_IDS[((off - 0xFE0) >> 2) as usize]),
            _ => 0,
        }
    }

    pub fn write(&mut self, offset: u32, value: u32) {
        match offset & 0xFFC {
            0x000 => {
                let b = value as u8;
                if self.tx_log.len() < MAX_TX_CAPTURE {
                    self.tx_log.push(b);
                }
                if self.emit_stdout {
                    let _ = io::stdout().write_all(&[b]);
                    let _ = io::stdout().flush();
                }
                self.tx_ris = true;
            }
            0x024 => self.ibrd = value & 0xFFFF,
            0x028 => self.fbrd = value & 0x3F,
            0x02C => self.lcr_h = value & 0xFF,
            0x030 => self.cr = value & 0xFFFF,
            0x034 => self.ifls = value & 0x3F,
            0x038 => self.imsc = value & 0x7FF,
            0x044 => {
                if (value & (1 << 5)) != 0 {
                    self.tx_ris = false;
                }
            }
            0x048 => self.dmacr = value & 0x7,
            _ => {}
        }
    }
}

/// Offsets, access types and source bits come from "Secondary interrupt
/// controller" in the PB926EJ-S user guide, ARM DUI 0224.
#[cfg(test)]
mod sic_tests {
    use super::*;

    const STATUS: u32 = 0x00;
    const RAWSTAT: u32 = 0x04;
    const ENABLE: u32 = 0x08;
    const ENCLR: u32 = 0x0C;
    const SOFTINTSET: u32 = 0x10;
    const SOFTINTCLR: u32 = 0x14;
    const PICENABLE: u32 = 0x20;
    const PICENCLR: u32 = 0x24;

    const SOFTINT: u32 = 1 << 0;
    const UART3: u32 = 1 << 6;
    const ETHERNET: u32 = 1 << 25;

    #[test]
    fn enable_mask_gates_the_status_and_the_output() {
        let mut sic = VersatileSic::new();
        sic.raw_stat = UART3 | ETHERNET;
        assert_eq!(sic.read(ENABLE), 0);
        assert_eq!(sic.read(RAWSTAT), UART3 | ETHERNET);
        assert_eq!(sic.read(STATUS), 0);
        assert!(!sic.irq_pending());

        sic.write(ENABLE, SOFTINT);
        sic.write(ENABLE, ETHERNET);
        assert_eq!(sic.read(ENABLE), ETHERNET | SOFTINT);
        assert_eq!(sic.read(STATUS), ETHERNET);
        assert!(sic.irq_pending());

        sic.write(ENCLR, ETHERNET);
        assert_eq!(sic.read(ENABLE), SOFTINT);
        assert_eq!(sic.read(STATUS), 0);
        assert!(!sic.irq_pending());
        assert_eq!(sic.read(RAWSTAT), UART3 | ETHERNET);
    }

    #[test]
    fn output_falls_with_the_last_enabled_source() {
        let mut sic = VersatileSic::new();
        sic.write(ENABLE, UART3 | ETHERNET);
        sic.raw_stat = UART3 | ETHERNET;
        assert!(sic.irq_pending());
        sic.raw_stat = UART3;
        assert_eq!(sic.read(STATUS), UART3);
        assert!(sic.irq_pending());
        sic.raw_stat = 0;
        assert_eq!(sic.read(STATUS), 0);
        assert!(!sic.irq_pending());
    }

    #[test]
    fn software_interrupt_is_raw_status_bit_zero() {
        let mut sic = VersatileSic::new();
        sic.raw_stat = UART3;
        sic.write(SOFTINTSET, SOFTINT);
        assert_eq!(sic.read(SOFTINTSET), SOFTINT);
        assert_eq!(sic.read(RAWSTAT), UART3 | SOFTINT);
        assert!(!sic.irq_pending());

        sic.write(ENABLE, SOFTINT);
        assert_eq!(sic.read(STATUS), SOFTINT);
        assert!(sic.irq_pending());

        sic.write(SOFTINTCLR, SOFTINT);
        assert_eq!(sic.read(SOFTINTSET), 0);
        assert_eq!(sic.read(RAWSTAT), UART3);
        assert!(!sic.irq_pending());
    }

    #[test]
    fn pass_through_mask_has_set_and_clear_locations() {
        let mut sic = VersatileSic::new();
        assert_eq!(sic.read(PICENABLE), 0);
        sic.write(PICENABLE, ETHERNET);
        sic.write(PICENABLE, 1 << 21);
        assert_eq!(sic.read(PICENABLE), ETHERNET | (1 << 21));
        sic.write(PICENCLR, ETHERNET);
        assert_eq!(sic.read(PICENABLE), 1 << 21);
        assert_eq!(sic.read(ENABLE), 0);
    }
}
