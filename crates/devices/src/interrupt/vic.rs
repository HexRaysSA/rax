//! ARM PrimeCell Vectored Interrupt Controller (`PL190`, `ARM DDI 0181E`).
//!
//! Models all 32 interrupt lines, IRQ/FIQ routing (`VICINTSELECT`), enable/clear
//! latches, software interrupts (`VICSOFTINT`), and the 16-slot hardware priority
//! daisy-chain (`VICVECTCNTL0..15`, `VICVECTADDR0..15`, `VICDEFVECTADDR`, and
//! `VICVECTADDR` read-acknowledge / write-EOI stack).

use serde::{Deserialize, Serialize};

const PERIPH_AND_PCELL_ID: [u8; 8] = [0x90, 0x11, 0x04, 0x00, 0x0D, 0xF0, 0x05, 0xB1];

/// ARM PrimeCell PL190 Vectored Interrupt Controller state.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Pl190Vic {
    /// Peripheral raw interrupt lines (`31:0`).
    pub raw_intr: u32,
    /// Software-triggered interrupt lines (`31:0`).
    pub soft_int: u32,
    /// Interrupt enable mask (`1` = enabled).
    pub int_enable: u32,
    /// Interrupt target selection (`0` = IRQ, `1` = FIQ).
    pub int_select: u32,
    /// Protection mode bit (`bit 0`).
    pub protection: u32,
    /// Default vector address (`0x034`) returned when no vectored slot matches.
    pub def_vect_addr: u32,
    /// 16 priority-ordered vector ISR addresses (`0x100..=0x13C`).
    pub vect_addr: [u32; 16],
    /// 16 priority-ordered vector control registers (`0x200..=0x23C`: `bit 5` = E, `bits[4:0]` = source).
    pub vect_cntl: [u32; 16],
    /// Bitmask of currently active (acknowledged, awaiting EOI write to `0x030`) priority levels `0..15`,
    /// plus bit 16 when a non-vectored default interrupt was acknowledged.
    pub active_prio_mask: u32,
    /// Last vector address read from `VICVECTADDR` (`0x030`).
    pub current_vect_addr: u32,
}

impl Default for Pl190Vic {
    fn default() -> Self {
        Self::new()
    }
}

impl Pl190Vic {
    pub const fn new() -> Self {
        Self {
            raw_intr: 0,
            soft_int: 0,
            int_enable: 0,
            int_select: 0,
            protection: 0,
            def_vect_addr: 0,
            vect_addr: [0; 16],
            vect_cntl: [0; 16],
            active_prio_mask: 0,
            current_vect_addr: 0,
        }
    }

    /// Update external peripheral interrupt level on `line` (`0..32`).
    #[inline]
    pub fn set_irq_level(&mut self, line: u32, level: bool) {
        if line < 32 {
            if level {
                self.raw_intr |= 1 << line;
            } else {
                self.raw_intr &= !(1 << line);
            }
        }
    }

    /// Replace the full 32-bit external peripheral raw status mask.
    #[inline]
    pub fn set_raw_lines(&mut self, lines: u32) {
        self.raw_intr = lines;
    }

    #[inline]
    pub const fn combined_raw(&self) -> u32 {
        self.raw_intr | self.soft_int
    }

    #[inline]
    pub const fn irq_status(&self) -> u32 {
        self.combined_raw() & self.int_enable & !self.int_select
    }

    #[inline]
    pub const fn fiq_status(&self) -> u32 {
        self.combined_raw() & self.int_enable & self.int_select
    }

    /// Highest currently active (in-service) vectored slot `0..16`, or `16` if none.
    #[inline]
    fn highest_active_slot(&self) -> usize {
        let mask = self.active_prio_mask & 0xFFFF;
        if mask == 0 {
            16
        } else {
            mask.trailing_zeros() as usize
        }
    }

    /// Returns `true` when the VIC asserts `nIRQ` to the ARM926EJ-S core.
    pub fn irq_pending(&self) -> bool {
        let irqs = self.irq_status();
        if irqs == 0 {
            return false;
        }
        let active_ceil = self.highest_active_slot();
        if active_ceil < 16 {
            // Only a strictly higher-priority vectored slot (`slot < active_ceil`) can preempt.
            for slot in 0..active_ceil {
                let cntl = self.vect_cntl[slot];
                if (cntl & 0x20) != 0 && (irqs & (1 << (cntl & 0x1F))) != 0 {
                    return true;
                }
            }
            return false;
        }
        (self.active_prio_mask & (1 << 16)) == 0
    }

    /// Returns `true` when the VIC asserts `nFIQ` to the ARM926EJ-S core.
    #[inline]
    pub const fn fiq_pending(&self) -> bool {
        self.fiq_status() != 0
    }

    pub fn read(&mut self, offset: u32) -> u32 {
        match offset & 0xFFC {
            0x000 => self.irq_status(),
            0x004 => self.fiq_status(),
            0x008 => self.combined_raw(),
            0x00C => self.int_select,
            0x010 => self.int_enable,
            0x018 => self.soft_int,
            0x020 => self.protection & 1,
            0x030 => {
                // Reading VICVECTADDR acknowledges the highest-priority pending vectored IRQ.
                let irqs = self.irq_status();
                let limit = self.highest_active_slot();
                for slot in 0..limit {
                    let cntl = self.vect_cntl[slot];
                    if (cntl & 0x20) != 0 && (irqs & (1 << (cntl & 0x1F))) != 0 {
                        self.active_prio_mask |= 1 << slot;
                        self.current_vect_addr = self.vect_addr[slot];
                        return self.current_vect_addr;
                    }
                }
                if irqs != 0 && limit == 16 {
                    self.active_prio_mask |= 1 << 16;
                }
                self.current_vect_addr = self.def_vect_addr;
                self.current_vect_addr
            }
            0x034 => self.def_vect_addr,
            0x100..=0x13C => self.vect_addr[((offset - 0x100) >> 2) as usize],
            0x200..=0x23C => self.vect_cntl[((offset - 0x200) >> 2) as usize] & 0x3F,
            0xFE0..=0xFFC => {
                let idx = ((offset - 0xFE0) >> 2) as usize;
                u32::from(PERIPH_AND_PCELL_ID[idx])
            }
            _ => 0,
        }
    }

    pub fn write(&mut self, offset: u32, value: u32) {
        match offset & 0xFFC {
            0x00C => self.int_select = value,
            0x010 => self.int_enable |= value,
            0x014 => self.int_enable &= !value,
            0x018 => self.soft_int |= value,
            0x01C => self.soft_int &= !value,
            0x020 => self.protection = value & 1,
            0x030 => {
                // Writing any value to VICVECTADDR signals End-Of-Interrupt for the highest active priority.
                if self.active_prio_mask != 0 {
                    let top = self.active_prio_mask.trailing_zeros();
                    self.active_prio_mask &= !(1 << top);
                }
            }
            0x034 => self.def_vect_addr = value,
            0x100..=0x13C => self.vect_addr[((offset - 0x100) >> 2) as usize] = value,
            0x200..=0x23C => self.vect_cntl[((offset - 0x200) >> 2) as usize] = value & 0x3F,
            _ => {}
        }
    }
}
