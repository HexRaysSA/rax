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

/// Expected values come from the register descriptions, "Interrupt priority
/// logic" and "Vectored interrupt flow sequence" in ARM DDI 0181.
#[cfg(test)]
mod tests {
    use super::*;

    const IRQ_STATUS: u32 = 0x000;
    const FIQ_STATUS: u32 = 0x004;
    const RAW_INTR: u32 = 0x008;
    const INT_SELECT: u32 = 0x00C;
    const INT_ENABLE: u32 = 0x010;
    const INT_EN_CLEAR: u32 = 0x014;
    const SOFT_INT: u32 = 0x018;
    const SOFT_INT_CLEAR: u32 = 0x01C;
    const VECT_ADDR: u32 = 0x030;
    const DEF_VECT_ADDR: u32 = 0x034;
    const VECT_ADDR0: u32 = 0x100;
    const VECT_CNTL0: u32 = 0x200;
    const VECTOR_ENABLE: u32 = 1 << 5;

    const DEFAULT_ISR: u32 = 0xDEF0_0000;

    /// Enable `source` and give it the vector `slot` with the handler `isr`.
    fn connect(vic: &mut Pl190Vic, slot: u32, source: u32, isr: u32) {
        vic.write(VECT_ADDR0 + slot * 4, isr);
        vic.write(VECT_CNTL0 + slot * 4, VECTOR_ENABLE | source);
        vic.write(INT_ENABLE, 1 << source);
    }

    #[test]
    fn enable_and_enable_clear_change_only_the_written_ones() {
        let mut vic = Pl190Vic::new();
        vic.set_raw_lines(0x8000_0021);
        // Reset disables every source. The raw status shows requests before the mask.
        assert_eq!(vic.read(INT_ENABLE), 0);
        assert_eq!(vic.read(RAW_INTR), 0x8000_0021);
        assert_eq!(vic.read(IRQ_STATUS), 0);
        assert!(!vic.irq_pending());

        vic.write(INT_ENABLE, 0x8000_0000);
        vic.write(INT_ENABLE, 0x0000_0003);
        assert_eq!(vic.read(INT_ENABLE), 0x8000_0003);
        assert_eq!(vic.read(IRQ_STATUS), 0x8000_0001);
        assert!(vic.irq_pending());

        vic.write(INT_EN_CLEAR, 0x8000_0000);
        assert_eq!(vic.read(INT_ENABLE), 0x0000_0003);
        assert_eq!(vic.read(IRQ_STATUS), 0x0000_0001);
        assert!(vic.irq_pending());

        vic.write(INT_EN_CLEAR, 0x0000_0001);
        assert_eq!(vic.read(INT_ENABLE), 0x0000_0002);
        assert_eq!(vic.read(IRQ_STATUS), 0);
        assert!(!vic.irq_pending());
        assert_eq!(vic.read(RAW_INTR), 0x8000_0021);
    }

    #[test]
    fn select_routes_each_source_to_irq_or_fiq() {
        let mut vic = Pl190Vic::new();
        connect(&mut vic, 0, 1, 0x1000);
        vic.write(INT_ENABLE, 1 << 2);
        vic.set_raw_lines(0b110);
        assert_eq!((vic.read(IRQ_STATUS), vic.read(FIQ_STATUS)), (0b110, 0));
        assert!(vic.irq_pending());
        assert!(!vic.fiq_pending());

        // The controller can raise both outputs at the same time.
        vic.write(INT_SELECT, 0b010);
        assert_eq!(vic.read(INT_SELECT), 0b010);
        assert_eq!((vic.read(IRQ_STATUS), vic.read(FIQ_STATUS)), (0b100, 0b010));
        assert!(vic.irq_pending());
        assert!(vic.fiq_pending());

        // A vector slot can only generate an IRQ, so its FIQ source raises none.
        vic.set_irq_level(2, false);
        assert!(!vic.irq_pending());
        assert!(vic.fiq_pending());

        vic.set_irq_level(1, false);
        assert_eq!((vic.read(IRQ_STATUS), vic.read(FIQ_STATUS)), (0, 0));
        assert!(!vic.fiq_pending());
    }

    #[test]
    fn software_interrupts_are_requested_before_the_mask() {
        let mut vic = Pl190Vic::new();
        vic.set_irq_level(4, true);
        vic.write(SOFT_INT, 1 << 4);
        vic.write(SOFT_INT, 1 << 9);
        assert_eq!(vic.read(SOFT_INT), (1 << 9) | (1 << 4));
        assert_eq!(vic.read(RAW_INTR), (1 << 9) | (1 << 4));
        assert_eq!(vic.read(IRQ_STATUS), 0);
        assert!(!vic.irq_pending());

        vic.write(INT_ENABLE, 1 << 9);
        assert_eq!(vic.read(IRQ_STATUS), 1 << 9);
        assert!(vic.irq_pending());
        vic.write(SOFT_INT_CLEAR, 1 << 9);
        assert_eq!(vic.read(SOFT_INT), 1 << 4);
        assert!(!vic.irq_pending());

        // The peripheral still requests source 4 without its software interrupt.
        vic.write(SOFT_INT_CLEAR, 1 << 4);
        assert_eq!(vic.read(SOFT_INT), 0);
        assert_eq!(vic.read(RAW_INTR), 1 << 4);
    }

    #[test]
    fn the_lowest_vector_slot_wins_whatever_its_source() {
        let mut vic = Pl190Vic::new();
        connect(&mut vic, 15, 0, 0x1500);
        connect(&mut vic, 3, 31, 0x0300);
        connect(&mut vic, 0, 17, 0x0100);
        vic.set_raw_lines((1 << 0) | (1 << 17) | (1 << 31));

        for (source, isr) in [(17, 0x0100), (31, 0x0300), (0, 0x1500)] {
            assert!(vic.irq_pending(), "source={source}");
            assert_eq!(vic.read(VECT_ADDR), isr, "source={source}");
            vic.set_irq_level(source, false);
            vic.write(VECT_ADDR, 0);
        }
        assert!(!vic.irq_pending());
    }

    #[test]
    fn service_masks_equal_and_lower_priorities_until_the_end_write() {
        const HIGH: u32 = 12;
        const MIDDLE: u32 = 4;
        const LOW: u32 = 20;

        let mut vic = Pl190Vic::new();
        connect(&mut vic, 2, HIGH, 0x0200);
        connect(&mut vic, 5, MIDDLE, 0x0500);
        connect(&mut vic, 9, LOW, 0x0900);

        vic.set_irq_level(MIDDLE, true);
        assert_eq!(vic.read(VECT_ADDR), 0x0500);
        assert!(!vic.irq_pending());
        vic.set_irq_level(LOW, true);
        assert!(!vic.irq_pending());

        // A higher priority interrupts the middle handler.
        vic.set_irq_level(HIGH, true);
        assert!(vic.irq_pending());
        assert_eq!(vic.read(VECT_ADDR), 0x0200);
        assert!(!vic.irq_pending());

        // Its end write returns to the middle priority, which masks both others.
        vic.set_irq_level(HIGH, false);
        vic.write(VECT_ADDR, 0);
        assert!(!vic.irq_pending());

        vic.set_irq_level(MIDDLE, false);
        vic.write(VECT_ADDR, 0);
        assert!(vic.irq_pending());
        assert_eq!(vic.read(VECT_ADDR), 0x0900);

        // A source that is still active interrupts again after the end write.
        assert!(!vic.irq_pending());
        vic.write(VECT_ADDR, 0);
        assert!(vic.irq_pending());
        vic.set_irq_level(LOW, false);
        assert!(!vic.irq_pending());
    }

    #[test]
    fn nonvectored_sources_use_the_default_vector_after_every_slot() {
        let mut vic = Pl190Vic::new();
        vic.write(DEF_VECT_ADDR, DEFAULT_ISR);
        assert_eq!(vic.read(DEF_VECT_ADDR), DEFAULT_ISR);
        connect(&mut vic, 15, 7, 0x1500);
        vic.write(INT_ENABLE, (1 << 6) | (1 << 8));

        vic.set_raw_lines((1 << 6) | (1 << 7));
        assert_eq!(vic.read(VECT_ADDR), 0x1500);
        vic.set_irq_level(7, false);
        assert!(!vic.irq_pending());
        vic.write(VECT_ADDR, 0);
        assert!(vic.irq_pending());
        assert_eq!(vic.read(VECT_ADDR), DEFAULT_ISR);

        // All nonvectored sources share the lowest priority.
        vic.set_irq_level(8, true);
        assert!(!vic.irq_pending());
        vic.set_irq_level(6, false);
        vic.write(VECT_ADDR, 0);
        assert!(vic.irq_pending());
        assert_eq!(vic.read(VECT_ADDR), DEFAULT_ISR);
        vic.set_irq_level(8, false);
        vic.write(VECT_ADDR, 0);
        assert!(!vic.irq_pending());
    }

    #[test]
    fn a_disabled_vector_slot_leaves_its_source_nonvectored() {
        let mut vic = Pl190Vic::new();
        vic.write(DEF_VECT_ADDR, DEFAULT_ISR);
        connect(&mut vic, 0, 3, 0x0100);
        vic.write(VECT_CNTL0, 3);
        assert_eq!(vic.read(VECT_CNTL0), 3);
        vic.set_irq_level(3, true);
        assert!(vic.irq_pending());
        assert_eq!(vic.read(VECT_ADDR), DEFAULT_ISR);
    }

    #[test]
    fn outputs_fall_with_an_unacknowledged_request() {
        for (select, outputs) in [(0, (true, false)), (1 << 3, (false, true))] {
            let mut vic = Pl190Vic::new();
            vic.write(INT_SELECT, select);
            vic.write(INT_ENABLE, 1 << 3);
            vic.set_irq_level(3, true);
            assert_eq!((vic.irq_pending(), vic.fiq_pending()), outputs);
            vic.set_irq_level(3, false);
            assert_eq!((vic.irq_pending(), vic.fiq_pending()), (false, false));
        }
    }

    #[test]
    fn identification_registers_name_the_arm_vic() {
        let mut vic = Pl190Vic::new();
        // Each word register holds one byte of a 32-bit identification value.
        let mut identification = |base: u32| {
            let bytes = std::array::from_fn(|i| vic.read(base + i as u32 * 4) as u8);
            u32::from_le_bytes(bytes)
        };
        let peripheral = identification(0xFE0);
        assert_eq!(peripheral & 0xFFF, 0x190, "part number");
        assert_eq!((peripheral >> 12) & 0xFF, u32::from(b'A'), "designer");
        assert_eq!(peripheral >> 24, 0, "configuration");
        assert_eq!(identification(0xFF0), 0xB105_F00D);
    }
}
