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

    /// The number of cycles that can pass before the counter, and with it the
    /// raw interrupt status, can change.
    pub fn cycles_before_expiry(&self) -> u64 {
        if (self.cr & 1) == 0 {
            return u64::MAX;
        }
        let last = Self::CYCLES_PER_SEC - 1;
        u64::from(last.saturating_sub(self.subsec_cycles))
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

/// Section and table numbers refer to ARM DDI 0224B.
#[cfg(test)]
mod tests {
    use super::*;

    // Register offsets, Table 3-1.
    const DATA: u32 = 0x000;
    const MATCH: u32 = 0x004;
    const LOAD: u32 = 0x008;
    const CONTROL: u32 = 0x00C;
    const MASK: u32 = 0x010;
    const RIS: u32 = 0x014;
    const MIS: u32 = 0x018;
    const INT_CLR: u32 = 0x01C;

    const SECOND: u32 = Pl031Rtc::CYCLES_PER_SEC;

    /// Set the time and the alarm as section 2.3.3 describes, then start.
    fn started(time: u32, alarm: u32) -> Pl031Rtc {
        let mut rtc = Pl031Rtc::new();
        rtc.write(MATCH, alarm);
        rtc.write(LOAD, time);
        rtc.write(CONTROL, 1);
        rtc
    }

    /// Table 3-1. RTCDR and RTCCR are left out because the model starts as a
    /// running clock with a fixed date.
    #[test]
    fn reset_clears_the_alarm_and_its_interrupt() {
        let rtc = Pl031Rtc::new();
        for register in [MATCH, LOAD, MASK, RIS, MIS] {
            assert_eq!(rtc.read(register), 0, "offset {register:#x}");
        }
        assert!(!rtc.irq_pending());
    }

    /// Table 3-1. Bits [7:4] of RTCPeriphID2 hold a revision number that the
    /// manual leaves open, section 3.4.3.
    #[test]
    fn identification_registers_name_the_pl031() {
        let rtc = Pl031Rtc::new();
        let id = [0xFE0, 0xFE4, 0xFEC, 0xFF0, 0xFF4, 0xFF8, 0xFFC];
        assert_eq!(
            id.map(|offset| rtc.read(offset)),
            [0x31, 0x10, 0x00, 0x0D, 0xF0, 0x05, 0xB1]
        );
        assert_eq!(rtc.read(0xFE8) & 0x0F, 0x04);
    }

    /// Table 3-1 lists these registers as read-only.
    #[test]
    fn writes_leave_read_only_registers_unchanged() {
        let mut rtc = started(100, 200);
        let original = rtc;
        for register in [DATA, RIS, MIS] {
            rtc.write(register, u32::MAX);
        }
        for offset in (0xFE0..=0xFFC).step_by(4) {
            rtc.write(offset, u32::MAX);
        }
        assert_eq!(rtc, original);
    }

    /// Section 3.3.4: the start bit enables the counter and reads back. The
    /// section also forbids stopping it again, which the model allows.
    #[test]
    fn start_bit_enables_the_counter() {
        let mut rtc = Pl031Rtc {
            cr: 0,
            ..Pl031Rtc::new()
        };
        rtc.write(LOAD, 100);
        rtc.tick(3 * SECOND);
        assert_eq!((rtc.read(DATA), rtc.read(CONTROL)), (100, 0));

        rtc.write(CONTROL, 1);
        rtc.tick(SECOND);
        assert_eq!((rtc.read(DATA), rtc.read(CONTROL)), (101, 1));
    }

    #[test]
    fn expiry_bound_ends_with_the_current_second() {
        let mut rtc = started(100, 101);
        rtc.tick(7);
        let bound = rtc.cycles_before_expiry();
        assert_eq!(bound, u64::from(SECOND) - 8);
        rtc.tick(bound as u32);
        assert_eq!((rtc.read(DATA), rtc.read(RIS)), (100, 0));
        assert_eq!(rtc.cycles_before_expiry(), 0);
        rtc.tick(1);
        assert_eq!((rtc.read(DATA), rtc.read(RIS)), (101, 1));
        rtc.write(CONTROL, 0);
        assert_eq!(rtc.cycles_before_expiry(), u64::MAX);
    }

    /// Section 2.2.4: a load changes the offset of the time and leaves the
    /// counter alone, so the next second starts when it would have before.
    #[test]
    fn load_sets_the_time_within_the_current_second() {
        let mut rtc = started(100, 0);
        rtc.tick(SECOND / 2);
        rtc.write(LOAD, 500);
        assert_eq!(rtc.read(DATA), 500);
        rtc.tick(SECOND / 2 - 1);
        assert_eq!(rtc.read(DATA), 500);
        rtc.tick(1);
        assert_eq!(rtc.read(DATA), 501);

        // Section 3.3.3: reads return the last written value.
        assert_eq!(rtc.read(LOAD), 500);
    }

    /// Section 2.2.6.
    #[test]
    fn time_wraps_to_zero_and_matches_there() {
        let mut rtc = started(u32::MAX, 0);
        rtc.tick(SECOND);
        assert_eq!((rtc.read(DATA), rtc.read(RIS)), (0, 1));
        rtc.tick(SECOND);
        assert_eq!(rtc.read(DATA), 1);
    }

    /// Sections 2.1 and 2.3.3. Section 3.3.8 says how to clear the interrupt.
    #[test]
    fn match_interrupt_stays_until_it_is_cleared() {
        let mut rtc = started(10, 12);
        rtc.write(MASK, 1);
        rtc.tick(2 * SECOND - 1);
        assert_eq!((rtc.read(DATA), rtc.read(RIS)), (11, 0));
        rtc.tick(1);
        assert_eq!((rtc.read(DATA), rtc.read(RIS)), (12, 1));
        assert!(rtc.irq_pending());

        rtc.tick(SECOND);
        assert_eq!((rtc.read(DATA), rtc.read(MIS)), (13, 1));
        rtc.write(INT_CLR, 0);
        assert_eq!(rtc.read(MIS), 1);
        rtc.write(INT_CLR, 1);
        assert_eq!((rtc.read(RIS), rtc.read(MIS)), (0, 0));
        assert!(!rtc.irq_pending());

        rtc.tick(SECOND);
        assert_eq!(rtc.read(RIS), 0);
        assert_eq!(rtc.read(MATCH), 12);
    }

    /// Sections 2.1 and 3.3.2.
    #[test]
    fn match_is_found_when_several_seconds_pass_at_once() {
        let mut rtc = started(10, 12);
        rtc.tick(5 * SECOND);
        assert_eq!((rtc.read(DATA), rtc.read(RIS)), (15, 1));
    }

    /// Sections 3.3.5 to 3.3.7. A set mask bit enables the interrupt.
    #[test]
    fn mask_gates_the_output_but_not_the_raw_status() {
        let mut rtc = started(10, 11);
        rtc.tick(SECOND);
        assert_eq!((rtc.read(RIS), rtc.read(MIS)), (1, 0));
        assert!(!rtc.irq_pending());

        rtc.write(MASK, 1);
        assert_eq!(rtc.read(MASK), 1);
        assert_eq!((rtc.read(RIS), rtc.read(MIS)), (1, 1));
        assert!(rtc.irq_pending());

        rtc.write(MASK, 0);
        assert_eq!(rtc.read(MASK), 0);
        assert_eq!((rtc.read(RIS), rtc.read(MIS)), (1, 0));
        assert!(!rtc.irq_pending());
    }
}
