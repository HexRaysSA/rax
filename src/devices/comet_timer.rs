//! Comet UP sleep-clock timer. The register layout and IRQ follow Linux
//! v6.12 arch/hexagon/kernel/time.c, the clock rates follow setup.c.
//! The CPU owns the device so its register writes share packet commit.
use serde::{Deserialize, Serialize};

pub(crate) const BASE: u32 = 0xab00_0000;
pub(crate) const IRQ: u8 = 3;
const ENABLE: u32 = 1;
const CLEAR_ON_MATCH: u32 = 2;
const PERIOD: u64 = 600_000_000 / 32_000;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub(crate) struct CometTimer {
    compare: u32,
    count: u32,
    control: u32,
    // Progress of the continuously running source, in 600 MHz pcycles.
    phase: u32,
}

impl CometTimer {
    pub(crate) fn valid(&self) -> bool {
        self.control & !(ENABLE | CLEAR_ON_MATCH) == 0 && u64::from(self.phase) < PERIOD
    }

    pub(crate) fn contains(address: u32) -> bool {
        address.wrapping_sub(BASE) < 0x1000
    }

    // Even a large identity mapping must stop at the device aperture.
    pub(crate) fn limit(address: u32, remaining: usize) -> usize {
        if address < BASE {
            remaining.min((BASE - address) as usize)
        } else {
            remaining
        }
    }

    pub(crate) fn word(address: u32) -> bool {
        address.wrapping_sub(BASE) < 16 && address & 3 == 0
    }

    pub(crate) fn read(&self, address: u32) -> [u8; 4] {
        debug_assert!(Self::word(address));
        match address - BASE {
            0 => self.compare,
            4 => self.count,
            8 => self.control,
            _ => 0, // CLEAR never latches.
        }
        .to_le_bytes()
    }

    pub(crate) fn write(&mut self, address: u32, bytes: [u8; 4]) {
        debug_assert!(Self::word(address));
        let value = u32::from_le_bytes(bytes);
        match address - BASE {
            0 => self.compare = value,
            8 => self.control = value & (ENABLE | CLEAR_ON_MATCH),
            12 if value & 1 != 0 => self.count = 0,
            _ => {} // COUNT is read-only.
        }
    }

    // Equality is sampled on an increment. A compare equal to the current
    // count is one full 32-bit revolution away, including a zero reload.
    fn remaining(&self) -> u64 {
        match self.compare.wrapping_sub(self.count) {
            0 => 1 << 32,
            ticks => u64::from(ticks),
        }
    }

    pub(crate) fn deadline(&self) -> Option<u64> {
        (self.control & ENABLE != 0).then(|| self.remaining() * PERIOD - u64::from(self.phase))
    }

    /// Return whether one or more rising edges occurred. The interrupt
    /// controller latches a single pending bit even across multiple periods.
    pub(crate) fn advance(&mut self, cycles: u64) -> bool {
        let phase = u64::from(self.phase) + cycles % PERIOD;
        let ticks = cycles / PERIOD + phase / PERIOD;
        self.phase = (phase % PERIOD) as u32;
        if ticks == 0 || self.control & ENABLE == 0 {
            return false;
        }
        let first = self.remaining();
        if ticks < first || self.control & CLEAR_ON_MATCH == 0 {
            self.count = self.count.wrapping_add(ticks as u32);
        } else {
            self.count = 0;
            self.count = ((ticks - first) % self.remaining()) as u32;
        }
        ticks >= first
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn word_decode_and_reset_are_exact() {
        let mut t = CometTimer::default();
        for offset in 0..=0x1000 {
            assert_eq!(CometTimer::contains(BASE + offset), offset < 0x1000);
            assert_eq!(
                CometTimer::word(BASE + offset),
                matches!(offset, 0 | 4 | 8 | 12)
            );
        }
        assert!(!CometTimer::contains(BASE - 1));
        for offset in [0, 4, 8, 12] {
            assert_eq!(t.read(BASE + offset), [0; 4]);
        }
        t.write(BASE, [1, 2, 3, 4]);
        t.write(BASE + 4, [0xff; 4]);
        t.write(BASE + 8, [0xff; 4]);
        assert_eq!(t.compare, 0x0403_0201);
        assert_eq!(t.control, 3);
        assert_eq!(t.count, 0);
        assert!(t.valid());
        assert!(!t.advance(PERIOD));
        t.write(BASE + 12, [0; 4]);
        assert_eq!(t.count, 1);
        t.write(BASE + 12, 1u32.to_le_bytes());
        assert_eq!(t.count, 0);
        assert_eq!(t.read(BASE + 12), [0; 4]);
    }

    #[test]
    fn deadlines_wrap_and_periodic_reload_is_constant_time() {
        for compare in [0, 1, 7, 0xffff_ffff] {
            for count in [0, 1, 7, 0xffff_ffff] {
                for control in [1, 3] {
                    let mut t = CometTimer {
                        compare,
                        count,
                        control,
                        phase: 3,
                    };
                    let deadline = t.deadline().unwrap();
                    assert!(deadline > 0);
                    assert!(!t.advance(deadline - 1));
                    assert_eq!(t.count, compare.wrapping_sub(1));
                    assert_eq!(t.deadline(), Some(1));
                    assert!(t.advance(1));
                    assert_eq!(t.count, if control == 1 { compare } else { 0 });
                    assert_eq!(t.phase, 0);
                }
            }
        }
        let mut t = CometTimer {
            compare: 7,
            control: 3,
            ..Default::default()
        };
        assert!(t.advance((7 * 1_000_000_000 + 4) * PERIOD + 10));
        assert_eq!(t.count, 4);
        assert_eq!(t.deadline(), Some(3 * PERIOD - 10));
    }

    #[test]
    fn stopped_counter_keeps_source_phase() {
        let mut t = CometTimer::default();
        assert!(!t.advance(5 * PERIOD - 1));
        assert_eq!(t.deadline(), None);
        t.write(BASE, 1u32.to_le_bytes());
        t.write(BASE + 8, 1u32.to_le_bytes());
        assert_eq!(t.deadline(), Some(1));
        assert!(t.advance(1));
        assert_eq!(t.count, 1);
        assert!(!t.advance(PERIOD));
        assert_eq!(t.count, 2);
    }
}
