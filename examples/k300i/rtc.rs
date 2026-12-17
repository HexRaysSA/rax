//! Deterministic RTC for R2AE033. The guest accesses binary fields in the
//! low bytes of halfwords. Leave control registers and alarms guest-writable.
use super::Bus;

const BASE: u32 = 0xf905_0000;
const HZ: u32 = 1 << 15;
const TICKS: u32 = 250;

impl Bus {
    pub(super) fn init_rtc(&mut self) {
        // 0x447487a4 checks controller state and calendar/alarm validity.
        // Model a running clock with retained epoch and disabled alarms.
        for (offset, value) in [
            (0x0c, 1),
            (0x0e, 1),
            (0x10, 70),
            (0x12, 19),
            (0x36, 1),
            (0x38, 1),
            (0x3a, 70),
            (0x1e, 0xd8),
            (0x58, 0x8c),
        ] {
            self.put(BASE + offset, value);
        }
    }

    pub(super) fn advance_rtc(&mut self) {
        // 0x4474865c bounds the fractional fields at 255 and 127.
        // The 1104 ms wait in 0x447483dc spans 276 OSE ticks. Retain the
        // division remainder so 250 ticks advance exactly one second.
        let phase = self.rtc_remainder + HZ;
        self.rtc_remainder = phase % TICKS;
        let fraction =
            u32::from(self.get(BASE)) + (u32::from(self.get(BASE + 2) & 127) << 8) + phase / TICKS;
        self.put(BASE, fraction as u8);
        self.put(BASE + 2, ((fraction >> 8) & 127) as u8);
        if fraction < HZ {
            return;
        }
        for (offset, maximum) in [(4, 59), (6, 59), (8, 23)] {
            let v = self.get(BASE + offset);
            if v < maximum {
                self.put(BASE + offset, v + 1);
                return;
            }
            self.put(BASE + offset, 0);
        }
        let year = u16::from(self.get(BASE + 0x12)) * 100 + u16::from(self.get(BASE + 0x10));
        let month = self.get(BASE + 0xe);
        let days = match month {
            2 if year % 400 == 0 || (year % 4 == 0 && year % 100 != 0) => 29,
            2 => 28,
            4 | 6 | 9 | 11 => 30,
            _ => 31,
        };
        let day = self.get(BASE + 0xc);
        if day < days {
            self.put(BASE + 0xc, day + 1);
            return;
        }
        self.put(BASE + 0xc, 1);
        if month < 12 {
            self.put(BASE + 0xe, month + 1);
            return;
        }
        self.put(BASE + 0xe, 1);
        self.put(BASE + 0x10, ((year + 1) % 100) as u8);
        self.put(BASE + 0x12, ((year + 1) / 100) as u8);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rax::isa::arm::aarch32::cpu::ArmMemory;

    #[test]
    fn guest_clock_check_and_fractional_carry() {
        let mut bus = Bus::new(Vec::new());
        assert_eq!(bus.read_halfword(BASE + 0x58).unwrap(), 0x8c);
        assert_eq!(bus.read_halfword(BASE + 0x1e).unwrap(), 0xd8);
        for tick in 1..=500 {
            bus.tick().unwrap();
            let elapsed = tick * 32768 / 250;
            assert_eq!(bus.read_halfword(BASE).unwrap(), (elapsed & 255) as u16);
            assert_eq!(
                bus.read_halfword(BASE + 2).unwrap(),
                ((elapsed >> 8) & 127) as u16
            );
            assert_eq!(bus.read_halfword(BASE + 4).unwrap(), (tick / 250) as u16);
        }
        assert_eq!(bus.rtc_remainder, 0);
    }

    #[test]
    fn calendar_carries_across_february_and_century_without_touching_alarms() {
        let mut bus = Bus::new(Vec::new());
        bus.write_halfword(BASE + 0x2a, 37).unwrap();
        for (start, end) in [
            ([28, 2, 0, 19], [1, 3, 0, 19]),
            ([28, 2, 0, 20], [29, 2, 0, 20]),
            ([29, 2, 0, 20], [1, 3, 0, 20]),
            ([30, 4, 5, 20], [1, 5, 5, 20]),
            ([31, 12, 99, 19], [1, 1, 0, 20]),
        ] {
            for (offset, value) in [0xc, 0xe, 0x10, 0x12].into_iter().zip(start) {
                bus.write_halfword(BASE + offset, value).unwrap();
            }
            for (offset, value) in [(0, 255), (2, 127), (4, 59), (6, 59), (8, 23)] {
                bus.write_halfword(BASE + offset, value).unwrap();
            }
            bus.tick().unwrap();
            assert_eq!([4, 6, 8].map(|offset| bus.get(BASE + offset)), [0; 3]);
            assert_eq!(
                [0xc, 0xe, 0x10, 0x12].map(|offset| bus.get(BASE + offset)),
                end
            );
            assert_eq!(bus.read_halfword(BASE + 0x2a).unwrap(), 37);
        }
    }
}
