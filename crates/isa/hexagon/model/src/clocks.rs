//! UPCYCLE and UTIMER progress on the deterministic Comet time base.
//! V5x §2.3.9, V60/V61 Table 2-3, V69 §§2.2.9 and 2.2.13.
use super::{HexagonHvm, counters, decode::isa_at_least};
use rax_core::guest::HexagonIsa;
use rax_devices_hexagon::subsystem::TimerRate;

/// One retired packet per 100 MHz thread cycle at 600 MHz.
pub const PACKET_CYCLES: u64 = 600 / 100;

/// The Qtimer runs at 19.2 MHz. Express its phase in 1/125 tick units.
const DENOMINATOR: u64 = 125;
const NUMERATOR: u64 = 4;
const WRAP_PHASE: u64 = (((1u128 << 64) * NUMERATOR as u128) % DENOMINATOR as u128) as u64;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Profile {
    None,
    Cycle,
    CycleAndTimer,
}
impl Profile {
    pub fn for_isa(isa: HexagonIsa) -> Self {
        if isa_at_least(isa, HexagonIsa::V62) {
            Self::CycleAndTimer
        } else if isa_at_least(isa, HexagonIsa::V55) {
            Self::Cycle
        } else {
            Self::None
        }
    }
}

/// Host grants override each board's User default. Guest reads always
/// have access. The phase correction keeps a Qtimer independent of the
/// wrap of the visible 64-bit processor clock.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ClockControls {
    pub user_upcycle: Option<bool>,
    pub user_utimer: Option<bool>,
    phase_bias: u8,
}

impl ClockControls {
    pub fn accessible(&self, vm: Option<&HexagonHvm>, timer: bool) -> bool {
        counters::accessible(
            vm,
            if timer {
                self.user_utimer
            } else {
                self.user_upcycle
            },
        )
    }

    /// The public counters are integer ticks. Derive the fractional
    /// part from the seeded processor clock until its next wrap.
    pub fn reseed(&mut self) {
        self.phase_bias = 0;
    }

    /// Part of the next tick at this processor cycle, below `DENOMINATOR`.
    fn phase(&self, cycle: u64) -> u64 {
        ((cycle % DENOMINATOR) * NUMERATOR + u64::from(self.phase_bias)) % DENOMINATOR
    }

    /// How packets advance UTIMER behind the packet that sees `cycle` in
    /// UPCYCLE. A wrap of UPCYCLE does not change it.
    pub fn timer_rate(&self, profile: Profile, cycle: u64) -> TimerRate {
        let advances = profile == Profile::CycleAndTimer;
        TimerRate {
            rate: if advances {
                (PACKET_CYCLES * NUMERATOR) as u32
            } else {
                0
            },
            phase: self.phase(cycle) as u32,
            period: DENOMINATOR as u32,
            mask: u64::MAX,
        }
    }

    pub fn advance(&mut self, profile: Profile, cycle: &mut u64, timer: &mut u64, elapsed: u64) {
        if profile == Profile::None || elapsed == 0 {
            return;
        }
        let (next, wrap) = cycle.overflowing_add(elapsed);
        if profile == Profile::CycleAndTimer {
            let phase = self.phase(*cycle);
            // Split the interval first so the multiplication is bounded
            // even for a host-supplied interval of u64::MAX cycles.
            let whole = elapsed / DENOMINATOR * NUMERATOR;
            let part = (elapsed % DENOMINATOR * NUMERATOR + phase) / DENOMINATOR;
            *timer = timer.wrapping_add(whole + part);
            if wrap {
                self.phase_bias = ((u64::from(self.phase_bias) + WRAP_PHASE) % DENOMINATOR) as u8;
            }
        }
        *cycle = next;
    }

    pub fn advance_registers(&mut self, isa: HexagonIsa, registers: &mut [u32; 32], elapsed: u64) {
        let pair = |n: usize| u64::from(registers[n]) | (u64::from(registers[n + 1]) << 32);
        let (mut cycle, mut timer) = (pair(14), pair(30));
        self.advance(Profile::for_isa(isa), &mut cycle, &mut timer, elapsed);
        for (start, ticks) in [(14, cycle), (30, timer)] {
            registers[start] = ticks as u32;
            registers[start + 1] = (ticks >> 32) as u32;
        }
    }

    pub fn encode(self) -> [u8; 2] {
        let flags = |p| match p {
            None => 0,
            Some(false) => 1,
            Some(true) => 2,
        };
        [
            flags(self.user_upcycle) | (flags(self.user_utimer) << 2),
            self.phase_bias,
        ]
    }

    pub fn decode([flags, bias]: [u8; 2], isa: HexagonIsa) -> Option<Self> {
        if bias as u64 >= DENOMINATOR
            || (bias != 0 && Profile::for_isa(isa) != Profile::CycleAndTimer)
        {
            return None;
        }
        let grant = |bits| match bits {
            0 => Some(None),
            1 => Some(Some(false)),
            2 => Some(Some(true)),
            _ => None,
        };
        let clocks = Self {
            user_upcycle: grant(flags & 3)?,
            user_utimer: grant(flags >> 2)?,
            phase_bias: bias,
        };
        (clocks != Self::default()).then_some(clocks)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn rational_timer_matches_a_wide_reference_across_multiple_wraps() {
        let mut clocks = ClockControls::default();
        let mut cycle = 0;
        let mut timer = 0;
        let mut total = 0u128;
        for elapsed in [
            0,
            6,
            6,
            125,
            37500,
            18750u64 << 32,
            u64::MAX,
            1,
            u64::MAX,
            0,
            1,
            6,
        ]
        .into_iter()
        .chain(0..=250)
        {
            clocks.advance(Profile::CycleAndTimer, &mut cycle, &mut timer, elapsed);
            total += u128::from(elapsed);
            assert_eq!(cycle, total as u64);
            assert_eq!(timer, (total * 4 / 125) as u64);
        }
    }
}
