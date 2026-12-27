//! UTIMER, whose period is not a whole number of packets. Native code finds
//! its value behind any number of packets with one multiplication.

/// Greatest number of packets in a run.
pub const MAX_RUN: u32 = 1 << 15;
/// Bits of the fraction of a tick in the cells of the timer.
pub(super) const FRACTION: u32 = 43;
/// Greatest period, which is the one of the Qtimer of a Monitor board.
const MAX_PERIOD: u32 = 200_000_000;
/// Limit for the ticks that a packet adds.
const MAX_TICKS: u64 = 32;

// `scale` rounds up, so the sum for `MAX_RUN` packets and the phase exceeds
// the exact one by less than `MAX_RUN + 1`. The distance of a value to the next
// tick is a multiple of `1 / period`, which is more than that. The sum has less
// than 64 bits.
const _: () = {
    assert!((1 << FRACTION) / MAX_PERIOD as u64 > MAX_RUN as u64 + 1);
    assert!(MAX_RUN as u64 * MAX_TICKS <= 1 << (63 - FRACTION));
};

/// State of the timer at the start of a run. Every packet adds `rate` to
/// `phase`, and the timer advances whenever that has grown by `period`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Timer {
    pub count: u64,
    /// The bits that the timer has.
    pub mask: u64,
    pub rate: u32,
    pub phase: u32,
    pub period: u32,
}

impl Timer {
    /// A timer that always reads as zero.
    pub const HIDDEN: Self = Self {
        count: 0,
        mask: 0,
        rate: 0,
        phase: 0,
        period: 1,
    };

    /// Fractions of a tick for each packet and at the start of the run.
    pub(super) fn fractions(self) -> [u64; 2] {
        assert!(self.phase < self.period && self.period <= MAX_PERIOD);
        assert!(u64::from(self.rate) < MAX_TICKS * u64::from(self.period));
        [self.rate, self.phase].map(|value| self.scale(value))
    }

    /// `value * 2^FRACTION / period`, rounded up.
    fn scale(self, value: u32) -> u64 {
        const LOW: u32 = FRACTION - 32;
        let period = u64::from(self.period);
        let value = u64::from(value) << 32;
        (value / period << LOW) + ((value % period) << LOW).div_ceil(period)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn exact(timer: Timer, packets: u32) -> u64 {
        let sum = u64::from(packets) * u64::from(timer.rate) + u64::from(timer.phase);
        sum / u64::from(timer.period)
    }

    #[test]
    fn fractions_give_the_exact_ticks_behind_every_packet() {
        // Comet, and Qtimers with their usual, the lowest and other rates.
        let rates = [
            (24, 125),
            (19_200_000, MAX_PERIOD),
            (1, MAX_PERIOD),
            (MAX_PERIOD - 1, MAX_PERIOD),
            (199_999_991, MAX_PERIOD),
            (u32::MAX, MAX_PERIOD),
            (0, 1),
        ];
        for (rate, period) in rates {
            let phases = [0, 1, period / 2, period.saturating_sub(2), period - 1];
            for phase in phases.map(|phase| phase % period) {
                let timer = Timer {
                    count: 0,
                    mask: u64::MAX,
                    rate,
                    phase,
                    period,
                };
                let [step, start] = timer.fractions();
                for packets in 0..=MAX_RUN {
                    let ticks = (u64::from(packets) * step + start) >> FRACTION;
                    assert_eq!(ticks, exact(timer, packets), "{timer:?} {packets}");
                }
            }
        }
    }

    /// The greatest phase right in front of a tick at the end of a run.
    #[test]
    fn a_tick_behind_the_last_packet_is_not_early() {
        for rate in [19_200_000, 199_999_991, 77_777_777, u32::MAX] {
            let advance = u64::from(MAX_RUN) * u64::from(rate) % u64::from(MAX_PERIOD);
            let phase = (u64::from(MAX_PERIOD) - 1 - advance) as u32;
            let timer = Timer {
                count: 0,
                mask: u64::MAX,
                rate,
                phase,
                period: MAX_PERIOD,
            };
            let [step, start] = timer.fractions();
            let ticks = (u64::from(MAX_RUN) * step + start) >> FRACTION;
            assert_eq!(ticks, exact(timer, MAX_RUN), "{timer:?}");
        }
    }
}
