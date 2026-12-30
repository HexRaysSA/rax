//! What a recording costs.

use rax_core::time::{Duration, Instant};
use std::fmt;
use std::sync::atomic::{AtomicU64, Ordering};

/// Time that threads and processes have spent on something, in nanoseconds.
#[derive(Debug, Default)]
#[repr(transparent)]
pub(super) struct Timer(AtomicU64);

impl Timer {
    /// Runs `work` and adds the time that it takes.
    pub fn measure<T>(&self, work: impl FnOnce() -> T) -> T {
        let start = Instant::now();
        let result = work();
        let time = start.elapsed().as_nanos() as u64;
        self.0.fetch_add(time, Ordering::Relaxed);
        result
    }

    pub fn total(&self) -> Duration {
        Duration::from_nanos(self.0.load(Ordering::Relaxed))
    }
}

/// What a recording has cost when a process detaches from it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Usage {
    /// Bytes of the file.
    pub size: u64,
    /// Instructions in the file, as in [`Totals`](super::Totals).
    pub instructions: u64,
    /// Time since the start of the recording.
    pub elapsed: Duration,
    /// Time that all threads together have spent on compressing and writing.
    pub encoding: Duration,
    /// Time that all guest threads together have waited for that.
    pub waiting: Duration,
}

impl fmt::Display for Usage {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{} bytes", self.size)?;
        if self.instructions != 0 {
            let bits = self.size as f64 * 8.0 / self.instructions as f64;
            write!(f, ", {bits:.3} bits per instruction")?;
        }
        let seconds = |time: Duration| time.as_secs_f64();
        write!(
            f,
            "; the run took {:.1} s and encoding {:.1} s, for which the guest waited {:.1} s",
            seconds(self.elapsed),
            seconds(self.encoding),
            seconds(self.waiting)
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn times_add_up() {
        let timer = Timer::default();
        assert_eq!(timer.total(), Duration::ZERO);
        let pause = Duration::from_millis(2);
        for _ in 0..2 {
            timer.measure(|| std::thread::sleep(pause));
        }
        assert!(timer.total() >= 2 * pause);
    }

    #[test]
    fn a_report_has_no_ratio_without_instructions() {
        let mut usage = Usage {
            size: 1000,
            instructions: 4000,
            elapsed: Duration::from_millis(2340),
            encoding: Duration::from_millis(560),
            waiting: Duration::ZERO,
        };
        let times = "; the run took 2.3 s and encoding 0.6 s, for which the guest waited 0.0 s";
        let expected = format!("1000 bytes, 2.000 bits per instruction{times}");
        assert_eq!(usage.to_string(), expected);
        usage.instructions = 0;
        assert_eq!(usage.to_string(), format!("1000 bytes{times}"));
    }
}
