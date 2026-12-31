//! Gives the host thread away while the hart waits for another one.
//!
//! A hart that spins on a lock can keep the lock's owner off the host CPU when
//! there are more harts than host CPUs. PAUSE, WRS.NTO and WRS.STO mark such
//! loops.

use super::RiscVCpu;

/// Hints of one loop before other threads get the host CPU.
pub(crate) const HINTS: u32 = 64;
/// Retired instructions between two hints of one loop.
pub(crate) const LOOP_LENGTH: u64 = 64;

/// The wait loop that the hart is in. Native code counts the hints itself.
#[derive(Debug, Default)]
pub(crate) struct SpinWait {
    /// `instret` at the last hint.
    pub last: u64,
    pub hints: u32,
}

impl SpinWait {
    /// Account for a hint at `instret`. Returns whether the wait takes long.
    fn hint(&mut self, instret: u64) -> bool {
        if instret.wrapping_sub(self.last) > LOOP_LENGTH {
            self.hints = 0;
        }
        self.last = instret;
        self.hints += 1;
        let is_long = self.hints == HINTS;
        if is_long {
            self.hints = 0;
        }
        is_long
    }
}

impl RiscVCpu {
    /// Execute an instruction that marks a wait loop.
    pub(crate) fn spin_wait(&mut self) {
        if self.spin_wait.hint(self.instret) {
            std::thread::yield_now();
        } else {
            std::hint::spin_loop();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_a_loop_of_hints_gives_the_thread_away() {
        let mut wait = SpinWait::default();
        // Hints far from each other belong to different waits.
        for hint in 1..1000 {
            assert!(!wait.hint(hint * (LOOP_LENGTH + 1)));
        }
        let start = 1_000_000;
        let long: Vec<_> = (0..u64::from(3 * HINTS))
            .filter(|&hint| wait.hint(start + hint * LOOP_LENGTH))
            .collect();
        assert_eq!(long, [63, 127, 191]);
    }
}
