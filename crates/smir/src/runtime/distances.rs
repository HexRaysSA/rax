//! Decides whether native code expects the host addresses of its loads.
//!
//! A load that decides a branch uses the distance between guest and host addresses
//! that the last access through its base register had, see
//! [`crate::optimize::deciding_loads`]. That is faster if most pages have the same
//! distance, as in a process that has touched its memory in order. Each mistake
//! costs a wrong guess of the host. So native code counts them, and a CPU with many
//! mistakes compiles its regions again without this kind of load.
//!
//! Only the speed of the code depends on it, never what the code does.

/// What a CPU knows about the distances of its loads.
#[derive(Clone, Copy, Debug)]
pub struct ExpectedDistances {
    /// Mistakes slow down a program if fewer instructions than this retire for
    /// each.
    insns_per_mistake: u64,
    /// Instruction count of the CPU at the last report.
    start: u64,
    vary: bool,
}

impl ExpectedDistances {
    /// Mistakes that are worth a report.
    pub const MISTAKES_PER_REPORT: u64 = 1 << 14;

    /// Expect distances until fewer than `insns_per_mistake` instructions retire for
    /// each mistake. The value depends on the instructions of the guest, so measure
    /// it with programs whose pages have different distances.
    pub fn new(insns_per_mistake: u64) -> Self {
        Self {
            insns_per_mistake,
            start: 0,
            vary: false,
        }
    }

    /// Whether new regions expect distances.
    pub fn are_used(&self) -> bool {
        !self.vary
    }

    /// Take a report of `mistakes` when the CPU has executed `insn_count`
    /// instructions. Returns whether the regions have to be compiled again.
    pub fn report(&mut self, mistakes: u64, insn_count: u64) -> bool {
        let insns = insn_count.wrapping_sub(self.start);
        self.start = insn_count;
        let are_frequent = insns / self.insns_per_mistake < mistakes;
        are_frequent && !std::mem::replace(&mut self.vary, true)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_program_with_many_mistakes_stops_expecting_distances() {
        const MISTAKES: u64 = ExpectedDistances::MISTAKES_PER_REPORT;
        const INSNS_PER_MISTAKE: u64 = 50;
        let mut distances = ExpectedDistances::new(INSNS_PER_MISTAKE);
        let count = MISTAKES * INSNS_PER_MISTAKE;
        assert!(!distances.report(MISTAKES, count));
        assert!(distances.are_used());
        // Only the instructions since the last report count.
        assert!(distances.report(MISTAKES, count + count - 1));
        assert!(!distances.are_used());
        // The other regions are gone already.
        assert!(!distances.report(MISTAKES, count + count));
        assert!(!distances.are_used());
    }
}
