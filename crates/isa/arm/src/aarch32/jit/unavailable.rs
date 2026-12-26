//! The runtime of builds and hosts without native regions.

use super::{RegionEnv, RegionStats, RunExit, Step};

/// Interprets every instruction.
#[derive(Debug, Default)]
pub struct RegionJit;

impl RegionJit {
    pub fn new() -> Self {
        RegionJit
    }

    /// Whether this build can run native code on this host.
    pub fn supported() -> bool {
        false
    }

    pub fn enabled(&self) -> bool {
        false
    }

    pub fn set_enabled(&mut self, _enabled: bool) {}

    pub fn set_threshold(&mut self, _entries: u32) {}

    pub fn set_verify(&mut self, _verify: bool) {}

    pub fn regions(&self) -> usize {
        0
    }

    pub fn stats(&self) -> RegionStats {
        RegionStats::default()
    }

    pub fn clear(&mut self) {}

    pub fn exclude(&mut self, _address: u32) {}

    pub fn flush_data(&mut self) {}

    pub fn flush_translations(&mut self) {}

    /// Runs at most `budget` instructions.
    pub fn run<E: RegionEnv>(&mut self, env: &mut E, budget: u32) -> RunExit {
        for _ in 0..budget {
            match env.step() {
                Step::Continue => {}
                Step::Resync => return RunExit::Resync,
                Step::Stop => return RunExit::Stop,
            }
        }
        RunExit::Budget
    }
}
