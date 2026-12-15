//! HVM §10.2 leaves the time base to the implementation. Comet advances
//! one 100 MHz thread cycle per retired packet and skips disabled work
//! while waiting. The clockevent source has its own phase across vmsettime.
use super::Hvm;
use crate::devices::comet_timer::{CometTimer, IRQ};
use serde::{Deserialize, Serialize};

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub(crate) struct Time {
    pub(super) timestamp: u64,
    pub(crate) timer: CometTimer,
}

impl Hvm {
    pub(crate) fn retire(&mut self) {
        self.advance(super::super::clocks::PACKET_CYCLES);
    }

    /// vmsettime can rebase the virtual timestamp. Only the interval
    /// spent inside the interrupt poll belongs to the free-running clocks.
    pub(crate) fn poll_timed_interrupt(
        &mut self,
        pc: u32,
        r: &mut [u32; 32],
    ) -> (Option<super::events::Resume>, u64) {
        let start = self.time.timestamp;
        let action = self.poll_interrupt(pc, r);
        (action, self.time.timestamp.wrapping_sub(start))
    }

    fn advance(&mut self, cycles: u64) {
        self.time.timestamp = self.time.timestamp.wrapping_add(cycles);
        if self.time.timer.advance(cycles) {
            self.post_interrupt(IRQ);
        }
    }

    pub(super) fn idle_until_timer(&mut self) {
        if self.interrupt_window() & (1 << IRQ) != 0
            && let Some(cycles) = self.time.timer.deadline()
        {
            self.advance(cycles);
        }
    }
}
