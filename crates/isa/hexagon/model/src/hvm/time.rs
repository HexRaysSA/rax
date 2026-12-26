//! HVM §10.2 leaves the time base to the implementation. Comet advances
//! one 100 MHz thread cycle per retired packet and skips disabled work
//! while waiting. The clockevent source has its own phase across vmsettime.
use super::Hvm;
use rax_devices_hexagon::comet_timer::{CometTimer, IRQ};
use serde::{Deserialize, Serialize};

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct Time {
    pub(super) timestamp: u64,
    pub timer: CometTimer,
}

impl Hvm {
    pub fn retire(&mut self) {
        self.retire_packets(1);
    }

    /// Account for packets between which no interrupt was polled.
    pub fn retire_packets(&mut self, count: u64) {
        self.advance(count * super::super::clocks::PACKET_CYCLES);
    }

    /// The time that vmgettime returns.
    pub fn timestamp(&self) -> u64 {
        self.time.timestamp
    }

    /// Packets until the timer raises its line, at least one. The poll before
    /// the packet after them can be the first to deliver the interrupt.
    pub fn packets_until_timer(&self) -> u64 {
        self.time.timer.deadline().map_or(u64::MAX, |cycles| {
            cycles.div_ceil(super::super::clocks::PACKET_CYCLES).max(1)
        })
    }

    /// vmsettime can rebase the virtual timestamp. Only the interval
    /// spent inside the interrupt poll belongs to the free-running clocks.
    pub fn poll_timed_interrupt(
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
