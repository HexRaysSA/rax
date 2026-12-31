//! Values of the registers that advance with every packet. The frame has them
//! as they are at the start of a run, so a packet adds what the packets in
//! front of it have added since then.
use super::values::{Id, Recorder, Value};
use super::*;
use OpWidth::W64;

/// PKTCOUNT in the control registers that a packet writes.
pub(super) const PACKETS: u32 = 3 << 18;
const PACKETS_LOW: u32 = 1 << 18;

impl Recorder {
    /// Value of a counter at packet entry.
    pub(super) fn counter(&mut self, counter: Counter) -> Id {
        let start = self.value(Value::Home(START));
        let budget = self.value(Value::Budget);
        let retired = self.value(Value::Binary(Sub, W64, start, budget));
        let step = self.value(Value::Home(counter.step()));
        let mut advance = self.value(Value::Binary(Mul, W64, retired, step));
        if counter == Counter::Timer {
            let phase = self.value(Value::Home(TIMER_PHASE));
            let sum = self.value(Value::Binary(Add, W64, phase, advance));
            let fraction = self.constant(timer::FRACTION.into());
            advance = self.value(Value::Binary(Shr, W64, sum, fraction));
        }
        let first = self.value(Value::Home(counter.first()));
        let value = self.value(Value::Binary(Add, W64, first, advance));
        if counter == Counter::Timer {
            let mask = self.value(Value::Home(TIMER_MASK));
            return self.value(Value::Binary(And, W64, value, mask));
        }
        value
    }

    /// The value of PKTCOUNT at the start of the run with which all later
    /// packets read what this one writes, for `writes` in [`PACKETS`]. V69
    /// PRM §2.2.12: the packet counts itself first and then writes one half
    /// or both. A program without the permission changes nothing.
    pub(super) fn write_count(&mut self, writes: u32) -> Id {
        let entry = self.counter(Counter::PktCount);
        let step = self.value(Value::Home(Counter::PktCount.step()));
        let counted = self.value(Value::Binary(Add, W64, entry, step));
        let half = |recorder: &mut Self, high: bool| {
            if writes & PACKETS_LOW << u32::from(high) != 0 {
                let cell = recorder.cell(CONTROL + 18 + usize::from(high));
                recorder.word(cell)
            } else {
                recorder.field(counted, if high { 32 } else { 0 }, 32, false)
            }
        };
        let low = half(self, false);
        let high = half(self, true);
        let distance = self.constant(32);
        let high = self.value(Value::Binary(Shl, W64, high, distance));
        let written = self.value(Value::Binary(Or, W64, high, low));
        let change = self.value(Value::Binary(Sub, W64, written, counted));
        let first = self.value(Value::Home(Counter::PktCount.first()));
        let first = self.value(Value::Binary(Add, W64, first, change));
        // `first` and the step are zero without the permission.
        let writable = self.value(Value::Home(PACKETS_WRITABLE));
        self.value(Value::Binary(And, W64, first, writable))
    }
}
