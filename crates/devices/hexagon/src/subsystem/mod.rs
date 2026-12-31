//! Memory-mapped peripherals on the V66G and V68N Monitor profiles.
//! Bases, frame counts and interrupt wiring follow QEMU 20c0565,
//! hw/hexagon/hex-subsys.c and machine_cfg_{v66g,v68n}_1024.h.inc.
mod l2vic;
mod qtimer;
#[cfg(test)]
mod tests;

pub use l2vic::Signal;
use serde::{Deserialize, Serialize};

pub const BASE: u64 = 0xfc90_0000;
pub const FAST: u64 = 0xd81e_0000;
const VIC: u64 = BASE + 0x10000;
const FRAMES: u64 = BASE + 0x21000;
const TIMER_IRQ: u16 = 2;

#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct Subsystem {
    timer: qtimer::Timer,
    vic: l2vic::Controller,
}

/// How packets advance a timer. Each of them adds `rate` to `phase`, and the
/// timer advances by one whenever `phase` reaches `period`, which it drops.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TimerRate {
    pub rate: u32,
    pub phase: u32,
    pub period: u32,
    /// The bits that the timer has.
    pub mask: u64,
}

#[derive(Clone, Copy)]
enum Port {
    TimerControl(u32),
    TimerFrame(u32),
    Controller(u32),
    Fast(u32),
}

const RANGES: [(u64, u64); 4] = [
    (FAST, 0x10000),
    (BASE, 0x1000),
    (VIC, 0x1000),
    (FRAMES, 0x3000),
];

fn port(at: u64) -> Option<Port> {
    for (start, size) in RANGES {
        if at >= start && at - start < size {
            let offset = (at - start) as u32;
            return Some(match start {
                BASE => Port::TimerControl(offset),
                FRAMES => Port::TimerFrame(offset),
                VIC => Port::Controller(offset),
                _ => Port::Fast(offset),
            });
        }
    }
    None
}

pub fn contains(at: u64) -> bool {
    port(at).is_some()
}

/// Largest contiguous prefix of ordinary memory before a device.
pub fn extent(at: u64, len: usize) -> usize {
    for (base, size) in RANGES {
        if at < base {
            return len.min(usize::try_from(base - at).unwrap_or(usize::MAX));
        }
        if at - base < size {
            return 0;
        }
    }
    len
}

impl Subsystem {
    pub fn valid(&self) -> bool {
        self.timer.valid() && self.vic.valid()
    }

    pub fn reseed(&mut self) {
        self.timer.reseed();
    }

    pub fn allowed(&self, at: u64, write: bool) -> bool {
        at & 3 == 0
            && match port(at) {
                Some(Port::TimerFrame(offset)) => self.timer.allowed(offset, write),
                Some(_) => true,
                None => false,
            }
    }

    pub fn read(&self, at: u64, now: u64, vid: [u32; 2]) -> Option<u32> {
        Some(match port(at)? {
            Port::TimerControl(offset) => self.timer.access_read(offset),
            Port::TimerFrame(offset) => self.timer.read(offset, now & qtimer::MASK),
            Port::Controller(offset) => self.vic.read(offset, vid),
            Port::Fast(_) => 0,
        })
    }

    pub fn write(&mut self, at: u64, value: u32, now: u64) -> Option<Signal> {
        match port(at)? {
            Port::TimerControl(offset) => self.timer.access_write(offset, value),
            Port::TimerFrame(offset) => {
                let old = self.timer.outputs();
                self.timer.write(offset, value, now & qtimer::MASK);
                return self.route_timers(old);
            }
            Port::Controller(offset) => return self.vic.write(offset, value),
            Port::Fast(0) => return self.vic.fast(value),
            Port::Fast(_) => {}
        }
        None
    }

    pub fn acknowledge(&mut self, cleared: u32) -> Option<Signal> {
        self.vic.acknowledge(cleared)
    }

    /// Lines for which `acknowledge` returns a signal.
    pub fn successor_lines(&self) -> u32 {
        self.vic.successor_lines()
    }

    fn route_timers(&mut self, old: [bool; 3]) -> Option<Signal> {
        let new = self.timer.outputs();
        if old == new {
            return None;
        }
        for i in 0..3 {
            if old[i] != new[i] {
                self.vic.signal(TIMER_IRQ + i as u16, new[i]);
            }
        }
        self.vic.next()
    }

    pub fn tick(&mut self, now: u64, packets: u128) -> (u64, Option<Signal>) {
        let old = self.timer.outputs();
        let next = self.timer.advance(now, packets);
        (next, self.route_timers(old))
    }

    /// How `tick` advances the timer.
    pub fn timer_rate(&self) -> TimerRate {
        self.timer.rate()
    }

    /// Packets until an unmasked timer output rises, whatever the interrupt
    /// controller makes of it. None if no timer is armed.
    pub fn next_output(&self, now: u64) -> Option<u128> {
        self.timer.wake_after(now, |_| true)
    }

    pub fn wake_after(&self, now: u64, lines: u32) -> Option<u128> {
        self.timer
            .wake_after(now, |i| self.vic.can_signal(TIMER_IRQ + i as u16, lines))
    }
}
