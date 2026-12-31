//! What the harts sample from the shared controllers.
//!
//! Every hart reads its interrupt lines and `time` before each step, and many
//! instructions read `time`. A copy of the relevant registers makes that
//! possible without the lock that orders controller accesses.

use std::ops::{Deref, DerefMut};
use std::sync::MutexGuard;
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU64, Ordering};

use super::{PlatformCheckpoint, Signals, State};

const SOFTWARE: u8 = 1;
const MACHINE_EXTERNAL: u8 = 2;
const SUPERVISOR_EXTERNAL: u8 = 4;

struct HartInputs {
    /// `mtimecmp`.
    compare: AtomicU64,
    lines: AtomicU8,
    /// The interrupt inputs that the hart sampled last, as bits of `mip`.
    sampled: AtomicU64,
    /// Another hart asked this one to start.
    start_requested: AtomicBool,
}

/// Copy of the controller state that the harts sample. The registers are
/// independent of each other, so a hart may see one change before another.
pub(super) struct Inputs {
    /// Added to the counter to produce `mtime`.
    offset: AtomicU64,
    harts: Box<[HartInputs]>,
}

impl Inputs {
    pub fn new(count: usize, registers: &PlatformCheckpoint) -> Self {
        let harts = (0..count).map(|_| HartInputs {
            compare: AtomicU64::new(u64::MAX),
            lines: AtomicU8::new(0),
            sampled: AtomicU64::new(0),
            start_requested: AtomicBool::new(false),
        });
        let inputs = Self {
            offset: AtomicU64::new(0),
            harts: harts.collect(),
        };
        inputs.publish(registers);
        inputs
    }

    /// Copy `registers`, which the caller has locked.
    fn publish(&self, registers: &PlatformCheckpoint) {
        let PlatformCheckpoint { clint, plic, .. } = registers;
        self.offset.store(clint.offset, Ordering::Release);
        for (id, hart) in self.harts.iter().enumerate() {
            let (machine, supervisor) = plic
                .as_ref()
                .map_or((false, false), |plic| plic.hart_lines(id));
            let mut lines = 0;
            for (line, level) in [
                (SOFTWARE, clint.msip[id]),
                (MACHINE_EXTERNAL, machine),
                (SUPERVISOR_EXTERNAL, supervisor),
            ] {
                lines |= if level { line } else { 0 };
            }
            hart.compare.store(clint.compare[id], Ordering::Release);
            hart.lines.store(lines, Ordering::Release);
        }
    }

    pub fn time(&self, ticks: u64) -> u64 {
        ticks.wrapping_add(self.offset.load(Ordering::Acquire))
    }

    /// `mtimecmp` of the hart `id` and the offset of `mtime`.
    pub fn timer(&self, id: usize) -> (u64, u64) {
        let compare = self.harts[id].compare.load(Ordering::Acquire);
        (compare, self.offset.load(Ordering::Acquire))
    }

    /// The inputs of the hart `id` after `ticks`. `has_plic` tells whether a
    /// PLIC drives the external interrupt lines.
    pub fn signals(&self, id: usize, ticks: u64, has_plic: bool) -> Signals {
        let (compare, offset) = self.timer(id);
        let lines = self.harts[id].lines.load(Ordering::Acquire);
        let time = ticks.wrapping_add(offset);
        Signals {
            time,
            software: lines & SOFTWARE != 0,
            timer: time >= compare,
            external: has_plic.then_some((
                lines & MACHINE_EXTERNAL != 0,
                lines & SUPERVISOR_EXTERNAL != 0,
            )),
        }
    }

    /// Record the interrupt inputs that the hart `id` works with. Only its own
    /// thread does that.
    pub fn set_sampled(&self, id: usize, lines: u64) {
        self.harts[id].sampled.store(lines, Ordering::Relaxed);
    }

    pub fn sampled(&self, id: usize) -> u64 {
        self.harts[id].sampled.load(Ordering::Relaxed)
    }

    /// Record whether the hart `id` has a start request. The caller has locked
    /// the request itself.
    pub fn set_start_request(&self, id: usize, requested: bool) {
        self.harts[id]
            .start_requested
            .store(requested, Ordering::Release);
    }

    pub fn has_start_request(&self, id: usize) -> bool {
        self.harts[id].start_requested.load(Ordering::Acquire)
    }
}

/// The locked controllers. The harts see changes before the lock is released.
pub(super) struct Controllers<'a> {
    state: MutexGuard<'a, State>,
    inputs: &'a Inputs,
    is_changed: bool,
}

impl<'a> Controllers<'a> {
    pub fn new(state: MutexGuard<'a, State>, inputs: &'a Inputs) -> Self {
        Self {
            state,
            inputs,
            is_changed: false,
        }
    }
}

impl Deref for Controllers<'_> {
    type Target = State;

    fn deref(&self) -> &State {
        &self.state
    }
}

impl DerefMut for Controllers<'_> {
    fn deref_mut(&mut self) -> &mut State {
        self.is_changed = true;
        &mut self.state
    }
}

impl Drop for Controllers<'_> {
    fn drop(&mut self) {
        if self.is_changed {
            self.inputs.publish(&self.state.registers);
        }
    }
}
