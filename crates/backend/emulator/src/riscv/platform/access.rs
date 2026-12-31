//! Controller accesses of a hart whose retirement is not published yet.

use rax_isa_riscv::cpu::cause;
use rax_isa_riscv::memory::DeviceEffect;

use super::{FREQUENCY_HZ, Platform, Signals};

/// `mip` bits of the interrupt inputs, in the order of [`Signals::lines`].
const INPUTS: [u64; 4] = [
    1 << cause::INT_M_SOFTWARE,
    1 << cause::INT_M_TIMER,
    1 << cause::INT_M_EXTERNAL,
    1 << cause::INT_S_EXTERNAL,
];

/// The state of the controllers at one instruction, as its hart sees it.
#[derive(Clone, Copy, Debug)]
pub(in crate::riscv) struct Access {
    /// Counter value of the instruction.
    pub ticks: u64,
    lines: u64,
    /// `mtimecmp` of the hart and the offset of `mtime`.
    timer: (u64, u64),
}

impl Signals {
    /// The interrupt inputs that are pending, as bits of `mip`.
    fn lines(&self) -> u64 {
        let (machine, supervisor) = self.external.unwrap_or_default();
        let levels = [self.software, self.timer, machine, supervisor];
        let pending = INPUTS.into_iter().zip(levels).filter(|(_, level)| *level);
        pending.fold(0, |lines, (input, _)| lines | input)
    }
}

impl Platform {
    /// Let the hart `id` access controllers after `unpublished` instructions
    /// whose retirement the clock does not contain yet. `None` if the hart has
    /// to sample its inputs first, or if the time of the instruction is unknown.
    pub(in crate::riscv) fn begin_access(
        &self,
        id: u32,
        unpublished: Option<u64>,
    ) -> Option<Access> {
        if unpublished.is_none() && self.clock.mode().uses_retirement() {
            return None;
        }
        if !self.contains_hart(id) || !self.accepts_samples().is_ok_and(|accepted| accepted) {
            return None;
        }
        let retired = unpublished.unwrap_or(0);
        let ticks = self.clock.counter_ticks_after(FREQUENCY_HZ, retired);
        let (lines, timer) = self.inputs_at(id, ticks);
        let access = Access {
            ticks,
            lines,
            timer,
        };
        (lines == self.inputs.sampled(id as usize)).then_some(access)
    }

    /// What the hart `id` has to know after the accesses of an instruction.
    pub(in crate::riscv) fn end_access(&self, id: u32, access: &Access) -> DeviceEffect {
        let (lines, timer) = self.inputs_at(id, access.ticks);
        if lines != access.lines {
            self.inputs.set_sampled(id as usize, lines);
        }
        DeviceEffect {
            asserted: lines & !access.lines,
            deasserted: access.lines & !lines,
            // Native code runs until the timer interrupt that was programmed
            // when it started.
            ends_slice: timer != access.timer || self.shutdown(),
        }
    }

    fn inputs_at(&self, id: u32, ticks: u64) -> (u64, (u64, u64)) {
        let id = id as usize;
        let signals = self.inputs.signals(id, ticks, self.plic_enabled());
        (signals.lines(), self.inputs.timer(id))
    }

    /// [`signals`](Self::signals), which the hart `id` takes over.
    pub(in crate::riscv) fn sample(&self, id: u32) -> rax_core::error::Result<Option<Signals>> {
        let signals = self.signals(id)?;
        if let Some(signals) = &signals {
            self.inputs.set_sampled(id as usize, signals.lines());
        }
        Ok(signals)
    }
}
