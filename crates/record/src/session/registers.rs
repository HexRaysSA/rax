//! What a lane knows about the registers of its contexts.

use crate::chunk::{Capture, Event};
use std::collections::HashMap;

/// The registers of every context after its last recorded instruction.
#[derive(Default)]
pub(super) struct Registers {
    /// Number of recorded cells. The others stay unknown.
    cells: usize,
    /// The context to which `known` belongs.
    context: u64,
    /// Empty if the context has no recorded instruction.
    known: Vec<u64>,
    others: HashMap<u64, Vec<u64>>,
    now: Vec<u64>,
}

impl Registers {
    /// Records the first `cells` cells of each context.
    pub fn new(cells: usize) -> Self {
        Self {
            cells,
            now: vec![0; cells],
            ..Self::default()
        }
    }

    /// `context` is about to run a recorded instruction. `read` tells its
    /// registers. Everything that has changed since its last one is an event.
    #[inline]
    pub fn before(&mut self, context: u64, capture: &mut Capture, read: impl FnOnce(&mut [u64])) {
        if self.cells == 0 {
            return;
        }
        if self.context != context {
            self.switch(context);
        }
        read(&mut self.now);
        if self.now != self.known {
            self.report(capture);
        }
    }

    #[cold]
    fn switch(&mut self, context: u64) {
        let known = self.others.remove(&context).unwrap_or_default();
        let last = std::mem::replace(&mut self.known, known);
        if !last.is_empty() {
            self.others.insert(self.context, last);
        }
        self.context = context;
    }

    #[cold]
    fn report(&mut self, capture: &mut Capture) {
        let is_new = |(cell, value): &(u16, u64)| self.known.get(usize::from(*cell)) != Some(value);
        let cells = (0..).zip(self.now.iter().copied()).filter(is_new);
        capture.event(Event::Registers(cells.collect()));
        self.known.clone_from(&self.now);
    }

    /// The instruction has ended. `read` tells the registers of the context of
    /// [`Self::before`].
    #[inline]
    pub fn after(&mut self, capture: &mut Capture, read: impl FnOnce(&mut [u64])) {
        if self.cells == 0 {
            return;
        }
        read(&mut self.now);
        for (cell, (known, now)) in (0..).zip(self.known.iter_mut().zip(&self.now)) {
            if known != now {
                *known = *now;
                capture.cell(cell, *now);
            }
        }
    }

    /// `context` has ended. Another one can get its number.
    pub fn forget(&mut self, context: u64) {
        if self.context == context {
            self.known.clear();
        }
        self.others.remove(&context);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn each_context_has_its_own_registers() {
        let mut capture = Capture::default();
        let mut registers = Registers::new(2);
        let mut step = |context: u64, before: [u64; 2], after: [u64; 2]| {
            registers.before(context, &mut capture, |cells| {
                cells.copy_from_slice(&before)
            });
            registers.after(&mut capture, |cells| cells.copy_from_slice(&after));
            capture.finish(0);
            if after == [9, 9] {
                registers.forget(context);
            }
        };
        step(0, [0, 0], [0, 1]);
        step(0, [0, 1], [0, 1]);
        step(1, [5, 6], [7, 8]);
        // The system has changed a register of the first context.
        step(0, [2, 1], [3, 4]);
        step(1, [7, 8], [9, 9]);
        step(1, [9, 9], [9, 0]);
        let expected = [
            (0, vec![(0, 0), (1, 0)]),
            (2, vec![(0, 5), (1, 6)]),
            (3, vec![(0, 2)]),
            (5, vec![(0, 9), (1, 9)]),
        ];
        let expected = expected.map(|(index, cells)| (index, Event::Registers(cells)));
        assert_eq!(capture.events, expected);
        assert_eq!(capture.changes, [1, 0, 2, 2, 2, 1]);
        assert_eq!(capture.cells, [1, 0, 1, 0, 1, 0, 1, 1]);
        assert_eq!(capture.values, [1, 7, 8, 3, 4, 9, 9, 0]);
    }

    #[test]
    fn nothing_is_read_that_is_not_recorded() {
        let mut capture = Capture::default();
        let mut registers = Registers::new(0);
        registers.before(3, &mut capture, |_| unreachable!());
        registers.after(&mut capture, |_| unreachable!());
        assert!(capture.is_empty());
    }
}
