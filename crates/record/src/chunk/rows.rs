//! Walks over a capture with the registers: collects what the rules of a group
//! read and what they should compute, one row for each execution.
//!
//! The rows of a group are next to each other, so that each rule can be
//! compared with all of them in one loop.

use super::capture::{Capture, Shape};
use super::catalog::NONE;
use super::event::Event;
use super::state::{Contexts, Registers};
use crate::wire::{FormatError, Result};
use std::collections::HashMap;
use std::ops::Range;

/// Words of a row that hold one [`crate::shadow::Found`] each.
const FOUND_WORDS: usize = 32;
/// Values that are kept for the next capture, even if this one needed only a
/// small part of them.
const KEEP: usize = 1 << 21;

/// What the lane was doing before the capture.
pub(super) struct Before<'a> {
    pub contexts: &'a HashMap<u64, Registers>,
    pub active: u64,
    pub window: u64,
    pub cells: usize,
}

/// What a walk has seen of the contexts.
pub(super) struct Contents {
    /// Registers of every context where it first runs.
    pub states: Vec<(u64, Registers)>,
    /// Registers of every context that ran, at the end of the capture.
    pub contexts: HashMap<u64, Registers>,
    pub active: u64,
    pub window: u64,
}

/// The rows of one group: register cells before the instruction, the values of
/// the form, and what the chunk knew about the memory that it reads.
#[derive(Clone, Copy, Debug)]
pub(super) struct Block {
    start: usize,
    rows: usize,
    width: usize,
    /// Position of the numbers of the cells before the instruction.
    list: usize,
    inputs: usize,
    /// Number of values.
    count: usize,
    /// Number of register cells of the architecture.
    cells: usize,
}

/// What a walk does with the instructions of a group.
#[derive(Clone, Copy, Debug, Default)]
struct Order {
    /// Where the next row begins.
    next: usize,
    /// Position of the cells to copy before and after the instruction.
    list: u32,
    /// Values of a row. Groups without rows have none.
    width: u16,
    inputs: u16,
    changed: u16,
    accesses: u8,
    /// Words that the accesses transfer.
    words: u8,
    /// Some access is a read.
    reads: bool,
    shape: Shape,
}

/// Positions in the vectors of a capture.
#[derive(Clone, Copy, Default)]
struct Position {
    address: usize,
    word: usize,
    cell: usize,
}

#[derive(Default)]
pub(super) struct Rows {
    values: Vec<u64>,
    /// Values in use; the others are left from earlier captures.
    used: usize,
    /// Numbers of the cells that the blocks have.
    lists: Vec<u16>,
    /// One for each group.
    orders: Vec<Order>,
}

impl Block {
    /// The place in a row of an operand of a rule.
    pub fn place(&self, rows: &Rows, operand: u16) -> usize {
        let index = usize::from(operand);
        if index >= self.cells {
            return self.inputs + index - self.cells;
        }
        let mut inputs = self.inputs(rows).iter();
        let place = inputs.position(|cell| *cell == operand);
        place.expect("the rows have every operand")
    }

    /// The place of a value of the form.
    pub fn target(&self, value: usize) -> usize {
        self.inputs + value
    }

    /// The place of what the chunk knew about a word, and the position of its
    /// two bits.
    pub fn found(&self, word: u8) -> (usize, u32) {
        let word = usize::from(word);
        let place = self.inputs + self.count + word / FOUND_WORDS;
        (place, 2 * (word % FOUND_WORDS) as u32)
    }

    /// Number of executions.
    pub fn len(&self) -> usize {
        self.rows
    }

    pub fn width(&self) -> usize {
        self.width
    }

    /// The cells at the start of each row.
    pub fn inputs<'a>(&self, rows: &'a Rows) -> &'a [u16] {
        &rows.lists[self.list..self.list + self.inputs]
    }

    pub fn values<'a>(&self, rows: &'a Rows) -> &'a [u64] {
        &rows.values[self.start..self.start + self.rows * self.width]
    }
}

impl Rows {
    /// Forgets all rows.
    pub fn clear(&mut self) {
        if self.values.len() > KEEP.max(4 * self.used) {
            self.values = Vec::new();
        }
        self.used = 0;
        self.lists.clear();
    }

    /// Prepares a walk that skips every instruction unless it is requested.
    pub fn start(&mut self, shapes: impl Iterator<Item = Shape>) {
        self.orders.clear();
        self.orders.extend(shapes.map(|shape| {
            let empty = Order {
                shape,
                ..Order::default()
            };
            shape.accesses().fold(empty, |order, access| Order {
                accesses: order.accesses + 1,
                words: order.words + access.lanes() as u8,
                reads: order.reads || !access.write,
                ..order
            })
        }));
    }

    /// Requests rows of a group with `count` executions from the next walk.
    /// They get the cells `inputs` before the instruction and the cells
    /// `changed` after it. The architecture has `cells` cells.
    pub fn request(
        &mut self,
        cells: usize,
        group: u32,
        count: u32,
        (inputs, changed): (&[u16], &[u16]),
    ) -> Block {
        let order = &mut self.orders[group as usize];
        let list = self.lists.len();
        self.lists.extend_from_slice(inputs);
        self.lists.extend_from_slice(changed);
        let words = usize::from(order.words);
        let values = usize::from(order.accesses) + words + changed.len();
        let found = match order.reads {
            true => words.div_ceil(FOUND_WORDS),
            false => 0,
        };
        let block = Block {
            start: self.used,
            rows: count as usize,
            // Even rows without values take a place, so that they are counted.
            width: (inputs.len() + values + found).max(1),
            list,
            inputs: inputs.len(),
            count: values,
            cells,
        };
        *order = Order {
            next: block.start,
            list: list as u32,
            width: block.width as u16,
            inputs: inputs.len() as u16,
            changed: changed.len() as u16,
            ..*order
        };
        self.used += block.rows * block.width;
        block
    }

    /// Walks over the capture and fills the requested rows. `path` has the group
    /// of every instruction, `found` a [`crate::shadow::Found`] for every word
    /// of memory, and `changes` the instructions that change a cell which has to
    /// be known.
    pub fn walk(
        &mut self,
        capture: &Capture,
        path: &[u32],
        found: &[u8],
        changes: &[(u32, u16)],
        before: &Before<'_>,
    ) -> Result<Contents> {
        if self.values.len() < self.used {
            self.values.resize(self.used, 0);
        }
        let fresh = |context: u64| {
            let known = before.contexts.get(&context).cloned();
            known.unwrap_or_else(|| Registers::new(before.cells))
        };
        let registers = fresh(before.active);
        let mut states = vec![(before.active, registers.clone())];
        let mut contexts = Contexts::new(before.active, registers);
        let mut window = before.window;
        let mut events = capture.events.iter().peekable();
        let mut changes = changes.iter().peekable();
        let mut at = Position::default();
        let mut index = 0;
        loop {
            while let Some((_, event)) = events.next_if(|event| event.0 as usize == index) {
                match event {
                    Event::Switch { context } => contexts.switch(*context, || {
                        let registers = fresh(*context);
                        states.push((*context, registers.clone()));
                        Ok(registers)
                    })?,
                    Event::Registers(changes) => {
                        for (cell, value) in changes {
                            if usize::from(*cell) >= before.cells {
                                return Err(FormatError::Invalid("register cell"));
                            }
                            contexts.registers.set(*cell, *value);
                        }
                    }
                    Event::Window { number } => window = *number,
                    _ => {}
                }
            }
            if index == capture.len() {
                break;
            }
            while let Some((_, cell)) = changes.next_if(|change| change.0 as usize == index) {
                if !contexts.registers.is_known(*cell) {
                    return Err(FormatError::Invalid("change of a register without a state"));
                }
            }
            let event = events.peek().map_or(NONE, |event| event.0);
            let change = changes.peek().map_or(NONE, |change| change.0);
            let stop = (event.min(change) as usize).clamp(index + 1, capture.len());
            let registers = &mut contexts.registers.cells;
            self.copy(capture, path, found, index..stop, &mut at, registers);
            index = stop;
        }
        let active = contexts.active;
        Ok(Contents {
            states,
            contexts: contexts.into_all(),
            active,
            window,
        })
    }

    /// Copies the rows of a part without events.
    #[inline(never)]
    fn copy(
        &mut self,
        capture: &Capture,
        path: &[u32],
        found: &[u8],
        part: Range<usize>,
        at: &mut Position,
        registers: &mut [u64],
    ) {
        let numbers = path[part.clone()].iter();
        for (number, changes) in numbers.zip(&capture.changes[part]) {
            let order = &mut self.orders[*number as usize];
            let changed = at.cell..at.cell + usize::from(*changes);
            at.cell = changed.end;
            let changes = capture.cells[changed.clone()]
                .iter()
                .zip(&capture.values[changed]);
            let words = usize::from(order.words);
            if order.width == 0 {
                for (cell, value) in changes {
                    registers[usize::from(*cell)] = *value;
                }
            } else {
                let row = &mut self.values[order.next..order.next + usize::from(order.width)];
                order.next += row.len();
                let mut next = usize::from(order.inputs);
                let list = &self.lists[order.list as usize..];
                let (before, after) = list.split_at(next);
                for (value, cell) in row.iter_mut().zip(before) {
                    *value = registers[usize::from(*cell)];
                }
                match (order.accesses, words) {
                    (0, _) => {}
                    (1, 1) => {
                        row[next] = capture.addresses[at.address];
                        row[next + 1] = capture.data[at.word];
                        next += 2;
                    }
                    _ => {
                        let addresses = &capture.addresses[at.address..];
                        let words = &capture.data[at.word..];
                        next += copy_accesses(order.shape, addresses, words, &mut row[next..]);
                    }
                }
                for (cell, value) in changes {
                    registers[usize::from(*cell)] = *value;
                }
                let (after, row) = (&after[..order.changed.into()], &mut row[next..]);
                for (value, cell) in row.iter_mut().zip(after) {
                    *value = registers[usize::from(*cell)];
                }
                if order.reads {
                    let found = &found[at.word..at.word + words];
                    let row = &mut row[after.len()..];
                    if let [found] = found {
                        row[0] = u64::from(*found);
                    } else {
                        for (row, found) in row.iter_mut().zip(found.chunks(FOUND_WORDS)) {
                            let found = found.iter().rev();
                            *row = found.fold(0, |bits, found| bits << 2 | u64::from(*found));
                        }
                    }
                }
            }
            at.address += usize::from(order.accesses);
            at.word += words;
        }
    }
}

/// Copies the address of each access and its words behind it. Returns how many
/// values that are.
#[inline(never)]
fn copy_accesses(shape: Shape, addresses: &[u64], words: &[u64], row: &mut [u64]) -> usize {
    let (mut word, mut next) = (0, 0);
    for (access, address) in shape.accesses().zip(addresses) {
        row[next] = *address;
        next += 1;
        for _ in 0..access.lanes() {
            row[next] = words[word];
            (word, next) = (word + 1, next + 1);
        }
    }
    next
}
