//! First walk over a capture: which forms does it need?

use super::capture::{Capture, Shape};
use super::event::Event;
use super::state::{Contexts, Registers};
use crate::form::AccessShape;
use crate::learn::Samples;
use crate::wire::{FormatError, Result};
use std::collections::HashMap;

/// Executions of one static instruction with one access shape.
pub(super) struct Group {
    pub site: u32,
    pub shape: Shape,
    /// The form that the group used before.
    pub form: Option<u32>,
    pub accesses: Vec<AccessShape>,
    /// Number of values that belong to accesses.
    pub data: usize,
    /// Cells of the form, followed by cells that the form lacks.
    pub cells: Vec<u16>,
    pub count: u32,
    /// Whether some value has no rule yet.
    learning: bool,
    sampled: u32,
    raw: Vec<RawSample>,
    pub samples: Samples,
}

/// Position of a sample in the arena: the cells before the instruction, the
/// values of its accesses, then its changes.
struct RawSample {
    start: usize,
    changes: usize,
}

/// Positions in the vectors of a capture.
#[derive(Clone, Copy, Default)]
pub(super) struct Position {
    pub address: usize,
    pub data: usize,
    pub cell: usize,
    pub event: usize,
}

pub(super) struct Survey {
    pub groups: Vec<Group>,
    /// Group of every instruction.
    pub path: Vec<u32>,
    /// Registers of every context where it first runs.
    pub states: Vec<(u32, Registers)>,
    /// Registers of every context that ran, at the end of the capture.
    pub contexts: HashMap<u32, Registers>,
    pub active: u32,
    pub window: u64,
}

/// What the lane was doing before the capture.
pub(super) struct Before<'a> {
    pub contexts: &'a HashMap<u32, Registers>,
    pub active: u32,
    pub window: u64,
    pub cells: usize,
    /// Number of static instructions that have been announced.
    pub sites: usize,
}

impl Group {
    pub fn new(site: u32, shape: Shape, form: Option<u32>, cells: Vec<u16>) -> Self {
        let accesses: Vec<AccessShape> = shape.accesses().collect();
        Self {
            site,
            shape,
            form,
            data: accesses.iter().map(|access| 1 + access.lanes()).sum(),
            accesses,
            cells,
            count: 0,
            learning: form.is_none(),
            sampled: 0,
            raw: Vec::new(),
            samples: Samples::default(),
        }
    }

    /// Arranges the samples in the order of `self.cells`, which is final now.
    pub fn arrange(&mut self, arena: &[u64], cells: usize) {
        for raw in self.raw.drain(..) {
            let (before, rest) = arena[raw.start..].split_at(cells);
            let (data, rest) = rest.split_at(self.data);
            let changes = &rest[..2 * raw.changes];
            let after = self.cells.iter().map(|cell| {
                let mut changes = changes.chunks_exact(2);
                let change = changes.rfind(|change| change[0] == u64::from(*cell));
                change.map_or(before[usize::from(*cell)], |change| change[1])
            });
            self.samples
                .extend(before, data.iter().copied().chain(after));
        }
    }
}

/// Groups the instructions, checks the capture and takes samples of the
/// values that have no rule. `form` finds the form of a new group.
pub(super) fn survey(
    capture: &Capture,
    before: &Before<'_>,
    arena: &mut Vec<u64>,
    form: impl Fn(u32, Shape) -> Option<(u32, Vec<u16>)>,
) -> Result<Survey> {
    const NONE: u32 = u32::MAX;
    let cells = before.cells;
    let fresh = |context: u32| {
        let known = before.contexts.get(&context).cloned();
        known.unwrap_or_else(|| Registers::new(cells))
    };
    let registers = fresh(before.active);
    let mut states = vec![(before.active, registers.clone())];
    let mut contexts = Contexts::new(before.active, registers);
    let mut window = before.window;
    let mut groups: Vec<Group> = Vec::new();
    let mut path = Vec::with_capacity(capture.len());
    let mut recent = vec![(Shape::default(), NONE); before.sites];
    let mut others: HashMap<(u32, Shape), u32> = HashMap::new();
    let mut at = Position::default();
    arena.clear();
    for index in 0..=capture.len() {
        while let Some((position, event)) = capture.events.get(at.event)
            && *position as usize == index
        {
            at.event += 1;
            match event {
                Event::Switch { context } => contexts.switch(*context, || {
                    let registers = fresh(*context);
                    states.push((*context, registers.clone()));
                    Ok(registers)
                })?,
                Event::Registers(changes) => {
                    for (cell, value) in changes {
                        if usize::from(*cell) >= cells {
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
        let (site, shape) = (capture.sites[index], capture.shapes[index]);
        let slot = recent
            .get_mut(site as usize)
            .ok_or(FormatError::Invalid("instruction that was not announced"))?;
        if slot.0 != shape || slot.1 == NONE {
            let number = *others.entry((site, shape)).or_insert_with(|| {
                let known = form(site, shape);
                let (form, cells) =
                    known.map_or((None, Vec::new()), |known| (Some(known.0), known.1));
                groups.push(Group::new(site, shape, form, cells));
                groups.len() as u32 - 1
            });
            *slot = (shape, number);
        }
        let number = slot.1;
        path.push(number);
        let group = &mut groups[number as usize];
        group.count += 1;
        let changed = at.cell..at.cell + usize::from(capture.changes[index]);
        at.cell = changed.end;
        let changes = capture.cells[changed.clone()]
            .iter()
            .zip(&capture.values[changed.clone()]);
        for (cell, _) in changes.clone() {
            if group.cells.contains(cell) {
                continue;
            }
            if usize::from(*cell) >= cells || !contexts.registers.is_known(*cell) {
                return Err(FormatError::Invalid("change of a register without a state"));
            }
            group.cells.push(*cell);
            group.learning = true;
        }
        let words = group.data - group.accesses.len();
        if group.learning {
            group.sampled += 1;
            if group.sampled.is_power_of_two() {
                group.raw.push(RawSample {
                    start: arena.len(),
                    changes: changed.len(),
                });
                arena.extend_from_slice(&contexts.registers.cells);
                let mut word = at.data;
                for (index, access) in group.accesses.iter().enumerate() {
                    arena.push(capture.addresses[at.address + index]);
                    arena.extend_from_slice(&capture.data[word..word + access.lanes()]);
                    word += access.lanes();
                }
                for (cell, value) in changes.clone() {
                    arena.extend([u64::from(*cell), *value]);
                }
            }
        }
        at.address += group.accesses.len();
        at.data += words;
        for (cell, value) in changes {
            contexts.registers.cells[usize::from(*cell)] = *value;
        }
    }
    let active = contexts.active;
    Ok(Survey {
        groups,
        path,
        states,
        contexts: contexts.into_all(),
        active,
        window,
    })
}
