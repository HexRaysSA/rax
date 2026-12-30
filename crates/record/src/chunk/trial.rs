//! Second walk over a capture: which values do the rules reproduce?

use super::capture::Capture;
use super::encode::PageUse;
use super::event::Event;
use super::survey::{Group, Position, Survey};
use crate::form::{AccessShape, Slot};
use crate::learn::Template;
use crate::rule::{FlagLayout, Op, Rule, evaluate};
use crate::shadow::{READ, Shadow, WRITTEN};
use crate::spans::{Bits, from_bits, mark};
use std::collections::HashMap;

/// Pages that one change of unknown extent may add to an index.
const MAX_UNKNOWN_PAGES: u64 = 256;

/// A rule under test.
#[derive(Debug)]
pub(super) struct Candidate {
    pub rule: Rule,
    pub template: Option<Template>,
    /// Executions in which the rule computes another value.
    pub positions: Vec<u32>,
    /// The values that have to be stored when this rule is used.
    pub values: Vec<u64>,
}

impl Candidate {
    pub fn new(rule: Rule, template: Option<Template>) -> Self {
        Self {
            rule,
            template,
            positions: Vec::new(),
            values: Vec::new(),
        }
    }

    /// Estimate of the space that the misses take.
    pub fn cost(&self) -> usize {
        self.values.len() * 4 + self.positions.len()
    }
}

/// One value of a group and the rules that may compute it.
pub(super) struct Work {
    pub slot: Slot,
    pub candidates: Vec<Candidate>,
    /// First candidate that has not been tested.
    untested: usize,
    /// Executions that no candidate explained.
    pub unexplained: u32,
    pub attempts: u8,
}

/// What the walk needs of a value whose first rule works.
#[derive(Clone, Copy)]
struct Hot {
    rule: Rule,
    mask: u64,
    cell: u16,
    part: Part,
    lane: u8,
    size: u8,
    /// There is exactly one rule to test.
    single: bool,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Part {
    Address,
    Read,
    Write,
    Cell,
}

/// The values of all groups and their candidates.
#[derive(Default)]
pub(super) struct Works {
    pub all: Vec<Work>,
    hot: Vec<Hot>,
    /// The values of group `n` are `all[bounds[n]..bounds[n + 1]]`.
    bounds: Vec<u32>,
    /// Executions of each group that were not explained.
    pub missed: Vec<u32>,
}

impl Works {
    /// Adds the values of the next group. Every value needs a candidate.
    pub fn add(
        &mut self,
        accesses: &[AccessShape],
        values: impl Iterator<Item = (Slot, Vec<Candidate>, u8)>,
    ) {
        if self.bounds.is_empty() {
            self.bounds.push(0);
        }
        for (slot, candidates, attempts) in values {
            let mut hot = Hot {
                rule: candidates[0].rule,
                mask: u64::MAX,
                cell: 0,
                part: Part::Address,
                lane: 0,
                size: 8,
                single: candidates.len() == 1,
            };
            match slot {
                Slot::Address { .. } => {}
                Slot::Data { access, lane } => {
                    let shape = accesses[usize::from(access)];
                    hot.part = if shape.write { Part::Write } else { Part::Read };
                    hot.lane = lane;
                    hot.size = shape.lane_size(usize::from(lane));
                    hot.mask = u64::MAX >> (64 - 8 * u32::from(hot.size));
                }
                Slot::Cell(cell) => {
                    hot.part = Part::Cell;
                    hot.cell = cell;
                }
            }
            self.hot.push(hot);
            self.all.push(Work {
                slot,
                candidates,
                untested: 0,
                unexplained: 0,
                attempts,
            });
        }
        self.bounds.push(self.all.len() as u32);
        self.missed.push(0);
    }

    pub fn range(&self, group: usize) -> std::ops::Range<usize> {
        self.bounds[group] as usize..self.bounds[group + 1] as usize
    }

    pub fn of(&self, group: usize) -> &[Work] {
        &self.all[self.range(group)]
    }
}

/// Runs candidates over a capture.
pub(super) struct Trial {
    layout: FlagLayout,
    flags: Option<usize>,
    cells: usize,
    /// Pages that the capture used, with [`READ`] and [`WRITTEN`] and the used
    /// bytes. A page can occur several times.
    pages: Vec<(u64, u8, Bits)>,
    /// Memory that was not observed may have changed.
    pub barrier: bool,
    /// Transfers that returned what the chunk already knew.
    pub known: Vec<bool>,
}

impl Trial {
    pub fn new(layout: FlagLayout, flags: Option<u16>, cells: usize, events: usize) -> Self {
        Self {
            layout,
            flags: flags.map(usize::from),
            cells,
            pages: Vec::new(),
            barrier: false,
            known: vec![false; events],
        }
    }

    /// Tests every untested candidate. The first run also needs the `shadow`;
    /// later runs have no candidates that read memory.
    pub fn run(
        &mut self,
        capture: &Capture,
        survey: &mut Survey,
        works: &mut Works,
        mut shadow: Option<&mut Shadow>,
    ) {
        let cells = self.cells;
        let widest = (0..survey.groups.len())
            .map(|group| works.range(group).len())
            .max();
        let mut operands = vec![0u64; cells + widest.unwrap_or(0)];
        let mut contexts: HashMap<u64, Vec<u64>> = HashMap::new();
        for (context, registers) in &survey.states {
            contexts.insert(*context, registers.cells.clone());
        }
        let mut active = survey.states[0].0;
        operands[..cells].copy_from_slice(&contexts[&active]);
        let groups = &mut survey.groups;
        let idle: Vec<bool> = (0..groups.len())
            .map(|group| {
                let tested = |work: &Work| work.untested == work.candidates.len();
                shadow.is_none() && works.of(group).iter().all(tested)
            })
            .collect();
        let mut seen = vec![0u32; groups.len()];
        if let Some(shadow) = shadow.as_deref_mut() {
            shadow.clear();
        }
        let mut at = Position::default();
        for index in 0..=capture.len() {
            while let Some((position, event)) = capture.events.get(at.event)
                && *position as usize == index
            {
                match event {
                    Event::Switch { context } => {
                        contexts.insert(active, operands[..cells].to_vec());
                        active = *context;
                        operands[..cells].copy_from_slice(&contexts[&active]);
                    }
                    Event::Registers(changes) => {
                        for (cell, value) in changes {
                            operands[usize::from(*cell)] = *value;
                        }
                    }
                    _ => {
                        if let Some(shadow) = shadow.as_deref_mut() {
                            self.known[at.event] = self.memory_event(event, shadow);
                        }
                    }
                }
                at.event += 1;
            }
            if index == capture.len() {
                break;
            }
            let number = survey.path[index] as usize;
            let group = &mut groups[number];
            let changed = at.cell..at.cell + usize::from(capture.changes[index]);
            at.cell = changed.end;
            let changes = capture.cells[changed.clone()]
                .iter()
                .zip(&capture.values[changed]);
            if idle[number] {
                at.address += group.accesses.len();
                at.data += group.data - group.accesses.len();
            } else {
                // The values of the form, as they were observed.
                let mut next = cells;
                for access in &group.accesses {
                    operands[next] = capture.addresses[at.address];
                    let words = &capture.data[at.data..at.data + access.lanes()];
                    operands[next + 1..next + 1 + words.len()].copy_from_slice(words);
                    at.address += 1;
                    at.data += words.len();
                    next += 1 + words.len();
                }
                for (offset, cell) in group.cells.iter().enumerate() {
                    operands[next + offset] = operands[usize::from(*cell)];
                }
                for (cell, value) in changes.clone() {
                    let offset = group.cells.iter().position(|known| known == cell);
                    operands[next + offset.expect("the survey saw this cell")] = *value;
                }
                let execution = seen[number];
                seen[number] += 1;
                let range = works.range(number);
                if self.test(
                    works,
                    range.clone(),
                    &operands,
                    execution,
                    shadow.as_deref_mut(),
                ) {
                    self.sample(
                        group,
                        &mut works.missed[number],
                        &operands[..cells + range.len()],
                    );
                }
            }
            for (cell, value) in changes {
                operands[usize::from(*cell)] = *value;
            }
        }
        for work in &mut works.all {
            work.untested = work.candidates.len();
        }
        if let Some(shadow) = shadow {
            self.pages.extend(shadow.pages());
        }
    }

    /// The pages that the capture used, in ascending order.
    pub fn take_pages(&mut self) -> Vec<PageUse> {
        let mut pages = std::mem::take(&mut self.pages);
        pages.sort_unstable_by_key(|page| page.0);
        pages.dedup_by(|page, kept| {
            let same = page.0 == kept.0;
            if same {
                kept.1 |= page.1;
                for (kept, bits) in kept.2.iter_mut().zip(page.2) {
                    *kept |= bits;
                }
            }
            same
        });
        let pages = pages.iter().map(|(number, uses, bits)| PageUse {
            number: *number,
            uses: *uses,
            spans: from_bits(bits),
        });
        pages.collect()
    }

    /// Keeps some of the executions that no rule explained.
    #[cold]
    fn sample(&self, group: &mut Group, missed: &mut u32, operands: &[u64]) {
        *missed += 1;
        if missed.is_power_of_two() {
            let (before, values) = operands.split_at(self.cells);
            group.samples.extend(before, values.iter().copied());
        }
    }

    /// Tests one execution. Returns whether some value was not explained.
    #[inline]
    fn test(
        &self,
        works: &mut Works,
        range: std::ops::Range<usize>,
        operands: &[u64],
        execution: u32,
        mut shadow: Option<&mut Shadow>,
    ) -> bool {
        let flags = self.flags.map_or(0, |cell| operands[cell]);
        let mut missed = false;
        let mut address = 0;
        let hots = &works.hot[range.clone()];
        for (index, hot) in hots.iter().enumerate() {
            let at = self.cells + index;
            let target = operands[at];
            let place = u64::wrapping_add(address, 8 * u64::from(hot.lane));
            let old = match hot.part {
                Part::Cell => operands[usize::from(hot.cell)],
                _ => 0,
            };
            let first = shadow.is_some() && hot.single;
            let works = &mut works.all[range.start + index];
            if first && !matches!(hot.rule.op, Op::Stored | Op::Memory) {
                let value = evaluate(&hot.rule, &operands[..at], old, flags, self.layout);
                let value = value & hot.mask;
                if value != target {
                    let candidate = &mut works.candidates[0];
                    candidate.positions.push(execution);
                    candidate.values.push(target);
                    works.unexplained += 1;
                    missed = true;
                }
            } else {
                let mut explained = works.untested == works.candidates.len();
                for candidate in &mut works.candidates[works.untested..] {
                    let value = match candidate.rule.op {
                        Op::Stored => None,
                        Op::Memory => {
                            let shadow = shadow.as_deref_mut();
                            shadow.and_then(|shadow| shadow.load(place, hot.size))
                        }
                        _ => {
                            let operands = &operands[..at];
                            let value =
                                evaluate(&candidate.rule, operands, old, flags, self.layout);
                            Some(value & hot.mask)
                        }
                    };
                    match value {
                        Some(value) if value == target => explained = true,
                        Some(_) => {
                            candidate.positions.push(execution);
                            candidate.values.push(target);
                        }
                        // The reader notices this without a position.
                        None => {
                            candidate.values.push(target);
                            explained = true;
                        }
                    }
                }
                if !explained {
                    works.unexplained += 1;
                    missed = true;
                }
            }
            match (hot.part, shadow.as_deref_mut()) {
                (Part::Address, _) => address = target,
                (Part::Read, Some(shadow)) => shadow.store(place, hot.size, target, READ),
                (Part::Write, Some(shadow)) => shadow.store(place, hot.size, target, WRITTEN),
                _ => {}
            }
        }
        missed
    }

    /// Lists the pages of a range that the shadow does not hold.
    fn use_pages(&mut self, address: u64, length: u64, uses: u8) {
        let end = address.saturating_add(length.saturating_sub(1));
        let (first, last) = (address >> 12, end >> 12);
        if last - first < MAX_UNKNOWN_PAGES {
            self.pages.extend((first..=last).map(|page| {
                let inside = |place: u64| (place.clamp(page << 12, page << 12 | 0xfff) & 0xfff);
                let mut bits = [0; 64];
                mark(
                    &mut bits,
                    inside(address) as usize,
                    inside(end) as usize + 1,
                );
                (page, uses, bits)
            }));
        } else {
            self.barrier = true;
        }
    }

    /// Applies an event to the shadow. Returns whether it is a read of known
    /// contents.
    fn memory_event(&mut self, event: &Event, shadow: &mut Shadow) -> bool {
        match event {
            Event::Memory { address, bytes } => shadow.write(*address, bytes, WRITTEN),
            Event::Transfer {
                write,
                address,
                bytes,
            } => {
                let known = !write
                    && bytes.iter().enumerate().all(|(index, byte)| {
                        shadow.byte(address.wrapping_add(index as u64)) == Some(*byte)
                    });
                shadow.write(*address, bytes, if *write { WRITTEN } else { READ });
                return known;
            }
            Event::MemoryUnknown { address, length }
            | Event::UnknownTransfer {
                write: true,
                address,
                length,
            } => {
                shadow.forget(*address, *length);
                self.use_pages(*address, *length, WRITTEN);
            }
            Event::UnknownTransfer {
                address, length, ..
            } => self.use_pages(*address, *length, READ),
            Event::Window { .. } | Event::Gap { .. } => {
                self.pages.extend(shadow.pages());
                shadow.clear();
                self.barrier = true;
            }
            _ => {}
        }
        false
    }
}
