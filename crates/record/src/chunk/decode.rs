//! Reads chunks: the path alone, one column, or every register and access.

use super::encode::{PageUse, Summary};
use super::event::{Event, read_context};
use super::state::{Contexts, Registers};
use super::{LONG_CHOICE, MAX_INSTRUCTIONS, stream, value_class};
use crate::arch::Architecture;
use crate::column;
use crate::form::{Form, Slot};
use crate::page::{Page, PageKind};
use crate::rule::{Extend, FlagLayout, IMMEDIATE, Op, Rule, Width, evaluate};
use crate::shadow::{READ, Shadow, WRITTEN};
use crate::spans::Bits;
use crate::wire::{Cursor, FormatError, Result};
use std::collections::{HashMap, HashSet};

/// A chunk without its values, which are unpacked on request.
#[derive(Clone, Debug)]
pub struct Chunk<'a> {
    page: Page<'a>,
    pub instructions: u32,
    /// Orders chunks of different lanes.
    pub epoch: u64,
    /// Recording window at the start.
    pub window: u64,
    /// Memory that the chunk did not observe may have changed.
    pub barrier: bool,
    /// Forms that occur, in ascending order. Everything else in the chunk
    /// refers to positions in this list.
    pub forms: Vec<u32>,
    first: u32,
    /// Followers of form `n` are `followers[bounds[n]..bounds[n + 1]]`.
    followers: Vec<u32>,
    bounds: Vec<u32>,
    choices: Vec<u8>,
    pub events: Vec<(u32, Event)>,
    states: Vec<(u64, Registers)>,
}

impl<'a> Chunk<'a> {
    pub fn parse(page: Page<'a>, architecture: &Architecture) -> Result<Self> {
        if page.header.kind != PageKind::Chunk as u8 {
            return Err(FormatError::Invalid("page is not a chunk"));
        }
        let cells = architecture.cells;
        let meta = page.stream(stream::META)?;
        let mut meta = Cursor::new(&meta);
        let instructions = meta.below(MAX_INSTRUCTIONS, "number of instructions")? as u32;
        let first = meta.varint()?;
        let epoch = meta.varint()?;
        let window = meta.varint()?;
        let states = meta.varint()?;
        let events = meta.varint()?;
        let barrier = meta.below(2, "barrier")? != 0;
        meta.finish()?;

        let ids = page.stream(stream::FORMS)?;
        let mut ids = Cursor::new(&ids);
        let count = ids.count(1)?;
        let mut forms = Vec::with_capacity(count);
        let mut next = 0u32;
        for _ in 0..count {
            let form = u32::try_from(ids.varint()?)
                .ok()
                .and_then(|gap| next.checked_add(gap))
                .filter(|form| *form < u32::MAX)
                .ok_or(FormatError::Invalid("number of a form"))?;
            forms.push(form);
            next = form + 1;
        }
        ids.finish()?;
        if instructions > 0 && first >= count as u64 {
            return Err(FormatError::Invalid("first form of a chunk"));
        }

        let edges = page.stream(stream::EDGES)?;
        let mut edges = Cursor::new(&edges);
        let mut followers = Vec::with_capacity(count);
        let mut bounds = Vec::with_capacity(count + 1);
        bounds.push(0);
        for from in 0..count {
            match edges.count(1)? {
                // The path ends where the last form has no follower.
                0 => followers.push(from as u32 + 1),
                many => {
                    for _ in 0..many {
                        let to = (from as i64).checked_add(edges.signed()?);
                        let to = to.filter(|to| (0..count as i64).contains(to));
                        followers
                            .push(to.ok_or(FormatError::Invalid("follower of a form"))? as u32);
                    }
                }
            }
            bounds.push(followers.len() as u32);
        }
        edges.finish()?;

        let state = page.stream(stream::STATE)?;
        let mut state = Cursor::new(&state);
        let mut registers = Vec::new();
        let mut contexts = HashSet::new();
        for _ in 0..states {
            let context = read_context(&mut state)?;
            if !contexts.insert(context) {
                return Err(FormatError::Invalid("context that is listed twice"));
            }
            registers.push((context, Registers::decode(&mut state, cells)?));
        }
        state.finish()?;
        if registers.is_empty() {
            return Err(FormatError::Invalid("chunk without registers"));
        }
        let choices = page.stream(stream::CHOICES)?.into_owned();
        Ok(Self {
            instructions,
            epoch,
            window,
            barrier,
            first: first as u32,
            forms,
            followers,
            bounds,
            choices,
            events: decode_events(&page, events, instructions, cells)?,
            states: registers,
            page,
        })
    }

    /// First instruction of the chunk in its lane.
    pub fn base(&self) -> u64 {
        self.page.header.base
    }

    /// Context that runs at the start.
    pub fn context(&self) -> u64 {
        self.states[0].0
    }

    /// The position in [`Self::forms`] of every instruction.
    pub fn path(&self) -> Result<Vec<u32>> {
        let mut path = Vec::with_capacity(self.instructions as usize);
        if self.instructions == 0 {
            return match self.choices.is_empty() {
                true => Ok(path),
                false => Err(FormatError::Invalid("choices after the end of a chunk")),
            };
        }
        // One word for each form: a single follower, or where to choose.
        const CHOOSE: u32 = 1 << 31;
        let single = |from: usize| match self.bounds[from + 1] - self.bounds[from] {
            1 => self.followers[self.bounds[from] as usize],
            _ => CHOOSE,
        };
        let next: Vec<u32> = (0..self.forms.len()).map(single).collect();
        let mut at = 0;
        let mut form = self.first;
        path.push(form);
        for _ in 1..self.instructions {
            let from = form as usize;
            let direct = *next
                .get(from)
                .ok_or(FormatError::Invalid("path beyond the last form"))?;
            form = if direct != CHOOSE {
                direct
            } else {
                let choice = *self.choices.get(at).ok_or(FormatError::Truncated)?;
                at += 1;
                let mut choice = usize::from(choice);
                if choice == usize::from(LONG_CHOICE) {
                    let mut rest = Cursor::new(&self.choices[at..]);
                    choice += rest.below(1 << 31, "choice")?;
                    at = self.choices.len() - rest.remaining();
                }
                let followers =
                    &self.followers[self.bounds[from] as usize..self.bounds[from + 1] as usize];
                *followers
                    .get(choice)
                    .ok_or(FormatError::Invalid("choice without a follower"))?
            };
            path.push(form);
        }
        if at != self.choices.len() || form as usize >= self.forms.len() {
            return Err(FormatError::Invalid("choices after the end of a chunk"));
        }
        Ok(path)
    }

    /// Contexts that ran and their registers where they first ran.
    pub fn states(&self) -> &[(u64, Registers)] {
        &self.states
    }

    /// Memory pages that the chunk used, in ascending order, with
    /// [`READ`] and [`WRITTEN`].
    pub fn pages(&self) -> Result<Vec<(u64, u8)>> {
        let bytes = self.page.stream(stream::PAGES)?;
        let mut cursor = Cursor::new(&bytes);
        let mut pages = Vec::new();
        let mut next = 0u64;
        while !cursor.is_empty() {
            let entry = cursor.varint()?;
            let page = next.checked_add(entry >> 2).filter(|page| *page < 1 << 52);
            let page = page.ok_or(FormatError::Invalid("number of a memory page"))?;
            pages.push((page, entry as u8 & 3));
            next = page + 1;
        }
        Ok(pages)
    }

    /// What an index holds about the chunk, from the path instead of the
    /// index. All bytes of the pages count as used.
    pub fn summary(&self) -> Result<Summary> {
        let pages = self.pages()?.into_iter().map(|(number, uses)| PageUse {
            number,
            uses,
            spans: Vec::new(),
        });
        let mut counts = vec![0u32; self.forms.len()];
        for form in self.path()? {
            counts[form as usize] += 1;
        }
        let mut contexts: Vec<u64> = self.states.iter().map(|state| state.0).collect();
        contexts.sort_unstable();
        Ok(Summary {
            instructions: self.instructions,
            epoch: self.epoch,
            window: self.window,
            contexts,
            forms: self.forms.iter().copied().zip(counts).collect(),
            pages: pages.collect(),
            barrier: self.barrier,
        })
    }

    /// The instruction that follows event `index`.
    fn event_position(&self, index: usize) -> usize {
        let event = self.events.get(index);
        event.map_or(usize::MAX, |event| event.0 as usize)
    }

    fn local_forms<'f>(&self, forms: &'f [Form]) -> Result<Vec<&'f Form>> {
        let known = self.forms.iter().map(|form| forms.get(*form as usize));
        known
            .collect::<Option<Vec<_>>>()
            .ok_or(FormatError::Invalid("form that is not defined"))
    }

    /// Lists the stored values. [`Column::index`] counts the values of the
    /// forms in [`Self::forms`] one after the other.
    pub fn columns(&self, forms: &[Form]) -> Result<Vec<Column>> {
        let local = self.local_forms(forms)?;
        let rules: Vec<&Rule> = local.iter().flat_map(|form| &form.rules).collect();
        directory(&self.page, |index| Some(rules.get(index)?.op == Op::Stored))
    }

    /// Starts to restore registers and memory accesses. `forms` are all forms
    /// of the lane that precede the chunk.
    pub fn replay(&self, forms: &[Form], architecture: &Architecture) -> Result<Replay<'_>> {
        Replay::new(self, forms, architecture)
    }
}

fn decode_events(
    page: &Page<'_>,
    count: u64,
    instructions: u32,
    cells: usize,
) -> Result<Vec<(u32, Event)>> {
    let positions = page.stream(stream::EVENT_POSITIONS)?;
    let codes = page.stream(stream::EVENT_CODES)?;
    let data = page.stream(stream::EVENT_DATA)?;
    let mut positions = Cursor::new(&positions);
    let mut codes = Cursor::new(&codes);
    let mut data = Cursor::new(&data);
    let mut events = Vec::new();
    let mut position = 0;
    for _ in 0..count {
        position += positions.below(instructions as usize + 1, "position of an event")?;
        if position > instructions as usize {
            return Err(FormatError::Invalid("position of an event"));
        }
        let code = codes.below(1 << 16, "event")? as u16;
        let length = codes.below(crate::page::MAX_STREAM + 1, "length of an event")?;
        events.push((
            position as u32,
            Event::decode(code, data.take(length)?, cells)?,
        ));
    }
    positions.finish()?;
    codes.finish()?;
    data.finish()?;
    Ok(events)
}

/// Stands for "no further execution".
const NEVER: u32 = u32::MAX;

/// Rules that the replay evaluates without looking at all their fields.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Speed {
    /// Always the constant.
    Constant,
    /// `x + constant`
    Offset,
    /// `x + (y << amount) + constant`
    Sum,
    Memory,
    Stored,
    General,
}

impl Speed {
    fn of(rule: &Rule) -> Self {
        let plain = matches!(rule.width, Width::W64 | Width::W32) && rule.extend_x == Extend::None;
        match rule.op {
            Op::Stored => Self::Stored,
            Op::Memory => Self::Memory,
            Op::Const => Self::Constant,
            Op::Add if plain && rule.y == IMMEDIATE => Self::Offset,
            Op::Add if plain && rule.extend_y == Extend::None && rule.shift_y.kind == 0 => {
                Self::Sum
            }
            _ => Self::General,
        }
    }
}

/// How the replay restores one value.
#[derive(Clone, Debug)]
struct Plan {
    speed: Speed,
    rule: Rule,
    /// Bits of the value that exist, or that a 32-bit sum has.
    mask: u64,
    /// Next execution in which the rule fails.
    miss: u32,
    cell: u16,
    lane: u8,
    size: u8,
    part: Part,
}

/// What the chunk stores for one value, as positions in its lists.
#[derive(Clone, Copy, Debug, Default)]
struct Feed {
    /// The failure after the next one.
    miss_at: u32,
    miss_end: u32,
    value_at: u32,
    value_end: u32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Part {
    Address,
    Read,
    Write,
    Cell,
}

#[derive(Clone, Copy, Debug)]
struct FormPlan {
    first: u32,
    end: u32,
    /// Number of values that belong to accesses.
    data: u32,
    /// The cells that change, as a range of the list in the replay.
    cells: (u32, u32),
    executions: u32,
}

/// One restored instruction.
#[derive(Clone, Copy, Debug)]
pub struct Step<'r> {
    /// Position in the chunk.
    pub position: u32,
    /// Position of the form in [`Chunk::forms`].
    pub form: u32,
    /// The values of the form; see [`Form::slots`].
    pub values: &'r [u64],
}

/// Restores a chunk instruction by instruction.
pub struct Replay<'a> {
    chunk: &'a Chunk<'a>,
    path: Vec<u32>,
    position: usize,
    /// The next event and the instruction that follows it.
    event: usize,
    event_position: usize,
    cells: usize,
    flags: Option<usize>,
    layout: FlagLayout,
    contexts: Contexts,
    states: HashMap<u64, usize>,
    /// The cells, followed by the values of the current instruction.
    operands: Vec<u64>,
    plans: Vec<Plan>,
    /// One for each plan.
    feeds: Vec<Feed>,
    forms: Vec<FormPlan>,
    /// The cells that each form changes, one form after the other.
    changes: Vec<u16>,
    misses: Vec<u32>,
    values: Vec<u64>,
    shadow: Shadow,
    window: u64,
}

impl<'a> Replay<'a> {
    fn new(chunk: &'a Chunk<'a>, forms: &[Form], architecture: &Architecture) -> Result<Self> {
        let classes = architecture.classes();
        let mut plans = Vec::new();
        let mut form_plans = Vec::with_capacity(chunk.forms.len());
        let mut slot_classes = Vec::new();
        let mut cells = Vec::new();
        let mut widest = 0;
        for form in chunk.local_forms(forms)? {
            let first = plans.len() as u32;
            let first_cell = cells.len() as u32;
            let mut data = 0;
            for (slot, rule) in form.slots().into_iter().zip(&form.rules) {
                slot_classes.push(value_class(slot, &form.accesses, &classes) as u8);
                let mut plan = Plan {
                    speed: Speed::of(rule),
                    rule: *rule,
                    mask: u64::MAX,
                    miss: NEVER,
                    cell: 0,
                    lane: 0,
                    size: 8,
                    part: Part::Address,
                };
                match slot {
                    Slot::Address { .. } => data += 1,
                    Slot::Data { access, lane } => {
                        data += 1;
                        let shape = form.accesses[usize::from(access)];
                        plan.part = if shape.write { Part::Write } else { Part::Read };
                        plan.lane = lane;
                        plan.size = shape.lane_size(usize::from(lane));
                        plan.mask = u64::MAX >> (64 - 8 * u32::from(plan.size));
                    }
                    Slot::Cell(cell) => {
                        plan.part = Part::Cell;
                        plan.cell = cell;
                        cells.push(cell);
                    }
                }
                let sum = matches!(plan.speed, Speed::Offset | Speed::Sum);
                if sum && rule.width == Width::W32 {
                    plan.mask &= u64::from(u32::MAX);
                }
                plans.push(plan);
            }
            widest = widest.max(plans.len() - first as usize);
            form_plans.push(FormPlan {
                first,
                end: plans.len() as u32,
                data,
                cells: (first_cell, cells.len() as u32),
                executions: 0,
            });
        }
        let mut feeds = vec![Feed::default(); plans.len()];
        let (misses, values) = read_columns(&chunk.page, &mut plans, &mut feeds, &slot_classes)?;
        let (context, registers) = chunk.states[0].clone();
        let mut operands = registers.cells.clone();
        operands.resize(architecture.cells + widest, 0);
        let states = chunk.states.iter().enumerate();
        Ok(Self {
            path: chunk.path()?,
            position: 0,
            event: 0,
            event_position: chunk.event_position(0),
            cells: architecture.cells,
            flags: architecture.flags.map(usize::from),
            layout: architecture.flag_layout(),
            contexts: Contexts::new(context, registers),
            states: states.map(|(index, state)| (state.0, index)).collect(),
            operands,
            plans,
            feeds,
            forms: form_plans,
            changes: cells,
            misses,
            values,
            shadow: Shadow::default(),
            window: chunk.window,
            chunk,
        })
    }

    /// Position of the next instruction.
    pub fn position(&self) -> u32 {
        self.position as u32
    }

    /// Context that runs next.
    pub fn context(&self) -> u64 {
        self.contexts.active
    }

    /// Recording window of the next instruction.
    pub fn window(&self) -> u64 {
        self.window
    }

    /// Applies the events before the next instruction, so that registers and
    /// memory are those that it finds.
    #[inline]
    pub fn prepare(&mut self) -> Result<()> {
        match self.event_position == self.position {
            true => self.apply_events(false),
            false => Ok(()),
        }
    }

    /// Applies the events at the current position. Transfers are effects of
    /// the instruction, so they wait until `transfers` is set.
    #[cold]
    fn apply_events(&mut self, transfers: bool) -> Result<()> {
        let chunk = self.chunk;
        while self.event_position == self.position {
            let event = &chunk.events[self.event].1;
            if event.is_transfer() && !transfers {
                break;
            }
            self.event += 1;
            self.event_position = chunk.event_position(self.event);
            match event {
                Event::Switch { context } => {
                    self.save();
                    let state = self.states.get(context);
                    self.contexts.switch(*context, || match state {
                        Some(state) => Ok(chunk.states[*state].1.clone()),
                        None => Err(FormatError::Invalid("context without registers")),
                    })?;
                    self.operands[..self.cells].copy_from_slice(&self.contexts.registers.cells);
                }
                Event::Registers(changes) => {
                    for (cell, value) in changes {
                        self.contexts.registers.set(*cell, *value);
                        self.operands[usize::from(*cell)] = *value;
                    }
                }
                Event::Memory { address, bytes } => self.shadow.write(*address, bytes, WRITTEN),
                Event::MemoryUnknown { address, length }
                | Event::UnknownTransfer {
                    write: true,
                    address,
                    length,
                } => self.shadow.forget(*address, *length),
                Event::Transfer { address, bytes, .. } => self.shadow.write(*address, bytes, READ),
                Event::Window { number } => {
                    self.window = *number;
                    self.shadow.clear();
                }
                Event::Gap { .. } => self.shadow.clear(),
                Event::KnownTransfer { .. }
                | Event::UnknownTransfer { .. }
                | Event::Outcome(_)
                | Event::Other { .. } => {}
            }
        }
        Ok(())
    }

    fn save(&mut self) {
        let cells = &self.operands[..self.cells];
        self.contexts.registers.cells.copy_from_slice(cells);
    }

    /// Takes the next stored value of the plan at `index`. When its rule has
    /// failed, this also looks up the next failure.
    #[inline]
    fn stored(&mut self, index: usize, failed: bool) -> Result<u64> {
        let feed = &mut self.feeds[index];
        if failed {
            self.plans[index].miss = match feed.miss_at < feed.miss_end {
                true => self.misses[feed.miss_at as usize],
                false => NEVER,
            };
            feed.miss_at += 1;
        }
        if feed.value_at == feed.value_end {
            return Err(FormatError::Invalid("column with too few values"));
        }
        feed.value_at += 1;
        Ok(self.values[feed.value_at as usize - 1])
    }

    /// Restores the next instruction and applies its effects.
    #[inline]
    pub fn step(&mut self) -> Result<Option<Step<'_>>> {
        self.prepare()?;
        let Some(form) = self.path.get(self.position).copied() else {
            return Ok(None);
        };
        if self.event_position == self.position {
            self.apply_events(true)?;
        }
        let plan = &mut self.forms[form as usize];
        let execution = plan.executions;
        plan.executions += 1;
        let (first, end) = (plan.first as usize, plan.end as usize);
        let data = plan.data as usize;
        let changes = plan.cells;
        let flags = self.flags.map_or(0, |cell| self.operands[cell]);
        let mut address = 0;
        for index in first..end {
            let at = self.cells + index - first;
            let plan = &self.plans[index];
            let (part, size) = (plan.part, plan.size);
            let failed = plan.miss == execution;
            let place = u64::wrapping_add(address, 8 * u64::from(plan.lane));
            let rule = &plan.rule;
            let operand = |index: u16| self.operands[usize::from(index)];
            let computed = match plan.speed {
                _ if failed => None,
                Speed::Stored => None,
                Speed::Memory => match self.shadow.load(place, size) {
                    Some(value) => {
                        self.operands[at] = value;
                        continue;
                    }
                    None => None,
                },
                Speed::Constant => Some(rule.constant & plan.mask),
                Speed::Offset => Some(operand(rule.x).wrapping_add(rule.constant) & plan.mask),
                Speed::Sum => {
                    let y = operand(rule.y) << (rule.shift_y.amount & 63);
                    let sum = operand(rule.x).wrapping_add(y);
                    Some(sum.wrapping_add(rule.constant) & plan.mask)
                }
                Speed::General => {
                    let old = match part {
                        Part::Cell => self.operands[usize::from(plan.cell)],
                        _ => 0,
                    };
                    let operands = &self.operands[..at];
                    Some(evaluate(&plan.rule, operands, old, flags, self.layout) & plan.mask)
                }
            };
            let value = match computed {
                Some(value) => value,
                None => self.stored(index, failed)?,
            };
            self.operands[at] = value;
            match part {
                Part::Address => address = value,
                Part::Read => self.shadow.store(place, size, value, READ),
                Part::Write => self.shadow.store(place, size, value, WRITTEN),
                Part::Cell => {}
            }
        }
        let (cells, values) = self.operands.split_at_mut(self.cells);
        let changes = &self.changes[changes.0 as usize..changes.1 as usize];
        for (cell, value) in changes.iter().zip(&values[data..]) {
            cells[usize::from(*cell)] = *value;
            self.contexts.registers.mark_known(*cell);
        }
        self.position += 1;
        Ok(Some(Step {
            position: self.position as u32 - 1,
            form,
            values: &self.operands[self.cells..self.cells + end - first],
        }))
    }

    /// Restores everything before the instruction at `position`.
    pub fn run_to(&mut self, position: u32) -> Result<()> {
        while self.position < position as usize {
            if self.step()?.is_none() {
                return Err(FormatError::Invalid("position after the end of a chunk"));
            }
        }
        self.prepare()
    }

    /// The registers that the next instruction finds; see [`Self::prepare`].
    pub fn registers(&mut self) -> &Registers {
        self.save();
        &self.contexts.registers
    }

    /// The byte at `address` that the next instruction finds, when the chunk
    /// has shown it.
    pub fn memory(&mut self, address: u64) -> Option<u8> {
        self.shadow.byte(address)
    }

    /// The pages whose contents the chunk has shown since its last gap, and
    /// their bytes.
    pub fn used_pages(&self) -> impl Iterator<Item = (u64, Bits)> + '_ {
        self.shadow.pages().map(|(page, _, bits)| (page, bits))
    }

    /// Checks that nothing is left over after the last instruction.
    pub fn finish(mut self) -> Result<()> {
        self.prepare()?;
        if self.position != self.path.len() {
            return Err(FormatError::Invalid("replay stopped early"));
        }
        if self.event != self.chunk.events.len() {
            return Err(FormatError::Invalid("transfer without an instruction"));
        }
        let empty = |feed: &Feed| feed.value_at == feed.value_end;
        let settled = |plan: &Plan| plan.miss == NEVER;
        match self.feeds.iter().all(empty) && self.plans.iter().all(settled) {
            true => Ok(()),
            false => Err(FormatError::Invalid("column with too many values")),
        }
    }
}

/// The values of a form that a chunk stores.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Column {
    /// Position of the value among the values of all forms of the chunk.
    pub index: u32,
    pub codec: u8,
    pub values: u32,
    /// Encoded bytes before the stream is compressed.
    pub length: u32,
    /// Executions that are listed because the rule computes another value.
    pub failures: u32,
}

/// Reads the list of columns. `stored` tells for each value whether its form
/// has no rule for it.
fn directory(page: &Page<'_>, stored: impl Fn(usize) -> Option<bool>) -> Result<Vec<Column>> {
    let bytes = page.stream(stream::COLUMNS)?;
    let mut cursor = Cursor::new(&bytes);
    let mut columns = Vec::new();
    let mut index = 0;
    while !cursor.is_empty() {
        index += cursor.below(1 << 31, "column")?;
        let stored = stored(index).ok_or(FormatError::Invalid("column without a value"))?;
        let codec = cursor.u8()?;
        let values = cursor.below(MAX_INSTRUCTIONS, "length of a column")?;
        let length = cursor.below(crate::page::MAX_STREAM + 1, "size of a column")?;
        let failures = match stored {
            true => 0,
            false => cursor.below(values + 1, "number of failures")?,
        };
        columns.push(Column {
            index: index as u32,
            codec,
            values: values as u32,
            length: length as u32,
            failures: failures as u32,
        });
        index += 1;
    }
    Ok(columns)
}

/// Unpacks every column and connects it to the plan of its value.
fn read_columns(
    page: &Page<'_>,
    plans: &mut [Plan],
    feeds: &mut [Feed],
    classes: &[u8],
) -> Result<(Vec<u32>, Vec<u64>)> {
    let stored = |index: usize| Some(plans.get(index)?.rule.op == Op::Stored);
    let columns = directory(page, stored)?;
    let positions = page.stream(stream::POSITIONS)?;
    let mut positions = Cursor::new(&positions);
    let streams = (0..super::VALUE_CLASSES as u16)
        .map(|class| page.stream(stream::VALUES + class))
        .collect::<Result<Vec<_>>>()?;
    let mut streams: Vec<Cursor<'_>> = streams.iter().map(|bytes| Cursor::new(bytes)).collect();
    let mut misses = Vec::new();
    let mut values = Vec::new();
    for column in columns {
        let index = column.index as usize;
        let feed = &mut feeds[index];
        feed.value_at = values.len() as u32;
        let bytes = streams[usize::from(classes[index])].take(column.length as usize)?;
        column::decode(column.codec, bytes, column.values as usize, &mut values)?;
        feed.value_end = values.len() as u32;
        feed.miss_at = misses.len() as u32;
        let mut expected = 0u32;
        for _ in 0..column.failures {
            let position = u32::try_from(positions.varint()?)
                .ok()
                .and_then(|gap| expected.checked_add(gap))
                .filter(|position| *position < NEVER - 1)
                .ok_or(FormatError::Invalid("position of a failure"))?;
            misses.push(position);
            expected = position + 1;
        }
        feed.miss_end = misses.len() as u32;
        if column.failures > 0 {
            plans[index].miss = misses[feed.miss_at as usize];
            feed.miss_at += 1;
        }
    }
    positions.finish()?;
    streams.into_iter().try_for_each(Cursor::finish)?;
    Ok((misses, values))
}
