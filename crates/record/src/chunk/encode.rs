//! Turns captured execution into a chunk and the forms that it introduces.

use super::capture::{Capture, Shape};
use super::event::Event;
use super::state::Registers;
use super::survey::{Before, Group, survey};
use super::trial::{Candidate, Trial, Works};
use super::{LONG_CHOICE, MAX_INSTRUCTIONS, VALUE_CLASSES, stream, value_class};
use crate::arch::{Architecture, Class, Isa};
use crate::column;
use crate::form::{self, Form, Site, Slot, slots};
use crate::learn::{Hints, Learner, Proposal, Subject, Template};
use crate::page::{PageBuilder, PageKind};
use crate::rule::{FlagLayout, Op, Rule};
use crate::shadow::Shadow;
use crate::spans::Span;
use crate::wire::{FormatError, Result, put_signed, put_varint};
use std::collections::HashMap;

/// Refinements of one value over the lifetime of its form.
const MAX_ATTEMPTS: u8 = 4;
/// A chunk is tested again when at least one in this many instructions has a
/// value that a new rule may explain. Otherwise the next chunk tests the rule.
const RETEST: u32 = 64;
/// Bytes that a changed form has to save.
const MIN_SAVING: usize = 64;

/// What a chunk did with a memory page.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct PageUse {
    pub number: u64,
    /// [`crate::shadow::READ`] and [`crate::shadow::WRITTEN`].
    pub uses: u8,
    /// The used bytes, and possibly others. None stand for all of them.
    pub spans: Vec<Span>,
}

/// What an index needs to know about a chunk.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Summary {
    pub instructions: u32,
    pub epoch: u64,
    /// Recording window at the start.
    pub window: u64,
    /// Contexts that ran, in ascending order.
    pub contexts: Vec<u64>,
    /// Forms in ascending order with their number of executions.
    pub forms: Vec<(u32, u32)>,
    /// Memory pages in ascending order.
    pub pages: Vec<PageUse>,
    /// Memory that the chunk did not observe may have changed.
    pub barrier: bool,
}

/// The pages of one capture. The code page, if any, precedes the chunk.
#[derive(Debug)]
pub struct Encoded {
    pub code: Option<PageBuilder>,
    pub chunk: PageBuilder,
    pub summary: Summary,
}

/// A form that is in the recording.
#[derive(Clone)]
struct Known {
    form: Form,
    templates: Vec<Option<Template>>,
    attempts: Vec<u8>,
}

/// Encodes the captures of one lane in their order.
#[derive(Clone)]
pub struct Encoder {
    lane: u32,
    isa: Isa,
    layout: FlagLayout,
    flags: Option<u16>,
    classes: Vec<Class>,
    sites: Vec<Site>,
    forms: Vec<Known>,
    /// The form that each static instruction and access shape uses now.
    current: HashMap<(u32, Shape), u32>,
    /// Rules that the next chunk tests, by form and position of the value.
    pending: HashMap<u32, Vec<(usize, Proposal)>>,
    contexts: HashMap<u64, Registers>,
    active: u64,
    window: u64,
    instructions: u64,
    learner: Learner,
    shadow: Shadow,
    arena: Vec<u64>,
}

impl Encoder {
    pub fn new(lane: u32, architecture: &Architecture) -> Self {
        Self {
            lane,
            isa: architecture.isa,
            layout: architecture.flag_layout(),
            flags: architecture.flags,
            classes: architecture.classes(),
            sites: Vec::new(),
            forms: Vec::new(),
            current: HashMap::new(),
            pending: HashMap::new(),
            contexts: HashMap::new(),
            active: 0,
            window: 0,
            instructions: 0,
            learner: Learner::new(architecture),
            shadow: Shadow::default(),
            arena: Vec::new(),
        }
    }

    /// Continues with the same contexts and forms in another lane, whose
    /// instructions count from zero.
    pub fn separate(self, lane: u32) -> Self {
        Self {
            lane,
            instructions: 0,
            ..self
        }
    }

    /// Instructions encoded so far.
    pub fn instructions(&self) -> u64 {
        self.instructions
    }

    /// Forms defined so far.
    pub fn forms(&self) -> usize {
        self.forms.len()
    }

    /// Encodes a capture. `epoch` orders chunks of different lanes.
    pub fn encode(&mut self, mut capture: Capture, epoch: u64) -> Result<Encoded> {
        if capture.len() >= MAX_INSTRUCTIONS {
            return Err(FormatError::Invalid("number of instructions"));
        }
        self.sites.append(&mut capture.new_sites);
        self.enter(&mut capture.events);
        self.learner.refill();
        let before = Before {
            contexts: &self.contexts,
            active: self.active,
            window: self.window,
            cells: self.classes.len(),
            sites: self.sites.len(),
        };
        let (current, forms) = (&self.current, &self.forms);
        let mut survey = survey(&capture, &before, &mut self.arena, |site, shape| {
            let form = *current.get(&(site, shape))?;
            Some((form, forms[form as usize].form.cells.clone()))
        })?;
        let mut works = self.propose(&mut survey.groups);
        let cells = self.classes.len();
        let mut trial = Trial::new(self.layout, self.flags, cells, capture.events.len());
        trial.run(&capture, &mut survey, &mut works, Some(&mut self.shadow));
        if self.refine(&survey.groups, &mut works, capture.len() as u32 / RETEST) {
            trial.run(&capture, &mut survey, &mut works, None);
        }
        for (event, known) in capture.events.iter_mut().zip(&trial.known) {
            if let (Event::Transfer { address, bytes, .. }, true) = (&event.1, known) {
                event.1 = Event::KnownTransfer {
                    address: *address,
                    length: bytes.len() as u64,
                };
            }
        }

        let base = self.forms.len();
        let (forms, chosen) = self.settle(&survey.groups, &works);
        let new = self.forms[base..].iter().map(|known| known.form.clone());
        let new: Vec<Form> = new.collect();
        let code = (!new.is_empty()).then(|| form::encode(self.lane, base as u64, &new));
        let mut chunk = PageBuilder::new(PageKind::Chunk, self.lane, self.instructions);
        let counts = survey.groups.iter().map(|group| group.count);
        let mut counts: Vec<(u32, u32)> = forms.iter().copied().zip(counts).collect();
        counts.sort_unstable();
        let mut contexts: Vec<u64> = survey.states.iter().map(|state| state.0).collect();
        contexts.sort_unstable();
        let pages = trial.take_pages();
        chunk.stream(stream::PAGES, put_pages(&pages));
        let summary = Summary {
            instructions: capture.len() as u32,
            epoch,
            window: self.window,
            contexts,
            forms: counts,
            pages,
            barrier: trial.barrier,
        };
        let local = put_path(&mut chunk, &forms, &survey.path);
        let first = survey
            .path
            .first()
            .map_or(0, |group| local[*group as usize]);
        put_events(&mut chunk, &capture.events);
        self.put_values(&mut chunk, &survey.groups, &works, &local, &chosen);
        let mut state = Vec::new();
        for (context, registers) in &survey.states {
            put_varint(&mut state, *context);
            registers.encode(&mut state);
        }
        chunk.stream(stream::STATE, state);
        let mut meta = Vec::new();
        for value in [
            capture.len() as u64,
            u64::from(first),
            epoch,
            self.window,
            survey.states.len() as u64,
            capture.events.len() as u64,
            u64::from(trial.barrier),
        ] {
            put_varint(&mut meta, value);
        }
        chunk.stream(stream::META, meta);

        self.contexts.extend(survey.contexts);
        self.active = survey.active;
        self.window = survey.window;
        self.instructions += capture.len() as u64;
        Ok(Encoded {
            code,
            chunk,
            summary,
        })
    }

    /// Takes the context and the window in which the chunk starts from the
    /// events before its first instruction. Otherwise the chunk would also
    /// name those of the previous chunk, in which none of its instructions ran.
    fn enter(&mut self, events: &mut Vec<(u32, Event)>) {
        let mut leading = 0;
        for (position, event) in events.iter() {
            match event {
                _ if *position != 0 => break,
                Event::Switch { context } => self.active = *context,
                Event::Window { number } => self.window = *number,
                _ => break,
            }
            leading += 1;
        }
        events.drain(..leading);
    }

    /// Collects the rules to test: those of known forms, and new ones for the
    /// values that have none.
    fn propose(&mut self, groups: &mut [Group]) -> Works {
        let mut order: Vec<usize> = (0..groups.len()).collect();
        // Frequent instructions first, while there are tries left.
        order.sort_by_key(|index| std::cmp::Reverse(groups[*index].count));
        let mut found: Vec<Vec<(Slot, Vec<Candidate>, u8)>> = Vec::new();
        found.resize_with(groups.len(), Vec::new);
        for index in order {
            found[index] = self.propose_group(&mut groups[index]);
        }
        let mut works = Works::default();
        for (group, found) in groups.iter().zip(found) {
            works.add(&group.accesses, found.into_iter());
        }
        works
    }

    fn propose_group(&mut self, group: &mut Group) -> Vec<(Slot, Vec<Candidate>, u8)> {
        let known = group.form.map(|form| &self.forms[form as usize]);
        let old = known.map_or(0, |known| known.form.cells.len());
        // New cells follow the old ones, whose rules refer to positions. Flags
        // come last because they often depend on a result.
        let (flags, classes) = (self.flags, &self.classes);
        group.cells[old..].sort_unstable_by_key(|cell| {
            let class = classes[usize::from(*cell)] as u8;
            (Some(*cell) == flags, class, *cell)
        });
        group.arrange(&self.arena, self.classes.len());
        let slots = slots(&group.accesses, &group.cells);
        let settled = if known.is_some() { group.data + old } else { 0 };
        let hints =
            (settled < slots.len()).then(|| Hints::of(self.isa, &self.sites[group.site as usize]));
        let subject = hints.as_ref().map(|hints| Subject {
            hints,
            accesses: &group.accesses,
            slots: &slots,
            samples: &group.samples,
        });
        let mut pending = group.form.and_then(|form| self.pending.remove(&form));
        let mut found = Vec::with_capacity(slots.len());
        for (index, slot) in slots.iter().copied().enumerate() {
            let mut candidates = Vec::new();
            let mut attempts = 0;
            match (known, &subject) {
                (Some(known), _) if index < settled => {
                    let rule = known.form.rules[index];
                    candidates.push(Candidate::new(rule, known.templates[index]));
                    attempts = known.attempts[index];
                    let proposals = pending.iter_mut().flatten();
                    for (_, proposal) in proposals.filter(|pending| pending.0 == index) {
                        let template = Some(proposal.template);
                        candidates.push(Candidate::new(proposal.rule, template));
                    }
                }
                (_, Some(subject)) => {
                    if let Slot::Data { access, .. } = slot
                        && !group.accesses[usize::from(access)].write
                    {
                        let rule = Rule {
                            op: Op::Memory,
                            ..Rule::default()
                        };
                        candidates.push(Candidate::new(rule, None));
                    }
                    let proposals = self.learner.propose(subject, index, group.count);
                    let new = |found: &Proposal| Candidate::new(found.rule, Some(found.template));
                    candidates.extend(proposals.iter().map(new));
                }
                _ => {}
            }
            if candidates.is_empty() {
                candidates.push(Candidate::new(Rule::default(), None));
            }
            found.push((slot, candidates, attempts));
        }
        found
    }

    /// Looks for better rules where many executions were not explained.
    /// Returns whether they should be tested in this chunk, which is the case
    /// when more than `limit` values are at stake.
    fn refine(&mut self, groups: &[Group], works: &mut Works, limit: u32) -> bool {
        let mut stakes = 0;
        let mut found: Vec<(usize, usize, Proposal)> = Vec::new();
        for (number, group) in groups.iter().enumerate() {
            if works.missed[number] == 0 {
                continue;
            }
            let range = works.range(number);
            let slots: Vec<Slot> = works.of(number).iter().map(|work| work.slot).collect();
            let mut hints = None;
            for (index, work) in works.all[range].iter_mut().enumerate() {
                let missed = work.unexplained;
                let worth = missed >= 8 && (missed >= group.count / 8 || missed >= 1024);
                if !worth || work.attempts >= MAX_ATTEMPTS {
                    continue;
                }
                work.attempts += 1;
                let site = &self.sites[group.site as usize];
                let hints = hints.get_or_insert_with(|| Hints::of(self.isa, site));
                let subject = Subject {
                    hints,
                    accesses: &group.accesses,
                    slots: &slots,
                    samples: &group.samples,
                };
                let before = found.len();
                for proposal in self.learner.propose(&subject, index, missed) {
                    let known = |known: &Candidate| known.rule == proposal.rule;
                    if !work.candidates.iter().any(known) {
                        found.push((number, index, proposal));
                    }
                }
                if found.len() > before {
                    stakes += missed;
                }
            }
        }
        let now = stakes > limit;
        for (number, index, proposal) in found {
            match groups[number].form {
                // The next chunk may test the rule of a form that stays.
                Some(form) if !now => self
                    .pending
                    .entry(form)
                    .or_default()
                    .push((index, proposal)),
                _ if !now => {}
                _ => {
                    let at = works.range(number).start + index;
                    let candidate = Candidate::new(proposal.rule, Some(proposal.template));
                    works.all[at].candidates.push(candidate);
                }
            }
        }
        now
    }

    /// Chooses the rules, defines the new forms and returns, for every group,
    /// its form and the candidates whose misses are stored.
    fn settle(&mut self, groups: &[Group], works: &Works) -> (Vec<u32>, Vec<Vec<usize>>) {
        let mut forms = Vec::with_capacity(groups.len());
        let mut columns = Vec::with_capacity(groups.len());
        for (number, group) in groups.iter().enumerate() {
            let works = works.of(number);
            let best = |candidates: &[Candidate]| {
                let candidates = candidates.iter().enumerate();
                let best = candidates.min_by_key(|(index, candidate)| (candidate.cost(), *index));
                best.map_or(0, |best| best.0)
            };
            let mut chosen: Vec<usize> = works.iter().map(|work| best(&work.candidates)).collect();
            if let Some(form) = group.form {
                let known = &mut self.forms[form as usize];
                let saving = |(work, best): (&super::trial::Work, &usize)| {
                    work.candidates[0].cost() - work.candidates[*best].cost()
                };
                let saved: usize = works.iter().zip(&chosen).map(saving).sum();
                if known.form.cells.len() == group.cells.len() && saved < MIN_SAVING {
                    chosen.fill(0);
                    for (attempts, work) in known.attempts.iter_mut().zip(works) {
                        *attempts = work.attempts;
                    }
                    forms.push(form);
                    columns.push(chosen);
                    continue;
                }
            }
            let chosen_works = || works.iter().zip(&chosen);
            let slots: Vec<Slot> = works.iter().map(|work| work.slot).collect();
            let hints = Hints::of(self.isa, &self.sites[group.site as usize]);
            let subject = Subject {
                hints: &hints,
                accesses: &group.accesses,
                slots: &slots,
                samples: &group.samples,
            };
            for (index, (work, best)) in chosen_works().enumerate() {
                let candidate = &work.candidates[*best];
                let hits = u64::from(group.count).saturating_sub(candidate.values.len() as u64);
                if let Some(template) = &candidate.template
                    && hits > 0
                {
                    self.learner.reward(&subject, index, template, hits);
                }
            }
            let id = self.forms.len() as u32;
            self.current.insert((group.site, group.shape), id);
            let candidates = || chosen_works().map(|(work, best)| &work.candidates[*best]);
            self.forms.push(Known {
                form: Form {
                    site: self.sites[group.site as usize].clone(),
                    accesses: group.accesses.clone(),
                    cells: group.cells.clone(),
                    rules: candidates().map(|candidate| candidate.rule).collect(),
                },
                templates: candidates().map(|candidate| candidate.template).collect(),
                attempts: works.iter().map(|work| work.attempts).collect(),
            });
            forms.push(id);
            columns.push(chosen);
        }
        (forms, columns)
    }

    /// Writes the values that the rules do not reproduce.
    fn put_values(
        &self,
        page: &mut PageBuilder,
        groups: &[Group],
        works: &Works,
        local: &[u32],
        chosen: &[Vec<usize>],
    ) {
        let mut order: Vec<usize> = (0..groups.len()).collect();
        order.sort_unstable_by_key(|group| local[*group]);
        let mut directory = Vec::new();
        let mut positions = Vec::new();
        let mut values: [Vec<u8>; VALUE_CLASSES] = Default::default();
        let mut skipped = 0u64;
        for index in order {
            for (work, best) in works.of(index).iter().zip(&chosen[index]) {
                let candidate = &work.candidates[*best];
                if candidate.values.is_empty() {
                    skipped += 1;
                    continue;
                }
                let class = value_class(work.slot, &groups[index].accesses, &self.classes);
                let start = values[class].len();
                let codec = column::encode(&candidate.values, &mut values[class]);
                put_varint(&mut directory, skipped);
                skipped = 0;
                directory.push(codec as u8);
                put_varint(&mut directory, candidate.values.len() as u64);
                put_varint(&mut directory, (values[class].len() - start) as u64);
                if candidate.rule.op == Op::Stored {
                    continue;
                }
                put_varint(&mut directory, candidate.positions.len() as u64);
                let mut next = 0;
                for position in &candidate.positions {
                    put_varint(&mut positions, u64::from(position - next));
                    next = position + 1;
                }
            }
        }
        page.stream(stream::COLUMNS, directory);
        page.stream(stream::POSITIONS, positions);
        for (class, bytes) in values.into_iter().enumerate() {
            page.stream(stream::VALUES + class as u16, bytes);
        }
    }
}

/// Gaps between page numbers, with the uses of the page in the low bits.
pub(crate) fn put_pages(pages: &[PageUse]) -> Vec<u8> {
    let mut bytes = Vec::new();
    let mut next = 0;
    for page in pages {
        put_varint(&mut bytes, (page.number - next) << 2 | u64::from(page.uses));
        next = page.number + 1;
    }
    bytes
}

/// Writes the sequence of groups and returns the local number of each.
fn put_path(page: &mut PageBuilder, forms: &[u32], path: &[u32]) -> Vec<u32> {
    let mut sorted: Vec<(u32, u32)> = forms.iter().copied().zip(0..).collect();
    sorted.sort_unstable();
    let mut local = vec![0u32; forms.len()];
    let mut ids = Vec::new();
    let mut next = 0;
    put_varint(&mut ids, forms.len() as u64);
    for (number, (form, group)) in sorted.iter().enumerate() {
        local[*group as usize] = number as u32;
        put_varint(&mut ids, u64::from(form - next));
        next = form + 1;
    }
    page.stream(stream::FORMS, ids);

    // Frequent followers move to the front, so the scans stay short.
    let mut followers: Vec<Vec<(u32, u32)>> = vec![Vec::new(); forms.len()];
    for pair in path.windows(2) {
        let (from, to) = (local[pair[0] as usize], local[pair[1] as usize]);
        let list = &mut followers[from as usize];
        match list.iter().position(|follower| follower.0 == to) {
            Some(at) => {
                list[at].1 += 1;
                if at > 0 && list[at].1 > list[at - 1].1 {
                    list.swap(at, at - 1);
                }
            }
            None => list.push((to, 1)),
        }
    }
    let mut edges = Vec::new();
    for (from, list) in followers.iter_mut().enumerate() {
        list.sort_unstable_by_key(|follower| (std::cmp::Reverse(follower.1), follower.0));
        match list[..] {
            [] => put_varint(&mut edges, 0),
            [(to, _)] if to as usize == from + 1 => put_varint(&mut edges, 0),
            _ => {
                put_varint(&mut edges, list.len() as u64);
                for (to, _) in list {
                    put_signed(&mut edges, i64::from(*to) - from as i64);
                }
            }
        }
    }
    page.stream(stream::EDGES, edges);
    let mut choices = Vec::new();
    for pair in path.windows(2) {
        let list = &followers[local[pair[0] as usize] as usize];
        if list.len() < 2 {
            continue;
        }
        let to = local[pair[1] as usize];
        let choice = list.iter().position(|follower| follower.0 == to);
        let choice = choice.expect("every follower is in the list");
        if choice < usize::from(LONG_CHOICE) {
            choices.push(choice as u8);
        } else {
            choices.push(LONG_CHOICE);
            put_varint(&mut choices, (choice - usize::from(LONG_CHOICE)) as u64);
        }
    }
    page.stream(stream::CHOICES, choices);
    local
}

pub(crate) fn put_events(page: &mut PageBuilder, events: &[(u32, Event)]) {
    let mut positions = Vec::new();
    let mut codes = Vec::new();
    let mut data = Vec::new();
    let mut previous = 0;
    for (position, event) in events {
        put_varint(&mut positions, u64::from(position - previous));
        previous = *position;
        let start = data.len();
        event.encode(&mut data);
        put_varint(&mut codes, u64::from(event.code()));
        put_varint(&mut codes, (data.len() - start) as u64);
    }
    page.stream(stream::EVENT_POSITIONS, positions);
    page.stream(stream::EVENT_CODES, codes);
    page.stream(stream::EVENT_DATA, data);
}
