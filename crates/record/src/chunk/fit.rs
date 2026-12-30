//! Finds the forms of a capture and what their rules do not reproduce.
//!
//! Most groups of a capture have a form whose rules are final. Their rows only
//! need the cells that these rules read. The others are open: they need rules,
//! or better ones, or their form lacks a cell. Their rows have the cells that
//! any rule could read, so that one walk is enough to learn and to test.

use super::capture::Capture;
use super::catalog::{Catalog, NONE, Value, values};
use super::recall::Recall;
use super::rows::{Before, Block, Contents, Rows};
use super::survey::{Group, Survey, Uses};
use super::trial::{Candidate, Misses, Trial};
use crate::arch::{Architecture, Class, Isa};
use crate::form::{AccessShape, Form, Site, Slot};
use crate::learn::{Hints, Learner, Proposal, Samples, Subject};
use crate::rule::{FlagLayout, Op, Rule};
use crate::wire::Result;
use std::cmp::Reverse;
use std::ops::Range;

/// Refinements of one value over the lifetime of its form.
const MAX_ATTEMPTS: u8 = 4;
/// Forms that had final rules get better ones at once when these fail for one in
/// this many instructions, which takes another walk. Otherwise they are open in
/// the next chunk.
const WALK_AGAIN: usize = 64;
/// Bytes that a changed form has to save.
const MIN_SAVING: usize = 64;

/// A value of which something has to be stored.
#[derive(Clone, Copy, Debug)]
pub(super) struct Column {
    /// Position in the form.
    pub value: u16,
    pub class: u8,
    /// The value has a rule.
    pub has_rule: bool,
    pub misses: Misses,
}

/// The form of a group and what has to be stored of its executions.
#[derive(Clone, Debug)]
pub(super) struct Fit {
    pub form: u32,
    pub block: Block,
    /// Number of values of the form.
    pub values: usize,
    /// Positions in [`Fitting::columns`].
    pub columns: Range<usize>,
}

/// One value of an open group and the rules that may compute it.
#[derive(Debug, Default)]
struct Work {
    candidates: Vec<Candidate>,
    /// First candidate that has not been tested.
    untested: usize,
    attempts: u8,
}

/// A group whose rules are not final.
#[derive(Debug)]
struct Open {
    group: u32,
    /// The form that the group used before, or [`NONE`].
    form: u32,
    /// Number of executions.
    count: u32,
    /// First execution that did something new.
    since: u32,
    hints: Hints,
    accesses: Vec<AccessShape>,
    /// Cells of the form that the group used before, followed by new ones.
    cells: Vec<u16>,
    slots: Vec<Slot>,
    values: Vec<Value>,
    works: Vec<Work>,
    /// Executions that the learner looks at.
    samples: Vec<u32>,
    block: Option<Block>,
}

/// What a capture needs only while it is encoded. The memory is kept for the
/// next one.
#[derive(Default)]
pub(super) struct Fitting {
    pub survey: Survey,
    pub recall: Recall,
    pub rows: Rows,
    pub trial: Trial,
    /// One for each group.
    pub fits: Vec<Fit>,
    pub columns: Vec<Column>,
}

/// Knows the forms of a lane and finds new ones.
#[derive(Clone)]
pub(super) struct Fitter {
    isa: Isa,
    layout: FlagLayout,
    flags: Option<u16>,
    classes: Vec<Class>,
    pub sites: Vec<Site>,
    pub catalog: Catalog,
    uses: Uses,
    learner: Learner,
}

/// Whether `missed` of `count` executions are worth a search for a better rule.
fn is_worth(missed: usize, count: u32) -> bool {
    missed >= 8 && (missed >= count as usize / 8 || missed >= 1024)
}

/// The first of `count` numbers from `first` on, and the second, fourth, eighth
/// and so on.
fn doubling(first: u32, count: u32) -> impl Iterator<Item = u32> {
    let steps = (0..u32::BITS).map(move |step| u64::from(first) + (1 << step) - 1);
    let numbers = steps.take_while(move |number| *number < u64::from(count));
    numbers.map(|number| number as u32)
}

impl Open {
    fn block(&self) -> &Block {
        self.block.as_ref().expect("an open group has rows")
    }

    /// What the learner needs to know.
    fn subject<'a>(&'a self, rows: &'a Rows) -> Subject<'a> {
        Subject {
            hints: &self.hints,
            accesses: &self.accesses,
            slots: &self.slots,
            samples: Samples {
                values: self.block().values(rows),
                width: self.block().width(),
                cells: self.block().inputs(rows),
                chosen: &self.samples,
            },
        }
    }
}

impl Fitter {
    pub fn new(architecture: &Architecture) -> Self {
        Self {
            isa: architecture.isa,
            layout: architecture.flag_layout(),
            flags: architecture.flags,
            classes: architecture.classes(),
            sites: Vec::new(),
            catalog: Catalog::default(),
            uses: Uses::default(),
            learner: Learner::new(architecture),
        }
    }

    pub fn cells(&self) -> usize {
        self.classes.len()
    }

    /// Finds the form of every group and returns the new ones.
    pub fn run(
        &mut self,
        capture: &Capture,
        before: &Before<'_>,
        fitting: &mut Fitting,
    ) -> Result<(Contents, Vec<Form>)> {
        let Fitting {
            survey,
            recall,
            rows,
            trial,
            fits,
            columns,
        } = fitting;
        let (cells, sites) = (self.cells(), self.sites.len());
        self.learner.refill();
        survey.run(capture, &mut self.uses, &self.catalog, cells, sites)?;
        let mut opens = self.open(survey);
        let groups = &survey.groups[..];
        let shapes = || groups.iter().map(|group| group.shape);
        let walk = |rows: &mut Rows, changes| {
            rows.walk(capture, &survey.path, &recall.found, changes, before)
        };

        rows.clear();
        rows.start(shapes());
        fits.clear();
        let mut next = opens.iter_mut().peekable();
        for (number, group) in (0..).zip(groups) {
            let block = match next.next_if(|open| open.group == number) {
                Some(open) => self.request(rows, open),
                None => {
                    let wanted = self.catalog.cells(group.form);
                    rows.request(cells, number, group.count, wanted)
                }
            };
            fits.push(Fit {
                form: group.form,
                block,
                values: 0,
                columns: 0..0,
            });
        }
        let contents = walk(rows, &survey.changes)?;

        self.propose(&mut opens, rows);
        trial.clear();
        columns.clear();
        let mut next = opens.iter_mut().peekable();
        for (number, (group, fit)) in (0..).zip(groups.iter().zip(fits.iter_mut())) {
            match next.next_if(|open| open.group == number) {
                Some(open) => self.test_open(rows, trial, open),
                None => self.test(rows, trial, group, fit, columns),
            }
        }

        let (doubtful, missed) = self.doubtful(groups, fits, columns);
        if missed > capture.len() / WALK_AGAIN {
            rows.start(shapes());
            let first = opens.len();
            for number in doubtful {
                let mut open = self.open_known(number, &groups[number as usize]);
                self.request(rows, &mut open);
                opens.push(open);
            }
            walk(rows, &[])?;
            for open in &mut opens[first..] {
                self.test_open(rows, trial, open);
            }
        } else {
            for number in doubtful {
                let form = groups[number as usize].form;
                self.catalog.set_doubtful(form, true);
            }
        }
        let mut new = Vec::new();
        for open in &mut opens {
            self.refine(rows, trial, open);
            let number = open.group as usize;
            new.extend(self.settle(rows, open, &groups[number], &mut fits[number], columns));
        }
        Ok((contents, new))
    }

    /// Opens a group that changes `cells`. Its values get the rules of its form.
    fn open_group(&self, number: u32, group: &Group, since: u32, cells: Vec<u16>) -> Open {
        let (slots, values): (Vec<Slot>, Vec<Value>) =
            values(group.shape, &cells, &self.classes).unzip();
        let mut works: Vec<Work> = slots.iter().map(|_| Work::default()).collect();
        if group.form != NONE {
            for (work, index) in works.iter_mut().zip(self.catalog.values(group.form)) {
                let rule = self.catalog.rules[index];
                work.candidates = vec![Candidate::new(rule, self.catalog.templates[index])];
                work.attempts = self.catalog.attempts[index];
            }
        }
        Open {
            group: number,
            form: group.form,
            count: group.count,
            since,
            hints: Hints::of(self.isa, &self.sites[group.site as usize]),
            accesses: group.shape.accesses().collect(),
            works,
            cells,
            slots,
            values,
            samples: Vec::new(),
            block: None,
        }
    }

    /// Opens the groups whose rules are not final, in ascending order. Their
    /// values get the rules that are known.
    fn open(&mut self, survey: &mut Survey) -> Vec<Open> {
        let mut opens = Vec::new();
        for novelty in survey.novelties.drain(..) {
            let mut cells = novelty.cells;
            // New cells follow the old ones, whose rules refer to positions. Flags
            // come last because they often depend on a result.
            cells[novelty.old..].sort_unstable_by_key(|cell| {
                let class = self.classes[usize::from(*cell)] as u8;
                (Some(*cell) == self.flags, class, *cell)
            });
            let group = &survey.groups[novelty.group as usize];
            opens.push(self.open_group(novelty.group, group, novelty.since, cells));
        }
        opens.sort_unstable_by_key(|open| open.group);
        let novel = opens.len();
        for number in &survey.doubtful {
            let group = &survey.groups[*number as usize];
            self.catalog.set_doubtful(group.form, false);
            let is_open = opens[..novel].binary_search_by_key(number, |open| open.group);
            if is_open.is_err() {
                opens.push(self.open_known(*number, group));
            }
        }
        opens.sort_unstable_by_key(|open| open.group);
        opens
    }

    /// Opens a group whose form has all cells.
    fn open_known(&self, number: u32, group: &Group) -> Open {
        let cells = self.catalog.cells(group.form).1.to_vec();
        self.open_group(number, group, 0, cells)
    }

    /// Adds the cells that a rule reads. `target` is the cell that it computes.
    fn add_inputs(&self, rule: &Rule, target: Option<u16>, inputs: &mut Vec<u16>) {
        let old = target.filter(|_| rule.reads_old());
        let flags = self.flags.filter(|_| rule.reads_flags());
        let is_cell = |operand: &u16| usize::from(*operand) < self.cells();
        for cell in rule.operands().filter(is_cell).chain(old).chain(flags) {
            if !inputs.contains(&cell) {
                inputs.push(cell);
            }
        }
    }

    /// Requests the rows of an open group, with every cell that a rule for it
    /// could read.
    fn request(&self, rows: &mut Rows, open: &mut Open) -> Block {
        let hints = open.hints.cells.iter().chain(&open.hints.vectors);
        let mut inputs: Vec<u16> = Vec::new();
        for cell in hints.chain(&self.flags).chain(&open.cells) {
            if usize::from(*cell) < self.cells() && !inputs.contains(cell) {
                inputs.push(*cell);
            }
        }
        let wanted = (&inputs[..], &open.cells[..]);
        let block = rows.request(self.cells(), open.group, open.count, wanted);
        open.block = Some(block);
        block
    }

    /// Looks for rules of the values that have none. Every value has a candidate
    /// then.
    fn propose(&mut self, opens: &mut [Open], rows: &Rows) {
        let is_learning = |open: &&mut Open| {
            let mut works = open.works.iter();
            works.any(|work| work.candidates.is_empty())
        };
        let mut learning: Vec<&mut Open> = opens.iter_mut().filter(is_learning).collect();
        // Frequent instructions first, while there are tries left.
        learning.sort_by_key(|open| Reverse(open.count));
        for open in learning {
            let count = open.count;
            open.samples.extend(doubling(open.since, count));
            let mut works = std::mem::take(&mut open.works);
            let subject = open.subject(rows);
            for (index, work) in works.iter_mut().enumerate() {
                if !work.candidates.is_empty() {
                    continue;
                }
                if let Slot::Data { access, .. } = subject.slots[index]
                    && !subject.accesses[usize::from(access)].write
                {
                    let rule = Rule {
                        op: Op::Memory,
                        ..Rule::default()
                    };
                    work.candidates.push(Candidate::new(rule, None));
                }
                let proposals = self.learner.propose(&subject, index, count);
                let new = |found: &Proposal| Candidate::new(found.rule, Some(found.template));
                work.candidates.extend(proposals.iter().map(new));
                if work.candidates.is_empty() {
                    work.candidates.push(Candidate::new(Rule::default(), None));
                }
            }
            open.works = works;
        }
    }

    /// Tests the final rules of a group.
    fn test(
        &self,
        rows: &Rows,
        trial: &mut Trial,
        group: &Group,
        fit: &mut Fit,
        columns: &mut Vec<Column>,
    ) {
        let first = columns.len();
        let rules = &self.catalog.rules[self.catalog.values(group.form)];
        let changed = self.catalog.cells(group.form).1;
        let values = values(group.shape, changed, &self.classes);
        for (index, (rule, (_, value))) in rules.iter().zip(values).enumerate() {
            let flags = (self.layout, self.flags);
            let misses = trial.test(rows, &fit.block, rule, (index, &value), flags);
            if misses.count > 0 {
                columns.push(Column {
                    value: index as u16,
                    class: value.class,
                    has_rule: rule.op != Op::Stored,
                    misses,
                });
            }
        }
        fit.values = rules.len();
        fit.columns = first..columns.len();
    }

    /// Tests the rules of an open group that were not tested yet.
    fn test_open(&self, rows: &Rows, trial: &mut Trial, open: &mut Open) {
        let block = *open.block();
        for (index, (work, value)) in open.works.iter_mut().zip(&open.values).enumerate() {
            for candidate in &mut work.candidates[work.untested..] {
                let (value, flags) = ((index, value), (self.layout, self.flags));
                candidate.misses = Some(trial.test(rows, &block, &candidate.rule, value, flags));
            }
            work.untested = work.candidates.len();
        }
    }

    /// Finds the groups that have a rule which often fails. Returns how many
    /// executions such rules have missed, too.
    fn doubtful(&self, groups: &[Group], fits: &[Fit], columns: &[Column]) -> (Vec<u32>, usize) {
        let (mut doubtful, mut missed) = (Vec::new(), 0);
        for (number, (group, fit)) in (0..).zip(groups.iter().zip(fits)) {
            let before = missed;
            // Open groups have no columns yet.
            for column in &columns[fit.columns.clone()] {
                let others = column.misses.others();
                if column.has_rule && is_worth(others, group.count) {
                    let value = self.catalog.values(group.form).start + usize::from(column.value);
                    if self.catalog.attempts[value] < MAX_ATTEMPTS {
                        missed += others;
                    }
                }
            }
            if missed > before {
                doubtful.push(number);
            }
        }
        (doubtful, missed)
    }

    /// Looks for better rules where many executions were not explained, and
    /// tests them.
    fn refine(&mut self, rows: &Rows, trial: &mut Trial, open: &mut Open) {
        let count = open.count;
        let is_refinable =
            |work: &Work, missed: usize| is_worth(missed, count) && work.attempts < MAX_ATTEMPTS;
        // The best candidate alone misses at least as much as all together.
        let at_most = |work: &Work| {
            let others = work.candidates.iter().map(|rule| rule.misses().others());
            others.min().unwrap_or(0)
        };
        let mut works = open.works.iter();
        if !works.any(|work| is_refinable(work, at_most(work))) {
            return;
        }
        let works = open.works.iter();
        let missed: Vec<Vec<u32>> = works
            .map(|work| trial.unexplained(&work.candidates))
            .collect();
        let mut works = open.works.iter().zip(&missed);
        if !works.any(|(work, missed)| is_refinable(work, missed.len())) {
            return;
        }
        // The samples come from all executions with such a value.
        let mut executions = missed.concat();
        executions.sort_unstable();
        executions.dedup();
        let chosen = doubling(0, executions.len() as u32).map(|at| executions[at as usize]);
        open.samples.extend(chosen);
        let mut works = std::mem::take(&mut open.works);
        let subject = open.subject(rows);
        for (index, (work, missed)) in works.iter_mut().zip(&missed).enumerate() {
            if !is_refinable(work, missed.len()) {
                continue;
            }
            work.attempts += 1;
            let proposals = self.learner.propose(&subject, index, missed.len() as u32);
            for proposal in proposals {
                let known = |known: &Candidate| known.rule == proposal.rule;
                if !work.candidates.iter().any(known) {
                    let candidate = Candidate::new(proposal.rule, Some(proposal.template));
                    work.candidates.push(candidate);
                }
            }
        }
        open.works = works;
        self.test_open(rows, trial, open);
    }

    /// Chooses the rules of an open group. Returns the form if it is a new one.
    fn settle(
        &mut self,
        rows: &Rows,
        open: &Open,
        group: &Group,
        fit: &mut Fit,
        columns: &mut Vec<Column>,
    ) -> Option<Form> {
        let best = |work: &Work| {
            let candidates = work.candidates.iter().enumerate();
            let best = candidates.min_by_key(|(index, rule)| (rule.misses().cost(), *index));
            best.map_or(0, |best| best.0)
        };
        let mut chosen: Vec<usize> = open.works.iter().map(best).collect();
        let is_enough = open.form != NONE && {
            let saving = |(work, best): (&Work, &usize)| {
                work.candidates[0].misses().cost() - work.candidates[*best].misses().cost()
            };
            let saved: usize = open.works.iter().zip(&chosen).map(saving).sum();
            let changed = self.catalog.cells(open.form).1;
            changed.len() == open.cells.len() && saved < MIN_SAVING
        };
        let mut new = None;
        if is_enough {
            chosen.fill(0);
            for (index, work) in self.catalog.values(open.form).zip(&open.works) {
                self.catalog.attempts[index] = work.attempts;
            }
        } else {
            let (form, content) = self.define(rows, open, group, &chosen);
            fit.form = form;
            new = Some(content);
        }
        let first = columns.len();
        for (index, (work, best)) in open.works.iter().zip(&chosen).enumerate() {
            let candidate = &work.candidates[*best];
            let misses = candidate.misses();
            if misses.count > 0 {
                columns.push(Column {
                    value: index as u16,
                    class: open.values[index].class,
                    has_rule: candidate.rule.op != Op::Stored,
                    misses,
                });
            }
        }
        fit.columns = first..columns.len();
        fit.values = open.works.len();
        fit.block = *open.block();
        new
    }

    /// Adds a form with the chosen rules of an open group.
    fn define(&mut self, rows: &Rows, open: &Open, group: &Group, chosen: &[usize]) -> (u32, Form) {
        let subject = open.subject(rows);
        let chosen = || {
            let works = open.works.iter().zip(chosen);
            works.map(|(work, best)| (work, &work.candidates[*best]))
        };
        let mut inputs = Vec::new();
        for (index, (_, candidate)) in chosen().enumerate() {
            let hits = (open.count as usize).saturating_sub(candidate.misses().count);
            if let Some(template) = &candidate.template
                && hits > 0
            {
                self.learner.reward(&subject, index, template, hits as u64);
            }
            self.add_inputs(&candidate.rule, open.values[index].cell, &mut inputs);
        }
        let rules = chosen().map(|(work, rule)| (rule.rule, rule.template, work.attempts));
        let number = self.catalog.add(&inputs, &open.cells, rules);
        self.uses.set(group.site, group.shape, number);
        let form = Form {
            site: self.sites[group.site as usize].clone(),
            accesses: open.accesses.clone(),
            cells: open.cells.clone(),
            rules: chosen().map(|(_, candidate)| candidate.rule).collect(),
        };
        (number, form)
    }
}
