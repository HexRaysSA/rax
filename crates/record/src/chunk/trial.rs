//! Which values of a group do the rules reproduce?

use super::catalog::Value;
use super::rows::{Block, Rows};
use crate::learn::Template;
use crate::rule::{Executions, FlagLayout, Op, Rule, scan};
use crate::shadow::Found;

/// A part of the list of executions.
#[derive(Clone, Copy, Debug, Default)]
struct Part {
    start: u32,
    end: u32,
}

/// What a rule does not reproduce of one value.
#[derive(Clone, Copy, Debug, Default)]
pub(super) struct Misses {
    /// Executions in which the rule computes another value.
    other: Part,
    /// Executions whose value has to be stored. `None` stands for all.
    stored: Option<Part>,
    /// Number of values that have to be stored.
    pub count: usize,
}

impl Misses {
    /// Number of executions in which the rule computes another value.
    pub fn others(&self) -> usize {
        (self.other.end - self.other.start) as usize
    }

    /// Estimate of the space that the misses take.
    pub fn cost(&self) -> usize {
        self.count * 4 + self.others()
    }
}

/// A rule under test.
#[derive(Clone, Copy, Debug)]
pub(super) struct Candidate {
    pub rule: Rule,
    pub template: Option<Template>,
    /// Missing until the rule was tested.
    pub misses: Option<Misses>,
}

impl Candidate {
    pub fn new(rule: Rule, template: Option<Template>) -> Self {
        Self {
            rule,
            template,
            misses: None,
        }
    }

    /// The misses of a rule that was tested.
    pub fn misses(&self) -> Misses {
        self.misses.expect("every candidate was tested")
    }
}

#[derive(Debug, Default)]
pub(super) struct Trial {
    /// Executions of all [`Misses`].
    list: Vec<u32>,
}

impl Trial {
    pub fn clear(&mut self) {
        self.list.clear();
    }

    /// Compares a rule with every execution. `index` is the position of the
    /// value in its form and `flags` the cell with the flags.
    pub fn test(
        &mut self,
        rows: &Rows,
        block: &Block,
        rule: &Rule,
        (index, value): (usize, &Value),
        (layout, flags): (FlagLayout, Option<u16>),
    ) -> Misses {
        let start = self.list.len() as u32;
        match rule.op {
            Op::Stored => Misses {
                other: Part::default(),
                stored: None,
                count: block.len(),
            },
            Op::Memory => {
                let (place, shift) = block.found(value.word);
                let values = block.values(rows).chunks_exact(block.width());
                let mut others = Vec::new();
                for (execution, row) in (0..).zip(values) {
                    let found = row[place] >> shift & 3;
                    if found == Found::Same as u64 {
                        continue;
                    }
                    self.list.push(execution);
                    if found == Found::Other as u64 {
                        others.push(execution);
                    }
                }
                // The reader notices without a position that it knows nothing.
                let middle = self.list.len() as u32;
                self.list.extend(others);
                Misses {
                    other: Part {
                        start: middle,
                        end: self.list.len() as u32,
                    },
                    stored: Some(Part { start, end: middle }),
                    count: (middle - start) as usize,
                }
            }
            _ => {
                let place = |cell: &u16| block.place(rows, *cell);
                let executions = Executions {
                    values: block.values(rows),
                    width: block.width(),
                    target: block.target(index),
                    mask: value.mask,
                    old: value.cell.filter(|_| rule.reads_old()).as_ref().map(place),
                    flags: flags.filter(|_| rule.reads_flags()).as_ref().map(place),
                };
                let rule = rule.moved(|operand| place(&operand) as u16);
                scan(&rule, &executions, layout, &mut self.list);
                let end = self.list.len() as u32;
                let part = Part { start, end };
                Misses {
                    other: part,
                    stored: Some(part),
                    count: (end - start) as usize,
                }
            }
        }
    }

    fn part(&self, part: Part) -> &[u32] {
        &self.list[part.start as usize..part.end as usize]
    }

    /// The executions in which a rule computes another value.
    pub fn others(&self, misses: &Misses) -> &[u32] {
        self.part(misses.other)
    }

    /// The executions in which every candidate computes another value. The first
    /// one can stand for all, which is the usual case.
    pub fn unexplained(&self, candidates: &[Candidate]) -> Vec<u32> {
        let mut lists = candidates
            .iter()
            .map(|candidate| self.others(&candidate.misses()));
        let first = lists.next().unwrap_or_default().to_vec();
        lists.fold(first, |mut left, list| {
            let mut list = list.iter().peekable();
            left.retain(|execution| {
                while list.next_if(|other| *other < execution).is_some() {}
                list.peek() == Some(&execution)
            });
            left
        })
    }

    /// Replaces `values` by those that have to be stored.
    pub fn stored(
        &self,
        rows: &Rows,
        block: &Block,
        index: usize,
        misses: &Misses,
        values: &mut Vec<u64>,
    ) {
        let (all, width, target) = (block.values(rows), block.width(), block.target(index));
        values.clear();
        match misses.stored {
            None => values.extend(all.chunks_exact(width).map(|row| row[target])),
            Some(part) => {
                let executions = self.part(part).iter();
                values
                    .extend(executions.map(|execution| all[*execution as usize * width + target]));
            }
        }
    }
}
