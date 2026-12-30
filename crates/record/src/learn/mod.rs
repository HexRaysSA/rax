//! Finding the rules of a form.
//!
//! Learning affects only the size of a recording. The encoder counts what a
//! rule misses in every execution of a chunk and stores those values.

mod aarch64;
mod hints;
mod search;
mod template;
mod x86_64;

pub use hints::Hints;
pub use template::{Samples, Template};
pub use x86_64::MODE_64;

use crate::arch::{Architecture, Class};
use crate::form::{AccessShape, Slot};
use crate::rule::{FlagLayout, Rule};
use search::{Effort, Kind, Search};
use std::collections::HashMap;
use template::Target;

/// Rules that a chunk may try in addition to those that an earlier one left.
const TRIES_PER_CHUNK: u64 = 1 << 18;
/// Rules that the first chunk may try, and the most that can be left over.
const MAX_TRIES: u64 = 1 << 22;
/// Templates that are remembered for one kind of value.
const REMEMBERED: usize = 6;
/// Templates that are remembered for one kind of value of all opcodes.
const COMMON: usize = 24;
/// Opcode of the templates that are shared by all opcodes.
const EVERY_OPCODE: u64 = u64::MAX;
/// Bonus of a template that has worked for the same opcode.
const PROVEN: u32 = 8;
/// How much sooner rules with one operand are worth a try than those with two.
const CHEAPER: u64 = 16;
/// Samples that a rule has to explain to be remembered before it saves values.
const CONVINCING: usize = 4;
/// Largest cost of a remembered template that makes a search unnecessary.
const SETTLED: u32 = 4;

/// Identifies values that instructions with one opcode compute alike.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
struct Key {
    opcode: u64,
    accesses: u8,
    part: u8,
    index: u8,
}

impl Key {
    /// The key for the same value of any opcode.
    fn common(self) -> Self {
        Self {
            opcode: EVERY_OPCODE,
            ..self
        }
    }
}

#[derive(Clone, Debug, Default)]
struct Experience {
    /// Templates with the number of values that they have saved.
    proven: Vec<(Template, u64)>,
    /// Deep searches that found nothing.
    failures: u32,
}

/// A rule that may compute a value.
#[derive(Clone, Copy, Debug)]
pub struct Proposal {
    pub rule: Rule,
    pub template: Template,
}

/// The values of a form that needs rules.
pub struct Subject<'a> {
    pub hints: &'a Hints,
    pub accesses: &'a [AccessShape],
    pub slots: &'a [Slot],
    pub samples: Samples<'a>,
}

/// Finds rules and remembers which ones worked.
#[derive(Clone)]
pub struct Learner {
    layout: FlagLayout,
    flags: Option<u16>,
    classes: Vec<Class>,
    known: HashMap<Key, Experience>,
    tries: u64,
}

impl Learner {
    pub fn new(architecture: &Architecture) -> Self {
        Self {
            layout: architecture.flag_layout(),
            flags: architecture.flags,
            classes: architecture.classes(),
            known: HashMap::new(),
            tries: MAX_TRIES,
        }
    }

    /// Grants the tries of a new chunk.
    pub fn refill(&mut self) {
        self.tries = (self.tries + TRIES_PER_CHUNK).min(MAX_TRIES);
    }

    fn key(&self, subject: &Subject<'_>, slot: Slot) -> Key {
        let hints = subject.hints;
        let position = |list: &[u16], cell| list.iter().position(|other| *other == cell);
        let (part, index) = match slot {
            Slot::Address { access } => (0, access),
            Slot::Data { access, lane } => (1 + lane, access),
            Slot::Cell(cell) if Some(cell) == self.flags => (20, 0),
            Slot::Cell(cell) => match position(&hints.cells, cell) {
                Some(at) => (21, at as u8),
                None => match position(&hints.vectors, cell) {
                    Some(at) => (22, at as u8),
                    None => (23, cell as u8),
                },
            },
        };
        Key {
            opcode: hints.opcode,
            accesses: subject.accesses.len() as u8,
            part,
            index,
        }
    }

    fn kind(&self, slot: Slot, accesses: &[AccessShape]) -> Kind {
        match slot {
            Slot::Data { access, .. } if !accesses[usize::from(access)].write => Kind::Read,
            Slot::Cell(cell) if Some(cell) == self.flags => Kind::Flags,
            Slot::Cell(cell) if self.classes[usize::from(cell)] == Class::Vector => Kind::Vector,
            _ => Kind::Scalar,
        }
    }

    /// Rules for the value `index` of a form that executed `count` times, the
    /// most promising first.
    pub fn propose(&mut self, subject: &Subject<'_>, index: usize, count: u32) -> Vec<Proposal> {
        let slot = subject.slots[index];
        let mask = match slot {
            Slot::Data { access, lane } => {
                let size = subject.accesses[usize::from(access)].lane_size(usize::from(lane));
                u64::MAX >> (64 - 8 * u32::from(size))
            }
            _ => u64::MAX,
        };
        let target = Target {
            hints: subject.hints,
            slots: &subject.slots[..=index],
            samples: subject.samples,
            cells: self.classes.len(),
            flags: self.flags,
            layout: self.layout,
            mask,
        };
        let key = self.key(subject, slot);
        let mut search = Search::new(target, self.kind(slot, subject.accesses));
        let settled = |search: &Search<'_>| {
            let best = search.found.first();
            best.is_some_and(|best| best.hits == subject.samples.len() && best.cost <= SETTLED)
        };
        for (template, _) in self.known.get(&key).iter().flat_map(|known| &known.proven) {
            search.offer_with_bonus(template, PROVEN);
        }
        if !settled(&search) {
            let common = self.known.get(&key.common());
            for (template, _) in common.iter().flat_map(|known| &known.proven) {
                search.offer(template);
            }
        }
        let experience = self.known.entry(key).or_default();
        if !settled(&search) {
            // Values that resisted before need more executions to be worth it.
            let is_worth = |count: u64| count >> experience.failures.min(40) > 0;
            let effort = if self.tries > 0 && is_worth(count.into()) {
                Effort::Pairs
            } else if self.tries > 0 && is_worth(CHEAPER * u64::from(count)) {
                Effort::Constants
            } else {
                Effort::Copies
            };
            let known = search.found.first().map(|best| best.rule);
            search.run(effort);
            self.tries = self.tries.saturating_sub(search.tried);
            if search.found.first().map(|best| best.rule) == known {
                experience.failures += match effort {
                    Effort::Copies => 0,
                    Effort::Constants => 1,
                    Effort::Pairs => 2,
                };
            }
            // The next form of the same chunk need not search for it again.
            if let Some(best) = search.found.first()
                && best.hits == subject.samples.len()
                && best.hits >= CONVINCING
                && experience.proven.len() < REMEMBERED
                && !experience
                    .proven
                    .iter()
                    .any(|known| known.0 == best.template)
            {
                experience.proven.push((best.template, 0));
            }
        }
        let proposal = |found: &search::Candidate| Proposal {
            rule: found.rule,
            template: found.template,
        };
        search.found.iter().map(proposal).collect()
    }

    /// Remembers that `template` saved `hits` values.
    pub fn reward(&mut self, subject: &Subject<'_>, index: usize, template: &Template, hits: u64) {
        let key = self.key(subject, subject.slots[index]);
        for (key, limit) in [(key, REMEMBERED), (key.common(), COMMON)] {
            let proven = &mut self.known.entry(key).or_default().proven;
            match proven.iter_mut().find(|known| known.0 == *template) {
                Some(known) => known.1 += hits,
                None => proven.push((*template, hits)),
            }
            proven.sort_by_key(|known| std::cmp::Reverse(known.1));
            proven.truncate(limit);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::arch::x86_64::*;
    use crate::form::{Site, slots};
    use crate::rule::{Op, evaluate};

    /// Every cell in its order.
    static CELL_ORDER: [u16; CELLS] = {
        let mut cells = [0; CELLS];
        let mut index = 0;
        while index < CELLS {
            cells[index] = index as u16;
            index += 1;
        }
        cells
    };

    /// All of `count` executions that have every cell.
    fn all(values: &[u64], count: usize) -> Samples<'_> {
        Samples {
            values,
            width: values.len() / count,
            cells: &CELL_ORDER,
            chosen: &[0, 1, 2, 3, 4, 5, 6][..count],
        }
    }

    /// Runs `execute` on changing registers and returns the proposed rules.
    fn learn(
        bytes: &[u8],
        accesses: &[AccessShape],
        cells: &[u16],
        execute: impl Fn(&[u64]) -> Vec<u64>,
    ) -> (Vec<Slot>, Vec<Vec<Proposal>>) {
        let site = Site {
            address: 0x40_0000,
            mode: MODE_64,
            bytes: bytes.to_vec(),
            ..Site::default()
        };
        let architecture = Architecture::x86_64();
        let mut learner = Learner::new(&architecture);
        learner.refill();
        let mut values = Vec::new();
        let mut state = 0x1234_5678_9abc_def1u64;
        for _ in 0..6 {
            let before: Vec<u64> = (0..architecture.cells)
                .map(|_| {
                    state = state.wrapping_mul(0x5851_f42d_4c95_7f2d).wrapping_add(99);
                    state ^ state >> 31
                })
                .collect();
            values.extend_from_slice(&before);
            values.extend(execute(&before));
        }
        let slots = slots(accesses, cells);
        let hints = Hints::of(architecture.isa, &site);
        let subject = Subject {
            hints: &hints,
            accesses,
            slots: &slots,
            samples: all(&values, 6),
        };
        let proposals = (0..slots.len())
            .map(|index| learner.propose(&subject, index, 1000))
            .collect();
        (slots, proposals)
    }

    #[test]
    fn a_load_with_a_scaled_index_is_learned() {
        // mov rax, [rbx+rcx*4+0x10]
        let access = AccessShape {
            write: false,
            size: 8,
        };
        let (_, proposals) = learn(
            &[0x48, 0x8b, 0x44, 0x8b, 0x10],
            &[access],
            &[RAX],
            |cells| {
                let address = cells[3].wrapping_add(cells[1] << 2).wrapping_add(0x10);
                vec![address, address.rotate_left(9), address.rotate_left(9)]
            },
        );
        let address = proposals[0][0].rule;
        assert_eq!((address.op, address.constant), (Op::Add, 0x10));
        assert_eq!((address.x, address.y), (RBX, RCX));
        // The loaded value comes from memory; the register copies it.
        assert!(proposals[1].is_empty());
        assert_eq!(proposals[2][0].rule, Rule::copy(CELLS as u16 + 1, 0));
    }

    #[test]
    fn a_subtraction_and_its_flags_are_learned() {
        // sub ecx, edx
        let (slots, proposals) = learn(&[0x29, 0xd1], &[], &[RCX, RFLAGS], |cells| {
            let flags = Rule {
                op: Op::FlagsSub,
                width: crate::rule::Width::W32,
                x: RCX,
                y: RDX,
                ..Rule::default()
            };
            let old = cells[usize::from(RFLAGS)];
            vec![
                u64::from((cells[1] as u32).wrapping_sub(cells[2] as u32)),
                evaluate(&flags, cells, old, old, FlagLayout::X86),
            ]
        });
        assert_eq!(slots.len(), 2);
        let result = proposals[0][0].rule;
        assert_eq!((result.op, result.x, result.y), (Op::Sub, RCX, RDX));
        assert_eq!(proposals[1][0].rule.op, Op::FlagsSub);
    }

    #[test]
    fn a_learned_template_moves_to_other_registers() {
        let architecture = Architecture::x86_64();
        let mut learner = Learner::new(&architecture);
        let mut propose = |bytes: &[u8], cell: u16, values: &[u64], tries: bool| {
            if tries {
                learner.refill();
            } else {
                learner.tries = 0;
            }
            let site = Site {
                mode: MODE_64,
                bytes: bytes.to_vec(),
                ..Site::default()
            };
            let hints = Hints::of(architecture.isa, &site);
            let slots = slots(&[], &[cell]);
            let subject = Subject {
                hints: &hints,
                accesses: &[],
                slots: &slots,
                samples: all(values, 7),
            };
            let proposals = learner.propose(&subject, 0, 100);
            if let Some(best) = proposals.first() {
                learner.reward(&subject, 0, &best.template, 100);
            }
            proposals
        };
        let sample = |x: usize, y: usize| {
            let mut values = Vec::new();
            for round in 1..8u64 {
                let cells: Vec<u64> = (0..CELLS as u64)
                    .map(|cell| (round * 7919 + cell).wrapping_mul(0x9e37_79b9_7f4a_7c15))
                    .collect();
                values.extend_from_slice(&cells);
                values.push(cells[x] & !cells[y]);
            }
            values
        };
        // xor r/m64, r64 as an opcode that needs the deep search.
        let first = propose(&[0x48, 0x31, 0xd8], RAX, &sample(0, 3), true);
        assert_eq!(first[0].rule.op, Op::AndNot);
        let second = propose(&[0x48, 0x31, 0xca], RDX, &sample(2, 1), false);
        let rule = second[0].rule;
        assert_eq!((rule.op, rule.x, rule.y), (Op::AndNot, RDX, RCX));
    }
}
