//! Rules in terms of operand roles, which carry over between instructions.

use super::hints::Hints;
use crate::form::Slot;
use crate::rule::{Extend, FlagLayout, IMMEDIATE, Op, Rule, Shift, Width, evaluate};

/// Where an operand comes from.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Role {
    /// Position in [`Hints::cells`].
    Cell(u8),
    /// Position in [`Hints::vectors`].
    Vector(u8),
    /// Position among the address and data values of the form.
    Access(u8),
    /// New value of the cell at a position in [`Hints::cells`].
    Produced(u8),
    /// The status flags before the instruction.
    Flags,
    /// The constant of the rule.
    Immediate,
}

/// Where the constant of a rule comes from.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Constant {
    /// The value that makes the first sample match.
    Derived,
    Literal(u64),
    /// Position in [`Hints::constants`].
    Hint(u8),
    /// Position in [`Hints::fields`].
    Field(u8),
    /// Position in [`Hints::conditions`].
    Condition(u8),
    /// [`Hints::comparison`].
    Comparison,
}

/// Position in [`Hints::modifiers`] of an operand that is used as it is.
pub const PLAIN: u8 = u8::MAX;

/// A rule without its cells and constants.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Template {
    pub op: Op,
    pub width: Width,
    pub x: Role,
    pub extend_x: Extend,
    pub y: Role,
    pub modifier: u8,
    pub z: Role,
    pub constant: Constant,
}

impl Template {
    pub fn new(op: Op, width: Width) -> Self {
        Self {
            op,
            width,
            x: Role::Cell(0),
            extend_x: Extend::None,
            y: Role::Immediate,
            modifier: PLAIN,
            z: Role::Cell(0),
            constant: Constant::Literal(0),
        }
    }
}

/// Executions of one form. Each has cells before the instruction, then the
/// values of the form.
#[derive(Clone, Copy, Debug)]
pub struct Samples<'a> {
    pub values: &'a [u64],
    /// Values of each execution.
    pub width: usize,
    /// The cells that every execution has. Rules can use no others, so that the
    /// hints, the flags and the changed cells have to be among them.
    pub cells: &'a [u16],
    /// The executions to look at.
    pub chosen: &'a [u32],
}

impl<'a> Samples<'a> {
    pub fn len(&self) -> usize {
        self.chosen.len()
    }

    pub fn iter(&self) -> impl Iterator<Item = &'a [u64]> {
        let Self { values, width, .. } = *self;
        let chosen = self.chosen.iter();
        chosen.map(move |at| &values[*at as usize * width..][..width])
    }

    /// The place of a cell in each execution.
    fn place(&self, cell: u16) -> usize {
        let place = self.cells.iter().position(|other| *other == cell);
        place.expect("the samples have every cell that a rule can use")
    }
}

/// The value for which a rule is needed.
pub struct Target<'a> {
    pub hints: &'a Hints,
    /// Values of the form in their order, up to and including the target.
    pub slots: &'a [Slot],
    pub samples: Samples<'a>,
    /// Number of register cells.
    pub cells: usize,
    pub flags: Option<u16>,
    pub layout: FlagLayout,
    /// Bits of the value that exist.
    pub mask: u64,
}

impl Target<'_> {
    pub fn slot(&self) -> Slot {
        self.slots[self.slots.len() - 1]
    }

    /// The place of the target in a sample.
    fn index(&self) -> usize {
        self.samples.cells.len() + self.slots.len() - 1
    }

    /// The same rule with the places in a sample as operands.
    fn placed(&self, rule: &Rule) -> Rule {
        let values = self.samples.cells.len();
        rule.moved(
            |operand| match usize::from(operand).checked_sub(self.cells) {
                Some(value) => (values + value) as u16,
                None => self.samples.place(operand) as u16,
            },
        )
    }

    /// Operand index of a role, if this form has it before the target.
    pub fn operand(&self, role: Role) -> Option<u16> {
        let limit = self.cells as u16;
        let cell = |list: &[u16], at: u8| {
            let cell = list.get(usize::from(at)).copied();
            cell.filter(|cell| *cell < limit)
        };
        match role {
            Role::Immediate => Some(IMMEDIATE),
            Role::Flags => self.flags,
            Role::Cell(at) => cell(&self.hints.cells, at),
            Role::Vector(at) => cell(&self.hints.vectors, at),
            Role::Access(at) => {
                let at = usize::from(at);
                let earlier = &self.slots[..self.slots.len() - 1];
                match earlier.get(at)? {
                    Slot::Cell(_) => None,
                    _ => Some((self.cells + at) as u16),
                }
            }
            Role::Produced(at) => {
                let wanted = Slot::Cell(cell(&self.hints.cells, at)?);
                let earlier = &self.slots[..self.slots.len() - 1];
                let at = earlier.iter().position(|slot| *slot == wanted)?;
                Some((self.cells + at) as u16)
            }
        }
    }

    /// Computes a rule for samples.
    fn evaluator(&self, rule: &Rule) -> impl Fn(&[u64]) -> u64 {
        let (rule, index, layout) = (self.placed(rule), self.index(), self.layout);
        let old = match self.slot() {
            Slot::Cell(cell) if rule.reads_old() => Some(self.samples.place(cell)),
            _ => None,
        };
        let flags = self.flags.filter(|_| rule.reads_flags());
        let flags = flags.map(|cell| self.samples.place(cell));
        move |sample| {
            let old = old.map_or(0, |at| sample[at]);
            let flags = flags.map_or(0, |at| sample[at]);
            evaluate(&rule, &sample[..index], old, flags, layout)
        }
    }

    /// The rule that a template stands for in this form.
    pub fn instantiate(&self, template: &Template) -> Option<Rule> {
        let shape = template.op.shape();
        let (extend_y, shift_y) = match template.modifier {
            PLAIN => (Extend::None, Shift::default()),
            at => *self.hints.modifiers.get(usize::from(at))?,
        };
        let mut rule = Rule {
            op: template.op,
            width: template.width,
            extend_x: template.extend_x,
            ..Rule::default()
        };
        if shape.x {
            rule.x = self.operand(template.x)?;
        }
        if shape.y {
            rule.y = self.operand(template.y)?;
            if rule.y != IMMEDIATE {
                rule.extend_y = extend_y;
                rule.shift_y = shift_y;
            }
        }
        if shape.z {
            rule.z = self.operand(template.z)?;
        }
        rule.constant = match template.constant {
            Constant::Literal(value) => value,
            Constant::Hint(at) => *self.hints.constants.get(usize::from(at))?,
            Constant::Field(at) => *self.hints.fields.get(usize::from(at))?,
            Constant::Condition(at) => (*self.hints.conditions.get(usize::from(at))?).into(),
            Constant::Comparison => self.hints.comparison?,
            Constant::Derived => self.derive(&rule)?,
        };
        Some(rule)
    }

    /// The constant that makes `rule` match the first sample.
    fn derive(&self, rule: &Rule) -> Option<u64> {
        let sample = self.samples.iter().next()?;
        let wanted = sample[self.index()];
        if rule.op == Op::Const {
            return Some(wanted);
        }
        let wide = Rule {
            width: Width::W64,
            constant: 0,
            ..*rule
        };
        let missing = wanted.wrapping_sub(self.evaluator(&wide)(sample));
        Some(match rule.width {
            Width::W64 => missing,
            // Short constants for both directions.
            Width::W32 => missing as i32 as u64,
            _ => return None,
        })
    }

    /// Samples that `rule` reproduces, or `None` when it fails most of them or
    /// the first two.
    pub fn hits(&self, rule: &Rule) -> Option<usize> {
        let count = self.samples.len();
        let limit = count / 2;
        let mut missed = 0;
        let (value, target) = (self.evaluator(rule), self.index());
        for (index, sample) in self.samples.iter().enumerate() {
            let same = (value(sample) ^ sample[target]) & self.mask == 0;
            if !same {
                missed += 1;
                if missed > limit || (index == 1 && missed == 2) {
                    return None;
                }
            }
        }
        Some(count - missed)
    }
}
