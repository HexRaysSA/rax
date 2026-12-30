//! Enumeration of the rules that could compute a value.
//!
//! The order is from cheap and frequent to expensive and rare. A step that
//! finds a convincing rule ends the search.

use super::template::{Constant, PLAIN, Role, Target, Template};
use crate::form::Slot;
use crate::rule::{Extend, Op, Rule, Width};
use crate::wire::{byte_width, zigzag};

/// A rule that reproduces at least half of the samples.
#[derive(Clone, Copy, Debug)]
pub struct Candidate {
    pub template: Template,
    pub rule: Rule,
    pub hits: usize,
    /// Lower is more plausible.
    pub cost: u32,
}

/// Widths of operations that change the flags.
const FLAG_WIDTHS: [Width; 4] = [Width::W64, Width::W32, Width::W16, Width::W8];
/// The operations that most often change the flags.
const COMPARISONS: [Op; 3] = [Op::FlagsSub, Op::FlagsAdd, Op::FlagsAnd];
/// Candidates that are kept.
const KEEP: usize = 4;

/// What kind of value the target is.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    /// The contents of memory, which rules rarely explain.
    Read,
    Scalar,
    Flags,
    Vector,
}

/// The most expensive step that a search may take.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Effort {
    /// Constants and copies of one operand.
    Copies,
    /// Operations with one operand and a constant.
    Constants,
    /// Operations with several operands.
    Pairs,
}

pub struct Search<'a> {
    pub target: Target<'a>,
    pub kind: Kind,
    pub found: Vec<Candidate>,
    /// Rules that were tried.
    pub tried: u64,
}

impl<'a> Search<'a> {
    pub fn new(target: Target<'a>, kind: Kind) -> Self {
        Self {
            target,
            kind,
            found: Vec::new(),
            tried: 0,
        }
    }

    /// Tries a template and keeps its rule if it is among the best.
    pub fn offer(&mut self, template: &Template) {
        self.offer_with_bonus(template, 0);
    }

    /// Like [`Self::offer`], for a template that has worked before.
    pub fn offer_with_bonus(&mut self, template: &Template, bonus: u32) {
        let Some(rule) = self.target.instantiate(template) else {
            return;
        };
        self.tried += 1;
        let Some(hits) = self.target.hits(&rule) else {
            return;
        };
        if self.found.iter().any(|found| found.rule == rule) {
            return;
        }
        let cost = self.cost(template, &rule).saturating_sub(bonus);
        let candidate = Candidate {
            template: *template,
            rule,
            hits,
            cost,
        };
        let order = |candidate: &Candidate| (usize::MAX - candidate.hits, candidate.cost);
        let at = self
            .found
            .partition_point(|found| order(found) <= order(&candidate));
        self.found.insert(at, candidate);
        self.found.truncate(KEEP);
    }

    fn cost(&self, template: &Template, rule: &Rule) -> u32 {
        let role = |role: Role| match role {
            // The first roles are operand fields; the others are implied.
            Role::Cell(at) => 1 + u32::from(at) / 4,
            Role::Vector(at) => 1 + u32::from(at) / 8,
            Role::Access(_) | Role::Produced(_) | Role::Flags => 1,
            Role::Immediate => 0,
        };
        let shape = rule.op.shape();
        let mut cost = match rule.op {
            Op::Const | Op::Add => 0,
            Op::Sub | Op::And | Op::Or | Op::Xor => 1,
            _ => 2,
        };
        cost += u32::from(shape.x) * role(template.x);
        cost += u32::from(shape.y) * role(template.y);
        cost += u32::from(shape.z) * role(template.z);
        cost += u32::from(rule.extend_x != Extend::None);
        if template.constant == Constant::Derived && rule.constant != 0 {
            let known = &self.target.hints.constants;
            cost += match known.contains(&rule.constant) {
                true => 1,
                false => 4 + byte_width(zigzag(rule.constant as i64)) as u32,
            };
        }
        cost
    }

    /// Whether the best rule would hardly be found by chance.
    fn convinced(&self) -> bool {
        let count = self.target.samples.len();
        match self.found.first() {
            Some(best) => best.hits == count && (count >= 4 || best.cost <= 2),
            None => false,
        }
    }

    /// Operands of scalar rules.
    fn scalars(&self) -> Vec<Role> {
        let mut roles = Vec::new();
        let mut seen = Vec::new();
        let accesses = self.target.slots.len() as u8;
        let hints = self.target.hints.cells.len() as u8;
        let candidates = (0..hints)
            .map(Role::Cell)
            .chain((0..accesses).map(Role::Access))
            .chain((0..hints).map(Role::Produced));
        for role in candidates {
            if let Some(index) = self.target.operand(role)
                && !seen.contains(&index)
            {
                seen.push(index);
                roles.push(role);
            }
        }
        roles
    }

    fn vectors(&self) -> Vec<Role> {
        let mut roles = Vec::new();
        let mut seen = Vec::new();
        for role in (0..self.target.hints.vectors.len() as u8).map(Role::Vector) {
            if let Some(index) = self.target.operand(role)
                && !seen.contains(&index)
            {
                seen.push(index);
                roles.push(role);
            }
        }
        roles
    }

    /// Runs the search with the steps that `effort` allows.
    pub fn run(&mut self, effort: Effort) {
        match self.kind {
            Kind::Read => self.offer(&Template {
                constant: Constant::Derived,
                ..Template::new(Op::Const, Width::W64)
            }),
            Kind::Scalar => self.scalar(effort),
            Kind::Flags => self.flags(effort),
            Kind::Vector => self.vector(effort),
        }
    }

    fn widths(&self) -> Vec<Width> {
        match self.target.slot() {
            Slot::Cell(_) => self.target.hints.widths.clone(),
            Slot::Address { .. } => vec![self.target.hints.address],
            // Only the stored bytes are compared.
            Slot::Data { .. } => vec![Width::W64],
        }
    }

    fn scalar(&mut self, effort: Effort) {
        let scalars = self.scalars();
        let widths = &self.widths()[..];
        let derived = |op, width| Template {
            constant: Constant::Derived,
            ..Template::new(op, width)
        };
        self.offer(&derived(Op::Const, Width::W64));
        for x in scalars.iter().copied() {
            for extend_x in Extend::ALL {
                for width in widths.iter().copied() {
                    let base = match width {
                        Width::W64 | Width::W32 | Width::W32Signed => derived(Op::Add, width),
                        _ => Template::new(Op::Add, width),
                    };
                    self.offer(&Template {
                        x,
                        extend_x,
                        ..base
                    });
                }
            }
        }
        for x in self.vectors() {
            for extend_x in [Extend::None, Extend::Zero32] {
                self.offer(&Template {
                    x,
                    extend_x,
                    ..Template::new(Op::Add, Width::W64)
                });
            }
        }
        if self.convinced() || effort == Effort::Copies {
            return;
        }
        let constants = self.target.hints.constants.len() as u8;
        for &width in widths {
            for x in scalars.iter().copied() {
                let base = |op| Template {
                    x,
                    ..Template::new(op, width)
                };
                for constant in (0..constants).map(Constant::Hint) {
                    for op in [
                        Op::And,
                        Op::Or,
                        Op::Xor,
                        Op::Mul,
                        Op::Add,
                        Op::SubReverse,
                        Op::ShiftLeft,
                        Op::ShiftRight,
                        Op::RotateLeft,
                        Op::ShiftRightSigned,
                    ] {
                        let extend_x = narrow(op, width);
                        self.offer(&Template {
                            constant,
                            extend_x,
                            ..base(op)
                        });
                    }
                }
                for op in [Op::SwapBytes, Op::TrailingZeros, Op::LeadingZeros] {
                    self.offer(&base(op));
                }
                for field in 0..self.target.hints.fields.len() as u8 {
                    for op in [Op::Field, Op::FieldSigned, Op::FieldInsert] {
                        self.offer(&Template {
                            constant: Constant::Field(field),
                            ..base(op)
                        });
                    }
                }
            }
        }
        if self.convinced() || effort != Effort::Pairs {
            return;
        }
        let modifiers = self.target.hints.modifiers.len() as u8;
        for &width in widths {
            for x in scalars.iter().copied() {
                for y in scalars.iter().copied() {
                    let base = |op| Template {
                        x,
                        y,
                        ..Template::new(op, width)
                    };
                    for modifier in 0..modifiers {
                        for op in [Op::Add, Op::Sub, Op::And, Op::Or, Op::Xor, Op::AndNot] {
                            self.offer(&Template {
                                modifier,
                                ..base(op)
                            });
                        }
                        if matches!(width, Width::W64 | Width::W32 | Width::W32Signed) {
                            self.offer(&Template {
                                modifier,
                                constant: Constant::Derived,
                                ..base(Op::Add)
                            });
                        }
                    }
                    for op in [
                        Op::Mul,
                        Op::ShiftLeft,
                        Op::ShiftRight,
                        Op::ShiftRightSigned,
                        Op::RotateLeft,
                        Op::RotateRight,
                        Op::AddCarry,
                        Op::SubBorrow,
                        Op::MulHigh,
                        Op::MulHighSigned,
                    ] {
                        let extend_x = narrow(op, width);
                        self.offer(&Template {
                            extend_x,
                            ..base(op)
                        });
                    }
                }
            }
            if self.convinced() {
                return;
            }
        }
        self.rare(&scalars, widths);
    }

    fn divisions(&mut self, scalars: &[Role], widths: &[Width]) {
        let (dividends, z, long) = match self.target.hints.dividend {
            Some((low, high)) => (vec![Role::Cell(low)], Role::Cell(high), 1),
            None => (scalars.to_vec(), Role::Cell(0), 0),
        };
        for &width in widths {
            for x in dividends.iter().copied() {
                for y in scalars.iter().copied() {
                    for op in [
                        Op::Divide,
                        Op::DivideSigned,
                        Op::Remainder,
                        Op::RemainderSigned,
                    ] {
                        self.offer(&Template {
                            x,
                            y,
                            z,
                            constant: Constant::Literal(long),
                            ..Template::new(op, width)
                        });
                    }
                }
            }
        }
    }

    fn rare(&mut self, scalars: &[Role], widths: &[Width]) {
        let conditions = self.target.hints.conditions.len() as u8;
        let fields = self.target.hints.fields.len() as u8;
        for constant in (0..conditions).map(Constant::Condition) {
            for &width in widths {
                self.offer(&Template {
                    constant,
                    ..Template::new(Op::Condition, width)
                });
            }
        }
        self.divisions(scalars, widths);
        for width in widths.iter().copied() {
            if matches!(width, Width::W8 | Width::W8High) {
                continue;
            }
            for x in scalars.iter().copied() {
                for y in scalars.iter().copied() {
                    let base = |op| Template {
                        x,
                        y,
                        ..Template::new(op, width)
                    };
                    for constant in (0..conditions).map(Constant::Condition) {
                        for op in [Op::Select, Op::SelectIncrement] {
                            self.offer(&Template {
                                constant,
                                ..base(op)
                            });
                        }
                    }
                    if width == Width::W16 {
                        continue;
                    }
                    for op in [Op::Less, Op::Below] {
                        self.offer(&base(op));
                    }
                    if fields > 0 {
                        self.offer(&Template {
                            constant: Constant::Field(1),
                            ..base(Op::Extract)
                        });
                        // The accumulator of A64 is the operand field Ra.
                        let z = Role::Cell(3);
                        for op in [Op::MulAdd, Op::MulSub] {
                            self.offer(&Template { z, ..base(op) });
                        }
                    }
                }
            }
        }
        // Products of 32-bit factors.
        for modifier in 0..self.target.hints.modifiers.len() as u8 {
            let extend_x = self.target.hints.modifiers[usize::from(modifier)].0;
            if !matches!(extend_x, Extend::Zero32 | Extend::Sign32) {
                continue;
            }
            for x in scalars.iter().copied() {
                for y in scalars.iter().copied() {
                    for op in [Op::Mul, Op::MulAdd, Op::MulSub] {
                        self.offer(&Template {
                            x,
                            y,
                            z: Role::Cell(3),
                            extend_x,
                            modifier,
                            ..Template::new(op, Width::W64)
                        });
                    }
                }
            }
        }
    }

    fn flags(&mut self, effort: Effort) {
        let scalars = self.scalars();
        self.offer(&Template {
            x: Role::Flags,
            ..Template::new(Op::Add, Width::W64)
        });
        for width in FLAG_WIDTHS {
            for x in scalars.iter().copied() {
                let base = |op| Template {
                    x,
                    ..Template::new(op, width)
                };
                self.offer(&Template {
                    constant: Constant::Literal(u64::MAX),
                    ..base(Op::FlagsAnd)
                });
                if effort != Effort::Copies {
                    self.offer(&base(Op::FlagsIncrement));
                    self.offer(&base(Op::FlagsDecrement));
                }
            }
        }
        if effort == Effort::Copies {
            return;
        }
        let rare = [
            Op::FlagsShiftLeft,
            Op::FlagsShiftRight,
            Op::FlagsShiftRightSigned,
            Op::FlagsRotateLeft,
            Op::FlagsRotateRight,
            Op::FlagsSubBorrow,
            Op::FlagsAddCarry,
            Op::FlagsMul,
            Op::FlagsConditional,
        ];
        let constants = self.target.hints.constants.len() as u8;
        let constants: Vec<Constant> = (0..constants).map(Constant::Hint).collect();
        for ops in [&COMPARISONS[..], &rare[..7]] {
            self.flags_with(&scalars, &constants, ops);
            if self.certain() {
                return;
            }
        }
        if effort != Effort::Pairs {
            return;
        }
        for ops in [&COMPARISONS[..], &rare[..]] {
            self.flags_of_pairs(&scalars, ops);
            if self.certain() {
                return;
            }
        }
    }

    /// Whether many samples have matched. A few samples of a comparison often
    /// agree with a wrong one.
    fn certain(&self) -> bool {
        self.convinced() && self.target.samples.len() >= 6
    }

    fn flags_with(&mut self, scalars: &[Role], constants: &[Constant], ops: &[Op]) {
        for width in FLAG_WIDTHS {
            for x in scalars.iter().copied() {
                for constant in constants.iter().copied() {
                    for op in ops.iter().copied() {
                        self.offer(&Template {
                            x,
                            constant,
                            ..Template::new(op, width)
                        });
                    }
                }
            }
        }
    }

    fn flags_of_pairs(&mut self, scalars: &[Role], ops: &[Op]) {
        let modifiers = self.target.hints.modifiers.len() as u8;
        for width in FLAG_WIDTHS {
            for x in scalars.iter().copied() {
                for y in scalars.iter().copied() {
                    for op in ops.iter().copied() {
                        let constant = match op {
                            Op::FlagsConditional => Constant::Comparison,
                            _ => Constant::Literal(0),
                        };
                        let shifted = COMPARISONS.contains(&op);
                        for modifier in (0..modifiers * u8::from(shifted)).chain([PLAIN]) {
                            self.offer(&Template {
                                x,
                                y,
                                modifier,
                                constant,
                                ..Template::new(op, width)
                            });
                        }
                    }
                }
            }
        }
    }

    fn vector(&mut self, effort: Effort) {
        let vectors = self.vectors();
        let sources: Vec<Role> = vectors.iter().copied().chain(self.scalars()).collect();
        self.offer(&Template {
            constant: Constant::Derived,
            ..Template::new(Op::Const, Width::W64)
        });
        for x in sources.iter().copied() {
            for extend_x in Extend::ALL {
                self.offer(&Template {
                    x,
                    extend_x,
                    ..Template::new(Op::Add, Width::W64)
                });
            }
        }
        if self.convinced() || effort != Effort::Pairs {
            return;
        }
        // Lanes come from vectors and from memory.
        let is_lane = |role: &Role| matches!(role, Role::Vector(_) | Role::Access(_));
        let (lanes, others): (Vec<Role>, Vec<Role>) = sources.into_iter().partition(is_lane);
        for other in others {
            for lane in lanes.iter().copied() {
                for (x, y) in [(other, lane), (lane, other)] {
                    for halves in 0..4 {
                        self.offer(&Template {
                            x,
                            y,
                            constant: Constant::Literal(halves),
                            ..Template::new(Op::Halves, Width::W64)
                        });
                    }
                }
            }
        }
        for x in lanes.iter().copied() {
            for y in lanes.iter().copied() {
                let base = |op| Template {
                    x,
                    y,
                    ..Template::new(op, Width::W64)
                };
                for op in [
                    Op::AddDouble,
                    Op::MulDouble,
                    Op::SubDouble,
                    Op::DivDouble,
                    Op::Xor,
                    Op::And,
                    Op::Or,
                    Op::AndNot,
                    Op::AddSingles,
                    Op::MulSingles,
                    Op::SubSingles,
                    Op::Add,
                    Op::Sub,
                    Op::AddHalves,
                ] {
                    self.offer(&base(op));
                }
                for halves in 0..4 {
                    self.offer(&Template {
                        constant: Constant::Literal(halves),
                        ..base(Op::Halves)
                    });
                }
            }
        }
        if self.convinced() {
            return;
        }
        for x in lanes.iter().copied() {
            for y in lanes.iter().copied() {
                for z in lanes.iter().copied() {
                    for signs in 0..4 {
                        self.offer(&Template {
                            x,
                            y,
                            z,
                            constant: Constant::Literal(signs),
                            ..Template::new(Op::FusedDouble, Width::W64)
                        });
                    }
                }
            }
        }
    }
}

/// Right shifts of narrow registers see only their own bits.
fn narrow(op: Op, width: Width) -> Extend {
    match (op, width) {
        (Op::ShiftRight, Width::W32 | Width::W32Signed) => Extend::Zero32,
        (Op::ShiftRight, Width::W16) => Extend::Zero16,
        (Op::ShiftRight, Width::W8) => Extend::Zero8,
        (Op::ShiftRightSigned, Width::W32 | Width::W32Signed) => Extend::Sign32,
        (Op::ShiftRightSigned, Width::W16) => Extend::Sign16,
        (Op::ShiftRightSigned, Width::W8) => Extend::Sign8,
        _ => Extend::None,
    }
}
