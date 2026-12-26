//! Addresses as sums of the register values at the start of an iteration.

use std::collections::HashMap;

use super::super::analysis::{Guest, guest_register};
use crate::ir::ops::OpKind;
use crate::ir::types::{Address, OpWidth, ShiftOp, SrcOperand, VReg, VirtualId};

/// Number of integer registers whose values are followed.
const REGISTERS: usize = 32;

/// `sum of coefficient * register + c` modulo 2^64. The registers have their
/// values from the start of the iteration, and `c` lies between `low` and
/// `high` depending on the path.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct Form {
    /// Registers in increasing order with coefficients other than 0.
    pub terms: Vec<(usize, i64)>,
    pub low: i64,
    pub high: i64,
}

impl Form {
    fn constant(value: i64) -> Self {
        Self {
            terms: Vec::new(),
            low: value,
            high: value,
        }
    }

    fn register(n: usize) -> Self {
        Self {
            terms: vec![(n, 1)],
            low: 0,
            high: 0,
        }
    }

    /// The distance from the start of the iteration when the value is register
    /// `n` plus a constant.
    pub fn distance_from(&self, n: usize) -> Option<(i64, i64)> {
        (self.terms == [(n, 1)]).then_some((self.low, self.high))
    }

    fn add(&self, other: &Self) -> Option<Self> {
        let mut terms = self.terms.clone();
        for &(n, coefficient) in &other.terms {
            match terms.binary_search_by_key(&n, |&(n, _)| n) {
                Ok(index) => terms[index].1 = terms[index].1.checked_add(coefficient)?,
                Err(index) => terms.insert(index, (n, coefficient)),
            }
        }
        terms.retain(|&(_, coefficient)| coefficient != 0);
        Some(Self {
            terms,
            low: self.low.checked_add(other.low)?,
            high: self.high.checked_add(other.high)?,
        })
    }

    fn times(&self, factor: i64) -> Option<Self> {
        let mut terms = self.terms.clone();
        for (_, coefficient) in &mut terms {
            *coefficient = coefficient.checked_mul(factor)?;
        }
        let ends = [
            self.low.checked_mul(factor)?,
            self.high.checked_mul(factor)?,
        ];
        Some(Self {
            terms,
            low: ends[0].min(ends[1]),
            high: ends[0].max(ends[1]),
        })
    }

    /// The form of a value that is one or the other.
    fn either(&self, other: &Self) -> Option<Self> {
        (self.terms == other.terms).then(|| Self {
            terms: self.terms.clone(),
            low: self.low.min(other.low),
            high: self.high.max(other.high),
        })
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum Name {
    Integer(usize),
    Virtual(VirtualId),
}

fn name(reg: VReg) -> Option<Name> {
    match reg {
        VReg::Virtual(id) => Some(Name::Virtual(id)),
        _ => match guest_register(reg) {
            Some(Guest::Int(n)) if n < REGISTERS => Some(Name::Integer(n)),
            _ => None,
        },
    }
}

/// Register values at one point of an iteration.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(super) struct Values {
    /// Registers written in the iteration, with `None` for a value that has no
    /// form.
    written: HashMap<Name, Option<Form>>,
}

impl Values {
    pub fn read(&self, reg: VReg) -> Option<Form> {
        if let VReg::Imm(value) = reg {
            return Some(Form::constant(value));
        }
        match guest_register(reg) {
            Some(Guest::Zero) => return Some(Form::constant(0)),
            Some(Guest::Constant(value)) => return Some(Form::constant(value as i64)),
            _ => {}
        }
        let name = name(reg)?;
        match (self.written.get(&name), name) {
            (Some(value), _) => value.clone(),
            (None, Name::Integer(n)) => Some(Form::register(n)),
            (None, Name::Virtual(_)) => None,
        }
    }

    fn operand(&self, source: &SrcOperand) -> Option<Form> {
        match *source {
            SrcOperand::Reg(reg) => self.read(reg),
            SrcOperand::Imm(value) | SrcOperand::Imm64(value) => Some(Form::constant(value)),
            SrcOperand::Shifted {
                reg,
                shift: ShiftOp::Lsl,
                amount: amount @ 0..=3,
            } => self.read(reg)?.times(1 << amount),
            _ => None,
        }
    }

    pub fn address(&self, address: &Address) -> Option<Form> {
        match *address {
            Address::Direct(base) => self.read(base),
            Address::BaseOffset { base, offset, .. } => {
                self.read(base)?.add(&Form::constant(offset))
            }
            Address::BaseIndexScale {
                base,
                index,
                scale,
                disp,
                ..
            } => {
                let index = self.read(index)?.times(i64::from(scale))?;
                let sum = match base {
                    Some(base) => index.add(&self.read(base)?)?,
                    None => index,
                };
                sum.add(&Form::constant(i64::from(disp)))
            }
            _ => None,
        }
    }

    /// Apply the register writes of an operation.
    pub fn step(&mut self, kind: &OpKind) {
        let result = match kind {
            OpKind::Mov {
                dst,
                src,
                width: OpWidth::W64,
            } => Some((*dst, self.operand(src))),
            OpKind::Add {
                dst,
                src1,
                src2,
                width: OpWidth::W64,
                ..
            } => {
                let sum = self
                    .read(*src1)
                    .zip(self.operand(src2))
                    .and_then(|(a, b)| a.add(&b));
                Some((*dst, sum))
            }
            OpKind::Sub {
                dst,
                src1,
                src2,
                width: OpWidth::W64,
                ..
            } => {
                let difference = self
                    .read(*src1)
                    .zip(self.operand(src2))
                    .and_then(|(a, b)| a.add(&b.times(-1)?));
                Some((*dst, difference))
            }
            OpKind::Shl {
                dst,
                src,
                amount: SrcOperand::Imm(amount @ 0..=3) | SrcOperand::Imm64(amount @ 0..=3),
                width: OpWidth::W64,
                ..
            } => Some((*dst, self.read(*src).and_then(|v| v.times(1 << amount)))),
            _ => None,
        };
        for reg in kind.dests() {
            if let Some(name) = name(reg) {
                self.written.insert(name, None);
            }
        }
        if let Some((dst, value)) = result
            && let Some(name) = name(dst)
        {
            self.written.insert(name, value);
        }
    }

    /// Keep what holds on two paths.
    pub fn meet(&mut self, other: &Self) {
        let names: Vec<Name> = self
            .written
            .keys()
            .chain(other.written.keys())
            .copied()
            .collect();
        for name in names {
            let read = |values: &Self| match (values.written.get(&name), name) {
                (Some(value), _) => value.clone(),
                (None, Name::Integer(n)) => Some(Form::register(n)),
                (None, Name::Virtual(_)) => None,
            };
            let merged = read(self).zip(read(other)).and_then(|(a, b)| a.either(&b));
            self.written.insert(name, merged);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ir::flags::FlagUpdate;
    use crate::ir::types::{ArchReg, DispSize, RiscVReg};

    fn x(n: u8) -> VReg {
        VReg::Arch(ArchReg::RiscV(RiscVReg::X(n)))
    }

    fn add(dst: VReg, src1: VReg, src2: SrcOperand, width: OpWidth) -> OpKind {
        OpKind::Add {
            dst,
            src1,
            src2,
            width,
            flags: FlagUpdate::None,
        }
    }

    #[test]
    fn additions_and_shifts_keep_the_registers_of_the_start() {
        let mut values = Values::default();
        let temporary = VReg::Virtual(VirtualId(1));
        for kind in [
            add(x(5), x(5), SrcOperand::Imm(8), OpWidth::W64),
            OpKind::Shl {
                dst: temporary,
                src: x(6),
                amount: SrcOperand::Imm(2),
                width: OpWidth::W64,
                flags: FlagUpdate::None,
            },
            add(x(7), x(5), SrcOperand::Reg(temporary), OpWidth::W64),
            add(x(6), x(6), SrcOperand::Imm(-1), OpWidth::W64),
        ] {
            values.step(&kind);
        }
        let address = Address::BaseIndexScale {
            base: Some(x(7)),
            index: x(6),
            scale: 2,
            disp: 3,
            disp_size: DispSize::Auto,
        };
        // x5 + 8 + 4 * x6 + 2 * (x6 - 1) + 3
        assert_eq!(
            values.address(&address),
            Some(Form {
                terms: vec![(5, 1), (6, 6)],
                low: 9,
                high: 9,
            })
        );
        let moved = values.read(x(6)).unwrap();
        assert_eq!(moved.distance_from(6), Some((-1, -1)));
        assert_eq!(moved.distance_from(5), None);
    }

    #[test]
    fn other_operations_and_widths_have_no_form() {
        let mut values = Values::default();
        values.step(&add(x(5), x(5), SrcOperand::Imm(1), OpWidth::W32));
        assert_eq!(values.read(x(5)), None);
        values.step(&OpKind::Not {
            dst: x(6),
            src: x(6),
            width: OpWidth::W64,
        });
        assert_eq!(values.read(x(6)), None);
        // A known value replaces it.
        values.step(&OpKind::Mov {
            dst: x(6),
            src: SrcOperand::Reg(x(7)),
            width: OpWidth::W64,
        });
        assert_eq!(values.read(x(6)), Some(Form::register(7)));
    }

    #[test]
    fn paths_that_meet_keep_the_range_of_their_constants() {
        let before = Values::default();
        let mut moved = before.clone();
        moved.step(&add(x(5), x(5), SrcOperand::Imm(4), OpWidth::W64));
        moved.step(&add(x(6), x(7), SrcOperand::Imm(4), OpWidth::W64));
        moved.meet(&before);
        assert_eq!(moved.read(x(5)).unwrap().distance_from(5), Some((0, 4)));
        assert_eq!(moved.read(x(6)), None);
    }
}
