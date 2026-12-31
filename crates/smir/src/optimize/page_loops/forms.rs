//! Addresses as sums of the register values at the start of an iteration.

use crate::hash::FastHashMap;
use crate::ir::ops::{ArmWriteback, OpKind, SmirOp};
use crate::ir::types::{Address, ArchReg, ExtendOp, OpWidth, RiscVReg, ShiftOp, SrcOperand, VReg};
use crate::optimize::analysis::registers::holds_plain_value;
use crate::optimize::local::facts::Facts;
use crate::optimize::local::guest::Guest;
use crate::optimize::local::known_bits::KnownBits;

/// Largest value of a register without a form that counts as a range.
const MAX_RANGE: u64 = 1 << 20;

/// `sum of coefficient * register + c` modulo 2^64. The registers have their
/// values from the start of the iteration. `c` lies between `low` and `high`: it
/// depends on the path, or on bits of a value that nothing else is known about.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct Form {
    /// Registers in the order of their first use, with coefficients other than 0.
    pub terms: Vec<(VReg, i64)>,
    pub low: i64,
    pub high: i64,
}

impl Form {
    fn constant(value: i64) -> Self {
        Self::range(value, value)
    }

    fn range(low: i64, high: i64) -> Self {
        Self {
            terms: Vec::new(),
            low,
            high,
        }
    }

    pub(super) fn register(register: VReg) -> Self {
        Self {
            terms: vec![(register, 1)],
            low: 0,
            high: 0,
        }
    }

    /// The distance from the start of the iteration when the value is
    /// `register` plus a constant.
    pub(super) fn distance_from(&self, register: VReg) -> Option<(i64, i64)> {
        (self.terms == [(register, 1)]).then_some((self.low, self.high))
    }

    /// Whether every value lies between `low` and `high`.
    fn is_within(&self, low: i64, high: i64) -> bool {
        self.terms.is_empty() && self.low >= low && self.high <= high
    }

    fn add(&self, other: &Self) -> Option<Self> {
        let mut terms = self.terms.clone();
        for &(register, coefficient) in &other.terms {
            match terms.iter_mut().find(|(known, _)| *known == register) {
                Some((_, sum)) => *sum = sum.checked_add(coefficient)?,
                None => terms.push((register, coefficient)),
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
        let same = self.has_terms(&other.terms);
        same.then(|| Self {
            terms: self.terms.clone(),
            low: self.low.min(other.low),
            high: self.high.max(other.high),
        })
    }

    fn has_terms(&self, terms: &[(VReg, i64)]) -> bool {
        self.terms.len() == terms.len() && self.terms.iter().all(|term| terms.contains(term))
    }
}

/// Register values at one point of an iteration.
#[derive(Clone, Debug, Default)]
pub(super) struct Values {
    /// Registers written in the iteration, with `None` for a value that has no
    /// form.
    written: FastHashMap<VReg, Option<Form>>,
}

impl Values {
    pub(super) fn read(&self, register: VReg) -> Option<Form> {
        match register {
            VReg::Imm(value) => return Some(Form::constant(value)),
            VReg::Arch(ArchReg::RiscV(RiscVReg::X(0))) => return Some(Form::constant(0)),
            _ => {}
        }
        if !holds_plain_value(register) {
            return None;
        }
        match (self.written.get(&register), register) {
            (Some(value), _) => value.clone(),
            (None, VReg::Virtual(_)) => None,
            (None, _) => Some(Form::register(register)),
        }
    }

    /// Whether an operation up to this point writes `register`.
    pub(super) fn writes(&self, register: VReg) -> bool {
        self.written.contains_key(&register)
    }

    /// Give `facts`, which know nothing, the bits that follow from the values.
    pub(super) fn tell(&self, facts: &mut Facts) {
        for (&register, value) in &self.written {
            if let Some(form) = value
                && form.is_within(0, i64::MAX)
            {
                let bits = u64::BITS - form.high.leading_zeros();
                facts.assume(register, KnownBits::below(bits));
            }
        }
    }

    fn operand(&self, source: &SrcOperand) -> Option<Form> {
        match *source {
            SrcOperand::Reg(reg) => self.read(reg),
            SrcOperand::Imm(value) | SrcOperand::Imm64(value) => Some(Form::constant(value)),
            SrcOperand::Shifted {
                reg,
                shift: ShiftOp::Lsl,
                amount: amount @ 0..=16,
            } => self.read(reg)?.times(1 << amount),
            SrcOperand::Extended { reg, extend, shift } => {
                let value = self.read(reg)?;
                let is_unchanged = match extend {
                    ExtendOp::Uxtb => value.is_within(0, u8::MAX.into()),
                    ExtendOp::Uxth => value.is_within(0, u16::MAX.into()),
                    ExtendOp::Uxtw => value.is_within(0, u32::MAX.into()),
                    ExtendOp::Sxtb => value.is_within(i8::MIN.into(), i8::MAX.into()),
                    ExtendOp::Sxth => value.is_within(i16::MIN.into(), i16::MAX.into()),
                    ExtendOp::Sxtw => value.is_within(i32::MIN.into(), i32::MAX.into()),
                    ExtendOp::Uxtx | ExtendOp::Sxtx => true,
                };
                if !is_unchanged || shift > 16 {
                    return None;
                }
                value.times(1 << shift)
            }
            _ => None,
        }
    }

    pub(super) fn address(&self, address: &Address) -> Option<Form> {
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
                    Some(base) => self.read(base)?.add(&index)?,
                    None => index,
                };
                sum.add(&Form::constant(i64::from(disp)))
            }
            Address::Absolute(address) => Some(Form::constant(address as i64)),
            Address::PcRel {
                offset,
                base: Some(base),
                ..
            } => Some(Form::constant(base.wrapping_add_signed(offset) as i64)),
            _ => None,
        }
    }

    /// The register that `kind` writes, the width of the operation, and the sum
    /// that is the result if it does not wrap at that width.
    fn result(&self, kind: &OpKind) -> Option<(VReg, OpWidth, Form)> {
        let sum = |a: &VReg, b: &SrcOperand, factor: i64| {
            let (a, b) = (self.read(*a)?, self.operand(b)?);
            a.add(&b.times(factor)?)
        };
        Some(match kind {
            OpKind::Mov { dst, src, width } => (*dst, *width, self.operand(src)?),
            OpKind::Add {
                dst,
                src1,
                src2,
                width,
                ..
            } => (*dst, *width, sum(src1, src2, 1)?),
            OpKind::Sub {
                dst,
                src1,
                src2,
                width,
                ..
            } => (*dst, *width, sum(src1, src2, -1)?),
            OpKind::Inc {
                dst, src, width, ..
            } => (*dst, *width, sum(src, &SrcOperand::Imm(1), 1)?),
            OpKind::Dec {
                dst, src, width, ..
            } => (*dst, *width, sum(src, &SrcOperand::Imm(1), -1)?),
            OpKind::Shl {
                dst,
                src,
                amount: SrcOperand::Imm(amount @ 0..=16) | SrcOperand::Imm64(amount @ 0..=16),
                width,
                ..
            } => (*dst, *width, self.read(*src)?.times(1 << amount)?),
            OpKind::Lea { dst, addr } => (*dst, OpWidth::W64, self.address(addr)?),
            OpKind::X86Lea { dst, addr, width } => (*dst, *width, self.address(addr)?),
            OpKind::ArmHostAccess(access) => {
                let ArmWriteback { register, amount } = access.writeback.as_ref()?;
                let writes = access.destinations().into_iter();
                if writes.filter(|written| written == register).count() != 1 {
                    return None;
                }
                (*register, OpWidth::W64, sum(register, amount, 1)?)
            }
            _ => return None,
        })
    }

    /// Apply the register writes of an operation. `facts` are those of the same
    /// position in its block.
    pub(super) fn step(&mut self, op: &SmirOp, facts: &mut Facts, guest: Guest) {
        let result = self.result(&op.kind);
        facts.record(op, guest, false);
        for register in op.kind.dests() {
            if !holds_plain_value(register) {
                continue;
            }
            let known = facts.known(register);
            let range = (known.max() <= MAX_RANGE)
                .then(|| Form::range(known.min() as i64, known.max() as i64));
            self.written.insert(register, range);
        }
        if let Some((dst, width, form)) = result
            && holds_plain_value(dst)
        {
            let is_exact = match width {
                OpWidth::W64 => true,
                OpWidth::W32 => form.is_within(0, u32::MAX.into()),
                _ => false,
            };
            if is_exact {
                self.written.insert(dst, Some(form));
            }
        }
    }

    /// Keep what holds on two paths.
    pub(super) fn meet(&mut self, other: &Self) {
        let registers: Vec<VReg> = self
            .written
            .keys()
            .chain(other.written.keys())
            .copied()
            .collect();
        for register in registers {
            let merged = self
                .read(register)
                .zip(other.read(register))
                .and_then(|(a, b)| a.either(&b));
            self.written.insert(register, merged);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ir::flags::FlagUpdate;
    use crate::ir::types::{ArmReg, DispSize, MemWidth, OpId, SignExtend, VirtualId, X86Reg};

    fn x(n: u8) -> VReg {
        VReg::Arch(ArchReg::Arm(ArmReg::X(n)))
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

    /// The values behind `kinds`.
    fn after(kinds: impl IntoIterator<Item = OpKind>) -> Values {
        let mut values = Values::default();
        apply(&mut values, kinds, Guest::Arm);
        values
    }

    fn apply(values: &mut Values, kinds: impl IntoIterator<Item = OpKind>, guest: Guest) {
        let mut facts = Facts::default();
        values.tell(&mut facts);
        for kind in kinds {
            values.step(&SmirOp::new(OpId(0), 0, kind), &mut facts, guest);
        }
    }

    #[test]
    fn additions_and_shifts_keep_the_registers_of_the_start() {
        let temporary = VReg::Virtual(VirtualId(1));
        let values = after([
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
        ]);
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
                terms: vec![(x(5), 1), (x(6), 6)],
                low: 9,
                high: 9,
            })
        );
        let moved = values.read(x(6)).unwrap();
        assert_eq!(moved.distance_from(x(6)), Some((-1, -1)));
        assert_eq!(moved.distance_from(x(5)), None);
    }

    #[test]
    fn other_operations_and_widths_have_no_form() {
        let mut values = after([
            add(x(5), x(5), SrcOperand::Imm(1), OpWidth::W32),
            OpKind::Not {
                dst: x(6),
                src: x(6),
                width: OpWidth::W64,
            },
        ]);
        assert_eq!(values.read(x(5)), None);
        assert_eq!(values.read(x(6)), None);
        // A known value replaces it.
        let copy = OpKind::Mov {
            dst: x(6),
            src: SrcOperand::Reg(x(7)),
            width: OpWidth::W64,
        };
        apply(&mut values, [copy], Guest::Arm);
        assert_eq!(values.read(x(6)), Some(Form::register(x(7))));
    }

    #[test]
    fn paths_that_meet_keep_the_range_of_their_constants() {
        let before = Values::default();
        let mut moved = after([
            add(x(5), x(5), SrcOperand::Imm(4), OpWidth::W64),
            add(x(6), x(7), SrcOperand::Imm(4), OpWidth::W64),
        ]);
        moved.meet(&before);
        assert_eq!(moved.read(x(5)).unwrap().distance_from(x(5)), Some((0, 4)));
        assert_eq!(moved.read(x(6)), None);
    }

    /// An index that lies in a table: `table[(sum ^ byte) & 0xff]`.
    #[test]
    fn a_masked_value_has_a_range() {
        let kinds = [
            OpKind::Load {
                dst: x(1),
                addr: Address::Direct(x(9)),
                width: MemWidth::B1,
                sign: SignExtend::Zero,
            },
            OpKind::Xor {
                dst: x(2),
                src1: x(1),
                src2: SrcOperand::Reg(x(3)),
                width: OpWidth::W32,
                flags: FlagUpdate::None,
            },
            OpKind::And {
                dst: x(4),
                src1: x(2),
                src2: SrcOperand::Imm(0xff),
                width: OpWidth::W64,
                flags: FlagUpdate::None,
            },
        ];
        let mut values = after(kinds);
        assert_eq!(values.read(x(1)), Some(Form::range(0, 255)));
        assert_eq!(values.read(x(2)), None);
        let entry = Address::BaseIndexScale {
            base: Some(x(8)),
            index: x(4),
            scale: 4,
            disp: 0,
            disp_size: DispSize::Auto,
        };
        let expected = Form {
            terms: vec![(x(8), 1)],
            low: 0,
            high: 1020,
        };
        assert_eq!(values.address(&entry), Some(expected.clone()));
        // The next block knows it as well: its first operation adds 1, which
        // does not wrap at 32 bits.
        apply(
            &mut values,
            [
                add(x(4), x(4), SrcOperand::Imm(1), OpWidth::W32),
                OpKind::Shr {
                    dst: x(5),
                    src: x(1),
                    amount: SrcOperand::Imm(4),
                    width: OpWidth::W64,
                    flags: FlagUpdate::None,
                },
            ],
            Guest::Arm,
        );
        assert_eq!(values.read(x(4)), Some(Form::range(1, 256)));
        assert_eq!(values.read(x(5)), Some(Form::range(0, 15)));
        // The extension of an index register does not change it.
        let extended = SrcOperand::Extended {
            reg: x(5),
            extend: ExtendOp::Uxtw,
            shift: 3,
        };
        assert_eq!(values.operand(&extended), Some(Form::range(0, 120)));
        let extended = SrcOperand::Extended {
            reg: x(6),
            extend: ExtendOp::Uxtw,
            shift: 3,
        };
        assert_eq!(values.operand(&extended), None);
    }

    /// A byte register of an x86 guest keeps the upper bits of the full one.
    #[test]
    fn a_partial_write_has_the_range_of_the_whole_register() {
        let [rdi, rax] = [X86Reg::Rdi, X86Reg::Rax].map(|reg| VReg::Arch(ArchReg::X86(reg)));
        let mix = |width| OpKind::Xor {
            dst: rdi,
            src1: rdi,
            src2: SrcOperand::Reg(rax),
            width,
            flags: FlagUpdate::None,
        };
        let mask = OpKind::And {
            dst: rdi,
            src1: rdi,
            src2: SrcOperand::Imm(0xfff),
            width: OpWidth::W32,
            flags: FlagUpdate::None,
        };
        let mut values = Values::default();
        apply(&mut values, [mix(OpWidth::W8)], Guest::X86);
        assert_eq!(values.read(rdi), None);
        apply(&mut values, [mask, mix(OpWidth::W8)], Guest::X86);
        assert_eq!(values.read(rdi), Some(Form::range(0, 0xfff)));
    }
}
