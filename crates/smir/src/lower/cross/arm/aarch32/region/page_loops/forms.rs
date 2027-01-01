//! Values of core registers as sums of those at the start of an iteration.
//!
//! All sums are modulo 2^32, like the addresses of the guest.

use super::super::op::{
    Address, AluKind, Dest, ExtendKind, Index, Insn, LoadKind, Offset, Op, Operand2, ShiftKind,
    Value,
};

/// The largest known difference between two values of one [`Form`].
const MOST_SPREAD: u32 = 4095;
/// The grain of a value that is known exactly.
const EXACT: u32 = 1 << 31;

/// Multiples of R0-R14.
pub(in super::super) type Factors = [u32; 15];

/// A sum of registers, plus `low`, plus a multiple of `grain` that is not above
/// `spread`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Form {
    pub factors: Factors,
    pub low: u32,
    pub spread: u32,
    /// A power of two.
    pub grain: u32,
}

/// The lowest one bit of `value`, or [`EXACT`] if there is none.
pub(super) fn lowest_bit(value: u32) -> u32 {
    if value == 0 {
        EXACT
    } else {
        value & value.wrapping_neg()
    }
}

impl Form {
    fn constant(low: u32) -> Self {
        Form {
            factors: [0; 15],
            low,
            spread: 0,
            grain: EXACT,
        }
    }

    fn register(register: usize) -> Self {
        let mut form = Self::constant(0);
        form.factors[register] = 1;
        form
    }

    /// A value from `low` to `low + spread`.
    fn within(low: u32, spread: u32) -> Option<Self> {
        (spread <= MOST_SPREAD).then_some(Form {
            spread,
            grain: 1,
            ..Self::constant(low)
        })
    }

    /// The value of a field with `width` bits.
    fn field(width: u32, is_signed: bool) -> Option<Self> {
        let spread = u32::MAX.checked_shr(32 - width)?;
        let below_zero = if is_signed { spread / 2 + 1 } else { 0 };
        Self::within(below_zero.wrapping_neg(), spread)
    }

    /// The bits in `mask` of an unknown value.
    fn masked(mask: u32) -> Option<Self> {
        let form = Self::within(0, mask)?;
        Some(Form {
            grain: lowest_bit(mask),
            ..form
        })
    }

    fn plus(self, other: Self) -> Option<Self> {
        let spread = self.spread + other.spread;
        (spread <= MOST_SPREAD).then_some(Form {
            factors: std::array::from_fn(|index| {
                self.factors[index].wrapping_add(other.factors[index])
            }),
            low: self.low.wrapping_add(other.low),
            spread,
            grain: self.grain.min(other.grain),
        })
    }

    fn negated(self) -> Self {
        // The spread may not be a multiple of the grain.
        let spread = self.spread & !(self.grain - 1);
        Form {
            factors: self.factors.map(u32::wrapping_neg),
            low: self.low.wrapping_add(spread).wrapping_neg(),
            spread,
            grain: self.grain,
        }
    }

    fn shifted_left(self, amount: u8) -> Option<Self> {
        let spread = u64::from(self.spread) << amount;
        (spread <= MOST_SPREAD.into()).then(|| Form {
            factors: self.factors.map(|factor| factor << amount),
            low: self.low << amount,
            spread: spread as u32,
            grain: (u64::from(self.grain) << amount).min(EXACT.into()) as u32,
        })
    }

    /// A form of both values.
    fn or(self, other: Self) -> Option<Self> {
        let distance = other.low.wrapping_sub(self.low);
        if distance as i32 == i32::MIN {
            return None;
        }
        if (distance as i32) < 0 {
            return other.or(self);
        }
        let spread = self.spread.max(distance.checked_add(other.spread)?);
        (self.factors == other.factors && spread <= MOST_SPREAD).then(|| Form {
            spread,
            grain: self.grain.min(other.grain).min(lowest_bit(distance)),
            ..self
        })
    }
}

/// The bytes that an instruction accesses.
#[derive(Clone, Copy, Debug)]
pub(super) struct Access {
    pub address: Form,
    pub size: u32,
    pub is_store: bool,
    /// Address bits that must be zero.
    pub align_mask: u8,
    /// The sums besides the last one that lead from the registers to the host
    /// address. `None` if the code needs the guest address for the new value of the
    /// base.
    pub sums: Option<u32>,
}

/// What is known about R0-R14 at one point of an iteration.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Forms([Option<Form>; 15]);

impl Forms {
    /// Those at the start of an iteration.
    pub fn at_start() -> Self {
        Forms(std::array::from_fn(|index| Some(Form::register(index))))
    }

    /// What holds where two paths join.
    pub fn joined(&self, other: &Self) -> Self {
        Forms(std::array::from_fn(|index| {
            self.0[index]?.or(other.0[index]?)
        }))
    }

    /// What `register` has gained since the start of the iteration.
    pub fn gain(&self, register: usize) -> Option<Form> {
        let form = self.0[register]?;
        let gain = form.plus(Form::register(register).negated())?;
        (gain.factors == [0; 15]).then_some(gain)
    }

    /// Follows an instruction.
    pub fn advance(&mut self, insn: &Insn) {
        let before = *self;
        let written = insn.op.registers_written();
        for register in (0..15).filter(|register| written >> register & 1 != 0) {
            self.0[register] = None;
        }
        // A load of the base register gives it the loaded value.
        for (register, form) in [before.written_back(&insn.op), before.result(&insn.op)]
            .into_iter()
            .flatten()
        {
            self.0[usize::from(register)] = form;
        }
        if insn.condition.is_some() {
            *self = self.joined(&before);
        }
    }

    fn of(&self, value: Value) -> Option<Form> {
        match value {
            Value::Reg(register) => self.0[usize::from(register)],
            Value::Const(value) => Some(Form::constant(value)),
        }
    }

    fn operand(&self, operand: Operand2) -> Option<Form> {
        match operand {
            Operand2::Const { value, .. } => Some(Form::constant(value)),
            Operand2::Reg(rm) => self.0[usize::from(rm)],
            Operand2::Shift {
                rm,
                kind: ShiftKind::Lsl,
                amount,
            } => self.0[usize::from(rm)]?.shifted_left(amount),
            Operand2::Shift {
                kind: ShiftKind::Lsr,
                amount,
                ..
            } if amount < 32 => Form::field(32 - u32::from(amount), false),
            _ => None,
        }
    }

    fn offset(&self, offset: Offset) -> Option<Form> {
        match offset {
            Offset::Const(offset) => Some(Form::constant(offset)),
            Offset::Reg { rrx: true, .. } => None,
            Offset::Reg {
                rm,
                shift,
                subtract,
                ..
            } => {
                let operand = match shift {
                    None => Operand2::Reg(rm),
                    Some((kind, amount)) => Operand2::Shift { rm, kind, amount },
                };
                let form = self.operand(operand)?;
                Some(if subtract { form.negated() } else { form })
            }
        }
    }

    /// The register that gets a value of the operation itself, with its form.
    fn result(&self, op: &Op) -> Option<(u8, Option<Form>)> {
        let (register, form) = match *op {
            Op::Alu {
                kind,
                dest: Dest::Reg(rd),
                rn,
                operand2,
                ..
            } => {
                let sum = |a: Option<Form>, b: Option<Form>| a?.plus(b?);
                let form = match (kind, operand2) {
                    (AluKind::Mov, _) => self.operand(operand2),
                    (AluKind::Add, _) => sum(self.of(rn), self.operand(operand2)),
                    (AluKind::Sub, _) => {
                        sum(self.of(rn), self.operand(operand2).map(Form::negated))
                    }
                    (AluKind::Rsb, _) => {
                        sum(self.operand(operand2), self.of(rn).map(Form::negated))
                    }
                    (AluKind::And, Operand2::Const { value, .. }) => Form::masked(value),
                    _ => None,
                };
                (rd, form)
            }
            Op::MoveTop { rd, value } => {
                let form = self.0[usize::from(rd)];
                let is_constant = |form: &Form| *form == Form::constant(form.low);
                let form = form
                    .filter(is_constant)
                    .map(|form| Form::constant(form.low & 0xffff | u32::from(value) << 16));
                (rd, form)
            }
            Op::Load {
                dest: Dest::Reg(rt),
                kind,
                ..
            } => {
                let form = match kind {
                    LoadKind::Byte => Form::field(8, false),
                    LoadKind::SignedByte => Form::field(8, true),
                    _ => None,
                };
                (rt, form)
            }
            Op::BitfieldExtract {
                rd, width, signed, ..
            } => (rd, Form::field(width.into(), signed)),
            Op::Extend {
                rd,
                rn,
                kind: ExtendKind::Byte,
                signed,
                ..
            } => {
                let byte = Form::field(8, signed);
                let form = match rn {
                    None => byte,
                    Some(rn) => self.0[usize::from(rn)].and_then(|addend| addend.plus(byte?)),
                };
                (rd, form)
            }
            Op::CountLeadingZeros { rd, .. } => (rd, Form::within(0, 32)),
            _ => return None,
        };
        Some((register, form))
    }

    /// The base register that an access writes back, with its form. The base is
    /// none of the registers that the access loads.
    fn written_back(&self, op: &Op) -> Option<(u8, Option<Form>)> {
        let address = match op {
            Op::LoadMultiple { transfer, .. } | Op::StoreMultiple { transfer, .. } => {
                let offset = transfer.writeback? as u32;
                let is_loaded =
                    matches!(op, Op::LoadMultiple { .. }) && transfer.list >> transfer.rn & 1 != 0;
                let base = self.0[usize::from(transfer.rn)]?;
                let form = base.plus(Form::constant(offset));
                return (!is_loaded).then_some((transfer.rn, form));
            }
            _ => address_of(op)?,
        };
        let base = address.written_base()?;
        if is_loaded(op, base) {
            return None;
        }
        let base_form = self.0[usize::from(base)]?;
        let form = self.offset(address.offset);
        Some((base, form.and_then(|offset| base_form.plus(offset))))
    }

    /// The memory that `op` accesses, if a translation from in front of the loop
    /// can serve it.
    pub fn access(&self, op: &Op) -> Option<Access> {
        if let Op::LoadMultiple { transfer, .. } | Op::StoreMultiple { transfer, .. } = op {
            let is_loaded = transfer.list >> transfer.rn & 1 != 0;
            if transfer.user || is_loaded && transfer.writeback.is_some() {
                return None;
            }
            let base = self.0[usize::from(transfer.rn)]?;
            return Some(Access {
                address: base.plus(Form::constant(transfer.first as u32))?,
                size: transfer.size(),
                is_store: matches!(op, Op::StoreMultiple { .. }),
                align_mask: 3,
                sums: Some(1 + u32::from(transfer.first != 0)),
            });
        }
        let address = address_of(op)?;
        let (size, is_store) = match op {
            Op::Load { kind, .. } => (kind.size().into(), false),
            Op::Store { size, .. } => (u32::from(*size), true),
            // The new value of the base wins over a loaded one, and the code
            // needs the old value for it.
            Op::LoadDual { rt, rt2, .. }
                if [Some(*rt), Some(*rt2)].contains(&address.written_base()) =>
            {
                return None;
            }
            Op::LoadDual { .. } => (8, false),
            Op::StoreDual { .. } => (8, true),
            Op::Simd(op) => op.access()?,
            _ => return None,
        };
        if address.as_user {
            return None;
        }
        let base = self.of(address.base)?;
        let address_form = match address.index {
            Index::Post => base,
            Index::Offset | Index::Pre => base.plus(self.offset(address.offset)?)?,
        };
        let is_constant = matches!(address.offset, Offset::Const(_));
        let is_at_base = address.index == Index::Post || address.offset == Offset::Const(0);
        // Several transfers have offsets from one host address.
        let is_split = size > 8 || matches!(op, Op::LoadDual { .. } | Op::StoreDual { .. });
        let sums = u32::from(!is_at_base) + u32::from(is_split);
        Some(Access {
            address: address_form,
            size,
            is_store,
            align_mask: address.align_mask,
            sums: (is_constant || address.written_base().is_none()).then_some(sums),
        })
    }
}

/// The address of an access that is no list of core registers.
fn address_of(op: &Op) -> Option<&Address> {
    match op {
        Op::Load { address, .. }
        | Op::Store { address, .. }
        | Op::LoadDual { address, .. }
        | Op::StoreDual { address, .. } => Some(address),
        Op::Simd(op) => op.address(),
        _ => None,
    }
}

/// Whether `op` loads the core register `register`.
fn is_loaded(op: &Op, register: u8) -> bool {
    match op {
        Op::Load { dest, .. } => *dest == Dest::Reg(register),
        Op::LoadDual { rt, rt2, .. } => [*rt, *rt2].contains(&register),
        _ => false,
    }
}
