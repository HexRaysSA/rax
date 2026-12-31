//! Simplification of truth values, selections and extracted fields. The
//! scalar lowering computes both results of a predicated instruction and
//! selects one, and it repeats a truth value in all bits of a predicate.
use super::super::*;
use super::values::{Id, Recorder, Step, Value, fold, inverted, low_mask};
use OpWidth::{W32, W64};

/// Operations between two selections with the same condition that are looked
/// through.
const DEPTH: u32 = 3;

impl Recorder {
    /// The truth value that all bits of a mask have, and the bits of the mask.
    fn mask(&self, id: Id) -> Option<(Id, u32)> {
        match self.as_value(id)? {
            Value::Binary(Sub, width, zero, bit)
                if self.as_constant(zero) == Some(0) && self.bits(bit) == 1 =>
            {
                Some((bit, if width == W32 { 32 } else { 64 }))
            }
            _ => None,
        }
    }

    /// A value that is zero exactly if `id` is zero.
    pub(super) fn test(&mut self, id: Id) -> Id {
        if let Some((bit, _)) = self.mask(id) {
            return bit;
        }
        match self.as_value(id) {
            Some(Value::Compare(Condition::Ne, W64, a, b)) if self.as_constant(b) == Some(0) => {
                self.test(a)
            }
            Some(Value::Select(condition, a, b))
                if self.as_constant(a).is_some_and(|a| a != 0)
                    && self.as_constant(b) == Some(0) =>
            {
                condition
            }
            // Both hosts test one bit without a mask in a register.
            Some(Value::Binary(And, width, a, mask)) => match self.as_constant(mask) {
                Some(mask)
                    if mask.is_power_of_two() && (width == W64 || mask <= u64::from(u32::MAX)) =>
                {
                    self.field(a, mask.trailing_zeros(), 1, false)
                }
                _ => id,
            },
            _ => id,
        }
    }

    /// The other truth value, if that is no new operation.
    pub(super) fn not(&mut self, id: Id) -> Option<Id> {
        match self.as_value(id)? {
            Value::Compare(condition, width, a, b) => {
                let condition = inverted(condition)?;
                Some(self.value(Value::Compare(condition, width, a, b)))
            }
            Value::Binary(Xor, ..) => self.inverted_bit(id),
            _ => None,
        }
    }

    /// The truth value that an exclusive or inverts.
    fn inverted_bit(&self, id: Id) -> Option<Id> {
        match self.as_value(id)? {
            Value::Binary(Xor, _, a, one)
                if self.as_constant(one) == Some(1) && self.bits(a) == 1 =>
            {
                Some(a)
            }
            _ => None,
        }
    }

    /// Some bits of a truth value that `a` repeats in all of them, or of its
    /// opposite. The checks for two writes of one register use them.
    pub(super) fn simplify_mask(&mut self, a: Id, mask: u64) -> Option<Id> {
        let Value::Binary(Sub, width, x, y) = self.as_value(a)? else {
            return None;
        };
        let (bit, holds) = if self.as_constant(x) == Some(0) && self.bits(y) == 1 {
            (y, true)
        } else if self.as_constant(y) == Some(1) && self.bits(x) == 1 {
            (x, false)
        } else {
            return None;
        };
        let limit = low_mask(if width == W32 { 32 } else { 64 });
        let (mask, zero) = (self.constant(mask & limit), self.constant(0));
        let (a, b) = if holds { (mask, zero) } else { (zero, mask) };
        Some(self.value(Value::Select(bit, a, b)))
    }

    /// An operation whose operands only depend on one condition.
    pub(super) fn combine_selections(
        &mut self,
        op: Binary,
        width: OpWidth,
        a: Id,
        b: Id,
    ) -> Option<Id> {
        let condition = [a, b].into_iter().find_map(|id| match self.as_value(id)? {
            Value::Select(condition, ..) => Some(condition),
            _ => None,
        })?;
        let (a, b) = (self.known(a, condition)?, self.known(b, condition)?);
        let [x, y] = [0, 1].map(|index| self.constant(fold(op, width, a[index], b[index])));
        Some(self.value(Value::Select(condition, x, y)))
    }

    /// The constants that a value is if the condition holds and if not.
    fn known(&self, id: Id, condition: Id) -> Option<[u64; 2]> {
        if let Some(value) = self.as_constant(id) {
            return Some([value; 2]);
        }
        let Value::Select(own, a, b) = self.as_value(id)? else {
            return None;
        };
        let known = [self.as_constant(a)?, self.as_constant(b)?];
        (own == condition).then_some(known)
    }

    /// Whether two conditions are opposites.
    fn opposite(&self, a: Id, b: Id) -> bool {
        if self.inverted_bit(a) == Some(b) || self.inverted_bit(b) == Some(a) {
            return true;
        }
        match (self.as_value(a), self.as_value(b)) {
            (Some(Value::Compare(a, width, x, y)), Some(Value::Compare(b, other, z, w))) => {
                inverted(a) == Some(b) && (width, x, y) == (other, z, w)
            }
            _ => false,
        }
    }

    /// Whether the value comes from an access that is disabled, and therefore
    /// is zero, while the condition holds or while it does not.
    fn is_disabled(&self, id: Id, condition: Id, holds: bool) -> bool {
        match self.steps[id as usize] {
            Step::Fetch { enabled, .. } => enabled.is_some_and(|enabled| {
                if holds {
                    self.opposite(enabled, condition)
                } else {
                    enabled == condition
                }
            }),
            // Only bytes of a load that takes place come from a store.
            Step::Forward { data, .. } => self.is_disabled(data, condition, holds),
            Step::Value(
                Value::Field { source, .. }
                | Value::ByteReverse(_, source)
                | Value::Binary(Shl | Shr | Sar, _, source, _),
            ) => self.is_disabled(source, condition, holds),
            _ => false,
        }
    }

    /// The opposite of a comparison, for one of the two.
    fn preferred(&mut self, condition: Id) -> Option<Id> {
        use Condition::{Ne, Sge, Sgt, Uge, Ugt};
        match self.as_value(condition)? {
            Value::Compare(Ne | Sge | Sgt | Uge | Ugt, ..) => self.not(condition),
            _ => None,
        }
    }

    pub(super) fn simplify_select(&mut self, condition: Id, a: Id, b: Id) -> Option<Id> {
        if a == b {
            return Some(a);
        }
        if let Some(value) = self.as_constant(condition) {
            return Some(if value != 0 { a } else { b });
        }
        // The test only asks whether the condition is zero.
        let test = self.test(condition);
        if test != condition {
            return Some(self.value(Value::Select(test, a, b)));
        }
        if self.bits(condition) == 1 {
            match (self.as_constant(a), self.as_constant(b)) {
                (Some(1), Some(0)) => return Some(condition),
                (Some(0), Some(1)) => {
                    let one = self.constant(1);
                    return Some(self.value(Value::Binary(Xor, W32, condition, one)));
                }
                _ => {}
            }
        }
        if self.as_constant(b) == Some(0) && self.is_disabled(a, condition, false) {
            return Some(a);
        }
        if self.as_constant(a) == Some(0) && self.is_disabled(b, condition, true) {
            return Some(b);
        }
        // Selections with opposite conditions get the same one.
        let opposite = (self.inverted_bit(condition)).or_else(|| self.preferred(condition));
        if let Some(opposite) = opposite {
            return Some(self.value(Value::Select(opposite, b, a)));
        }
        let (x, y) = (
            self.assume(a, condition, true, DEPTH),
            self.assume(b, condition, false, DEPTH),
        );
        ((x, y) != (a, b)).then(|| self.value(Value::Select(condition, x, y)))
    }

    /// The value while the condition is not zero, or while it is zero.
    fn assume(&mut self, id: Id, condition: Id, holds: bool, depth: u32) -> Id {
        match self.as_value(id) {
            Some(Value::Select(other, a, b)) if other == condition => {
                self.assume(if holds { a } else { b }, condition, holds, depth)
            }
            Some(Value::Binary(op, width, a, b)) if depth != 0 => {
                let x = self.assume(a, condition, holds, depth - 1);
                let y = self.assume(b, condition, holds, depth - 1);
                if (x, y) == (a, b) {
                    id
                } else {
                    self.value(Value::Binary(op, width, x, y))
                }
            }
            Some(Value::Field {
                source,
                lsb,
                bits,
                signed,
            }) if depth != 0 => {
                let known = self.assume(source, condition, holds, depth - 1);
                if known == source {
                    id
                } else {
                    self.field(known, lsb.into(), bits.into(), signed)
                }
            }
            _ => id,
        }
    }

    pub(super) fn simplify_field(
        &mut self,
        source: Id,
        lsb: u32,
        bits: u32,
        signed: bool,
    ) -> Option<Id> {
        if lsb == 0 && bits == 64 {
            return Some(source);
        }
        if let Some(value) = self.as_constant(source) {
            let shifted = value << (64 - lsb - bits);
            let result = if signed {
                ((shifted as i64) >> (64 - bits)) as u64
            } else {
                shifted >> (64 - bits)
            };
            return Some(self.constant(result));
        }
        let known = self.bits(source);
        if known <= lsb {
            return Some(self.constant(0));
        }
        if signed && known < lsb + bits {
            // The sign bit is known to be zero.
            return Some(self.field(source, lsb, bits, false));
        }
        if !signed && lsb == 0 && known <= bits {
            return Some(source);
        }
        if let Some((bit, width)) = self.mask(source)
            && !signed
            && bits < 32
            && lsb + bits <= width
        {
            let (ones, zero) = (self.constant(low_mask(bits)), self.constant(0));
            return Some(self.value(Value::Select(bit, ones, zero)));
        }
        match self.as_value(source)? {
            Value::Field {
                source: inner,
                lsb: base,
                bits: limit,
                ..
            } if lsb + bits <= u32::from(limit) => {
                Some(self.field(inner, lsb + u32::from(base), bits, signed))
            }
            Value::Binary(Shl, width, a, count) => {
                let size = if width == W32 { 32 } else { 64 };
                let count = self.as_constant(count).filter(|&count| count < size)? as u32;
                if lsb + bits <= count {
                    return Some(self.constant(0));
                }
                if lsb >= count && lsb + bits <= size as u32 {
                    return Some(self.field(a, lsb - count, bits, signed));
                }
                if width == W64 && !signed && lsb == 0 && bits == 32 {
                    let (a, count) = (self.low(a), self.constant(count.into()));
                    return Some(self.value(Value::Binary(Shl, W32, a, count)));
                }
                None
            }
            // The low word of these operations only needs the low words of
            // the inputs, and a 32-bit host operation clears the upper half.
            Value::Binary(op @ (Add | Sub | And | Or | Xor | Mul), W64, a, b)
                if !signed && lsb == 0 && bits == 32 =>
            {
                let [a, b] = [a, b].map(|id| match self.high_word(id) {
                    Some(_) => self.constant(0),
                    None => self.low(id),
                });
                Some(self.value(Value::Binary(op, W32, a, b)))
            }
            // The high word of a register pair.
            Value::Binary(op @ (And | Or | Xor), W64, a, b)
                if !signed
                    && lsb == 32
                    && bits == 32
                    && [a, b].iter().any(|&id| self.high_word(id).is_some()) =>
            {
                let [a, b] = [a, b].map(|id| match self.high_word(id) {
                    Some(word) => self.word(word),
                    None => self.field(id, 32, 32, false),
                });
                Some(self.value(Value::Binary(op, W32, a, b)))
            }
            Value::Select(condition, a, b)
                if !signed && lsb == 0 && bits == 32
                    || [a, b].iter().any(|&id| self.as_constant(id).is_some()) =>
            {
                let (a, b) = (
                    self.field(a, lsb, bits, signed),
                    self.field(b, lsb, bits, signed),
                );
                Some(self.value(Value::Select(condition, a, b)))
            }
            Value::Binary(And, width, a, mask) => {
                // Drop a mask that keeps every extracted bit.
                let mask = self.as_constant(mask)? & low_mask(if width == W32 { 32 } else { 64 });
                let wanted = low_mask(bits) << lsb;
                (mask & wanted == wanted).then(|| self.field(a, lsb, bits, signed))
            }
            _ => None,
        }
    }

    /// The value whose low word is the upper word of this one, if the low
    /// word of this one is zero.
    fn high_word(&self, id: Id) -> Option<Id> {
        match self.as_value(id)? {
            Value::Binary(Shl, W64, a, count) if self.as_constant(count) == Some(32) => Some(a),
            _ => None,
        }
    }

    /// Any value with the same low 32 bits.
    pub(super) fn low(&self, id: Id) -> Id {
        match self.as_value(id) {
            Some(Value::Field {
                source,
                lsb: 0,
                bits: 32..,
                ..
            }) => self.low(source),
            _ => id,
        }
    }
}
