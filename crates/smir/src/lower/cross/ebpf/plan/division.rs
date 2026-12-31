//! Recognition of the lifter's guarded division sequences.
//!
//! RFC 9669 division never traps, while the SMIR division operations do. The
//! lifter therefore replaces an unsafe divisor by one and selects the defined
//! result afterwards. The whole sequence is one total division, which AArch64
//! executes directly and x86-64 needs only two tests for.

use super::select::Selector;
use super::*;
use crate::ir::ops::{OpKind, SmirOp};
use crate::ir::types::{Condition, OpWidth, SrcOperand, VReg};

/// Reads the operations of a candidate sequence in order.
struct Cursor<'a> {
    ops: &'a [SmirOp],
    position: usize,
}

impl<'a> Cursor<'a> {
    fn next(&mut self) -> Option<&'a OpKind> {
        let op = self.ops.get(self.position)?;
        self.position += 1;
        Some(&op.kind)
    }

    /// `Mov` into a temporary.
    fn copy(&mut self, width: OpWidth) -> Option<(VReg, &'a SrcOperand)> {
        match self.next()? {
            OpKind::Mov {
                dst: dst @ VReg::Virtual(_),
                src,
                width: copied,
            } if *copied == width => Some((*dst, src)),
            _ => None,
        }
    }

    /// `dst = left == immediate`.
    fn equals(&mut self, left: VReg, immediate: i64, width: OpWidth) -> Option<VReg> {
        match self.next()? {
            OpKind::Cmp {
                src1,
                src2: SrcOperand::Imm(value),
                width: compared,
            } if *src1 == left && *value == immediate && *compared == width => {}
            _ => return None,
        }
        match self.next()? {
            OpKind::SetCC {
                dst,
                cond: Condition::Eq,
                ..
            } => Some(*dst),
            _ => None,
        }
    }

    /// `Select` on `cond`, returning destination, true and false sources.
    fn choose(&mut self, cond: VReg, width: OpWidth) -> Option<(VReg, VReg, VReg)> {
        match self.next()? {
            OpKind::Select {
                dst,
                cond: selector,
                src_true,
                src_false,
                width: selected,
            } if *selector == cond && *selected == width => Some((*dst, *src_true, *src_false)),
            _ => None,
        }
    }
}

/// A recognized sequence.
struct Guarded<'a> {
    signed: bool,
    remainder: bool,
    dst: VReg,
    left: &'a SrcOperand,
    right: &'a SrcOperand,
    width: OpWidth,
    /// SMIR operations covered.
    length: usize,
}

fn guarded_division(ops: &[SmirOp]) -> Option<Guarded<'_>> {
    let width = match ops.first()?.kind {
        OpKind::Mov { width, .. } if matches!(width, OpWidth::W32 | OpWidth::W64) => width,
        _ => return None,
    };
    let mut cursor = Cursor { ops, position: 0 };
    let (dividend, left) = cursor.copy(width)?;
    let (divisor, right) = cursor.copy(width)?;
    let is_zero = cursor.equals(divisor, 0, width)?;

    let signed = matches!(ops.get(cursor.position)?.kind, OpKind::Cmp { .. });
    let mut unsafe_divisor = is_zero;
    let mut overflow = None;
    if signed {
        let (minimum, minus_one) = match width {
            OpWidth::W32 => (i64::from(i32::MIN as u32), i64::from(u32::MAX)),
            _ => (i64::MIN, -1),
        };
        let is_minimum = cursor.equals(dividend, minimum, width)?;
        let is_minus_one = cursor.equals(divisor, minus_one, width)?;
        let both = match cursor.next()? {
            OpKind::And {
                dst,
                src1,
                src2: SrcOperand::Reg(src2),
                ..
            } if (*src1, *src2) == (is_minimum, is_minus_one) => *dst,
            _ => return None,
        };
        unsafe_divisor = match cursor.next()? {
            OpKind::Or {
                dst,
                src1,
                src2: SrcOperand::Reg(src2),
                ..
            } if (*src1, *src2) == (is_zero, both) => *dst,
            _ => return None,
        };
        overflow = Some(both);
    }

    let (one, one_value) = cursor.copy(width)?;
    let (zero, zero_value) = cursor.copy(width)?;
    if !matches!(one_value, SrcOperand::Imm(1)) || !matches!(zero_value, SrcOperand::Imm(0)) {
        return None;
    }
    let (safe_divisor, substitute, original) = cursor.choose(unsafe_divisor, width)?;
    if (substitute, original) != (one, divisor) {
        return None;
    }
    let (quotient, rest) = match (signed, cursor.next()?) {
        (
            false,
            OpKind::DivU {
                quot,
                rem: Some(rem),
                src1,
                src2: SrcOperand::Reg(src2),
                width: divided,
                ..
            },
        )
        | (
            true,
            OpKind::DivS {
                quot,
                rem: Some(rem),
                src1,
                src2: SrcOperand::Reg(src2),
                width: divided,
                ..
            },
        ) if (*src1, *src2, *divided) == (dividend, safe_divisor, width) => (*quot, *rem),
        _ => return None,
    };

    let mut result = None;
    if let Some(overflow) = overflow {
        result = Some(cursor.choose(overflow, width)?);
    }
    let (dst, on_zero, otherwise) = cursor.choose(is_zero, width)?;
    let remainder = if on_zero == dividend {
        true
    } else if on_zero == zero {
        false
    } else {
        return None;
    };
    let (normal, on_overflow) = if remainder {
        (rest, zero)
    } else {
        (quotient, dividend)
    };
    let selected = match result {
        Some((selected, overflow_value, value)) => {
            if (overflow_value, value) != (on_overflow, normal) {
                return None;
            }
            selected
        }
        None => normal,
    };
    if otherwise != selected {
        return None;
    }
    Some(Guarded {
        signed,
        remainder,
        dst,
        left,
        right,
        width,
        length: cursor.position,
    })
}

impl Selector<'_> {
    /// Select the guarded division at the front of `ops`, unless an
    /// intermediate value has a reader outside the sequence.
    pub(super) fn total_division(&mut self, ops: &[SmirOp]) -> Result<Option<usize>, LowerError> {
        let Some(guarded) = guarded_division(ops) else {
            return Ok(None);
        };
        let sequence = &ops[..guarded.length];
        let mut reads = crate::hash::FastHashMap::default();
        for source in sequence.iter().flat_map(|op| op.kind.source_vregs()) {
            *reads.entry(source).or_insert(0u32) += 1;
        }
        for dst in sequence.iter().flat_map(|op| op.kind.dests()) {
            if let VReg::Virtual(id) = dst
                && dst != guarded.dst
                && self.uses.get(&id) != reads.get(&dst)
            {
                return Ok(None);
            }
        }

        let width = match guarded.width {
            OpWidth::W32 => Width::W32,
            _ => Width::W64,
        };
        let a = self.operand(guarded.left, width)?;
        let b = self.operand(guarded.right, width)?;
        if let Some(dst) = self.write(guarded.dst)? {
            self.push(Operation::Divide {
                signed: guarded.signed,
                remainder: guarded.remainder,
                dst,
                a,
                b,
                width,
                trap: None,
            });
        }
        Ok(Some(guarded.length))
    }
}

/// Replace an unsigned division by a power of two, and drop the traps that a
/// constant divisor rules out.
pub(super) fn simplify_division(operation: Operation) -> Operation {
    let Operation::Divide {
        signed,
        remainder,
        dst,
        a,
        b: Value::Constant(divisor),
        width,
        ..
    } = operation
    else {
        return operation;
    };
    let minus_one = width.truncate(u64::MAX);
    if divisor == 0 || (signed && divisor == minus_one) {
        return operation;
    }
    match (signed, remainder) {
        (false, false) if divisor.is_power_of_two() => Operation::Shift {
            op: Shift::RightLogical,
            dst,
            a,
            amount: Value::Constant(u64::from(divisor.trailing_zeros())),
            width,
        },
        (false, true) if divisor.is_power_of_two() => Operation::Binary {
            op: Binary::And,
            dst,
            a,
            b: Value::Constant(divisor - 1),
            width,
        },
        _ => Operation::Divide {
            signed,
            remainder,
            dst,
            a,
            b: Value::Constant(divisor),
            width,
            trap: None,
        },
    }
}
