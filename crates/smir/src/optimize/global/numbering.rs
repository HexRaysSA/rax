//! Numbers for the values that registers hold.
//!
//! Two registers with the same number hold the same 64-bit value. A number
//! stands for a constant, for an operation over other numbers, or for a value
//! about which nothing is known. Operations are put into one normal form, so
//! that equal computations written in different ways receive one number.

use crate::hash::FastHashMap;
use crate::ir::types::{Condition, OpWidth};

/// Number of a value.
pub(super) type Value = u32;

/// A computation over 64-bit values.
///
/// An operation of a narrower width reads and produces zero-extended values.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(super) enum Operation {
    Add,
    Sub,
    Mul,
    And,
    Or,
    Xor,
    Shl,
    Shr,
    Sar,
    Ror,
    /// The low bits of the left value; the right one is unused.
    ZeroExtend(u8),
    /// The low bits of the left value with copies of their top bit above.
    SignExtend(u8),
    /// One when the values are equal, else zero.
    Equal,
    /// One when the left value is below the right one, else zero.
    Below,
    /// The same for signed values.
    Less,
    /// Status flags of a subtraction.
    Compare,
    /// Status flags of a logical operation with the left value as its result.
    Test,
    /// One when the flags in the left value satisfy the condition, else zero.
    Holds(Condition),
}

impl Operation {
    fn commutes(self) -> bool {
        matches!(
            self,
            Operation::Add
                | Operation::Mul
                | Operation::And
                | Operation::Or
                | Operation::Xor
                | Operation::Equal
        )
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(super) struct Expression {
    pub(super) operation: Operation,
    pub(super) width: OpWidth,
    pub(super) left: Value,
    pub(super) right: Value,
}

#[derive(Clone, Copy)]
struct Definition {
    constant: Option<u64>,
    expression: Option<Expression>,
    /// All bits from this position on are zero.
    bits: u8,
}

/// The numbers given out so far.
#[derive(Default)]
pub(super) struct Numbering {
    definitions: Vec<Definition>,
    constants: FastHashMap<u64, Value>,
    expressions: FastHashMap<Expression, Value>,
}

fn low_mask(bits: u32) -> u64 {
    if bits >= 64 {
        u64::MAX
    } else {
        (1 << bits) - 1
    }
}

/// Bits of a value up to its highest one bit.
fn significant_bits(value: u64) -> u8 {
    (64 - value.leading_zeros()) as u8
}

fn sign_extend(value: u64, bits: u32) -> u64 {
    let unused = 64 - bits;
    ((value << unused) as i64 >> unused) as u64
}

/// Result of an operation over constants that are zero-extended from `width`.
fn evaluate(operation: Operation, width: OpWidth, left: u64, right: u64) -> Option<u64> {
    let bits = width.bits();
    let result = match operation {
        Operation::Add => left.wrapping_add(right),
        Operation::Sub => left.wrapping_sub(right),
        Operation::Mul => left.wrapping_mul(right),
        Operation::And => left & right,
        Operation::Or => left | right,
        Operation::Xor => left ^ right,
        Operation::Shl => left.checked_shl(right as u32).unwrap_or(0),
        Operation::Shr => left.checked_shr(right as u32).unwrap_or(0),
        Operation::Sar => (sign_extend(left, bits) as i64 >> right.min(63)) as u64,
        Operation::Ror => {
            let count = right as u32 % bits;
            if count == 0 {
                left
            } else {
                left >> count | left << (bits - count)
            }
        }
        Operation::Equal => u64::from(left == right),
        Operation::Below => u64::from(left < right),
        Operation::Less => {
            u64::from((sign_extend(left, bits) as i64) < sign_extend(right, bits) as i64)
        }
        Operation::ZeroExtend(_)
        | Operation::SignExtend(_)
        | Operation::Compare
        | Operation::Test
        | Operation::Holds(_) => return None,
    };
    Some(result & width.mask())
}

impl Numbering {
    fn define(&mut self, definition: Definition) -> Value {
        self.definitions.push(definition);
        self.definitions.len() as Value - 1
    }

    /// A value about which only its width is known.
    pub(super) fn unknown(&mut self, bits: u32) -> Value {
        self.define(Definition {
            constant: None,
            expression: None,
            bits: bits.min(64) as u8,
        })
    }

    pub(super) fn constant(&mut self, constant: u64) -> Value {
        if let Some(&value) = self.constants.get(&constant) {
            return value;
        }
        let value = self.define(Definition {
            constant: Some(constant),
            expression: None,
            bits: significant_bits(constant),
        });
        self.constants.insert(constant, value);
        value
    }

    pub(super) fn constant_of(&self, value: Value) -> Option<u64> {
        self.definitions[value as usize].constant
    }

    pub(super) fn expression_of(&self, value: Value) -> Option<Expression> {
        self.definitions[value as usize].expression
    }

    fn bits(&self, value: Value) -> u32 {
        u32::from(self.definitions[value as usize].bits)
    }

    fn intern(&mut self, expression: Expression, bits: u32) -> Value {
        if let Some(&value) = self.expressions.get(&expression) {
            return value;
        }
        let value = self.define(Definition {
            constant: None,
            expression: Some(expression),
            bits: bits.min(64) as u8,
        });
        self.expressions.insert(expression, value);
        value
    }

    /// The low `bits` of `value`, zero-extended.
    pub(super) fn zero_extend(&mut self, value: Value, bits: u32) -> Value {
        if let Some(constant) = self.constant_of(value) {
            return self.constant(constant & low_mask(bits));
        }
        if self.bits(value) <= bits {
            return value;
        }
        let mut source = value;
        while let Some(expression) = self.expression_of(source) {
            let keeps_low_bits = match expression.operation {
                Operation::ZeroExtend(from) | Operation::SignExtend(from) => {
                    u32::from(from) >= bits
                }
                Operation::And => self
                    .constant_of(expression.right)
                    .is_some_and(|mask| mask & low_mask(bits) == low_mask(bits)),
                _ => false,
            };
            if !keeps_low_bits {
                break;
            }
            source = expression.left;
        }
        if self.bits(source) <= bits {
            return source;
        }
        let expression = Expression {
            operation: Operation::ZeroExtend(bits as u8),
            width: OpWidth::W64,
            left: source,
            right: source,
        };
        self.intern(expression, bits)
    }

    /// The low `bits` of `value`, sign-extended to 64 bits.
    pub(super) fn sign_extend(&mut self, value: Value, bits: u32) -> Value {
        if let Some(constant) = self.constant_of(value) {
            return self.constant(sign_extend(constant, bits));
        }
        if bits >= 64 || self.bits(value) < bits {
            return value;
        }
        if let Some(Expression {
            operation: Operation::SignExtend(from),
            ..
        }) = self.expression_of(value)
            && u32::from(from) <= bits
        {
            return value;
        }
        let source = self.zero_extend(value, bits);
        let expression = Expression {
            operation: Operation::SignExtend(bits as u8),
            width: OpWidth::W64,
            left: source,
            right: source,
        };
        self.intern(expression, 64)
    }

    /// Result of `operation` at `width`, zero-extended.
    ///
    /// Shifts take the count that the operation uses after masking; a count of
    /// `width` or more shifts out every bit.
    pub(super) fn apply(
        &mut self,
        operation: Operation,
        width: OpWidth,
        left: Value,
        right: Value,
    ) -> Value {
        let bits = width.bits();
        let is_shift = matches!(
            operation,
            Operation::Shl | Operation::Shr | Operation::Sar | Operation::Ror
        );
        let mut left = self.zero_extend(left, bits);
        let mut right = if is_shift {
            right
        } else {
            self.zero_extend(right, bits)
        };
        let mut operation = operation;

        if let (Some(a), Some(b)) = (self.constant_of(left), self.constant_of(right))
            && let Some(result) = evaluate(operation, width, a, b)
        {
            return self.constant(result);
        }
        if operation.commutes()
            && (self.constant_of(left).is_some()
                || (self.constant_of(right).is_none() && left > right))
        {
            std::mem::swap(&mut left, &mut right);
        }
        if operation == Operation::Sub
            && let Some(constant) = self.constant_of(right)
        {
            operation = Operation::Add;
            right = self.constant(constant.wrapping_neg() & width.mask());
        }
        // (x + a) + b is x + (a + b).
        if operation == Operation::Add
            && let Some(outer) = self.constant_of(right)
            && let Some(Expression {
                operation: Operation::Add,
                width: inner_width,
                left: base,
                right: offset,
            }) = self.expression_of(left)
            && inner_width == width
            && let Some(inner) = self.constant_of(offset)
        {
            left = base;
            right = self.constant(inner.wrapping_add(outer) & width.mask());
        }

        if let Some(constant) = self.constant_of(right)
            && let Some(value) = self.apply_constant(operation, width, left, constant)
        {
            return value;
        }
        if left == right {
            match operation {
                Operation::And | Operation::Or => return left,
                Operation::Xor | Operation::Sub => return self.constant(0),
                Operation::Below | Operation::Less => return self.constant(0),
                Operation::Equal => return self.constant(1),
                _ => {}
            }
        }

        let result_bits = match operation {
            Operation::Equal | Operation::Below | Operation::Less | Operation::Holds(_) => 1,
            Operation::And => self.bits(left).min(self.bits(right)),
            Operation::Or | Operation::Xor => self.bits(left).max(self.bits(right)),
            Operation::Shr => {
                let count = self.constant_of(right).unwrap_or(0) as u32;
                self.bits(left).saturating_sub(count)
            }
            _ => bits,
        };
        let expression = Expression {
            operation,
            width,
            left,
            right,
        };
        self.intern(expression, result_bits)
    }

    /// Simplify an operation whose right operand is `constant`.
    fn apply_constant(
        &mut self,
        operation: Operation,
        width: OpWidth,
        left: Value,
        constant: u64,
    ) -> Option<Value> {
        let bits = width.bits();
        match operation {
            Operation::Add
            | Operation::Or
            | Operation::Xor
            | Operation::Shl
            | Operation::Shr
            | Operation::Sar
                if constant == 0 =>
            {
                Some(left)
            }
            Operation::Ror if constant as u32 % bits == 0 => Some(left),
            Operation::Mul if constant == 1 => Some(left),
            Operation::Mul | Operation::And if constant == 0 => Some(self.constant(0)),
            Operation::And if constant & (constant.wrapping_add(1)) == 0 => {
                Some(self.zero_extend(left, constant.count_ones()))
            }
            Operation::Or if constant == width.mask() => Some(self.constant(constant)),
            Operation::Shl | Operation::Shr if constant >= u64::from(bits) => {
                Some(self.constant(0))
            }
            Operation::Below if constant == 0 => Some(self.constant(0)),
            // Zero or one compared with zero is its own opposite.
            Operation::Equal if constant == 0 && self.bits(left) == 1 => {
                let one = self.constant(1);
                Some(self.apply(Operation::Xor, OpWidth::W64, left, one))
            }
            Operation::Equal if constant == 1 && self.bits(left) == 1 => Some(left),
            Operation::Equal if significant_bits(constant) as u32 > self.bits(left) => {
                Some(self.constant(0))
            }
            // Two inversions cancel.
            Operation::Xor => {
                let inner = self.expression_of(left)?;
                let mask = self.constant_of(inner.right)?;
                (inner.operation == Operation::Xor).then_some(())?;
                let mask = self.constant(mask ^ constant);
                Some(self.apply(Operation::Xor, width, inner.left, mask))
            }
            _ => None,
        }
    }

    /// Flags of `left - right` at `width`.
    pub(super) fn compare(&mut self, width: OpWidth, left: Value, right: Value) -> Value {
        self.apply(Operation::Compare, width, left, right)
    }

    /// Flags of a logical operation with `result`.
    pub(super) fn test(&mut self, width: OpWidth, result: Value) -> Value {
        self.apply(Operation::Test, width, result, result)
    }

    /// Whether `condition` holds for `flags`, as one or zero.
    pub(super) fn condition(&mut self, flags: Value, condition: Condition) -> Value {
        let one = self.constant(1);
        let (condition, inverted) = match condition {
            Condition::Always => return one,
            Condition::Ne
            | Condition::Uge
            | Condition::Ugt
            | Condition::Sge
            | Condition::Sgt
            | Condition::Positive
            | Condition::NoOverflow
            | Condition::NoParity => (condition.invert(), true),
            _ => (condition, false),
        };
        let direct = self.direct_condition(flags, condition);
        if inverted {
            self.apply(Operation::Xor, OpWidth::W64, direct, one)
        } else {
            direct
        }
    }

    fn direct_condition(&mut self, flags: Value, condition: Condition) -> Value {
        if let Some(expression) = self.expression_of(flags) {
            let Expression {
                width, left, right, ..
            } = expression;
            match (expression.operation, condition) {
                (Operation::Compare, Condition::Eq) => {
                    return self.apply(Operation::Equal, width, left, right);
                }
                (Operation::Compare, Condition::Ult) => {
                    return self.apply(Operation::Below, width, left, right);
                }
                (Operation::Compare, Condition::Slt) => {
                    return self.apply(Operation::Less, width, left, right);
                }
                (Operation::Compare, Condition::Ule | Condition::Sle) => {
                    let operation = if condition == Condition::Ule {
                        Operation::Below
                    } else {
                        Operation::Less
                    };
                    let greater = self.apply(operation, width, right, left);
                    let one = self.constant(1);
                    return self.apply(Operation::Xor, OpWidth::W64, greater, one);
                }
                (Operation::Test, Condition::Eq) => {
                    let zero = self.constant(0);
                    return self.apply(Operation::Equal, width, left, zero);
                }
                _ => {}
            }
        }
        // The operands are no numbers, so no rule of `apply` may touch them.
        let expression = Expression {
            operation: Operation::Holds(condition),
            width: OpWidth::W64,
            left: flags,
            right: flags,
        };
        self.intern(expression, 1)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn equal_computations_share_a_number() {
        let mut numbers = Numbering::default();
        let x = numbers.unknown(64);
        let y = numbers.unknown(64);
        let four = numbers.constant(4);
        let minus_four = numbers.constant(4u64.wrapping_neg());
        let width = OpWidth::W64;

        let sum = numbers.apply(Operation::Add, width, x, y);
        assert_eq!(numbers.apply(Operation::Add, width, y, x), sum);
        let up = numbers.apply(Operation::Add, width, x, four);
        assert_eq!(numbers.apply(Operation::Sub, width, x, minus_four), up);
        assert_eq!(numbers.apply(Operation::Sub, width, up, four), x);
        assert_ne!(numbers.apply(Operation::Sub, width, x, y), sum);

        // A 32-bit sum depends on the low halves only.
        let low = numbers.zero_extend(x, 32);
        let signed = numbers.sign_extend(x, 32);
        let from_low = numbers.apply(Operation::Add, OpWidth::W32, low, y);
        assert_eq!(
            numbers.apply(Operation::Add, OpWidth::W32, signed, y),
            from_low
        );
        assert_eq!(numbers.zero_extend(from_low, 32), from_low);
        assert_ne!(numbers.apply(Operation::Add, width, x, y), from_low);
    }

    /// Values of a small program over two inputs, computed both by the
    /// numbering of constants and by the operation itself.
    #[test]
    fn constants_follow_the_arithmetic_of_the_width() {
        let samples = [
            0,
            1,
            0x7f,
            0x80,
            0xff,
            0x7fff_ffff,
            0x8000_0000,
            u64::MAX,
            1 << 63,
        ];
        for width in [OpWidth::W8, OpWidth::W16, OpWidth::W32, OpWidth::W64] {
            let bits = width.bits();
            for a in samples {
                for b in samples {
                    let mut numbers = Numbering::default();
                    let (left, right) = (numbers.constant(a), numbers.constant(b));
                    let mut check = |operation, expected: u64| {
                        let value = numbers.apply(operation, width, left, right);
                        let result = numbers.constant_of(value);
                        assert_eq!(
                            result,
                            Some(expected & width.mask()),
                            "{operation:?} {a} {b}"
                        );
                    };
                    check(Operation::Add, a.wrapping_add(b));
                    check(Operation::Sub, a.wrapping_sub(b));
                    check(Operation::Mul, a.wrapping_mul(b));
                    let (signed_a, signed_b) = (sign_extend(a, bits), sign_extend(b, bits));
                    let less = (signed_a as i64) < signed_b as i64;
                    check(Operation::Less, u64::from(less));
                    check(
                        Operation::Below,
                        u64::from(a & width.mask() < b & width.mask()),
                    );
                    check(
                        Operation::Equal,
                        u64::from(a & width.mask() == b & width.mask()),
                    );
                }
            }
        }
    }

    /// The simplifications of [`Numbering::apply_constant`] agree with the
    /// arithmetic for every value of the unknown operand that is tried.
    #[test]
    fn simplified_operations_keep_their_result() {
        /// Value of `value` when the unknown value `input` is `number`.
        fn compute(numbers: &Numbering, value: Value, input: Value, number: u64) -> u64 {
            if value == input {
                return number;
            }
            if let Some(constant) = numbers.constant_of(value) {
                return constant;
            }
            let expression = numbers
                .expression_of(value)
                .expect("only one unknown value");
            let left = compute(numbers, expression.left, input, number);
            let right = compute(numbers, expression.right, input, number);
            match expression.operation {
                Operation::ZeroExtend(bits) => left & low_mask(u32::from(bits)),
                Operation::SignExtend(bits) => sign_extend(left, u32::from(bits)),
                operation => evaluate(operation, expression.width, left, right).expect("a number"),
            }
        }

        let operations = [
            Operation::Add,
            Operation::Sub,
            Operation::Mul,
            Operation::And,
            Operation::Or,
            Operation::Xor,
            Operation::Shl,
            Operation::Shr,
            Operation::Sar,
            Operation::Ror,
            Operation::Equal,
            Operation::Below,
            Operation::Less,
        ];
        let constants = [0, 1, 7, 31, 0xff, 0xffff_ffff, u64::MAX, 0xf0];
        let numbers_to_try = [0, 1, 2, 0x80, 0xff, 0x8000_0000, 0xffff_ffff, u64::MAX];
        for width in [OpWidth::W32, OpWidth::W64] {
            for first in operations {
                for second in operations {
                    for a in constants {
                        for b in constants {
                            let mut numbers = Numbering::default();
                            let input = numbers.unknown(64);
                            let (x, y) = (numbers.constant(a), numbers.constant(b));
                            let inner = numbers.apply(first, width, input, x);
                            let outer = numbers.apply(second, width, inner, y);
                            for number in numbers_to_try {
                                // Shift counts are not masked to the width.
                                let operand = |operation, value: u64| match operation {
                                    Operation::Shl
                                    | Operation::Shr
                                    | Operation::Sar
                                    | Operation::Ror => value,
                                    _ => value & width.mask(),
                                };
                                let start = number & width.mask();
                                let middle =
                                    evaluate(first, width, start, operand(first, a)).unwrap();
                                let expected =
                                    evaluate(second, width, middle, operand(second, b)).unwrap();
                                assert_eq!(
                                    compute(&numbers, outer, input, number),
                                    expected,
                                    "{width:?} {second:?}({first:?}({number:#x}, {a:#x}), {b:#x})"
                                );
                            }
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn conditions_reduce_to_comparisons() {
        let mut numbers = Numbering::default();
        let x = numbers.unknown(64);
        let y = numbers.unknown(64);
        let zero = numbers.constant(0);
        let width = OpWidth::W32;

        // `test x, x` and `cmp x, 0` agree on equality with zero.
        let low = numbers.zero_extend(x, 32);
        let tested = numbers.test(width, low);
        let compared = numbers.compare(width, x, zero);
        let first = numbers.condition(tested, Condition::Eq);
        assert_eq!(numbers.condition(compared, Condition::Eq), first);
        let opposite = numbers.condition(compared, Condition::Ne);
        assert_ne!(opposite, first);
        assert_eq!(
            numbers.apply(Operation::Equal, OpWidth::W64, opposite, zero),
            first
        );

        // a <= b is the opposite of b < a.
        let ab = numbers.compare(width, x, y);
        let ba = numbers.compare(width, y, x);
        assert_eq!(
            numbers.condition(ab, Condition::Ule),
            numbers.condition(ba, Condition::Uge)
        );
        assert_eq!(
            numbers.condition(ab, Condition::Sle),
            numbers.condition(ba, Condition::Sge)
        );
        assert_ne!(
            numbers.condition(ab, Condition::Ult),
            numbers.condition(ab, Condition::Slt)
        );
        let overflow = numbers.condition(ab, Condition::Overflow);
        assert_ne!(numbers.condition(ba, Condition::Overflow), overflow);
    }
}
