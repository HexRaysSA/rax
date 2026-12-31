//! Integer operations and comparisons.

use super::encoding::{Condition, Logic, TwoSource, ZERO, is_add_immediate, logical_immediate};
use super::*;
use crate::lower::cross::ebpf::plan::{
    Binary, ConstantDivision, Place, Reciprocal, Relation, Shift, Value,
};

impl Relation {
    /// Condition after comparing the operands.
    fn condition(self) -> Condition {
        match self {
            Self::Equal => Condition::Equal,
            Self::NotEqual => Condition::NotEqual,
            Self::Below => Condition::Lower,
            Self::BelowEqual => Condition::LowerOrSame,
            Self::Above => Condition::Higher,
            Self::AboveEqual => Condition::HigherOrSame,
            Self::Less => Condition::Less,
            Self::LessEqual => Condition::LessOrEqual,
            Self::Greater => Condition::Greater,
            Self::GreaterEqual => Condition::GreaterOrEqual,
        }
    }
}

impl Lowerer<'_> {
    // ------------------------------------------------------------------
    // Operands
    // ------------------------------------------------------------------

    /// Register holding `value`; other values than guest registers are loaded
    /// into `scratch`.
    pub(super) fn operand(&mut self, value: Value, scratch: u8) -> u8 {
        match value {
            Value::Register(index) => index,
            Value::Temporary(slot) => {
                self.asm.load_field(scratch, STATE, State::temporary(slot));
                scratch
            }
            Value::Constant(constant) => {
                self.asm.mov_constant(scratch, constant);
                scratch
            }
        }
    }

    /// [`Self::operand`] for instructions that read register 31 as zero.
    fn operand_or_zero(&mut self, value: Value, scratch: u8) -> u8 {
        if value == Value::Constant(0) {
            return ZERO;
        }
        self.operand(value, scratch)
    }

    /// Register in which to compute the value of `place`.
    pub(super) fn target(place: Place, scratch: u8) -> u8 {
        match place {
            Place::Register(index) => index,
            Place::Temporary(_) => scratch,
        }
    }

    /// Store a computed value that is not in its place yet.
    pub(super) fn commit(&mut self, place: Place, register: u8) {
        match place {
            Place::Register(index) if index == register => {}
            Place::Register(index) => self.asm.mov(index, register, Width::W64),
            Place::Temporary(slot) => {
                self.asm
                    .store_field(register, STATE, State::temporary(slot));
            }
        }
    }

    /// `dst = src + value` modulo 2^64.
    pub(super) fn add_constant(&mut self, dst: u8, src: u8, value: u64) {
        self.add_value(dst, src, value, Width::W64);
    }

    /// Addition of a constant; `SITE` is the only register it may clobber.
    fn add_value(&mut self, dst: u8, src: u8, value: u64, width: Width) {
        const LOW: u64 = 0xfff;
        const TWO_IMMEDIATES: u64 = 1 << 24;
        let negated = width.truncate(value.wrapping_neg());
        if value == 0 {
            if dst != src || width == Width::W32 {
                self.asm.mov(dst, src, width);
            }
        } else if is_add_immediate(value) {
            self.asm.add_immediate(dst, src, value as u32, width);
        } else if is_add_immediate(negated) {
            self.asm.sub_immediate(dst, src, negated as u32, width);
        } else if value < TWO_IMMEDIATES {
            self.asm
                .add_immediate(dst, src, (value & !LOW) as u32, width);
            self.asm
                .add_immediate(dst, dst, (value & LOW) as u32, width);
        } else if negated < TWO_IMMEDIATES {
            self.asm
                .sub_immediate(dst, src, (negated & !LOW) as u32, width);
            self.asm
                .sub_immediate(dst, dst, (negated & LOW) as u32, width);
        } else {
            self.asm.mov_constant(SITE, value);
            self.asm.add(dst, src, SITE, width);
        }
    }

    // ------------------------------------------------------------------
    // Operations
    // ------------------------------------------------------------------

    pub(super) fn operation(&mut self, operation: &Operation) -> Result<(), LowerError> {
        match *operation {
            Operation::Move { dst, src, width } => self.copy(dst, src, width),
            Operation::Binary {
                op,
                dst,
                a,
                b,
                width,
            } => self.binary(op, dst, a, b, width),
            Operation::Shift {
                op,
                dst,
                a,
                amount,
                width,
            } => self.shift(op, dst, a, amount, width),
            Operation::MultiplyHigh { signed, dst, a, b } => {
                let left = self.operand(a, TEMP0);
                let right = self.operand(b, TEMP1);
                let target = Self::target(dst, TEMP0);
                self.asm.multiply_high(signed, target, left, right);
                self.commit(dst, target);
            }
            Operation::Divide {
                signed,
                remainder,
                dst,
                a,
                b,
                width,
                trap,
            } => self.divide(signed, remainder, dst, a, b, width, trap),
            Operation::Extend {
                dst,
                src,
                from,
                signed,
                width,
            } => {
                let source = self.operand(src, TEMP0);
                let target = Self::target(dst, TEMP0);
                match (signed, from) {
                    (true, _) => self.asm.sign_extend(target, source, from, width),
                    (false, 32) => self.asm.mov(target, source, Width::W32),
                    (false, _) => self.asm.extract(target, source, 0, from, Width::W32),
                }
                self.commit(dst, target);
            }
            Operation::ByteSwap {
                dst,
                src,
                bits,
                is_extended,
            } => {
                let source = self.operand(src, TEMP0);
                let target = Self::target(dst, TEMP0);
                if is_extended {
                    self.reverse_low_bytes(target, source, bits / 8);
                } else {
                    self.reverse_bytes(target, source, bits / 8);
                }
                self.commit(dst, target);
            }
            Operation::SetIf { dst, compare } => {
                let condition = self.compare(compare);
                let target = Self::target(dst, TEMP0);
                self.asm.set_if(target, condition);
                self.commit(dst, target);
            }
            Operation::Select {
                dst,
                cond,
                if_true,
                if_false,
                width,
            } => {
                let cond = self.operand(cond, TEMP0);
                self.asm.subs_immediate(ZERO, cond, 0, Width::W64);
                let if_true = self.operand_or_zero(if_true, TEMP1);
                let if_false = self.operand_or_zero(if_false, TEMP2);
                let target = Self::target(dst, TEMP0);
                self.asm
                    .select(target, if_true, if_false, Condition::NotEqual, width);
                self.commit(dst, target);
            }
            Operation::Locate {
                slot,
                address,
                bytes,
                store,
            } => self.locate(slot, address, bytes, store),
            Operation::Load {
                dst,
                address,
                access,
                site,
            } => self.load(dst, address, access, site),
            Operation::Store {
                src,
                address,
                access,
                site,
            } => self.store(src, address, access, site),
            Operation::AtomicUpdate {
                op,
                dst,
                src,
                address,
                access,
                site,
            } => self.atomic_update(op, dst, src, address, access, site),
            Operation::CompareExchange {
                dst,
                success,
                expected,
                new,
                address,
                access,
                site,
            } => {
                if success.is_some() {
                    return Err(LowerError::UnsupportedOp {
                        op: "eBPF compare-and-exchange success value".into(),
                    });
                }
                self.compare_exchange(dst, expected, new, address, access, site);
            }
            Operation::Helper { site } => self.helper(site),
        }
        Ok(())
    }

    fn copy(&mut self, dst: Place, src: Value, width: Width) {
        match (dst, src) {
            (Place::Register(index), Value::Constant(constant)) => {
                self.asm.mov_constant(index, constant);
            }
            (Place::Register(dst), Value::Register(src)) => {
                if dst != src || width == Width::W32 {
                    self.asm.mov(dst, src, width);
                }
            }
            _ => {
                let source = self.operand_or_zero(src, TEMP0);
                let target = Self::target(dst, TEMP0);
                if width == Width::W32 || target != source {
                    self.asm.mov(target, source, width);
                }
                self.commit(dst, target);
            }
        }
    }

    fn binary(&mut self, op: Binary, dst: Place, a: Value, b: Value, width: Width) {
        let (a, b) = match (a, b) {
            (Value::Constant(_), Value::Constant(_)) => (a, b),
            (Value::Constant(_), _) if op.commutes() => (b, a),
            _ => (a, b),
        };
        let target = Self::target(dst, TEMP0);
        if let Value::Constant(constant) = b
            && self.binary_constant(op, target, a, constant, width)
        {
            self.commit(dst, target);
            return;
        }
        let left = self.operand_or_zero(a, TEMP0);
        let right = self.operand_or_zero(b, TEMP1);
        match op {
            Binary::Add => self.asm.add(target, left, right, width),
            Binary::Subtract => self.asm.sub(target, left, right, width),
            Binary::Multiply => self.asm.multiply(target, left, right, width),
            Binary::And => self.asm.logic(Logic::And, target, left, right, width),
            Binary::Or => self.asm.logic(Logic::Or, target, left, right, width),
            Binary::Xor => self.asm.logic(Logic::Xor, target, left, right, width),
        }
        self.commit(dst, target);
    }

    /// Operation with an immediate operand; returns whether one was emitted.
    fn binary_constant(
        &mut self,
        op: Binary,
        target: u8,
        a: Value,
        constant: u64,
        width: Width,
    ) -> bool {
        match op {
            Binary::Add | Binary::Subtract => {
                let left = self.operand(a, TEMP0);
                let addend = if op == Binary::Add {
                    constant
                } else {
                    width.truncate(constant.wrapping_neg())
                };
                self.add_value(target, left, addend, width);
                true
            }
            Binary::Multiply if constant.is_power_of_two() => {
                let left = self.operand(a, TEMP0);
                self.asm
                    .shift_left(target, left, constant.trailing_zeros(), width);
                true
            }
            Binary::Multiply => false,
            Binary::And | Binary::Or | Binary::Xor => {
                let Some(fields) = logical_immediate(constant, width) else {
                    return false;
                };
                let logic = match op {
                    Binary::And => Logic::And,
                    Binary::Or => Logic::Or,
                    _ => Logic::Xor,
                };
                let left = self.operand(a, TEMP0);
                self.asm.logic_fields(logic, target, left, fields, width);
                true
            }
        }
    }

    fn shift(&mut self, op: Shift, dst: Place, a: Value, amount: Value, width: Width) {
        let source = self.operand(a, TEMP0);
        let target = Self::target(dst, TEMP0);
        match amount {
            Value::Constant(amount) => {
                let amount = amount as u32 & (width.bits() - 1);
                match op {
                    _ if amount == 0 => self.asm.mov(target, source, width),
                    Shift::Left => self.asm.shift_left(target, source, amount, width),
                    Shift::RightLogical => {
                        self.asm.shift_right(target, source, amount, width);
                    }
                    Shift::RightArithmetic => {
                        self.asm
                            .shift_right_arithmetic(target, source, amount, width);
                    }
                }
            }
            _ => {
                let amount = self.operand(amount, TEMP1);
                let op = match op {
                    Shift::Left => TwoSource::ShiftLeft,
                    Shift::RightLogical => TwoSource::ShiftRight,
                    Shift::RightArithmetic => TwoSource::ShiftRightArithmetic,
                };
                self.asm.two_source(op, target, source, amount, width);
            }
        }
        self.commit(dst, target);
    }

    /// Quotient or remainder from a product with a constant.
    fn divide_by_constant(
        &mut self,
        division: ConstantDivision,
        remainder: bool,
        dst: Place,
        a: Value,
        width: Width,
    ) {
        let dividend = self.operand(a, TEMP0);
        let target = Self::target(dst, TEMP2);
        // The last operation that computes the quotient can overwrite the
        // dividend, which only the remainder reads again.
        let quotient = if remainder { TEMP2 } else { target };
        let asm = &mut self.asm;
        match division.reciprocal {
            Reciprocal::Low { multiplier, shift } => {
                asm.mov_constant(TEMP1, u64::from(multiplier));
                asm.multiply_long(TEMP2, dividend, TEMP1);
                asm.shift_right(quotient, TEMP2, shift, Width::W64);
            }
            Reciprocal::High {
                before,
                multiplier,
                after,
            } => {
                let mut factor = dividend;
                if width == Width::W32 {
                    asm.mov(TEMP2, dividend, Width::W32);
                    factor = TEMP2;
                }
                if before != 0 {
                    asm.shift_right(TEMP2, factor, before, Width::W64);
                    factor = TEMP2;
                }
                asm.mov_constant(TEMP1, multiplier);
                if after == 0 {
                    asm.multiply_high(false, quotient, factor, TEMP1);
                } else {
                    asm.multiply_high(false, TEMP2, factor, TEMP1);
                    asm.shift_right(quotient, TEMP2, after, Width::W64);
                }
            }
            Reciprocal::Wide { multiplier, after } => {
                asm.mov_constant(TEMP1, multiplier);
                asm.multiply_high(false, TEMP2, dividend, TEMP1);
                asm.sub(TEMP1, dividend, TEMP2, Width::W64);
                asm.add_shifted_right(TEMP2, TEMP2, TEMP1, 1, Width::W64);
                asm.shift_right(quotient, TEMP2, after, Width::W64);
            }
            Reciprocal::SignedLow { multiplier, shift } => {
                asm.mov_constant(TEMP1, u64::from(multiplier));
                asm.sign_extend(TEMP2, dividend, 32, Width::W64);
                asm.multiply(TEMP2, TEMP2, TEMP1, Width::W64);
                asm.shift_right_arithmetic(TEMP2, TEMP2, shift, Width::W64);
                asm.add_shifted_right(quotient, TEMP2, TEMP2, 31, Width::W32);
            }
            Reciprocal::SignedHigh { multiplier, after } => {
                asm.mov_constant(TEMP1, multiplier);
                asm.multiply_high(true, TEMP2, dividend, TEMP1);
                if multiplier >> 63 != 0 {
                    asm.add(TEMP2, TEMP2, dividend, Width::W64);
                }
                if after != 0 {
                    asm.shift_right_arithmetic(TEMP2, TEMP2, after, Width::W64);
                }
                asm.add_shifted_right(quotient, TEMP2, TEMP2, 63, Width::W64);
            }
        }
        if remainder {
            asm.mov_constant(TEMP1, division.magnitude);
            asm.multiply_subtract(target, TEMP2, TEMP1, dividend, width);
        } else if division.is_negative {
            asm.sub(target, ZERO, target, width);
        }
        self.commit(dst, target);
    }

    #[allow(clippy::too_many_arguments)]
    fn divide(
        &mut self,
        signed: bool,
        remainder: bool,
        dst: Place,
        a: Value,
        b: Value,
        width: Width,
        trap: Option<u32>,
    ) {
        if let Some(division) = ConstantDivision::new(signed, b, width) {
            self.divide_by_constant(division, remainder, dst, a, width);
            return;
        }
        let left = self.operand(a, TEMP0);
        let right = self.operand(b, TEMP1);
        if let Some(site) = trap {
            self.check_division(signed, left, right, b, width, site);
        }
        // UDIV and SDIV return zero for a zero divisor and the minimum for
        // the signed overflow, and the remainder derived from those quotients
        // is the dividend and zero: the RFC 9669 section 4.1 results.
        let op = if signed {
            TwoSource::SignedDivide
        } else {
            TwoSource::UnsignedDivide
        };
        let target = Self::target(dst, TEMP2);
        if remainder {
            self.asm.two_source(op, TEMP2, left, right, width);
            self.asm
                .multiply_subtract(target, TEMP2, right, left, width);
        } else {
            self.asm.two_source(op, target, left, right, width);
        }
        self.commit(dst, target);
    }

    /// Leave before a division that traps in SBPF.
    fn check_division(
        &mut self,
        signed: bool,
        left: u8,
        right: u8,
        divisor: Value,
        width: Width,
        site: u32,
    ) {
        let constant = match divisor {
            Value::Constant(constant) => Some(constant),
            _ => None,
        };
        if constant.is_none_or(|constant| constant == 0) {
            let exit = self.trap(EbpfExitReason::DivideByZero, site);
            self.asm.cbz(right, exit, width);
        }
        let minus_one = width.truncate(u64::MAX);
        if signed && constant.is_none_or(|constant| constant == minus_one) {
            let minimum = match width {
                Width::W32 => u64::from(i32::MIN as u32),
                Width::W64 => i64::MIN as u64,
            };
            self.asm.mov_constant(TEMP2, minimum);
            self.asm.cmn_immediate(right, 1, width);
            self.asm.compare_if(left, TEMP2, 0, Condition::Equal, width);
            let exit = self.trap(EbpfExitReason::DivideOverflow, site);
            self.asm.b_cond(Condition::Equal, exit);
        }
    }

    /// Reverse the low `bytes` bytes of `src` and clear the rest.
    pub(super) fn reverse_bytes(&mut self, dst: u8, src: u8, bytes: u32) {
        self.reverse_low_bytes(dst, src, bytes);
        if bytes == 2 {
            self.asm.extract(dst, dst, 0, 16, Width::W32);
        }
    }

    /// Reverse the low `bytes` bytes of `src`. The rest is zero if it is in
    /// `src`.
    pub(super) fn reverse_low_bytes(&mut self, dst: u8, src: u8, bytes: u32) {
        match bytes {
            2 => self.asm.reverse_halfwords(dst, src),
            4 => self.asm.reverse(dst, src, Width::W32),
            _ => self.asm.reverse(dst, src, Width::W64),
        }
    }

    // ------------------------------------------------------------------
    // Comparisons
    // ------------------------------------------------------------------

    /// Set the flags for `compare` and return the condition to test.
    fn compare(&mut self, compare: Compare) -> Condition {
        let Compare {
            left,
            right,
            width,
            mask,
            relation,
        } = compare;
        let left = self.operand(left, TEMP0);
        match right {
            Value::Constant(constant) if mask => {
                if let Some(fields) = logical_immediate(constant, width) {
                    self.asm
                        .logic_fields(Logic::Test, ZERO, left, fields, width);
                    return relation.condition();
                }
            }
            Value::Constant(constant) => {
                let negated = width.truncate(constant.wrapping_neg());
                if is_add_immediate(constant) {
                    self.asm.subs_immediate(ZERO, left, constant as u32, width);
                    return relation.condition();
                }
                if is_add_immediate(negated) {
                    // Adding the negated nonzero constant sets the same flags.
                    self.asm.cmn_immediate(left, negated as u32, width);
                    return relation.condition();
                }
            }
            _ => {}
        }
        let right = self.operand_or_zero(right, TEMP1);
        if mask {
            self.asm.logic(Logic::Test, ZERO, left, right, width);
        } else {
            self.asm.cmp(left, right, width);
        }
        relation.condition()
    }

    /// Branch to `target` when `compare` holds.
    pub(super) fn branch_if(&mut self, compare: Compare, target: Label) {
        let equality = match compare.relation {
            Relation::Equal => Some(true),
            Relation::NotEqual => Some(false),
            _ => None,
        };
        if let (Some(equal), Value::Constant(constant)) = (equality, compare.right) {
            if !compare.mask && constant == 0 {
                let register = self.operand(compare.left, TEMP0);
                if equal {
                    self.asm.cbz(register, target, compare.width);
                } else {
                    self.asm.cbnz(register, target, compare.width);
                }
                return;
            }
            if compare.mask && constant.is_power_of_two() && self.near {
                let register = self.operand(compare.left, TEMP0);
                let bit = constant.trailing_zeros();
                if equal {
                    self.asm.tbz(register, bit, target);
                } else {
                    self.asm.tbnz(register, bit, target);
                }
                return;
            }
        }
        let condition = self.compare(compare);
        self.asm.b_cond(condition, target);
    }
}
