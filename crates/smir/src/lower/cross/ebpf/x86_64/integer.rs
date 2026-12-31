//! Integer operations and comparisons.

use super::assembler::op_width;
use super::*;
use crate::ir::types::{DispSize, OpWidth};
use crate::lower::cross::ebpf::plan::{
    Binary, ConstantDivision, Operation, Place, Reciprocal, Relation, Shift, Value,
};

impl Relation {
    /// Condition after comparing the operands.
    fn x86_condition(self) -> X86Cond {
        match self {
            Self::Equal => X86Cond::E,
            Self::NotEqual => X86Cond::Ne,
            Self::Below => X86Cond::B,
            Self::BelowEqual => X86Cond::Be,
            Self::Above => X86Cond::A,
            Self::AboveEqual => X86Cond::Ae,
            Self::Less => X86Cond::L,
            Self::LessEqual => X86Cond::Le,
            Self::Greater => X86Cond::G,
            Self::GreaterEqual => X86Cond::Ge,
        }
    }
}

impl Binary {
    /// The instruction of every operator but multiplication.
    fn alu(self) -> Option<Alu> {
        match self {
            Self::Add => Some(Alu::Add),
            Self::Subtract => Some(Alu::Subtract),
            Self::And => Some(Alu::And),
            Self::Or => Some(Alu::Or),
            Self::Xor => Some(Alu::Xor),
            Self::Multiply => None,
        }
    }
}

/// `value` as a sign-extended 32-bit immediate of a `width` operation.
fn encode_immediate(value: u64, width: Width) -> Option<i32> {
    match width {
        Width::W32 => Some(value as u32 as i32),
        Width::W64 => i32::try_from(value as i64).ok(),
    }
}

/// Source width of an extension.
fn extension_source(bits: u32) -> Result<OpWidth, LowerError> {
    match bits {
        8 => Ok(OpWidth::W8),
        16 => Ok(OpWidth::W16),
        32 => Ok(OpWidth::W32),
        _ => Err(LowerError::UnsupportedOp {
            op: format!("eBPF extension from {bits} bits"),
        }),
    }
}

impl Lowerer<'_> {
    // ------------------------------------------------------------------
    // Operands
    // ------------------------------------------------------------------

    /// Location of guest register `index`.
    pub(super) fn guest_operand(&self, index: u8) -> Operand {
        match GUEST.get(index as usize) {
            Some(register) => Operand::Register(*register),
            None if self.options.window.is_some() => Operand::Field(State::register(index)),
            None => Operand::Register(FRAME),
        }
    }

    /// Location of `place`.
    fn location(&self, place: Place) -> Operand {
        match place {
            Place::Register(index) => self.guest_operand(index),
            Place::Temporary(slot) => Operand::Field(State::temporary(slot)),
        }
    }

    /// `value` as an immediate, or in `scratch` when it has no encoding.
    pub(super) fn immediate(&mut self, value: u64, width: Width, scratch: PhysReg) -> Operand {
        match encode_immediate(value, width) {
            Some(value) => Operand::Immediate(value),
            None => {
                self.asm.mov_constant(scratch, value);
                Operand::Register(scratch)
            }
        }
    }

    /// `value` as an instruction operand; only a constant without an immediate
    /// encoding uses `scratch`.
    pub(super) fn operand(&mut self, value: Value, width: Width, scratch: PhysReg) -> Operand {
        match value {
            Value::Register(index) => self.guest_operand(index),
            Value::Temporary(slot) => Operand::Field(State::temporary(slot)),
            Value::Constant(constant) => self.immediate(constant, width, scratch),
        }
    }

    /// Register holding `value`, which is `scratch` unless a guest register
    /// already holds it. The upper half is unspecified in 32-bit operations.
    pub(super) fn register(&mut self, value: Value, width: Width, scratch: PhysReg) -> PhysReg {
        match self.operand(value, width, scratch) {
            Operand::Register(register) => register,
            operand => {
                self.asm.mov_operand(scratch, operand, width);
                scratch
            }
        }
    }

    /// Put `value` into `dst`.
    pub(super) fn load_value(&mut self, dst: PhysReg, value: Value, width: Width) {
        match value {
            Value::Constant(constant) => self.asm.mov_constant(dst, width.truncate(constant)),
            _ => {
                let operand = self.operand(value, width, dst);
                self.asm.mov_operand(dst, operand, width);
            }
        }
    }

    /// Register in which to compute the value of `place`.
    pub(super) fn target(&self, place: Place, scratch: PhysReg) -> PhysReg {
        match self.location(place) {
            Operand::Register(register) => register,
            _ => scratch,
        }
    }

    /// Store a computed value that is not in its place yet.
    pub(super) fn commit(&mut self, place: Place, register: PhysReg) {
        match self.location(place) {
            Operand::Register(target) => self.asm.mov(target, register, Width::W64),
            Operand::Field(field) => self.asm.store_field(field, register),
            Operand::Immediate(_) => {}
        }
    }

    /// `register += value` modulo 2^64; changes the flags and, for a constant
    /// without an immediate encoding, the counter.
    pub(super) fn add_constant(&mut self, register: PhysReg, value: u64) {
        if value != 0 {
            let value = self.immediate(value, Width::W64, COUNTER);
            self.asm.alu(Alu::Add, register, value, Width::W64);
        }
    }

    /// [`Self::add_constant`] for a state field.
    pub(super) fn add_field_constant(&mut self, field: i32, value: u64) {
        match self.immediate(value, Width::W64, COUNTER) {
            Operand::Immediate(value) => {
                self.asm
                    .alu_field_immediate(Alu::Add, field, value, Width::W64);
            }
            _ => self
                .asm
                .alu_field_register(Alu::Add, field, COUNTER, Width::W64),
        }
    }

    // ------------------------------------------------------------------
    // Operations
    // ------------------------------------------------------------------

    pub(super) fn operation(&mut self, operation: &Operation) -> Result<(), LowerError> {
        // Loads and stores say themselves what they leave in the accumulator.
        if !matches!(operation, Operation::Load { .. } | Operation::Store { .. }) {
            self.held_location = None;
        }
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
                self.multiply_high(signed, dst, a, b);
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
                let from = extension_source(from)?;
                let source = self.register(src, Width::W64, ACCUMULATOR);
                let target = self.target(dst, ACCUMULATOR);
                if signed {
                    self.asm
                        .emit()
                        .emit_movsx(target, source, from, op_width(width));
                } else {
                    self.asm
                        .emit()
                        .emit_movzx(target, source, from, OpWidth::W32);
                }
                self.commit(dst, target);
            }
            Operation::ByteSwap {
                dst,
                src,
                bits,
                is_extended,
            } => {
                let source = self.register(src, Width::W64, ACCUMULATOR);
                let target = self.target(dst, ACCUMULATOR);
                if is_extended {
                    self.asm.reverse_extended(target, source, bits / 8);
                } else {
                    self.asm.reverse_bytes(target, source, bits / 8);
                }
                self.commit(dst, target);
            }
            Operation::SetIf { dst, compare } => {
                let condition = self.compare(compare);
                let target = self.target(dst, ACCUMULATOR);
                self.asm.emit().emit_setcc(condition, ACCUMULATOR);
                self.asm
                    .emit()
                    .emit_movzx(target, ACCUMULATOR, OpWidth::W8, OpWidth::W32);
                self.commit(dst, target);
            }
            Operation::Select {
                dst,
                cond,
                if_true,
                if_false,
                width,
            } => self.select(dst, cond, if_true, if_false, width),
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
        if let (Operand::Field(field), Value::Constant(constant)) = (self.location(dst), src)
            && let Some(immediate) = encode_immediate(width.truncate(constant), Width::W64)
        {
            self.asm.store_field_immediate(field, immediate);
            return;
        }
        let target = self.target(dst, ACCUMULATOR);
        self.load_value(target, src, width);
        self.commit(dst, target);
    }

    fn binary(&mut self, op: Binary, dst: Place, a: Value, b: Value, width: Width) {
        let reads_target = |lowerer: &Self, value| match value {
            Value::Constant(_) => false,
            value => lowerer.location(dst) == lowerer.value_location(value),
        };
        // The first operand is the one the instruction overwrites, and the
        // second the one that can be an immediate.
        let exchange = op.commutes()
            && match (a, b) {
                (Value::Constant(_), Value::Constant(_)) => false,
                (Value::Constant(_), _) => true,
                (_, Value::Constant(_)) => false,
                _ => reads_target(self, b),
            };
        let (a, b) = if exchange { (b, a) } else { (a, b) };
        let target = self.target(dst, ACCUMULATOR);
        let Some(alu) = op.alu() else {
            self.multiply(target, a, b, width);
            self.commit(dst, target);
            return;
        };

        // An AND with a constant whose upper half is clear clears that half.
        let width = match (op, b) {
            (Binary::And, Value::Constant(mask)) if u32::try_from(mask).is_ok() => Width::W32,
            _ => width,
        };
        if op == Binary::Add && self.add_with_lea(target, a, b, width) {
            self.commit(dst, target);
            return;
        }
        if op == Binary::Subtract && !reads_target(self, a) && reads_target(self, b) {
            // a - target = -target + a
            self.load_value(target, b, width);
            self.asm.emit().emit_neg(target, op_width(width));
            let addend = self.operand(a, width, COUNTER);
            self.asm.alu(Alu::Add, target, addend, width);
            self.commit(dst, target);
            return;
        }
        if self.value_location(a) != Operand::Register(target) {
            self.load_value(target, a, width);
        }
        let right = self.operand(b, width, COUNTER);
        self.asm.alu(alu, target, right, width);
        self.commit(dst, target);
    }

    /// Location of `value`; constants have none and yield an immediate.
    fn value_location(&self, value: Value) -> Operand {
        match value {
            Value::Register(index) => self.guest_operand(index),
            Value::Temporary(slot) => Operand::Field(State::temporary(slot)),
            Value::Constant(_) => Operand::Immediate(0),
        }
    }

    /// Addition into a register that holds neither operand; returns whether
    /// one instruction does it.
    fn add_with_lea(&mut self, target: PhysReg, a: Value, b: Value, width: Width) -> bool {
        let Operand::Register(left) = self.value_location(a) else {
            return false;
        };
        if left == target {
            return false;
        }
        let host_width = op_width(width);
        if let Value::Constant(constant) = b {
            let Some(addend) = encode_immediate(constant, width) else {
                return false;
            };
            self.asm
                .emit()
                .emit_lea_disp_width(target, left, addend, DispSize::Auto, host_width);
            return true;
        }
        let Operand::Register(right) = self.value_location(b) else {
            return false;
        };
        self.asm.emit().emit_lea_sib_disp_width(
            target,
            Some(left),
            right,
            1,
            0,
            DispSize::Auto,
            host_width,
        );
        true
    }

    fn multiply(&mut self, target: PhysReg, a: Value, b: Value, width: Width) {
        let host_width = op_width(width);
        if let Value::Constant(factor) = b {
            if factor.is_power_of_two() {
                self.load_value(target, a, width);
                let amount = factor.trailing_zeros() as u8;
                if amount != 0 {
                    self.asm.emit().emit_shl_ri(target, amount, host_width);
                }
                return;
            }
            if let Some(factor) = encode_immediate(factor, width) {
                let left = self.register(a, width, ACCUMULATOR);
                self.asm
                    .emit()
                    .emit_imul_rri(target, left, factor, host_width);
                return;
            }
        }
        let right = self.register(b, width, COUNTER);
        if self.value_location(a) != Operand::Register(target) {
            self.load_value(target, a, width);
        }
        self.asm.emit().emit_imul_rr(target, right, host_width);
    }

    fn shift(&mut self, op: Shift, dst: Place, a: Value, amount: Value, width: Width) {
        let host_width = op_width(width);
        let target = self.target(dst, ACCUMULATOR);
        if let Value::Constant(amount) = amount {
            let amount = (amount as u32 & (width.bits() - 1)) as u8;
            if amount == 0 {
                self.load_value(target, a, width);
            } else {
                if self.value_location(a) != Operand::Register(target) {
                    self.load_value(target, a, width);
                }
                let mut emitter = self.asm.emit();
                match op {
                    Shift::Left => emitter.emit_shl_ri(target, amount, host_width),
                    Shift::RightLogical => emitter.emit_shr_ri(target, amount, host_width),
                    Shift::RightArithmetic => emitter.emit_sar_ri(target, amount, host_width),
                }
            }
        } else {
            // The amount can be in the target register.
            self.load_value(COUNTER, amount, Width::W32);
            if self.value_location(a) != Operand::Register(target) {
                self.load_value(target, a, width);
            }
            let mut emitter = self.asm.emit();
            match op {
                Shift::Left => emitter.emit_shl_cl(target, host_width),
                Shift::RightLogical => emitter.emit_shr_cl(target, host_width),
                Shift::RightArithmetic => emitter.emit_sar_cl(target, host_width),
            }
        }
        self.commit(dst, target);
    }

    /// Whether the value of `place` lives in the register that products and
    /// dividends overwrite.
    fn is_upper(&self, place: Place) -> bool {
        self.location(place) == Operand::Register(UPPER)
    }

    fn multiply_high(&mut self, signed: bool, dst: Place, a: Value, b: Value) {
        let preserve = !self.is_upper(dst);
        if preserve {
            self.asm.store_field(State::SCRATCH, UPPER);
        }
        self.load_value(ACCUMULATOR, a, Width::W64);
        let factor = self.register(b, Width::W64, COUNTER);
        if signed {
            self.asm.emit().emit_imul(factor, OpWidth::W64);
        } else {
            self.asm.emit().emit_mul(factor, OpWidth::W64);
        }
        if preserve {
            self.asm.mov(ACCUMULATOR, UPPER, Width::W64);
            self.asm.load_field(UPPER, State::SCRATCH);
            self.commit(dst, ACCUMULATOR);
        }
    }

    /// Quotient or remainder from a product with a constant. A division takes
    /// several times as long.
    fn divide_by_constant(
        &mut self,
        division: ConstantDivision,
        remainder: bool,
        dst: Place,
        a: Value,
        width: Width,
    ) {
        match division.reciprocal {
            Reciprocal::Low { multiplier, shift } => {
                self.load_value(ACCUMULATOR, a, Width::W32);
                self.multiply_by(ACCUMULATOR, u64::from(multiplier), COUNTER, Width::W64);
                self.asm
                    .emit()
                    .emit_shr_ri(ACCUMULATOR, shift as u8, OpWidth::W64);
            }
            Reciprocal::SignedLow { multiplier, shift } => {
                let source = self.register(a, Width::W32, ACCUMULATOR);
                self.asm
                    .emit()
                    .emit_movsx(ACCUMULATOR, source, OpWidth::W32, OpWidth::W64);
                self.multiply_by(ACCUMULATOR, u64::from(multiplier), COUNTER, Width::W64);
                self.asm
                    .emit()
                    .emit_sar_ri(ACCUMULATOR, shift as u8, OpWidth::W64);
                self.add_sign(ACCUMULATOR, COUNTER, Width::W32);
            }
            _ => {
                self.divide_by_upper_half(division, remainder, dst, a, width);
                return;
            }
        }
        if remainder {
            self.multiply_by(ACCUMULATOR, division.magnitude, COUNTER, Width::W32);
            self.load_value(COUNTER, a, Width::W32);
            let product = Operand::Register(ACCUMULATOR);
            self.asm.alu(Alu::Subtract, COUNTER, product, Width::W32);
            self.commit(dst, COUNTER);
        } else {
            if division.is_negative {
                self.asm.emit().emit_neg(ACCUMULATOR, OpWidth::W32);
            }
            self.commit(dst, ACCUMULATOR);
        }
    }

    /// `register += 1` if that is negative.
    fn add_sign(&mut self, register: PhysReg, scratch: PhysReg, width: Width) {
        let sign = width.bits() as u8 - 1;
        self.asm.mov(scratch, register, width);
        self.asm.emit().emit_shr_ri(scratch, sign, op_width(width));
        self.asm
            .alu(Alu::Add, register, Operand::Register(scratch), width);
    }

    /// [`Self::divide_by_constant`] for a product of 128 bits.
    fn divide_by_upper_half(
        &mut self,
        division: ConstantDivision,
        remainder: bool,
        dst: Place,
        a: Value,
        width: Width,
    ) {
        // The product needs the register of r0.
        let dividend = match self.value_location(a) {
            Operand::Register(register) if register != UPPER && width == Width::W64 => register,
            _ => {
                self.load_value(COUNTER, a, width);
                COUNTER
            }
        };
        let preserve = !self.is_upper(dst);
        if preserve {
            self.asm.store_field(State::SCRATCH, UPPER);
        }
        self.multiply_upper_half(division.reciprocal, dividend);
        if remainder {
            self.multiply_by(UPPER, division.magnitude, ACCUMULATOR, Width::W64);
            // The last reader of the dividend can overwrite it.
            let difference = if dividend == COUNTER || dst.is(a) {
                dividend
            } else {
                self.asm.mov(ACCUMULATOR, dividend, Width::W64);
                ACCUMULATOR
            };
            let product = Operand::Register(UPPER);
            self.asm.alu(Alu::Subtract, difference, product, Width::W64);
            self.commit(dst, difference);
        } else {
            if division.is_negative {
                self.asm.emit().emit_neg(UPPER, OpWidth::W64);
            }
            self.commit(dst, UPPER);
        }
        if preserve {
            self.asm.load_field(UPPER, State::SCRATCH);
        }
    }

    /// The quotient of `dividend` by the divisor of `reciprocal`, without the
    /// sign of that, in the upper half of the product.
    fn multiply_upper_half(&mut self, reciprocal: Reciprocal, dividend: PhysReg) {
        let half = Operand::Register(UPPER);
        match reciprocal {
            // These have a product of 64 bits.
            Reciprocal::Low { .. } | Reciprocal::SignedLow { .. } => {}
            Reciprocal::High {
                before,
                multiplier,
                after,
            } => {
                if before == 0 {
                    self.asm.mov_constant(ACCUMULATOR, multiplier);
                    self.asm.emit().emit_mul(dividend, OpWidth::W64);
                } else {
                    self.asm.mov(ACCUMULATOR, dividend, Width::W64);
                    self.asm
                        .emit()
                        .emit_shr_ri(ACCUMULATOR, before as u8, OpWidth::W64);
                    self.asm.mov_constant(UPPER, multiplier);
                    self.asm.emit().emit_mul(UPPER, OpWidth::W64);
                }
                if after != 0 {
                    self.asm
                        .emit()
                        .emit_shr_ri(UPPER, after as u8, OpWidth::W64);
                }
            }
            Reciprocal::Wide { multiplier, after } => {
                self.asm.mov_constant(ACCUMULATOR, multiplier);
                self.asm.emit().emit_mul(dividend, OpWidth::W64);
                self.asm.mov(ACCUMULATOR, dividend, Width::W64);
                self.asm.alu(Alu::Subtract, ACCUMULATOR, half, Width::W64);
                self.asm.emit().emit_shr_ri(ACCUMULATOR, 1, OpWidth::W64);
                let rest = Operand::Register(ACCUMULATOR);
                self.asm.alu(Alu::Add, UPPER, rest, Width::W64);
                self.asm
                    .emit()
                    .emit_shr_ri(UPPER, after as u8, OpWidth::W64);
            }
            Reciprocal::SignedHigh { multiplier, after } => {
                self.asm.mov_constant(ACCUMULATOR, multiplier);
                self.asm.emit().emit_imul(dividend, OpWidth::W64);
                if multiplier >> 63 != 0 {
                    let dividend = Operand::Register(dividend);
                    self.asm.alu(Alu::Add, UPPER, dividend, Width::W64);
                }
                if after != 0 {
                    self.asm
                        .emit()
                        .emit_sar_ri(UPPER, after as u8, OpWidth::W64);
                }
                self.add_sign(UPPER, ACCUMULATOR, Width::W64);
            }
        }
    }

    /// `register *= factor`; a factor without an immediate encoding goes
    /// through `scratch`.
    fn multiply_by(&mut self, register: PhysReg, factor: u64, scratch: PhysReg, width: Width) {
        let host_width = op_width(width);
        match self.immediate(factor, width, scratch) {
            Operand::Immediate(factor) => {
                self.asm
                    .emit()
                    .emit_imul_rri(register, register, factor, host_width);
            }
            _ => self.asm.emit().emit_imul_rr(register, scratch, host_width),
        }
    }

    /// Quotient or remainder. The host instruction faults for a zero divisor
    /// and for the signed overflow, so both leave before it: to the trap, or
    /// to the RFC 9669 section 4.1 results.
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
        let host_width = op_width(width);
        let minus_one = width.truncate(u64::MAX);
        let constant = match b {
            Value::Constant(constant) => Some(constant),
            _ => None,
        };
        let divisor = match self.value_location(b) {
            Operand::Register(register) if register != UPPER => register,
            _ => {
                self.load_value(COUNTER, b, width);
                COUNTER
            }
        };
        self.load_value(ACCUMULATOR, a, width);

        let done = self.asm.new_label();
        let mut by_zero = None;
        if constant.is_none_or(|constant| constant == 0) {
            self.asm.emit().emit_test_rr(divisor, divisor, host_width);
            let exit = match trap {
                Some(site) => self.trap(EbpfExitReason::DivideByZero, site),
                None => *by_zero.insert(self.asm.new_label()),
            };
            self.asm.jump_if(X86Cond::E, exit);
        }
        let mut by_minus_one = None;
        if signed && constant.is_none_or(|constant| constant == minus_one) {
            let divide = self.asm.new_label();
            self.asm
                .alu(Alu::Compare, divisor, Operand::Immediate(-1), width);
            if let Some(site) = trap {
                self.asm.jump_if(X86Cond::Ne, divide);
                // Only the minimum overflows when one is subtracted.
                self.asm
                    .alu(Alu::Compare, ACCUMULATOR, Operand::Immediate(1), width);
                let exit = self.trap(EbpfExitReason::DivideOverflow, site);
                self.asm.jump_if(X86Cond::O, exit);
            } else {
                let other = *by_minus_one.insert(self.asm.new_label());
                self.asm.jump_if(X86Cond::E, other);
            }
            self.asm.bind(divide);
        }

        let preserve = !self.is_upper(dst);
        if preserve {
            self.asm.store_field(State::SCRATCH, UPPER);
        }
        let mut emitter = self.asm.emit();
        match (signed, width) {
            (false, _) => {
                emitter.emit_zero_rdx();
                emitter.emit_div(divisor, host_width);
            }
            (true, Width::W32) => {
                emitter.emit_cdq();
                emitter.emit_idiv(divisor, host_width);
            }
            (true, Width::W64) => {
                emitter.emit_cqo();
                emitter.emit_idiv(divisor, host_width);
            }
        }
        if remainder {
            self.asm.mov(ACCUMULATOR, UPPER, Width::W64);
        }
        if preserve {
            self.asm.load_field(UPPER, State::SCRATCH);
        }

        // x / 0 = 0 and x % 0 = x; x / -1 = -x and x % -1 = 0.
        if let Some(label) = by_minus_one {
            self.asm.jump(done);
            self.asm.bind(label);
            if remainder {
                self.asm.mov_constant(ACCUMULATOR, 0);
            } else {
                self.asm.emit().emit_neg(ACCUMULATOR, host_width);
            }
        }
        if let Some(label) = by_zero {
            if remainder {
                self.asm.bind(label);
            } else {
                self.asm.jump(done);
                self.asm.bind(label);
                self.asm.mov_constant(ACCUMULATOR, 0);
            }
        }
        self.asm.bind(done);
        self.commit(dst, ACCUMULATOR);
    }

    fn select(&mut self, dst: Place, cond: Value, if_true: Value, if_false: Value, width: Width) {
        // Constants load without changing the flags.
        match self.value_location(cond) {
            Operand::Register(register) => {
                self.asm
                    .emit()
                    .emit_test_rr(register, register, OpWidth::W64);
            }
            Operand::Field(field) => {
                self.asm
                    .alu_field_immediate(Alu::Compare, field, 0, Width::W64);
            }
            Operand::Immediate(_) => {
                self.load_value(ACCUMULATOR, cond, Width::W64);
                self.asm
                    .emit()
                    .emit_test_rr(ACCUMULATOR, ACCUMULATOR, OpWidth::W64);
            }
        }
        self.load_value(ACCUMULATOR, if_false, width);
        let taken = self.register(if_true, width, COUNTER);
        self.asm
            .emit()
            .emit_cmovcc(X86Cond::Ne, ACCUMULATOR, taken, op_width(width));
        self.commit(dst, ACCUMULATOR);
    }

    // ------------------------------------------------------------------
    // Comparisons
    // ------------------------------------------------------------------

    /// Set the flags for `compare` and return the condition to test.
    pub(super) fn compare(&mut self, compare: Compare) -> X86Cond {
        let Compare {
            left,
            right,
            width,
            mask,
            relation,
        } = compare;
        let left = self.register(left, width, ACCUMULATOR);
        let condition = relation.x86_condition();
        if mask {
            self.test(left, right, width, relation);
            return condition;
        }
        if right == Value::Constant(0) {
            // Both clear the carry and overflow flags.
            self.asm.emit().emit_test_rr(left, left, op_width(width));
            return condition;
        }
        let right = self.operand(right, width, COUNTER);
        self.asm.alu(Alu::Compare, left, right, width);
        condition
    }

    /// Set the flags for the conjunction of both operands.
    fn test(&mut self, left: PhysReg, right: Value, width: Width, relation: Relation) {
        let host_width = op_width(width);
        if let Value::Constant(mask) = right {
            let only_zero = matches!(relation, Relation::Equal | Relation::NotEqual);
            let low_half = u32::try_from(mask).is_ok();
            // The sign flag belongs to the operation width.
            let test_width = match (only_zero, low_half) {
                (true, _) if mask <= 0xff => OpWidth::W8,
                (true, true) => OpWidth::W32,
                _ => host_width,
            };
            if test_width != OpWidth::W64 {
                self.asm.emit().emit_test_ri(left, mask as i64, test_width);
                return;
            }
            if let Some(mask) = encode_immediate(mask, width) {
                self.asm
                    .emit()
                    .emit_test_ri(left, i64::from(mask), test_width);
                return;
            }
        }
        let right = self.register(right, width, COUNTER);
        self.asm.emit().emit_test_rr(left, right, host_width);
    }
}
