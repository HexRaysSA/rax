//! Data-processing instructions.
//!
//! A result accumulates in the host register of its destination, or in EAX if
//! that is in memory or also the second operand. ECX holds a shifted second
//! operand. MOV and SETcc keep EFLAGS, so the guest flags are stored after the
//! result.

use super::super::op::{AluKind, Dest, Insn, Op, Operand2, ShiftKind, Value, flags};
use super::asm::{Arith, Cond, RAX, RCX, RDX, Reg, Rm, ShiftOp};
use super::{C, Class, Emitter, HostFlags, LiveFlags, Places};

/// A second operand in a form that arithmetic instructions accept.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Source {
    Operand(Rm),
    Const(u32),
}

impl Source {
    fn place(self) -> Option<Rm> {
        match self {
            Source::Operand(place) => Some(place),
            Source::Const(_) => None,
        }
    }
}

impl Places {
    /// The location of a value.
    pub(super) fn source(&self, value: Value) -> Source {
        match value {
            Value::Reg(register) => Source::Operand(self.of(register)),
            Value::Const(constant) => Source::Const(constant),
        }
    }

    /// The host register and the scale of an operand that is a register shifted left
    /// by at most three bits.
    pub(super) fn scaled_index(&self, operand2: Operand2) -> Option<(Reg, u8)> {
        let (rm, scale) = match operand2 {
            Operand2::Reg(rm) => (rm, 0),
            Operand2::Shift {
                rm,
                kind: ShiftKind::Lsl,
                amount: amount @ 1..4,
            } => (rm, amount),
            _ => return None,
        };
        match self.of(rm) {
            Rm::Reg(host) => Some((host, scale)),
            Rm::Mem { .. } => None,
        }
    }
}

/// A sum that LEA computes, which leaves EFLAGS alone.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Sum {
    Distance { base: Reg, distance: i32 },
    Index { base: Reg, index: Reg, scale: u8 },
}

impl Sum {
    /// The sum that is the result of an addition or subtraction.
    pub(super) fn of(
        places: &Places,
        kind: AluKind,
        rn: Value,
        operand2: Operand2,
    ) -> Option<Self> {
        let Value::Reg(rn) = rn else {
            return None;
        };
        let Rm::Reg(base) = places.of(rn) else {
            return None;
        };
        let distance = match (kind, operand2) {
            (AluKind::Add, Operand2::Const { value, .. }) => value,
            (AluKind::Sub, Operand2::Const { value, .. }) => value.wrapping_neg(),
            (AluKind::Add, _) => {
                let (index, scale) = places.scaled_index(operand2)?;
                return Some(Sum::Index { base, index, scale });
            }
            _ => return None,
        };
        Some(Sum::Distance {
            base,
            distance: distance as i32,
        })
    }
}

/// The condition flags that the code of the operation reads in memory. The carry of a sum
/// has several places.
pub(super) fn flags_from_memory(op: &Op) -> u8 {
    match op {
        Op::Alu { kind, operand2, .. }
            if kind.reads_carry() && !matches!(operand2, Operand2::Rrx { .. }) =>
        {
            0
        }
        op => op.flags_read(),
    }
}

impl Emitter {
    pub(super) fn alu(&mut self, insn: &Insn, live: LiveFlags) -> Option<Class> {
        match insn.op {
            Op::Alu {
                kind,
                dest,
                rn,
                operand2,
                flags,
            } => {
                let live = if flags { live } else { LiveFlags::default() };
                self.data_processing(kind, dest, rn, operand2, live);
            }
            Op::MoveTop { rd, value } => {
                let result = self.result_register(rd, &[]);
                self.asm.zero_extend_16(result, self.guest(rd));
                self.asm
                    .arith_imm(Arith::Or, Rm::Reg(result), u32::from(value) << 16);
                self.asm.store(self.guest(rd), result);
            }
            _ => return None,
        }
        Some(Class::Native)
    }

    /// `live` are the flags the instruction has to set.
    fn data_processing(
        &mut self,
        kind: AluKind,
        dest: Dest,
        rn: Value,
        operand2: Operand2,
        live: LiveFlags,
    ) {
        if live.delayed != 0 {
            // They replace those that EFLAGS have.
            self.host_flags = None;
        }
        if dest == Dest::None && live.stored == 0 {
            return;
        }
        if kind.is_logical() {
            self.logical(kind, dest, rn, operand2, live);
        } else {
            self.arithmetic(kind, dest, rn, operand2, live);
        }
        if let Dest::Pc(write) = dest {
            self.leave_to_value(write);
        }
    }

    fn arithmetic(
        &mut self,
        kind: AluKind,
        dest: Dest,
        rn: Value,
        operand2: Operand2,
        live: LiveFlags,
    ) {
        if live.is_empty() && self.sum_without_flags(kind, dest, rn, operand2) {
            return;
        }
        let source = self.operand(operand2, false);
        let subtracts = !matches!(kind, AluKind::Add | AluKind::Adc);
        let op = match kind {
            AluKind::Add => Arith::Add,
            AluKind::Adc => Arith::Adc,
            AluKind::Sub | AluKind::Rsb if dest == Dest::None => Arith::Cmp,
            AluKind::Sub | AluKind::Rsb => Arith::Sub,
            _ => Arith::Sbb,
        };
        if matches!(kind, AluKind::Rsb | AluKind::Rsc) {
            self.compute(op, dest, source, self.places.source(rn));
        } else {
            self.compute(op, dest, self.places.source(rn), source);
        }
        if !live.is_empty() {
            let kind = if subtracts {
                HostFlags::Sub
            } else {
                HostFlags::Add
            };
            self.finish_flags(kind, live.stored);
        }
    }

    /// Computes a sum or a difference into another register than its first
    /// operand with one instruction, which leaves the flags alone. Returns
    /// whether there is one.
    fn sum_without_flags(
        &mut self,
        kind: AluKind,
        dest: Dest,
        rn: Value,
        operand2: Operand2,
    ) -> bool {
        let Dest::Reg(rd) = dest else {
            return false;
        };
        let sum = Sum::of(&self.places, kind, rn, operand2);
        let (Rm::Reg(result), Some(sum)) = (self.guest(rd), sum) else {
            return false;
        };
        let has_shorter_form = match sum {
            Sum::Distance { base, distance } => result == base || distance == 0,
            Sum::Index { base, index, scale } => scale == 0 && (result == base || result == index),
        };
        if !has_shorter_form {
            self.keep_flags_over(|emitter| emitter.sum(result, sum));
        }
        !has_shorter_form
    }

    /// Computes a sum with LEA.
    pub(super) fn sum(&mut self, result: Reg, sum: Sum) {
        match sum {
            Sum::Distance { base, distance } => self.asm.lea(result, base, distance),
            Sum::Index { base, index, scale } => self.asm.lea_index(result, base, index, scale),
        }
    }

    /// Computes `first op second` with the flags, in the register of `dest` if
    /// that is possible and in EAX otherwise. The result for the PC stays in
    /// EAX. With [`Arith::Cmp`] there is none.
    fn compute(&mut self, op: Arith, dest: Dest, first: Source, second: Source) {
        // This comes before the first change of a register, which can be the origin of the
        // carry. MOV keeps it.
        match op {
            Arith::Adc => self.load_carry(false),
            Arith::Sbb => self.load_carry(true),
            _ => {}
        }
        let place = match dest {
            Dest::Reg(rd) => Some(self.guest(rd)),
            Dest::None if op == Arith::Cmp => first.place(),
            _ => None,
        };
        let is_symmetric = !matches!(op, Arith::Sub | Arith::Sbb | Arith::Cmp);
        if let Some(place) = place {
            if first == Source::Operand(place) && self.change(op, place, second) {
                return;
            }
            if is_symmetric && second == Source::Operand(place) && self.change(op, place, first) {
                return;
            }
            if op == Arith::Sub && first == Source::Const(0) && second == Source::Operand(place) {
                self.asm.neg(place);
                return;
            }
        }
        let accumulator = match place {
            Some(place @ Rm::Reg(host)) if second != Source::Operand(place) => host,
            _ => RAX,
        };
        self.load_source(accumulator, first);
        self.change(op, Rm::Reg(accumulator), second);
        if let Dest::Reg(rd) = dest {
            self.asm.store(self.guest(rd), accumulator);
        }
    }

    /// Changes the operand at `place`. Returns `false` if both operands are in memory, and
    /// emits nothing then.
    pub(super) fn change(&mut self, op: Arith, place: Rm, source: Source) -> bool {
        if matches!(
            (place, source),
            (Rm::Mem { .. }, Source::Operand(Rm::Mem { .. }))
        ) {
            return false;
        }
        match (place, source) {
            (_, Source::Const(constant)) => self.asm.arith_imm(op, place, constant),
            (Rm::Reg(host), Source::Operand(operand)) => self.asm.arith(op, host, operand),
            (_, Source::Operand(Rm::Reg(host))) => self.asm.arith_store(op, place, host),
            _ => unreachable!("one of the operands is a register"),
        }
        true
    }

    fn logical(
        &mut self,
        kind: AluKind,
        dest: Dest,
        rn: Value,
        operand2: Operand2,
        live: LiveFlags,
    ) {
        const RESULT_FLAGS: u8 = flags::N | flags::Z;
        let sets_carry = live.stored & flags::C != 0;
        let is_move = matches!(operand2, Operand2::Const { .. } | Operand2::Reg(_));
        // A move sets them with another instruction.
        let sets_nz = if kind.is_unary() {
            live.stored & RESULT_FLAGS != 0
        } else {
            live.all() & RESULT_FLAGS != 0
        };
        if kind.is_unary() && live.is_empty() && is_move {
            // MOV and NOT leave EFLAGS alone.
            self.keep_flags_over(|emitter| {
                emitter.move_operand(kind, dest, operand2, false, false);
            });
        } else if kind.is_unary() {
            self.move_operand(kind, dest, operand2, sets_carry, sets_nz);
        } else {
            let source = self.operand(operand2, sets_carry);
            let source = match kind {
                AluKind::Bic | AluKind::Orn => self.invert(source),
                _ => source,
            };
            let first = self.places.source(rn);
            match kind {
                AluKind::And if dest == Dest::None => self.test(first, source),
                AluKind::Eor => self.compute(Arith::Xor, dest, first, source),
                AluKind::Orr | AluKind::Orn => self.compute(Arith::Or, dest, first, source),
                _ => self.compute(Arith::And, dest, first, source),
            }
        }
        if sets_nz {
            self.finish_flags(HostFlags::Logical, live.stored);
        }
    }

    /// MOV and MVN. The result for the PC is in EAX.
    fn move_operand(
        &mut self,
        kind: AluKind,
        dest: Dest,
        operand2: Operand2,
        sets_carry: bool,
        sets_nz: bool,
    ) {
        let place = match dest {
            Dest::Reg(rd) => self.guest(rd),
            _ => Rm::Reg(RAX),
        };
        let result = match place {
            Rm::Reg(host) => host,
            Rm::Mem { .. } => RAX,
        };
        let source = match operand2 {
            Operand2::Shift { rm, kind, amount } => {
                self.shift_by_constant(result, rm, (kind, amount), sets_carry);
                Source::Operand(Rm::Reg(result))
            }
            _ => self.operand(operand2, sets_carry),
        };
        let (kind, source) = match (kind, source) {
            (AluKind::Mvn, Source::Const(constant)) => (AluKind::Mov, Source::Const(!constant)),
            other => other,
        };
        if kind == AluKind::Mov && !sets_nz && place != Rm::Reg(result) {
            match source {
                Source::Const(constant) => return self.asm.mov_imm(place, constant),
                Source::Operand(Rm::Reg(host)) => return self.asm.store(place, host),
                Source::Operand(_) => {}
            }
        }
        self.load_source(result, source);
        if kind == AluKind::Mvn {
            self.asm.not(Rm::Reg(result));
        }
        self.asm.store(place, result);
        if sets_nz {
            self.asm.test(Rm::Reg(result), result);
        }
    }

    /// Sets SF and ZF from the bits that both have.
    pub(super) fn test(&mut self, first: Source, second: Source) {
        match (first, second) {
            (Source::Operand(place), Source::Const(constant))
            | (Source::Const(constant), Source::Operand(place)) => {
                self.asm.test_imm(place, constant);
            }
            (Source::Operand(Rm::Reg(host)), Source::Operand(place))
            | (Source::Operand(place), Source::Operand(Rm::Reg(host))) => {
                self.asm.test(place, host);
            }
            (_, Source::Operand(place)) => {
                self.load_source(RAX, first);
                self.asm.test(place, RAX);
            }
            (_, Source::Const(constant)) => {
                self.load_source(RAX, first);
                self.asm.test_imm(Rm::Reg(RAX), constant);
            }
        }
    }

    /// The complement of `source`, in ECX unless it is a constant.
    fn invert(&mut self, source: Source) -> Source {
        match source {
            Source::Const(constant) => Source::Const(!constant),
            Source::Operand(operand) => {
                self.asm.mov(RCX, operand);
                self.asm.not(Rm::Reg(RCX));
                Source::Operand(Rm::Reg(RCX))
            }
        }
    }

    pub(super) fn load_source(&mut self, rd: Reg, source: Source) {
        match source {
            Source::Operand(operand) => self.asm.mov(rd, operand),
            Source::Const(constant) => self.asm.mov_imm(Rm::Reg(rd), constant),
        }
    }

    /// Evaluates the flexible second operand, shifted in ECX. With `carry`
    /// the shifter carry-out is stored in C. Uses EAX and EDX.
    pub(super) fn operand(&mut self, operand2: Operand2, carry: bool) -> Source {
        const COUNT: Rm = Rm::Reg(RCX);
        match operand2 {
            Operand2::Const {
                value,
                carry: carry_out,
            } => {
                if carry && let Some(carry_out) = carry_out {
                    self.asm.mov_imm_8(C, u8::from(carry_out));
                }
                return Source::Const(value);
            }
            Operand2::Reg(rm) => return Source::Operand(self.guest(rm)),
            Operand2::Shift { rm, kind, amount } => {
                self.shift_by_constant(RCX, rm, (kind, amount), carry);
            }
            Operand2::Rrx { rm } => {
                self.asm.mov(RCX, self.guest(rm));
                self.asm.zero_extend_8(RDX, C);
                self.asm.neg(Rm::Reg(RDX));
                self.asm.shift_imm(ShiftOp::Rcr, COUNT, 1);
                if carry {
                    self.asm.setcc(Cond::Below, C);
                }
            }
            Operand2::ShiftReg { rm, kind, rs } => {
                if carry {
                    self.shift_by_register_with_carry(rm, kind, rs);
                } else {
                    self.shift_by_register(rm, kind, rs);
                }
            }
        }
        Source::Operand(COUNT)
    }

    /// `result = rm` shifted by a constant. With `carry` the carry-out is stored
    /// in C.
    fn shift_by_constant(
        &mut self,
        result: Reg,
        rm: u8,
        (kind, amount): (ShiftKind, u8),
        carry: bool,
    ) {
        let value = Rm::Reg(result);
        match (kind, amount) {
            (ShiftKind::Lsr, 32) => {
                if carry {
                    self.asm.bit_test(self.guest(rm), 31);
                    self.asm.setcc(Cond::Below, C);
                }
                self.asm.mov_imm(value, 0);
                return;
            }
            (ShiftKind::Asr, 32) => {
                self.asm.mov(result, self.guest(rm));
                self.asm.shift_imm(ShiftOp::Sar, value, 31);
                if carry {
                    self.asm.bit_test(value, 0);
                }
            }
            _ => {
                self.asm.mov(result, self.guest(rm));
                self.asm.shift_imm(shift_op(kind), value, amount);
            }
        }
        if carry {
            self.asm.setcc(Cond::Below, C);
        }
    }

    /// Shifts by the low byte of `rs`, whose values above 31 have a defined
    /// result on Arm and are taken modulo 32 on x86.
    fn shift_by_register(&mut self, rm: u8, kind: ShiftKind, rs: u8) {
        self.asm.mov(RDX, self.guest(rm));
        self.asm.zero_extend_8(RCX, self.guest(rs));
        let value = Rm::Reg(RDX);
        match kind {
            ShiftKind::Lsl | ShiftKind::Lsr => {
                self.asm.shift_cl(shift_op(kind), value);
                // All ones for a count below 32, zero otherwise.
                self.asm.arith_imm(Arith::Cmp, Rm::Reg(RCX), 32);
                self.asm.arith(Arith::Sbb, RCX, Rm::Reg(RCX));
                self.asm.arith(Arith::And, RCX, value);
            }
            ShiftKind::Asr => {
                self.clamp_count(31);
                self.asm.shift_cl(ShiftOp::Sar, value);
                self.asm.mov(RCX, value);
            }
            ShiftKind::Ror => {
                self.asm.shift_cl(ShiftOp::Ror, value);
                self.asm.mov(RCX, value);
            }
        }
    }

    /// The same with the carry-out, which is the last bit shifted out. A
    /// count of zero leaves C unchanged.
    fn shift_by_register_with_carry(&mut self, rm: u8, kind: ShiftKind, rs: u8) {
        let value = Rm::Reg(RDX);
        self.asm.mov(RDX, self.guest(rm));
        self.asm.zero_extend_8(RCX, self.guest(rs));
        // The value is placed so that the carry has a bit next to the
        // result in 64 bits. A count of 33 shifts out zeros or the sign.
        let carry_bit = match kind {
            ShiftKind::Lsl => {
                self.clamp_count(33);
                self.asm.shift_cl_64(ShiftOp::Shl, value);
                32
            }
            ShiftKind::Lsr | ShiftKind::Asr => {
                if kind == ShiftKind::Asr {
                    self.asm.sign_extend_32(RDX, value);
                }
                self.clamp_count(33);
                self.asm.arith_64(Arith::Add, RDX, value);
                self.asm.shift_cl_64(shift_op(kind), value);
                0
            }
            ShiftKind::Ror => {
                self.asm.shift_cl(ShiftOp::Ror, value);
                31
            }
        };
        let unchanged = self.asm.new_label();
        self.asm.test(Rm::Reg(RCX), RCX);
        self.asm.jcc(Cond::Equal, unchanged);
        self.asm.bit_test_64(value, carry_bit);
        self.asm.setcc(Cond::Below, C);
        self.asm.bind(unchanged);
        if matches!(kind, ShiftKind::Lsr | ShiftKind::Asr) {
            self.asm.shift_imm_64(ShiftOp::Shr, value, 1);
        }
        self.asm.mov(RCX, value);
    }

    /// Limits the count in ECX. Uses EAX.
    fn clamp_count(&mut self, limit: u32) {
        self.asm.mov_imm(Rm::Reg(RAX), limit);
        self.asm.arith(Arith::Cmp, RCX, Rm::Reg(RAX));
        self.asm.cmov(Cond::Above, RCX, Rm::Reg(RAX));
    }
}

fn shift_op(kind: ShiftKind) -> ShiftOp {
    match kind {
        ShiftKind::Lsl => ShiftOp::Shl,
        ShiftKind::Lsr => ShiftOp::Shr,
        ShiftKind::Asr => ShiftOp::Sar,
        ShiftKind::Ror => ShiftOp::Ror,
    }
}
