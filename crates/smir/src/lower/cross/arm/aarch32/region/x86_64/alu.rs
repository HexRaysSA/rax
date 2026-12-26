//! Data-processing instructions.
//!
//! EAX accumulates the result and ECX holds a shifted second operand. MOV
//! and SETcc keep EFLAGS, so the guest flags are stored after the result.

use super::super::op::{AluKind, Dest, Insn, Op, Operand2, ShiftKind, Value, flags};
use super::asm::{Arith, Cond, RAX, RCX, RDX, Reg, Rm, ShiftOp};
use super::{C, Class, Emitter, HostFlags, V, guest};

/// A second operand in a form that arithmetic instructions accept.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Source {
    Operand(Rm),
    Const(u32),
}

impl Emitter {
    pub(super) fn alu(&mut self, insn: &Insn, live: u8) -> Option<Class> {
        match insn.op {
            Op::Alu {
                kind,
                dest,
                rn,
                operand2,
                flags,
            } => self.data_processing(kind, dest, rn, operand2, if flags { live } else { 0 }),
            Op::MoveTop { rd, value } => {
                self.asm.zero_extend_16(RAX, guest(rd));
                self.asm
                    .arith_imm(Arith::Or, Rm::Reg(RAX), u32::from(value) << 16);
                self.asm.store(guest(rd), RAX);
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
        live: u8,
    ) {
        if dest == Dest::None && live == 0 {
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

    fn arithmetic(&mut self, kind: AluKind, dest: Dest, rn: Value, operand2: Operand2, live: u8) {
        let source = self.operand(operand2, false);
        let subtracts = !matches!(kind, AluKind::Add | AluKind::Adc);
        let op = match kind {
            AluKind::Add => Arith::Add,
            AluKind::Adc => Arith::Adc,
            AluKind::Sub | AluKind::Rsb => Arith::Sub,
            _ => Arith::Sbb,
        };
        let (accumulator, source) = if matches!(kind, AluKind::Rsb | AluKind::Rsc) {
            self.load_source(RAX, source);
            let minuend = match rn {
                Value::Reg(register) => Source::Operand(guest(register)),
                Value::Const(constant) => Source::Const(constant),
            };
            (RAX, minuend)
        } else {
            let is_compare = dest == Dest::None && op == Arith::Sub;
            (self.accumulator(dest, rn, is_compare), source)
        };
        match op {
            Arith::Adc => {
                // Negating 1 sets CF, negating 0 clears it.
                self.asm.zero_extend_8(RDX, C);
                self.asm.neg(Rm::Reg(RDX));
            }
            Arith::Sbb => self.asm.arith_imm_8(Arith::Cmp, C, 1),
            _ => {}
        }
        let op = if dest == Dest::None && op == Arith::Sub {
            Arith::Cmp
        } else {
            op
        };
        self.apply(op, accumulator, source);
        if let Dest::Reg(rd) = dest {
            self.asm.store(guest(rd), accumulator);
        }
        if live == 0 {
            return;
        }
        self.store_nz(live);
        if live & flags::C != 0 {
            let carry = if subtracts {
                Cond::AboveEqual
            } else {
                Cond::Below
            };
            self.asm.setcc(carry, C);
        }
        if live & flags::V != 0 {
            self.asm.setcc(Cond::Overflow, V);
        }
        self.keep_host_flags(if subtracts {
            HostFlags::Sub
        } else {
            HostFlags::Add
        });
    }

    /// The register that an operation on `rn` can work in: that of `rn`
    /// itself if it is also the destination or the operation does not write
    /// it (`is_compare`), and EAX with a copy otherwise.
    fn accumulator(&mut self, dest: Dest, rn: Value, is_compare: bool) -> Reg {
        if let Value::Reg(register) = rn
            && let Rm::Reg(host) = guest(register)
            && (dest == Dest::Reg(register) || is_compare)
        {
            return host;
        }
        self.load_value(RAX, rn);
        RAX
    }

    fn logical(&mut self, kind: AluKind, dest: Dest, rn: Value, operand2: Operand2, live: u8) {
        let source = self.operand(operand2, live & flags::C != 0);
        let sets_nz = live & (flags::N | flags::Z) != 0;
        if kind.is_unary() {
            self.load_source(RAX, source);
            if kind == AluKind::Mvn {
                self.asm.not(Rm::Reg(RAX));
            }
            if let Dest::Reg(rd) = dest {
                self.asm.store(guest(rd), RAX);
            }
            if sets_nz {
                self.asm.test(Rm::Reg(RAX), RAX);
            }
        } else {
            let source = match kind {
                AluKind::Bic | AluKind::Orn => self.invert(source),
                _ => source,
            };
            if dest == Dest::None && kind == AluKind::And {
                self.load_value(RAX, rn);
                match source {
                    Source::Operand(operand) => self.asm.test(operand, RAX),
                    Source::Const(constant) => self.asm.test_imm(Rm::Reg(RAX), constant),
                }
            } else {
                let op = match kind {
                    AluKind::Eor => Arith::Xor,
                    AluKind::Orr | AluKind::Orn => Arith::Or,
                    _ => Arith::And,
                };
                let accumulator = self.accumulator(dest, rn, false);
                self.apply(op, accumulator, source);
                if let Dest::Reg(rd) = dest {
                    self.asm.store(guest(rd), accumulator);
                }
            }
        }
        if sets_nz {
            self.store_nz(live);
            self.keep_host_flags(HostFlags::Logical);
        }
    }

    fn apply(&mut self, op: Arith, accumulator: Reg, source: Source) {
        match source {
            Source::Operand(operand) => self.asm.arith(op, accumulator, operand),
            Source::Const(constant) => self.asm.arith_imm(op, Rm::Reg(accumulator), constant),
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
            Operand2::Reg(rm) => return Source::Operand(guest(rm)),
            Operand2::Shift { rm, kind, amount } => {
                self.asm.mov(RCX, guest(rm));
                let carry_flag = match (kind, amount) {
                    (ShiftKind::Lsr, 32) => {
                        self.asm.bit_test(COUNT, 31);
                        if carry {
                            self.asm.setcc(Cond::Below, C);
                        }
                        self.asm.mov_imm(COUNT, 0);
                        false
                    }
                    (ShiftKind::Asr, 32) => {
                        self.asm.shift_imm(ShiftOp::Sar, COUNT, 31);
                        self.asm.bit_test(COUNT, 0);
                        true
                    }
                    _ => {
                        self.asm.shift_imm(shift_op(kind), COUNT, amount);
                        true
                    }
                };
                if carry && carry_flag {
                    self.asm.setcc(Cond::Below, C);
                }
            }
            Operand2::Rrx { rm } => {
                self.asm.mov(RCX, guest(rm));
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

    /// Shifts by the low byte of `rs`, whose values above 31 have a defined
    /// result on Arm and are taken modulo 32 on x86.
    fn shift_by_register(&mut self, rm: u8, kind: ShiftKind, rs: u8) {
        self.asm.mov(RDX, guest(rm));
        self.asm.zero_extend_8(RCX, guest(rs));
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
        self.asm.mov(RDX, guest(rm));
        self.asm.zero_extend_8(RCX, guest(rs));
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
