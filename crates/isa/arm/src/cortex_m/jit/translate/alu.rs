//! Data processing: the two-operand instructions, shifts, bit fields,
//! extensions, and bit rearrangements.

use rax_smir::ir::flags::FlagUpdate;
use rax_smir::ir::ops::OpKind;
use rax_smir::ir::types::{ShiftOp, SrcOperand};

use super::super::emit::{Emitter, SP, W32, W64, imm, shifted, src, x};
use super::super::exit::{Carry, Result32};
use super::super::kind::{AluOp, Extend, Operand, Unary};
use super::super::plan::flag;
use crate::cortex_m::execute::alu::Shift;

/// A second operand ready for use, with the carry out of its shifter.
struct Shifted {
    value: Value,
    /// `None` leaves APSR.C.
    carry: Option<Carry>,
}

/// A 32-bit operand value.
#[derive(Clone, Copy)]
enum Value {
    Constant(u32),
    Register(u8),
    /// A register shifted by 1 to 31.
    Shifted(u8, ShiftOp, u8),
}

impl Value {
    fn operand(self) -> SrcOperand {
        match self {
            Value::Constant(value) => imm(value),
            Value::Register(n) => src(n),
            Value::Shifted(n, shift, amount) => shifted(n, shift, amount),
        }
    }
}

impl Emitter<'_> {
    /// Computes the second operand. The carry is only computed when
    /// `with_carry`, into the carry register, which the caller must commit.
    fn shifted_operand(&mut self, operand: Operand, with_carry: bool) -> Shifted {
        let (m, shift, amount) = match operand {
            Operand::Imm { value, carry } => {
                return Shifted {
                    value: Value::Constant(value),
                    carry: carry.map(Carry::Known),
                };
            }
            Operand::Reg { m, shift, amount } => (m, shift, amount),
        };
        if shift == Shift::Lsl && amount == 0 {
            return Shifted {
                value: Value::Register(m),
                carry: None,
            };
        }
        // The last bit shifted out.
        let (value, carry_bit) = match (shift, amount) {
            (Shift::Lsl, _) => (Value::Shifted(m, ShiftOp::Lsl, amount), 32 - amount),
            (Shift::Lsr, 32) => (Value::Constant(0), 31),
            (Shift::Lsr, _) => (Value::Shifted(m, ShiftOp::Lsr, amount), amount - 1),
            (Shift::Asr, 32) => (Value::Shifted(m, ShiftOp::Asr, 31), 31),
            (Shift::Asr, _) => (Value::Shifted(m, ShiftOp::Asr, amount), amount - 1),
            (Shift::Ror, _) => (Value::Shifted(m, ShiftOp::Ror, amount), amount - 1),
            (Shift::Rrx, _) => {
                let carry = self.carry_value();
                let value = self.temp();
                self.shift_imm(ShiftOp::Lsr, value, m, 1, W32);
                self.or(value, value, shifted(carry, ShiftOp::Lsl, 31), W32);
                (Value::Register(value), 0)
            }
        };
        let carry = with_carry.then(|| {
            let register = self.carry_register();
            self.extract(register, m, carry_bit, 1, false);
            Carry::Register(register)
        });
        Shifted { value, carry }
    }

    /// The operand value in a register other than its source.
    fn operand_register(&mut self, value: Value) -> u8 {
        match value {
            Value::Register(n) => n,
            Value::Constant(constant) => {
                let register = self.temp();
                self.constant(register, constant);
                register
            }
            Value::Shifted(n, shift, amount) => {
                let register = self.temp();
                self.shift_imm(shift, register, n, amount, W32);
                register
            }
        }
    }

    /// Moves an operand value into `d`.
    fn move_value(&mut self, d: u8, value: Value) {
        match value {
            Value::Constant(constant) => self.constant(d, constant),
            Value::Register(n) if n == d => {}
            Value::Register(n) => self.mov(d, src(n)),
            Value::Shifted(n, shift, amount) => self.shift_imm(shift, d, n, amount, W32),
        }
    }

    pub(super) fn alu(&mut self, op: AluOp, d: Option<u8>, n: u8, operand: Operand, s: bool) {
        if op.is_logical() {
            self.logical(op, d, n, operand, s);
        } else {
            self.arithmetic(op, d, n, operand, s);
        }
    }

    fn logical(&mut self, op: AluOp, d: Option<u8>, n: u8, operand: Operand, s: bool) {
        let wants_result = d.is_some() || (s && self.wants(flag::NZ));
        let Shifted { value, carry } = self.shifted_operand(operand, s && self.wants(flag::C));
        let result = d.unwrap_or(self.result_register());
        if s {
            // The old N and Z are not observed any more.
            self.nz = Result32::Host;
        }
        if wants_result {
            self.define(result);
            match (op, value) {
                (AluOp::Mov, _) => self.move_value(result, value),
                (AluOp::Mvn, Value::Constant(constant)) => self.constant(result, !constant),
                (AluOp::Mvn, _) => {
                    let operand = self.operand_register(value);
                    self.not(result, operand, W32);
                }
                (AluOp::And, _) => self.and(result, n, value.operand(), W32),
                (AluOp::Bic, Value::Constant(constant)) => {
                    self.and(result, n, imm(!constant), W32);
                }
                (AluOp::Bic, _) => self.and_not(result, n, value.operand(), W32),
                (AluOp::Orn, Value::Constant(constant)) => {
                    self.or(result, n, imm(!constant), W32);
                }
                (AluOp::Orn, _) => {
                    let operand = self.operand_register(value);
                    let inverted = self.temp();
                    self.not(inverted, operand, W32);
                    self.or(result, n, src(inverted), W32);
                }
                (AluOp::Eor, _) => self.xor(result, n, value.operand(), W32),
                _ => self.or(result, n, value.operand(), W32),
            }
            if let Some(d) = d {
                self.defined(d);
            }
        }
        if s {
            self.set_nz(result);
            if let Some(carry) = carry {
                self.carry = carry;
            }
        }
    }

    fn arithmetic(&mut self, op: AluOp, d: Option<u8>, n: u8, operand: Operand, s: bool) {
        let value = self.shifted_operand(operand, false).value;
        // N and Z alone follow from the result, except from a stack pointer,
        // which drops its low bits.
        let all_flags =
            s && (self.wants(flag::C | flag::V) || (d == Some(SP) && self.wants(flag::NZ)));
        let result = d.unwrap_or(self.result_register());
        if s {
            self.nz = Result32::Host;
        }
        if d.is_none() && !(s && self.wants(flag::ALL)) {
            return;
        }
        if op.reads_carry() && (all_flags || self.carry == Carry::Host) {
            self.define(result);
            self.carry_arithmetic(op, result, n, value, all_flags);
        } else if op.reads_carry() {
            // n + m + C, or n - m - 1 + C.
            let carry = self.carry_value();
            let operand = self.operand_register(value);
            let sum = self.temp();
            if op == AluOp::Adc {
                self.add(sum, operand, src(carry), W32);
                self.define(result);
                self.add(result, n, src(sum), W32);
            } else {
                self.sub(sum, operand, src(carry), W32);
                self.add(sum, sum, imm(1), W32);
                self.define(result);
                self.sub(result, n, src(sum), W32);
            }
        } else {
            self.define(result);
            self.plain_arithmetic(op, d, n, value, all_flags);
        }
        if let Some(d) = d {
            // Adding a multiple of 4 to the stack pointer keeps it aligned.
            let aligned = n == d && matches!(value, Value::Constant(value) if value & 3 == 0);
            if !aligned {
                self.defined(d);
            }
        }
        if all_flags {
            self.carry = Carry::Host;
        } else if s {
            self.set_nz(result);
        }
    }

    fn carry_arithmetic(&mut self, op: AluOp, result: u8, n: u8, value: Value, all_flags: bool) {
        if all_flags {
            self.carry_to_host();
        }
        let operand = self.operand_register(value);
        let (dst, src1, src2) = (x(result), x(n), src(operand));
        let flags = update(all_flags);
        self.op(if op == AluOp::Adc {
            OpKind::Adc {
                dst,
                src1,
                src2,
                width: W32,
                flags,
            }
        } else {
            OpKind::Sbb {
                dst,
                src1,
                src2,
                width: W32,
                flags,
            }
        });
    }

    fn plain_arithmetic(&mut self, op: AluOp, d: Option<u8>, n: u8, value: Value, all_flags: bool) {
        let result = d.unwrap_or(self.result_register());
        // A rotated register has no arithmetic operand form.
        // Comparisons take 12-bit immediates only.
        let value = match value {
            Value::Shifted(_, ShiftOp::Ror, _) => Value::Register(self.operand_register(value)),
            Value::Constant(0x1000..) if d.is_none() => {
                Value::Register(self.operand_register(value))
            }
            value => value,
        };
        let flags = update(all_flags);
        let width = W32;
        let kind = match (op, value) {
            (AluOp::Rsb, Value::Constant(0)) => OpKind::Neg {
                dst: x(result),
                src: x(n),
                width,
                flags,
            },
            (AluOp::Rsb, _) => OpKind::Sub {
                dst: x(result),
                src1: x(self.operand_register(value)),
                src2: src(n),
                width,
                flags,
            },
            (AluOp::Add, _) if d.is_none() && all_flags => OpKind::Cmn {
                src1: x(n),
                src2: value.operand(),
                width,
            },
            (AluOp::Sub, _) if d.is_none() && all_flags => OpKind::Cmp {
                src1: x(n),
                src2: value.operand(),
                width,
            },
            (AluOp::Add, _) => OpKind::Add {
                dst: x(result),
                src1: x(n),
                src2: value.operand(),
                width,
                flags,
            },
            _ => OpKind::Sub {
                dst: x(result),
                src1: x(n),
                src2: value.operand(),
                width,
                flags,
            },
        };
        self.op(kind);
    }

    /// Shifts by the low byte of `R[m]`.
    pub(super) fn shift_register(&mut self, op: Shift, d: u8, n: u8, m: u8, s: bool) {
        let amount = self.temp();
        self.and(amount, m, imm(0xFF), W32);
        let value = self.temp();
        if s && self.wants(flag::C) {
            self.shift_with_carry(op, value, n, amount);
        } else if op == Shift::Ror {
            self.shift(ShiftOp::Ror, value, n, src(amount), W32);
        } else {
            self.clamp_amount(amount);
            let (shift, source) = match op {
                Shift::Lsl => (ShiftOp::Lsl, n),
                Shift::Lsr => (ShiftOp::Lsr, n),
                _ => {
                    self.extract(value, n, 0, 32, true);
                    (ShiftOp::Asr, value)
                }
            };
            self.shift(shift, value, source, src(amount), W64);
        }
        if s {
            self.nz = Result32::Host;
        }
        // The write keeps the low 32 bits.
        self.write(d, value);
        if s {
            self.set_nz(d);
        }
    }

    /// Makes a shift amount of 64 to 255 at least 61 modulo 64, which the
    /// 64-bit host shifts reduce it to.
    fn clamp_amount(&mut self, amount: u8) {
        let high = self.temp();
        self.shift_imm(ShiftOp::Lsr, high, amount, 6, W64);
        self.op(OpKind::Neg {
            dst: x(high),
            src: x(high),
            width: W64,
            flags: FlagUpdate::None,
        });
        self.or(amount, amount, src(high), W64);
    }

    /// Computes a shift of `R[n]` by `amount` (0 to 255) into the low 32 bits
    /// of `value`, and its carry out, which is the old carry for a shift by 0.
    fn shift_with_carry(&mut self, op: Shift, value: u8, n: u8, amount: u8) {
        let old = self.carry_value();
        let register = self.carry_register();
        match op {
            Shift::Lsl => {
                // The carry is bit 32 of {C, R[n]}.
                self.or(value, n, shifted(old, ShiftOp::Lsl, 32), W64);
                self.clamp_amount(amount);
                self.shift(ShiftOp::Lsl, value, value, src(amount), W64);
                self.extract(register, value, 32, 1, false);
            }
            Shift::Lsr | Shift::Asr => {
                // The carry is bit 0 of {R[n], C}.
                let shift = if op == Shift::Lsr {
                    self.or(value, old, shifted(n, ShiftOp::Lsl, 1), W64);
                    ShiftOp::Lsr
                } else {
                    self.extract(value, n, 0, 32, true);
                    self.or(value, old, shifted(value, ShiftOp::Lsl, 1), W64);
                    ShiftOp::Asr
                };
                self.clamp_amount(amount);
                self.shift(shift, value, value, src(amount), W64);
                self.and(register, value, imm(1), W64);
                self.shift_imm(ShiftOp::Lsr, value, value, 1, W64);
            }
            Shift::Ror | Shift::Rrx => {
                self.shift(ShiftOp::Ror, value, n, src(amount), W32);
                let sign = self.temp();
                self.shift_imm(ShiftOp::Lsr, sign, value, 31, W32);
                self.select(register, amount, sign, old);
            }
        }
        self.carry = Carry::Register(register);
    }

    pub(super) fn bit_field(&mut self, d: u8, n: u8, lsb: u8, width: u8, signed: bool) {
        self.define(d);
        self.op(OpKind::Bfx {
            dst: x(d),
            src: x(n),
            lsb,
            width_bits: width,
            sign_extend: signed,
            op_width: W32,
        });
    }

    pub(super) fn bit_insert(&mut self, d: u8, n: Option<u8>, lsb: u8, width: u8) {
        self.define(d);
        match n {
            Some(n) if width == 32 => {
                if n != d {
                    self.mov(d, src(n));
                }
            }
            Some(n) => self.insert(d, n, lsb, width),
            None => {
                let mask = (u32::MAX >> (32 - width)) << lsb;
                self.and(d, d, imm(!mask), W32);
            }
        }
    }

    pub(super) fn extend(
        &mut self,
        d: u8,
        n: Option<u8>,
        m: u8,
        rotate: u8,
        what: Extend,
        signed: bool,
    ) {
        let value = self.temp();
        match what {
            Extend::Byte => self.extend_field(value, m, rotate, 8, signed),
            Extend::Half if rotate <= 16 => self.extend_field(value, m, rotate, 16, signed),
            Extend::Half => {
                self.shift_imm(ShiftOp::Ror, value, m, rotate, W32);
                self.extend_field(value, value, 0, 16, signed);
            }
            Extend::DualByte => {
                self.extend_bytes(value, n, m, rotate, signed);
                self.write(d, value);
                return;
            }
        }
        if let Some(n) = n {
            self.add(value, value, src(n), W32);
        }
        self.write(d, value);
    }

    pub(super) fn extend_field(&mut self, d: u8, n: u8, lsb: u8, width: u8, signed: bool) {
        self.op(OpKind::Bfx {
            dst: x(d),
            src: x(n),
            lsb,
            width_bits: width,
            sign_extend: signed,
            op_width: W32,
        });
    }

    /// Extends bytes 0 and 2 of the rotated operand to halfwords and adds the
    /// halfwords of `n`.
    fn extend_bytes(&mut self, value: u8, n: Option<u8>, m: u8, rotate: u8, signed: bool) {
        let rotated = self.temp();
        self.shift_imm(ShiftOp::Ror, rotated, m, rotate, W32);
        if n.is_none() && !signed {
            self.and(value, rotated, imm(0x00FF_00FF), W32);
            return;
        }
        let high = self.temp();
        self.extend_field(value, rotated, 0, 8, signed);
        self.extend_field(high, rotated, 16, 8, signed);
        if let Some(n) = n {
            // Carries out of the low halfword are discarded by the insertion.
            self.add(value, value, src(n), W32);
            self.add(high, high, shifted(n, ShiftOp::Lsr, 16), W32);
        }
        self.insert(value, high, 16, 16);
    }

    pub(super) fn unary(&mut self, d: u8, m: u8, op: Unary) {
        let value = self.temp();
        let (dst, source) = (x(value), x(m));
        let width = W32;
        match op {
            Unary::Rbit => self.op(OpKind::Rbit {
                dst,
                src: source,
                width,
            }),
            Unary::Clz => self.op(OpKind::Clz {
                dst,
                src: source,
                width,
            }),
            Unary::Rev | Unary::Rev16 | Unary::Revsh => self.op(OpKind::Bswap {
                dst,
                src: source,
                width,
            }),
        }
        match op {
            Unary::Rev16 => self.shift_imm(ShiftOp::Ror, value, value, 16, W32),
            Unary::Revsh => self.shift_imm(ShiftOp::Asr, value, value, 16, W32),
            Unary::Rev | Unary::Rbit | Unary::Clz => {}
        }
        self.write(d, value);
    }

    pub(super) fn move_top(&mut self, d: u8, imm16: u16) {
        self.define(d);
        self.and(d, d, imm(0xFFFF), W32);
        self.or(d, d, imm(u32::from(imm16) << 16), W32);
    }
}

fn update(all: bool) -> FlagUpdate {
    if all {
        FlagUpdate::All
    } else {
        FlagUpdate::None
    }
}
