//! x86-64 integer sequences.

use super::encoding::*;
use super::{A, Assembler, LEA, MOV_LOAD, MOV_STORE};
use crate::lower::cross::riscv::engine::masm::{Alu, Amo, Cc, Gpr, Masm, Shift};

/// `BSF` and `BSR` leave the destination unchanged for a zero source.
const BSF: Op = op(0, 1, 0xbc);
const BSR: Op = op(0, 1, 0xbd);
const TZCNT: Op = op(0xf3, 1, 0xbc);
const LZCNT: Op = op(0xf3, 1, 0xbd);
const POPCNT: Op = op(0xf3, 1, 0xb8);
const ANDN: Op = op(0, 2, 0xf2);
const RORX: Op = op(0xf2, 3, 0xf0);
const MULX: Op = op(0xf2, 2, 0xf6);

/// Opcode extension of the `81 /n` and `83 /n` immediate forms, and the
/// opcode of the register form.
fn arithmetic(op: Alu) -> (u8, u8) {
    match op {
        Alu::Add => (0, 0x03),
        Alu::Or | Alu::OrNot => (1, 0x0b),
        Alu::And | Alu::AndNot => (4, 0x23),
        Alu::Sub => (5, 0x2b),
        Alu::Xor | Alu::XorNot => (6, 0x33),
    }
}

impl Assembler {
    pub(super) fn push(&mut self, reg: Gpr) {
        if reg >= 8 {
            self.code.raw(&[0x41]);
        }
        self.code.raw(&[0x50 | (reg & 7)]);
    }

    pub(super) fn pop(&mut self, reg: Gpr) {
        if reg >= 8 {
            self.code.raw(&[0x41]);
        }
        self.code.raw(&[0x58 | (reg & 7)]);
    }

    /// `ADD`, `OR`, `AND`, `SUB`, `XOR` or `CMP` with an immediate.
    pub(super) fn group_one(&mut self, extension: u8, wide: bool, rm: Rm, value: i32) {
        if let Ok(value) = i8::try_from(value) {
            self.code
                .legacy(basic(0x83).wide(wide), extension, rm, &value.to_le_bytes());
        } else {
            self.code
                .legacy(basic(0x81).wide(wide), extension, rm, &value.to_le_bytes());
        }
    }

    pub(super) fn add_immediate(&mut self, wide: bool, reg: Gpr, value: i64) {
        if let Ok(value) = i32::try_from(value) {
            self.group_one(0, wide, Rm::Reg(reg), value);
        } else {
            self.imm(A, value as u64);
            self.code
                .legacy(basic(0x03).wide(wide), reg, Rm::Reg(A), &[]);
        }
    }

    /// Does not change the condition flags, so zero is not special.
    pub(super) fn load_immediate(&mut self, dst: Gpr, value: u64) {
        if let Ok(value) = u32::try_from(value) {
            if dst >= 8 {
                self.code.raw(&[0x41]);
            }
            self.code.raw(&[0xb8 | (dst & 7)]);
            self.code.raw(&value.to_le_bytes());
        } else if let Ok(value) = i32::try_from(value as i64) {
            self.code.legacy(
                basic(0xc7).wide(true),
                0,
                Rm::Reg(dst),
                &value.to_le_bytes(),
            );
        } else {
            self.code
                .raw(&[0x48 | u8::from(dst >= 8), 0xb8 | (dst & 7)]);
            self.code.raw(&value.to_le_bytes());
        }
    }

    fn invert(&mut self, wide: bool, reg: Gpr) {
        self.code
            .legacy(basic(0xf7).wide(wide), 2, Rm::Reg(reg), &[]);
    }

    /// Uses no register besides the operands.
    pub(super) fn binary(&mut self, op: Alu, wide: bool, dst: Gpr, a: Gpr, b: Gpr) {
        let (_, opcode) = arithmetic(op);
        let opcode = basic(opcode).wide(wide);
        match op {
            Alu::Add if dst != a && dst != b => {
                self.code
                    .legacy(LEA.wide(wide), dst, Rm::Indexed(a, b, 0, 0), &[]);
            }
            Alu::Sub if dst == b && dst != a => {
                self.code
                    .legacy(basic(0xf7).wide(wide), 3, Rm::Reg(dst), &[]);
                self.binary(Alu::Add, wide, dst, dst, a);
            }
            Alu::Add | Alu::And | Alu::Or | Alu::Xor if dst == b => {
                self.code.legacy(opcode, dst, Rm::Reg(a), &[]);
            }
            Alu::Add | Alu::Sub | Alu::And | Alu::Or | Alu::Xor => {
                self.mov(dst, a);
                self.code.legacy(opcode, dst, Rm::Reg(b), &[]);
            }
            Alu::XorNot => {
                self.binary(Alu::Xor, wide, dst, a, b);
                self.invert(wide, dst);
            }
            Alu::AndNot | Alu::OrNot if a == b => {
                let value = if op == Alu::AndNot { 0 } else { u64::MAX };
                self.imm(dst, if wide { value } else { value & 0xffff_ffff });
            }
            Alu::AndNot if self.features.modern => {
                self.code.vex(ANDN.wide(wide), dst, b, Rm::Reg(a), &[]);
            }
            Alu::AndNot | Alu::OrNot if dst == a => {
                // a & !b = !(!a | b) and a | !b = !(!a & b).
                let inner = if op == Alu::AndNot { Alu::Or } else { Alu::And };
                self.invert(wide, dst);
                self.binary(inner, wide, dst, dst, b);
                self.invert(wide, dst);
            }
            Alu::AndNot | Alu::OrNot => {
                self.mov(dst, b);
                self.invert(wide, dst);
                self.code.legacy(opcode, dst, Rm::Reg(a), &[]);
            }
        }
    }

    pub(super) fn binary_immediate(&mut self, op: Alu, wide: bool, dst: Gpr, a: Gpr, value: i64) {
        let value = match op {
            Alu::Sub => value.wrapping_neg(),
            Alu::AndNot | Alu::OrNot | Alu::XorNot => !value,
            _ => value,
        };
        let value = if wide { value } else { i64::from(value as i32) };
        let (extension, _) = arithmetic(op);
        match op {
            Alu::Add | Alu::Sub => {
                let Ok(short) = i32::try_from(value) else {
                    self.imm(A, value as u64);
                    return self.binary(Alu::Add, wide, dst, a, A);
                };
                if short == 0 {
                    self.mov_w(wide, dst, a);
                } else if dst == a {
                    self.group_one(0, wide, Rm::Reg(dst), short);
                } else {
                    self.code.legacy(LEA.wide(wide), dst, Rm::At(a, short), &[]);
                }
            }
            Alu::And | Alu::AndNot => match value {
                -1 => self.mov_w(wide, dst, a),
                0xff => self.extend_bits(dst, a, 8, false),
                0xffff => self.extend_bits(dst, a, 16, false),
                0xffff_ffff => self.mov_w(false, dst, a),
                0..=0xffff_ffff => {
                    self.mov_w(false, dst, a);
                    self.group_one(4, false, Rm::Reg(dst), value as u32 as i32);
                }
                _ => self.immediate_operand(extension, op, wide, dst, a, value),
            },
            Alu::Xor | Alu::XorNot if value == -1 => {
                self.mov(dst, a);
                self.invert(wide, dst);
            }
            _ => self.immediate_operand(extension, op, wide, dst, a, value),
        }
    }

    /// `op` with `value` already complemented for the `*Not` forms.
    fn immediate_operand(
        &mut self,
        extension: u8,
        op: Alu,
        wide: bool,
        dst: Gpr,
        a: Gpr,
        value: i64,
    ) {
        self.mov(dst, a);
        if let Ok(value) = i32::try_from(value) {
            self.group_one(extension, wide, Rm::Reg(dst), value);
        } else {
            let (_, opcode) = arithmetic(op);
            self.imm(A, value as u64);
            self.code
                .legacy(basic(opcode).wide(wide), dst, Rm::Reg(A), &[]);
        }
    }

    pub(super) fn extend_bits(&mut self, dst: Gpr, src: Gpr, bits: u32, signed: bool) {
        match (bits, signed) {
            (64, _) => self.mov(dst, src),
            (32, false) => self.mov_w(false, dst, src),
            (32, true) => {
                self.code
                    .legacy(basic(0x63).wide(true), dst, Rm::Reg(src), &[]);
            }
            (16, false) => self.code.legacy(op(0, 1, 0xb7), dst, Rm::Reg(src), &[]),
            (16, true) => {
                self.code
                    .legacy(op(0, 1, 0xbf).wide(true), dst, Rm::Reg(src), &[]);
            }
            (8, false) => {
                self.code
                    .legacy_byte(op(0, 1, 0xb6), dst, Rm::Reg(src), &[]);
            }
            (8, true) => {
                self.code
                    .legacy_byte(op(0, 1, 0xbe).wide(true), dst, Rm::Reg(src), &[]);
            }
            _ => {
                let unused = 64 - bits;
                let right = if signed { Shift::Sar } else { Shift::Shr };
                self.shift_by_immediate(Shift::Shl, true, dst, src, unused);
                self.shift_by_immediate(right, true, dst, dst, unused);
            }
        }
    }

    fn shift_extension(op: Shift) -> u8 {
        match op {
            Shift::Ror => 1,
            Shift::Shl => 4,
            Shift::Shr => 5,
            Shift::Sar => 7,
        }
    }

    pub(super) fn shift_by_immediate(
        &mut self,
        op: Shift,
        wide: bool,
        dst: Gpr,
        a: Gpr,
        amount: u32,
    ) {
        if amount == 0 {
            return self.mov_w(wide, dst, a);
        }
        let amount = amount as u8;
        if op == Shift::Ror && self.features.modern {
            self.code
                .vex(RORX.wide(wide), dst, 0, Rm::Reg(a), &[amount]);
            return;
        }
        self.mov(dst, a);
        let extension = Self::shift_extension(op);
        self.code
            .legacy(basic(0xc1).wide(wide), extension, Rm::Reg(dst), &[amount]);
    }

    /// Shift `reg` by `cl`.
    pub(super) fn shift_by_count(&mut self, op: Shift, wide: bool, reg: Gpr) {
        let extension = Self::shift_extension(op);
        self.code
            .legacy(basic(0xd3).wide(wide), extension, Rm::Reg(reg), &[]);
    }

    pub(super) fn shift_by_register(
        &mut self,
        op: Shift,
        wide: bool,
        dst: Gpr,
        a: Gpr,
        amount: Gpr,
    ) {
        if self.features.modern && op != Shift::Ror {
            let prefix = match op {
                Shift::Shl => 0x66,
                Shift::Shr => 0xf2,
                _ => 0xf3,
            };
            let shift = super::encoding::op(prefix, 2, 0xf7).wide(wide);
            self.code.vex(shift, dst, amount, Rm::Reg(a), &[]);
            return;
        }
        let mut a = a;
        if amount != RCX {
            if a == RCX {
                if amount == RDX {
                    // XCHG RCX, RDX
                    self.code
                        .legacy(basic(0x87).wide(true), RCX, Rm::Reg(RDX), &[]);
                } else {
                    self.mov(RDX, RCX);
                    self.mov(RCX, amount);
                }
                a = RDX;
            } else {
                self.mov(RCX, amount);
            }
        }
        if dst == RCX {
            self.mov(RDX, a);
            self.shift_by_count(op, wide, RDX);
            self.mov(RCX, RDX);
        } else {
            self.mov(dst, a);
            self.shift_by_count(op, wide, dst);
        }
    }

    pub(super) fn swap_bytes(&mut self, wide: bool, reg: Gpr) {
        let rex = 0x40 | (u8::from(wide) << 3) | u8::from(reg >= 8);
        self.code.raw(&[rex, 0x0f, 0xc8 | (reg & 7)]);
    }

    pub(super) fn leading_zeros(&mut self, wide: bool, dst: Gpr, src: Gpr) {
        if self.features.modern {
            self.code.legacy(LZCNT.wide(wide), dst, Rm::Reg(src), &[]);
            return;
        }
        // 63 - index, or 63 - (-1) for zero.
        let last = if wide { 63 } else { 31 };
        self.imm(A, u64::MAX);
        self.code.legacy(BSR.wide(wide), dst, Rm::Reg(src), &[]);
        let equal = op(0, 1, 0x40 | condition(Cc::Eq)).wide(true);
        self.code.legacy(equal, dst, Rm::Reg(A), &[]);
        self.code
            .legacy(basic(0xf7).wide(true), 3, Rm::Reg(dst), &[]);
        self.group_one(0, true, Rm::Reg(dst), last);
    }

    pub(super) fn trailing_zeros(&mut self, wide: bool, dst: Gpr, src: Gpr) {
        if self.features.modern {
            self.code.legacy(TZCNT.wide(wide), dst, Rm::Reg(src), &[]);
            return;
        }
        self.imm(A, if wide { 64 } else { 32 });
        self.code.legacy(BSF.wide(wide), dst, Rm::Reg(src), &[]);
        let equal = op(0, 1, 0x40 | condition(Cc::Eq)).wide(true);
        self.code.legacy(equal, dst, Rm::Reg(A), &[]);
    }

    pub(super) fn count_ones(&mut self, wide: bool, dst: Gpr, src: Gpr) {
        if self.features.modern {
            self.code.legacy(POPCNT.wide(wide), dst, Rm::Reg(src), &[]);
            return;
        }
        // Sums of 2, 4 and 8 bits, then the sum of all bytes.
        let and = basic(0x23).wide(true);
        let pairs = self.repeated(0x3333_3333_3333_3333);
        self.mov_w(wide, dst, src);
        self.shift_by_immediate(Shift::Shr, true, A, dst, 1);
        let odd = self.repeated(0x5555_5555_5555_5555);
        self.code.legacy(and, A, odd, &[]);
        self.binary(Alu::Sub, true, dst, dst, A);
        self.shift_by_immediate(Shift::Shr, true, A, dst, 2);
        self.code.legacy(and, A, pairs, &[]);
        self.code.legacy(and, dst, pairs, &[]);
        self.binary(Alu::Add, true, dst, dst, A);
        self.shift_by_immediate(Shift::Shr, true, A, dst, 4);
        self.binary(Alu::Add, true, dst, dst, A);
        let nibbles = self.repeated(0x0f0f_0f0f_0f0f_0f0f);
        self.code.legacy(and, dst, nibbles, &[]);
        let ones = self.repeated(0x0101_0101_0101_0101);
        self.code.legacy(op(0, 1, 0xaf).wide(true), dst, ones, &[]);
        self.shift_by_immediate(Shift::Shr, true, dst, dst, 56);
    }

    pub(super) fn reverse_bits(&mut self, wide: bool, dst: Gpr, src: Gpr) {
        self.mov_w(wide, dst, src);
        self.swap_bytes(wide, dst);
        // Exchange neighbouring groups of 4, 2 and 1 bits.
        for (distance, mask) in [
            (4, 0x0f0f_0f0f_0f0f_0f0f),
            (2, 0x3333_3333_3333_3333),
            (1, 0x5555_5555_5555_5555),
        ] {
            self.shift_by_immediate(Shift::Shr, true, A, dst, distance);
            self.binary(Alu::Xor, true, A, A, dst);
            let mask = self.repeated(mask);
            self.code.legacy(basic(0x23).wide(true), A, mask, &[]);
            self.binary(Alu::Xor, true, dst, dst, A);
            self.shift_by_immediate(Shift::Shl, true, A, A, distance);
            self.binary(Alu::Xor, true, dst, dst, A);
        }
    }

    pub(super) fn multiply_high(&mut self, signed: bool, dst: Gpr, a: Gpr, b: Gpr) {
        if !signed && self.features.modern {
            // One factor is in RDX.
            let other = if a == RDX {
                b
            } else if b == RDX {
                a
            } else {
                if dst != RDX {
                    self.mov(A, RDX);
                }
                self.mov(RDX, a);
                b
            };
            self.code
                .vex(MULX.wide(true), dst, dst, Rm::Reg(other), &[]);
            if other == b && a != RDX && dst != RDX {
                self.mov(RDX, A);
            }
            return;
        }
        // The one-operand form multiplies RAX and writes RDX:RAX.
        if dst != RAX {
            self.mov(A, RAX);
        }
        if dst != RDX {
            self.fmov_from_gpr(true, 5, RDX);
        }
        let other = if b == RAX { a } else { b };
        if a != RAX && b != RAX {
            self.mov(RAX, a);
        }
        let extension = if signed { 5 } else { 4 };
        self.code
            .legacy(basic(0xf7).wide(true), extension, Rm::Reg(other), &[]);
        self.mov(dst, RDX);
        if dst != RAX {
            self.mov(RAX, A);
        }
        if dst != RDX {
            self.fmov_to_gpr(true, RDX, 5);
        }
    }

    /// Quotient in RAX and remainder in RDX, with the results of RISC-V where
    /// `DIV` and `IDIV` raise #DE.
    pub(super) fn divide(&mut self, signed: bool, wide: bool, a: Gpr, b: Gpr) {
        debug_assert!(b != RAX && b != RDX);
        let zero = self.new_label();
        let done = self.new_label();
        self.mov_w(wide, RAX, a);
        self.cmp_imm(wide, b, 0);
        self.jump_if(Cc::Eq, zero);
        if signed {
            // MIN / -1 traps, so -1 negates instead.
            let minus_one = self.new_label();
            self.cmp_imm(wide, b, -1);
            self.jump_if(Cc::Eq, minus_one);
            if wide {
                self.code.raw(&[0x48]);
            }
            // CQO or CDQ
            self.code.raw(&[0x99]);
            self.code.legacy(basic(0xf7).wide(wide), 7, Rm::Reg(b), &[]);
            self.jump(done);
            self.bind(minus_one);
            self.code
                .legacy(basic(0xf7).wide(wide), 3, Rm::Reg(RAX), &[]);
            self.imm(RDX, 0);
        } else {
            self.imm(RDX, 0);
            self.code.legacy(basic(0xf7).wide(wide), 6, Rm::Reg(b), &[]);
        }
        self.jump(done);
        self.bind(zero);
        self.mov(RDX, RAX);
        self.imm(RAX, if wide { u64::MAX } else { 0xffff_ffff });
        self.bind(done);
    }

    pub(super) fn set_condition(&mut self, condition: u8, dst: Gpr) {
        self.code
            .legacy_byte(op(0, 1, 0x90 | condition), 0, Rm::Reg(dst), &[]);
        self.extend_bits(dst, dst, 8, false);
    }

    pub(super) fn load_operand(&mut self, dst: Gpr, from: Rm, size: u32, signed: bool) {
        let load = match (size, signed) {
            (1, false) => op(0, 1, 0xb6),
            (1, true) => op(0, 1, 0xbe).wide(true),
            (2, false) => op(0, 1, 0xb7),
            (2, true) => op(0, 1, 0xbf).wide(true),
            (4, false) => MOV_LOAD,
            (4, true) => basic(0x63).wide(true),
            _ => MOV_LOAD.wide(true),
        };
        self.code.legacy(load, dst, from, &[]);
    }

    pub(super) fn store_operand(&mut self, src: Gpr, to: Rm, size: u32) {
        match size {
            1 => self.code.legacy_byte(basic(0x88), src, to, &[]),
            2 => self.code.legacy(op(0x66, 0, 0x89), src, to, &[]),
            4 => self.code.legacy(MOV_STORE, src, to, &[]),
            _ => self.code.legacy(MOV_STORE.wide(true), src, to, &[]),
        }
    }

    /// Opcode of an operation on `size` bytes in registers and memory.
    fn sized(map: u8, opcode: u8, size: u32) -> Op {
        match size {
            1 => op(0, map, opcode & !1),
            2 => op(0x66, map, opcode),
            4 => op(0, map, opcode),
            _ => op(0, map, opcode).wide(true),
        }
    }

    /// Emit a LOCK prefix and an instruction with a memory operand.
    fn locked(&mut self, operation: Op, reg: Gpr, address: Gpr) {
        self.code.raw(&[0xf0]);
        self.code
            .legacy_byte(operation, reg, Rm::At(address, 0), &[]);
    }

    /// Changes `T0`. `address` and `operand` are other registers.
    pub(super) fn atomic(&mut self, op: Amo, size: u32, old: Gpr, address: Gpr, operand: Gpr) {
        debug_assert!(address != RAX && operand != RAX);
        match op {
            Amo::Swap => {
                self.mov(A, operand);
                // XCHG with memory is locked implicitly.
                let exchange = Self::sized(0, 0x87, size);
                self.code.legacy_byte(exchange, A, Rm::At(address, 0), &[]);
                self.mov(RAX, A);
            }
            Amo::Add => {
                self.mov(A, operand);
                self.locked(Self::sized(1, 0xc1, size), A, address);
                self.mov(RAX, A);
            }
            _ => {
                self.load_operand(RAX, Rm::At(address, 0), size, false);
                let retry = self.new_label();
                self.bind(retry);
                self.mov(A, RAX);
                self.combine(op, size, operand);
                self.locked(Self::sized(1, 0xb1, size), A, address);
                self.jump_if(Cc::Ne, retry);
            }
        }
        self.extend_bits(old, RAX, 8 * size, false);
    }

    /// CMPXCHG compares with `T0` and loads it. It writes no upper half on
    /// success, so `T0` must be zero-extended.
    pub(super) fn exchange_if_equal(&mut self, size: u32, address: Gpr, new: Gpr) {
        debug_assert!(address != RAX && new != RAX);
        self.locked(Self::sized(1, 0xb1, size), new, address);
    }

    /// CMPXCHG16B compares with `rdx:rax`, which are `T1` and `T0`, and stores
    /// `rcx:rbx`. `T2` holds the address, `r11` the upper half of the new value
    /// and the frame its lower half. `rbx` can hold a guest register.
    pub(super) fn exchange_pair_if_equal(&mut self, low: i32) {
        const CMPXCHG16B: Op = op(0, 1, 0xc7).wide(true);
        const XCHG: Op = basic(0x87).wide(true);
        self.fmov_from_gpr(true, 4, RBX);
        self.code.legacy(XCHG, A, Rm::Reg(RCX), &[]);
        self.load(RBX, RSP, low, 8, false);
        self.locked(CMPXCHG16B, 1, A);
        // Changes no flags.
        self.fmov_to_gpr(true, RBX, 4);
    }

    /// Combine `r11` with `operand`.
    fn combine(&mut self, op: Amo, size: u32, operand: Gpr) {
        let keep = match op {
            Amo::And => return self.binary(Alu::And, true, A, A, operand),
            Amo::Or => return self.binary(Alu::Or, true, A, A, operand),
            Amo::Xor => return self.binary(Alu::Xor, true, A, A, operand),
            Amo::Add | Amo::Swap => return,
            Amo::Max => Cc::Sge,
            Amo::Min => Cc::Sle,
            Amo::Umax => Cc::Uge,
            Amo::Umin => Cc::Ule,
        };
        self.code
            .legacy_byte(Self::sized(0, 0x3b, size), A, Rm::Reg(operand), &[]);
        let replace = super::encoding::op(0, 1, 0x40 | condition(keep.negate())).wide(true);
        self.code.legacy(replace, A, Rm::Reg(operand), &[]);
    }
}
