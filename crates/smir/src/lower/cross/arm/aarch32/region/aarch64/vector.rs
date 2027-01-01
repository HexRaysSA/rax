//! Advanced SIMD data processing.
//!
//! Both architectures define the element operations by the same pseudocode,
//! so almost every guest instruction is one host instruction and the store
//! of its result. Arithmetic runs with the control bits that AArch32 fixes
//! for Advanced SIMD.
//!
//! A vector instruction of one doubleword element does not exist. The
//! quadword form replaces it, with zeros in the upper halves, on which no
//! operation saturates.

use super::asm::{Reg, ZR};
use super::{Emitter, HostFeatures, T0, T2};
use crate::lower::cross::arm::aarch32::region::copies::{View, registers};
use crate::lower::cross::arm::aarch32::region::vector::{
    Constant, Crypto, Float, FloatUnary, Integer, Logic, Permute, Product, Unary, Vector,
};

/// Holds the result of an operation of several instructions.
const D: Reg = 0;
/// Hold operands that the code changes first.
const N: Reg = 1;
const M: Reg = 2;
const TEMPORARY: Reg = 3;
/// The first of the registers of a lookup table.
const TABLE: Reg = 4;

/// The fields of instructions with two register operands.
fn two_registers(base: u32, quad: bool, d: Reg, n: Reg) -> u32 {
    base | u32::from(quad) << 30 | u32::from(n) << 5 | u32::from(d)
}

/// The fields of instructions with three register operands.
fn three_registers(base: u32, quad: bool, d: Reg, n: Reg, m: Reg) -> u32 {
    two_registers(base, quad, d, n) | u32::from(m) << 16
}

/// Logical operation of the vector three-same class.
fn logic_base(op: Logic) -> u32 {
    0x0e20_1c00 | (op as u32 >> 2) << 29 | (op as u32 & 3) << 22
}

/// Integer operation of the vector three-same class. `op` is U:opcode.
fn three_same(op: u32, size: u8) -> u32 {
    0x0e20_0400 | (op >> 5) << 29 | u32::from(size) << 22 | (op & 0x1f) << 11
}

/// Floating-point operation of the vector three-same class. `op` is
/// U:a:opcode.
fn three_same_float(op: u32, size: u8) -> u32 {
    let selectors = (op >> 6) << 29 | (op >> 5 & 1) << 23;
    if size == 1 {
        0x0e40_0400 | selectors | (op & 7) << 11
    } else {
        0x0e20_0400 | selectors | (op & 0x1f) << 11
    }
}

/// Floating-point operation of the vector two-register miscellaneous class.
/// `op` is U:a:opcode.
fn miscellaneous_float(op: u32, size: u8) -> u32 {
    let base = if size == 1 { 0x0e78_0800 } else { 0x0e20_0800 };
    base | (op >> 6) << 29 | (op >> 5 & 1) << 23 | (op & 0x1f) << 12
}

/// Operation of the vector three-same extra class. `op` is U:opcode.
fn three_same_extra(op: u32, size: u8) -> u32 {
    0x0e00_8400 | (op >> 4) << 29 | u32::from(size) << 22 | (op & 0xf) << 11
}

/// Whether the host has the instructions for `vector`, or replacements of them.
pub(super) fn is_supported(vector: &Vector, features: &HostFeatures) -> bool {
    let is_half = match *vector {
        Vector::Product { op, .. } => {
            let is_brain_only = matches!(op, Product::Bfdot | Product::Bfmmla);
            return !is_brain_only || features.bf16;
        }
        Vector::FloatUnary {
            op: FloatUnary::Bfcvtn,
            ..
        } => return features.bf16,
        Vector::Float { size, .. }
        | Vector::MultiplyAccumulate { size, .. }
        | Vector::Complex { size, .. }
        | Vector::Step { size, .. }
        | Vector::FloatUnary { size, .. } => size == 1,
        Vector::MultiplyAccumulateLong { .. } => return features.fhm,
        Vector::Shift { op, immediate, .. } => op.is_conversion() && immediate < 32,
        _ => false,
    };
    !is_half || features.fp16
}

impl Emitter {
    /// Emits an operation that [`is_supported`].
    pub(super) fn vector(&mut self, vector: &Vector) {
        if vector.is_floating() {
            self.use_standard_fp();
        }
        match *vector {
            Vector::Logic { op, quad, d, n, m } => {
                if op == Logic::Orr && n == m {
                    let n = self.operand(registers(n, quad));
                    self.result_with_garbage(n, registers(d, quad));
                    return;
                }
                let selects = matches!(op, Logic::Bsl | Logic::Bit | Logic::Bif);
                self.three_operands(logic_base(op), quad, selects, d, n, m);
            }
            Vector::Integer {
                op,
                size,
                quad,
                d,
                n,
                m,
                lane,
            } => {
                let base = three_same(op as u32, size);
                if size == 3 && !quad {
                    self.load_operand(N, registers(n, false));
                    self.load_operand(M, registers(m, false));
                    self.asm.word(three_registers(base, true, D, N, M));
                    self.result_with_garbage(D, registers(d, false));
                    return;
                }
                let result = registers(d, quad);
                let old = self.old_value(result, op.accumulates());
                let n = self.operand(registers(n, quad));
                let m = self.second_operand(m, size, quad, lane);
                let target = self.target(old, result);
                self.asm.word(three_registers(base, quad, target, n, m));
                self.result(target, result);
            }
            Vector::Float {
                op,
                size,
                quad,
                d,
                n,
                m,
                lane,
            } => {
                let result = registers(d, quad);
                let old = self.old_value(result, op.accumulates());
                let n = self.operand(registers(n, quad));
                let m = self.second_operand(m, size, quad, lane);
                let base = three_same_float(op as u32, size);
                let target = self.target(old, result);
                self.asm.word(three_registers(base, quad, target, n, m));
                self.result(target, result);
            }
            Vector::MultiplyAccumulate {
                subtract,
                size,
                quad,
                d,
                n,
                m,
                lane,
            } => {
                let sum = self.update(registers(d, quad));
                let n = self.operand(registers(n, quad));
                let m = self.second_operand(m, size, quad, lane);
                let multiply = three_same_float(Float::Fmul as u32, size);
                self.asm
                    .word(three_registers(multiply, quad, TEMPORARY, n, m));
                let combine = if subtract { Float::Fsub } else { Float::Fadd };
                let combine = three_same_float(combine as u32, size);
                self.asm
                    .word(three_registers(combine, quad, sum, sum, TEMPORARY));
                self.result(sum, registers(d, quad));
            }
            Vector::Step {
                square_root,
                size,
                quad,
                d,
                n,
                m,
            } => {
                self.load_operand(N, registers(n, quad));
                self.load_operand(M, registers(m, quad));
                self.step(square_root, size, quad);
                self.result(D, registers(d, quad));
            }
            Vector::MultiplyAccumulateLong {
                subtract,
                quad,
                d,
                n,
                m,
                lane,
            } => {
                const FMLAL: u32 = 0x0e20_ec00;
                const FMLSL: u32 = 0x0ea0_ec00;
                let words = if quad { 2 } else { 1 };
                let sum = self.update(registers(d, quad));
                let n = self.operand(View { first: n, words });
                let mut m = self.operand(View { first: m, words });
                if let Some(lane) = lane {
                    self.duplicate_element(M, m, 1, lane, false);
                    m = M;
                }
                let base = if subtract { FMLSL } else { FMLAL };
                self.asm.word(three_registers(base, quad, sum, n, m));
                self.result(sum, registers(d, quad));
            }
            Vector::Unary {
                op,
                size,
                quad,
                d,
                m,
            } => {
                let result = registers(d, quad);
                let old = self.old_value(result, op.accumulates());
                let lengthens = op == Unary::Shll;
                let m = self.operand(registers(m, quad && !lengthens || op.narrows()));
                let base = 0x0e20_0800
                    | (op as u32 >> 5) << 29
                    | u32::from(size) << 22
                    | (op as u32 & 0x1f) << 12;
                let target = self.target(old, result);
                self.asm
                    .word(two_registers(base, quad && !lengthens, target, m));
                self.result(target, result);
            }
            Vector::FloatUnary {
                op,
                size,
                quad,
                d,
                m,
            } => {
                let lengthens = op == FloatUnary::Fcvtl;
                let narrows = matches!(op, FloatUnary::Fcvtn | FloatUnary::Bfcvtn);
                let m = self.operand(registers(m, quad && !lengthens || narrows));
                let base = miscellaneous_float(op as u32, size);
                let result = registers(d, quad);
                let target = self.destination(result);
                self.asm
                    .word(two_registers(base, quad && !lengthens, target, m));
                self.result(target, result);
            }
            Vector::Long {
                op,
                size,
                d,
                n,
                m,
                lane,
            } => {
                let narrows = op.narrows();
                let result = registers(d, !narrows);
                let old = self.old_value(result, op.accumulates());
                let n = self.operand(registers(n, narrows || op.is_wide()));
                let m = self.second_operand(m, size, narrows, lane);
                let base = 0x0e20_0000
                    | (op as u32 >> 4) << 29
                    | u32::from(size) << 22
                    | (op as u32 & 0xf) << 12;
                let target = self.target(old, result);
                self.asm.word(three_registers(base, false, target, n, m));
                self.result(target, result);
            }
            Vector::Shift {
                op,
                immediate,
                quad,
                d,
                m,
            } => {
                let base = 0x0f00_0400
                    | (op as u32 >> 5) << 29
                    | u32::from(immediate) << 16
                    | (op as u32 & 0x1f) << 11;
                let result = registers(d, quad);
                let old = self.old_value(result, op.accumulates());
                let has_doublewords = immediate >= 64;
                if has_doublewords && !quad {
                    self.load_operand(M, registers(m, false));
                    let target = self.target(old, result);
                    self.asm.word(two_registers(base, true, target, M));
                    self.result_with_garbage(target, result);
                    return;
                }
                let operand_quad = quad && !op.lengthens();
                let m = self.operand(registers(m, operand_quad || op.narrows()));
                let target = self.target(old, result);
                self.asm.word(two_registers(base, operand_quad, target, m));
                self.result(target, result);
            }
            Vector::Extract {
                byte,
                quad,
                d,
                n,
                m,
            } => {
                let base = 0x2e00_0000 | u32::from(byte) << 11;
                self.three_operands(base, quad, false, d, n, m);
            }
            Vector::Table {
                registers,
                keeps,
                d,
                n,
                m,
            } => self.table(registers, keeps, d, n, m),
            Vector::Duplicate {
                size,
                lane,
                quad,
                d,
                m,
            } => {
                let m = self.operand(registers(m, false));
                let result = registers(d, quad);
                let target = self.destination(result);
                self.duplicate_element(target, m, size, lane, quad);
                self.result(target, result);
            }
            Vector::Constant { op, value, quad, d } => self.combine_constant(op, value, quad, d),
            Vector::Permute {
                op,
                size,
                quad,
                d,
                m,
            } => {
                let (d, m) = (registers(d, quad), registers(m, quad));
                let (first, second) = match op {
                    Permute::Swap => {
                        self.load_operand(N, d);
                        self.load_operand(M, m);
                        self.result(M, d);
                        self.result(N, m);
                        return;
                    }
                    Permute::Transpose => (0x0e00_2800, 0x0e00_6800),
                    Permute::Unzip => (0x0e00_1800, 0x0e00_5800),
                    Permute::Zip => (0x0e00_3800, 0x0e00_7800),
                };
                let size = u32::from(size) << 22;
                let operands = (self.operand(d), self.operand(m));
                for (base, target) in [(first, D), (second, TEMPORARY)] {
                    let (n, m) = operands;
                    self.asm
                        .word(three_registers(base | size, quad, target, n, m));
                }
                self.result(D, d);
                self.result(TEMPORARY, m);
            }
            Vector::Crypto { op, d, n, m } => self.crypto(op, d, n, m),
            Vector::RoundingAccumulate {
                subtract,
                size,
                quad,
                d,
                n,
                m,
                lane,
            } => {
                const SQRDMLAH: u32 = 0b1_0000;
                const SQRDMLSH: u32 = 0b1_0001;
                let sum = self.update(registers(d, quad));
                let n = self.operand(registers(n, quad));
                let m = self.second_operand(m, size, quad, lane);
                let op = if subtract { SQRDMLSH } else { SQRDMLAH };
                let base = three_same_extra(op, size);
                self.asm.word(three_registers(base, quad, sum, n, m));
                self.result(sum, registers(d, quad));
            }
            Vector::Complex {
                op,
                size,
                quad,
                d,
                n,
                m,
                lane,
            } => {
                let result = registers(d, quad);
                let old = self.old_value(result, op.accumulates());
                let n = self.operand(registers(n, quad));
                // A complex number has the size of two elements. A
                // doubleword holds one of two words.
                let lane = lane.filter(|_| size == 1 || quad);
                let m = self.second_operand(m, size + 1, quad, lane);
                let base = three_same_extra(op as u32, size);
                let target = self.target(old, result);
                self.asm.word(three_registers(base, quad, target, n, m));
                self.result(target, result);
            }
            Vector::Product {
                op,
                quad,
                d,
                n,
                m,
                lane,
            } => {
                let size = if op.is_fused() { 1 } else { 2 };
                let sum = self.update(registers(d, quad));
                let n = self.operand(registers(n, quad));
                let m = self.second_operand(m, size, quad, lane);
                self.product(op, quad, sum, n, m);
                self.result(sum, registers(d, quad));
            }
        }
    }

    /// Emits an operation on two registers with its result in a third, of
    /// which it can also use the old value.
    fn three_operands(&mut self, base: u32, quad: bool, reads_target: bool, d: u8, n: u8, m: u8) {
        let result = registers(d, quad);
        let old = self.old_value(result, reads_target);
        let n = self.operand(registers(n, quad));
        let m = self.operand(registers(m, quad));
        let target = self.target(old, result);
        self.asm.word(three_registers(base, quad, target, n, m));
        self.result(target, result);
    }

    /// The host register with the old value of the destination, if the operation
    /// reads it.
    fn old_value(&mut self, destination: View, is_read: bool) -> Option<Reg> {
        is_read.then(|| self.update(destination))
    }

    /// The host register for the result of an operation of one instruction: that
    /// of the `old` value, or another one. Comes after all operands.
    fn target(&mut self, old: Option<Reg>, destination: View) -> Reg {
        old.unwrap_or_else(|| self.destination(destination))
    }

    /// Adds products of `n` and `m` to `d`.
    fn product(&mut self, op: Product, quad: bool, d: Reg, n: Reg, m: Reg) {
        let fields = op as u32;
        let (n, m) = if op == Product::Sudot { (m, n) } else { (n, m) };
        // Bit 30 selects the odd elements, and not the size of the operands.
        let selector = if op.is_fused() {
            op == Product::Bfmlalt
        } else {
            quad
        };
        let word = three_same_extra(fields >> 2 & 0x10 | fields & 0xf, (fields >> 4 & 3) as u8);
        self.asm.word(three_registers(word, selector, d, n, m));
    }

    /// A refinement step of [`N`] and [`M`] with its result in [`D`].
    ///
    /// FRECPS and FRSQRTS do not round the product, so this uses separate
    /// operations. FMULX has no exception for the product of a zero and an
    /// infinity and returns 2 or -2, which no other product of an infinity
    /// is. That product is then replaced by zero.
    fn step(&mut self, square_root: bool, size: u8, quad: bool) {
        const FMULX: u32 = 0b00_11011;
        const FSUB: u32 = Float::Fsub as u32;
        const FMUL: u32 = Float::Fmul as u32;
        /// 8-bit floating-point immediates.
        const HALF: u32 = 0x60;
        const TWO: u32 = 0x00;
        const THREE: u32 = 0x08;
        const BIC: u32 = 0x0e60_1c00;
        const AND: u32 = 0x0e20_1c00;
        const CONSTANT: Reg = 4;
        const DOUBLED: Reg = 5;
        // The top byte of an infinity and of 2 without the sign bit.
        let (infinity, two) = if size == 1 {
            (0xf8, 0x80)
        } else {
            (0xff, 0x80)
        };
        // SHL by 1.
        let double = 0x0f00_5400 | ((8 << size) + 1) << 16;
        let three = |emitter: &mut Self, base: u32, d: Reg, n: Reg, m: Reg| {
            emitter.asm.word(three_registers(base, quad, d, n, m));
        };
        let equal = three_same(Integer::Cmeq as u32, size);

        three(self, three_same_float(FMULX, size), TEMPORARY, N, M);
        // Which products have an infinite operand, and which are 2 or -2.
        for register in [N, M] {
            self.asm
                .word(two_registers(double, quad, register, register));
        }
        three(self, three_same(Integer::Umax as u32, size), N, N, M);
        self.asm
            .word(two_registers(double, quad, DOUBLED, TEMPORARY));
        self.top_byte(CONSTANT, infinity, size, quad);
        three(self, equal, N, N, CONSTANT);
        self.top_byte(CONSTANT, two, size, quad);
        three(self, equal, DOUBLED, DOUBLED, CONSTANT);
        three(self, AND, N, N, DOUBLED);
        three(self, BIC, TEMPORARY, TEMPORARY, N);

        let minuend = if square_root { THREE } else { TWO };
        self.float_immediate(D, minuend, size, quad);
        three(self, three_same_float(FSUB, size), D, D, TEMPORARY);
        if square_root {
            // The difference is far from the smallest normal number, so
            // halving it is exact.
            self.float_immediate(M, HALF, size, quad);
            three(self, three_same_float(FMUL, size), D, D, M);
        }
    }

    /// MOVI of a byte to the top of each halfword or word.
    fn top_byte(&mut self, vd: Reg, byte: u32, size: u8, quad: bool) {
        const HALFWORD_SHIFT_8: u32 = 0b1010;
        const WORD_SHIFT_24: u32 = 0b0110;
        let mode = if size == 1 {
            HALFWORD_SHIFT_8
        } else {
            WORD_SHIFT_24
        };
        self.modified_immediate(0x0f00_0400 | mode << 12, vd, byte, quad);
    }

    /// FMOV (vector, immediate).
    fn float_immediate(&mut self, vd: Reg, immediate: u32, size: u8, quad: bool) {
        let base = if size == 1 { 0x0f00_fc00 } else { 0x0f00_f400 };
        self.modified_immediate(base, vd, immediate, quad);
    }

    /// An instruction with the immediate fields a:b:c and d:e:f:g:h.
    fn modified_immediate(&mut self, base: u32, vd: Reg, immediate: u32, quad: bool) {
        self.asm.word(
            base | u32::from(quad) << 30
                | (immediate >> 5) << 16
                | (immediate & 0x1f) << 5
                | u32::from(vd),
        );
    }

    /// The second operand: a register, or one of its elements in every lane
    /// of [`M`].
    fn second_operand(&mut self, m: u8, size: u8, quad: bool, lane: Option<u8>) -> Reg {
        match lane {
            Some(lane) => {
                let from = self.operand(registers(m, false));
                self.duplicate_element(M, from, size, lane, quad);
                M
            }
            None => self.operand(registers(m, quad)),
        }
    }

    /// DUP (element).
    fn duplicate_element(&mut self, vd: Reg, vn: Reg, size: u8, lane: u8, quad: bool) {
        let selector = (u32::from(lane) << 1 | 1) << size;
        self.asm
            .word(two_registers(0x0e00_0400 | selector << 16, quad, vd, vn));
    }

    /// VTBL and VTBX. The host's table consists of quadwords, so the range
    /// of a table with an odd number of registers ends inside the last one,
    /// whose upper half is zero.
    fn table(&mut self, count: u8, keeps: bool, d: u8, n: u8, m: u8) {
        const TBL: u32 = 0x0e00_0000;
        const TBX: u32 = 0x0e00_1000;
        const MOVI_BYTES: u32 = 0x0f00_e400;
        const CMHI_BYTES: u32 = 0x2e20_3400;
        const BSL: u32 = 0x2e60_1c00;
        let quadwords = count.div_ceil(2);
        for index in 0..quadwords {
            let is_whole = index * 2 + 1 < count;
            self.load_operand(TABLE + index, registers(n + index * 2, is_whole));
        }
        let length = u32::from(quadwords - 1) << 13;
        let is_exact = count % 2 == 0;
        let result = registers(d, false);
        let old = self.old_value(result, keeps && is_exact);
        let m = self.operand(registers(m, false));
        if !keeps || is_exact {
            let base = if keeps { TBX } else { TBL };
            let target = self.target(old, result);
            self.asm
                .word(three_registers(base | length, false, target, TABLE, m));
            self.result(target, result);
            return;
        }
        self.asm
            .word(three_registers(TBL | length, false, N, TABLE, m));
        let bytes = u32::from(count) * 8;
        self.modified_immediate(MOVI_BYTES, TEMPORARY, bytes, false);
        self.asm
            .word(three_registers(CMHI_BYTES, false, D, TEMPORARY, m));
        let old = self.operand(result);
        self.asm.word(three_registers(BSL, false, D, N, old));
        self.result(D, result);
    }

    /// `rd = value`, a constant of 64 bits.
    pub(super) fn constant_x(&mut self, rd: Reg, value: u64, scratch: Reg) {
        let (low, high) = (value as u32, (value >> 32) as u32);
        self.asm.constant(rd, low);
        if high == low {
            self.asm.bfi_x(rd, rd, 32, 32);
        } else if high != 0 {
            self.asm.constant(scratch, high);
            self.asm.bfi_x(rd, scratch, 32, 32);
        }
    }

    fn combine_constant(&mut self, op: Constant, value: u64, quad: bool, d: u8) {
        const DUPLICATE_X: u32 = 0x4e08_0c00;
        let constant = if value == 0 {
            ZR
        } else {
            self.constant_x(T0, value, T2);
            T0
        };
        let result = registers(d, quad);
        let logic = match op {
            Constant::Move if !quad => {
                self.result_from_core(constant, result);
                return;
            }
            Constant::Move => None,
            Constant::Or => Some(Logic::Orr),
            Constant::And => Some(Logic::And),
        };
        let duplicate = DUPLICATE_X | u32::from(constant) << 5;
        let Some(op) = logic else {
            let target = self.destination(result);
            self.asm.word(duplicate | u32::from(target));
            self.result(target, result);
            return;
        };
        self.asm.word(duplicate | u32::from(TEMPORARY));
        let target = self.update(result);
        let base = logic_base(op);
        self.asm
            .word(three_registers(base, quad, target, target, TEMPORARY));
        self.result(target, result);
    }

    fn crypto(&mut self, op: Crypto, d: u8, n: u8, m: u8) {
        let word = match op {
            Crypto::Aese => 0x4e28_4800,
            Crypto::Aesd => 0x4e28_5800,
            Crypto::Aesmc => 0x4e28_6800,
            Crypto::Aesimc => 0x4e28_7800,
            Crypto::Sha1c => 0x5e00_0000,
            Crypto::Sha1p => 0x5e00_1000,
            Crypto::Sha1m => 0x5e00_2000,
            Crypto::Sha1h => 0x5e28_0800,
            Crypto::Sha1su0 => 0x5e00_3000,
            Crypto::Sha1su1 => 0x5e28_1800,
            Crypto::Sha256h => 0x5e00_4000,
            Crypto::Sha256h2 => 0x5e00_5000,
            Crypto::Sha256su0 => 0x5e28_2800,
            Crypto::Sha256su1 => 0x5e00_6000,
            Crypto::Pmull64 => 0x0ee0_e000,
        };
        let has_two_operands = matches!(
            op,
            Crypto::Aese
                | Crypto::Aesd
                | Crypto::Aesmc
                | Crypto::Aesimc
                | Crypto::Sha1h
                | Crypto::Sha1su1
                | Crypto::Sha256su0
        );
        let quad = op != Crypto::Pmull64;
        let is_read = quad && !matches!(op, Crypto::Aesmc | Crypto::Aesimc | Crypto::Sha1h);
        let result = registers(d, true);
        let old = self.old_value(result, is_read);
        let m = self.operand(registers(m, quad));
        if has_two_operands {
            let target = self.target(old, result);
            self.asm.word(two_registers(word, false, target, m));
            self.result(target, result);
        } else {
            let n = self.operand(registers(n, quad));
            let target = self.target(old, result);
            self.asm.word(three_registers(word, false, target, n, m));
            self.result(target, result);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Expected words are from `llvm-mc -triple=aarch64 -mattr=+fullfp16`.
    #[test]
    fn class_encodings_match_the_reference_assembler() {
        let sqrdmulh = three_same(Integer::Sqrdmulh as u32, 1);
        let fcmgt = three_same_float(Float::Fcmgt as u32, 2);
        let fmaxnm_half = three_same_float(Float::Fmaxnm as u32, 1);
        let frsqrte = miscellaneous_float(FloatUnary::Frsqrte as u32, 2);
        let fcvtau_half = miscellaneous_float(FloatUnary::Fcvtau as u32, 1);
        for (word, expected) in [
            // sqrdmulh v0.8h, v1.8h, v2.8h
            (three_registers(sqrdmulh, true, 0, 1, 2), 0x6e62_b420),
            // fcmgt v3.2s, v4.2s, v5.2s
            (three_registers(fcmgt, false, 3, 4, 5), 0x2ea5_e483),
            // fmaxnm v0.4h, v1.4h, v2.4h
            (three_registers(fmaxnm_half, false, 0, 1, 2), 0x0e42_0420),
            // frsqrte v0.4s, v1.4s
            (two_registers(frsqrte, true, 0, 1), 0x6ea1_d820),
            // fcvtau v0.8h, v1.8h
            (two_registers(fcvtau_half, true, 0, 1), 0x6e79_c820),
        ] {
            assert_eq!(word, expected, "{word:#010x}");
        }
    }
}
