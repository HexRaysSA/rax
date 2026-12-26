//! Multiplication, division, saturation, and the packed operations of the DSP
//! extension.

use rax_smir::ir::flags::FlagUpdate;
use rax_smir::ir::ops::OpKind;
use rax_smir::ir::types::ShiftOp;

use super::super::emit::{Emitter, STATUS, W32, W64, imm, shifted, src, x};
use super::super::exit::Result32;
use super::super::kind::{HalfProduct, LongAcc, Parallel};
use crate::cortex_m::execute::alu::Shift;

impl Emitter<'_> {
    pub(super) fn multiply(&mut self, d: u8, n: u8, m: u8, s: bool) {
        if s {
            self.nz = Result32::Host;
        }
        self.define(d);
        self.mul(d, n, m, W32);
        if s {
            self.set_nz(d);
        }
    }

    pub(super) fn multiply_accumulate(&mut self, d: u8, n: u8, m: u8, a: u8, subtract: bool) {
        self.define(d);
        let (dst, acc, src1, src2) = (x(d), x(a), x(n), x(m));
        self.op(if subtract {
            OpKind::MulSub {
                dst,
                acc,
                src1,
                src2,
                width: W32,
            }
        } else {
            OpKind::MulAdd {
                dst,
                acc,
                src1,
                src2,
                width: W32,
            }
        });
    }

    /// The operand as a 64-bit value.
    fn widen(&mut self, n: u8, signed: bool) -> u8 {
        if !signed {
            return n;
        }
        let value = self.temp();
        self.extract(value, n, 0, 32, true);
        value
    }

    pub(super) fn long_multiply(
        &mut self,
        (lo, hi): (u8, u8),
        n: u8,
        m: u8,
        signed: bool,
        acc: LongAcc,
    ) {
        let (n, m) = (self.widen(n, signed), self.widen(m, signed));
        let product = self.temp();
        self.mul(product, n, m, W64);
        match acc {
            LongAcc::None => {}
            LongAcc::Pair => self.accumulate_long(product, lo, hi),
            LongAcc::Halves => {
                self.add(product, product, src(lo), W64);
                self.add(product, product, src(hi), W64);
            }
        }
        self.write_long(lo, hi, product);
    }

    fn accumulate_long(&mut self, value: u8, lo: u8, hi: u8) {
        let accumulator = self.temp();
        self.or(accumulator, lo, shifted(hi, ShiftOp::Lsl, 32), W64);
        self.add(value, value, src(accumulator), W64);
    }

    fn write_long(&mut self, lo: u8, hi: u8, value: u8) {
        self.write(lo, value);
        self.define(hi);
        self.shift_imm(ShiftOp::Lsr, hi, value, 32, W64);
    }

    pub(super) fn divide(&mut self, d: u8, n: u8, m: u8, signed: bool) {
        if self.mode.divide_trap {
            self.replay_unless(m);
        }
        self.define(d);
        let (quot, src1, src2) = (x(d), x(n), src(m));
        let flags = FlagUpdate::None;
        self.op(if signed {
            OpKind::DivS {
                quot,
                rem: None,
                src1,
                src2,
                width: W32,
                flags,
            }
        } else {
            OpKind::DivU {
                quot,
                rem: None,
                src1,
                src2,
                width: W32,
                flags,
            }
        });
    }

    // ------------------------------------------------------------------
    // Halfword multiplies
    // ------------------------------------------------------------------

    /// The 64-bit sum or difference of the selected signed halfword products.
    fn half_products(&mut self, n: u8, m: u8, product: HalfProduct) -> u8 {
        let value = self.temp();
        let operand = self.temp();
        match product {
            HalfProduct::Single { n_top, m_top } => {
                self.extract(value, n, if n_top { 16 } else { 0 }, 16, true);
                self.extract(operand, m, if m_top { 16 } else { 0 }, 16, true);
                self.mul(value, value, operand, W64);
            }
            HalfProduct::Dual { subtract, exchange } => {
                let second = self.temp();
                let (low, high) = if exchange { (16, 0) } else { (0, 16) };
                self.extract(value, n, 0, 16, true);
                self.extract(operand, m, low, 16, true);
                self.mul(value, value, operand, W64);
                self.extract(second, n, 16, 16, true);
                self.extract(operand, m, high, 16, true);
                self.mul(second, second, operand, W64);
                if subtract {
                    self.sub(value, value, src(second), W64);
                } else {
                    self.add(value, value, src(second), W64);
                }
            }
        }
        value
    }

    /// Writes the low word of a 64-bit value, and sets Q when that loses
    /// significant bits.
    fn write_checked(&mut self, d: u8, value: u8, check: bool) {
        if check {
            let lost = self.temp();
            self.extract(lost, value, 0, 32, true);
            self.xor(lost, lost, src(value), W64);
            self.saturated_if(lost);
        }
        self.write(d, value);
    }

    pub(super) fn half_multiply(
        &mut self,
        d: u8,
        n: u8,
        m: u8,
        a: Option<u8>,
        product: HalfProduct,
    ) {
        let value = self.half_products(n, m, product);
        if let Some(a) = a {
            let addend = self.widen(a, true);
            self.add(value, value, src(addend), W64);
        }
        // A single product fits; the sum of two can be 2^31.
        let check = a.is_some() || matches!(product, HalfProduct::Dual { .. });
        self.write_checked(d, value, check);
    }

    pub(super) fn half_multiply_long(
        &mut self,
        (lo, hi): (u8, u8),
        n: u8,
        m: u8,
        product: HalfProduct,
    ) {
        let value = self.half_products(n, m, product);
        self.accumulate_long(value, lo, hi);
        self.write_long(lo, hi, value);
    }

    pub(super) fn wide_multiply(&mut self, d: u8, n: u8, m: u8, a: Option<u8>, m_top: bool) {
        let value = self.widen(n, true);
        let operand = self.temp();
        self.extract(operand, m, if m_top { 16 } else { 0 }, 16, true);
        self.mul(value, value, operand, W64);
        if let Some(a) = a {
            let addend = self.widen(a, true);
            self.add(value, value, shifted(addend, ShiftOp::Lsl, 16), W64);
        }
        self.shift_imm(ShiftOp::Asr, value, value, 16, W64);
        self.write_checked(d, value, a.is_some());
    }

    pub(super) fn high_multiply(
        &mut self,
        d: u8,
        n: u8,
        m: u8,
        a: Option<u8>,
        subtract: bool,
        round: bool,
    ) {
        let value = self.widen(n, true);
        let operand = self.widen(m, true);
        self.mul(value, value, operand, W64);
        if subtract {
            self.op(OpKind::Neg {
                dst: x(value),
                src: x(value),
                width: W64,
                flags: FlagUpdate::None,
            });
        }
        if let Some(a) = a {
            self.add(value, value, shifted(a, ShiftOp::Lsl, 32), W64);
        }
        if round {
            let half = self.temp();
            self.constant(half, 1 << 31);
            self.add(value, value, src(half), W64);
        }
        self.shift_imm(ShiftOp::Lsr, value, value, 32, W64);
        self.write(d, value);
    }

    pub(super) fn difference_sum(&mut self, d: u8, n: u8, m: u8, a: Option<u8>) {
        let sum = self.temp();
        let (value, other) = (self.temp(), self.temp());
        match a {
            Some(a) => self.mov(sum, src(a)),
            None => self.constant(sum, 0),
        }
        for lane in 0..4 {
            self.extract(value, n, 8 * lane, 8, false);
            self.extract(other, m, 8 * lane, 8, false);
            self.sub(value, value, src(other), W64);
            // The magnitude: (value ^ sign) - sign.
            self.shift_imm(ShiftOp::Asr, other, value, 63, W64);
            self.xor(value, value, src(other), W64);
            self.sub(value, value, src(other), W64);
            self.add(sum, sum, src(value), W32);
        }
        self.write(d, sum);
    }

    // ------------------------------------------------------------------
    // Saturation
    // ------------------------------------------------------------------

    /// Saturates a sign-extended 64-bit value to `bits` bits, leaving 32
    /// significant bits. The returned register is nonzero if it saturated.
    /// `scratch` is overwritten.
    fn clamp(&mut self, value: u8, signed: bool, bits: u8, [lost, limit]: [u8; 2]) -> u8 {
        self.shift_imm(ShiftOp::Asr, limit, value, 63, W64);
        if signed {
            self.extract(lost, value, 0, bits, true);
            self.xor(lost, lost, src(value), W64);
            // The maximum, or its complement for a negative value.
            self.xor(limit, limit, imm((1 << (bits - 1)) - 1), W32);
        } else {
            self.shift_imm(ShiftOp::Lsr, lost, value, bits, W64);
            // The maximum, or zero for a negative value.
            self.not(limit, limit, W32);
            self.and(limit, limit, imm((1 << bits) - 1), W32);
        }
        self.select(value, lost, limit, value);
        lost
    }

    pub(super) fn saturate(
        &mut self,
        d: u8,
        n: u8,
        (shift, amount): (Shift, u8),
        signed: bool,
        bits: u8,
    ) {
        let value = self.temp();
        // Bits 31:0 of the shifted operand, sign-extended.
        if shift == Shift::Lsl {
            self.shift_imm(ShiftOp::Lsl, value, n, amount, W32);
            self.extract(value, value, 0, 32, true);
        } else {
            self.extract(value, n, amount.min(31), 32 - amount.min(31), true);
        }
        if signed && bits == 32 {
            self.write(d, value);
            return;
        }
        let scratch = [self.temp(), self.temp()];
        let lost = self.clamp(value, signed, bits, scratch);
        self.saturated_if(lost);
        self.write(d, value);
    }

    pub(super) fn saturate16(&mut self, d: u8, n: u8, signed: bool, bits: u8) {
        let (result, saturated) = (self.temp(), self.temp());
        let value = self.temp();
        let scratch = [self.temp(), self.temp()];
        self.constant(result, 0);
        self.constant(saturated, 0);
        for lane in 0..2 {
            self.extract(value, n, 16 * lane, 16, true);
            let lost = self.clamp(value, signed, bits, scratch);
            self.or(saturated, saturated, src(lost), W64);
            self.insert(result, value, 16 * lane, 16);
        }
        self.saturated_if(saturated);
        self.write(d, result);
    }

    pub(super) fn saturating_add(&mut self, d: u8, n: u8, m: u8, double: bool, subtract: bool) {
        let operand = self.widen(n, true);
        let value = self.widen(m, true);
        let scratch = [self.temp(), self.temp()];
        let saturated = self.temp();
        if double {
            self.shift_imm(ShiftOp::Lsl, operand, operand, 1, W64);
            let lost = self.clamp(operand, true, 32, scratch);
            self.or(saturated, lost, src(lost), W64);
            self.extract(operand, operand, 0, 32, true);
        } else {
            self.constant(saturated, 0);
        }
        if subtract {
            self.sub(value, value, src(operand), W64);
        } else {
            self.add(value, value, src(operand), W64);
        }
        let lost = self.clamp(value, true, 32, scratch);
        self.or(saturated, saturated, src(lost), W64);
        self.saturated_if(saturated);
        self.write(d, value);
    }

    // ------------------------------------------------------------------
    // Packed operations
    // ------------------------------------------------------------------

    pub(super) fn parallel(&mut self, d: u8, n: u8, m: u8, op: Parallel) {
        let bytes = op.op & 3 == 0;
        let (lanes, width) = if bytes { (4, 8) } else { (2, 16) };
        let result = self.temp();
        let (value, other) = (self.temp(), self.temp());
        let greater_equal = self.temp();
        let scratch = [self.temp(), self.temp()];
        self.constant(result, 0);
        if op.kind == 0 {
            self.constant(greater_equal, 0);
        }
        for lane in 0..lanes {
            // ASX (0b010) and SAX (0b110) exchange the halfwords of Rm.
            let (other_lane, subtract) = match op.op {
                0b010 => (1 - lane, lane == 0),
                0b110 => (1 - lane, lane == 1),
                other => (lane, other & 4 != 0),
            };
            self.extract(value, n, width * lane, width, op.signed);
            self.extract(other, m, width * other_lane, width, op.signed);
            if subtract {
                self.sub(value, value, src(other), W64);
            } else {
                self.add(value, value, src(other), W64);
            }
            match op.kind {
                0 => {
                    // The sign, inverted, or the carry of an unsigned sum.
                    if op.signed || subtract {
                        self.shift_imm(ShiftOp::Lsr, other, value, 63, W64);
                        self.xor(other, other, imm(1), W32);
                    } else {
                        self.shift_imm(ShiftOp::Lsr, other, value, width, W64);
                    }
                    if bytes {
                        self.insert(greater_equal, other, lane, 1);
                    } else {
                        self.insert(greater_equal, other, 2 * lane, 1);
                        self.insert(greater_equal, other, 2 * lane + 1, 1);
                    }
                }
                1 => {
                    self.clamp(value, op.signed, width, scratch);
                }
                _ => self.shift_imm(ShiftOp::Asr, value, value, 1, W64),
            }
            self.insert(result, value, width * lane, width);
        }
        if op.kind == 0 {
            self.insert(STATUS, greater_equal, 16, 4);
        }
        self.write(d, result);
    }

    /// SEL: the bytes of Rn where GE is set, and of Rm elsewhere.
    pub(super) fn select_bytes(&mut self, d: u8, n: u8, m: u8) {
        let mask = self.temp();
        let factor = self.temp();
        self.extract(mask, STATUS, 16, 4, false);
        // Bit i of GE moves to bit 8i: the partial products put bit i at
        // i + 7k, which is a multiple of 8 only for k = i.
        self.constant(factor, 0x0020_4081);
        self.mul(mask, mask, factor, W32);
        self.and(mask, mask, imm(0x0101_0101), W32);
        self.constant(factor, 0xFF);
        self.mul(mask, mask, factor, W32);
        self.xor(factor, n, src(m), W32);
        self.and(mask, mask, src(factor), W32);
        self.xor(mask, mask, src(m), W32);
        self.write(d, mask);
    }

    pub(super) fn pack(&mut self, d: u8, n: u8, m: u8, (shift, amount): (Shift, u8), tb: bool) {
        let operand = self.temp();
        if shift == Shift::Lsl {
            self.shift_imm(ShiftOp::Lsl, operand, m, amount, W32);
        } else {
            self.shift_imm(ShiftOp::Asr, operand, m, amount.min(31), W32);
        }
        if tb {
            let value = self.temp();
            self.mov(value, src(n));
            self.insert(value, operand, 0, 16);
            self.write(d, value);
        } else {
            self.insert(operand, n, 0, 16);
            self.write(d, operand);
        }
    }
}
