//! High products, carries and fixed-point arithmetic of vector elements.
//!
//! Fixed-point results round to nearest, ties up, in line. The other rounding
//! modes have code of their own out of the way. Instructions that saturate
//! collect the saturated elements while they compute.

use super::masm::{Alu, Cc, Label, Lane, Masm, Shift, Simd};
use super::values::csr;
use super::vector_plan::{FixedRounding, Kind, Work, funct3};
use super::{Engine, frame, unsupported};
use crate::lower::LowerError;

const VCSR_NUMBER: u16 = 0x00f;
/// `vxrm` in `vcsr`. Zero rounds to nearest, ties up.
const ROUNDING_BITS: i64 = 0b110;
const ROUND_NEAREST_EVEN: i64 = 0b010;
const ROUND_DOWN: i64 = 0b100;

/// Frame slot for the saturated lanes of a group with more than 64 elements.
const SATURATED: i32 = frame::OUTGOING + 16;

/// Right shift with rounding.
#[derive(Clone, Copy)]
struct RoundedShift {
    rounding: FixedRounding,
    op: Shift,
    /// Element size.
    bits: u32,
}

/// How far to shift.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Amount {
    /// The same constant below the element size for every element.
    Constant(u32),
    /// The lowest bits of the lanes.
    Lanes(Simd),
}

impl<'a, M: Masm> Engine<'a, M> {
    /// Continue here when `vxrm` rounds to nearest, ties up.
    pub(super) fn select_rounding(&mut self, work: Work<'a>) -> Result<(), LowerError> {
        let vcsr = self.value(csr(VCSR_NUMBER), M::T0)?;
        let other = self.cold(move |e| {
            let vcsr = e.value(csr(VCSR_NUMBER), M::T0)?;
            let to_even = e.rounded_path(work, FixedRounding::NearestEven);
            let to_odd = e.rounded_path(work, FixedRounding::Odd);
            e.m.alu_imm(Alu::And, true, M::T0, vcsr, ROUNDING_BITS);
            e.m.cmp_imm(true, M::T0, ROUND_NEAREST_EVEN);
            e.m.jump_if(Cc::Eq, to_even);
            e.m.cmp_imm(true, M::T0, ROUND_DOWN);
            e.m.jump_if(Cc::Ne, to_odd);
            e.lower_registers(Work {
                rounding: FixedRounding::Down,
                ..work
            })?;
            e.m.jump(work.done);
            Ok(())
        });
        self.m.test_imm(vcsr, ROUNDING_BITS as u64);
        self.m.jump_if(Cc::Ne, other);
        Ok(())
    }

    /// Execute the instruction with `rounding` and continue after it.
    fn rounded_path(&mut self, work: Work<'a>, rounding: FixedRounding) -> Label {
        self.cold(move |e| {
            e.lower_registers(Work { rounding, ..work })?;
            e.m.jump(work.done);
            Ok(())
        })
    }

    /// Prepare to collect saturated elements. With `partial` only the active
    /// elements in `T0` and `T2` will count. More than 64 elements are collected
    /// as lanes in the frame, because `T2` describes the upper ones. Changes
    /// `V3`.
    pub(super) fn start_saturation(&mut self, most: u32, partial: bool) {
        if most <= 64 {
            self.m.imm(M::T2, 0);
            return;
        }
        self.m.vzero(M::V3);
        self.m.fstore(M::V3, M::FRAME, SATURATED, 16);
        if !partial {
            self.m.imm(M::T0, u64::MAX);
            self.m.imm(M::T2, u64::MAX);
        }
    }

    /// Set `vxsat` when an element was saturated. The parameters are those of
    /// [`Self::start_saturation`].
    pub(super) fn finish_saturation(&mut self, most: u32, partial: bool) -> Result<(), LowerError> {
        if most > 64 {
            self.m.load(M::T1, M::FRAME, SATURATED, 8, false);
            self.m.load(M::T2, M::FRAME, SATURATED + 8, 8, false);
            self.m.alu(Alu::Or, true, M::T2, M::T2, M::T1);
        } else if partial {
            self.m.alu(Alu::And, true, M::T2, M::T2, M::T0);
        }
        let vcsr = self.value(csr(VCSR_NUMBER), M::T0)?;
        self.m.cmp_imm(true, M::T2, 0);
        self.m.set(Cc::Ne, M::T1);
        self.m.alu(Alu::Or, true, M::T1, M::T1, vcsr);
        self.define(csr(VCSR_NUMBER), M::T1)
    }

    /// Add the lanes that are zero in `exact` to the saturated elements. Lane 0
    /// is element `first`. Changes `exact` and `spare`.
    fn note_saturated_lanes(&mut self, most: u32, bits: u32, first: u32, exact: Simd, spare: Simd) {
        if most > 64 {
            self.active_lanes(bits, spare, first / (128 / bits));
            self.m.lanes(Lane::AndNot, 64, exact, spare, exact);
            self.m.fload(spare, M::FRAME, SATURATED, 16);
            self.m.lanes(Lane::Or, 64, exact, exact, spare);
            self.m.fstore(exact, M::FRAME, SATURATED, 16);
            return;
        }
        let all = (1i64 << (128 / bits)) - 1;
        self.m.lane_mask_to_gpr(bits, M::T1, exact);
        self.m.alu_imm(Alu::Xor, true, M::T1, M::T1, all);
        if first != 0 {
            self.m.shift_imm(Shift::Shl, true, M::T1, M::T1, first);
        }
        self.m.alu(Alu::Or, true, M::T2, M::T2, M::T1);
    }

    /// Lane mask of register `i` from the bits of `v0`. Changes `T1`.
    pub(super) fn mask_operand(&mut self, bits: u32, i: u32, mask: Simd) {
        let source = self.vector_operand(0, mask);
        let lanes = 128 / bits;
        let first = i * lanes;
        if first + lanes <= bits {
            self.m.lane_mask_from_bits(bits, mask, source, first);
        } else {
            // These registers have 8 or 16 lanes.
            self.m.extract_lane(lanes, M::T1, source, i);
            self.m.lane_mask_from_gpr(bits, mask, M::T1, 0);
        }
    }

    /// Compute destination register `i` in `out` under the rules of `compute`.
    pub(super) fn compute_fixed(
        &mut self,
        work: &Work<'a>,
        i: u32,
        out: Simd,
    ) -> Result<(), LowerError> {
        let bits = work.bits();
        let vs2 = work.insn.rs2 + i as u8;
        match work.plan.kind {
            Kind::MulHigh(signed_a, signed_b) => {
                let a = self.vector_operand(vs2, M::V0);
                let b = self.second_operand(work, i);
                self.high_products(bits, signed_a && signed_b, M::V2, a, b);
                if signed_a != signed_b {
                    // A negative first operand was taken as 2^bits larger.
                    self.m.lanes_shift_imm(Shift::Sar, bits, M::V3, a, bits - 1);
                    self.m.lanes(Lane::And, 64, M::V3, M::V3, b);
                    self.m.lanes(Lane::Sub, bits, M::V2, M::V2, M::V3);
                }
                self.m.vmov(out, M::V2);
            }
            Kind::WidenMulMixed(first_signed, accumulate) => {
                let high = i % 2 == 1;
                let a = self.vector_operand(work.insn.rs2 + (i / 2) as u8, M::V0);
                let b = if work.has_scalar() {
                    M::V1
                } else {
                    self.vector_operand(work.insn.rs1 + (i / 2) as u8, M::V2)
                };
                self.m.widen_mul(bits, false, high, M::V3, a, b);
                // A negative operand was taken as 2^bits larger. The scratch
                // register of the signed operand holds the difference.
                let (signed, other, excess) = if first_signed {
                    (a, b, M::V0)
                } else {
                    (b, a, M::V2)
                };
                self.m
                    .lanes_shift_imm(Shift::Sar, bits, excess, signed, bits - 1);
                self.m.lanes(Lane::And, 64, excess, excess, other);
                self.m.widen(bits, false, high, excess, excess);
                self.m
                    .lanes_shift_imm(Shift::Shl, 2 * bits, excess, excess, bits);
                self.m.lanes(Lane::Sub, 2 * bits, M::V3, M::V3, excess);
                if accumulate {
                    let vd = self.vector_operand(work.insn.rd + i as u8, M::V2);
                    self.m.lanes(Lane::Add, 2 * bits, out, vd, M::V3);
                } else {
                    self.m.vmov(out, M::V3);
                }
            }
            Kind::WithCarry(subtract) => {
                self.mask_operand(bits, i, M::V2);
                let a = self.vector_operand(vs2, M::V0);
                let b = self.second_operand(work, i);
                // A set lane of the mask is -1.
                let (first, second) = if subtract {
                    (Lane::Sub, Lane::Add)
                } else {
                    (Lane::Add, Lane::Sub)
                };
                self.m.lanes(first, bits, M::V3, a, b);
                self.m.lanes(second, bits, out, M::V3, M::V2);
            }
            Kind::Average(subtract, signed) => self.average(work, subtract, signed, i, out),
            Kind::RoundShift(op) => {
                let a = self.vector_operand(vs2, M::V0);
                let amount = if work.has_immediate() {
                    Amount::Constant(u32::from(work.insn.rs1) & (bits - 1))
                } else {
                    Amount::Lanes(self.second_operand(work, i))
                };
                let rounding = work.rounding;
                self.rounded_shift(RoundedShift { rounding, op, bits }, out, a, amount);
            }
            Kind::Saturate(subtract, signed) => {
                let a = self.vector_operand(vs2, M::V0);
                let b = self.second_operand(work, i);
                let wrapping = if subtract { Lane::Sub } else { Lane::Add };
                self.m.lanes(wrapping, bits, M::V2, a, b);
                self.m.lanes_saturating(subtract, signed, bits, M::V3, a, b);
                self.m.lanes(Lane::CmpEq, bits, M::V2, M::V2, M::V3);
                let first = i * (128 / bits);
                self.note_saturated_lanes(work.most(), bits, first, M::V2, M::V0);
                self.m.vmov(out, M::V3);
            }
            Kind::FractionalMul if bits == 64 => self.fractional_products(work, i, out),
            Kind::Clip(_) | Kind::FractionalMul => self.compute_clipped(work, i, out)?,
            Kind::DotBytes(first_signed, second_signed) => {
                let mut b = self.vector_operand(vs2, M::V0);
                if work.plan.masked {
                    // A mask bit selects one product, so it clears a factor.
                    self.mask_operand(8, i, M::V2);
                    self.m.lanes(Lane::And, 64, M::V2, M::V2, b);
                    b = M::V2;
                }
                let a = self.second_operand(work, i);
                let old = self.vector_operand(work.insn.rd + i as u8, M::V3);
                self.m.vmov(M::V3, old);
                self.m.dot_bytes([first_signed, second_signed], M::V3, a, b);
                self.m.vmov(out, M::V3);
            }
            other => return unsupported(format_args!("fixed-point form of {other:?}")),
        }
        Ok(())
    }

    /// Products of 64-bit fractions, for which the host has no lanes of twice the
    /// width. The upper 65 of the 128 bits are the result.
    fn fractional_products(&mut self, work: &Work<'a>, i: u32, out: Simd) {
        const LANES: u32 = 2;
        let bits = work.bits();
        let a = self.vector_operand(work.insn.rs2 + i as u8, M::V0);
        let b = self.second_operand(work, i);
        // Only the product of -1 and -1 is no fraction.
        self.m.splat_constant(bits, M::V3, 1 << 63);
        self.m.lanes(Lane::CmpEq, bits, M::V2, a, M::V3);
        self.m.lanes(Lane::CmpEq, bits, M::V3, b, M::V3);
        self.m.lanes(Lane::And, 64, M::V2, M::V2, M::V3);

        // These can hold the active and the saturated elements.
        let kept = [(M::T0, frame::OUTGOING), (M::T2, frame::OUTGOING + 8)];
        for (register, slot) in kept {
            self.m.store(register, M::FRAME, slot, 8);
        }
        for lane in 0..LANES {
            self.m.extract_lane(bits, M::T0, a, lane);
            self.m.extract_lane(bits, M::T1, b, lane);
            self.m.mul_high(true, M::T2, M::T0, M::T1);
            self.m.mul(true, M::T0, M::T0, M::T1);
            self.m.shift_imm(Shift::Shl, true, M::T2, M::T2, 1);
            self.m.shift_imm(Shift::Shr, true, M::T1, M::T0, 63);
            self.m.alu(Alu::Or, true, M::T2, M::T2, M::T1);
            self.round_fraction(work.rounding);
            self.m.insert_lane(bits, M::V3, lane, M::T2);
        }
        for (register, slot) in kept {
            self.m.load(register, M::FRAME, slot, 8, false);
        }

        // The product of -1 and -1 became the smallest number. Less one it is
        // the largest one.
        self.m.lanes(Lane::Add, bits, M::V3, M::V3, M::V2);
        self.m.vzero(M::V0);
        self.m.lanes(Lane::CmpEq, bits, M::V2, M::V2, M::V0);
        self.note_saturated_lanes(work.most(), bits, i * LANES, M::V2, M::V0);
        self.m.vmov(out, M::V3);
    }

    /// Round the upper 65 bits of a product in `T2`, whose lower 64 bits are in
    /// `T0`. Bit 63 of these belongs to both. Changes `T0`, `T1` and `SPARE`.
    fn round_fraction(&mut self, rounding: FixedRounding) {
        match rounding {
            FixedRounding::Down => {}
            FixedRounding::NearestUp => {
                self.m.shift_imm(Shift::Shr, true, M::T1, M::T0, 62);
                self.m.alu_imm(Alu::And, true, M::T1, M::T1, 1);
                self.m.alu(Alu::Add, true, M::T2, M::T2, M::T1);
            }
            FixedRounding::NearestEven => {
                // The bits that are dropped, plus one for an odd result, exceed
                // half of the last place if this sum has its highest bit.
                self.m.shift_imm(Shift::Shl, true, M::T0, M::T0, 1);
                self.m.shift_imm(Shift::Shr, true, M::T0, M::T0, 1);
                self.m.alu_imm(Alu::And, true, M::T1, M::T2, 1);
                self.m.alu(Alu::Add, true, M::T0, M::T0, M::T1);
                self.m.imm(M::T1, (1 << 62) - 1);
                self.m.alu(Alu::Add, true, M::T0, M::T0, M::T1);
                self.m.shift_imm(Shift::Shr, true, M::T0, M::T0, 63);
                self.m.alu(Alu::Add, true, M::T2, M::T2, M::T0);
            }
            FixedRounding::Odd => {
                self.m.shift_imm(Shift::Shl, true, M::T0, M::T0, 1);
                self.m.cmp_imm(true, M::T0, 0);
                self.m.set(Cc::Ne, M::T1);
                self.m.alu(Alu::Or, true, M::T2, M::T2, M::T1);
            }
        }
    }

    /// Upper halves of the products. Changes `V3`.
    fn high_products(&mut self, bits: u32, signed: bool, out: Simd, a: Simd, b: Simd) {
        if bits == 64 {
            for lane in 0..2 {
                self.m.extract_lane(64, M::T1, a, lane);
                self.m.extract_lane(64, M::T2, b, lane);
                self.m.mul_high(signed, M::T1, M::T1, M::T2);
                self.m.insert_lane(64, out, lane, M::T1);
            }
            return;
        }
        for (part, high) in [(out, false), (M::V3, true)] {
            self.m.widen_mul(bits, signed, high, part, a, b);
            self.m
                .lanes_shift_imm(Shift::Shr, 2 * bits, part, part, bits);
        }
        self.m.narrow(bits, out, out, M::V3);
    }

    /// Half of the sum or difference, computed without the carry bit.
    fn average(&mut self, work: &Work<'a>, subtract: bool, signed: bool, i: u32, out: Simd) {
        let bits = work.bits();
        let a = self.vector_operand(work.insn.rs2 + i as u8, M::V0);
        let b = self.second_operand(work, i);
        let halve = if signed { Shift::Sar } else { Shift::Shr };
        self.m.lanes(Lane::Xor, 64, M::V2, a, b);
        self.m.lanes_shift_imm(halve, bits, M::V3, M::V2, 1);
        if work.rounding == FixedRounding::NearestUp {
            if subtract {
                // a - b = (a ^ b) - 2 * (b & !a)
                self.m.lanes(Lane::Sub, bits, M::V2, M::V2, M::V3);
                self.m.lanes(Lane::AndNot, 64, M::V3, b, a);
                self.m.lanes(Lane::Sub, bits, out, M::V2, M::V3);
            } else {
                // a + b = 2 * (a | b) - (a ^ b)
                self.m.lanes(Lane::Or, 64, M::V2, a, b);
                self.m.lanes(Lane::Sub, bits, out, M::V2, M::V3);
            }
            return;
        }
        // a + b = 2 * (a & b) + (a ^ b), a - b = (a ^ b) - 2 * (b & !a)
        let down = work.rounding == FixedRounding::Down;
        let half = if down { out } else { M::V3 };
        if subtract {
            self.m.lanes(Lane::AndNot, 64, M::V0, b, a);
            self.m.lanes(Lane::Sub, bits, half, M::V3, M::V0);
        } else {
            self.m.lanes(Lane::And, 64, M::V0, a, b);
            self.m.lanes(Lane::Add, bits, half, M::V3, M::V0);
        }
        if down {
            return;
        }
        // Bit 0 of `a ^ b` is the bit shifted out, always half of the lowest
        // bit that is left.
        self.m.splat_constant(bits, M::V0, 1);
        self.m.lanes(Lane::And, 64, M::V2, M::V2, M::V0);
        if work.rounding == FixedRounding::Odd {
            self.m.lanes(Lane::Or, 64, out, M::V3, M::V2);
        } else {
            self.m.lanes(Lane::And, 64, M::V2, M::V2, M::V3);
            self.m.lanes(Lane::Add, bits, out, M::V3, M::V2);
        }
    }

    fn shift_lanes(&mut self, op: Shift, bits: u32, dst: Simd, a: Simd, amount: Amount) {
        match amount {
            Amount::Constant(amount) => self.m.lanes_shift_imm(op, bits, dst, a, amount),
            Amount::Lanes(amounts) => self.m.lanes_shift(op, bits, dst, a, amounts),
        }
    }

    /// Shift right and round. Changes `V0`, `V2` and `V3`, one of which may hold
    /// `a`, but not the amounts.
    fn rounded_shift(&mut self, shift: RoundedShift, out: Simd, a: Simd, amount: Amount) {
        let RoundedShift { rounding, op, bits } = shift;
        if amount == Amount::Constant(0) {
            self.m.vmov(out, a);
            return;
        }
        // `a` stays in `last` until `last` is written.
        let (first, last) = if a == M::V2 {
            (M::V0, M::V2)
        } else {
            (M::V2, M::V0)
        };
        match rounding {
            FixedRounding::Down => self.shift_lanes(op, bits, out, a, amount),
            FixedRounding::NearestUp => {
                if let Amount::Constant(amount) = amount {
                    // (x + 1) >> 1 = x - (x >> 1) without the carry.
                    self.m.lanes_shift_imm(op, bits, first, a, amount - 1);
                    self.m.lanes_shift_imm(op, bits, M::V3, first, 1);
                    self.m.lanes(Lane::Sub, bits, out, first, M::V3);
                    return;
                }
                self.last_bit_shifted_out(bits, first, a, amount);
                self.shift_lanes(op, bits, M::V3, a, amount);
                self.m.splat_constant(bits, last, 1);
                self.m.lanes(Lane::And, 64, first, first, last);
                self.m.lanes(Lane::Add, bits, out, M::V3, first);
            }
            FixedRounding::NearestEven => {
                // The bits shifted out are a tie when they are 0b10...0. A shift
                // by 0 takes the lowest value for a tie, which is even and has
                // no bit shifted out.
                match amount {
                    Amount::Constant(amount) => {
                        let above = bits - amount;
                        self.m.lanes_shift_imm(Shift::Shl, bits, first, a, above);
                    }
                    Amount::Lanes(amounts) => {
                        self.m.vzero(first);
                        self.m.lanes(Lane::Sub, bits, first, first, amounts);
                        self.m.lanes_shift(Shift::Shl, bits, first, a, first);
                    }
                }
                self.m.splat_constant(bits, M::V3, 1 << (bits - 1));
                self.m.lanes(Lane::CmpEq, bits, first, first, M::V3);
                // Round up unless the result of a tie is even already.
                self.shift_lanes(op, bits, M::V3, a, amount);
                self.m.lanes(Lane::AndNot, 64, first, first, M::V3);
                self.last_bit_shifted_out(bits, last, a, amount);
                self.m.lanes(Lane::AndNot, 64, last, last, first);
                self.m.splat_constant(bits, first, 1);
                self.m.lanes(Lane::And, 64, last, last, first);
                self.m.lanes(Lane::Add, bits, out, M::V3, last);
            }
            FixedRounding::Odd => {
                self.shift_lanes(op, bits, M::V3, a, amount);
                self.shift_lanes(Shift::Shl, bits, first, M::V3, amount);
                self.m.lanes(Lane::CmpEq, bits, first, first, a);
                self.m.splat_constant(bits, last, 1);
                self.m.lanes(Lane::AndNot, 64, last, last, first);
                self.m.lanes(Lane::Or, 64, out, M::V3, last);
            }
        }
    }

    /// Bit 0 of every lane of `dst` = the last bit that a right shift drops, or
    /// 0 when it drops none.
    fn last_bit_shifted_out(&mut self, bits: u32, dst: Simd, a: Simd, amount: Amount) {
        match amount {
            Amount::Constant(amount) => {
                self.m.lanes_shift_imm(Shift::Shr, bits, dst, a, amount - 1);
            }
            Amount::Lanes(amounts) => {
                self.m.lanes_shift_imm(Shift::Shl, bits, dst, a, 1);
                self.m.lanes_shift(Shift::Shr, bits, dst, dst, amounts);
            }
        }
    }

    /// Results that are limited to the range of an element while they still
    /// have twice its size.
    fn compute_clipped(&mut self, work: &Work<'a>, i: u32, out: Simd) -> Result<(), LowerError> {
        let bits = work.bits();
        let fractional = work.most() * bits < 128;
        for part in 0..if fractional { 1 } else { 2 } {
            let signed = match work.plan.kind {
                Kind::Clip(signed) => {
                    self.shift_wide_elements(work, signed, i, part);
                    signed
                }
                _ => {
                    let a = self.vector_operand(work.insn.rs2 + i as u8, M::V0);
                    let b = self.second_operand(work, i);
                    self.m.widen_mul(bits, true, part == 1, M::V2, a, b);
                    let shift = RoundedShift {
                        rounding: work.rounding,
                        op: Shift::Sar,
                        bits: 2 * bits,
                    };
                    self.rounded_shift(shift, M::V2, M::V2, Amount::Constant(bits - 1));
                    true
                }
            };
            let first = i * (128 / bits) + part * (64 / bits);
            self.clip_wide_elements(work, signed, first);
            if part == 0 && !fractional {
                self.m.fstore(M::V3, M::FRAME, frame::OUTGOING, 16);
            }
        }
        let low = if fractional {
            M::V3
        } else {
            self.m.fload(M::V0, M::FRAME, frame::OUTGOING, 16);
            M::V0
        };
        self.m.narrow(bits, out, low, M::V3);
        Ok(())
    }

    /// `V2` = one register of the double-width source of a clip, shifted and
    /// rounded.
    fn shift_wide_elements(&mut self, work: &Work<'a>, signed: bool, i: u32, part: u32) {
        let bits = work.bits();
        let shift = RoundedShift {
            rounding: work.rounding,
            op: if signed { Shift::Sar } else { Shift::Shr },
            bits: 2 * bits,
        };
        let a = self.vector_operand(work.insn.rs2 + (2 * i + part) as u8, M::V0);
        if funct3(&work.insn) == 3 {
            let amount = u32::from(work.insn.rs1) & (2 * bits - 1);
            self.rounded_shift(shift, M::V2, a, Amount::Constant(amount));
            return;
        }
        if !work.has_scalar() {
            let amounts = self.vector_operand(work.insn.rs1 + i as u8, M::V1);
            self.m.widen(bits, false, part == 1, M::V1, amounts);
        }
        self.rounded_shift(shift, M::V2, a, Amount::Lanes(M::V1));
    }

    /// `V3` = the double-width lanes of `V2` limited to the range of an element.
    /// The first lane is element `first`. Changes `V0` and `V2`.
    fn clip_wide_elements(&mut self, work: &Work<'a>, signed: bool, first: u32) {
        let bits = work.bits();
        let wide = 2 * bits;
        let greatest = u64::MAX >> (64 - bits + u32::from(signed));
        self.m.splat_constant(wide, M::V0, greatest);
        if signed {
            self.m.lanes(Lane::MinS, wide, M::V3, M::V2, M::V0);
            self.m.splat_constant(wide, M::V0, !greatest);
            self.m.lanes(Lane::MaxS, wide, M::V3, M::V3, M::V0);
        } else {
            self.m.lanes(Lane::MinU, wide, M::V3, M::V2, M::V0);
        }
        self.m.lanes(Lane::CmpEq, wide, M::V0, M::V2, M::V3);
        self.note_saturated_lanes(work.most(), wide, first, M::V0, M::V2);
    }

    /// `V3` = lanes where `a + b`, or `a - b`, carries out of register `i`.
    /// Changes `V0` and `V2`.
    pub(super) fn compute_carry(
        &mut self,
        work: &Work<'a>,
        subtract: bool,
        i: u32,
        a: Simd,
        b: Simd,
    ) {
        let bits = work.bits();
        // The sum carries where `a` is greater than `!b`, the difference
        // borrows where `b` is greater. A carry in decides equal operands.
        let limit = if subtract {
            self.m.lanes(Lane::CmpGtU, bits, M::V2, b, a);
            b
        } else {
            self.m.splat_constant(64, M::V3, u64::MAX);
            self.m.lanes(Lane::Xor, 64, M::V3, M::V3, b);
            self.m.lanes(Lane::CmpGtU, bits, M::V2, a, M::V3);
            M::V3
        };
        if !work.plan.masked {
            self.m.vmov(M::V3, M::V2);
            return;
        }
        self.m.lanes(Lane::CmpEq, bits, M::V3, a, limit);
        self.mask_operand(bits, i, M::V0);
        self.m.lanes(Lane::And, 64, M::V3, M::V3, M::V0);
        self.m.lanes(Lane::Or, 64, M::V3, M::V3, M::V2);
    }

    /// Sum of all elements widened to twice their size, plus the wide element 0
    /// of `vs1`.
    pub(super) fn reduce_widened_integers(&mut self, work: &Work<'a>, signed: bool, masked: bool) {
        let bits = work.bits();
        let wide = 2 * bits;
        self.m.vzero(M::V0);
        for i in 0..work.registers() {
            let mut source = self.vector_operand(work.insn.rs2 + i as u8, M::V3);
            if masked {
                self.active_lanes(bits, M::V2, i);
                self.m.lanes(Lane::And, 64, M::V3, source, M::V2);
                source = M::V3;
            }
            for (part, high) in [(M::V1, false), (M::V2, true)] {
                self.m.widen(bits, signed, high, part, source);
                self.m.lanes(Lane::Add, wide, M::V0, M::V0, part);
            }
        }
        self.m.reduce_add(wide, M::V0, M::V0);
        let seed = self.vector_operand(work.insn.rs1, M::V1);
        self.m.lanes(Lane::Add, wide, M::V0, M::V0, seed);
        self.insert_element(wide, work.insn.rd, M::V0);
    }
}
