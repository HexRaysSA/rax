//! BF16 products and conversions.
//!
//! A BF16 number is the upper half of an FP32 number. The instructions round to
//! nearest, take denormals as zero, replace tiny results by zero and neither
//! read nor write MXCSR.

use super::emit::{
    Operand, Split, VMOVDQU_LOAD, VPAND, VPANDN, VPOR, VPXOR, Vex, dwords, vex, vex_w1,
};
use super::encoding::Evex;
use crate::LowerError;

const VPADDD: Vex = vex(1, 1, 0xFE);
const VPCMPGTD: Vex = vex(1, 1, 0x66);
const VPACKUSDW: Vex = vex(2, 1, 0x2B);
const VPERMQ: Vex = vex_w1(3, 1, 0x00);
const VFMADD231PS: Vex = vex(2, 1, 0xB8);
/// Shift of doublewords by an immediate. `ModRM.reg` selects the direction.
const SHIFT: Vex = vex(1, 1, 0x72);
const RIGHT: u8 = 2;
const LEFT: u8 = 6;

/// MXCSR with FTZ and DAZ, all exceptions masked, rounding to nearest.
const CONTROL: u32 = 0x9FC0;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum BrainFloat {
    /// `VDPBF16PS`.
    DotProduct,
    /// `VCVTNEPS2BF16`.
    Narrow,
    /// `VCVTNE2PS2BF16`.
    NarrowPair,
}

pub(super) fn brain_float(insn: &Evex) -> Option<BrainFloat> {
    Some(match (insn.map, insn.pp, insn.opcode) {
        _ if insn.w => return None,
        (2, 2, 0x52) => BrainFloat::DotProduct,
        (2, 2, 0x72) => BrainFloat::Narrow,
        (2, 3, 0x72) => BrainFloat::NarrowPair,
        _ => return None,
    })
}

impl BrainFloat {
    /// Bytes of the memory operand.
    pub(super) fn memory_bytes(self, insn: &Evex) -> u32 {
        if insn.b { 4 } else { insn.vector_bytes() }
    }
}

impl Split<'_> {
    pub(super) fn brain_float(&mut self, operation: BrainFloat) -> Result<(), LowerError> {
        let second = self.second(4)?;
        match operation {
            BrainFloat::DotProduct => self.with_control(CONTROL, |split| {
                split.each_half(4, |split, half| split.brain_product(half, second[half]))
            }),
            BrainFloat::Narrow => {
                let value = self.temporary()?;
                self.round_to_brain(value, second[0])?;
                let upper = self.temporary()?;
                if self.halves() == 2 {
                    self.round_to_brain(upper, second[1])?;
                } else {
                    self.op(VPXOR, false, upper, upper, Operand::Register(upper), None);
                }
                self.pack_dwords(value, upper);
                let bytes = self.insn.vector_bytes() / 2;
                self.commit_narrow(self.insn.reg, value, bytes, 2)
            }
            BrainFloat::NarrowPair => {
                let first = [self.first(0), self.first(1)];
                let wide = self.halves() == 2;
                self.all_halves(2, |split, half| {
                    // The second source gives the lower half of the result.
                    let [low, high] = match (wide, half) {
                        (false, _) => [second[0], first[0]],
                        (true, 0) => second,
                        (true, _) => first,
                    };
                    let value = split.temporary()?;
                    split.round_to_brain(value, low)?;
                    split.scoped(|split| {
                        let upper = split.temporary()?;
                        split.round_to_brain(upper, high)?;
                        split.pack_dwords(value, upper);
                        Ok(())
                    })?;
                    Ok(value)
                })
            }
        }
    }

    /// One half of `old + first.high * second.high + first.low * second.low`,
    /// evaluated from left to right with two fused operations.
    fn brain_product(&mut self, half: usize, second: Operand) -> Result<u8, LowerError> {
        let first = self.load(self.first(half))?;
        let second = self.load(second)?;
        let old = self.half(self.insn.reg, half);
        let sum = self.temporary()?;
        self.half_op(VMOVDQU_LOAD, sum, 0, old);
        let [left, right] = [self.temporary()?, self.temporary()?];
        self.half_op(VPAND, left, first, dwords(0xFFFF_0000));
        self.half_op(VPAND, right, second, dwords(0xFFFF_0000));
        self.half_op(VFMADD231PS, sum, left, Operand::Register(right));
        self.half_op_imm(SHIFT, LEFT, left, Operand::Register(first), 16);
        self.half_op_imm(SHIFT, LEFT, right, Operand::Register(second), 16);
        self.half_op(VFMADD231PS, sum, left, Operand::Register(right));
        Ok(sum)
    }

    /// Doublewords with the BF16 values of the FP32 elements of `source`.
    fn round_to_brain(&mut self, target: u8, source: Operand) -> Result<(), LowerError> {
        self.scoped(|split| {
            let register = Operand::Register;
            let [magnitude, nan] = [split.temporary()?, split.temporary()?];
            split.half_op(VMOVDQU_LOAD, target, 0, source);
            split.half_op(VMOVDQU_LOAD, magnitude, 0, dwords(0x7FFF_FFFF));
            split.half_op(VPAND, magnitude, magnitude, register(target));
            split.half_op(VPCMPGTD, nan, magnitude, dwords(0x7F80_0000));
            // A denormal keeps its sign.
            let tiny = split.temporary()?;
            split.half_op(VMOVDQU_LOAD, tiny, 0, dwords(0x0080_0000));
            split.half_op(VPCMPGTD, tiny, tiny, register(magnitude));
            split.half_op(VPAND, tiny, tiny, dwords(0x7FFF_FFFF));
            split.half_op(VPANDN, target, tiny, register(target));
            // A NaN becomes quiet and must not round.
            split.half_op(VPAND, magnitude, nan, dwords(0x0000_FFFF));
            split.half_op(VPANDN, target, magnitude, register(target));
            split.half_op(VPAND, nan, nan, dwords(0x0040_0000));
            split.half_op(VPOR, target, target, register(nan));
            // Half a unit without its last bit, plus the last bit of the result:
            // a tie goes to the even neighbor.
            let bias = magnitude;
            split.half_op_imm(SHIFT, RIGHT, bias, register(target), 16);
            split.half_op(VPAND, bias, bias, dwords(1));
            split.half_op(VPADDD, bias, bias, dwords(0x7FFF));
            split.half_op(VPADDD, target, target, register(bias));
            split.half_op_imm(SHIFT, RIGHT, target, register(target), 16);
            Ok(())
        })
    }

    /// Pack the doublewords of `low` and `high`, which are below 2^16, to words
    /// in `low`.
    fn pack_dwords(&mut self, low: u8, high: u8) {
        self.half_op(VPACKUSDW, low, low, Operand::Register(high));
        if self.long() {
            let packed = Operand::Register(low);
            self.op(VPERMQ, true, low, 0, packed, Some(0xD8));
        }
    }
}
