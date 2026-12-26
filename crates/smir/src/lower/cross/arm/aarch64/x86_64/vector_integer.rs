//! Integer arithmetic, comparisons and reductions of vector elements.
//!
//! SSE4 supplies what SSE2 lacks: signed bytes, unsigned halfwords and words in
//! minimum and maximum, and shuffles by a register. A host without it uses the
//! callback for those operations.

use crate::ir::ops::OpKind;
use crate::ir::types::{VLaneOp, VReg, VecCmpCond, VecElementType, VecReduceOp, VecUnaryOp};
use crate::lower::LowerError;
use crate::lower::regalloc::PhysReg;

use super::Aarch64X86_64Lowerer;
use super::asm::*;
use super::vector::{splat, vector_extent};

/// One instruction for each element size. The host may lack some of them.
struct Sizes {
    byte: Option<Sse>,
    half: Option<Sse>,
    word: Option<Sse>,
    double: Option<Sse>,
}

impl Sizes {
    fn get(&self, elem: VecElementType) -> Option<Sse> {
        match elem.bytes() {
            1 => self.byte,
            2 => self.half,
            4 => self.word,
            _ => self.double,
        }
    }
}

pub(super) fn add(elem: VecElementType) -> Sse {
    match elem.bytes() {
        1 => PADDB,
        2 => PADDW,
        4 => PADDD,
        _ => PADDQ,
    }
}

pub(super) fn subtract(elem: VecElementType) -> Sse {
    match elem.bytes() {
        1 => PSUBB,
        2 => PSUBW,
        4 => PSUBD,
        _ => PSUBQ,
    }
}

/// Splat of the sign bit.
pub(super) fn sign_bits(elem: VecElementType) -> u128 {
    let bytes = elem.bytes();
    splat(1 << (8 * bytes - 1), bytes)
}

impl Aarch64X86_64Lowerer {
    /// SSE4 instructions, or `None` if the host lacks them.
    fn sse4(&self, op: Sse) -> Option<Sse> {
        self.host.sse42.then_some(op)
    }

    pub(super) fn min_max(&self, elem: VecElementType, signed: bool, maximum: bool) -> Option<Sse> {
        let sizes = match (signed, maximum) {
            (true, true) => Sizes {
                byte: self.sse4(PMAXSB),
                half: Some(PMAXSW),
                word: self.sse4(PMAXSD),
                double: None,
            },
            (true, false) => Sizes {
                byte: self.sse4(PMINSB),
                half: Some(PMINSW),
                word: self.sse4(PMINSD),
                double: None,
            },
            (false, true) => Sizes {
                byte: Some(PMAXUB),
                half: self.sse4(PMAXUW),
                word: self.sse4(PMAXUD),
                double: None,
            },
            (false, false) => Sizes {
                byte: Some(PMINUB),
                half: self.sse4(PMINUW),
                word: self.sse4(PMINUD),
                double: None,
            },
        };
        sizes.get(elem)
    }

    pub(super) fn compare_equal(&self, elem: VecElementType) -> Option<Sse> {
        Sizes {
            byte: Some(PCMPEQB),
            half: Some(PCMPEQW),
            word: Some(PCMPEQD),
            double: self.sse4(PCMPEQQ),
        }
        .get(elem)
    }

    pub(super) fn compare_greater(&self, elem: VecElementType) -> Option<Sse> {
        Sizes {
            byte: Some(PCMPGTB),
            half: Some(PCMPGTW),
            word: Some(PCMPGTD),
            double: self.sse4(PCMPGTQ),
        }
        .get(elem)
    }

    pub(super) fn lower_vector_integer(&mut self, kind: &OpKind) -> Result<bool, LowerError> {
        match *kind {
            OpKind::VAdd {
                dst,
                src1,
                src2,
                elem,
                lanes,
            } => self.lower_lane_op(VLaneOp::Add, dst, [src1, src2], elem, lanes, false),
            OpKind::VSub {
                dst,
                src1,
                src2,
                elem,
                lanes,
            } => self.lower_lane_op(VLaneOp::Sub, dst, [src1, src2], elem, lanes, false),
            OpKind::VMul {
                dst,
                src1,
                src2,
                elem,
                lanes,
            } => self.lower_lane_op(VLaneOp::Mul, dst, [src1, src2], elem, lanes, false),
            OpKind::VMax {
                dst,
                src1,
                src2,
                elem,
                lanes,
            } => self.lower_lane_op(VLaneOp::Max, dst, [src1, src2], elem, lanes, true),
            OpKind::VMin {
                dst,
                src1,
                src2,
                elem,
                lanes,
                signed,
            } => self.lower_lane_op(VLaneOp::Min, dst, [src1, src2], elem, lanes, signed),
            OpKind::VAddSubSat {
                dst,
                src1,
                src2,
                elem,
                lanes,
                subtract,
                signed,
            } => {
                let op = if subtract {
                    VLaneOp::SubSat
                } else {
                    VLaneOp::AddSat
                };
                self.lower_lane_op(op, dst, [src1, src2], elem, lanes, signed)
            }
            OpKind::VLane {
                dst,
                src1,
                src2,
                elem,
                lanes,
                op,
                signed,
                set_ovf: false,
            } => self.lower_lane_op(op, dst, [src1, src2], elem, lanes, signed),
            OpKind::VNavg {
                dst,
                src1,
                src2,
                elem,
                lanes,
                signed,
            } => self.lower_halving_subtract(dst, [src1, src2], elem, lanes, signed),
            OpKind::VCmp {
                dst,
                src1,
                src2,
                cond,
                elem,
                lanes,
            } => self.lower_vector_compare(dst, [src1, src2], cond, elem, lanes),
            OpKind::VUnary {
                dst,
                src,
                elem,
                lanes,
                op,
            } => self.lower_vector_unary(dst, src, elem, lanes, op),
            OpKind::VReduce {
                dst,
                src,
                elem,
                lanes,
                op,
            } => self.lower_vector_reduce(dst, src, elem, lanes, op),
            _ => Ok(false),
        }
    }

    fn lower_lane_op(
        &mut self,
        op: VLaneOp,
        dst: VReg,
        [src1, src2]: [VReg; 2],
        elem: VecElementType,
        lanes: u8,
        signed: bool,
    ) -> Result<bool, LowerError> {
        let Some(bytes) = vector_extent(elem, lanes).filter(|_| !elem.is_float()) else {
            return Ok(false);
        };
        let instruction = match op {
            VLaneOp::Add => Some(add(elem)),
            VLaneOp::Sub => Some(subtract(elem)),
            VLaneOp::Mul => match elem {
                VecElementType::I16 => Some(PMULLW),
                VecElementType::I32 => self.sse4(PMULLD),
                VecElementType::I8 => return self.lower_byte_multiply(dst, src1, src2, bytes),
                _ => None,
            },
            VLaneOp::Min => self.min_max(elem, signed, false),
            VLaneOp::Max => self.min_max(elem, signed, true),
            VLaneOp::And => Some(PAND),
            VLaneOp::Or => Some(POR),
            VLaneOp::Xor => Some(PXOR),
            VLaneOp::AndNot => return self.lower_lanewise(PANDN, dst, src2, src1, bytes),
            VLaneOp::OrNot => {
                let first = self.read_vector(src1, X0)?;
                let second = self.read_vector(src2, X1)?;
                self.ones_vector(X3);
                self.vector_op(PXOR, X2, X3, second);
                self.vector_op(POR, X2, X2, first);
                self.write_extent(dst, X2, bytes)?;
                return Ok(true);
            }
            VLaneOp::Not => return self.lower_vector_not(dst, src1, bytes),
            VLaneOp::AddSat | VLaneOp::SubSat => saturating(elem, signed, op == VLaneOp::SubSat),
            VLaneOp::Avg | VLaneOp::AvgRnd => {
                let rounding = op == VLaneOp::AvgRnd;
                return self.lower_average(dst, [src1, src2], elem, bytes, signed, rounding);
            }
            VLaneOp::AbsDiff => {
                return self.lower_absolute_difference(dst, [src1, src2], elem, bytes, signed);
            }
            VLaneOp::Sign | VLaneOp::ShiftSigned8 | VLaneOp::ShiftSigned8Rnd => None,
        };
        match instruction {
            Some(instruction) => self.lower_lanewise(instruction, dst, src1, src2, bytes),
            None => Ok(false),
        }
    }

    fn lower_vector_not(&mut self, dst: VReg, src: VReg, bytes: usize) -> Result<bool, LowerError> {
        let source = self.read_vector(src, X0)?;
        self.ones_vector(X3);
        let work = self.extent_register(dst, bytes, X2);
        self.vector_op(PXOR, work, source, X3);
        self.write_extent(dst, work, bytes)?;
        Ok(true)
    }

    /// The low bytes of the products of bytes.
    fn lower_byte_multiply(
        &mut self,
        dst: VReg,
        src1: VReg,
        src2: VReg,
        bytes: usize,
    ) -> Result<bool, LowerError> {
        let first = self.read_vector(src1, X0)?;
        let second = self.read_vector(src2, X1)?;
        // The low byte of a halfword product depends only on the low bytes.
        self.vector_op(PMULLW, X2, first, second);
        self.load_constant(X3, splat(0x00FF, 2));
        self.vector_op(PAND, X2, X2, X3);
        self.copy_vector(X4, first);
        self.vector_shift_imm(PSRLW_IMM, X4, 8);
        self.vector_op(PANDN, X3, X3, second);
        // The odd bytes: x * (y << 8) has the product in the upper byte.
        self.vector_op(PMULLW, X3, X3, X4);
        self.vector_op(POR, X2, X2, X3);
        self.write_extent(dst, X2, bytes)?;
        Ok(true)
    }

    /// `(src1 + src2) >> 1` or `(src1 + src2 + 1) >> 1` without overflow.
    fn lower_average(
        &mut self,
        dst: VReg,
        [src1, src2]: [VReg; 2],
        elem: VecElementType,
        bytes: usize,
        signed: bool,
        rounding: bool,
    ) -> Result<bool, LowerError> {
        if elem.bytes() > 4 {
            return Ok(false);
        }
        let first = self.read_vector(src1, X0)?;
        let second = self.read_vector(src2, X1)?;
        if elem.bytes() == 4 {
            // a + b == 2 * (a & b) + (a ^ b) == 2 * (a | b) - (a ^ b)
            self.vector_op(PXOR, X3, first, second);
            let shift = if signed { PSRAD_IMM } else { PSRLD_IMM };
            self.vector_shift_imm(shift, X3, 1);
            let (combine, correct) = if rounding {
                (POR, PSUBD)
            } else {
                (PAND, PADDD)
            };
            self.vector_op(combine, X2, first, second);
            self.vector_op(correct, X2, X2, X3);
        } else {
            let average = if elem.bytes() == 1 { PAVGB } else { PAVGW };
            if signed {
                // Adding the same bias to both moves the average by it.
                self.load_constant(X4, sign_bits(elem));
                self.vector_op(PXOR, X0, first, X4);
                self.vector_op(PXOR, X1, second, X4);
                self.vector_op(average, X2, X0, X1);
                if !rounding {
                    self.subtract_rounding(elem, X2, X0, X1);
                }
                self.vector_op(PXOR, X2, X2, X4);
            } else {
                self.vector_op(average, X2, first, second);
                if !rounding {
                    self.subtract_rounding(elem, X2, first, second);
                }
            }
        }
        self.write_extent(dst, X2, bytes)?;
        Ok(true)
    }

    /// Subtract 1 from the elements of `average` whose sum was odd. Uses `X3` and
    /// `X5`.
    fn subtract_rounding(
        &mut self,
        elem: VecElementType,
        average: PhysReg,
        first: PhysReg,
        second: PhysReg,
    ) {
        self.vector_op(PXOR, X3, first, second);
        self.load_constant(X5, splat(1, elem.bytes()));
        self.sse(PAND, X3, X5);
        self.sse(subtract(elem), average, X3);
    }

    /// `(src1 - src2) >> 1` without overflow.
    fn lower_halving_subtract(
        &mut self,
        dst: VReg,
        [src1, src2]: [VReg; 2],
        elem: VecElementType,
        lanes: u8,
        signed: bool,
    ) -> Result<bool, LowerError> {
        let Some(bytes) = vector_extent(elem, lanes).filter(|_| elem.bytes() <= 4) else {
            return Ok(false);
        };
        let first = self.read_vector(src1, X0)?;
        let second = self.read_vector(src2, X1)?;
        if elem.bytes() == 4 {
            // a - b == 2 * (a >> 1) - 2 * (b >> 1) + (a & 1) - (b & 1), and the
            // last difference is negative only for an even a and an odd b.
            let shift = if signed { PSRAD_IMM } else { PSRLD_IMM };
            self.vector_op(PANDN, X4, first, second);
            self.load_constant(X3, splat(1, 4));
            self.sse(PAND, X4, X3);
            self.copy_vector(X2, first);
            self.vector_shift_imm(shift, X2, 1);
            self.copy_vector(X3, second);
            self.vector_shift_imm(shift, X3, 1);
            self.sse(PSUBD, X2, X3);
            self.sse(PSUBD, X2, X4);
        } else {
            // a - b == a + !b + 1 - 2^n, so the rounded average of a and !b is
            // too large by 2^(n - 1). The bias that makes signed elements
            // unsigned cancels out, but moves !b by the same amount.
            let average = if elem.bytes() == 1 { PAVGB } else { PAVGW };
            self.load_constant(X4, sign_bits(elem));
            self.ones_vector(X3);
            if signed {
                self.sse(PXOR, X3, X4);
                self.vector_op(PXOR, X2, first, X4);
            } else {
                self.copy_vector(X2, first);
            }
            self.vector_op(PXOR, X3, X3, second);
            self.sse(average, X2, X3);
            self.sse(PXOR, X2, X4);
        }
        self.write_extent(dst, X2, bytes)?;
        Ok(true)
    }

    /// Set `X2` to the absolute difference of elements. Uses `X3`.
    pub(super) fn emit_absolute_difference(
        &mut self,
        first: PhysReg,
        second: PhysReg,
        elem: VecElementType,
        signed: bool,
    ) -> bool {
        let saturating = saturating(elem, false, true).filter(|_| !signed);
        if let Some(subtract) = saturating {
            // One of the two differences is zero.
            self.vector_op(subtract, X2, first, second);
            self.vector_op(subtract, X3, second, first);
            self.sse(POR, X2, X3);
            return true;
        }
        let maximum = self.min_max(elem, signed, true);
        let minimum = self.min_max(elem, signed, false);
        let (Some(maximum), Some(minimum)) = (maximum, minimum) else {
            return false;
        };
        self.vector_op(maximum, X2, first, second);
        self.vector_op(minimum, X3, first, second);
        self.sse(subtract(elem), X2, X3);
        true
    }

    fn lower_absolute_difference(
        &mut self,
        dst: VReg,
        [src1, src2]: [VReg; 2],
        elem: VecElementType,
        bytes: usize,
        signed: bool,
    ) -> Result<bool, LowerError> {
        if self.min_max(elem, signed, true).is_none() || self.min_max(elem, signed, false).is_none()
        {
            return Ok(false);
        }
        let first = self.read_vector(src1, X0)?;
        let second = self.read_vector(src2, X1)?;
        self.emit_absolute_difference(first, second, elem, signed);
        self.write_extent(dst, X2, bytes)?;
        Ok(true)
    }

    fn lower_vector_compare(
        &mut self,
        dst: VReg,
        [src1, src2]: [VReg; 2],
        cond: VecCmpCond,
        elem: VecElementType,
        lanes: u8,
    ) -> Result<bool, LowerError> {
        let Some(bytes) = vector_extent(elem, lanes).filter(|_| !elem.is_float()) else {
            return Ok(false);
        };
        let (Some(equal), Some(greater)) = (self.compare_equal(elem), self.compare_greater(elem))
        else {
            return Ok(false);
        };
        // Reduce every condition to "equal", "greater" or the opposite of one.
        let (operands, compare, signed, inverted) = match cond {
            VecCmpCond::Eq => ([src1, src2], equal, true, false),
            VecCmpCond::Ne => ([src1, src2], equal, true, true),
            VecCmpCond::Gt => ([src1, src2], greater, true, false),
            VecCmpCond::Lt => ([src2, src1], greater, true, false),
            VecCmpCond::Le => ([src1, src2], greater, true, true),
            VecCmpCond::Ge => ([src2, src1], greater, true, true),
            VecCmpCond::Gtu => ([src1, src2], greater, false, false),
            VecCmpCond::Ltu => ([src2, src1], greater, false, false),
            VecCmpCond::Leu => ([src1, src2], greater, false, true),
            VecCmpCond::Geu => ([src2, src1], greater, false, true),
            VecCmpCond::False | VecCmpCond::True => return Ok(false),
        };
        if !inverted && signed {
            return self.lower_lanewise(compare, dst, operands[0], operands[1], bytes);
        }
        let first = self.read_vector(operands[0], X0)?;
        let second = self.read_vector(operands[1], X1)?;
        if signed {
            self.vector_op(compare, X2, first, second);
        } else if let Some(maximum) = self.min_max(elem, false, true) {
            // first <= second if the maximum of the two is second.
            self.vector_op(maximum, X2, first, second);
            self.sse(equal, X2, second);
            if inverted {
                self.write_extent(dst, X2, bytes)?;
                return Ok(true);
            }
        } else {
            self.load_constant(X4, sign_bits(elem));
            self.vector_op(PXOR, X2, first, X4);
            self.vector_op(PXOR, X3, second, X4);
            self.sse(compare, X2, X3);
            if !inverted {
                self.write_extent(dst, X2, bytes)?;
                return Ok(true);
            }
        }
        self.ones_vector(X3);
        self.sse(PXOR, X2, X3);
        self.write_extent(dst, X2, bytes)?;
        Ok(true)
    }

    fn lower_vector_unary(
        &mut self,
        dst: VReg,
        src: VReg,
        elem: VecElementType,
        lanes: u8,
        op: VecUnaryOp,
    ) -> Result<bool, LowerError> {
        let Some(bytes) = vector_extent(elem, lanes) else {
            return Ok(false);
        };
        let element = elem.bytes();
        let table = self.host.sse42;
        match op {
            VecUnaryOp::Not => return self.lower_vector_not(dst, src, bytes),
            VecUnaryOp::Rbit | VecUnaryOp::Cnt if element != 1 => return Ok(false),
            VecUnaryOp::Clz | VecUnaryOp::Cls if element > 4 => return Ok(false),
            VecUnaryOp::Rbit
            | VecUnaryOp::Cnt
            | VecUnaryOp::Clz
            | VecUnaryOp::Cls
            | VecUnaryOp::Abs
                if !table =>
            {
                return Ok(false);
            }
            VecUnaryOp::Rev16 | VecUnaryOp::Rev32 | VecUnaryOp::Rev64 => {
                return self.lower_reverse(dst, src, elem, bytes, op);
            }
            VecUnaryOp::FSqrt | VecUnaryOp::FRecipEstimate | VecUnaryOp::FRsqrtEstimate => {
                return Ok(false);
            }
            _ => {}
        }
        let source = self.read_vector(src, X0)?;
        match op {
            VecUnaryOp::FAbs => {
                self.load_constant(X2, !sign_bits(elem));
                self.sse(PAND, X2, source);
            }
            VecUnaryOp::FNeg => {
                self.load_constant(X2, sign_bits(elem));
                self.sse(PXOR, X2, source);
            }
            VecUnaryOp::Neg => {
                self.zero_vector(X2);
                self.sse(subtract(elem), X2, source);
            }
            VecUnaryOp::Abs => self.emit_absolute(X2, source, elem),
            VecUnaryOp::Rbit => {
                // The reversed low nibble becomes the upper one.
                let reversed =
                    |shift: u32| nibble_table(|nibble| (nibble.reverse_bits() >> 4) << shift);
                self.emit_nibble_lookup(source, reversed(4), reversed(0));
                self.sse(POR, X2, X3);
            }
            VecUnaryOp::Cnt => {
                let count = nibble_table(|nibble| nibble.count_ones() as u8);
                self.emit_nibble_lookup(source, count, count);
                self.sse(PADDB, X2, X3);
            }
            VecUnaryOp::Clz => self.emit_leading_zeros(source, elem),
            VecUnaryOp::Cls => {
                // Bits that differ from the sign.
                self.emit_sign_masks(X1, source, elem);
                self.sse(PXOR, X1, source);
                self.emit_leading_zeros(X1, elem);
                self.ones_vector(X3);
                self.sse(add(elem), X2, X3);
            }
            _ => return Ok(false),
        }
        self.write_extent(dst, X2, bytes)?;
        Ok(true)
    }

    /// Set each element of `dst` to all copies of the sign of `src`. For
    /// doublewords this needs SSE4.2.
    pub(super) fn emit_sign_masks(&mut self, dst: PhysReg, src: PhysReg, elem: VecElementType) {
        let greater = match elem.bytes() {
            1 => PCMPGTB,
            2 => PCMPGTW,
            4 => PCMPGTD,
            _ => PCMPGTQ,
        };
        self.zero_vector(dst);
        self.sse(greater, dst, src);
    }

    /// Set `dst` to the absolute values of `src`. The smallest integer stays as
    /// it is. The host has SSE4.2. Uses `X3` for doublewords.
    pub(super) fn emit_absolute(&mut self, dst: PhysReg, src: PhysReg, elem: VecElementType) {
        match elem.bytes() {
            1 => self.sse(PABSB, dst, src),
            2 => self.sse(PABSW, dst, src),
            4 => self.sse(PABSD, dst, src),
            _ => {
                self.emit_sign_masks(X3, src, elem);
                self.vector_op(PXOR, dst, src, X3);
                self.sse(PSUBQ, dst, X3);
            }
        }
    }

    /// Look up the low nibble of each byte of `source` in `low` and the upper
    /// one in `high`. The results are in `X2` and `X3`. Uses `X4`.
    fn emit_nibble_lookup(&mut self, source: PhysReg, low: u128, high: u128) {
        self.load_constant(X4, splat(0x0F, 1));
        self.copy_vector(X5, source);
        self.vector_shift_imm(PSRLW_IMM, X5, 4);
        self.sse(PAND, X5, X4);
        self.sse(PAND, X4, source);
        self.load_constant(X3, high);
        self.sse(PSHUFB, X3, X5);
        self.load_constant(X2, low);
        self.sse(PSHUFB, X2, X4);
    }

    /// Set `X2` to the number of leading zeros of each element of `source`, which
    /// is not `X2`. Uses `X3` to `X5`.
    fn emit_leading_zeros(&mut self, source: PhysReg, elem: VecElementType) {
        // An upper nibble other than zero has at most 3 leading zeros, and the
        // low one counts at least the 4 above it, so the minimum is the count.
        let high = nibble_table(|nibble| (nibble << 4).leading_zeros() as u8);
        let low = nibble_table(|nibble| nibble.leading_zeros() as u8);
        self.emit_nibble_lookup(source, low, high);
        self.sse(PMINUB, X2, X3);
        // Combine the counts of two halves: that of the upper half, plus that of
        // the lower one if the upper half is zero.
        for bytes in [2, 4] {
            if elem.bytes() < bytes {
                return;
            }
            let half_bits = 4 * bytes as u8;
            let (right, equal, plus) = if bytes == 2 {
                (PSRLW_IMM, PCMPEQW, PADDW)
            } else {
                (PSRLD_IMM, PCMPEQD, PADDD)
            };
            self.copy_vector(X3, X2);
            self.vector_shift_imm(right, X3, half_bits);
            self.load_constant(X4, splat(u64::from(half_bits), bytes));
            self.sse(equal, X4, X3);
            self.load_constant(X5, splat((1 << half_bits) - 1, bytes));
            self.sse(PAND, X2, X5);
            self.sse(PAND, X2, X4);
            self.sse(plus, X2, X3);
        }
    }

    /// Reverse the elements within containers of 2, 4 or 8 bytes.
    fn lower_reverse(
        &mut self,
        dst: VReg,
        src: VReg,
        elem: VecElementType,
        bytes: usize,
        op: VecUnaryOp,
    ) -> Result<bool, LowerError> {
        let container = match op {
            VecUnaryOp::Rev16 => 2,
            VecUnaryOp::Rev32 => 4,
            _ => 8,
        };
        let element = elem.bytes();
        if !self.host.sse42 || element >= container {
            return Ok(false);
        }
        // Element `i` of a container of `n` elements comes from `n - 1 - i`.
        let control = (0..16u32).fold(0u128, |control, position| {
            let source = position ^ (container - element);
            control | u128::from(source) << (8 * position)
        });
        let source = self.read_vector(src, X0)?;
        self.load_constant(X3, control);
        let work = self.extent_register(dst, bytes, X2);
        self.vector_op(PSHUFB, work, source, X3);
        self.write_extent(dst, work, bytes)?;
        Ok(true)
    }

    fn lower_vector_reduce(
        &mut self,
        dst: VReg,
        src: VReg,
        elem: VecElementType,
        lanes: u8,
        op: VecReduceOp,
    ) -> Result<bool, LowerError> {
        let Some(bytes) = vector_extent(elem, lanes).filter(|_| lanes.is_power_of_two()) else {
            return Ok(false);
        };
        if elem.is_float() || bytes < 8 {
            return Ok(false);
        }
        let element = elem.bytes() as usize;
        let combine = match op {
            VecReduceOp::Add => Some(add(elem)),
            VecReduceOp::SMax => self.min_max(elem, true, true),
            VecReduceOp::SMin => self.min_max(elem, true, false),
            VecReduceOp::UMax => self.min_max(elem, false, true),
            VecReduceOp::UMin => self.min_max(elem, false, false),
            VecReduceOp::SAddLong | VecReduceOp::UAddLong => {
                let signed = op == VecReduceOp::SAddLong;
                return self.lower_long_sum(dst, src, elem, bytes, signed);
            }
            _ => None,
        };
        let Some(combine) = combine else {
            return Ok(false);
        };
        let source = self.read_vector(src, X0)?;
        if op == VecReduceOp::Add && element == 1 {
            self.emit_byte_sum(source, bytes);
        } else {
            self.copy_vector(X2, source);
            // Combine the upper half of what remains with the lower one.
            let mut remaining = bytes;
            while remaining > element {
                remaining /= 2;
                match remaining {
                    8 => self.sse_imm(PSHUFD, X3, X2, 0b1110_1110),
                    4 => self.sse_imm(PSHUFD, X3, X2, 0b0101_0101),
                    2 => self.sse_imm(PSHUFLW, X3, X2, 0b0101_0101),
                    _ => {
                        self.copy_vector(X3, X2);
                        self.vector_shift_imm(PSRLW_IMM, X3, 8);
                    }
                }
                self.sse(combine, X2, X3);
            }
        }
        self.write_extent(dst, X2, element)?;
        Ok(true)
    }

    /// Set `X2` to the sum of the unsigned bytes of `source`. Uses `X3`.
    fn emit_byte_sum(&mut self, source: PhysReg, bytes: usize) {
        self.zero_vector(X2);
        if bytes == 16 {
            self.sse(PSADBW, X2, source);
            self.sse_imm(PSHUFD, X3, X2, 0b1110_1110);
            self.sse(PADDQ, X2, X3);
        } else {
            self.sse(MOVQ, X3, source);
            self.sse(PSADBW, X2, X3);
        }
    }

    /// The sum of all elements, extended to twice their width.
    fn lower_long_sum(
        &mut self,
        dst: VReg,
        src: VReg,
        elem: VecElementType,
        bytes: usize,
        signed: bool,
    ) -> Result<bool, LowerError> {
        let element = elem.bytes();
        if element > 4 {
            return Ok(false);
        }
        let mut source = self.read_vector(src, X0)?;
        if bytes == 8 {
            self.sse(MOVQ, X0, source);
            source = X0;
        }
        if signed {
            // Make the elements unsigned, including the unused ones.
            self.load_constant(X1, sign_bits(elem));
            self.sse(PXOR, X1, source);
            source = X1;
        }
        if element == 1 {
            self.emit_byte_sum(source, 16);
        } else {
            // Add the odd elements to the even ones, then the pairs.
            let (mask, right) = if element == 2 {
                (splat(0xFFFF, 4), PSRLD_IMM)
            } else {
                (splat(0xFFFF_FFFF, 8), PSRLQ_IMM)
            };
            self.load_constant(X2, mask);
            self.sse(PAND, X2, source);
            self.copy_vector(X3, source);
            self.vector_shift_imm(right, X3, element as u8 * 8);
            self.sse(if element == 2 { PADDD } else { PADDQ }, X2, X3);
            self.sse_imm(PSHUFD, X3, X2, 0b1110_1110);
            self.sse(if element == 2 { PADDD } else { PADDQ }, X2, X3);
            if element == 2 {
                self.sse_imm(PSHUFD, X3, X2, 0b0101_0101);
                self.sse(PADDD, X2, X3);
            }
        }
        if signed {
            let bias = u128::from(16 / element) << (8 * element - 1);
            self.load_constant(X3, bias);
            let minus = match element {
                1 => PSUBW,
                2 => PSUBD,
                _ => PSUBQ,
            };
            self.sse(minus, X2, X3);
        }
        self.write_extent(dst, X2, 2 * element as usize)?;
        Ok(true)
    }
}

/// Saturating addition or subtraction, which x86-64 has for bytes and halfwords.
pub(super) fn saturating(elem: VecElementType, signed: bool, subtract: bool) -> Option<Sse> {
    let sizes = match (signed, subtract) {
        (true, false) => [PADDSB, PADDSW],
        (true, true) => [PSUBSB, PSUBSW],
        (false, false) => [PADDUSB, PADDUSW],
        (false, true) => [PSUBUSB, PSUBUSW],
    };
    match elem.bytes() {
        1 => Some(sizes[0]),
        2 => Some(sizes[1]),
        _ => None,
    }
}

/// A shuffle table with `entry(nibble)` at each position.
fn nibble_table(entry: impl Fn(u8) -> u8) -> u128 {
    (0..16).fold(0, |table, nibble| {
        table | u128::from(entry(nibble)) << (8 * nibble)
    })
}
