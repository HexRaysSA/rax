//! Bit manipulation, extension, saturation and packed arithmetic.
//!
//! Packed operations use the low 32 bits of XMM registers. The saturating
//! SSE instructions have no sticky flag that could reach the guest.

use super::super::op::{
    ExtendKind, Insn, Op, ParallelMode, ParallelShape, SaturatingKind, ShiftKind,
};
use super::asm::{Arith, Cond, RAX, RCX, RDX, Reg, Rm, ShiftOp};
use super::sse::Packed;
use super::{Class, Emitter, GE_MASK, SATURATED};

/// XMM registers of the packed operations.
const FIRST: Reg = 0;
const SECOND: Reg = 1;
const RESULT: Reg = 2;
const SELECT: Reg = 3;
const WORK: Reg = 4;
/// The sign bit of each lane.
const BIAS: Reg = 5;
const BOTTOM: Reg = 6;
const BOTTOM_SELECT: Reg = 7;

const LOW: Rm = Rm::Reg(RAX);

/// The instructions for one lane width.
struct Lanes {
    add: Packed,
    sub: Packed,
    add_signed: Packed,
    sub_signed: Packed,
    add_unsigned: Packed,
    sub_unsigned: Packed,
    average: Packed,
    equal: Packed,
    greater: Packed,
    sign_bits: u32,
    low_bits: u32,
}

const HALVES: Lanes = Lanes {
    add: Packed::AddWords,
    sub: Packed::SubWords,
    add_signed: Packed::AddSignedSaturateWords,
    sub_signed: Packed::SubSignedSaturateWords,
    add_unsigned: Packed::AddUnsignedSaturateWords,
    sub_unsigned: Packed::SubUnsignedSaturateWords,
    average: Packed::AverageWords,
    equal: Packed::CompareEqualWords,
    greater: Packed::CompareGreaterWords,
    sign_bits: 0x8000_8000,
    low_bits: 0x0001_0001,
};

const BYTES: Lanes = Lanes {
    add: Packed::AddBytes,
    sub: Packed::SubBytes,
    add_signed: Packed::AddSignedSaturateBytes,
    sub_signed: Packed::SubSignedSaturateBytes,
    add_unsigned: Packed::AddUnsignedSaturateBytes,
    sub_unsigned: Packed::SubUnsignedSaturateBytes,
    average: Packed::AverageBytes,
    equal: Packed::CompareEqualBytes,
    greater: Packed::CompareGreaterBytes,
    sign_bits: 0x8080_8080,
    low_bits: 0x0101_0101,
};

impl Emitter {
    pub(super) fn media(&mut self, insn: &Insn) -> Option<Class> {
        match insn.op {
            Op::CountLeadingZeros { rd, rm } => {
                // BSR leaves the bit index, or sets ZF for zero.
                self.asm.mov_imm(Rm::Reg(RCX), 63);
                self.asm.bit_scan_reverse(RAX, self.guest(rm));
                self.asm.cmov(Cond::Equal, RAX, Rm::Reg(RCX));
                self.asm.arith_imm(Arith::Xor, LOW, 31);
                self.asm.store(self.guest(rd), RAX);
            }
            Op::ReverseBits { rd, rm } => {
                self.asm.mov(RAX, self.guest(rm));
                self.asm.bswap(RAX);
                for (mask, shift) in [(0x0f0f_0f0f, 4), (0x3333_3333, 2), (0x5555_5555, 1)] {
                    self.asm.mov(RCX, LOW);
                    self.asm.shift_imm(ShiftOp::Shr, LOW, shift);
                    self.asm.arith_imm(Arith::And, LOW, mask);
                    self.asm.arith_imm(Arith::And, Rm::Reg(RCX), mask);
                    self.asm.shift_imm(ShiftOp::Shl, Rm::Reg(RCX), shift);
                    self.asm.arith(Arith::Or, RAX, Rm::Reg(RCX));
                }
                self.asm.store(self.guest(rd), RAX);
            }
            Op::ReverseBytes { rd, rm } => {
                let result = self.result_register(rd, &[]);
                self.asm.mov(result, self.guest(rm));
                self.asm.bswap(result);
                self.asm.store(self.guest(rd), result);
            }
            Op::ReverseBytes16 { rd, rm } => {
                self.asm.mov(RAX, self.guest(rm));
                self.asm.bswap(RAX);
                self.asm.shift_imm(ShiftOp::Rol, LOW, 16);
                self.asm.store(self.guest(rd), RAX);
            }
            Op::ReverseBytesSignedHalf { rd, rm } => {
                self.asm.mov(RAX, self.guest(rm));
                self.asm.shift_imm_16(ShiftOp::Rol, LOW, 8);
                self.asm.sign_extend_16(RAX, LOW);
                self.asm.store(self.guest(rd), RAX);
            }
            Op::BitfieldExtract {
                rd,
                rn,
                lsb,
                width,
                signed,
            } => {
                let result = self.result_register(rd, &[]);
                let source = self.guest(rn);
                match (lsb, width, signed) {
                    (0, 8, false) => self.asm.zero_extend_8(result, source),
                    (0, 8, true) => self.asm.sign_extend_8(result, source),
                    (0, 16, false) => self.asm.zero_extend_16(result, source),
                    (0, 16, true) => self.asm.sign_extend_16(result, source),
                    _ => {
                        self.asm.mov(result, source);
                        let field = Rm::Reg(result);
                        let above = 32 - lsb - width;
                        if above != 0 {
                            self.asm.shift_imm(ShiftOp::Shl, field, above);
                        }
                        let right = if signed { ShiftOp::Sar } else { ShiftOp::Shr };
                        self.asm.shift_imm(right, field, 32 - width);
                    }
                }
                self.asm.store(self.guest(rd), result);
            }
            Op::BitfieldInsert { rd, rn, lsb, width } => {
                const FIELD: Rm = Rm::Reg(RCX);
                let mask = (((1u64 << width) - 1) << lsb) as u32;
                if let Some(rn) = rn {
                    self.asm.mov(RCX, self.guest(rn));
                    self.asm.shift_imm(ShiftOp::Shl, FIELD, lsb);
                    self.asm.arith_imm(Arith::And, FIELD, mask);
                }
                self.asm.arith_imm(Arith::And, self.guest(rd), !mask);
                if rn.is_some() {
                    self.asm.arith_store(Arith::Or, self.guest(rd), RCX);
                }
            }
            Op::Extend {
                rd,
                rn,
                rm,
                rotate,
                kind,
                signed,
            } => self.extend(rd, rn, rm, rotate, kind, signed),
            Op::PackHalves {
                rd,
                rn,
                rm,
                shift,
                top_from_shift,
            } => {
                let (kind, shifted_half, plain_half) = if top_from_shift {
                    (ShiftKind::Lsl, 0xffff_0000, 0x0000_ffff)
                } else {
                    (ShiftKind::Asr, 0x0000_ffff, 0xffff_0000)
                };
                self.shifted(rm, kind, shift);
                self.asm.arith_imm(Arith::And, LOW, shifted_half);
                self.asm.mov(RCX, self.guest(rn));
                self.asm.arith_imm(Arith::And, Rm::Reg(RCX), plain_half);
                self.asm.arith(Arith::Or, RAX, Rm::Reg(RCX));
                self.asm.store(self.guest(rd), RAX);
            }
            Op::Saturate {
                rd,
                rn,
                shift: (kind, amount),
                bits,
                signed,
            } => {
                self.shifted(rn, kind, amount);
                self.saturate(rd, u32::from(bits), signed);
            }
            Op::SaturateHalves {
                rd,
                rn,
                bits,
                signed,
            } => self.saturate_halves(rd, rn, bits, signed),
            Op::SaturatingAddSub { rd, rn, rm, kind } => self.saturating_sum(rd, rn, rm, kind),
            Op::SumAbsoluteDifferences { rd, rn, rm, ra } => {
                self.asm.movd_to_xmm(FIRST, self.guest(rn));
                self.asm.movd_to_xmm(SECOND, self.guest(rm));
                self.asm
                    .packed(Packed::SumAbsoluteDifferences, FIRST, SECOND);
                self.asm.movd_from_xmm(LOW, FIRST);
                if let Some(ra) = ra {
                    self.asm.arith(Arith::Add, RAX, self.guest(ra));
                }
                self.asm.store(self.guest(rd), RAX);
            }
            Op::SelectBytes { rd, rn, rm } => {
                self.asm.mov(RAX, self.guest(rn));
                self.asm.mov(RCX, self.guest(rm));
                self.asm.arith(Arith::Xor, RAX, Rm::Reg(RCX));
                self.asm.arith(Arith::And, RAX, GE_MASK);
                self.asm.arith(Arith::Xor, RAX, Rm::Reg(RCX));
                self.asm.store(self.guest(rd), RAX);
            }
            Op::Parallel {
                rd,
                rn,
                rm,
                mode,
                shape,
            } => self.parallel(rd, rn, rm, mode, shape),
            _ => return None,
        }
        Some(Class::Native)
    }

    /// Loads `rm` shifted by a constant into EAX. An amount of 32 is valid
    /// for ASR.
    fn shifted(&mut self, rm: u8, kind: ShiftKind, amount: u8) {
        self.asm.mov(RAX, self.guest(rm));
        match (kind, amount) {
            (_, 0) => {}
            (ShiftKind::Lsl, _) => self.asm.shift_imm(ShiftOp::Shl, LOW, amount),
            (ShiftKind::Lsr, _) => self.asm.shift_imm(ShiftOp::Shr, LOW, amount),
            (ShiftKind::Asr, _) => self.asm.shift_imm(ShiftOp::Sar, LOW, amount.min(31)),
            (ShiftKind::Ror, _) => self.asm.shift_imm(ShiftOp::Ror, LOW, amount),
        }
    }

    fn extend(
        &mut self,
        rd: u8,
        rn: Option<u8>,
        rm: u8,
        rotate: u8,
        kind: ExtendKind,
        signed: bool,
    ) {
        if kind != ExtendKind::TwoBytes {
            return self.extend_low_part(rd, rn, rm, rotate, kind, signed);
        }
        self.shifted(rm, ShiftKind::Ror, rotate);
        if signed {
            self.asm.sign_extend_8(RCX, LOW);
            self.asm.zero_extend_16(RCX, Rm::Reg(RCX));
            self.asm.shift_imm(ShiftOp::Shl, LOW, 8);
            self.asm.shift_imm(ShiftOp::Sar, LOW, 8);
            self.asm.arith_imm(Arith::And, LOW, 0xffff_0000);
            self.asm.arith(Arith::Or, RAX, Rm::Reg(RCX));
        } else {
            self.asm.arith_imm(Arith::And, LOW, 0x00ff_00ff);
        }
        if let Some(rn) = rn {
            // The halves are added without a carry between them.
            self.asm.movd_to_xmm(FIRST, LOW);
            self.asm.movd_to_xmm(SECOND, self.guest(rn));
            self.asm.packed(Packed::AddWords, FIRST, SECOND);
            self.asm.movd_from_xmm(LOW, FIRST);
        }
        self.asm.store(self.guest(rd), RAX);
    }

    /// Extends the low byte or halfword of `rm`, rotated right by `rotate`
    /// bits, and adds it to `rn` if there is one.
    fn extend_low_part(
        &mut self,
        rd: u8,
        rn: Option<u8>,
        rm: u8,
        rotate: u8,
        kind: ExtendKind,
        signed: bool,
    ) {
        let result = self.result_register(rd, rn.as_slice());
        let source = if rotate == 0 {
            self.guest(rm)
        } else {
            self.shifted(rm, ShiftKind::Ror, rotate);
            LOW
        };
        match (kind, signed) {
            (ExtendKind::Byte, false) => self.asm.zero_extend_8(result, source),
            (ExtendKind::Byte, true) => self.asm.sign_extend_8(result, source),
            (_, false) => self.asm.zero_extend_16(result, source),
            (_, true) => self.asm.sign_extend_16(result, source),
        }
        match rn {
            Some(rn) if rn == rd => {
                return self.asm.arith_store(Arith::Add, self.guest(rd), result);
            }
            Some(rn) => self.asm.arith(Arith::Add, result, self.guest(rn)),
            None => {}
        }
        self.asm.store(self.guest(rd), result);
    }

    /// Stores the signed value in EAX saturated to `bits` bits and sets Q
    /// if that changes it.
    fn saturate(&mut self, rd: u8, bits: u32, signed: bool) {
        let (low, high) = if signed {
            (-(1i64 << (bits - 1)), (1i64 << (bits - 1)) - 1)
        } else {
            (0, (1i64 << bits) - 1)
        };
        self.asm.mov(RDX, LOW);
        for (limit, exceeds) in [(high, Cond::Greater), (low, Cond::Less)] {
            self.asm.mov_imm(Rm::Reg(RCX), limit as u32);
            self.asm.arith(Arith::Cmp, RAX, Rm::Reg(RCX));
            self.asm.cmov(exceeds, RAX, Rm::Reg(RCX));
        }
        self.asm.arith(Arith::Cmp, RDX, LOW);
        self.set_saturated_if(Cond::NotEqual);
        self.asm.store(self.guest(rd), RAX);
    }

    fn saturate_halves(&mut self, rd: u8, rn: u8, bits: u8, signed: bool) {
        let (low, high) = if signed {
            (-(1i32 << (bits - 1)), (1i32 << (bits - 1)) - 1)
        } else {
            (0, (1i32 << bits) - 1)
        };
        let both = |value: i32| (value as u32 & 0xffff) * 0x1_0001;
        self.asm.movd_to_xmm(FIRST, self.guest(rn));
        for (limit, op) in [
            (high, Packed::MinSignedWords),
            (low, Packed::MaxSignedWords),
        ] {
            self.constant_lanes(SECOND, both(limit));
            self.asm.packed(op, FIRST, SECOND);
        }
        self.asm.movd_from_xmm(LOW, FIRST);
        self.asm.arith(Arith::Cmp, RAX, self.guest(rn));
        self.set_saturated_if(Cond::NotEqual);
        self.asm.store(self.guest(rd), RAX);
    }

    /// QADD, QSUB, QDADD and QDSUB: `rm` plus or minus `rn` or its double.
    fn saturating_sum(&mut self, rd: u8, rn: u8, rm: u8, kind: SaturatingKind) {
        let doubles = matches!(kind, SaturatingKind::DoubleAdd | SaturatingKind::DoubleSub);
        let subtracts = matches!(kind, SaturatingKind::Sub | SaturatingKind::DoubleSub);
        self.asm.mov(RAX, self.guest(rn));
        if doubles {
            self.asm.mov(RDX, LOW);
            self.asm.arith(Arith::Add, RAX, LOW);
            self.replace_overflow();
        }
        self.asm.mov(RCX, LOW);
        self.asm.mov(RAX, self.guest(rm));
        self.asm.mov(RDX, LOW);
        let op = if subtracts { Arith::Sub } else { Arith::Add };
        self.asm.arith(op, RAX, Rm::Reg(RCX));
        self.replace_overflow();
        self.asm.store(self.guest(rd), RAX);
    }

    /// If the preceding operation overflowed, sets Q and replaces the result
    /// in EAX by the limit with the sign of the first operand in EDX.
    fn replace_overflow(&mut self) {
        let done = self.asm.new_label();
        self.asm.jcc(Cond::NoOverflow, done);
        self.asm.shift_imm(ShiftOp::Sar, Rm::Reg(RDX), 31);
        self.asm.arith_imm(Arith::Xor, Rm::Reg(RDX), 0x7fff_ffff);
        self.asm.mov(RAX, Rm::Reg(RDX));
        self.asm.arith_imm_8(Arith::Or, SATURATED, 1);
        self.asm.bind(done);
    }

    fn parallel(&mut self, rd: u8, rn: u8, rm: u8, mode: ParallelMode, shape: ParallelShape) {
        let lanes = if matches!(shape, ParallelShape::Add8 | ParallelShape::Sub8) {
            &BYTES
        } else {
            &HALVES
        };
        self.asm.movd_to_xmm(FIRST, self.guest(rn));
        match shape {
            ParallelShape::AddSubExchange | ParallelShape::SubAddExchange => {
                self.asm.mov(RAX, self.guest(rm));
                self.asm.shift_imm(ShiftOp::Ror, LOW, 16);
                self.asm.movd_to_xmm(SECOND, LOW);
                // One operation gives the bottom halfword and the other the
                // top one.
                let bottom_subtracts = shape == ParallelShape::AddSubExchange;
                self.packed(mode, bottom_subtracts, lanes);
                self.asm.mov_xmm(BOTTOM, RESULT);
                self.asm.mov_xmm(BOTTOM_SELECT, SELECT);
                self.packed(mode, !bottom_subtracts, lanes);
                self.asm.blend_words(RESULT, BOTTOM, 1);
                self.asm.blend_words(SELECT, BOTTOM_SELECT, 1);
            }
            _ => {
                self.asm.movd_to_xmm(SECOND, self.guest(rm));
                let subtracts = matches!(shape, ParallelShape::Sub16 | ParallelShape::Sub8);
                self.packed(mode, subtracts, lanes);
            }
        }
        self.asm.movd_from_xmm(self.guest(rd), RESULT);
        if matches!(mode, ParallelMode::Signed | ParallelMode::Unsigned) {
            self.asm.movd_from_xmm(GE_MASK, SELECT);
        }
    }

    /// One lane-wise addition or subtraction of [`FIRST`] and [`SECOND`],
    /// with the result in [`RESULT`] and the GE lanes in [`SELECT`].
    fn packed(&mut self, mode: ParallelMode, subtract: bool, lanes: &Lanes) {
        let asm = &mut self.asm;
        asm.mov_xmm(RESULT, FIRST);
        match mode {
            ParallelMode::Signed => {
                asm.packed(if subtract { lanes.sub } else { lanes.add }, RESULT, SECOND);
                // The saturated sum keeps the sign of the exact sum.
                asm.mov_xmm(SELECT, FIRST);
                let saturating = if subtract {
                    lanes.sub_signed
                } else {
                    lanes.add_signed
                };
                asm.packed(saturating, SELECT, SECOND);
                asm.packed(lanes.equal, WORK, WORK);
                asm.packed(lanes.greater, SELECT, WORK);
            }
            ParallelMode::Unsigned if subtract => {
                asm.packed(lanes.sub, RESULT, SECOND);
                // The second operand exceeds the first by nothing.
                asm.mov_xmm(SELECT, SECOND);
                asm.packed(lanes.sub_unsigned, SELECT, FIRST);
                asm.packed(Packed::Xor, WORK, WORK);
                asm.packed(lanes.equal, SELECT, WORK);
            }
            ParallelMode::Unsigned => {
                asm.packed(lanes.add, RESULT, SECOND);
                // The saturated and the modular sum differ if there is a
                // carry.
                asm.mov_xmm(SELECT, FIRST);
                asm.packed(lanes.add_unsigned, SELECT, SECOND);
                asm.packed(lanes.equal, SELECT, RESULT);
                asm.packed(lanes.equal, WORK, WORK);
                asm.packed(Packed::Xor, SELECT, WORK);
            }
            ParallelMode::SignedSaturating => {
                let op = if subtract {
                    lanes.sub_signed
                } else {
                    lanes.add_signed
                };
                asm.packed(op, RESULT, SECOND);
            }
            ParallelMode::UnsignedSaturating => {
                let op = if subtract {
                    lanes.sub_unsigned
                } else {
                    lanes.add_unsigned
                };
                asm.packed(op, RESULT, SECOND);
            }
            ParallelMode::SignedHalving => self.halving(subtract, true, lanes),
            ParallelMode::UnsignedHalving => self.halving(subtract, false, lanes),
        }
    }

    /// The halved sum or difference, rounded down. PAVG rounds an unsigned
    /// sum up. Signed operands are biased by the sign bit first, which
    /// biases the halved sum by the same amount.
    fn halving(&mut self, subtract: bool, signed: bool, lanes: &Lanes) {
        self.constant_lanes(BIAS, lanes.sign_bits);
        self.asm.mov_xmm(WORK, SECOND);
        if signed {
            self.asm.packed(Packed::Xor, RESULT, BIAS);
            self.asm.packed(Packed::Xor, WORK, BIAS);
        }
        if subtract {
            // (a + !b + 1) / 2 is (a - b) / 2 plus the bias.
            self.asm.packed(lanes.equal, SELECT, SELECT);
            self.asm.packed(Packed::Xor, WORK, SELECT);
            self.asm.packed(lanes.average, RESULT, WORK);
            self.asm.packed(Packed::Xor, RESULT, BIAS);
            return;
        }
        self.asm.mov_xmm(SELECT, RESULT);
        self.asm.packed(Packed::Xor, SELECT, WORK);
        self.asm.packed(lanes.average, RESULT, WORK);
        // Take back the rounding of odd sums.
        self.constant_lanes(WORK, lanes.low_bits);
        self.asm.packed(Packed::And, SELECT, WORK);
        self.asm.packed(lanes.sub, RESULT, SELECT);
        if signed {
            self.asm.packed(Packed::Xor, RESULT, BIAS);
        }
    }

    /// Loads a constant for the low 32 bits. Uses ECX.
    fn constant_lanes(&mut self, xmm: Reg, value: u32) {
        self.asm.mov_imm(Rm::Reg(RCX), value);
        self.asm.movd_to_xmm(xmm, Rm::Reg(RCX));
    }
}
