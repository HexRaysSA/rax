//! Bit manipulation, extension, saturation and packed arithmetic.
//!
//! Packed operations use the vector unit, avoiding the saturating host
//! instructions: those would set FPSR.QC, which the guest can observe in its
//! FPSCR.

use super::asm::{LogicalImmediate, Reg, Shift, Shifted, Transfer, Unary, ZR};
use super::{Class, Emitter, STATE, T0, T2, T4, T5};
use crate::abi::aarch32::region::A32NativeState;
use crate::lower::cross::arm::aarch32::region::op::{
    ExtendKind, Insn, Op, ParallelMode, ParallelShape, SaturatingKind, ShiftKind,
};

/// Vector instructions on two 64-bit sources, for bytes. The halfword form
/// sets bit 22.
#[derive(Clone, Copy)]
#[repr(u32)]
enum Lanes {
    Add = 0x0e20_8400,
    Sub = 0x2e20_8400,
    SignedHalvingAdd = 0x0e20_0400,
    UnsignedHalvingAdd = 0x2e20_0400,
    SignedHalvingSub = 0x0e20_2400,
    UnsignedHalvingSub = 0x2e20_2400,
    UnsignedHigher = 0x2e20_3400,
    UnsignedHigherOrSame = 0x2e20_3c00,
    SignedMax = 0x0e20_6400,
    SignedMin = 0x0e20_6c00,
    UnsignedMax = 0x2e20_6400,
    UnsignedMin = 0x2e20_6c00,
    UnsignedAbsoluteDifference = 0x2e20_7400,
}

/// Host vector registers of the packed operations.
const FIRST: Reg = 0;
const SECOND: Reg = 1;
const RESULT: Reg = 2;
const SELECT: Reg = 3;
const WORK: Reg = 4;

impl Emitter {
    pub(super) fn media(&mut self, insn: &Insn) -> Option<Class> {
        match insn.op {
            Op::CountLeadingZeros { rd, rm } => self.asm.unary(Unary::Clz, rd, rm),
            Op::ReverseBits { rd, rm } => self.asm.unary(Unary::Rbit, rd, rm),
            Op::ReverseBytes { rd, rm } => self.asm.unary(Unary::Rev, rd, rm),
            Op::ReverseBytes16 { rd, rm } => self.asm.unary(Unary::Rev16, rd, rm),
            Op::ReverseBytesSignedHalf { rd, rm } => {
                self.asm.unary(Unary::Rev16, T0, rm);
                self.asm.sbfx(rd, T0, 0, 16);
            }
            Op::BitfieldExtract {
                rd,
                rn,
                lsb,
                width,
                signed,
            } => {
                let (lsb, width) = (u32::from(lsb), u32::from(width));
                if signed {
                    self.asm.sbfx(rd, rn, lsb, width);
                } else {
                    self.asm.ubfx(rd, rn, lsb, width);
                }
            }
            Op::BitfieldInsert { rd, rn, lsb, width } => {
                let source = rn.unwrap_or(ZR);
                self.asm.bfi(rd, source, u32::from(lsb), u32::from(width));
            }
            Op::Extend {
                rd,
                rn,
                rm,
                rotate,
                kind,
                signed,
            } => self.extend(rd, rn, rm, u32::from(rotate), kind, signed),
            Op::PackHalves {
                rd,
                rn,
                rm,
                shift,
                top_from_shift,
            } => {
                if top_from_shift {
                    self.shift_by_constant(T0, rm, ShiftKind::Lsl, shift);
                    self.asm.bfi(T0, rn, 0, 16);
                } else {
                    self.shift_by_constant(T2, rm, ShiftKind::Asr, shift);
                    self.asm.mov(T0, rn);
                    self.asm.bfi(T0, T2, 0, 16);
                }
                self.asm.mov(rd, T0);
            }
            Op::Saturate {
                rd,
                rn,
                shift: (kind, amount),
                bits,
                signed,
            } => {
                self.shift_by_constant(T0, rn, kind, amount);
                self.saturate(u32::from(bits), signed);
                self.asm.mov(rd, T0);
            }
            Op::SaturateHalves {
                rd,
                rn,
                bits,
                signed,
            } => self.saturate_halves(rd, rn, bits, signed),
            Op::SaturatingAddSub { rd, rn, rm, kind } => self.saturating_sum(rd, rn, rm, kind),
            Op::SumAbsoluteDifferences { rd, rn, rm, ra } => {
                self.to_vector(FIRST, rn);
                self.to_vector(SECOND, rm);
                self.lanes(
                    Lanes::UnsignedAbsoluteDifference,
                    false,
                    FIRST,
                    FIRST,
                    SECOND,
                );
                // UADDLV H0, V0.8B
                self.asm.word(0x2e30_3800);
                self.from_vector(T0, FIRST);
                self.asm.rrr(Shifted::Add, rd, T0, ra.unwrap_or(ZR));
            }
            Op::SelectBytes { rd, rn, rm } => {
                self.asm
                    .transfer(Transfer::Ldr, T2, STATE, A32NativeState::GE_MASK_OFFSET);
                self.asm.rrr(Shifted::And, T0, rn, T2);
                self.asm.rrr(Shifted::Bic, T4, rm, T2);
                self.asm.rrr(Shifted::Orr, rd, T0, T4);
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

    fn extend(
        &mut self,
        rd: Reg,
        rn: Option<Reg>,
        rm: Reg,
        rotate: u32,
        kind: ExtendKind,
        signed: bool,
    ) {
        let result = if rn.is_some() { T0 } else { rd };
        if kind == ExtendKind::TwoBytes {
            let source = self.rotated(rm, rotate);
            if signed {
                self.asm.sbfx(T4, source, 0, 8);
                self.asm.sbfx(T5, source, 16, 8);
                self.asm.bfi(T4, T5, 16, 16);
                self.asm.mov(result, T4);
            } else {
                self.logical_constant(LogicalImmediate::And, result, source, 0x00ff_00ff);
            }
            if let Some(rn) = rn {
                // The halves are added without a carry between them.
                self.asm.shifted(Shifted::Orr, T2, ZR, T0, Shift::Lsr, 16);
                self.asm.shifted(Shifted::Add, T2, T2, rn, Shift::Lsr, 16);
                self.asm.rrr(Shifted::Add, T0, T0, rn);
                self.asm.bfi(T0, T2, 16, 16);
                self.asm.mov(rd, T0);
            }
            return;
        }
        let width = if kind == ExtendKind::Byte { 8 } else { 16 };
        let (source, lsb) = if rotate + width > 32 {
            (self.rotated(rm, rotate), 0)
        } else {
            (rm, rotate)
        };
        if signed {
            self.asm.sbfx(result, source, lsb, width);
        } else {
            self.asm.ubfx(result, source, lsb, width);
        }
        if let Some(rn) = rn {
            self.asm.rrr(Shifted::Add, rd, rn, T0);
        }
    }

    /// The register that holds `rm` rotated right.
    fn rotated(&mut self, rm: Reg, rotate: u32) -> Reg {
        if rotate == 0 {
            return rm;
        }
        self.asm.extr(T2, rm, rm, rotate);
        T2
    }

    /// Saturates the signed value in [`T0`] to `bits` bits and sets Q if
    /// that changes it.
    fn saturate(&mut self, bits: u32, signed: bool) {
        if signed && bits == 32 {
            return;
        }
        let done = self.asm.new_label();
        if signed {
            self.asm.sbfx(T2, T0, 0, bits);
            self.asm.rrr(Shifted::Eor, T2, T2, T0);
            self.asm.cbz(T2, done);
            // The limit is 2^(bits - 1) - 1, or its complement.
            self.asm.constant(T2, (1 << (bits - 1)) - 1);
            self.asm.shifted(Shifted::Eor, T0, T2, T0, Shift::Asr, 31);
        } else {
            self.shift_by_constant(T2, T0, ShiftKind::Lsr, bits as u8);
            self.asm.cbz(T2, done);
            self.asm.constant(T2, ((1u64 << bits) - 1) as u32);
            self.asm.shifted(Shifted::Bic, T0, T2, T0, Shift::Asr, 31);
        }
        self.asm.constant(T2, 1);
        self.or_saturated(T2);
        self.asm.bind(done);
    }

    fn saturate_halves(&mut self, rd: Reg, rn: Reg, bits: u8, signed: bool) {
        let (low, high) = if signed {
            (-(1i32 << (bits - 1)), (1i32 << (bits - 1)) - 1)
        } else {
            (0, (1i32 << bits) - 1)
        };
        let both = |value: i32| (value as u32 & 0xffff) * 0x1_0001;
        self.to_vector(FIRST, rn);
        for (limit, op) in [(high, Lanes::SignedMin), (low, Lanes::SignedMax)] {
            self.asm.constant(T0, both(limit));
            self.to_vector(SECOND, T0);
            self.lanes(op, true, FIRST, FIRST, SECOND);
        }
        self.from_vector(T0, FIRST);
        self.asm.rrr(Shifted::Eor, T2, T0, rn);
        self.asm.mov(rd, T0);
        let done = self.asm.new_label();
        self.asm.cbz(T2, done);
        self.asm.constant(T2, 1);
        self.or_saturated(T2);
        self.asm.bind(done);
    }

    /// QADD, QSUB, QDADD and QDSUB: `rm` plus or minus `rn` or its double.
    fn saturating_sum(&mut self, rd: Reg, rn: Reg, rm: Reg, kind: SaturatingKind) {
        let doubles = matches!(kind, SaturatingKind::DoubleAdd | SaturatingKind::DoubleSub);
        let subtracts = matches!(kind, SaturatingKind::Sub | SaturatingKind::DoubleSub);
        self.asm.sxtw(T0, rn);
        if doubles {
            self.asm.shifted_x(Shifted::Orr, T0, ZR, T0, Shift::Lsl, 1);
            self.saturate_word();
            self.asm.sxtw(T0, T0);
        }
        self.asm.sxtw(T4, rm);
        let op = if subtracts {
            Shifted::Sub
        } else {
            Shifted::Add
        };
        self.asm.shifted_x(op, T0, T4, T0, Shift::Lsl, 0);
        self.saturate_word();
        self.asm.mov(rd, T0);
    }

    /// Saturates the 33-bit signed value in [`T0`] to 32 bits and sets Q if
    /// that changes it.
    fn saturate_word(&mut self) {
        let done = self.asm.new_label();
        self.asm.shifted_x(Shifted::Eor, T2, T0, T0, Shift::Lsr, 1);
        self.asm.tbz(T2, 31, done);
        self.asm.asr_x(T0, T0, 63);
        self.logical_constant(LogicalImmediate::Eor, T0, T0, 0x7fff_ffff);
        self.asm.constant(T2, 1);
        self.or_saturated(T2);
        self.asm.bind(done);
    }

    fn parallel(&mut self, rd: Reg, rn: Reg, rm: Reg, mode: ParallelMode, shape: ParallelShape) {
        let halves = !matches!(shape, ParallelShape::Add8 | ParallelShape::Sub8);
        self.to_vector(FIRST, rn);
        let exchanges = matches!(
            shape,
            ParallelShape::AddSubExchange | ParallelShape::SubAddExchange
        );
        if exchanges {
            self.asm.extr(T0, rm, rm, 16);
            self.to_vector(SECOND, T0);
        } else {
            self.to_vector(SECOND, rm);
        }
        let sets_ge = matches!(mode, ParallelMode::Signed | ParallelMode::Unsigned);
        match shape {
            ParallelShape::Add16 | ParallelShape::Add8 => self.packed(mode, false, halves),
            ParallelShape::Sub16 | ParallelShape::Sub8 => self.packed(mode, true, halves),
            ParallelShape::AddSubExchange | ParallelShape::SubAddExchange => {
                // One operation gives the bottom halfword and the other the
                // top one.
                let bottom_subtracts = shape == ParallelShape::AddSubExchange;
                self.packed(mode, bottom_subtracts, true);
                self.asm.word(vector_move(5, RESULT));
                self.asm.word(vector_move(6, SELECT));
                self.packed(mode, !bottom_subtracts, true);
                self.asm.word(insert_bottom_half(RESULT, 5));
                self.asm.word(insert_bottom_half(SELECT, 6));
            }
        }
        self.from_vector(rd, RESULT);
        if sets_ge {
            self.from_vector(T0, SELECT);
            self.asm
                .transfer(Transfer::Str, T0, STATE, A32NativeState::GE_MASK_OFFSET);
        }
    }

    /// One lane-wise addition or subtraction of [`FIRST`] and [`SECOND`],
    /// with the result in [`RESULT`] and the GE lanes in [`SELECT`].
    fn packed(&mut self, mode: ParallelMode, subtract: bool, halves: bool) {
        let modular = if subtract { Lanes::Sub } else { Lanes::Add };
        let signed_halving = if subtract {
            Lanes::SignedHalvingSub
        } else {
            Lanes::SignedHalvingAdd
        };
        match mode {
            ParallelMode::Signed => {
                self.lanes(modular, halves, RESULT, FIRST, SECOND);
                // The halved sum keeps the sign of the exact sum.
                self.lanes(signed_halving, halves, SELECT, FIRST, SECOND);
                self.asm.word(compare_not_negative(SELECT, SELECT, halves));
            }
            ParallelMode::Unsigned => {
                self.lanes(modular, halves, RESULT, FIRST, SECOND);
                if subtract {
                    self.lanes(Lanes::UnsignedHigherOrSame, halves, SELECT, FIRST, SECOND);
                } else {
                    // A carry leaves a sum below either addend.
                    self.lanes(Lanes::UnsignedHigher, halves, SELECT, FIRST, RESULT);
                }
            }
            ParallelMode::SignedHalving => {
                self.lanes(signed_halving, halves, RESULT, FIRST, SECOND);
            }
            ParallelMode::UnsignedHalving => {
                let op = if subtract {
                    Lanes::UnsignedHalvingSub
                } else {
                    Lanes::UnsignedHalvingAdd
                };
                self.lanes(op, halves, RESULT, FIRST, SECOND);
            }
            ParallelMode::UnsignedSaturating if subtract => {
                // max(a, b) - b
                self.lanes(Lanes::UnsignedMax, halves, WORK, FIRST, SECOND);
                self.lanes(Lanes::Sub, halves, RESULT, WORK, SECOND);
            }
            ParallelMode::UnsignedSaturating => {
                // a + min(b, !a)
                self.asm.word(vector_not(WORK, FIRST));
                self.lanes(Lanes::UnsignedMin, halves, WORK, WORK, SECOND);
                self.lanes(Lanes::Add, halves, RESULT, FIRST, WORK);
            }
            ParallelMode::SignedSaturating => self.packed_signed_saturating(subtract, halves),
        }
    }

    /// Saturates in lanes of twice the width.
    fn packed_signed_saturating(&mut self, subtract: bool, halves: bool) {
        const SADDL: u32 = 0x0e20_0000;
        const SSUBL: u32 = 0x0e20_2000;
        const XTN: u32 = 0x0e21_2800;
        const HALVES: u32 = 1 << 22;
        const QUAD: u32 = 1 << 30;
        let size = if halves { HALVES } else { 0 };
        let wide = if subtract { SSUBL } else { SADDL };
        self.asm.word(
            wide | size | u32::from(SECOND) << 16 | u32::from(FIRST) << 5 | u32::from(RESULT),
        );
        // The limits 0x7fff and -0x8000 are byte immediates shifted in with
        // ones; 0x7f and -0x80 are plain byte immediates.
        let (high, low) = if halves {
            (0x4f03_c7e0, 0x6f03_c7e0)
        } else {
            (0x4f03_87e0, 0x6f03_87e0)
        };
        let lane_size = if halves { 2 << 22 } else { 1 << 22 };
        for (limit, op) in [(high, Lanes::SignedMin), (low, Lanes::SignedMax)] {
            self.asm.word(limit | u32::from(WORK));
            self.asm.word(
                op as u32
                    | QUAD
                    | lane_size
                    | u32::from(WORK) << 16
                    | u32::from(RESULT) << 5
                    | u32::from(RESULT),
            );
        }
        self.asm
            .word(XTN | size | u32::from(RESULT) << 5 | u32::from(RESULT));
    }

    fn lanes(&mut self, op: Lanes, halves: bool, vd: Reg, vn: Reg, vm: Reg) {
        self.asm.word(
            op as u32
                | u32::from(halves) << 22
                | u32::from(vm) << 16
                | u32::from(vn) << 5
                | u32::from(vd),
        );
    }

    /// FMOV Sd, Wn, which clears the rest of the vector.
    pub(super) fn to_vector(&mut self, vd: Reg, rn: Reg) {
        self.asm
            .word(0x1e27_0000 | u32::from(rn) << 5 | u32::from(vd));
    }

    /// FMOV Wd, Sn.
    pub(super) fn from_vector(&mut self, rd: Reg, vn: Reg) {
        self.asm
            .word(0x1e26_0000 | u32::from(vn) << 5 | u32::from(rd));
    }
}

/// MOV Vd.8B, Vn.8B.
fn vector_move(vd: Reg, vn: Reg) -> u32 {
    0x0ea0_1c00 | u32::from(vn) << 16 | u32::from(vn) << 5 | u32::from(vd)
}

/// MVN Vd.8B, Vn.8B.
fn vector_not(vd: Reg, vn: Reg) -> u32 {
    0x2e20_5800 | u32::from(vn) << 5 | u32::from(vd)
}

/// MOV Vd.H[0], Vn.H[0].
fn insert_bottom_half(vd: Reg, vn: Reg) -> u32 {
    0x6e02_0400 | u32::from(vn) << 5 | u32::from(vd)
}

/// CMGE Vd, Vn, #0.
fn compare_not_negative(vd: Reg, vn: Reg, halves: bool) -> u32 {
    0x2e20_8800 | u32::from(halves) << 22 | u32::from(vn) << 5 | u32::from(vd)
}
