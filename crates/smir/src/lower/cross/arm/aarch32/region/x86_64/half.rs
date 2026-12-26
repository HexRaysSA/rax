//! Conversions between half and single precision, and the products of
//! half-precision numbers that VFMAL and VFMSL add to singles.
//!
//! The host widens every number exactly, like the guest. It narrows with an
//! underflow after rounding where the guest looks at the value before it. The
//! two differ for a result that rounds up to the least normal number.

use super::super::copies::view;
use super::super::scalar::Precision;
use super::super::vector::{Float, Vector};
use super::asm::{Arith, Cond, RAX, RCX, RDX, Rm, mem};
use super::float::{LIMIT, SPECIAL, WORK};
use super::sse::{Format, Packed};
use super::vector::{FIRST, RESULT, SECOND, repeat};
use super::{Emitter, Label};

/// FPSCR.AHP, which selects the alternative half-precision format.
const ALTERNATIVE_FORMAT: u32 = 1 << 26;
/// FPSCR.FZ16.
pub(super) const FLUSH_HALVES: u32 = 1 << 19;

/// The magnitude of the least normal number.
const LEAST_NORMAL: u32 = 0x0400;
const HALFWORD: u8 = 1;

/// The control bits of VCVTPS2PH for rounding to nearest, and for the rounding
/// mode of MXCSR.
const NEAREST: u8 = 0;
const CURRENT_ROUNDING: u8 = 4;

impl Emitter {
    /// Whether the host converts between half precision and the others.
    pub(super) fn converts_halves(&self) -> bool {
        self.features.f16c && self.config.fp.control & ALTERNATIVE_FORMAT == 0
    }

    /// Whether the host has the products of half-precision numbers.
    pub(super) fn multiplies_halves(&self) -> bool {
        self.converts_halves() && self.features.fma && self.config.fp.control & FLUSH_HALVES == 0
    }

    /// Emits VCVTB and VCVTT. The registers are byte offsets.
    pub(super) fn resize_half(
        &mut self,
        from: Precision,
        to: Precision,
        d: u8,
        m: u8,
        special: Label,
    ) {
        if from == Precision::Half {
            self.asm.zero_extend_16(RAX, mem(RCX, u32::from(m)));
            self.asm.movd_to_xmm(FIRST, Rm::Reg(RAX));
            self.asm.halves_to_singles(RESULT, FIRST);
            if to == Precision::Double {
                self.asm.resize(Format::Single, RESULT, Rm::Reg(RESULT));
            }
            self.check_nan(to, special);
            self.store_scalar(to, d / 4);
            return;
        }
        if from == Precision::Double {
            self.load_scalar(FIRST, from, m / 4);
            self.asm.packed(Packed::Xor, RESULT, RESULT);
            self.asm.resize(Format::Double, RESULT, Rm::Reg(FIRST));
        } else {
            self.load_view(RESULT, view(from, m / 4));
        }
        self.check_nan(Precision::Single, special);
        if from == Precision::Double {
            self.check_second_rounding(special);
        }
        self.round_to_half(special);
        self.store_element(d, HALFWORD, RAX);
    }

    /// Rounds the single in [`RESULT`], whose other elements are zeros, to a
    /// half in EAX. Uses [`FIRST`] and RDX.
    pub(super) fn round_to_half(&mut self, special: Label) {
        self.asm.singles_to_halves(FIRST, RESULT, CURRENT_ROUNDING);
        self.asm.movd_from_xmm(Rm::Reg(RAX), FIRST);
        self.asm.zero_extend_16(RAX, Rm::Reg(RAX));
        self.asm.mov(RDX, Rm::Reg(RAX));
        self.asm.arith_imm(Arith::And, Rm::Reg(RDX), 0x7fff);
        self.asm.arith_imm(Arith::Cmp, Rm::Reg(RDX), LEAST_NORMAL);
        self.asm.jcc(Cond::Equal, special);
    }

    /// Emits VCVT from the halves of a doubleword to a quadword of singles.
    pub(super) fn widen_halves(&mut self, d: u8, m: u8, special: Label) {
        self.load_vector(FIRST, m, false);
        self.asm.halves_to_singles(RESULT, FIRST);
        self.begin_checks();
        self.find_nan(RESULT);
        self.leave_if_special(special);
        self.store_vector(d, RESULT, true);
    }

    /// Emits VCVT from a quadword of singles to the halves of a doubleword.
    pub(super) fn narrow_singles(&mut self, d: u8, m: u8, special: Label) {
        self.load_vector(RESULT, m, true);
        self.begin_checks();
        self.find_subnormal(&[RESULT]);
        self.find_nan(RESULT);
        self.leave_if_special(special);
        self.round_to_halves(special);
        self.store_vector(d, RESULT, false);
    }

    /// Rounds the singles in [`RESULT`] to halves in its lower half.
    pub(super) fn round_to_halves(&mut self, special: Label) {
        self.begin_checks();
        self.asm.singles_to_halves(RESULT, RESULT, NEAREST);
        // Twice the number has no sign.
        self.asm.mov_xmm(WORK, RESULT);
        self.asm.packed(Packed::AddWords, WORK, WORK);
        self.constant(LIMIT, repeat(HALFWORD, u64::from(LEAST_NORMAL * 2)));
        self.asm.packed(Packed::CompareEqualWords, WORK, LIMIT);
        self.asm.packed(Packed::Or, SPECIAL, WORK);
        self.leave_if_special(special);
    }

    /// Emits VFMAL and VFMSL.
    pub(super) fn accumulate_halves(&mut self, vector: &Vector, special: Label) {
        let Vector::MultiplyAccumulateLong {
            subtract,
            quad,
            d,
            n,
            m,
            lane,
        } = *vector
        else {
            unreachable!("{vector:?} does not multiply half-precision numbers");
        };
        for (operand, first, lane) in [(FIRST, n, None), (SECOND, m, lane)] {
            let offset = u32::from(first) * 4;
            match lane {
                Some(lane) => {
                    let element = mem(RCX, offset + (u32::from(lane) << HALFWORD));
                    self.duplicate_element(operand, element, HALFWORD);
                }
                None if quad => self.asm.movq_load(operand, mem(RCX, offset)),
                None => self.asm.movd_to_xmm(operand, mem(RCX, offset)),
            }
            self.asm.halves_to_singles(operand, operand);
            if !quad {
                self.asm.movq_load(operand, Rm::Reg(operand));
            }
        }
        self.load_vector(RESULT, d, quad);
        let op = if subtract { Float::Fmls } else { Float::Fmla };
        self.float_binary(op, special);
        self.store_vector(d, RESULT, quad);
    }
}
