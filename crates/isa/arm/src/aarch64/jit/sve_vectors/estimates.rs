//! `FRECPE` and `FRSQRTE` of single-precision numbers while FPCR.AH is set.
//!
//! A host with FEAT_RPRES then gives estimates of 12 bits. A guest without the
//! extension gets 8 bits. They are not the longer ones rounded: `RecipEstimate()`
//! computes both from operands of their own length, see
//! `docs/specifications/arm/pauth/shared_pseudocode-2025-12.xml`. The estimates of
//! half precision have 8 bits on every host. They depend on the same upper bits of
//! the fraction, and those of the square root on the lowest bit of the exponent.

use super::builder::*;
use super::*;
use std::sync::OnceLock;

/// `FRECPE` of single-precision numbers, in all of its forms. `FRSQRTE` has bit 29
/// set.
const FRECPE: u32 = 0x0ea1_d800;
const FORMS: u32 = 1 << 28 | 1 << 29 | 1 << 30;
/// `FRECPE Vd.8H, Vn.8H`
const FRECPE_HALVES: u32 = 0x4ef9_d800;

/// Whether the host gives longer estimates than the guest expects with FPCR.AH.
fn host_has_longer_estimates() -> bool {
    static LONGER: OnceLock<bool> = OnceLock::new();
    *LONGER.get_or_init(|| {
        // FPCR.AH. The write has no effect on a host without FEAT_AFP.
        const ALTERNATE: u64 = 1 << 1;
        const ONE: u32 = 0x3f80_0000;
        let estimate: u32;
        // SAFETY: the sequence restores FPCR and FPSR, writes only the registers that it
        // declares and does not access memory.
        unsafe {
            core::arch::asm!(
                "mrs {control}, fpcr",
                "mrs {status}, fpsr",
                "orr {probe}, {control}, {alternate}",
                "msr fpcr, {probe}",
                "fmov {value:s}, {one:w}",
                "frecpe {value:s}, {value:s}",
                "msr fpcr, {control}",
                "msr fpsr, {status}",
                "fmov {estimate:w}, {value:s}",
                control = out(reg) _,
                status = out(reg) _,
                probe = out(reg) _,
                alternate = in(reg) ALTERNATE,
                one = in(reg) ONE,
                value = out(vreg) _,
                estimate = lateout(reg) estimate,
                options(nomem, nostack, preserves_flags),
            );
        }
        // The lowest bit of an estimate of 8 bits is bit 15.
        estimate & 0x7fff != 0
    })
}

/// Whether the host gives a longer estimate for the A64 instruction `word` with
/// FPCR.AH.
pub(in crate::aarch64::jit) fn is_longer_estimate(word: u32) -> bool {
    word & 0x8fff_fc00 == FRECPE && host_has_longer_estimates()
}

/// The steps for the guest instruction `raw`, which is `word` or the SVE
/// instruction with the same effect. [`is_longer_estimate`] has to be true.
pub(in crate::aarch64::jit) fn short_estimate(raw: u32, word: u32) -> Option<OpKind> {
    debug_assert!(word & !(FORMS | 0x3ff) == FRECPE);
    let is_scalar = word >> 28 & 1 != 0;
    let mut builder = Builder::new(word);
    let (rd, rn) = (builder.zd(), builder.zn());

    // Halves between 0.5 and 2.0 with the same upper bits of the fraction, and with the
    // lowest bit of the exponent. The upper halves are zeros. With AH, no operand
    // raises an exception.
    const SRI: u32 = 0x6f00_4400;
    const WORDS: u32 = 2;
    const DROPPED: u32 = 13;
    let shifted = builder.temporary();
    builder.shift_left(SHL, WORDS, shifted, rn, 8);
    let estimate = builder.constant(splat(WORDS, 0x3800));
    builder.reads(estimate);
    builder.shift_right(SRI, WORDS, estimate, shifted, DROPPED + 8);
    builder.two(FRECPE_HALVES | word & 1 << 29, estimate, estimate);
    builder.shift_left(SHL, WORDS, estimate, estimate, DROPPED);

    // Zeros, infinities and NaNs are right, and the exponents of the others. A
    // scalar instruction may keep the other elements of its destination.
    let full = word & (FORMS | 0xffff_fc00);
    if is_scalar {
        builder.reads(rd);
    }
    builder.two(full, rd, rn);
    let magnitude = shifted;
    if is_scalar {
        builder.element_to_scalar(WORDS, magnitude, rd, 0);
        builder.shift_left(SHL, WORDS, magnitude, magnitude, 1);
    } else {
        builder.shift_left(SHL, WORDS, magnitude, rd, 1);
    }
    // An exponent from 1 to 254.
    let one = builder.constant(splat(WORDS, 1 << 24));
    builder.three(ADD | WORDS << 22, magnitude, magnitude, one);
    builder.constant_in(one, splat(WORDS, 2 << 24));
    builder.three(CMHS | WORDS << 22, magnitude, magnitude, one);
    // The 23 bits of the fraction.
    builder.shift_right(USHR, WORDS, magnitude, magnitude, 9);
    builder.reads(rd);
    builder.three(BIT, rd, estimate, magnitude);

    let mut sequence = builder.finish()?;
    sequence.raw = raw;
    let operation = ArmRuntimeOp::Sequence(Box::new(sequence));
    operation.valid().then_some(OpKind::ArmRuntime(operation))
}
