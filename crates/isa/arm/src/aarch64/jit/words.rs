//! What the native tiers need to know about an instruction word before lifting.
//!
//! These rules read the original encoding. After optimization the operands no
//! longer show how the guest named them: SP and X29 are interchangeable once
//! `mov x29, sp` has run, but only an access through SP is alignment-checked.

use super::*;
use rax_model_arm::common::fp_access::is_streaming_instruction;

/// `NOP`.
const NOP: u32 = 0xd503_201f;

/// Register number that names SP as a base or as an address result.
const SP: u32 = 31;

/// Whether execution does not continue after `raw` in the state before it: `raw`
/// takes an exception, returns from one, or stops the CPU.
///
/// A region ends at these instructions. The interpreter executes them, except for
/// those of [`changes_level`](super::levels::changes_level) in a VM.
pub(super) fn leaves_stream(raw: u32) -> bool {
    // SVC, HVC, SMC, BRK, HLT and DCPS1-3.
    raw & 0xff00_0000 == 0xd400_0000
        // WFI.
        || raw == 0xd503_207f
        // ERET, ERETAA and ERETAB, then DRPS, which is UNDEFINED.
        || raw & 0xffff_f3e0 == 0xd69f_03e0
        || raw == 0xd6bf_03e0
        // UDF, the unallocated groups, and SME except for a few instructions, which
        // are all undefined here.
        || matches!((raw >> 25) & 0xf, 0b0000 | 0b0001 | 0b0011) && !is_streaming_instruction(raw)
}

/// Whether `raw` is a system instruction without SMIR. Native code accesses the
/// fields of the CPU for it or calls the interpreter's semantic function.
///
/// `NOP`, `YIELD`, `DMB`, `DSB`, `CLREX`, the flag conversions and the accesses
/// to `NZCV`, `FPCR` and `FPSR` have SMIR. The caller has replaced the hints that
/// [`is_inert_hint`] accepts.
pub(super) fn is_interpreted_system(raw: u32) -> bool {
    // System instructions: MSR, MRS, SYS, hints, barriers and PSTATE writes.
    if raw & 0xffc0_0000 != 0xd500_0000 {
        return false;
    }
    if raw == NOP || raw == 0xd503_203f {
        return false;
    }
    // Barriers with CRn = 3: CLREX (op2 = 2), DSB (4) and DMB (5).
    if raw & 0xffff_f01f == 0xd503_301f {
        return !matches!((raw >> 5) & 7, 2 | 4 | 5);
    }
    // CFINV, XAFLAG and AXFLAG, whatever their unused CRm holds.
    if raw & 0xffff_f01f == 0xd500_401f {
        return (raw >> 5) & 7 > 2;
    }
    // MRS and MSR of S3_3_C4_C2_0, S3_3_C4_C4_0 and S3_3_C4_C4_1.
    !matches!(raw & 0xffdf_ffe0, 0xd51b_4200 | 0xd51b_4400 | 0xd51b_4420)
}

/// Whether `raw` is in the group of the SVE instructions.
pub(super) fn is_scalable(raw: u32) -> bool {
    raw >> 25 & 15 == 0b0010
}

/// Whether `raw` is a conversion of SVE to or from half precision, which ignores
/// FPCR.AHP: `FCVT`, `FCVTNT` or `FCVTLT`.
pub(super) fn converts_scalable_halves(raw: u32) -> bool {
    raw & 0xffbe_e000 == 0x6588_a000 || raw & 0xfffe_e000 == 0x6488_a000
}

/// Whether `raw` is a `DSB`, with or without the `nXS` qualifier.
pub(super) fn is_synchronization_barrier(raw: u32) -> bool {
    raw & 0xffff_f0ff == 0xd503_309f || raw & 0xffff_f3ff == 0xd503_323f
}

/// Whether `raw` is in one of the groups whose instructions access memory: the loads
/// and stores, those of SVE, and `DC ZVA`, `DC GVA` and `DC GZVA`.
pub(super) fn is_access(raw: u32) -> bool {
    // Loads and stores have op0 = x1x0, those of SVE op0 = 0010.
    raw >> 25 & 0b0101 == 0b0100
        || is_scalable(raw) && raw >> 31 != 0
        || raw & 0xffff_ff00 == 0xd50b_7400
}

/// Whether `raw` is a hint that has no effect on a CPU with `features`.
///
/// The pointer-authentication hints are `NOP`s without `FEAT_PAuth`. A `BTI`
/// checks PSTATE.BTYPE on entry, which is zero inside native code. The wait and
/// event hints and `YIELD` act on the scheduler. Everything else, such as the
/// error, profiling and speculation barriers and the unallocated hints, does
/// nothing on this CPU.
pub(super) fn is_inert_hint(raw: u32, features: ArmFeatures) -> bool {
    if raw & 0xffff_f01f != NOP {
        return false;
    }
    match (raw >> 5) & 0x7f {
        // YIELD, WFE, WFI, SEV and SEVL.
        1..=5 => false,
        // XPACLRI and the PACxx/AUTxx forms with fixed operands.
        7 | 8 | 10 | 12 | 14 | 24..=31 => !features.contains(ArmFeatures::PACA),
        _ => true,
    }
}

/// The word to lift in place of `raw`, with the same effect on a CPU with
/// `features`: `NOP` for a hint without effect, for example.
pub(super) fn lifted_word(raw: u32, features: ArmFeatures) -> u32 {
    // XPACI and XPACD of XZR.
    let strips_zero = raw & !(1 << 10) == 0xdac1_43ff && features.contains(ArmFeatures::PACA);
    if is_inert_hint(raw, features) || strips_zero {
        return NOP;
    }
    // CFINV, XAFLAG and AXFLAG do not use CRm.
    if raw & 0xffff_f01f == 0xd500_401f && raw >> 5 & 7 <= 2 {
        return raw & !(15 << 8);
    }
    load_of_own_base(raw).unwrap_or(raw)
}

/// `raw` with ones in the register fields that an ordered or exclusive access
/// does not use. They should be ones, and this CPU ignores them.
pub(super) fn without_unused_registers(raw: u32) -> u32 {
    const STATUS: u32 = 31 << 16;
    const SECOND: u32 = 31 << 10;
    if raw & 0x3f00_0000 != 0x0800_0000 {
        return raw;
    }
    let bit = |position: u32| raw >> position & 1 != 0;
    let (is_ordered, is_load, is_pair) = (bit(23), bit(22), bit(21));
    let unused = match (is_ordered, is_pair) {
        // LDAR, STLR, LDLAR and STLLR
        (true, false) => STATUS | SECOND,
        (false, false) if is_load => STATUS | SECOND,
        (false, false) => SECOND,
        (false, true) if is_load && bit(31) => STATUS,
        // STXP, CAS and CASP use all fields or define their values.
        _ => 0,
    };
    raw | unused
}

/// The load without writeback that has the effect of `raw`, a load with
/// writeback to a register that it loads. This is CONSTRAINED UNPREDICTABLE, and
/// the register keeps the loaded value on this CPU.
fn load_of_own_base(raw: u32) -> Option<u32> {
    const PRE_INDEX_PAIR: u32 = 1 << 24;
    const PRE_INDEX: u32 = 1 << 11;
    let (rt, rn, rt2) = (raw & 31, raw >> 5 & 31, raw >> 10 & 31);
    let (size, opc) = (raw >> 30, raw >> 22 & 3);
    if rn == 31 {
        return None;
    }
    // LDP and LDPSW become the form with a signed offset.
    if raw & 0x3ec0_0000 == 0x28c0_0000 && size != 3 {
        let offset = if raw & PRE_INDEX_PAIR != 0 {
            raw & 0x7f << 15
        } else {
            0
        };
        let word = raw & !(1 << 23 | 0x7f << 15) | PRE_INDEX_PAIR | offset;
        return [rt, rt2].contains(&rn).then_some(word);
    }
    // LDR* with a signed offset of 9 bits becomes LDUR*. Doublewords have no sign
    // to extend, and that LDUR* would be a prefetch.
    let is_load = raw & 0x3f20_0400 == 0x3800_0400 && opc != 0 && (size != 3 || opc == 1);
    if !is_load || rt != rn {
        return None;
    }
    let offset = if raw & PRE_INDEX != 0 {
        raw & 0x1ff << 12
    } else {
        0
    };
    Some(raw & !(3 << 10 | 0x1ff << 12) | offset)
}

/// Whether `raw` is a load or store of a general register with acquire or release
/// semantics but without writeback. These have their own rule for misaligned
/// addresses.
pub(super) fn is_ordered_access(raw: u32) -> bool {
    // LDAR, STLR, LDLAR and STLLR, then LDAPR, then LDAPUR* and STLUR*.
    raw & 0x3fa0_0000 == 0x0880_0000
        || raw & 0x3fff_fc00 == 0x38bf_c000
        || raw & 0x3f20_0c00 == 0x1900_0000
}

/// Whether `raw` may only run in the interpreter at `current_el` because it
/// accesses memory with other permissions than an ordinary load or store.
///
/// `LDTR*` and `STTR*` check EL0 permissions when executed at a higher level.
pub(super) fn is_unprivileged_access(raw: u32, current_el: u8) -> bool {
    current_el != 0 && raw & 0x3b20_0c00 == 0x3800_0800
}

/// Whether `LDTR*` and `STTR*` have the permissions of an ordinary access at
/// `current_el`, for which an ordinary load or store is native code.
pub(super) fn is_ordinary_unprivileged_access(current_el: u8) -> bool {
    current_el == 0
}

/// Whether `raw` writes FPCR, whose trap enables end native code on a CPU that
/// implements them.
pub(super) fn traps_floating_point(raw: u32) -> bool {
    raw & 0xffff_ffe0 == 0xd51b_4400
}

/// Whether `raw` is one of the 64-bit unprivileged pairs `LDTP`, `STTP`,
/// `LDTNP` and `STTNP`. They are UNDEFINED without their feature, which the
/// lifter does not check, and the interpreter decides that at every level.
pub(super) fn is_unprivileged_pair(raw: u32) -> bool {
    raw & 0xfe00_0000 == 0xe800_0000
}

/// Whether `raw` is a branch: conditional, unconditional, compare or test, or to
/// a register.
pub(super) fn is_branch(raw: u32) -> bool {
    // B and BL.
    raw & 0x7c00_0000 == 0x1400_0000
        // CB, CBZ, CBNZ, TBZ and TBNZ.
        || raw & 0x7c00_0000 == 0x3400_0000
        || raw & 0x7c00_0000 == 0x7400_0000
        // B.cond and BC.cond.
        || raw & 0xfe00_0000 == 0x5400_0000
        // BR, BLR, RET and their authenticated forms.
        || raw & 0xfe00_0000 == 0xd600_0000
}

/// Whether `raw` is `BR` or `BLR`, which set PSTATE.BTYPE under `FEAT_BTI`.
pub(super) fn sets_branch_type(raw: u32) -> bool {
    raw & 0xffdf_fc1f == 0xd61f_0000
}

/// Whether `raw` is a load or store with SP as its base register, which makes
/// it subject to the SP alignment check. SVE prefetches count too, although they
/// are not checked: refusing native code for them is always safe.
pub(super) fn is_sp_based_access(raw: u32) -> bool {
    // The load and store class has op0 = x1x0. A literal load has no base
    // register; its immediate covers that field. The SVE loads and stores have
    // op0 = 0010, and Z31 instead of SP in some forms.
    let load_or_store = (raw >> 25) & 0b0101 == 0b0100;
    let literal = raw & 0x3b00_0000 == 0x1800_0000;
    // PRFM with an unsigned offset, PRFUM, and PRFM with a register offset.
    let prefetch = raw & 0xffc0_0000 == 0xf980_0000
        || raw & 0xffe0_0c00 == 0xf880_0000
        || raw & 0xffe0_0c00 == 0xf8a0_0800;
    let scalable = (raw >> 25) & 0b1111 == 0b0010 && raw >> 31 != 0;
    (load_or_store && !literal && !prefetch || scalable) && (raw >> 5) & 0x1f == SP
}

/// Whether `raw`, which writes SP, leaves a 16-byte aligned SP aligned.
///
/// `false` is always a safe answer: native code then checks SP before the next
/// access through it.
pub(super) fn keeps_sp_aligned(raw: u32) -> bool {
    let rn = (raw >> 5) & 0x1f;
    // ADD and SUB (immediate), 64-bit, without flags. Bit 22 shifts by 12.
    if raw & 0xbf80_0000 == 0x9100_0000 {
        let immediate = (raw >> 10) & 0xfff;
        let shifted = raw & (1 << 22) != 0;
        return rn == SP && (shifted || immediate % 16 == 0);
    }
    // AND (immediate), 64-bit: aligned if the mask clears bits [3:0].
    if raw & 0xff80_0000 == 0x9200_0000 {
        return bitmask_immediate(raw).is_some_and(|mask| mask & 0xf == 0);
    }
    if rn != SP {
        return false;
    }
    // Load/store pair, post-indexed (01) or pre-indexed (11).
    if raw & 0x3a80_0000 == 0x2880_0000 {
        let opc = raw >> 30;
        let vector = raw & (1 << 26) != 0;
        let scale = match (vector, opc) {
            (false, 0) => 2,
            (false, 2) => 3,
            (true, 0..=2) => 2 + opc,
            // LDPSW, STGP and unallocated forms.
            _ => return false,
        };
        let units = (raw >> 15) & 0x7f;
        return (units << scale) % 16 == 0;
    }
    // Load/store register, post-indexed (01) or pre-indexed (11), imm9.
    if raw & 0x3b20_0400 == 0x3800_0400 {
        return (raw >> 12) & 0xf == 0;
    }
    false
}

/// The 64-bit mask of a logical-immediate instruction, or `None` if reserved.
fn bitmask_immediate(raw: u32) -> Option<u64> {
    let n = (raw >> 22) & 1;
    let immr = (raw >> 16) & 0x3f;
    let imms = (raw >> 10) & 0x3f;
    // The element size is the highest set bit of N:NOT(imms).
    let selector = (n << 6) | (!imms & 0x3f);
    let size = 1u32 << selector.checked_ilog2()?;
    let levels = size.checked_sub(1).filter(|&levels| levels != 0)?;
    let ones = (imms & levels) + 1;
    if ones == size {
        return None;
    }
    let rotation = immr & levels;
    let element = (1u64 << ones) - 1;
    let low_bits = u64::MAX >> (64 - size);
    let rotated = if rotation == 0 {
        element
    } else {
        ((element >> rotation) | (element << (size - rotation))) & low_bits
    };
    // Repeat the element over 64 bits.
    Some(rotated * (u64::MAX / low_bits))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn regions_end_at_exceptions_returns_and_waits() {
        for (raw, name) in [
            (0xd400_0001, "svc #0"),
            (0xd420_0000, "brk #0"),
            (0xd503_207f, "wfi"),
            (0xd69f_03e0, "eret"),
            (0xd69f_0bff, "eretaa"),
            (0xd69f_0fff, "eretab"),
            (0xd6bf_03e0, "drps"),
            (0x0000_0000, "udf #0"),
        ] {
            assert!(leaves_stream(raw), "{name}");
        }
        for (raw, name) in [
            (0xd503_205f, "wfe"),
            (0xd538_4108, "mrs x8, sp_el0"),
            (0xd65f_03c0, "ret"),
            (0xd61f_0000, "br x0"),
            (0xd63f_0000, "blr x0"),
        ] {
            assert!(!leaves_stream(raw), "{name}");
        }
    }

    #[test]
    fn unused_registers_become_ones() {
        for (raw, expected, name) in [
            (0x0801_cb6e, 0x0801_ff6e, "stlxrb w1, w14, [x27]"),
            (0x085b_2368, 0x085f_7f68, "ldxrb w8, [x27]"),
            (0xc89f_5ee5, 0xc89f_7ee5, "stllr x5, [x23]"),
            (0x08df_3608, 0x08df_7e08, "ldlarb w8, [x16]"),
            (0xc861_0440, 0xc87f_0440, "ldxp x0, x1, [x2]"),
            (0xc821_0440, 0xc821_0440, "stxp w1, x0, x1, [x2]"),
            (0x4822_7cc4, 0x4822_7cc4, "casp x2, x3, x4, x5, [x6]"),
            (0xc8a1_7c40, 0xc8a1_7c40, "cas x1, x0, [x2]"),
            (0xf940_0000, 0xf940_0000, "ldr x0, [x0]"),
        ] {
            assert_eq!(without_unused_registers(raw), expected, "{name}");
        }
    }

    #[test]
    fn words_without_unused_parts_replace_others() {
        let features = ArmFeatures::PACA;
        for (raw, word) in [
            (0xdac1_43ff, NOP),         // xpaci xzr
            (0xdac1_47ff, NOP),         // xpacd xzr
            (0xdac1_43fe, 0xdac1_43fe), // xpaci x30
            (0xd500_4c1f, 0xd500_401f), // cfinv with CRm = 12
            (0xd500_4b3f, 0xd500_403f), // xaflag with CRm = 11
            (0xd500_455f, 0xd500_405f), // axflag with CRm = 5
            (0xd500_419f, 0xd500_419f), // msr pan, #1
            // A load that replaces its base has no writeback.
            (0xf840_8421, 0xf840_0021), // ldr x1, [x1], #8
            (0xf85f_8c21, 0xf85f_8021), // ldr x1, [x1, #-8]!
            (0x3840_1421, 0x3840_0021), // ldrb w1, [x1], #1
            (0xb880_4c21, 0xb880_4021), // ldrsw x1, [x1, #4]!
            (0xa8c1_0821, 0xa940_0821), // ldp x1, x2, [x1], #16
            (0xa9c1_0422, 0xa941_0422), // ldp x2, x1, [x1, #16]!
            (0x68c1_0821, 0x6940_0821), // ldpsw x1, x2, [x1], #8
            // These have one or no overlap.
            (0xf840_87ff, 0xf840_87ff), // ldr xzr, [sp], #8
            (0xf840_8422, 0xf840_8422), // ldr x2, [x1], #8
            (0xf800_8421, 0xf800_8421), // str x1, [x1], #8
            (0xf881_8421, 0xf881_8421), // unallocated, prfum with bit 10 clear
            (0xfc40_8421, 0xfc40_8421), // ldr d1, [x1], #8
            (0xacc1_0821, 0xacc1_0821), // ldp q1, q2, [x1], #32
            (0xa8c1_0c22, 0xa8c1_0c22), // ldp x2, x3, [x1], #16
            (0xa881_0821, 0xa881_0821), // stp x1, x2, [x1], #16
            (0xf840_0421, 0xf840_0021), // ldr x1, [x1], #0
            (0xf840_0021, 0xf840_0021), // ldur x1, [x1]
        ] {
            let actual = lifted_word(raw, features);
            assert_eq!(actual, word, "{raw:#010x}: {actual:#010x}");
        }
        assert_eq!(lifted_word(0xdac1_43ff, ArmFeatures::empty()), 0xdac1_43ff);
    }

    #[test]
    fn system_instructions_with_native_forms_are_exact() {
        for (raw, name) in [
            (0xd538_4108, "mrs x8, sp_el0"),
            (0xd51b_4220, "msr daif, x0"),
            (0xd503_42df, "msr daifset, #2"),
            (0xd500_419f, "msr pan, #1"),
            (0xd503_3fdf, "isb"),
            (0xd503_30ff, "sb"),
            (0xd503_323f, "dsb oshnxs"),
            (0xd503_205f, "wfe"),
            (0xd503_233f, "paciasp"),
            (0xd50b_7420, "dc zva, x0"),
        ] {
            assert!(is_interpreted_system(raw), "{name}");
        }
        for (raw, name) in [
            (0xd503_201f, "nop"),
            (0xd503_203f, "yield"),
            (0xd503_3bbf, "dmb ish"),
            (0xd503_3b9f, "dsb ish"),
            (0xd503_3f5f, "clrex"),
            (0xd500_401f, "cfinv"),
            (0xd500_403f, "xaflag"),
            (0xd500_405f, "axflag"),
            (0xd53b_4200, "mrs x0, nzcv"),
            (0xd51b_4201, "msr nzcv, x1"),
            (0xd53b_4402, "mrs x2, fpcr"),
            (0xd51b_4423, "msr fpsr, x3"),
            (0x9100_0400, "add x0, x0, #1"),
        ] {
            assert!(!is_interpreted_system(raw), "{name}");
        }
    }

    #[test]
    fn accesses_are_found_by_their_group() {
        for (raw, name) in [
            (0xf940_0000, "ldr x0, [x0]"),
            (0x5800_0040, "ldr x0, .+8"),
            (0xa9bf_7bfd, "stp x29, x30, [sp, #-16]!"),
            (0x3d80_0020, "str q0, [x1]"),
            (0x4c40_7000, "ld1 {v0.16b}, [x0]"),
            (0x08df_fc20, "ldarb w0, [x1]"),
            (0xf820_0041, "ldadd x0, x1, [x2]"),
            (0xd920_0420, "stg x0, [x1], #0"),
            (0xa5e0_4000, "ld1d {z0.d}, p0/z, [x0, x0, lsl #3]"),
            (0xe5e0_4000, "st1d {z0.d}, p0, [x0, x0, lsl #3]"),
            (0xd50b_7420, "dc zva, x0"),
        ] {
            assert!(is_access(raw), "{name}");
        }
        for (raw, name) in [
            (0x9100_0400, "add x0, x0, #1"),
            (0x04e0_0000, "add z0.d, z0.d, z0.d"),
            (0xd50b_7520, "ic ivau, x0"),
            (0xd503_3bbf, "dmb ish"),
            (0xd61f_0000, "br x0"),
            (0x1e62_2820, "fadd d0, d1, d2"),
            (0x4ea2_1c20, "mov v0.16b, v1.16b"),
        ] {
            assert!(!is_access(raw), "{name}");
        }
    }

    #[test]
    fn conversions_of_sve_that_have_halves_are_exact() {
        for (raw, name) in [
            (0x6588_a020, "fcvt z0.h, p0/m, z1.s"),
            (0x65c8_bfff, "fcvt z31.h, p7/m, z31.d"),
            (0x6589_a020, "fcvt z0.s, p0/m, z1.h"),
            (0x65c9_a020, "fcvt z0.d, p0/m, z1.h"),
            (0x6488_a020, "fcvtnt z0.h, p0/m, z1.s"),
            (0x6489_a020, "fcvtlt z0.s, p0/m, z1.h"),
        ] {
            assert!(converts_scalable_halves(raw), "{name}");
        }
        for (raw, name) in [
            (0x65ca_a020, "fcvt z0.s, p0/m, z1.d"),
            (0x65cb_a020, "fcvt z0.d, p0/m, z1.s"),
            (0x658a_a020, "bfcvt z0.h, p0/m, z1.s"),
            (0x64ca_a020, "fcvtnt z0.s, p0/m, z1.d"),
            (0x64cb_a020, "fcvtlt z0.d, p0/m, z1.s"),
            (0x648a_a020, "bfcvtnt z0.h, p0/m, z1.s"),
            (0x1e23_c020, "fcvt h0, s1"),
        ] {
            assert!(!converts_scalable_halves(raw), "{name}");
        }
    }

    #[test]
    fn hints_are_inert_only_without_their_feature() {
        let none = ArmFeatures::empty();
        for (raw, name) in [
            (0xd503_245f, "bti c"),
            (0xd503_249f, "bti j"),
            (0xd503_24df, "bti jc"),
            (0xd503_229f, "csdb"),
            (0xd503_221f, "esb"),
            (0xd503_20df, "dgh"),
            (0xd503_227f, "gcsb dsync"),
            (0xd503_251f, "chkfeat x16"),
            (0xd503_2fff, "hint #127"),
        ] {
            assert!(is_inert_hint(raw, none), "{name}");
            assert!(is_inert_hint(raw, ArmFeatures::PACA), "{name} with PAuth");
        }
        for (raw, name) in [
            (0xd503_233f, "paciasp"),
            (0xd503_23bf, "autiasp"),
            (0xd503_237f, "pacibsp"),
            (0xd503_20ff, "xpaclri"),
            (0xd503_211f, "pacia1716"),
        ] {
            assert!(is_inert_hint(raw, none), "{name}");
            assert!(!is_inert_hint(raw, ArmFeatures::PACA), "{name} with PAuth");
            assert_eq!(lifted_word(raw, none), NOP, "{name}");
            assert_eq!(lifted_word(raw, ArmFeatures::PACA), raw, "{name}");
        }
        for (raw, name) in [
            (0xd503_203f, "yield"),
            (0xd503_205f, "wfe"),
            (0xd503_207f, "wfi"),
            (0xd503_209f, "sev"),
            (0xd503_20bf, "sevl"),
            (0xd503_3f9f, "dsb sy"),
        ] {
            assert!(!is_inert_hint(raw, none), "{name}");
        }
    }

    #[test]
    fn unprivileged_accesses_are_recognized_above_el0() {
        for (raw, name) in [
            (0xf840_0820, "ldtr x0, [x1]"),
            (0xb840_0820, "ldtr w0, [x1]"),
            (0x3840_0820, "ldtrb w0, [x1]"),
            (0x7880_0820, "ldtrsh x0, [x1]"),
            (0xb880_0820, "ldtrsw x0, [x1]"),
            (0xf800_0820, "sttr x0, [x1]"),
            (0x781f_f820, "sttrh w0, [x1, #-1]"),
        ] {
            assert!(is_unprivileged_access(raw, 1), "{name}");
            assert!(is_unprivileged_access(raw, 2), "{name}");
            assert!(!is_unprivileged_access(raw, 0), "{name}");
        }
        for (raw, name) in [
            (0xf840_0020, "ldur x0, [x1]"),
            (0xf840_0420, "ldr x0, [x1], #0"),
            (0xf840_0c20, "ldr x0, [x1, #0]!"),
            (0xf940_0020, "ldr x0, [x1]"),
            (0xf862_6820, "ldr x0, [x1, x2]"),
        ] {
            assert!(!is_unprivileged_access(raw, 1), "{name}");
        }
        for raw in [0xe940_0440, 0xe900_0440, 0xe840_0440, 0xe8c1_0440] {
            assert!(is_unprivileged_pair(raw), "{raw:#010x}");
        }
        for raw in [0xa940_0440, 0x6940_0440, 0xad40_0440, 0xec40_0440] {
            assert!(!is_unprivileged_pair(raw), "{raw:#010x}");
        }
    }

    #[test]
    fn branches_are_exact() {
        for (raw, name) in [
            (0x1400_0001, "b"),
            (0x9400_0001, "bl"),
            (0x3400_0020, "cbz w0"),
            (0xb500_0020, "cbnz x0"),
            (0x3600_0020, "tbz w0, #0"),
            (0xb700_0020, "tbnz x0, #32"),
            (0x5400_0020, "b.eq"),
            (0x5400_0030, "bc.eq"),
            (0x7400_4020, "cbgt w0, w0"),
            (0xf500_4020, "cblt x0, #1"),
            (0xd61f_0200, "br x16"),
            (0xd65f_03c0, "ret"),
            (0xd65f_0bff, "retaa"),
            (0xd71f_0801, "braa x0, x1"),
            (0xd63f_0060, "blr x3"),
        ] {
            assert!(is_branch(raw), "{name}");
        }
        for (raw, name) in [
            (0x9100_0400, "add"),
            (0xf940_0020, "ldr"),
            (0xd503_201f, "nop"),
            (0xd400_0001, "svc"),
            (0x4e20_8400, "add v0.16b"),
        ] {
            assert!(!is_branch(raw), "{name}");
        }
    }

    #[test]
    fn only_br_and_blr_set_the_branch_type() {
        assert!(sets_branch_type(0xd61f_0200)); // br x16
        assert!(sets_branch_type(0xd63f_0060)); // blr x3
        assert!(!sets_branch_type(0xd65f_03c0)); // ret
        assert!(!sets_branch_type(0x9400_0000)); // bl
    }

    #[test]
    fn sp_based_accesses_are_found_by_their_base_field() {
        for (raw, name) in [
            (0xf940_03e0, "ldr x0, [sp]"),
            (0xf860_6be1, "ldr x1, [sp, x0]"),
            (0xa9bf_7bfd, "stp x29, x30, [sp, #-16]!"),
            (0x3dc0_03e0, "ldr q0, [sp]"),
            (0xc85f_7fe0, "ldxr x0, [sp]"),
            (0x4c40_7be0, "ld1 {v0.4s}, [sp]"),
            (0x8580_43e1, "ldr z1, [sp]"),
            (0xa540_a3e0, "ld1w {z0.s}, p0/z, [sp]"),
            (0xe5e0_e3e0, "st1d {z0.d}, p0, [sp]"),
            (0xf8a0_03e0, "ldadda x0, x0, [sp]"),
            (0xf8a0_07e0, "ldrab x0, [sp]"),
        ] {
            assert!(is_sp_based_access(raw), "{name}");
        }
        for (raw, name) in [
            (0xf940_03a0, "ldr x0, [x29]"),
            (0xf940_001f, "ldr xzr, [x0]"),
            (0x5800_03e0, "ldr x0, .+124"),
            (0x9800_03e0, "ldrsw x0, .+124"),
            (0x9c00_03e0, "ldr q0, .+124"),
            (0xf980_03e0, "prfm pldl1keep, [sp]"),
            (0xf880_03e0, "prfum pldl1keep, [sp]"),
            (0xf8a0_6be0, "prfm pldl1keep, [sp, x0]"),
            (0xd100_43ff, "sub sp, sp, #16"),
            (0xa540_a000, "ld1w {z0.s}, p0/z, [x0]"),
            (0x04a0_03e0, "add z0.s, z31.s, z0.s"),
        ] {
            assert!(!is_sp_based_access(raw), "{name}");
        }
    }

    #[test]
    fn alignment_preserving_sp_writes_are_exact() {
        for (raw, name) in [
            (0xd100_43ff, "sub sp, sp, #16"),
            (0x9104_03ff, "add sp, sp, #256"),
            (0xd140_07ff, "sub sp, sp, #1, lsl #12"),
            (0xa9bf_7bfd, "stp x29, x30, [sp, #-16]!"),
            (0xa8c2_7bfd, "ldp x29, x30, [sp], #32"),
            (0x6dbf_23e9, "stp d9, d8, [sp, #-16]!"),
            (0xadbf_07e0, "stp q0, q1, [sp, #-32]!"),
            (0xf81f_0fe0, "str x0, [sp, #-16]!"),
            (0xf841_07e0, "ldr x0, [sp], #16"),
            (0x927c_ec1f, "and sp, x0, #0xfffffffffffffff0"),
        ] {
            assert!(keeps_sp_aligned(raw), "{name}");
        }
        for (raw, name) in [
            (0x9100_001f, "mov sp, x0"),
            (0x9100_03bf, "mov sp, x29"),
            (0xd100_23ff, "sub sp, sp, #8"),
            (0x1100_43ff, "add wsp, wsp, #16"),
            (0xcb20_63ff, "sub sp, sp, x0"),
            (0xf81f_8fe0, "str x0, [sp, #-8]!"),
            (0xf840_87e0, "ldr x0, [sp], #8"),
            (0x28c1_07e0, "ldp w0, w1, [sp], #8"),
            (0xb200_001f, "orr sp, x0, #0x100000001"),
            (0x927d_f01f, "and sp, x0, #0xfffffffffffffff8"),
            (0x4cdf_7be0, "ld1 {v0.4s}, [sp], #16"),
        ] {
            assert!(!keeps_sp_aligned(raw), "{name}");
        }
    }

    #[test]
    fn bitmask_immediates_match_their_encodings() {
        for (raw, mask) in [
            (0x927c_ec1f, 0xffff_ffff_ffff_fff0), // N=1 immr=60 imms=59
            (0x9240_0c00, 0xf),                   // N=1 immr=0 imms=3
            (0x9200_c000, 0x0101_0101_0101_0101), // N=0 imms=110000
            (0x9200_f000, 0x5555_5555_5555_5555), // N=0 imms=111100
        ] {
            assert_eq!(bitmask_immediate(raw), Some(mask), "{raw:#010x}");
        }
        assert_eq!(bitmask_immediate(0x9240_fc00), None); // all 64 bits set
    }
}
