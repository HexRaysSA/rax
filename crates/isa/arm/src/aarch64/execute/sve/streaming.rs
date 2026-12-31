//! SVE instructions that are illegal in streaming mode.
//!
//! These are the instructions whose pseudocode calls `CheckNonStreamingSVEEnabled`
//! instead of `CheckSVEEnabled` (`docs/specifications/arm/a64-sve-2025-12/`).
//! `ArmFeatures` has none of `FEAT_SME_FA64`, `FEAT_SSVE_AES`,
//! `FEAT_SSVE_BitPerm`, `FEAT_SSVE_FEXPA`, `FEAT_SME2p1` and `FEAT_SME2p2`, which
//! make some of them legal.

use rax_model_arm::common::features::ArmFeatures;

/// Mask and value of the words of each group. An SVE word outside of all groups
/// is legal, or no CPU has it.
const ILLEGAL: &[(u32, u32)] = &[
    // Gather loads of words, with their prefetches. LDR, PRF and LD1R share the
    // class.
    (0xff00_8000, 0x8400_0000),
    (0xff80_8000, 0x8500_0000),
    (0xfe60_8000, 0x8420_8000),
    (0xfe60_c000, 0x8400_8000),
    (0xfe60_e000, 0x8400_e000),
    // Gather loads of doublewords and quadwords, with their prefetches
    (0xfe00_0000, 0xc400_0000),
    // LD1RO
    (0xfe60_c000, 0xa420_0000),
    // LDFF1 and LDNF1
    (0xfe00_e000, 0xa400_6000),
    (0xfe10_e000, 0xa410_a000),
    // LD1W and LD1D of quadwords
    (0xfff0_e000, 0xa510_2000),
    (0xffe0_e000, 0xa500_8000),
    (0xfff0_e000, 0xa590_2000),
    (0xffe0_e000, 0xa580_8000),
    // Scatter stores
    (0xfe00_e000, 0xe400_2000),
    (0xfe00_c000, 0xe400_8000),
    (0xfe00_e000, 0xe400_c000),
    // ST1W and ST1D of quadwords
    (0xfff0_e000, 0xe500_e000),
    (0xffe0_e000, 0xe500_4000),
    (0xfff0_e000, 0xe5c0_e000),
    (0xffe0_e000, 0xe5c0_4000),
    // ADR, FTSSEL and FEXPA
    (0xff20_f000, 0x0420_a000),
    (0xff20_fc00, 0x0420_b000),
    (0xff3f_fc00, 0x0420_b800),
    // COMPACT
    (0xff3f_e000, 0x0521_8000),
    // ZIP, UZP and TRN of quadwords
    (0xffe0_e000, 0x05a0_0000),
    // RDFFR, SETFFR and WRFFR
    (0xffff_fff0, 0x2519_f000),
    (0xffbf_fe10, 0x2518_f000),
    (0xffff_ffff, 0x252c_9000),
    (0xffff_fe1f, 0x2528_9000),
    // MATCH, NMATCH, HISTCNT, HISTSEG, AES, SM4 and RAX1
    (0xff20_8000, 0x4520_8000),
    // BEXT, BDEP and BGRP
    (0xff20_f000, 0x4500_b000),
    // SMMLA, UMMLA and USMMLA
    (0xff20_fc00, 0x4500_9800),
    // PMULLB and PMULLT of doublewords
    (0xffe0_f800, 0x4500_6800),
    // FMMLA and BFMMLA
    (0xff20_f800, 0x6420_e000),
    // FADDA
    (0xff3f_e000, 0x6518_2000),
    // FTSMUL and FTMAD
    (0xff20_fc00, 0x6500_0c00),
    (0xff38_fc00, 0x6510_8000),
];

/// The instructions of `FEAT_SVE_B16B16`, which `FEAT_SME2` makes legal.
const ILLEGAL_WITHOUT_SME2: &[(u32, u32)] = &[
    // BFMLA, BFMLS and BFMUL by element, and BFCLAMP
    (0xffa0_f800, 0x6420_0800),
    (0xffa0_fc00, 0x6420_2800),
    (0xffe0_fc00, 0x6420_2400),
    // BFADD, BFSUB and BFMUL
    (0xffe0_f000, 0x6500_0000),
    // BFADD to BFMIN with a predicate
    (0xfff8_e000, 0x6500_8000),
    // BFMLA and BFMLS with a predicate
    (0xffe0_c000, 0x6520_0000),
];

/// Whether `word`, an SVE instruction that a CPU with `features` has, is illegal
/// while PSTATE.SM is set.
pub(in crate::aarch64) fn is_illegal_in_streaming_mode(word: u32, features: ArmFeatures) -> bool {
    let is_in = |groups: &[(u32, u32)]| groups.iter().any(|&(mask, value)| word & mask == value);
    is_in(ILLEGAL) || !features.contains(ArmFeatures::SME2) && is_in(ILLEGAL_WITHOUT_SME2)
}

/// Instructions that are illegal in streaming mode, in the encoding of LLVM 23.
#[cfg(test)]
pub(in crate::aarch64) const ILLEGAL_EXAMPLES: [(u32, &str); 36] = [
    (0x8503_4422, "ld1w {z2.s}, p1/z, [x1, z3.s, uxtw]"),
    (0x8521_c462, "ld1w {z2.s}, p1/z, [z3.s, #4]"),
    (0xc5c3_c422, "ld1d {z2.d}, p1/z, [x1, z3.d]"),
    (0x8423_0420, "prfb pldl1keep, p1, [x1, z3.s, uxtw]"),
    (0xa402_6422, "ldff1b {z2.b}, p1/z, [x1, x2]"),
    (0xa410_a422, "ldnf1b {z2.b}, p1/z, [x1]"),
    (0x8402_a462, "ldnt1b {z2.s}, p1/z, [z3.s, x2]"),
    (0xa510_2422, "ld1w {z2.q}, p1/z, [x1]"),
    (0xa582_8422, "ld1d {z2.q}, p1/z, [x1, x2, lsl #3]"),
    (0xe543_8422, "st1w {z2.s}, p1, [x1, z3.s, uxtw]"),
    (0xe5c0_a462, "st1d {z2.d}, p1, [z3.d]"),
    (0xe542_2462, "stnt1w {z2.s}, p1, [z3.s, x2]"),
    (0xe500_e422, "st1w {z2.q}, p1, [x1]"),
    (0x04a4_a862, "adr z2.s, [z3.s, z4.s, lsl #2]"),
    (0x04a4_b062, "ftssel z2.s, z3.s, z4.s"),
    (0x04a0_b862, "fexpa z2.s, z3.s"),
    (0x05a1_8462, "compact z2.s, p1, z3.s"),
    (0x2519_f002, "rdffr p2.b"),
    (0x2558_f022, "rdffrs p2.b, p1/z"),
    (0x252c_9000, "setffr"),
    (0x2528_9040, "wrffr p2.b"),
    (0x4524_8462, "match p2.b, p1/z, z3.b, z4.b"),
    (0x45a4_c462, "histcnt z2.s, p1/z, z3.s, z4.s"),
    (0x4524_a062, "histseg z2.b, z3.b, z4.b"),
    (0x4522_e082, "aese z2.b, z2.b, z4.b"),
    (0x4524_f062, "sm4ekey z2.s, z3.s, z4.s"),
    (0x4524_f462, "rax1 z2.d, z3.d, z4.d"),
    (0x4584_b462, "bdep z2.s, z3.s, z4.s"),
    (0x4504_9862, "smmla z2.s, z3.b, z4.b"),
    (0x4504_6862, "pmullb z2.q, z3.d, z4.d"),
    (0x64a4_e462, "fmmla z2.s, z3.s, z4.s"),
    (0x6464_e462, "bfmmla z2.s, z3.h, z4.h"),
    (0x6598_2462, "fadda s2, p1, s2, z3.s"),
    (0x6584_0c62, "ftsmul z2.s, z3.s, z4.s"),
    (0x6593_8082, "ftmad z2.s, z2.s, z4.s, #3"),
    (0x6504_0062, "bfadd z2.h, z3.h, z4.h"),
];

/// Instructions that are legal in streaming mode and similar to illegal ones.
#[cfg(test)]
pub(in crate::aarch64) const LEGAL_EXAMPLES: [(u32, &str); 18] = [
    (0xa540_a422, "ld1w {z2.s}, p1/z, [x1]"),
    (0x8540_c422, "ld1rw {z2.s}, p1/z, [x1]"),
    (0x8580_4022, "ldr z2, [x1]"),
    (0x8402_c420, "prfb pldl1keep, p1, [x1, x2]"),
    (0xa400_e422, "ldnt1b {z2.b}, p1/z, [x1]"),
    (0xe540_e422, "st1w {z2.s}, p1, [x1]"),
    (0xe410_e422, "stnt1b {z2.b}, p1, [x1]"),
    (0x04a4_0062, "add z2.s, z3.s, z4.s"),
    (0x05ac_8462, "splice z2.s, p1, z2.s, z3.s"),
    (0x05a4_6062, "zip1 z2.s, z3.s, z4.s"),
    (0x2518_e3e2, "ptrue p2.b"),
    (0x4544_6862, "pmullb z2.h, z3.b, z4.b"),
    (0x6580_2462, "faddv s2, p1, z3.s"),
    (0x65a4_0462, "fmla z2.s, p1/m, z3.s, z4.s"),
    (0x6464_8062, "bfdot z2.s, z3.h, z4.h"),
    (0x4484_0062, "sdot z2.s, z3.b, z4.b"),
    (0x64a4_8062, "fmlalb z2.s, z3.h, z4.h"),
    (0x6584_0062, "fadd z2.s, z3.s, z4.s"),
];

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_groups_have_the_illegal_instructions_only() {
        let features = ArmFeatures::armv9_2_base();
        for (word, name) in ILLEGAL_EXAMPLES {
            assert!(is_illegal_in_streaming_mode(word, features), "{name}");
        }
        for (word, name) in LEGAL_EXAMPLES {
            assert!(!is_illegal_in_streaming_mode(word, features), "{name}");
        }
    }

    #[test]
    fn sme2_makes_arithmetic_with_bf16_legal() {
        let features = ArmFeatures::armv9_2_base();
        for (word, name) in [
            (0x6504_0062, "bfadd z2.h, z3.h, z4.h"),
            (0x6424_2462, "bfclamp z2.h, z3.h, z4.h"),
            (0x642c_0862, "bfmla z2.h, z3.h, z4.h[1]"),
            (0x6424_2862, "bfmul z2.h, z3.h, z4.h[0]"),
            (0x6506_8482, "bfmax z2.h, p1/m, z2.h, z4.h"),
            (0x6524_2462, "bfmls z2.h, p1/m, z3.h, z4.h"),
        ] {
            assert!(is_illegal_in_streaming_mode(word, features), "{name}");
            let features = features | ArmFeatures::SME2;
            assert!(!is_illegal_in_streaming_mode(word, features), "{name}");
        }
    }
}
