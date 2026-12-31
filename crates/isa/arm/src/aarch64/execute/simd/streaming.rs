//! Advanced SIMD and floating-point instructions that are illegal in streaming mode.
//!
//! These are the instructions whose pseudocode calls
//! `AArch64_CheckFPAdvSIMDEnabled` instead of `AArch64_CheckFPEnabled`, as
//! `docs/specifications/arm/a64-neon/README.md` lists them. `ArmFeatures` has
//! neither `FEAT_SME_FA64` nor `FEAT_FPRCVT`, which make some of them legal.

/// Mask and value of the words of each group.
const ILLEGAL: &[(u32, u32)] = &[
    // Vectors
    (0x9e00_0000, 0x0e00_0000),
    // Scalars in the encoding of vectors
    (0xde00_0000, 0x5e00_0000),
    // Loads and stores of structures
    (0xbe00_0000, 0x0c00_0000),
    // LDAPUR and STLUR
    (0x3f20_0c00, 0x1d00_0800),
    // The extensions for cryptography
    (0xff00_0000, 0xce00_0000),
    // FJCVTZS
    (0xffff_fc00, 0x1e7e_0000),
];

/// The legal instructions in the groups of vectors and scalars.
const LEGAL: &[(u32, u32)] = &[
    // SMOV of element 0 from bytes, halfwords and words
    (0xbfff_fc00, 0x0e01_2c00),
    (0xbfff_fc00, 0x0e02_2c00),
    (0xffff_fc00, 0x4e04_2c00),
    // UMOV of element 0 from bytes, halfwords, words and doublewords
    (0xffff_fc00, 0x0e01_3c00),
    (0xffff_fc00, 0x0e02_3c00),
    (0xffff_fc00, 0x0e04_3c00),
    (0xffff_fc00, 0x4e08_3c00),
    // FMULX, FRECPS and FRSQRTS of scalars, and of halves
    (0xff20_dc00, 0x5e20_dc00),
    (0xff60_dc00, 0x5e40_1c00),
    // FRECPE, FRSQRTE and FRECPX of scalars, and of halves
    (0xdfbf_dc00, 0x5ea1_d800),
    (0xdfff_dc00, 0x5ef9_d800),
];

/// Whether `word`, an Advanced SIMD or floating-point instruction that a CPU has, is
/// illegal while PSTATE.SM is set.
pub(in crate::aarch64) fn is_illegal_in_streaming_mode(word: u32) -> bool {
    let is_in = |groups: &[(u32, u32)]| groups.iter().any(|&(mask, value)| word & mask == value);
    is_in(ILLEGAL) && !is_in(LEGAL)
}

/// Instructions that are illegal in streaming mode, in the encoding of LLVM 23.
#[cfg(test)]
pub(in crate::aarch64) const ILLEGAL_EXAMPLES: [(u32, &str); 29] = [
    (0x4ea4_8462, "add v2.4s, v3.4s, v4.4s"),
    (0x4e24_cc62, "fmla v2.4s, v3.4s, v4.4s"),
    (0x4c40_7822, "ld1 {v2.4s}, [x1]"),
    (0x0d00_9022, "st1 {v2.s}[1], [x1]"),
    (0x4d40_c822, "ld1r {v2.4s}, [x1]"),
    (0x1dc0_0822, "ldapur q2, [x1]"),
    (0xdd00_8822, "stlur d2, [x1, #8]"),
    (0x4e28_4862, "aese v2.16b, v3.16b"),
    (0xce44_1462, "sm3ss1 v2.4s, v3.4s, v4.4s, v5.4s"),
    (0xce64_8c62, "rax1 v2.2d, v3.2d, v4.2d"),
    (0x1e7e_0062, "fjcvtzs w2, d3"),
    (0x5e21_d862, "scvtf s2, s3"),
    (0x5ee1_b862, "fcvtzs d2, d3"),
    (0x5ea4_0c62, "sqadd s2, s3, s4"),
    (0x5e24_e462, "fcmeq s2, s3, s4"),
    (0x7e30_d862, "faddp s2, v3.2s"),
    (0x5e0c_0462, "mov s2, v3.s[1]"),
    (0x0e03_3c62, "umov w2, v3.b[1]"),
    (0x4e0c_2c62, "smov x2, v3.s[1]"),
    (0x4e18_1c62, "mov v2.d[1], x3"),
    (0x4e04_0c62, "dup v2.4s, w3"),
    (0x4f00_0422, "movi v2.4s, #1"),
    (0x7e61_6862, "fcvtxn s2, d3"),
    (0x0ee4_e062, "pmull v2.1q, v3.1d, v4.1d"),
    (0x5f84_1062, "fmla s2, s3, v4.s[0]"),
    (0x4e04_0062, "tbl v2.16b, {v3.16b}, v4.16b"),
    (0x6e44_fc62, "bfdot v2.4s, v3.8h, v4.8h"),
    (0x4ea1_d862, "frecpe v2.4s, v3.4s"),
    (0x4e24_fc62, "frecps v2.4s, v3.4s, v4.4s"),
];

/// Instructions that are legal in streaming mode and similar to illegal ones.
#[cfg(test)]
pub(in crate::aarch64) const LEGAL_EXAMPLES: [(u32, &str); 37] = [
    (0x0e01_3c62, "umov w2, v3.b[0]"),
    (0x0e02_3c62, "umov w2, v3.h[0]"),
    (0x0e04_3c62, "mov w2, v3.s[0]"),
    (0x4e08_3c62, "mov x2, v3.d[0]"),
    (0x0e01_2c62, "smov w2, v3.b[0]"),
    (0x4e02_2c62, "smov x2, v3.h[0]"),
    (0x4e04_2c62, "smov x2, v3.s[0]"),
    (0x5e24_dc62, "fmulx s2, s3, s4"),
    (0x5e44_1c62, "fmulx h2, h3, h4"),
    (0x5e64_fc62, "frecps d2, d3, d4"),
    (0x5e44_3c62, "frecps h2, h3, h4"),
    (0x5ea4_fc62, "frsqrts s2, s3, s4"),
    (0x5ec4_3c62, "frsqrts h2, h3, h4"),
    (0x5ea1_d862, "frecpe s2, s3"),
    (0x5ef9_d862, "frecpe h2, h3"),
    (0x7ee1_d862, "frsqrte d2, d3"),
    (0x7ef9_d862, "frsqrte h2, h3"),
    (0x5ea1_f862, "frecpx s2, s3"),
    (0x5ef9_f862, "frecpx h2, h3"),
    (0x1e63_4062, "bfcvt h2, s3"),
    (0x1e2e_1002, "fmov s2, #1.00000000"),
    (0x1e24_4062, "frintn s2, s3"),
    (0x1e24_2862, "fadd s2, s3, s4"),
    (0x1f44_1462, "fmadd d2, d3, d4, d5"),
    (0x1e38_0062, "fcvtzs w2, s3"),
    (0x9e62_0062, "scvtf d2, x3"),
    (0x9eae_0062, "fmov x2, v3.d[1]"),
    (0x9eaf_0062, "fmov v2.d[1], x3"),
    (0x1e62_4062, "fcvt s2, d3"),
    (0x1e24_0c62, "fcsel s2, s3, s4, eq"),
    (0x1e63_2040, "fcmp d2, d3"),
    (0x3dc0_0022, "ldr q2, [x1]"),
    (0xfd00_0422, "str d2, [x1, #8]"),
    (0xad40_0c22, "ldp q2, q3, [x1]"),
    (0xbc40_0022, "ldur s2, [x1]"),
    (0x3ce2_7822, "ldr q2, [x1, x2, lsl #4]"),
    (0x9100_0422, "add x2, x1, #1"),
];

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_groups_have_the_illegal_instructions_only() {
        for (word, name) in ILLEGAL_EXAMPLES {
            assert!(is_illegal_in_streaming_mode(word), "{name}");
        }
        for (word, name) in LEGAL_EXAMPLES {
            assert!(!is_illegal_in_streaming_mode(word), "{name}");
        }
    }
}
