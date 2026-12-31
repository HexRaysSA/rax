//! Which A64 instructions depend on the controls of FEAT_AFP: FPCR.FIZ, FPCR.AH
//! and FPCR.NEP.

/// Whether FIZ, AH or NEP may change a result or an exception of the A64
/// instruction `word`. `word` is allocated, and moves as well as operations with
/// integers do not depend on them.
pub fn uses_alternate_controls(word: u32) -> bool {
    match word >> 25 & 15 {
        // The outer products of SME, and the instructions of SME2 with several
        // vectors. Its others move bits or compute with integers.
        0b0000 => matches!(word >> 24, 0x80 | 0x81 | 0xc1),
        0b0010 => scalable(word),
        0b0111 | 0b1111 if word >> 31 & 1 != 0 && word >> 28 & 1 == 0 => false, // cryptography
        0b1111 if word & 0x5e00_0000 == 0x1e00_0000 => scalar(word),
        0b0111 | 0b1111 if word >> 24 & 1 == 0 => registers(word),
        0b0111 | 0b1111 => element_or_immediate(word),
        _ => false,
    }
}

/// SVE and SVE2.
fn scalable(word: u32) -> bool {
    match word >> 24 {
        0x64 | 0x65 => true,
        // FABS and FNEG, then FTSSEL.
        0x04 => word & 0xff2e_e000 == 0x040c_a000 || word & 0xff20_fc00 == 0x0420_b000,
        _ => false,
    }
}

/// Scalar floating-point instructions with their own type field.
fn scalar(word: u32) -> bool {
    let copies = word & 0xff3f_fc00 == 0x1e20_4000 // FMOV of a register
        || word & 0xff20_1c00 == 0x1e20_1000 // FMOV of an immediate
        || word & 0x7f26_fc00 == 0x1e26_0000 && word >> 19 & 3 < 2 // FMOV, general
        || word & 0xff20_0c00 == 0x1e20_0c00; // FCSEL
    !copies
}

/// Advanced SIMD data processing of registers, and its scalar forms.
fn registers(word: u32) -> bool {
    let opcode = word >> 12 & 31;
    match (word >> 21 & 1 != 0, word >> 10 & 3) {
        // Three registers of the same type.
        (true, 0b01 | 0b11) => word >> 14 & 3 == 3,
        (false, 0b01 | 0b11) => {
            let half = word >> 22 & 1 != 0 && word >> 14 & 3 == 0;
            // FCMLA, FCADD, BFDOT, BFMMLA and BFMLAL.
            half || word >> 14 & 3 == 3
        }
        (true, 0b10) => match word >> 17 & 15 {
            // Two registers.
            0b0000 => match opcode {
                0b01100..=0b01111 | 0b10110 | 0b10111 => true,
                // URECPE and URSQRTE.
                0b11100 => word >> 23 & 1 == 0,
                0b11000.. => true,
                _ => false,
            },
            0b1100 => true, // two registers of halves
            // Reductions and scalar pairs.
            0b1000 => word >> 15 & 3 == 0b01 && opcode & 0b111 != 0b010,
            _ => false,
        },
        _ => false,
    }
}

/// Advanced SIMD instructions by element, and those with an immediate.
fn element_or_immediate(word: u32) -> bool {
    let opcode = word >> 12 & 15;
    if word >> 10 & 1 != 0 {
        let is_shift = word >> 19 & 15 != 0;
        return is_shift && matches!(word >> 11 & 31, 0b11100 | 0b11111);
    }
    let unsigned = word >> 29 & 1 != 0;
    match (unsigned, opcode) {
        (_, 0b0001 | 0b0101 | 0b1001) => true,
        // FMLAL and FMLSL, then BFDOT and BFMLAL.
        (false, 0b0000 | 0b0100) => true,
        (false, 0b1111) => word >> 22 & 1 != 0,
        // FMLAL2 and FMLSL2, then FCMLA.
        (true, 0b1000 | 0b1100) => true,
        (true, 0b0011 | 0b0111) => true,
        _ => false,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn floating_point_arithmetic_depends_on_the_controls() {
        for (word, name) in [
            (0x1e62_2820, "fadd d0, d1, d2"),
            (0x1e20_c020, "fabs s0, s1"),
            (0x1e62_c020, "fcvt h0, d1"),
            (0x1e22_2020, "fcmp s1, s2"),
            (0x1e62_0420, "fccmp d1, d2, #0, eq"),
            (0x1e38_0020, "fcvtzs w0, s1"),
            (0x9e63_0020, "ucvtf d0, x1"),
            (0x1f42_0c20, "fmadd d0, d1, d2, d3"),
            (0x4e22_d420, "fadd v0.4s, v1.4s, v2.4s"),
            (0x4e22_ec20, "fmlal v0.4s, v1.4h, v2.4h"),
            (0x4e42_1420, "fadd v0.8h, v1.8h, v2.8h"),
            (0x6e42_e420, "fcadd v0.8h, v1.8h, v2.8h, #90"),
            (0x6e42_ec20, "bfmmla v0.4s, v1.8h, v2.8h"),
            (0x2e42_fc20, "bfdot v0.2s, v1.4h, v2.4h"),
            (0x4ea0_f820, "fabs v0.4s, v1.4s"),
            (0x4ea1_d820, "frecpe v0.4s, v1.4s"),
            (0x4ef9_d820, "frecpe v0.8h, v1.8h"),
            (0x4ea0_d820, "fcmeq v0.4s, v1.4s, #0.0"),
            (0x0e61_7820, "fcvtl v0.2d, v1.2s"),
            (0x6e30_f820, "fmaxv s0, v1.4s"),
            (0x7e70_d820, "faddp d0, v1.2d"),
            (0x4f82_9020, "fmul v0.4s, v1.4s, v2.s[0]"),
            (0x0f82_0020, "fmlal v0.2s, v1.2h, v2.h[0]"),
            (0x6f42_1020, "fcmla v0.8h, v1.8h, v2.h[0], #0"),
            (0x0f42_f020, "bfdot v0.2s, v1.4h, v2.2h[0]"),
            (0x4f21_e420, "scvtf v0.4s, v1.4s, #31"),
            (0x5f21_fc20, "fcvtzs s0, s1, #31"),
            (0x6582_0020, "fadd z0.s, z1.s, z2.s"),
            (0x049c_a020, "fabs z0.s, p0/m, z1.s"),
            (0x04dd_a020, "fneg z0.d, p0/m, z1.d"),
            (0x045d_a020, "fneg z0.h, p0/m, z1.h"),
            (0x6402_0020, "fcmla of z0, z1 and z2"),
            (0x8082_0020, "fmopa za0.s, p0/m, p0/m, z1.s, z2.s"),
            (0x80c2_0020, "fmopa za0.d, p0/m, p0/m, z1.d, z2.d"),
            (0x8182_0020, "bfmopa za0.s, p0/m, p0/m, z1.h, z2.h"),
            (0x81a2_0020, "fmopa za0.s, p0/m, p0/m, z1.h, z2.h"),
        ] {
            assert!(uses_alternate_controls(word), "{name}");
        }
    }

    #[test]
    fn moves_and_integers_do_not_depend_on_the_controls() {
        for (word, name) in [
            (0x1e60_4020, "fmov d0, d1"),
            (0x1e6e_1000, "fmov d0, #1.0"),
            (0x9e66_0020, "fmov x0, d1"),
            (0x9eaf_0020, "fmov v0.d[1], x1"),
            (0x1e62_0c20, "fcsel d0, d1, d2, eq"),
            (0x4ea2_8420, "add v0.4s, v1.4s, v2.4s"),
            (0x4e22_1c20, "and v0.16b, v1.16b, v2.16b"),
            (0x4e08_0420, "dup v0.2d, v1.d[0]"),
            (0x6e02_1020, "ext v0.16b, v1.16b, v2.16b, #2"),
            (0x6e82_8420, "sqrdmlah v0.4s, v1.4s, v2.4s"),
            (0x4e82_9420, "sdot v0.4s, v1.16b, v2.16b"),
            (0x4e82_a420, "smmla v0.4s, v1.16b, v2.16b"),
            (0x4ee0_b820, "abs v0.2d, v1.2d"),
            (0x4ea1_c820, "urecpe v0.4s, v1.4s"),
            (0x0e21_2820, "xtn v0.8b, v1.8h"),
            (0x4eb1_b820, "addv s0, v1.4s"),
            (0x4eb1_a820, "sminv s0, v1.4s"),
            (0x4e30_a820, "smaxv b0, v1.16b"),
            (0x4f03_f600, "fmov v0.4s, #1.0"),
            (0x4f21_5420, "shl v0.4s, v1.4s, #1"),
            (0x4f82_8020, "mul v0.4s, v1.4s, v2.s[0]"),
            (0x6f82_0020, "mla v0.4s, v1.4s, v2.s[0]"),
            (0x4f82_e020, "sdot v0.4s, v1.16b, v2.4b[0]"),
            (0x4f82_f020, "usdot v0.4s, v1.16b, v2.4b[0]"),
            (0x4e28_4820, "aese v0.16b, v1.16b"),
            (0xce02_0c20, "eor3 v0.16b, v1.16b, v2.16b, v3.16b"),
            (0x04a2_0020, "add z0.s, z1.s, z2.s"),
            (0x0496_a020, "abs z0.s, p0/m, z1.s"),
            (0x2538_c000, "dup z0.b, #0"),
            (0xa082_0020, "smopa za0.s, p0/m, p0/m, z1.b, z2.b"),
            (0xa1a2_0030, "umops za0.s, p0/m, p0/m, z1.b, z2.b"),
            (0xc008_00ff, "zero { za }"),
            (0xc090_0020, "addha za0.s, p0/m, p0/m, z1.s"),
            (0xe000_0020, "ld1b { za0h.b[w12, 0] }, p0/z, [x1, x0]"),
            (0x8b02_0020, "add x0, x1, x2"),
            (0x3dc0_0020, "ldr q0, [x1]"),
        ] {
            assert!(!uses_alternate_controls(word), "{name}");
        }
    }
}
