//! The elements above a scalar floating-point result.
//!
//! They are zero, unless FPCR.NEP of FEAT_AFP is set. Then most instructions copy
//! them from one of their registers, see the description of FPCR.NEP in Arm
//! DDI 0487.

/// Where the elements above a scalar result come from while FPCR.NEP is set.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct UpperElements {
    /// The number of the vector register.
    pub register: u8,
    /// The size of the result in bits.
    pub bits: u8,
}

/// `ptype` of scalar instructions.
fn scalar_type(code: u32) -> Option<u8> {
    match code & 3 {
        0 => Some(32),
        1 => Some(64),
        3 => Some(16),
        _ => None,
    }
}

/// The elements above the result of the A64 instruction `word`, or `None` if NEP
/// does not apply to it. `word` is allocated.
pub fn upper_elements(word: u32) -> Option<UpperElements> {
    let register = |shift: u32| (word >> shift & 31) as u8;
    let [destination, first, second, addend] = [0, 5, 16, 10].map(register);
    let from = |register, bits| Some(UpperElements { register, bits });

    // FMADD, FMSUB, FNMADD and FNMSUB.
    if word >> 24 == 0x1f {
        return from(addend, scalar_type(word >> 22)?);
    }
    // Conversions from general-purpose registers: SCVTF and UCVTF.
    let from_integer = word & 0x7f3e_fc00 == 0x1e22_0000;
    let from_fixed_point = word & 0x7f3e_0000 == 0x1e02_0000;
    if from_integer || from_fixed_point {
        return from(destination, scalar_type(word >> 22)?);
    }
    // Two sources.
    if word & 0xff20_0c00 == 0x1e20_0800 {
        return from(first, scalar_type(word >> 22)?);
    }
    // One source. FCVT and BFCVT have the type of the result in the opcode.
    if word & 0xff20_7c00 == 0x1e20_4000 {
        return match word >> 15 & 0x3f {
            0b00_0000 => None, // FMOV
            0b00_0110 => from(destination, 16),
            opcode @ (0b00_0100 | 0b00_0101 | 0b00_0111) => from(destination, scalar_type(opcode)?),
            _ => from(destination, scalar_type(word >> 22)?),
        };
    }

    // The other scalar instructions of Advanced SIMD.
    if word & 0xde00_0000 != 0x5e00_0000 {
        return None;
    }
    let word_or_doubleword = if word >> 22 & 1 != 0 { 64 } else { 32 };
    let three_same = |opcode: u32, bits| match opcode {
        0b010 | 0b011 | 0b111 => from(first, bits), // FABD, FMULX, FRECPS, FRSQRTS
        0b100 | 0b101 => from(second, bits),        // comparisons
        _ => None,
    };
    if word & 0xdf20_c400 == 0x5e20_c400 {
        return three_same(word >> 11 & 7, word_or_doubleword);
    }
    if word & 0xdf60_c400 == 0x5e40_0400 {
        return three_same(word >> 11 & 7, 16);
    }
    let two_registers = match word & 0xdf7e_0c00 {
        0x5e78_0800 => Some(16),
        _ if word & 0xdf3e_0c00 == 0x5e20_0800 => Some(word_or_doubleword),
        _ => None,
    };
    if let Some(bits) = two_registers {
        return match word >> 12 & 31 {
            0b10110 => from(destination, 32),             // FCVTXN
            0b11010..=0b11111 => from(destination, bits), // conversions, estimates
            _ => None,
        };
    }
    // Conversions of fixed-point numbers: SCVTF, UCVTF, FCVTZS and FCVTZU.
    if word & 0xdf80_e400 == 0x5f00_e400 {
        let bits = match word >> 19 & 15 {
            0b1000.. => 64,
            0b0100.. => 32,
            _ => 16,
        };
        return from(destination, bits);
    }
    // By element.
    if word & 0xdf00_0400 == 0x5f00_0000 {
        let bits = match word >> 22 & 3 {
            0 => 16,
            2 => 32,
            _ => 64,
        };
        return match (word >> 29 & 1, word >> 12 & 15) {
            (0, 0b0001 | 0b0101) => from(destination, bits), // FMLA and FMLS
            (_, 0b1001) => from(first, bits),                // FMUL and FMULX
            _ => None,
        };
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn each_class_names_its_register_and_size() {
        // Registers 1, 2, 3 and 4 are the destination, Vn, Vm and Va.
        for (word, expected, name) in [
            (0x1f43_1041, Some((4, 64)), "fmadd d1, d2, d3, d4"),
            (0x1ee3_2841, Some((2, 16)), "fadd h1, h2, h3"),
            (0x1e63_8841, Some((2, 64)), "fnmul d1, d2, d3"),
            (0x1e63_4841, Some((2, 64)), "fmax d1, d2, d3"),
            (0x1e20_c041, Some((1, 32)), "fabs s1, s2"),
            (0x1e63_c041, Some((1, 16)), "fcvt h1, d2"),
            (0x1ee2_c041, Some((1, 64)), "fcvt d1, h2"),
            (0x1e63_4041, Some((1, 16)), "bfcvt h1, s2"),
            (0x1e28_c041, Some((1, 32)), "frint32x s1, s2"),
            (0x9e23_0041, Some((1, 32)), "ucvtf s1, x2"),
            (0x1e42_c041, Some((1, 64)), "scvtf d1, w2, #16"),
            (0x7ea3_d441, Some((2, 32)), "fabd s1, s2, s3"),
            (0x5e43_3c41, Some((2, 16)), "frecps h1, h2, h3"),
            (0x7ec3_2441, Some((3, 16)), "fcmgt h1, h2, h3"),
            (0x7e63_ec41, Some((3, 64)), "facge d1, d2, d3"),
            (0x7e61_6841, Some((1, 32)), "fcvtxn s1, d2"),
            (0x5e21_a841, Some((1, 32)), "fcvtns s1, s2"),
            (0x7ef9_d841, Some((1, 16)), "frsqrte h1, h2"),
            (0x5f3f_e441, Some((1, 32)), "scvtf s1, s2, #1"),
            (0x7f1f_fc41, Some((1, 16)), "fcvtzu h1, h2, #1"),
            (0x5f03_1041, Some((1, 16)), "fmla h1, h2, v3.h[0]"),
            (0x7fc3_9041, Some((2, 64)), "fmulx d1, d2, v3.d[0]"),
            (0x5ef8_d841, None, "fcmeq h1, h2, #0.0"),
            (0x5ea0_e841, None, "fcmlt s1, s2, #0.0"),
            (0x1e60_4041, None, "fmov d1, d2"),
            (0x9e67_0041, None, "fmov d1, x2"),
            (0x1e62_1001, None, "fmov d1, #4.0"),
            (0x1e63_0c41, None, "fcsel d1, d2, d3, eq"),
            (0x1e78_0041, None, "fcvtzs w1, d2"),
            (0x7e70_d841, None, "faddp d1, v2.2d"),
            (0x7e30_c841, None, "fmaxnmp s1, v2.2s"),
            (0x5ee3_8441, None, "add d1, d2, d3"),
            (0x5e63_b441, None, "sqdmulh h1, h2, h3"),
            (0x5ee0_9841, None, "cmeq d1, d2, #0"),
            (0x7e61_2841, None, "sqxtun h1, s2"),
            (0x5f7f_0441, None, "sshr d1, d2, #1"),
            (0x5f43_c041, None, "sqdmulh h1, h2, v3.h[0]"),
            (0x5e18_0441, None, "mov d1, v2.d[1]"),
            (0x4e23_d441, None, "fadd v1.4s, v2.4s, v3.4s"),
        ] {
            let elements = upper_elements(word);
            let found = elements.map(|elements| (elements.register, elements.bits));
            assert_eq!(found, expected, "{name}");
        }
    }
}
