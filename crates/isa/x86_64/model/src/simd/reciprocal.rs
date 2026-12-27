//! VRCP14 and VRSQRT14 results.
//!
//! Intel SDM Vol. 2C, VRCP14PD/PS/SD/SS and VRSQRT14PD/PS/SD/SS, limits the
//! relative error to 2^-14 and refers to a reference implementation for the
//! exact values. Processors return those values, so an approximation that
//! only meets the error bound is not sufficient. Neither instruction uses the
//! rounding control or reports SIMD exceptions.

// Approximation polynomial coefficients derived from Intel's reference
// implementation:
// https://www.intel.com/content/dam/develop/external/us/en/documents/recip14.c
//
// Copyright (c) 2015, Intel Corporation
// Redistribution and use in source and binary forms, with or without
// modification, are permitted provided that the following conditions are met:
//
// * Redistributions of source code must retain the above copyright notice,
//   this list of conditions and the following disclaimer.
// * Redistributions in binary form must reproduce the above copyright notice,
//   this list of conditions and the following disclaimer in the documentation
//   and/or other materials provided with the distribution.
// * Neither the name of Intel Corporation nor the names of its contributors may
//   be used to endorse or promote products derived from this software without
//   specific prior written permission.
//
// THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
// AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
// IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE
// ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT OWNER OR CONTRIBUTORS BE
// LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR
// CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF
// SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS
// INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN
// CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE)
// ARISING IN ANY WAY OUT OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE
// POSSIBILITY OF SUCH DAMAGE.

/// VRCP14 slope and free term for each of 64 significand segments. Integer
/// evaluation reproduces the exact intermediate values and truncation of the
/// reference without host floating-point operations.
const RECIPROCAL: [(u64, u64); 64] = [
    (1009, 260119),
    (977, 256148),
    (949, 252296),
    (921, 248558),
    (893, 244929),
    (869, 241405),
    (843, 237981),
    (821, 234652),
    (797, 231416),
    (777, 228266),
    (755, 225202),
    (735, 222220),
    (717, 219314),
    (699, 216485),
    (681, 213727),
    (663, 211038),
    (647, 208417),
    (631, 205859),
    (617, 203364),
    (601, 200929),
    (587, 198551),
    (573, 196229),
    (561, 193960),
    (547, 191743),
    (535, 189576),
    (523, 187458),
    (513, 185387),
    (501, 183360),
    (491, 181377),
    (479, 179439),
    (469, 177540),
    (459, 175681),
    (451, 173860),
    (441, 172077),
    (433, 170330),
    (423, 168618),
    (415, 166940),
    (407, 165295),
    (399, 163682),
    (391, 162101),
    (385, 160550),
    (377, 159027),
    (369, 157535),
    (363, 156069),
    (357, 154631),
    (349, 153219),
    (343, 151832),
    (337, 150470),
    (331, 149133),
    (325, 147819),
    (319, 146528),
    (315, 145260),
    (309, 144012),
    (303, 142787),
    (299, 141582),
    (293, 140397),
    (289, 139232),
    (285, 138085),
    (279, 136959),
    (275, 135853),
    (271, 134763),
    (267, 133689),
    (263, 132631),
    (259, 131589),
];

/// VRSQRT14 slope and free term. Entries alternate between the [1,2) and
/// [2,4) exponent-parity branches for each of 32 significand segments.
const RECIPROCAL_SQUARE_ROOT: [(u64, u64); 64] = [
    (1001, 520261),
    (707, 367881),
    (955, 512437),
    (675, 362349),
    (915, 504953),
    (647, 357056),
    (877, 497790),
    (619, 351992),
    (841, 490922),
    (595, 347136),
    (807, 484331),
    (571, 342475),
    (775, 478001),
    (549, 337997),
    (747, 471909),
    (527, 333693),
    (719, 466046),
    (509, 329545),
    (693, 460397),
    (491, 325551),
    (669, 454947),
    (473, 321697),
    (647, 449688),
    (457, 317977),
    (625, 444606),
    (441, 314385),
    (603, 439694),
    (427, 310910),
    (585, 434939),
    (413, 307549),
    (567, 430335),
    (401, 304295),
    (549, 425875),
    (389, 301139),
    (533, 421551),
    (377, 298079),
    (517, 417355),
    (365, 295115),
    (501, 413284),
    (355, 292237),
    (487, 409329),
    (345, 289439),
    (473, 405487),
    (335, 286722),
    (461, 401748),
    (325, 284080),
    (449, 398111),
    (317, 281508),
    (437, 394571),
    (309, 279006),
    (425, 391127),
    (301, 276569),
    (415, 387770),
    (293, 274195),
    (403, 384498),
    (285, 271882),
    (393, 381307),
    (279, 269625),
    (385, 378194),
    (271, 267425),
    (375, 375155),
    (265, 265276),
    (367, 372190),
    (259, 263178),
];

/// The linear functions of VRCP14 for native code. The highest six fraction bits
/// of the operand select an entry, and the ten bits below them are the position p
/// in its segment. Bits 9:0 of the entry are the slope s and bits 28:10 the offset
/// t. The significand of the result, with 16 fraction bits, is
/// (128 * t - s * (p - 512)) >> 9.
pub const fn reciprocal_lines() -> [u32; 64] {
    let mut lines = [0; 64];
    let mut index = 0;
    while index < lines.len() {
        let (slope, free_term) = RECIPROCAL[index];
        lines[index] = (slope | (2 * free_term) << 10) as u32;
        index += 1;
    }
    lines
}

/// The linear functions of VRSQRT14 for native code, see [`reciprocal_lines`]. The
/// index of an entry consists of the lowest bit of the biased exponent and the
/// highest five fraction bits.
pub const fn reciprocal_square_root_lines() -> [u32; 64] {
    let mut lines = [0; 64];
    let mut index = 0;
    while index < lines.len() {
        // The bias is odd, so an even biased exponent stands for an odd one.
        let is_odd = index < 32;
        let (slope, free_term) = RECIPROCAL_SQUARE_ROOT[2 * (index % 32) + is_odd as usize];
        lines[index] = (slope | free_term << 10) as u32;
        index += 1;
    }
    lines
}

const MXCSR_DAZ: u32 = 1 << 6;
const MXCSR_FTZ: u32 = 1 << 15;

/// IEEE 754 interchange format of an element.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Format {
    Binary32,
    Binary64,
}

impl Format {
    fn fraction_bits(self) -> u32 {
        match self {
            Format::Binary32 => 23,
            Format::Binary64 => 52,
        }
    }

    fn bias(self) -> i64 {
        match self {
            Format::Binary32 => 127,
            Format::Binary64 => 1023,
        }
    }

    fn sign(self) -> u64 {
        match self {
            Format::Binary32 => 1 << 31,
            Format::Binary64 => 1 << 63,
        }
    }

    /// The implicit leading significand bit, at the position of the lowest
    /// exponent bit.
    fn hidden(self) -> u64 {
        1 << self.fraction_bits()
    }

    fn fraction(self) -> u64 {
        self.hidden() - 1
    }

    fn quiet(self) -> u64 {
        self.hidden() >> 1
    }

    /// Exponent field with all bits set, which is also the bit pattern of
    /// positive infinity.
    fn exponent(self) -> u64 {
        (self.sign() - 1) & !self.fraction()
    }

    /// 1.0.
    fn one(self) -> u64 {
        (self.bias() as u64) << self.fraction_bits()
    }
}

/// VRCP14 of one element. `mxcsr` supplies DAZ and FTZ.
pub fn reciprocal(bits: u64, format: Format, mxcsr: u32) -> u64 {
    let sign = bits & format.sign();
    let magnitude = bits & (format.sign() - 1);
    if magnitude > format.exponent() {
        return bits | format.quiet();
    }
    if magnitude == format.exponent() {
        return sign;
    }
    if magnitude == 0 {
        return sign | format.exponent();
    }

    let result = if magnitude < format.hidden() {
        // The reciprocals of smaller denormals exceed the largest finite
        // value.
        let overflow = format.hidden() >> 2;
        if mxcsr & MXCSR_DAZ != 0 || magnitude <= overflow {
            format.exponent()
        } else {
            reciprocal_of_denormal(magnitude, format)
        }
    } else {
        reciprocal_of_normal(magnitude, format)
    };
    if mxcsr & MXCSR_FTZ != 0 && result < format.hidden() {
        return sign;
    }
    sign | result
}

/// Normalizes a denormal whose reciprocal is finite. The exponent of the
/// result starts one below the largest normal exponent.
fn reciprocal_of_denormal(magnitude: u64, format: Format) -> u64 {
    let mut normalized = magnitude;
    let mut exponent = (format.exponent() >> format.fraction_bits()) - 3;
    while normalized & format.hidden() == 0 {
        normalized <<= 1;
        exponent += 1;
    }
    let fraction = normalized & format.fraction();
    let base = if fraction == 0 {
        format.one()
    } else {
        reciprocal_base(fraction, format)
    };
    if base == format.one() {
        exponent += 1;
    }
    (exponent << format.fraction_bits()) | (base & format.fraction())
}

fn reciprocal_of_normal(magnitude: u64, format: Format) -> u64 {
    let largest = (format.exponent() >> format.fraction_bits()) - 1;
    let exponent = magnitude >> format.fraction_bits();
    let fraction = magnitude & format.fraction();
    let twice_bias = 2 * format.bias() as u64;
    if fraction == 0 {
        // The reciprocal of the largest power of two is a denormal whose only
        // set bit is at the position of the NaN quiet bit.
        return if exponent == largest {
            format.quiet()
        } else {
            (twice_bias - exponent) << format.fraction_bits()
        };
    }
    let base = reciprocal_base(fraction, format) & format.fraction();
    if exponent == largest {
        (format.hidden() | base) >> 2
    } else if exponent == largest - 1 {
        (format.hidden() | base) >> 1
    } else {
        ((twice_bias - 1 - exponent) << format.fraction_bits()) | base
    }
}

/// The estimate for a significand in (1,2), in [0.5,1].
fn reciprocal_base(fraction: u64, format: Format) -> u64 {
    let width = format.fraction_bits();
    let segment = (fraction >> (width - 6)) as usize;
    let retained = fraction & !((1 << (width - 16)) - 1);
    let center = ((2 * segment + 1) as u64) << (width - 7);
    let delta = i128::from(retained) - i128::from(center);
    let (slope, free_term) = RECIPROCAL[segment];
    let numerator = i128::from(free_term) * (1 << (width - 8)) - i128::from(slope) * delta;
    estimate_from_significand(numerator >> (width - 7), format)
}

/// VRSQRT14 of one element. `mxcsr` supplies DAZ. The result is never tiny,
/// so FTZ has no effect.
pub fn reciprocal_square_root(bits: u64, format: Format, mxcsr: u32) -> u64 {
    let sign = bits & format.sign();
    let magnitude = bits & (format.sign() - 1);
    if magnitude > format.exponent() {
        return bits | format.quiet();
    }
    let denormal = magnitude < format.hidden();
    if magnitude == 0 || (denormal && mxcsr & MXCSR_DAZ != 0) {
        return sign | format.exponent();
    }
    if sign != 0 {
        // The default NaN.
        return format.sign() | format.exponent() | format.quiet();
    }
    if magnitude == format.exponent() {
        return 0;
    }

    let mut exponent = (magnitude >> format.fraction_bits()) as i64 - format.bias();
    let mut significand = magnitude & format.fraction();
    if denormal {
        exponent += 1;
        while significand & format.hidden() == 0 {
            significand <<= 1;
            exponent -= 1;
        }
        significand &= format.fraction();
    }
    let odd = exponent & 1 != 0;
    let base = if !odd && significand == 0 {
        format.one()
    } else {
        reciprocal_square_root_base(significand, odd, format)
    };
    // The arithmetic shift rounds toward negative infinity, which leaves a
    // factor of two in the significand of an odd exponent.
    base.wrapping_sub(((exponent >> 1) as u64) << format.fraction_bits())
}

/// The estimate for a significand in [1,2), or in [2,4) for an odd exponent,
/// in [0.5,1].
fn reciprocal_square_root_base(fraction: u64, odd: bool, format: Format) -> u64 {
    let width = format.fraction_bits();
    let segment = (fraction >> (width - 5)) as usize;
    let retained = fraction & !((1 << (width - 15)) - 1);
    let center = ((2 * segment + 1) as u64) << (width - 6);
    let delta = i128::from(retained) - i128::from(center);
    let (slope, free_term) = RECIPROCAL_SQUARE_ROOT[2 * segment + usize::from(odd)];
    // Both reference branches have the same scale: [1,2) multiplies its slope
    // by 2^8, while [2,4) multiplies by 2^7 and has twice the centered
    // displacement. Dividing by 2^19 and truncating to 17 significant bits is
    // therefore an integer division by 2^2.
    let numerator = i128::from(free_term) * (1 << width) - 256 * i128::from(slope) * delta;
    estimate_from_significand(numerator >> (width + 2), format)
}

/// Encodes a significand with 17 bits, where 2^17 stands for 1.0.
fn estimate_from_significand(significand: i128, format: Format) -> u64 {
    debug_assert!((1 << 16..=1 << 17).contains(&significand));
    if significand == 1 << 17 {
        return format.one();
    }
    let fraction = (significand as u64 - (1 << 16)) << (format.fraction_bits() - 16);
    (format.one() - format.hidden()) | fraction
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Results of Intel's reference implementation.
    #[test]
    fn reference_values() {
        for (bits, expected) in [
            (0x3f80_0000, 0x3f80_0000), // 1.0 is exact
            (0x4000_0000, 0x3f00_0000), // 2.0 is exact
            (0x0000_0000, 0x7f80_0000),
            (0x8000_0000, 0xff80_0000),
            (0x7f80_0000, 0x0000_0000),
            (0xff80_0000, 0x8000_0000),
            (0x7fa0_0001, 0x7fe0_0001), // SNaN is quieted
            (0x7f00_0000, 0x0040_0000), // 2^127 has a denormal reciprocal
            (0x0020_0000, 0x7f80_0000), // 2^-128 overflows
        ] {
            assert_eq!(
                reciprocal(bits, Format::Binary32, 0),
                expected,
                "{bits:#010x}"
            );
        }
        for (bits, expected) in [
            (0x3f80_0000, 0x3f80_0000),
            (0x4080_0000, 0x3f00_0000),
            (0x0000_0000, 0x7f80_0000),
            (0x8000_0000, 0xff80_0000),
            (0x7f80_0000, 0x0000_0000),
            (0xff80_0000, 0xffc0_0000),
            (0xbf80_0000, 0xffc0_0000),
            (0x7fa0_0001, 0x7fe0_0001),
        ] {
            assert_eq!(
                reciprocal_square_root(bits, Format::Binary32, 0),
                expected,
                "{bits:#010x}"
            );
        }
    }

    #[test]
    fn relative_error_is_below_the_architectural_bound() {
        let bound = 1.0 / 16384.0;
        let mut bits = 0x0010_0000_0000_0000u64;
        while bits < 0x7fd0_0000_0000_0000 {
            let value = f64::from_bits(bits);
            let inverse = f64::from_bits(reciprocal(bits, Format::Binary64, 0));
            assert!((inverse * value - 1.0).abs() < bound, "{bits:#018x}");
            let root = f64::from_bits(reciprocal_square_root(bits, Format::Binary64, 0));
            assert!((root * value.sqrt() - 1.0).abs() < bound, "{bits:#018x}");
            bits += 0x0000_3a57_9b1d_4c33;
        }
    }

    /// Native code computes the fractions of the results from the packed lines.
    #[test]
    fn packed_lines() {
        fn fraction(line: u32, position: u64) -> u64 {
            let (slope, offset) = (i64::from(line & 0x3FF), i64::from(line >> 10));
            let significand = (128 * offset - slope * (position as i64 - 512)) >> 9;
            (significand as u64 - (1 << 16)) << 7
        }
        let (lines, root_lines) = (reciprocal_lines(), reciprocal_square_root_lines());
        // Both parities of the exponent.
        for bits in (0x3f80_0001..0x4080_0000u64).step_by(0x1f7) {
            let line = lines[(bits >> 17) as usize % 64];
            let estimate = reciprocal(bits, Format::Binary32, 0) & 0x7f_ffff;
            assert_eq!(fraction(line, bits >> 7 & 0x3ff), estimate, "{bits:#x}");
            let line = root_lines[(bits >> 18) as usize % 64];
            let estimate = reciprocal_square_root(bits, Format::Binary32, 0) & 0x7f_ffff;
            assert_eq!(fraction(line, bits >> 8 & 0x3ff), estimate, "{bits:#x}");
        }
    }

    #[test]
    fn denormal_controls() {
        // 2^-127 with a finite reciprocal.
        let denormal = 0x0040_0000;
        let binary32 = Format::Binary32;
        assert_eq!(reciprocal(denormal, binary32, 0), 0x7f00_0000);
        assert_eq!(reciprocal(denormal, binary32, MXCSR_DAZ), 0x7f80_0000);
        assert_eq!(reciprocal(0x7f00_0000, binary32, MXCSR_FTZ), 0);
        assert_eq!(reciprocal(0xff00_0000, binary32, MXCSR_FTZ), 0x8000_0000);
        let root = reciprocal_square_root(denormal | 0x8000_0000, binary32, MXCSR_DAZ);
        assert_eq!(root, 0xff80_0000);
        let root = reciprocal_square_root(denormal | 0x8000_0000, binary32, 0);
        assert_eq!(root, 0xffc0_0000);
    }
}
