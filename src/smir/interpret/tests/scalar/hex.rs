//! scalar::hex tests

use super::*;
use crate::smir::interpret::tests::*;
use crate::smir::interpret::*;

/// V68 PRM p. 532 requires nearest-even even below the normal range.
#[test]
fn smir_hex_sf_fma_lib_rounding_and_fixups() {
    // In units of 2^-149, the two halves on either side of 2 round to 2.
    for (input, expected) in [(1, 0), (3, 2), (5, 2)] {
        assert_eq!(hex_sf_fma_lib(input, 0x3f00_0000, 0, false), expected);
        assert_eq!(
            hex_sf_fma_lib(input, 0x3f00_0000, 0, true),
            expected | 0x8000_0000
        );
    }

    // Spurious overflow (no infinite input): FLT_MAX * 4 + 0 -> +inf, which
    // is backed off to max-finite by a bit decrement (0x7f800000 - 1).
    let big = 0x7f7f_ffff; // FLT_MAX
    let four = 0x4080_0000; // 4.0
    assert_eq!(hex_sf_fma_lib(big, four, 0, false), 0x7f7f_ffff);

    // inf - inf -> flushed to +0 for the fms form: prod=+inf, c=+inf.
    // sffms computes c - prod; with prod=+inf and c=+inf this is the
    // inf-minus-inf case -> +0.0.
    assert_eq!(
        hex_sf_fma_lib(0x7f80_0000, 0x3f80_0000, 0x7f80_0000, true),
        0
    );

    // Plain finite case matches a single-rounded fma (no fixup fires).
    assert_eq!(
        hex_sf_fma_lib(
            0x4000_0000, /*2*/
            0x4040_0000, /*3*/
            0x3f80_0000, /*1*/
            false
        ),
        (7.0f32).to_bits()
    );
}
