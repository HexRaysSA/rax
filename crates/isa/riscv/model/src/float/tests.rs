use super::*;

fn ftoi8(value: f32, signed: bool, mode: RoundingMode) -> (u64, u32) {
    let mut flags = 0;
    let result = ftoi(value, signed, 8, mode, &mut flags);
    (result, flags)
}

#[test]
fn ftoi8_rounding_saturation_and_flags_are_exact() {
    assert_eq!(ftoi8(1.5, false, RoundingMode::Rne), (2, fflags::NX));
    assert_eq!(ftoi8(2.5, false, RoundingMode::Rne), (2, fflags::NX));
    assert_eq!(
        ftoi8(-1.5, true, RoundingMode::Rne),
        ((-2i8) as u64, fflags::NX)
    );
    assert_eq!(ftoi8(1.9, false, RoundingMode::Rtz), (1, fflags::NX));
    assert_eq!(
        ftoi8(-1.1, true, RoundingMode::Rdn),
        ((-2i8) as u64, fflags::NX)
    );
    assert_eq!(ftoi8(1.1, false, RoundingMode::Rup), (2, fflags::NX));

    assert_eq!(ftoi8(-128.0, true, RoundingMode::Rne), (i8::MIN as u64, 0));
    assert_eq!(ftoi8(127.0, true, RoundingMode::Rne), (i8::MAX as u64, 0));
    assert_eq!(
        ftoi8(-129.0, true, RoundingMode::Rne),
        (i8::MIN as u64, fflags::NV)
    );
    assert_eq!(
        ftoi8(128.0, true, RoundingMode::Rne),
        (i8::MAX as u64, fflags::NV)
    );
    assert_eq!(ftoi8(255.0, false, RoundingMode::Rne), (u8::MAX as u64, 0));
    assert_eq!(
        ftoi8(256.0, false, RoundingMode::Rne),
        (u8::MAX as u64, fflags::NV)
    );
    assert_eq!(ftoi8(-1.0, false, RoundingMode::Rne), (0, fflags::NV));

    assert_eq!(
        ftoi8(f32::NAN, true, RoundingMode::Rne),
        (i8::MAX as u64, fflags::NV)
    );
    assert_eq!(
        ftoi8(f32::NAN, false, RoundingMode::Rne),
        (u8::MAX as u64, fflags::NV)
    );
    assert_eq!(
        ftoi8(f32::INFINITY, true, RoundingMode::Rne),
        (i8::MAX as u64, fflags::NV)
    );
    assert_eq!(
        ftoi8(f32::NEG_INFINITY, true, RoundingMode::Rne),
        (i8::MIN as u64, fflags::NV)
    );
}

#[test]
fn bits_u64_copy_respects_bits_width() {
    // `Sf` is sealed, so `Bits` is always u32 (f32) or u64 (f64). The
    // byte-copy helpers must move exactly the `Bits` size and never spill
    // past it; a u32 `Bits` must not absorb the high 32 bits of a u64.
    let x32: u32 = 0x1234_5678;
    assert_eq!(bits_to_u64::<f32>(x32), x32 as u64);
    assert_eq!(u64_to_bits::<f32>(x32 as u64), x32);
    // High word must be dropped, not written past the 4-byte destination.
    assert_eq!(u64_to_bits::<f32>(0xFFFF_FFFF_1234_5678), 0x1234_5678u32);

    let x64: u64 = 0x0123_4567_89AB_CDEF;
    assert_eq!(bits_to_u64::<f64>(x64), x64);
    assert_eq!(u64_to_bits::<f64>(x64), x64);
}

#[test]
fn add_directed_rounding_is_exact_at_max_finite_midpoints() {
    // The exact sum is -(8973687.5)*2^104, halfway between adjacent
    // representable values in the top binade.
    let a = f32::from_bits(0x7eee_250f);
    let b = f32::from_bits(0xff7f_ffff); // -max_finite
    let cases = [
        (RoundingMode::Rtz, 0xff08_ed77),
        (RoundingMode::Rdn, 0xff08_ed78),
        (RoundingMode::Rup, 0xff08_ed77),
        (RoundingMode::Rne, 0xff08_ed78),
        (RoundingMode::Rmm, 0xff08_ed78),
    ];
    for (mode, expected) in cases {
        for (left, right) in [(a, b), (b, a)] {
            let mut flags = 0;
            assert_eq!(add(left, right, mode, &mut flags).to_bits(), expected);
            assert_ne!(flags & fflags::NX, 0, "{mode:?} midpoint rounds inexactly");
        }
    }
}

#[test]
fn add_d_directed_rounding_is_exact_at_max_finite_midpoints() {
    // Double-precision variant of the same midpoint defect.
    let a = f64::from_bits(0x7fdf_2bae_0789_dc8b);
    let b = f64::from_bits(0xffef_ffff_ffff_ffff); // -max_finite
    let cases = [
        (RoundingMode::Rtz, 0xffe0_6a28_fc3b_11b9),
        (RoundingMode::Rdn, 0xffe0_6a28_fc3b_11ba),
        (RoundingMode::Rup, 0xffe0_6a28_fc3b_11b9),
        (RoundingMode::Rne, 0xffe0_6a28_fc3b_11ba),
        (RoundingMode::Rmm, 0xffe0_6a28_fc3b_11ba),
    ];
    for (mode, expected) in cases {
        for (left, right) in [(a, b), (b, a)] {
            let mut flags = 0;
            assert_eq!(add(left, right, mode, &mut flags).to_bits(), expected);
            assert_ne!(flags & fflags::NX, 0, "{mode:?} midpoint rounds inexactly");
        }
    }
}
