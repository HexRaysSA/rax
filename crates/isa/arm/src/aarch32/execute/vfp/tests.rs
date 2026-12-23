use super::*;

#[test]
fn test_vfp_state_s_registers() {
    let mut vfp = VfpState::new();

    // Write to S0 (low half of D0)
    vfp.write_s(0, 1.5);
    assert_eq!(vfp.read_s(0), 1.5);

    // Write to S1 (high half of D0)
    vfp.write_s(1, 2.5);
    assert_eq!(vfp.read_s(1), 2.5);

    // S0 should be unchanged
    assert_eq!(vfp.read_s(0), 1.5);
}

#[test]
fn test_vfp_state_d_registers() {
    let mut vfp = VfpState::new();

    vfp.write_d(0, std::f64::consts::PI);
    assert_eq!(vfp.read_d(0), std::f64::consts::PI);

    vfp.write_d(15, -std::f64::consts::E);
    assert_eq!(vfp.read_d(15), -std::f64::consts::E);
}

#[test]
fn test_vfp_state_q_registers() {
    let mut vfp = VfpState::new();

    vfp.write_q(0, 0x1234_5678_9ABC_DEF0, 0xFEDC_BA98_7654_3210);
    let (low, high) = vfp.read_q(0);
    assert_eq!(low, 0x1234_5678_9ABC_DEF0);
    assert_eq!(high, 0xFEDC_BA98_7654_3210);
}

#[test]
fn test_fpscr_flags() {
    let mut fpscr = Fpscr::default();

    fpscr.set_nzcv(true, false, true, false);
    assert!(fpscr.n());
    assert!(!fpscr.z());
    assert!(fpscr.c());
    assert!(!fpscr.v());

    fpscr.set_nzcv(false, true, false, true);
    assert!(!fpscr.n());
    assert!(fpscr.z());
    assert!(!fpscr.c());
    assert!(fpscr.v());
}

#[test]
fn test_fpscr_rounding_mode() {
    let mut fpscr = Fpscr::default();

    fpscr.set_rmode(RoundingMode::RoundZero);
    assert_eq!(fpscr.rmode(), RoundingMode::RoundZero);

    fpscr.set_rmode(RoundingMode::RoundPlusInf);
    assert_eq!(fpscr.rmode(), RoundingMode::RoundPlusInf);
}

#[test]
fn test_vadd_f32() {
    let mut fpscr = Fpscr::default();
    assert_eq!(vadd_f32(1.0, 2.0, &mut fpscr), 3.0);
    assert_eq!(vadd_f32(-1.5, 2.5, &mut fpscr), 1.0);
}

#[test]
fn test_vsub_f32() {
    let mut fpscr = Fpscr::default();
    assert_eq!(vsub_f32(5.0, 3.0, &mut fpscr), 2.0);
    assert_eq!(vsub_f32(1.0, 2.0, &mut fpscr), -1.0);
}

#[test]
fn test_vmul_f32() {
    let mut fpscr = Fpscr::default();
    assert_eq!(vmul_f32(3.0, 4.0, &mut fpscr), 12.0);
    assert_eq!(vmul_f32(-2.0, 3.0, &mut fpscr), -6.0);
}

#[test]
fn test_vdiv_f32() {
    let mut fpscr = Fpscr::default();
    assert_eq!(vdiv_f32(10.0, 2.0, &mut fpscr), 5.0);
    assert!(!fpscr.dzc());

    // Division by zero
    let _ = vdiv_f32(1.0, 0.0, &mut fpscr);
    assert!(fpscr.dzc());
}

#[test]
fn test_vcmp_f32() {
    let mut fpscr = Fpscr::default();

    // Equal
    vcmp_f32(1.0, 1.0, &mut fpscr);
    assert!(fpscr.z());
    assert!(fpscr.c());
    assert!(!fpscr.n());
    assert!(!fpscr.v());

    // Less than
    vcmp_f32(1.0, 2.0, &mut fpscr);
    assert!(!fpscr.z());
    assert!(!fpscr.c());
    assert!(fpscr.n());
    assert!(!fpscr.v());

    // Greater than
    vcmp_f32(3.0, 2.0, &mut fpscr);
    assert!(!fpscr.z());
    assert!(fpscr.c());
    assert!(!fpscr.n());
    assert!(!fpscr.v());

    // NaN
    vcmp_f32(f32::NAN, 1.0, &mut fpscr);
    assert!(!fpscr.z());
    assert!(fpscr.c());
    assert!(!fpscr.n());
    assert!(fpscr.v());
}

#[test]
fn test_vcvt_f32_s32() {
    assert_eq!(vcvt_f32_s32(42), 42.0);
    assert_eq!(vcvt_f32_s32(-100), -100.0);
}

#[test]
fn test_vcvt_s32_f32() {
    let mut fpscr = Fpscr::default();
    assert_eq!(vcvt_s32_f32(42.7, &mut fpscr), 42);
    assert_eq!(vcvt_s32_f32(-3.9, &mut fpscr), -3);
}

#[test]
fn test_neon_vadd_i() {
    // 8-bit elements
    let a = 0x0102030405060708u64;
    let b = 0x0101010101010101u64;
    let result = vadd_i(a, b, NeonSize::B8);
    assert_eq!(result, 0x0203040506070809u64);

    // 32-bit elements
    let a = 0x0000000100000002u64;
    let b = 0x0000000300000004u64;
    let result = vadd_i(a, b, NeonSize::S32);
    assert_eq!(result, 0x0000000400000006u64);
}

#[test]
fn test_neon_bitwise() {
    let a = 0xFFFF_0000_FFFF_0000u64;
    let b = 0xFF00_FF00_FF00_FF00u64;

    assert_eq!(vand(a, b), 0xFF00_0000_FF00_0000u64);
    assert_eq!(vorr(a, b), 0xFFFF_FF00_FFFF_FF00u64);
    assert_eq!(veor(a, b), 0x00FF_FF00_00FF_FF00u64);
    assert_eq!(vbic(a, b), 0x00FF_0000_00FF_0000u64);
}

#[test]
fn test_vdup() {
    // Duplicate byte
    let result = vdup(0x42, NeonSize::B8);
    assert_eq!(result, 0x4242_4242_4242_4242u64);

    // Duplicate halfword
    let result = vdup(0x1234, NeonSize::H16);
    assert_eq!(result, 0x1234_1234_1234_1234u64);

    // Duplicate word
    let result = vdup(0xDEAD_BEEF, NeonSize::S32);
    assert_eq!(result, 0xDEAD_BEEF_DEAD_BEEFu64);
}
