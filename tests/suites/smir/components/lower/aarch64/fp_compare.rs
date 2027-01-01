//! Scalar floating-point comparison lowering.

use rax_core::extensions::aarch64::with_all;

use super::*;

/// NZCV for less, equal, greater and unordered operands (Arm DDI 0487,
/// `FPCompare`).
const LESS: u8 = 0b1000;
const EQUAL: u8 = 0b0110;
const GREATER: u8 = 0b0010;
const UNORDERED: u8 = 0b0011;

fn compare(src1: VReg, src2: VReg, precision: FpPrecision, signaling: bool) -> Vec<u8> {
    lower_single_op(OpKind::FCmp {
        src1,
        src2,
        precision,
        signaling,
    })
}

fn assert_compare(
    label: &str,
    precision: FpPrecision,
    src1_bits: u64,
    src2_bits: u64,
    expected_nzcv: u8,
) {
    for signaling in [false, true] {
        let code = compare(v(1), v(2), precision, signaling);
        let (out, out_nzcv) = run_aarch64_code_with_simd_and_nzcv(
            &code,
            &[
                (1, src1_bits, 0x1111_1111_1111_1111),
                (2, src2_bits, 0x2222_2222_2222_2222),
            ],
            0b1111,
        );

        assert_eq!(
            out_nzcv, expected_nzcv,
            "{label}: nzcv, signaling {signaling}"
        );
        assert_eq!(
            out[1],
            (src1_bits, 0x1111_1111_1111_1111),
            "{label}: src1 preserved",
        );
        assert_eq!(
            out[2],
            (src2_bits, 0x2222_2222_2222_2222),
            "{label}: src2 preserved",
        );
    }
}

#[test]
fn lowers_scalar_fp_compare_encodings() {
    let zero = VReg::Imm(0);
    let f16 = FpPrecision::F16;
    let f32 = FpPrecision::F32;
    let f64 = FpPrecision::F64;
    for (src1, src2, precision, signaling, word) in [
        (v(1), v(2), f32, false, 0x1e22_2020), // fcmp s1, s2
        (v(3), v(4), f64, false, 0x1e64_2060), // fcmp d3, d4
        (v(1), v(2), f32, true, 0x1e22_2030),  // fcmpe s1, s2
        (v(3), v(4), f64, true, 0x1e64_2070),  // fcmpe d3, d4
        (v(5), v(6), f16, true, 0x1ee6_20b0),  // fcmpe h5, h6
        (v(1), zero, f32, false, 0x1e20_2028), // fcmp s1, #0.0
        (v(3), zero, f64, true, 0x1e60_2078),  // fcmpe d3, #0.0
    ] {
        // The host needs no FEAT_FP16 for a comparison of words.
        let code = with_all(|| compare(src1, src2, precision, signaling));
        let words = code_words(&code);
        assert_eq!(words, vec![word, 0xd65f_03c0], "{word:#010x}");
    }
}

#[test]
fn lowers_scalar_fp_compare_f32_runtime() {
    let bits = |value: f32| u64::from(value.to_bits());
    for (label, src1, src2, nzcv) in [
        ("less", 1.0, 2.0, LESS),
        ("greater", 2.0, 1.0, GREATER),
        ("equal", 2.0, 2.0, EQUAL),
        ("unordered", f32::NAN, 1.0, UNORDERED),
    ] {
        assert_compare(label, FpPrecision::F32, bits(src1), bits(src2), nzcv);
    }
}

#[test]
fn lowers_scalar_fp_compare_f64_runtime() {
    for (label, src1, src2, nzcv) in [
        ("less", 1.0f64, 2.0f64, LESS),
        ("greater", 2.0, 1.0, GREATER),
        ("equal", 2.0, 2.0, EQUAL),
        ("unordered", 1.0, f64::NAN, UNORDERED),
    ] {
        assert_compare(
            label,
            FpPrecision::F64,
            src1.to_bits(),
            src2.to_bits(),
            nzcv,
        );
    }
}

#[test]
fn lowers_scalar_fp_compare_with_zero_runtime() {
    for (src, nzcv) in [
        (-1.5f64, LESS),
        (-0.0, EQUAL),
        (0.0, EQUAL),
        (1.5, GREATER),
        (f64::NAN, UNORDERED),
    ] {
        let code = compare(v(1), VReg::Imm(0), FpPrecision::F64, false);
        let (_, out_nzcv) =
            run_aarch64_code_with_simd_and_nzcv(&code, &[(1, src.to_bits(), 0)], 0b1111);
        assert_eq!(out_nzcv, nzcv, "{src} compared with zero");
    }
}

#[test]
fn rejects_scalar_fp_compare_unsupported_operands() {
    for (src2, precision) in [(v(2), FpPrecision::F80), (VReg::Imm(1), FpPrecision::F64)] {
        let result = try_lower_single_op(OpKind::FCmp {
            src1: v(1),
            src2,
            precision,
            signaling: false,
        });
        assert!(
            matches!(
                result,
                Err(LowerError::UnsupportedOp { .. } | LowerError::InvalidRegister(_))
            ),
            "{src2:?} {precision:?}"
        );
    }
}
