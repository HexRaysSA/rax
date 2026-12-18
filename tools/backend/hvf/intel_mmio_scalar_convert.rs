//! Compare scalar conversion device reads and restored owner state with Intel guest RAM.
use super::{Path, Profile, observe, record};
use std::fs::OpenOptions;

const DEFAULT: u32 = 0x1f80;
const INVALID: u32 = 1 << 7;
const DENORMAL: u32 = 1 << 8;
const OVERFLOW: u32 = 1 << 10;
const UNDERFLOW: u32 = 1 << 11;
const PRECISION: u32 = 1 << 12;
const DAZ: u32 = 1 << 6;
const FTZ: u32 = 1 << 15;

fn rounded_integer_cases(tie: i64, exact: i64) -> [(u64, u32, u8); 8] {
    [
        (tie as u64, DEFAULT | 4, 0),
        (tie as u64, DEFAULT | (1 << 13), 0),
        (tie as u64, DEFAULT | (2 << 13), 0),
        (tie as u64, DEFAULT | (3 << 13) | DAZ | FTZ, 0),
        (-tie as u64, DEFAULT, 0),
        (exact as u64, DEFAULT & !PRECISION, 0),
        (tie as u64, DEFAULT & !PRECISION, 19),
        (tie as u64, DEFAULT & !PRECISION, 6),
    ]
}

pub(super) fn run(output: &Path) {
    let dword_single = rounded_integer_cases((1 << 24) + 1, i64::from(i32::MIN));
    // One above the midpoint of two binary32 values. An intermediate binary64
    // conversion would round to the midpoint and then select the wrong binary32.
    let qword_single = rounded_integer_cases((1 << 62) + (1 << 38) + 1, i64::MIN);
    let qword_double = rounded_integer_cases((1 << 53) + 1, i64::MIN);
    let dword_double = [
        (i32::MAX as u64, DEFAULT & !PRECISION, 0),
        (i32::MAX as u64, DEFAULT | (1 << 13), 0),
        (i32::MAX as u64, DEFAULT | (2 << 13), 0),
        (i32::MAX as u64, DEFAULT | (3 << 13), 0),
        (i32::MIN as u64, DEFAULT, 0),
        (0, DEFAULT, 0),
    ];
    let widen = [
        (0x8000_0000, DEFAULT, 0),
        (0x3f80_0001, DEFAULT, 0),
        (0x7f80_0123, DEFAULT, 0),
        (0x7f80_0123, DEFAULT & !INVALID, 19),
        (0x7f80_0123, DEFAULT & !INVALID, 6),
        (1, DEFAULT, 0),
        (0x8000_0001, DEFAULT | DAZ | FTZ, 0),
        (1, DEFAULT & !DENORMAL, 19),
    ];
    const SINGLE_TIE: u64 = 0x3ff0_0000_1000_0000;
    const EXPONENT_OVERFLOW: u64 = 0x47f0_0000_0000_0000;
    const EXACT_SUBNORMAL: u64 = 0x36a0_0000_0000_0000;
    const TINY_ABOVE_TIE: u64 = 0x3690_0000_0000_0001;
    const SNAN: u64 = 0x7ff0_0000_2000_0000;
    let narrow = [
        (SINGLE_TIE, DEFAULT | 4, 0),
        (SINGLE_TIE, DEFAULT | (1 << 13), 0),
        (SINGLE_TIE, DEFAULT | (2 << 13), 0),
        (SINGLE_TIE, DEFAULT | (3 << 13), 0),
        (SNAN, DEFAULT, 0),
        (SNAN, DEFAULT & !INVALID, 19),
        (1, DEFAULT, 0),
        (0x8000_0000_0000_0001, DEFAULT | DAZ, 0),
        (1, DEFAULT & !DENORMAL, 19),
        (EXACT_SUBNORMAL, DEFAULT, 0),
        (EXACT_SUBNORMAL, DEFAULT & !UNDERFLOW, 19),
        (EXPONENT_OVERFLOW, DEFAULT, 0),
        (EXPONENT_OVERFLOW, DEFAULT & !OVERFLOW, 19),
        (TINY_ABOVE_TIE, DEFAULT, 0),
        (TINY_ABOVE_TIE, DEFAULT | FTZ, 0),
    ];
    let forms = [
        (
            "i32-f32",
            4,
            &[0xf3, 0x0f, 0x2a, 0x07][..],
            &[0xc5, 0xf2, 0x2a, 0x07][..],
            &dword_single[..],
        ),
        (
            "i64-f32",
            8,
            &[0xf3, 0x48, 0x0f, 0x2a, 0x07],
            &[0xc4, 0xe1, 0xf2, 0x2a, 0x07],
            &qword_single,
        ),
        (
            "i32-f64",
            4,
            &[0xf2, 0x0f, 0x2a, 0x07],
            &[0xc5, 0xf3, 0x2a, 0x07],
            &dword_double,
        ),
        (
            "i64-f64",
            8,
            &[0xf2, 0x48, 0x0f, 0x2a, 0x07],
            &[0xc4, 0xe1, 0xf3, 0x2a, 0x07],
            &qword_double,
        ),
        (
            "f32-f64",
            4,
            &[0xf3, 0x0f, 0x5a, 0x07],
            &[0xc5, 0xf2, 0x5a, 0x07],
            &widen,
        ),
        (
            "f64-f32",
            8,
            &[0xf2, 0x0f, 0x5a, 0x07],
            &[0xc5, 0xf3, 0x5a, 0x07],
            &narrow,
        ),
    ];
    let mut file = OpenOptions::new()
        .create_new(true)
        .write(true)
        .open(output)
        .unwrap();
    let mut case = 0;
    for (kind, size, legacy, vex, profiles) in forms {
        for (encoding, code) in [("legacy", legacy), ("vex", vex)] {
            let form = format!("{encoding}-{kind}");
            for &(bits, controls, fault) in profiles {
                let bytes = bits.to_le_bytes();
                let profile = Profile { controls, fault };
                let ram = observe(code, &bytes, size, 3, profile, false, false);
                for cold in [false, true] {
                    let device = observe(code, &bytes, size, 3, profile, true, cold);
                    assert_eq!(
                        device, ram,
                        "{form} {bits:#018x} MXCSR={controls:#06x} fault={fault} cold={cold}"
                    );
                    record(
                        &mut file,
                        case,
                        ("scalar-vector-convert", &form),
                        false,
                        profile,
                        cold,
                        &device,
                    );
                    case += 1;
                }
            }
        }
    }
    assert_eq!(case, 212);
    println!("{{\"cases\":{case},\"failed\":0,\"guest_execution_performed\":true}}");
}
