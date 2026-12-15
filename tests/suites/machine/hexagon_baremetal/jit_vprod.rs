//! V69 HVX chapter 6, assembled with LLVM 22.1.8. Include reversed
//! output pairs and inputs which overlap the same physical registers.
use super::*;

fn cases(
    word: u32,
    mut setup: impl FnMut(&mut HexagonRegisters, u32),
    mut check: impl FnMut(&HexagonRegisters, &HexagonRegisters),
) {
    for endian in [Endianness::Little, Endianness::Big] {
        for level in [O0, O1, O2] {
            let (_, ram, initial) = machine(word, 0, 0x1000, endian);
            let mut cpu = HexagonVcpu::new(0, ram, V69, endian);
            for seed in 0..8 {
                let mut before = state(initial.clone(), seed);
                before.v[30][0] = 0x8000_0000;
                before.v[31][0] = 0x8000_ffff;
                before.v[30][31] = 0x7fff_ffff;
                before.v[31][31] = 0xffff_8000;
                setup(&mut before, seed);
                cpu.set_state(&CpuState::hexagon(before.clone())).unwrap();
                assert!(cpu.step_jit(level).unwrap().is_none());
                let after = regs(&cpu);
                check(&before, &after);
                assert_eq!(before.usr(), after.usr());
                assert_eq!(before.q, after.q);
                assert_eq!(&after.v[..30], &before.v[..30]);
                assert_eq!(after.pc(), 0x1004);
            }
            native(&cpu, 8);
        }
    }
}

#[test]
fn split_word_multiply_and_accumulate_keep_the_correct_sixteen_bits() {
    // v30:31=vmpye(v30.w,v31.uh) and v30:31+=vmpyo(v30.w,v31.h).
    for (word, odd) in [(0x1ebf_dedf, false), (0x1c3f_fe7f, true)] {
        cases(
            word,
            |_, _| {},
            |before, after| {
                for i in 0..32 {
                    let x = i128::from(before.v[30][i] as i32);
                    let y = before.v[31][i];
                    let expected = if odd {
                        let p = x * i128::from((y >> 16) as i16) + x;
                        (p << 16) | i128::from(y >> 16)
                    } else {
                        (x * i128::from(y as u16)) << 16
                    };
                    let pair = u64::from(after.v[31][i]) | (u64::from(after.v[30][i]) << 32);
                    assert_eq!(pair, expected as u64);
                }
            },
        );
    }
}

#[test]
fn odd_product_rounding_includes_the_old_accumulator_before_saturation() {
    // v31.w+=vmpyo(v30.w,v31.h):<<1:rnd:sat:shift
    cases(
        0x1c3f_feff,
        |s, _| {
            s.v[30][1..6].copy_from_slice(&[0; 5]);
            s.v[31][1..6].copy_from_slice(&[
                (-16385i32) as u32,
                (-16384i32) as u32,
                (-16383i32) as u32,
                16383,
                16384,
            ]);
        },
        |before, after| {
            for i in 0..32 {
                let a = i64::from(before.v[30][i] as i32);
                let b = i64::from(before.v[31][i] as i32);
                let numerator = a * (b >> 16) + b;
                let rounded = (numerator + 0x4000).div_euclid(0x8000);
                let expected = rounded.clamp(i64::from(i32::MIN), i64::from(i32::MAX));
                assert_eq!(after.v[31][i], expected as u32);
            }
        },
    );
}

#[test]
fn coefficient_index_uses_both_high_bits_of_each_halfword() {
    // v31.h = vmpa(v31.h,v30.h,r7:6.h):sat and the unsigned vmps.
    for (word, signed) in [(0x1986_fe9f, true), (0x1986_fedf, false)] {
        cases(
            word,
            |s, _| {
                s.r[6] = 0x7fff_8000;
                s.r[7] = 0xffff_4000;
                s.v[30][..4].copy_from_slice(&[0x4000_0000, 0xc000_8000, 0x7fff_3fff, 0xffff_bfff]);
            },
            |before, after| {
                for i in 0..64 {
                    let half = |r: usize| (before.v[r][i / 2] >> (16 * (i % 2))) as u16;
                    let x = i64::from(half(31) as i16);
                    let u = half(30);
                    let coefficient = [0x8000u16, 0x7fff, 0x4000, 0xffff][usize::from(u >> 14)];
                    let sum = if signed {
                        x * i64::from(u as i16) * 2 + i64::from(coefficient as i16) * 32768
                    } else {
                        x * i64::from(u) - i64::from(coefficient) * 32768
                    };
                    let expected = (sum >> 16).clamp(-32768, 32767);
                    assert_eq!(
                        (after.v[31][i / 2] >> (16 * (i % 2))) as u16,
                        expected as u16
                    );
                }
            },
        );
    }
}

#[test]
fn mixed_width_reductions_and_saturation_respect_each_source_boundary() {
    // v31.w+=vmpyi(v31.w,r7.b)
    cases(
        0x1947_ff5f,
        |s, _| s.r[7] = 0x80ff_017f,
        |before, after| {
            for i in 0..32 {
                let x = before.v[31][i];
                let y = before.r[7].to_le_bytes()[i % 4] as i8 as u32;
                assert_eq!(after.v[31][i], x.wrapping_add(x.wrapping_mul(y)));
            }
        },
    );
    // v31.w+=vdmpy(v30.h,r7.h):sat
    cases(
        0x1927_fe7f,
        |s, _| {
            s.r[7] = 0x8000_8000;
            s.v[30][1..4].copy_from_slice(&[0x8000_8000, 0x8000_8000, 0x7fff_7fff]);
            s.v[31][1..4].copy_from_slice(&[0, u32::MAX, 0x8000_0000]);
        },
        |before, after| {
            for i in 0..32 {
                let word = before.v[30][i];
                let sum = i64::from(word as i16) + i64::from((word >> 16) as i16);
                let full = i64::from(before.v[31][i] as i32) - sum * 32768;
                assert_eq!(
                    after.v[31][i],
                    full.clamp(i64::from(i32::MIN), i64::from(i32::MAX)) as u32
                );
            }
        },
    );
}

#[test]
fn matrix_phases_sign_extend_ten_bit_coefficients_before_multiplication() {
    // v30:31.w+=v6mpy(v31:30.ub,v29:28.b,#phase):h/:v. With equal
    // coefficients and bytes, count the three or six products per word.
    for base in [0x1f3c_fe1fu32, 0x1f3c_fe9f] {
        for phase in 0..4 {
            cases(
                base | phase << 5,
                |s, seed| {
                    let c = [-512i32, -257, -256, -1, 0, 255, 256, 511][seed as usize];
                    let field = c as u32 & 0x3ff;
                    let packed =
                        (field & 255) * 0x010101 | (((field >> 8) * 0x15) << 24) | 0xc000_0000;
                    for r in [28, 29] {
                        s.v[r].fill(packed);
                    }
                    for r in [30, 31] {
                        s.v[r].fill(0xffff_ffff);
                    }
                },
                |before, after| {
                    let bits = before.v[28][0];
                    let c = (((bits & 255) | ((bits >> 16) & 0x300)) << 22) as i32 >> 22;
                    let n = if phase % 2 == 0 { 3 } else { 6 };
                    assert_eq!(after.v[31], [(255 * c * n - 1) as u32; 32]);
                    assert_eq!(after.v[30], [(255 * c * (9 - n) - 1) as u32; 32]);
                },
            );
        }
    }
}
