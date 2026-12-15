//! LLVM 22.1.8 raw V69 encodings. Expected results are calculated
//! directly from the lane definitions in the V69 HVX manual.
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
                setup(&mut before, seed);
                cpu.set_state(&CpuState::hexagon(before.clone())).unwrap();
                assert!(cpu.step_jit(level).unwrap().is_none());
                let after = regs(&cpu);
                check(&before, &after);
                assert_eq!(before.usr(), after.usr());
                assert_eq!(before.q, after.q);
                assert_eq!(after.pc(), 0x1004);
            }
            native(&cpu, 8);
        }
    }
}

#[test]
fn overlay_uses_only_the_original_low_word_for_all_128_controls() {
    // v30:31.w=vasrinto(v31.w,v30.w), p.210. Both inputs alias outputs.
    cases(
        0x1abe_ffff,
        |s, seed| {
            for (i, w) in s.v[30].iter_mut().enumerate() {
                *w = (*w & !127) | ((seed * 32 + i as u32) & 127);
            }
        },
        |before, after| {
            for i in 0..32 {
                let low = before.v[31][i];
                let n = ((before.v[30][i] << 25) as i32) >> 25;
                // Shift in i128 to preserve the entire range, including -64.
                let rotate = i128::from(low) * 0x1_0000_0001;
                let source = i128::from(low as i32) << 32;
                let shift = |x: i128| if n < 0 { x << -n } else { x >> n };
                let merged = shift(source) | (rotate & shift(i128::from(u32::MAX)));
                assert_eq!(after.v[31][i], merged as u32, "amount {n}");
                assert_eq!(after.v[30][i], (merged >> 32) as u32, "amount {n}");
            }
        },
    );
}

#[test]
fn halfword_variable_shifts_reverse_direction_at_negative_counts() {
    for (word, left) in [(0x1fbf_debf, true), (0x1fbf_de7f, false)] {
        cases(
            word,
            |s, seed| {
                for i in 0..32 {
                    s.v[31][i] = (s.v[31][i] & 0xffe0_ffe0) | (i as u32) | ((31 - i as u32) << 16);
                    s.v[30][i] = [0x8000_ffff, 0x1234_8001, 0x7fff_0001, 0x0000_c000]
                        [(i + seed as usize) % 4];
                }
            },
            |before, after| {
                for i in 0..32 {
                    for pos in [0, 16] {
                        let x = (before.v[30][i] >> pos) as i16 as i32;
                        let raw = (before.v[31][i] >> pos) & 31;
                        let count = if raw < 16 {
                            raw as i32
                        } else {
                            raw as i32 - 32
                        };
                        let distance = if left { count } else { -count };
                        let expected = if distance < 0 {
                            x >> -distance
                        } else {
                            x << distance
                        };
                        assert_eq!((after.v[31][i] >> pos) as u16, expected as u16);
                    }
                }
            },
        );
    }
}

#[test]
fn per_lane_narrowing_uses_distinct_counts_and_both_reversed_inputs() {
    // v31.uh=vasr(v30:31.w,v30.uh):rnd:sat, p.259.
    cases(
        0x1d1e_df3f,
        |s, seed| {
            let edges = [i32::MIN, -32769, -1, 0, 1, 0xffff, 0x10000, i32::MAX];
            for i in 0..32 {
                s.v[31][i] = edges[(i + seed as usize) % 8] as u32;
                let lo = i as u32 & 15;
                s.v[30][i] = (s.v[30][i] & 0xfff0_fff0) | lo | ((15 - lo) << 16);
            }
        },
        |before, after| {
            for i in 0..32 {
                for (reg, pos) in [(31, 0), (30, 16)] {
                    let x = i64::from(before.v[reg][i] as i32);
                    let n = (before.v[30][i] >> pos) & 15;
                    let bias = if n == 0 { 0 } else { 1i64 << (n - 1) };
                    let expected = ((x + bias) >> n).clamp(0, 0xffff);
                    assert_eq!((after.v[31][i] >> pos) as u16, expected as u16);
                }
            }
            assert_eq!(after.v[30], before.v[30]);
        },
    );
}

#[test]
fn pack_and_saturate_concatenate_the_second_source_first() {
    // v31.b=vpacko(v30.h,v31.h)
    cases(
        0x1fff_de3f,
        |_, _| {},
        |before, after| {
            let mut bytes = Vec::new();
            for r in [31, 30] {
                for w in before.v[r] {
                    bytes.extend([(w >> 8) as u8, (w >> 24) as u8]);
                }
            }
            assert_eq!(after.v[31].map(u32::to_le_bytes).concat(), bytes);
        },
    );
    // v30.uh=vpack(v31.w,v30.w):sat
    cases(
        0x1fde_dffe,
        |s, _| {
            s.v[30][..6].copy_from_slice(&[0, 1, 0xffff, 0x10000, 0x8000_0000, u32::MAX]);
        },
        |before, after| {
            for (r, base) in [(30, 0), (31, 16)] {
                for i in 0..32 {
                    let value = (before.v[r][i] as i32).clamp(0, 0xffff);
                    assert_eq!(
                        (after.v[30][base + i / 2] >> (16 * (i % 2))) as u16,
                        value as u16
                    );
                }
            }
        },
    );
}
