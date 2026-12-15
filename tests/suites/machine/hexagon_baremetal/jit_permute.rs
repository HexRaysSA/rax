//! LLVM 22.1.8 encodings. Derive results with byte indices from the V69
//! HVX manual, independently of the compiler's eight-byte loop boundaries.
use super::*;

type Bytes128 = [u8; 128];

fn bytes(v: &[u32; 32]) -> Bytes128 {
    std::array::from_fn(|i| v[i / 4].to_le_bytes()[i % 4])
}

fn words(v: &Bytes128) -> [u32; 32] {
    std::array::from_fn(|i| u32::from_le_bytes(v[4 * i..4 * i + 4].try_into().unwrap()))
}

fn check(
    word: u32,
    cases: u32,
    mut setup: impl FnMut(&mut HexagonRegisters, u32),
    mut expected: impl FnMut(&mut HexagonRegisters),
) {
    for endian in [Endianness::Little, Endianness::Big] {
        for level in [O0, O1, O2] {
            let (_, ram, initial) = machine(word, 0, 0x1000, endian);
            let mut cpu = HexagonVcpu::new(0, ram, V69, endian);
            for case in 0..cases {
                let mut reference = state(initial.clone(), case);
                reference.r[5] = case | 0xffff_ff00;
                setup(&mut reference, case);
                cpu.set_state(&CpuState::hexagon(reference.clone()))
                    .unwrap();
                assert!(cpu.step_jit(level).unwrap().is_none());
                let actual = regs(&cpu);
                expected(&mut reference);
                let label = format!("{word:08x} {level:?} {endian:?} case {case}");
                for i in 0..32 {
                    assert_eq!(actual.v[i], reference.v[i], "{label} V{i}");
                }
                assert_eq!(actual.r, reference.r, "{label}");
                assert_eq!(actual.q, reference.q, "{label}");
                assert_eq!(actual.p, reference.p, "{label}");
                assert_eq!(actual.usr(), reference.usr(), "{label}");
                assert_eq!(actual.pc(), 0x1004, "{label}");
            }
            native(&cpu, u64::from(cases));
        }
    }
}

#[test]
fn align_and_extract_cover_every_byte_offset_and_scalar_alias() {
    for (word, left) in [(0x1bf5_df1f, false), (0x1bf5_df3f, true)] {
        check(
            word,
            256,
            |_, _| {},
            |r| {
                let lo = bytes(&r.v[30]);
                let hi = bytes(&r.v[31]);
                let shift = r.r[5] as usize % 128;
                let start = if left { 128 - shift } else { shift };
                let concatenated = [lo, hi].concat();
                r.v[31] = words(concatenated[start..start + 128].try_into().unwrap());
            },
        );
    }
    // R5=vextract(V31,R5) ignores the bottom two and all high bits.
    check(
        0x9205_df25,
        256,
        |_, _| {},
        |r| r.r[5] = r.v[31][(r.r[5] as usize % 128) / 4],
    );
    check(0x19a5_e03f, 8, |_, _| {}, |r| r.v[31][0] = r.r[5]);
    check(
        0x1965_de3e,
        128,
        |_, _| {},
        |r| {
            let mut v = bytes(&r.v[30]);
            v.rotate_left(r.r[5] as usize % 128);
            r.v[30] = words(&v);
        },
    );
    check(
        0x1a9e_ffff,
        32,
        |r, n| r.v[30] = std::array::from_fn(|i| u32::MAX - n - i as u32),
        |r| {
            for i in 0..32 {
                r.v[31][i] = r.v[31][i].rotate_right(r.v[30][i]);
            }
        },
    );
}

#[test]
fn shuffle_and_deal_transpose_the_vector_select_bit() {
    for (word, deal, reversed) in [
        (0x19e5_ff3e, false, false), // vshuff(V31,V30,R5)
        (0x19e5_ff5e, true, false),
        (0x1bf5_ff7f, false, true), // V30:31=vshuff(V31,V30,R5)
        (0x1bf5_ff9f, true, true),
    ] {
        check(
            word,
            128,
            |_, _| {},
            |r| {
                let input = [bytes(&r.v[30]), bytes(&r.v[31])].concat();
                let mut output = [[0u8; 128]; 2];
                // Exchanging hi[k] and lo[k+stride] transposes the vector
                // selection bit with one position bit in a 256-byte array.
                for (source, &value) in input.iter().enumerate() {
                    let mut dest = source;
                    for i in 0..7 {
                        let bit = if deal { 6 - i } else { i };
                        if r.r[5] >> bit & 1 != 0 && (dest >> 7 ^ dest >> bit) & 1 != 0 {
                            dest ^= 128 | (1 << bit);
                        }
                    }
                    output[dest / 128][dest % 128] = value;
                }
                r.v[30] = words(&output[usize::from(reversed)]);
                r.v[31] = words(&output[usize::from(!reversed)]);
            },
        );
    }
}

#[test]
fn delta_traces_each_output_backwards_through_its_control_bytes() {
    for (word, ascending) in [(0x1f3e_df3f, false), (0x1f3e_df7f, true)] {
        check(
            word,
            32,
            |r, n| {
                r.v[31] = words(&std::array::from_fn(|k| k as u8));
                if n < 8 {
                    r.v[30] = [0x0101_0101 << n; 32];
                }
                if n == 8 {
                    r.v[30] = [u32::MAX; 32];
                }
            },
            |r| {
                let controls = bytes(&r.v[30]);
                let result = std::array::from_fn(|mut k| {
                    for i in 0..7 {
                        let bit = if ascending { 6 - i } else { i };
                        k ^= usize::from(controls[k] & (1 << bit));
                    }
                    k as u8
                });
                r.v[31] = words(&result);
            },
        );
    }
}

#[test]
fn lookup_banks_cover_all_indices_and_overlapping_accumulators() {
    // V31.b=vlut32(V30.b,V31.b,R5) and V30:31.h=vlut16(V30.b,V31.h,R5).
    // Visit every selector twice, once per 128-byte half of the index space.
    for (word, half, nomatch, acc) in [
        (0x1bfd_fe3f, false, false, false),
        (0x18fd_de7f, false, true, false),
        (0x1bfd_febf, false, false, true),
        (0x1bfd_fedf, true, false, false),
        (0x18fd_de9f, true, true, false),
        (0x1bfd_feff, true, false, true),
    ] {
        check(
            word,
            32,
            |r, n| {
                r.v[30] = words(&std::array::from_fn(|i| (n as u8 / 16) * 128 + i as u8));
                r.v[31] = words(&std::array::from_fn(|i| (i as u8).wrapping_mul(173) ^ 0x91));
            },
            |r| {
                let indices = bytes(&r.v[30]);
                let table = bytes(&r.v[31]);
                let width = if half { 2 } else { 1 };
                let rows = 32 / width;
                let selector = r.r[5] as usize % (256 / rows);
                let first = [0, 64, width, 64 + width][selector % 4];
                let mut out = if acc { [table, indices] } else { [[0; 128]; 2] };
                for (i, &index) in indices.iter().enumerate() {
                    let index = usize::from(index);
                    if nomatch || index / rows == selector {
                        let source = first + (index % rows) * width * 2;
                        let dest = (i / width) * width;
                        for b in 0..width {
                            out[i % width][dest + b] |= table[source + b];
                        }
                    }
                }
                r.v[31] = words(&out[0]);
                if half {
                    r.v[30] = words(&out[1]);
                }
            },
        );
    }
    // V31.h=vlut4(V31.uh,R3:2.h). All four signs and selector bits.
    check(
        0x1962_df9f,
        8,
        |r, _| {
            r.r[2] = 0xffff_0001;
            r.r[3] = 0x1234_8000;
            r.v[31][0] = 0x4000_3fff;
            r.v[31][31] = 0xffff_8000;
        },
        |r| {
            let table = [1, 0xffff, 0x8000, 0x1234];
            for w in &mut r.v[31] {
                *w = table[(*w as usize >> 14) & 3] | table[*w as usize >> 30] << 16;
            }
        },
    );
}

#[test]
fn fixed_permutations_preserve_lanes_at_quarter_and_half_boundaries() {
    for (word, width, deal) in [
        (0x1e00_dfff, 1, true),
        (0x1e02_df1f, 1, false),
        (0x1e00_dfdf, 2, true),
        (0x1e01_dfff, 2, false),
    ] {
        check(
            word,
            8,
            |_, _| {},
            |r| {
                let input = bytes(&r.v[31]);
                let mut output = [0; 128];
                for i in 0..128 {
                    let split = (i / width % 2) * 64 + i / (2 * width) * width + i % width;
                    if deal {
                        output[split] = input[i];
                    } else {
                        output[i] = input[split];
                    }
                }
                r.v[31] = words(&output);
            },
        );
    }
    check(
        0x1f3e_dfff,
        8,
        |_, _| {},
        |r| {
            let src = [bytes(&r.v[30]), bytes(&r.v[31])];
            r.v[31] = words(&std::array::from_fn(|i| {
                src[i / 64][4 * (i % 32) + 2 * (i / 32 % 2)]
            }));
        },
    );
    check(
        0x1ebe_ff5f,
        8,
        |_, _| {},
        |r| {
            let mut hi = bytes(&r.v[31]);
            let mut lo = bytes(&r.v[30]);
            for i in 0..128 {
                if r.q[2][i / 32] >> (i % 32) & 1 != 0 {
                    std::mem::swap(&mut lo[i], &mut hi[i]);
                }
            }
            // V30:31 is a reversed output pair.
            r.v[31] = words(&lo);
            r.v[30] = words(&hi);
        },
    );
}
