//! V69 HVX §6.1. Derive counters from byte coordinates in the register
//! file, independently of native cell indexing. V31 supplies the input
//! and can also receive multiple updates in the same 16-byte group.
use super::*;

fn reference(before: &HexagonRegisters, word: u32) -> [[u32; 32]; 32] {
    let count = word & 0x700 == 0;
    let wide = word & 0x400 != 0;
    let sat = !wide && word & 0x100 != 0;
    let filtered = wide && word & 0x200 != 0;
    let masked = word & 0x0002_0000 != 0;
    let mut bins = before.v;
    let input: Vec<_> = before.v[31].iter().flat_map(|w| w.to_le_bytes()).collect();
    for (n, &key) in input.iter().enumerate() {
        if !count && n % 2 != 0 {
            continue;
        }
        if masked && before.q[2][n / 32] >> (n % 32) & 1 == 0 {
            continue;
        }
        if filtered && u32::from(key % 2) != word >> 8 & 1 {
            continue;
        }
        let value = if count { 1 } else { u32::from(input[n + 1]) };
        let reg = usize::from(key / 8);
        let cell = &mut bins[reg][4 * (n / 16) + usize::from(key % 8) / 2];
        if wide {
            *cell = cell.wrapping_add(value);
        } else {
            let shift = 16 * (key % 2);
            let sum = (*cell >> shift & 0xffff) + value;
            let half = if sat { sum.min(0xffff) } else { sum & 0xffff };
            *cell = (*cell & !(0xffff << shift)) | (half << shift);
        }
    }
    bins
}

#[test]
fn histogram_bins_alias_input_wrap_saturate_and_test_the_bucket_byte() {
    // All ten opcode families, both immediate values for each match form.
    for op in [
        0x1e00_e080u32,
        0x1e82_e080,
        0x1e00_e480,
        0x1e82_e480,
        0x1e00_e680,
        0x1e00_e780,
        0x1e82_e680,
        0x1e82_e780,
        0x1e00_e280,
        0x1e82_e280,
        0x1e00_e380,
        0x1e82_e380,
    ] {
        for endian in [Endianness::Little, Endianness::Big] {
            for level in [O0, O1, O2] {
                let (_, ram, initial) = machine(0x1e01_5fdf, 0, 0x1000, endian);
                let bytes = match endian {
                    Endianness::Little => op.to_le_bytes(),
                    Endianness::Big => op.to_be_bytes(),
                };
                ram.write_slice(&bytes, GuestAddress(0x1004)).unwrap();
                let mut cpu = HexagonVcpu::new(0, ram, V69, endian);
                let patterns = [
                    0,
                    u32::MAX,
                    0x5555_5555,
                    0xaaaa_aaaa,
                    0xc001_0001,
                    0x1000_0040,
                ];
                for (i, q) in patterns.into_iter().enumerate() {
                    let mut before = state(initial.clone(), i as u32);
                    before.q[2] = [q; 4];
                    match i {
                        1 => before.v.fill([u32::MAX; 32]),
                        2 | 3 => {
                            before.v.fill([0xffff_fffe; 32]);
                            before.v[31] = [0xff00_ff00; 32];
                        }
                        4 => {
                            before.v[0] = [u32::MAX; 32];
                            before.v[31] = std::array::from_fn(|w| {
                                [0xff01_ff00, 0x01ff_fffe, 0xff07_0108, 0x001f_0000][w % 4]
                            });
                        }
                        _ => {}
                    }
                    cpu.set_state(&CpuState::hexagon(before.clone())).unwrap();
                    assert!(cpu.step_jit(level).unwrap().is_none());
                    let after = regs(&cpu);
                    for (n, bins) in reference(&before, op).into_iter().enumerate() {
                        assert_eq!(after.v[n], bins, "{op:08x} {level:?} Q2={q:08x} V{n}");
                    }
                    assert_eq!(after.q, before.q);
                    assert_eq!(after.r, before.r);
                    assert_eq!(after.p, before.p);
                    assert_eq!(after.usr(), before.usr());
                    assert_eq!(after.pc(), 0x1008);
                }
                native(&cpu, patterns.len() as u64);
            }
        }
    }
}
