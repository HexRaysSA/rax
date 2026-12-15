//! V69 HVX pp.65, 203 and 242. The manual defines one Q bit per byte.
use super::*;

fn bit(q: &[u32; 4], i: usize) -> bool {
    q[i / 32] & (1 << (i % 32)) != 0
}

#[test]
fn every_mask_length_and_prefix_is_independent_of_the_previous_invocation() {
    for level in [O0, O1, O2] {
        for (setup, second) in [(0x19a5_c047, false), (0x19a5_c04f, true)] {
            let (_, ram, initial) = machine(setup, 0, 0x1000, Endianness::Little);
            for (i, w) in [0x1ec3_e046u32, 0x1ec3_e147, 0x1ec3_e248]
                .into_iter()
                .enumerate()
            {
                ram.write_obj(w.to_le(), GuestAddress(0x1004 + i as u64 * 4))
                    .unwrap();
            }
            let mut cpu = HexagonVcpu::new(0, ram, V69, Endianness::Little);
            let mut runs = 0;
            for n in (0u32..=256).chain([0x8000_0000, 0xffff_ff81, u32::MAX]) {
                let mut before = state(initial.clone(), n & 15);
                before.r[5] = n;
                cpu.set_state(&CpuState::hexagon(before.clone())).unwrap();
                for _ in 0..4 {
                    assert!(cpu.step_jit(level).unwrap().is_none());
                    runs += 1;
                }
                let actual = regs(&cpu);
                let length = if second {
                    1 + (n.wrapping_sub(1) & 127)
                } else {
                    n & 127
                };
                for i in 0..128 {
                    assert_eq!(bit(&actual.q[3], i), i < (length as usize));
                }
                for (reg, width) in [(6, 1), (7, 2), (8, 4)] {
                    let bytes = actual.v[reg].map(u32::to_le_bytes).concat();
                    for (i, lane) in bytes.chunks_exact(width).enumerate() {
                        let mut full = [0; 4];
                        full[..width].copy_from_slice(lane);
                        assert_eq!(
                            u32::from_le_bytes(full),
                            length.min(((i + 1) * width) as u32),
                            "{level:?} second={second} n={n:#x} V{reg}[{i}]"
                        );
                    }
                }
                assert_eq!(actual.usr(), before.usr());
            }
            native(&cpu, runs);
        }
    }
}

#[test]
fn carry_in_uses_one_bit_and_carry_out_fills_the_nibble() {
    for level in [O0, O1, O2] {
        for (word, sub, input, sat) in [
            (0x1cbe_ffff, true, true, false),
            (0x1cbe_ff7f, false, true, false),
            (0x1d9e_ff7f, false, true, true),
            (0x1dbe_ffff, true, false, false),
            (0x1dbe_ff7f, false, false, false),
        ] {
            let (_, ram, initial) = machine(word, 0, 0x1000, Endianness::Little);
            let mut cpu = HexagonVcpu::new(0, ram, V69, Endianness::Little);
            for seed in 0..32 {
                let mut before = state(initial.clone(), seed);
                before.q[3] = [0x1010_1010, 0xefef_efef, 0x1111_1111, 0xeeee_eeee];
                before.v[31][..6].copy_from_slice(&[
                    0,
                    0,
                    0x7fff_ffff,
                    0x8000_0000,
                    u32::MAX,
                    u32::MAX,
                ]);
                before.v[30][..6].copy_from_slice(&[0, 1, 1, u32::MAX, 0, 1]);
                cpu.set_state(&CpuState::hexagon(before.clone())).unwrap();
                assert!(cpu.step_jit(level).unwrap().is_none());
                let actual = regs(&cpu);
                for i in 0..32 {
                    let x = before.v[31][i];
                    let y = before.v[30][i];
                    let cin = if input { bit(&before.q[3], 4 * i) } else { sub };
                    let sum = u64::from(x) + u64::from(if sub { !y } else { y }) + u64::from(cin);
                    let value = if sat {
                        let s = i64::from(x as i32) + i64::from(y as i32) + i64::from(cin);
                        s.clamp(i32::MIN as i64, i32::MAX as i64) as u32
                    } else {
                        sum as u32
                    };
                    assert_eq!(actual.v[31][i], value, "{word:08x} lane {i}");
                    for j in 4 * i..4 * i + 4 {
                        assert_eq!(
                            bit(&actual.q[3], j),
                            if sat {
                                bit(&before.q[3], j)
                            } else {
                                sum >> 32 != 0
                            }
                        );
                    }
                }
                assert_eq!(actual.usr(), before.usr());
            }
            native(&cpu, 32);
        }
    }
}

#[test]
fn partial_word_masks_select_bytes_after_full_width_arithmetic() {
    for level in [O0, O1, O2] {
        for (word, sub) in [(0x1ec1_e14b, false), (0x1ec2_e16b, true)] {
            let (_, ram, initial) = machine(word, 0, 0x1000, Endianness::Little);
            let mut cpu = HexagonVcpu::new(0, ram, V69, Endianness::Little);
            for seed in 0..32 {
                let mut before = state(initial.clone(), seed);
                before.v[11][0] = if sub { 0x1200_0000 } else { 0x12ff_ffff };
                before.v[1][0] = 1;
                before.q[3][0] = 0x1234_5678;
                cpu.set_state(&CpuState::hexagon(before.clone())).unwrap();
                assert!(cpu.step_jit(level).unwrap().is_none());
                let actual = regs(&cpu);
                for i in 0..32 {
                    let x = before.v[11][i];
                    let y = before.v[1][i];
                    let full = if sub {
                        x.wrapping_sub(y)
                    } else {
                        x.wrapping_add(y)
                    };
                    let mut expected = x.to_le_bytes();
                    for b in 0..4 {
                        if bit(&before.q[3], 4 * i + b) != sub {
                            expected[b] = full.to_le_bytes()[b];
                        }
                    }
                    assert_eq!(actual.v[11][i], u32::from_le_bytes(expected));
                }
                assert_eq!(actual.q, before.q);
            }
            native(&cpu, 32);
        }
    }
}

#[test]
fn mux_samples_old_q_even_when_compare_appears_first() {
    for level in [O0, O1, O2] {
        let (_, ram, initial) = machine(0x1f81_4000, 0, 0x1000, Endianness::Little);
        ram.write_obj(0x1ef3_e71fu32.to_le(), GuestAddress(0x1004))
            .unwrap();
        let mut cpu = HexagonVcpu::new(0, ram, V69, Endianness::Little);
        for seed in 0..16 {
            let mut before = state(initial.clone(), seed);
            before.v[1] = before.v[0];
            before.v[7].fill(u32::MAX);
            before.v[19].fill(0);
            cpu.set_state(&CpuState::hexagon(before.clone())).unwrap();
            assert!(cpu.step_jit(level).unwrap().is_none());
            let actual = regs(&cpu);
            assert_eq!(actual.q[0], [u32::MAX; 4]);
            for i in 0..128 {
                let b = actual.v[31][i / 4].to_le_bytes()[i % 4];
                assert_eq!(b, if bit(&before.q[0], i) { 255 } else { 0 });
            }
        }
        native(&cpu, 16);
    }
}
