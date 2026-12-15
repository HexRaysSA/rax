//! LLVM 22.1.8 raw V69 encodings. Each expected result uses the original
//! register file, including for a source inside a reversed result pair.
use super::*;

fn verify(word: u32, mut expected: impl FnMut(&HexagonRegisters, &mut [[u32; 32]; 32])) {
    for endian in [Endianness::Little, Endianness::Big] {
        for level in [O0, O1, O2] {
            let (_, ram, initial) = machine(word, 0, 0x1000, endian);
            let mut cpu = HexagonVcpu::new(0, ram, V69, endian);
            for seed in 0..8 {
                let mut before = state(initial.clone(), seed);
                before.r[7] = 0x7fff_8000;
                before.v[1][0] = 0x8000_8000;
                before.v[30][0] = 0x8000_0000;
                before.v[31][0] = 0x8000_8000;
                before.v[31][31] = 0x7fff_ffff;
                let mut vectors = before.v;
                expected(&before, &mut vectors);
                cpu.set_state(&CpuState::hexagon(before.clone())).unwrap();
                assert!(cpu.step_jit(level).unwrap().is_none());
                let actual = regs(&cpu);
                assert_eq!(actual.v, vectors, "{level:?} {word:08x} seed={seed}");
                assert_eq!(actual.q, before.q);
                assert_eq!(actual.usr(), before.usr());
                assert_eq!(actual.pc(), 0x1004);
            }
            native(&cpu, 8);
        }
    }
}

#[test]
fn unpack_preserves_linear_order_both_sides_of_the_pair_boundary() {
    // v30:31.h = vunpack(v30.b)
    verify(0x1e01_de5f, |before, out| {
        let bytes = before.v[30].map(u32::to_le_bytes).concat();
        for (i, pair) in bytes.chunks_exact(2).enumerate() {
            let low = pair[0] as i8 as u16 as u32;
            let high = pair[1] as i8 as u16 as u32;
            out[31 - i / 32][i % 32] = low | (high << 16);
        }
    });
    // v31:30.w |= vunpacko(v31.h)
    verify(0x1e00_ff3e, |before, out| {
        for i in 0..64 {
            let half = before.v[31][i / 2] >> (16 * (i % 2));
            out[30 + i / 32][i % 32] |= half << 16;
        }
    });
}

#[test]
fn widening_accumulators_read_both_old_halves_before_either_write() {
    // v30:31.h += vmpy(v31.ub,v30.b)
    verify(0x1c1e_ffdf, |before, out| {
        let a = before.v[31].map(u32::to_le_bytes).concat();
        let b = before.v[30].map(u32::to_le_bytes).concat();
        for i in 0..128 {
            let reg = 31 - i % 2;
            let shift = 16 * ((i / 2) % 2);
            let old = (before.v[reg][i / 4] >> shift) as u16;
            let product = i16::from(a[i]) * i16::from(b[i] as i8);
            let sum = old.wrapping_add(product as u16);
            let cell = &mut out[reg][i / 4];
            *cell = (*cell & !(0xffff << shift)) | (u32::from(sum) << shift);
        }
    });
    // v30:31.w += vadd(v30.h,v31.h)
    verify(0x1c3f_fe5f, |before, out| {
        for i in 0..64 {
            let half = |r: usize| (before.v[r][i / 2] >> (16 * (i % 2))) as i16 as i32;
            let result = &mut out[31 - i % 2][i / 2];
            *result = result.wrapping_add((half(30) + half(31)) as u32);
        }
    });
}

#[test]
fn signed_products_saturate_before_extracting_the_high_half() {
    // v1.h = vmpy(v1.h,v1.h):<<1:rnd:sat
    verify(0x1c21_c121, |before, out| {
        for (i, &word) in before.v[1].iter().enumerate() {
            let half = |x: u32| {
                let n = i64::from(x as i16);
                ((2 * n * n + 0x8000).min(i64::from(i32::MAX)) >> 16) as u32
            };
            out[1][i] = half(word) | (half(word >> 16) << 16);
        }
    });
    // v30:31.w += vmpy(v31.h,r7.h):sat
    verify(0x1947_ff1f, |before, out| {
        for i in 0..64 {
            let shift = 16 * (i % 2);
            let x = (before.v[31][i / 2] >> shift) as i16 as i32;
            let y = (before.r[7] >> shift) as i16 as i32;
            let dst = &mut out[31 - i % 2][i / 2];
            *dst = (*dst as i32).saturating_add(x * y) as u32;
        }
    });
    // v31.uw += vmpye(v31.uh,r7.uh)
    verify(0x1987_ff7f, |before, out| {
        for (i, &word) in before.v[31].iter().enumerate() {
            out[31][i] = word.wrapping_add((word & 0xffff) * (before.r[7] & 0xffff));
        }
    });
}
