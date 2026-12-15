//! Exercise V and Q cells in both scalar byte orders. LLVM 22.1.8 encodings.
use super::*;

#[path = "jit_histograms.rs"]
mod histograms;
#[path = "jit_masks.rs"]
mod masks;
#[path = "jit_permute.rs"]
mod permute;
#[path = "jit_vprod.rs"]
mod products;
#[path = "jit_vshift.rs"]
mod shifts;
#[path = "jit_widen.rs"]
mod widen;

fn state(mut regs: HexagonRegisters, seed: u32) -> HexagonRegisters {
    for (i, dst) in regs.v.iter_mut().flatten().enumerate() {
        *dst = (i as u32 + seed)
            .wrapping_mul(0xda0e_d52d)
            .rotate_right(i as u32 + seed * 7);
    }
    for (i, dst) in regs.q.iter_mut().flatten().enumerate() {
        *dst = (i as u32 + 51 * seed)
            .wrapping_mul(0x728a_f479)
            .rotate_right(seed * 3);
    }
    regs.c[8] = 0x0080_041e;
    regs
}

#[test]
fn vector_and_predicate_loops_reuse_only_their_own_input_ranges() {
    for isa in [V60, V62, V65, V66, V67, V68, V69] {
        for endian in [Endianness::Little, Endianness::Big] {
            for level in [O0, O1, O2] {
                let (_, ram, before) = machine(0x1c42_c100, 0, 0x1000, endian);
                let mut cpu = HexagonVcpu::new(0, ram.clone(), isa, endian);
                for seed in 0..6 {
                    let before = state(before.clone(), seed);
                    cpu.set_state(&CpuState::hexagon(before.clone())).unwrap();
                    for (i, w) in [0x1c42_c100u32, 0x1e83_c117, 0x1e00_df87]
                        .into_iter()
                        .enumerate()
                    {
                        let bytes = match endian {
                            Endianness::Little => w.to_le_bytes(),
                            Endianness::Big => w.to_be_bytes(),
                        };
                        ram.write_slice(&bytes, GuestAddress(0x1000 + i as u64 * 4))
                            .unwrap();
                        assert!(cpu.step_jit(level).unwrap().is_none());
                    }
                    let actual = regs(&cpu);
                    let mut expected = before.v;
                    expected[0] =
                        std::array::from_fn(|i| before.v[1][i].wrapping_add(before.v[2][i]));
                    expected[7] = before.v[31].map(|w| !w);
                    assert_eq!(actual.v, expected);
                    let mut predicates = before.q;
                    predicates[3] = std::array::from_fn(|i| before.q[1][i] & !before.q[2][i]);
                    assert_eq!(actual.q, predicates);
                    assert_eq!(actual.usr(), before.usr());
                    assert_eq!(actual.pc(), 0x100c);
                }
                native(&cpu, 18);
            }
        }
    }
}

#[test]
fn reversed_saturating_pair_reads_both_old_halves_and_preserves_usr() {
    for level in [O0, O1, O2] {
        // V0:1.h = vadd(V1:0.h,V3:2.h):sat
        let (_, ram, before) = machine(0x1c82_c021, 0, 0x1000, Endianness::Little);
        let mut cpu = HexagonVcpu::new(0, ram, V69, Endianness::Little);
        for seed in 0..16 {
            let mut before = state(before.clone(), seed);
            before.v[0][31] = 0x7fff_8000;
            before.v[2][31] = 0x0001_ffff;
            let mut expected = before.v;
            for k in 0..2 {
                expected[1 - k] = std::array::from_fn(|i| {
                    let a = before.v[k][i];
                    let b = before.v[2 + k][i];
                    let lo = (a as i16).saturating_add(b as i16);
                    let hi = ((a >> 16) as i16).saturating_add((b >> 16) as i16);
                    u32::from(lo as u16) | (u32::from(hi as u16) << 16)
                });
            }
            cpu.set_state(&CpuState::hexagon(before.clone())).unwrap();
            assert!(cpu.step_jit(level).unwrap().is_none());
            let actual = regs(&cpu);
            assert_eq!(actual.v, expected);
            assert_eq!(actual.usr(), before.usr());
        }
        native(&cpu, 16);
    }
}

#[test]
fn parallel_and_temporary_hvx_inputs_obey_packet_entry_views() {
    for words in [
        &[0x1c42_4108, 0x1c44_c3e1][..],          // V8=V1+V2, V1=V3-V4
        &[0x1e01_43c1, 0x1c42_c100],              // V1.tmp=V3, V0=V1+V2
        &[0x1c42_4100, 0x1e01_c3c1],              // same inputs in opposite order
        &[0x1ebe_5fff, 0x1c5f_dee2],              // reversed temporary pair on V31
        &[0xf301_4200, 0x1c46_c584],              // scalar and signed saturating vector add
        &[0x7402_4001, 0x7423_4001, 0x1c46_c584], // known conflict denied before entry
        &[0xf201_4200, 0x7404_6005, 0x7423_4005, 0x1c46_c584], // p0.new decided in native code
    ] {
        for level in [O0, O1, O2] {
            let (_, ram, initial) = machine(words[0], 0, 0x1000, Endianness::Little);
            for (i, &w) in words.iter().enumerate() {
                ram.write_obj(w.to_le(), GuestAddress(0x1000 + 4 * i as u64))
                    .unwrap();
            }
            let mut cpu = HexagonVcpu::new(0, ram.clone(), V69, Endianness::Little);
            let mut direct = HexagonVcpu::new(0, ram, V69, Endianness::Little);
            for seed in 0..16 {
                let mut before = state(initial.clone(), seed);
                before.r[1] = seed & 1;
                before.r[2] = 1;
                before.p = [(seed & 1) as u8, ((seed >> 1) & 1) as u8, 0, 0];
                let snapshot = CpuState::hexagon(before.clone());
                cpu.set_state(&snapshot).unwrap();
                direct.set_state(&snapshot).unwrap();
                let exit = cpu.step_jit(level).unwrap();
                assert_eq!(
                    format!("{exit:?}"),
                    format!("{:?}", direct.step_insn().unwrap())
                );
                same(&regs(&direct), &regs(&cpu));
                if words.len() >= 3 && seed & 3 == 3 {
                    assert!(matches!(exit, Some(VcpuExit::Exception(0x1d))));
                    same(&before, &regs(&cpu));
                }
            }
            native(&cpu, if words.len() == 3 { 12 } else { 16 });
        }
    }
}

#[test]
fn conditional_swap_captures_both_sources_and_uses_only_the_predicate_low_bit() {
    for (word, negate) in [
        (0x1a7f_de7e, false),
        (0x1a5f_de7e, true),
        (0x1a7e_df7f, false),
    ] {
        for level in [O0, O1, O2] {
            let (_, ram, initial) = machine(word, 0, 0x1000, Endianness::Little);
            let mut cpu = HexagonVcpu::new(0, ram, V69, Endianness::Little);
            for p in 0..=u8::MAX {
                let mut before = state(initial.clone(), u32::from(p));
                before.p[3] = p;
                cpu.set_state(&CpuState::hexagon(before.clone())).unwrap();
                assert!(cpu.step_jit(level).unwrap().is_none());
                let mut expected = before.v;
                if (p & 1 != 0) != negate {
                    expected.swap(30, 31);
                }
                let actual = regs(&cpu);
                assert_eq!(actual.v, expected, "{word:08x} {level:?} P3={p:#x}");
                assert_eq!(actual.p, before.p);
                assert_eq!(actual.usr(), before.usr());
            }
            native(&cpu, 256);
        }
    }
}

#[test]
fn late_temporary_and_scalar_predicate_changes_preserve_the_cancelled_write() {
    for level in [O0, O1, O2] {
        for (case, packet) in [
            &[0x1a61_4000, 0x1e01_c4c0][..],          // V0.tmp = V4 after combine
            &[0x1e01_44c0, 0x1a66_4500, 0x1a20_c700], // temporary plus complementary writes
            &[0xf201_4203, 0x1a61_c060],              // new P3 is false, old P3 gates combine
        ]
        .into_iter()
        .enumerate()
        {
            let (_, ram, initial) = machine(packet[0], 0, 0x1000, Endianness::Little);
            for (i, &word) in packet.iter().enumerate() {
                ram.write_obj(word.to_le(), GuestAddress(0x1000 + 4 * i as u64))
                    .unwrap();
            }
            let mut cpu = HexagonVcpu::new(0, ram, V69, Endianness::Little);
            for p in [0u8, 1, 0x80, 0xff] {
                let mut before = state(initial.clone(), u32::from(p));
                before.p = [p, 0, 0, p];
                cpu.set_state(&CpuState::hexagon(before.clone())).unwrap();
                assert!(cpu.step_jit(level).unwrap().is_none());
                let mut expected = before.v;
                match (case, p & 1 != 0) {
                    (0, true) => {
                        expected[0] = before.v[1];
                        expected[1] = before.v[4];
                    }
                    (1, true) => {
                        expected[0] = before.v[6];
                        expected[1] = before.v[5];
                    }
                    (1, false) => expected[0] = before.v[7],
                    (2, true) => expected.swap(0, 1),
                    _ => {}
                }
                let actual = regs(&cpu);
                assert_eq!(actual.v, expected, "{packet:08x?} {level:?} P={p:#x}");
                assert_eq!(actual.p[3], if case == 2 { 0 } else { p });
            }
            native(&cpu, 4);
        }
    }
}

#[test]
fn vector_claims_use_old_predicates_even_when_p0_is_replaced() {
    // { P0=cmp.eq(R1,R2); if (P0) V31=V1; if (P1) V31=V2 }
    for level in [O0, O1, O2] {
        let (_, ram, before) = machine(0xf201_4200, 0, 0x1000, Endianness::Little);
        for (i, w) in [0x1a00_411fu32, 0x1a00_c23f].into_iter().enumerate() {
            ram.write_slice(&w.to_le_bytes(), GuestAddress(0x1004 + 4 * i as u64))
                .unwrap();
        }
        let mut cpu = HexagonVcpu::new(0, ram, V69, Endianness::Little);
        let mut retired = 0;
        for (p0, p1, source) in [
            (0x55, 0x80, 1),
            (0x80, 0x81, 2),
            (0x55, 0x81, 31),
            (0xaa, 0xfe, 31),
        ] {
            let mut initial = state(before.clone(), 5);
            initial.r[1] = 7;
            initial.r[2] = if p0 & 1 == 0 { 7 } else { 0 };
            initial.p = [p0, p1, 0, 0];
            cpu.set_state(&CpuState::hexagon(initial.clone())).unwrap();
            let exit = cpu.step_jit(level).unwrap();
            let after = regs(&cpu);
            if p0 & p1 & 1 != 0 {
                assert!(matches!(exit, Some(VcpuExit::Exception(0x1d))));
                assert_eq!(after.p, initial.p);
                assert_eq!(after.pc(), 0x1000);
            } else {
                assert!(exit.is_none(), "{exit:?}");
                assert_eq!(after.p[0], if p0 & 1 == 0 { 255 } else { 0 });
                assert_eq!(after.pc(), 0x100c);
                retired += 1;
            }
            assert_eq!(after.v[31], initial.v[source]);
            native(&cpu, retired);
        }
    }
}
