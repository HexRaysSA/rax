//! LLVM 22 V69 encodings. Expected byte lanes and register visibility
//! are taken from the V69 HVX manual, sections 3.3, 3.6 and 4.2.
use super::*;

#[test]
fn masked_and_cancelled_line_access_uses_entry_predicates_on_each_visit() {
    for endian in [Endianness::Little, Endianness::Big] {
        for level in [O0, O1, O2] {
            for (word, inverse) in [(0x2984_d105, false), (0x2984_d125, true)] {
                // if ([!]Q2) VMEM(R4++#1)=V5
                let (mut cpu, ram, mut entry) = machine(word, 0, 0x1000, endian);
                entry.r[4] = 0x207f;
                entry.v[5] = std::array::from_fn(|i| 0x0302_0100 + i as u32 * 0x0404_0404);
                for (visit, mask) in [
                    0u128,
                    !0,
                    (1 << 127) | (1 << 64) | (1 << 63) | 1,
                    0xaaaa_5555_7fff_8001_5555_aaaa_0001_8000,
                ]
                .into_iter()
                .enumerate()
                {
                    let before = [0x99; 130];
                    ram.write_slice(&before, GuestAddress(0x1fff)).unwrap();
                    entry.q[2] = std::array::from_fn(|i| (mask >> (32 * i)) as u32);
                    cpu.set_state(&CpuState::hexagon(entry.clone())).unwrap();
                    assert!(cpu.step_jit(level).unwrap().is_none());
                    let mut expected = before;
                    for byte in 0..128 {
                        if (mask >> byte & 1 != 0) != inverse {
                            expected[1 + byte] = byte as u8;
                        }
                    }
                    let mut actual = [0; 130];
                    ram.read_slice(&mut actual, GuestAddress(0x1fff)).unwrap();
                    assert_eq!(actual, expected);
                    assert_eq!(regs(&cpu).r[4], 0x20ff);
                    native(&cpu, visit as u64 + 1);
                }
            }

            // if (P1) V6.tmp=VMEM(R4++#1) feeds V5.w=vadd(V6.w,V1.w).
            // A cancelled load must neither translate R4 nor reuse a stale reply.
            let (mut cpu, ram, mut entry) = machine(0x1c41_4605, 0, 0x1000, endian);
            put(&ram, 0x1004, 0x2984_c9c6, endian);
            ram.write_slice(&[0x11; 128], GuestAddress(0x2000)).unwrap();
            entry.v[1] = [2; 32];
            entry.v[6] = [0x3333_3333; 32];
            for (i, p) in [1, 0xfe, 0xff, 0].into_iter().enumerate() {
                let active = p & 1 != 0;
                entry.r[4] = if active { 0x2003 } else { 0xf000_0000 };
                entry.p[1] = p;
                cpu.set_state(&CpuState::hexagon(entry.clone())).unwrap();
                assert!(cpu.step_jit(level).unwrap().is_none());
                let after = regs(&cpu);
                assert_eq!(after.v[6], entry.v[6]);
                assert_eq!(
                    after.v[5],
                    [if active { 0x1111_1113 } else { 0x3333_3335 }; 32]
                );
                assert_eq!(after.r[4], if active { 0x2083 } else { entry.r[4] });
                native(&cpu, i as u64 + 1);
            }
        }
    }
}

#[test]
fn vector_load_to_store_distinguishes_old_tmp_cur_and_new_data() {
    for endian in [Endianness::Little, Endianness::Big] {
        for level in [O0, O1, O2] {
            for (load, store, forward, commit) in [
                (0x2804_4006, 0x2821_c006, false, true),
                (0x2804_4046, 0x2821_c006, true, false),
                (0x2804_4026, 0x2821_c006, true, true),
                (0x2804_4006, 0x2821_c022, true, true),
                (0x2804_4026, 0x2821_c022, true, true),
            ] {
                let (mut cpu, ram, mut entry) = machine(load, 0x2800, 0x1000, endian);
                put(&ram, 0x1004, store, endian);
                entry.r[4] = 0x2000;
                entry.v[6] = [0x7777_7777; 32];
                for (i, dst) in [0x2800, 0x2000].into_iter().enumerate() {
                    entry.r[1] = dst;
                    ram.write_slice(&[0x11; 128], GuestAddress(0x2000)).unwrap();
                    cpu.set_state(&CpuState::hexagon(entry.clone())).unwrap();
                    let step = cpu.step_jit(level);
                    assert!(matches!(step, Ok(None)), "{load:08x} {store:08x} {step:?}");
                    let mut bytes = [0; 128];
                    ram.read_slice(&mut bytes, GuestAddress(dst.into()))
                        .unwrap();
                    assert_eq!(bytes, [if forward { 0x11 } else { 0x77 }; 128]);
                    assert_eq!(
                        regs(&cpu).v[6],
                        [if commit { 0x1111_1111 } else { 0x7777_7777 }; 32]
                    );
                    native(&cpu, i as u64 + 1);
                }
            }
        }
    }
}

#[test]
fn vector_reply_survives_scalar_device_handoff_and_reentry() {
    // V6=VMEM(R4++#1), memw(R1)=R2. The external store follows the
    // load, so the load must run exactly once and retire after the exit.
    for level in [O0, O1, O2] {
        let (mut cpu, ram, mut entry) = machine(0x2904_4106, 0x2100, 0x1000, Endianness::Little);
        put(&ram, 0x1004, 0xa181_c200, Endianness::Little);
        entry.r[4] = 0x2000;
        for (i, addr) in [0x2100, 0xf000_0000, 0x2100].into_iter().enumerate() {
            entry.r[1] = addr;
            ram.write_slice(&[0x11; 128], GuestAddress(0x2000)).unwrap();
            cpu.set_state(&CpuState::hexagon(entry.clone())).unwrap();
            let mut step = cpu.step_jit(level).unwrap();
            if addr == 0xf000_0000 {
                assert!(
                    matches!(step, Some(VcpuExit::MmioWrite {addr:0xf000_0000,ref data}) if data==&entry.r[2].to_le_bytes())
                );
                same(&regs(&cpu), &entry);
                ram.write_slice(&[0x99; 128], GuestAddress(0x2000)).unwrap();
                step = cpu.step_jit(level).unwrap();
            }
            assert!(step.is_none());
            assert_eq!(regs(&cpu).v[6], [0x1111_1111; 32]);
            assert_eq!(regs(&cpu).r[4], 0x2080);
            assert_eq!(cpu.instruction_count(), i as u64 + 1);
        }
        native(&cpu, 2);
    }
}
