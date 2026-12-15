//! V69 PRM §7.3.2 and V68 p.329. The data access precedes the
//! unsigned stack-limit check, but its saved pair is still speculative.
use super::*;

fn encoded(word: u32, endian: Endianness) -> [u8; 4] {
    match endian {
        Endianness::Little => word.to_le_bytes(),
        Endianness::Big => word.to_be_bytes(),
    }
}

fn enabled() -> bool {
    std::env::var_os("RAX_NO_JIT").is_none()
}

#[test]
fn allocation_checks_the_input_limit_after_staging_the_keyed_pair() {
    // Includes a C16 write, a duplex ALU companion, the maximal frame,
    // a raw non-SP base and an unmodified SP. In every case the store
    // targets 0x2010 - 8 = 0x2008 and leaves both adjacent words alone.
    for endian in [Endianness::Little, Endianness::Big] {
        for level in LEVELS {
            for (words, base, candidate) in [
                (&[ALLOC][..], 29, 0x1ff8u32),
                (&[0x6223_4010, ALLOC][..], 29, 0x1ff8),
                (&[0x6855_3c20][..], 29, 0x1ff8),
                (&[0xa094_c002][..], 20, 0x1ff8),
                (&[0xa09d_c7ff][..], 29, 0xffff_e010),
            ] {
                let (mut cpu, ram, mut initial) = machine(words[0], 0, 0x1000, endian);
                for (i, &word) in words.iter().enumerate() {
                    ram.write_slice(&encoded(word, endian), GuestAddress(0x1000 + 4 * i as u64))
                        .unwrap();
                }
                initial.r[3] = 0;
                initial.r[base] = 0x2010;
                initial.r[30] = FP;
                initial.r[31] = LINK;
                initial.c[17] = KEY;
                for limit in [candidate, candidate + 1, 0x8000_0000, candidate - 1] {
                    initial.c[16] = limit;
                    cpu.set_state(&CpuState::hexagon(initial.clone())).unwrap();
                    ram.write_slice(&[0xa5; 16], GuestAddress(0x2004)).unwrap();
                    let before = cpu.instruction_count();
                    let exit = cpu.step_jit(level).unwrap();
                    let after = regs(&cpu);
                    let mut expected = [0xa5; 16];
                    if candidate < limit {
                        assert!(
                            matches!(exit, Some(VcpuExit::Exception(0x27))),
                            "{words:x?} {level:?} {exit:?}"
                        );
                        assert_eq!(after.r, initial.r);
                        assert_eq!(
                            (after.pc(), after.c[16], cpu.instruction_count()),
                            (0x1000, limit, before)
                        );
                    } else {
                        assert!(exit.is_none(), "{words:x?} {level:?} {exit:?}");
                        assert_eq!(
                            (after.r[base], after.r[30], after.r[31]),
                            (candidate, 0x2008, LINK)
                        );
                        if base != 29 {
                            assert_eq!(after.r[29], initial.r[29]);
                        }
                        assert_eq!(after.c[16], if words.len() == 2 { 0 } else { limit });
                        assert_eq!(cpu.instruction_count(), before + 1);
                        let bytes = match endian {
                            Endianness::Little => SAVED.to_le_bytes(),
                            Endianness::Big => SAVED.to_be_bytes(),
                        };
                        expected[4..12].copy_from_slice(&bytes);
                    }
                    let mut actual = [0; 16];
                    ram.read_slice(&mut actual, GuestAddress(0x2004)).unwrap();
                    assert_eq!(actual, expected, "{words:x?} {level:?} {limit:#x}");
                }
                if enabled() {
                    let stats = cpu.jit_stats();
                    assert_eq!(
                        (stats.native_packets, stats.fallbacks),
                        (4, 0),
                        "{words:x?} {level:?}"
                    );
                }
            }
        }
    }
}

#[test]
fn frame_controls_are_revision_gated_and_mapping_faults_win() {
    for isa in ISAS {
        for level in LEVELS {
            let (_, ram, mut initial) = machine(ALLOC, 0, 0x1000, Endianness::Little);
            let mut cpu = HexagonVcpu::new(0, ram.clone(), isa, Endianness::Little);
            initial.r[30] = FP;
            initial.r[31] = LINK;
            initial.c[16] = u32::MAX;
            initial.c[17] = KEY;
            for base in [0x2009, 0x4008, 0x2010] {
                initial.r[29] = base;
                cpu.set_state(&CpuState::hexagon(initial.clone())).unwrap();
                let result = cpu.step_jit(level);
                match base {
                    0x2009 => assert!(matches!(
                        result,
                        Err(rax::error::Error::AlignmentFault {
                            address: 0x2001,
                            pc: 0x1000,
                            alignment: 8,
                            ..
                        })
                    )),
                    0x4008 => assert!(result.is_err(), "{isa:?} {level:?} {result:?}"),
                    _ if matches!(isa, V4 | V5 | V55 | V60) => {
                        assert!(result.unwrap().is_none());
                        assert_eq!(
                            ram.read_obj::<u64>(GuestAddress(0x2008)).unwrap().to_le(),
                            0x7654_3210_aabb_ccdd
                        );
                        continue;
                    }
                    _ => assert!(matches!(result, Ok(Some(VcpuExit::Exception(0x27))))),
                }
                assert_eq!(regs(&cpu).r, initial.r);
                assert_eq!(regs(&cpu).pc(), 0x1000);
                assert_eq!(
                    ram.read_obj::<u64>(GuestAddress(0x2008)).unwrap(),
                    0xa5a5_a5a5_a5a5_a5a5
                );
            }
            if enabled() {
                let stats = cpu.jit_stats();
                assert_eq!(
                    (stats.native_packets, stats.fallbacks),
                    (1, 0),
                    "{isa:?} {level:?}"
                );
            }
        }
    }
}
