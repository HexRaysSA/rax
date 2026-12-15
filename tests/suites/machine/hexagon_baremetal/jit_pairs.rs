//! Two ordinary memory slots, including issue order, .new data and
//! the precise frontier before falling back to external device exits.
use super::*;

#[test]
fn paired_memory_observes_each_slot_once_on_every_revision() {
    // LLVM 22 for V68. The last two packets are duplex loads/stores.
    for isa in [V4, V5, V55, V60, V62, V65, V66, V67, V68, V69] {
        for endian in [Endianness::Little, Endianness::Big] {
            for level in [O0, O1, O2] {
                for words in [
                    &[0x9184_4018u32, 0xa1a1_d200][..], // memw(r1)=r24.new
                    &[0x9b84_4038, 0xaba1_d208],        // both bases increment
                    &[0x9184_4018, 0x3f41_c001],        // r24=memw(r4); memw(r1)+=#1
                    &[0xa181_4200, 0xa164_c300],        // overlapping high-half store
                    &[0xa012_0043],                     // memw(r1)=r2; memw(r4)=r3
                    &[0x0016_0047],                     // r6=memw(r1); r7=memw(r4)
                ] {
                    let (_, ram, mut entry) = machine(words[0], 0x2000, 0x1000, endian);
                    for (n, &word) in words.iter().enumerate() {
                        put(&ram, 0x1000 + 4 * n as u64, word, endian);
                    }
                    let mut a = HexagonVcpu::new(0, ram.clone(), isa, endian);
                    let mut b = HexagonVcpu::new(0, ram.clone(), isa, endian);
                    for (i, address) in [0x2000, 0x2008].into_iter().enumerate() {
                        entry.r[4] = address;
                        entry.r[24] = 0x1234_5678;
                        let input: [u8; 16] = std::array::from_fn(|i| (i * 13 + 1) as u8);
                        let mut observed = [0; 16];
                        let mut reference = [0; 16];
                        let run = |cpu: &mut HexagonVcpu, compiled: bool, output: &mut [u8]| {
                            ram.write_slice(&input, GuestAddress(0x2000)).unwrap();
                            cpu.set_state(&CpuState::hexagon(entry.clone())).unwrap();
                            let result = if compiled {
                                cpu.step_jit(level)
                            } else {
                                cpu.step_insn()
                            };
                            assert!(
                                matches!(result, Ok(None)),
                                "{isa:?} {level:?} {words:08x?} {result:?}"
                            );
                            ram.read_slice(output, GuestAddress(0x2000)).unwrap();
                        };
                        run(&mut a, false, &mut reference);
                        run(&mut b, true, &mut observed);
                        same(&regs(&a), &regs(&b));
                        assert_eq!(observed, reference);
                        assert_eq!(b.instruction_count(), i as u64 + 1);
                    }
                    native(&b, 2);
                }
            }
        }
    }
}

#[test]
fn checked_pair_uses_the_second_address_only_when_enabled() {
    // { if (p0) memw(r1)=r2; if (p1) r24=memw(r4) }:mem_noshuf
    for level in [O0, O1, O2] {
        let (mut cpu, ram, mut entry) = machine(0x4081_4200, 0x2000, 0x1000, Endianness::Little);
        put(&ram, 0x1004, 0x4184_c818, Endianness::Little);
        for (i, (left, right, p0, p1)) in [
            (0x2000, 0x2000, 1, 1),
            (0xf000_0000, 0x2000, 0, 1),
            (0x2000, 0xf000_0000, 1, 0),
            (0x2001, 0x2003, 0, 0),
            (0x2000, 0x2001, 1, 1),
            (0x2001, 0x2003, 1, 1),
            (0x2000, 0x2000, 1, 1),
        ]
        .into_iter()
        .enumerate()
        {
            entry.p = [p0, p1, 0, 0];
            entry.r[1] = left;
            entry.r[4] = right;
            entry.r[24] = 0x8888_8888;
            entry.r[2] = 0xaaaa_0000 | i as u32;
            ram.write_obj(0x9876_5432u32.to_le(), GuestAddress(0x2000))
                .unwrap();
            cpu.set_state(&CpuState::hexagon(entry.clone())).unwrap();
            let step = cpu.step_jit(level);
            let value = u32::from_le(ram.read_obj(GuestAddress(0x2000)).unwrap());
            if matches!(i, 4 | 5) {
                let direction = if i == 4 {
                    MemoryAccessKind::Read
                } else {
                    MemoryAccessKind::Write
                };
                assert!(
                    matches!(step,Err(Error::AlignmentFault{address:0x2001,pc:0x1000,alignment:4,access}) if access==direction),
                    "{step:?}"
                );
                same(&regs(&cpu), &entry);
                assert_eq!(value, 0x9876_5432);
                assert_eq!(cpu.instruction_count(), 4);
            } else {
                assert!(matches!(step, Ok(None)), "{i} {step:?}");
                let after = if p0 == 1 { entry.r[2] } else { 0x9876_5432 };
                assert_eq!(value, after);
                assert_eq!(regs(&cpu).r[24], if p1 == 1 { after } else { entry.r[24] });
            }
        }
        native(&cpu, 5);
        if std::env::var_os("RAX_NO_JIT").is_none() {
            let stats = cpu.jit_stats();
            assert_eq!(
                (stats.compilations, stats.cache_hits, stats.fallbacks),
                (1, 6, 0)
            );
        }
    }
}

#[test]
fn second_port_handoff_never_reissues_the_first_slot_or_loses_its_value() {
    // { r24=memw(r4++#4); memw(r1++#4)=r24.new }
    for level in [O0, O1, O2] {
        let (mut cpu, ram, mut entry) = machine(0x9b84_4038, 0x2000, 0x1000, Endianness::Little);
        put(&ram, 0x1004, 0xaba1_d208, Endianness::Little);
        for (i, (src, dst)) in [
            (0x2000, 0x2004),
            (0x2000, 0xf000_0000),
            (0xf000_0004, 0x2004),
            (0xf000_0004, 0xf000_0000),
            (0x2000, 0x2004),
        ]
        .into_iter()
        .enumerate()
        {
            entry.r[4] = src;
            entry.r[1] = dst;
            entry.r[24] = 0xdeaf_beef;
            ram.write_obj(0x1234_5678u32.to_le(), GuestAddress(0x2000))
                .unwrap();
            cpu.set_state(&CpuState::hexagon(entry.clone())).unwrap();
            let mut exit = cpu.step_jit(level).unwrap();
            let value = if src == 0xf000_0004 {
                assert!(matches!(
                    exit,
                    Some(VcpuExit::MmioRead {
                        addr: 0xf000_0004,
                        size: 4
                    })
                ));
                same(&regs(&cpu), &entry);
                cpu.complete_io_in(&0x7654_3210u32.to_le_bytes());
                exit = cpu.step_jit(level).unwrap();
                0x7654_3210u32
            } else {
                0x1234_5678
            };
            if dst == 0xf000_0000 {
                assert!(
                    matches!(exit,Some(VcpuExit::MmioWrite{addr:0xf000_0000,ref data}) if data==&value.to_le_bytes()),
                    "{exit:?}"
                );
                same(&regs(&cpu), &entry);
                // The load is already complete. Resuming must retain that result.
                ram.write_obj(0u32, GuestAddress(0x2000)).unwrap();
                exit = cpu.step_jit(level).unwrap();
            }
            assert!(exit.is_none());
            let after = regs(&cpu);
            assert_eq!(
                (after.r[1], after.r[4], after.r[24]),
                (dst + 4, src + 4, value)
            );
            assert_eq!(
                (cpu.current_pc(), cpu.instruction_count()),
                (0x1008, i as u64 + 1)
            );
            if dst == 0x2004 {
                assert_eq!(
                    u32::from_le(ram.read_obj(GuestAddress(0x2004)).unwrap()),
                    value
                );
            }
        }
        native(&cpu, 2);
        if std::env::var_os("RAX_NO_JIT").is_none() {
            let stats = cpu.jit_stats();
            assert_eq!(
                (stats.compilations, stats.cache_hits, stats.fallbacks),
                (1, 4, 3)
            );
        }
    }
}
