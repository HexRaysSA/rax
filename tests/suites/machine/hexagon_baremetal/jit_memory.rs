//! Guest memory remains private to the vCPU. Native leaves compute
//! addresses and data, including all effects before and after the access.
use super::*;
use rax::error::{Error, MemoryAccessKind};

#[path = "jit_indexed.rs"]
mod indexed;
#[path = "jit_pairs.rs"]
mod pairs;
#[path = "jit_vmem.rs"]
mod vmem;

fn put(ram: &vm_memory::GuestMemoryMmap, pc: u64, word: u32, endian: Endianness) {
    let bytes = match endian {
        Endianness::Little => word.to_le_bytes(),
        Endianness::Big => word.to_be_bytes(),
    };
    ram.write_slice(&bytes, GuestAddress(pc)).unwrap();
}

#[test]
fn signed_unsigned_and_pair_loads_and_stores_use_the_guest_byte_order() {
    // LLVM 22.1.8: r0=mem{b,ub,h,uh,w}(r1), r5:4=memd(r1),
    // mem{b,h,w}(r1)=r2 and memd(r1)=r3:2.
    for endian in [Endianness::Little, Endianness::Big] {
        let le = endian == Endianness::Little;
        for level in [O0, O1, O2] {
            for (word, expected) in [
                (0x9101_c000, 0xffff_ff81),
                (0x9121_c000, 0x81),
                (0x9141_c000, if le { 0xffff_f081 } else { 0xffff_81f0 }),
                (0x9161_c000, if le { 0xf081 } else { 0x81f0 }),
                (0x9181_c000, if le { 0x4376_f081 } else { 0x81f0_7643 }),
                (
                    0x91c1_c004,
                    if le {
                        0x65ef_abcd_4376_f081u64
                    } else {
                        0x81f0_7643_cdab_ef65
                    },
                ),
            ] {
                let (mut cpu, ram, _) = machine(word, 0x2000, 0x1000, endian);
                ram.write_slice(
                    &[0x81, 0xf0, 0x76, 0x43, 0xcd, 0xab, 0xef, 0x65],
                    GuestAddress(0x2000),
                )
                .unwrap();
                assert!(cpu.step_jit(level).unwrap().is_none());
                let after = regs(&cpu);
                if word == 0x91c1_c004 {
                    assert_eq!(
                        (after.r[4], after.r[5]),
                        (expected as u32, (expected >> 32) as u32)
                    );
                } else {
                    assert_eq!(u64::from(after.r[0]), expected);
                }
                assert_eq!(after.pc(), 0x1004);
                native(&cpu, 1);
            }
            for (word, size) in [
                (0xa101_c200, 1),
                (0xa141_c200, 2),
                (0xa181_c200, 4),
                (0xa1c1_c200, 8),
            ] {
                let (mut cpu, ram, _) = machine(word, 0x2000, 0x1000, endian);
                assert!(cpu.step_jit(level).unwrap().is_none());
                let mut actual = [0; 9];
                ram.read_slice(&mut actual, GuestAddress(0x2000)).unwrap();
                let mut expected = [0xa5; 9];
                expected[..size].copy_from_slice(&0x5566_7788_1122_3344u64.to_le_bytes()[..size]);
                if !le {
                    expected[..size].reverse();
                }
                assert_eq!(actual, expected);
                native(&cpu, 1);
            }
        }
    }
}

#[test]
fn cached_guard_cancels_the_access_writeback_and_pair_result() {
    for level in [O0, O1, O2] {
        for (word, pred, bytes, store) in [
            (0x9b81_e020, 0, 4, false), // if (p0) r0=memw(r1++#4)
            (0x9bc1_e224, 1, 8, false), // if (p1) r5:4=memd(r1++#8)
            (0xab81_e20c, 0, 4, true),  // if (!p0) memw(r1++#4)=r2
        ] {
            let (mut cpu, ram, mut initial) = machine(word, 0x2000, 0x1000, Endianness::Little);
            initial.r[0] = 0xff00_0080;
            initial.r[4] = 0xdead_beef;
            initial.r[5] = 0x1357_2468;
            for (enabled, address) in [
                (true, 0x2000),
                (false, 0x2001),
                (false, 0xf000_0000),
                (false, 0xffff_fff8),
                (true, 0x2008),
            ] {
                initial.p[pred] = if enabled ^ store { 1 } else { 0xfe };
                initial.r[1] = address;
                cpu.set_state(&CpuState::hexagon(initial.clone())).unwrap();
                assert!(cpu.step_jit(level).unwrap().is_none());
                let after = regs(&cpu);
                let mut expected = initial.r;
                if enabled {
                    expected[1] = address + bytes;
                    if store {
                        assert_eq!(
                            ram.read_obj::<u32>(GuestAddress(address.into()))
                                .unwrap()
                                .to_le(),
                            initial.r[2]
                        );
                    } else if bytes == 8 {
                        expected[4..=5].fill(0xa5a5_a5a5);
                    } else {
                        expected[0] = 0xa5a5_a5a5;
                    }
                }
                assert_eq!(after.r, expected, "{word:08x} {level:?}");
            }
            native(&cpu, 5);
        }
    }
}

#[test]
fn wrap_scaled_addresses_forwarded_stores_and_old_reads_execute_in_packet_order() {
    for level in [O0, O1, O2] {
        for word in [0x9181_c020, 0x3a81_e200] {
            // r0=memw(r1+#4) or r0=memw(r1+r2<<#2).
            let (mut cpu, ram, mut initial) =
                machine(word, 0xffff_fffc, 0x1000, Endianness::Little);
            initial.r[2] = 0x4000_0001;
            cpu.set_state(&CpuState::hexagon(initial)).unwrap();
            ram.write_slice(&[1, 2, 3, 4], GuestAddress(0)).unwrap();
            assert!(cpu.step_jit(level).unwrap().is_none());
            assert_eq!(regs(&cpu).r[0], 0x0403_0201);
            native(&cpu, 1);
        }
        let (mut cpu, ram, mut initial) = machine(0xf302_4300, 0x2000, 0x1000, Endianness::Little);
        put(&ram, 0x1004, 0xa1a1_d200, Endianness::Little); // memw(r1)=r0.new
        assert!(cpu.step_jit(level).unwrap().is_none());
        let sum = initial.r[2].wrapping_add(initial.r[3]);
        assert_eq!(regs(&cpu).r[0], sum);
        assert_eq!(
            u32::from_le(ram.read_obj(GuestAddress(0x2000)).unwrap()),
            sum
        );
        put(&ram, 0x1000, 0xf300_4302, Endianness::Little); // r2=add(r0,r3)
        put(&ram, 0x1004, 0x9181_c000, Endianness::Little); // r0=memw(r1)
        initial.r[0] = 27;
        cpu.set_state(&CpuState::hexagon(initial.clone())).unwrap();
        assert!(cpu.step_jit(level).unwrap().is_none());
        let after = regs(&cpu);
        assert_eq!((after.r[0], after.r[2]), (sum, 27 + initial.r[3]));
        assert_eq!(after.pc(), 0x1008);
        native(&cpu, 2);
    }
}

#[test]
fn alignment_and_ram_faults_discard_all_private_results_before_cache_reuse() {
    for level in [O0, O1, O2] {
        for (first, last, access) in [
            (0xf302_4300, 0x9181_c003, MemoryAccessKind::Read),
            (0xf301_4303, 0xa181_c200, MemoryAccessKind::Write),
        ] {
            let (mut cpu, ram, mut initial) = machine(first, 0x4001, 0x1000, Endianness::Little);
            put(&ram, 0x1004, last, Endianness::Little);
            let before = regs(&cpu);
            assert!(
                matches!(cpu.step_jit(level), Err(Error::AlignmentFault { pc: 0x1000, address:0x4001, alignment:4, access:a }) if a==access)
            );
            same(&before, &regs(&cpu));
            initial.r[1] = 0x4000;
            cpu.set_state(&CpuState::hexagon(initial.clone())).unwrap();
            assert!(cpu.step_jit(level).is_err());
            same(&regs(&cpu), &initial);
            assert_eq!(cpu.instruction_count(), 0);
            initial.r[1] = 0x2000;
            cpu.set_state(&CpuState::hexagon(initial)).unwrap();
            assert!(cpu.step_jit(level).unwrap().is_none());
            assert_eq!(cpu.instruction_count(), 1);
            native(&cpu, 1);
            if std::env::var_os("RAX_NO_JIT").is_none() {
                let s = cpu.jit_stats();
                assert_eq!((s.compilations, s.cache_hits, s.fallbacks), (1, 2, 0));
            }
        }
    }
}

#[test]
fn raw_load_overlaps_trap_before_alignment_or_mmio_and_cancel_as_one_slot() {
    for level in [O0, O1, O2] {
        let (mut cpu, ram, mut initial) = machine(0x9b84_e424, 0x2000, 0x1000, Endianness::Little);
        for p2 in [0x01, 0xfe, 0xff, 0x00] {
            initial.p[2] = p2;
            initial.r[4] = if p2 > 1 { 0x2001 } else { 0xf000_0000 };
            cpu.set_state(&CpuState::hexagon(initial.clone())).unwrap();
            let exit = cpu.step_jit(level).unwrap();
            if p2 & 1 == 0 {
                assert!(exit.is_none());
                assert_eq!(regs(&cpu).r, initial.r);
            } else {
                assert!(matches!(exit, Some(VcpuExit::Exception(0x1d))));
                same(&initial, &regs(&cpu));
            }
        }
        native(&cpu, 4);
        put(&ram, 0x1000, 0x0000_4000, Endianness::Little);
        put(&ram, 0x1004, 0x9a80_d000, Endianness::Little);
        cpu.set_state(&CpuState::hexagon(initial.clone())).unwrap();
        assert!(matches!(
            cpu.step_jit(level).unwrap(),
            Some(VcpuExit::Exception(0x1d))
        ));
        same(&initial, &regs(&cpu));
        // The unconditional conflict in the extended packet is detected
        // during common preflight, before native code may execute.
        native(&cpu, 4);
    }
}

#[test]
fn hvm_timer_permits_scalar_words_and_rejects_release_and_byte_sequences() {
    const TIMER: u32 = 0xab00_0000;
    for level in [O0, O1, O2] {
        let (_, ram, mut initial) = machine(0x5480_c008, TIMER, 0x1000, Endianness::Little);
        for (addr, word) in [
            (0x1004, 0xa184_c000), // memw(R4)=R0
            (0x1008, 0x9184_c003), // R3=memw(R4)
            (0x100c, 0xa0a4_c008), // memw_rl(R4):at=R0
            (0x1808, 0x5480_c218), // vmgetregs
            (0x180c, 0x9184_c003),
            (0x1810, 0x90a4_c008), // R9:8=memubh(R4)
        ] {
            put(&ram, addr, word, Endianness::Little);
        }
        let mut cpu = HexagonVcpu::new_hvm(0, ram, V68, Endianness::Little);
        initial.r[0] = 0x1800;
        cpu.set_state(&CpuState::hexagon(initial)).unwrap();
        assert!(cpu.step_insn().unwrap().is_none()); // vmsetvec
        let mut data = regs(&cpu);
        data.r[0] = u32::MAX;
        data.r[4] = TIMER + 8;
        cpu.set_state(&CpuState::hexagon(data)).unwrap();
        for _ in 0..2 {
            assert!(cpu.step_jit(level).unwrap().is_none());
        }
        native(&cpu, 2);
        let mut data = regs(&cpu);
        assert_eq!(data.r[3], 3);
        data.r[0] = 0;
        cpu.set_state(&CpuState::hexagon(data)).unwrap();
        let before = cpu.instruction_count();
        assert!(cpu.step_jit(level).unwrap().is_none());
        assert_eq!(cpu.current_pc(), 0x1808);
        assert_eq!(cpu.instruction_count(), before);
        assert!(cpu.step_insn().unwrap().is_none());
        assert_eq!(&regs(&cpu).r[..4], &[0x100c, 0x23, 0, TIMER + 8]);
        assert!(cpu.step_jit(level).unwrap().is_none());
        assert_eq!(regs(&cpu).r[3], 3);
        let before = cpu.instruction_count();
        assert!(cpu.step_jit(level).unwrap().is_none());
        assert_eq!(cpu.current_pc(), 0x1808);
        assert_eq!(cpu.instruction_count(), before);
        assert!(cpu.step_insn().unwrap().is_none());
        assert_eq!(&regs(&cpu).r[..4], &[0x1810, 0x22, 0, TIMER + 8]);
        native(&cpu, 3);
        if std::env::var_os("RAX_NO_JIT").is_none() {
            assert_eq!(cpu.jit_stats().compilations, 5);
        }
    }
}

#[test]
fn guest_store_replaces_a_cached_load_on_every_revision() {
    for isa in [V4, V5, V55, V60, V62, V65, V66, V67, V68, V69] {
        for endian in [Endianness::Little, Endianness::Big] {
            for level in [O0, O1, O2] {
                let (_, ram, mut entry) = machine(0x9181_c000, 0x2000, 0x1000, endian);
                put(&ram, 0x1004, 0xa181_c200, endian); // memw(R1)=R2
                let mut cpu = HexagonVcpu::new(0, ram, isa, endian);
                cpu.set_state(&CpuState::hexagon(entry.clone())).unwrap();
                assert!(cpu.step_jit(level).unwrap().is_none());
                assert_eq!(regs(&cpu).r[0], 0xa5a5_a5a5);
                entry.set_pc(0x1004);
                entry.r[1] = 0x1000;
                entry.r[2] = 0x7800_c020; // R0=#1
                cpu.set_state(&CpuState::hexagon(entry.clone())).unwrap();
                assert!(cpu.step_jit(level).unwrap().is_none());
                entry.set_pc(0x1000);
                entry.r[1] = 0x2001; // stale code would fault here
                cpu.set_state(&CpuState::hexagon(entry)).unwrap();
                assert!(cpu.step_jit(level).unwrap().is_none());
                assert_eq!(regs(&cpu).r[0], 1);
                native(&cpu, 3);
                if std::env::var_os("RAX_NO_JIT").is_none() {
                    assert_eq!(cpu.jit_stats().replacements, 1);
                }
            }
        }
    }
}

#[test]
fn cached_store_hands_off_once_then_returns_to_native_ram() {
    for level in [O0, O1, O2] {
        let (mut cpu, ram, mut entry) = machine(0xf302_4300, 0x2000, 0x1000, Endianness::Little);
        put(&ram, 0x1004, 0xa1a1_d200, Endianness::Little); // memw(R1)=R0.new
        for address in [0x2000, 0xf000_0000, 0x2004] {
            entry.r[1] = address;
            entry.r[2] = entry.r[2].wrapping_add(1);
            let sum = entry.r[2].wrapping_add(entry.r[3]);
            cpu.set_state(&CpuState::hexagon(entry.clone())).unwrap();
            let exit = cpu.step_jit(level).unwrap();
            if address == 0xf000_0000 {
                let Some(VcpuExit::MmioWrite { addr, data }) = exit else {
                    panic!("missing store")
                };
                assert_eq!(addr, u64::from(address));
                assert_eq!(data, sum.to_le_bytes());
                assert_eq!(cpu.current_pc(), 0x1000);
                assert_eq!(regs(&cpu).r, entry.r);
                assert!(cpu.step_jit(level).unwrap().is_none());
            } else {
                assert!(exit.is_none());
                assert_eq!(
                    u32::from_le(ram.read_obj(GuestAddress(address.into())).unwrap()),
                    sum
                );
            }
            assert_eq!(regs(&cpu).r[0], sum);
            assert_eq!(cpu.current_pc(), 0x1008);
        }
        native(&cpu, 2);
        if std::env::var_os("RAX_NO_JIT").is_none() {
            let stats = cpu.jit_stats();
            assert_eq!(
                (stats.compilations, stats.cache_hits, stats.fallbacks),
                (1, 2, 1)
            );
        }
    }
}

#[test]
fn unpack_load_preserves_byte_order_and_updates_the_base_once() {
    for endian in [Endianness::Little, Endianness::Big] {
        for level in [O0, O1, O2] {
            for (words, base, lo, hi) in [
                (&[0x9a26_c028][..], 0x2002, 0x007f_ff80, 0xdead_beef),
                (&[0x9aa6_c028][..], 0x2004, 0x007f_0080, 0x0001_00ff),
                (&[0x90e6_c008][..], 0x2000, 0x007f_ff80, 0x0001_ffff),
                (
                    &[0x07ff_7fff, 0x9cac_df48][..],
                    0x2000,
                    0x007f_0080,
                    0x0001_00ff,
                ),
            ] {
                let (mut cpu, ram, mut initial) = machine(words[0], 0x2000, 0x1000, endian);
                for (i, &word) in words.iter().enumerate() {
                    put(&ram, 0x1000 + 4 * i as u64, word, endian);
                }
                initial.r[6] = 0x2000;
                initial.r[9] = 0xdead_beef;
                initial.r[12] = 0x8000_2002;
                ram.write_slice(&[0x80, 0x7f, 0xff, 1], GuestAddress(0x2000))
                    .unwrap();
                for jit in [false, true] {
                    cpu.set_state(&CpuState::hexagon(initial.clone())).unwrap();
                    let exit = if jit {
                        cpu.step_jit(level)
                    } else {
                        cpu.step_insn()
                    }
                    .unwrap();
                    assert!(exit.is_none(), "{words:08x?} {exit:?}");
                    let out = regs(&cpu);
                    assert_eq!(
                        (out.r[6], out.r[8], out.r[9]),
                        (base, lo, hi),
                        "{words:08x?}"
                    );
                }
                native(&cpu, 1);
            }
        }
    }
}

#[test]
fn memory_update_uses_both_old_registers_and_obeys_byte_order() {
    // LLVM 22.1.8: R4=#1 or R5=#9 in the same packet as memw(R4)+=R5.
    // The third variant extends a negative byte displacement.
    for endian in [Endianness::Little, Endianness::Big] {
        let bytes = |n: u32| match endian {
            Endianness::Little => n.to_le_bytes(),
            Endianness::Big => n.to_be_bytes(),
        };
        for level in [O0, O1, O2] {
            for (first, last, base, r4, r5) in [
                (0x7800_4024, 0x3e44_c005, 0x2000, 1, 7),
                (0x7800_4125, 0x3e44_c005, 0x2000, 0x2000, 9),
                (0x0fff_7fff, 0x3e44_dc05, 0x2008, 0x2008, 7),
            ] {
                let (mut cpu, ram, mut entry) = machine(first, 0x2000, 0x1000, endian);
                put(&ram, 0x1004, last, endian);
                entry.r[4] = base;
                entry.r[5] = 7;
                cpu.set_state(&CpuState::hexagon(entry)).unwrap();
                ram.write_slice(&bytes(0xffff_fffd), GuestAddress(0x2000))
                    .unwrap();
                assert!(cpu.step_jit(level).unwrap().is_none());
                let out = regs(&cpu);
                assert_eq!((out.r[4], out.r[5]), (r4, r5));
                assert_eq!(cpu.current_pc(), 0x1008);
                let mut data = [0; 8];
                ram.read_slice(&mut data, GuestAddress(0x2000)).unwrap();
                assert_eq!(&data[..4], &bytes(4));
                assert_eq!(&data[4..], &[0xa5; 4]);
                native(&cpu, 1);
            }
        }
    }
}

#[test]
fn memory_update_faults_restore_the_packet_and_leave_a_reusable_cache_entry() {
    for level in [O0, O1, O2] {
        let (mut cpu, ram, mut entry) = machine(0x7800_4125, 0x2000, 0x1000, Endianness::Little);
        put(&ram, 0x1004, 0x3e44_c005, Endianness::Little);
        entry.r[5] = 7;
        for address in [0x4001, 0x4000, 0xf000_0000] {
            entry.r[4] = address;
            cpu.set_state(&CpuState::hexagon(entry.clone())).unwrap();
            let fault = cpu.step_jit(level).unwrap_err();
            match address {
                0x4001 => assert!(
                    matches!(
                        fault,
                        Error::AlignmentFault {
                            pc: 0x1000,
                            address: 0x4001,
                            alignment: 4,
                            access: MemoryAccessKind::Write
                        }
                    ),
                    "{fault:?}"
                ),
                0xf000_0000 => assert!(
                    matches!(fault,Error::Emulator(ref e) if e.contains("memop on MMIO")),
                    "{fault:?}"
                ),
                _ => {}
            }
            same(&regs(&cpu), &entry);
            assert_eq!(cpu.instruction_count(), 0);
            let mut data = [0; 4];
            ram.read_slice(&mut data, GuestAddress(0x2000)).unwrap();
            assert_eq!(data, [0xa5; 4]);
        }
        entry.r[4] = 0x2000;
        cpu.set_state(&CpuState::hexagon(entry)).unwrap();
        assert!(cpu.step_jit(level).unwrap().is_none());
        assert_eq!(regs(&cpu).r[5], 9);
        let mut data = [0; 4];
        ram.read_slice(&mut data, GuestAddress(0x2000)).unwrap();
        assert_eq!(data, [0xac, 0xa5, 0xa5, 0xa5]);
        native(&cpu, 1);
        if std::env::var_os("RAX_NO_JIT").is_none() {
            let s = cpu.jit_stats();
            assert_eq!((s.compilations, s.cache_hits, s.fallbacks), (1, 3, 0));
        }
    }
}

#[test]
fn memory_update_uses_the_timer_bus_byte_order() {
    for endian in [Endianness::Little, Endianness::Big] {
        for level in [O0, O1, O2] {
            let (_, ram, mut entry) = machine(0xa184_c000, 0x2000, 0x1000, endian);
            put(&ram, 0x1004, 0x3f44_c001, endian); // memw(R4)+=#1
            put(&ram, 0x1008, 0x9184_c003, endian); // R3=memw(R4)
            let mut cpu = HexagonVcpu::new_hvm(0, ram, V68, endian);
            entry.r[0] = 0x0100_0000;
            entry.r[4] = 0xab00_0008;
            cpu.set_state(&CpuState::hexagon(entry)).unwrap();
            for _ in 0..3 {
                assert!(cpu.step_jit(level).unwrap().is_none());
            }
            // Only bits 1:0 of the little-endian control word are writable.
            assert_eq!(
                regs(&cpu).r[3],
                if endian == Endianness::Little {
                    1
                } else {
                    0x0100_0000
                }
            );
            native(&cpu, 3);
        }
    }
}
