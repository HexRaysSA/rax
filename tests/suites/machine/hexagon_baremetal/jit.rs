//! Execute the emitted host code through actual packet admission and retirement.
use super::packet_memory::{machine, regs};
use rax::config::{
    Endianness,
    HexagonIsa::{self, *},
};
use rax::isa::hexagon::HexagonVcpu;
use rax::smir::optimize::OptLevel::{self, *};
use rax::vm::vcpu::{CpuState, HexagonRegisters, VCpu, VcpuExit};
use vm_memory::{Bytes, GuestAddress};

#[path = "jit_flow.rs"]
mod flow;
#[path = "jit_memory.rs"]
mod memory;
#[path = "jit_vectors.rs"]
mod vectors;

fn native(cpu: &HexagonVcpu, expected: u64) {
    let count = if std::env::var_os("RAX_NO_JIT").is_some() {
        0
    } else {
        expected
    };
    assert_eq!(
        cpu.jit_stats().native_packets,
        count,
        "{:?}",
        cpu.jit_stats()
    );
}

fn same(a: &HexagonRegisters, b: &HexagonRegisters) {
    assert_eq!(a.r, b.r);
    assert_eq!(a.p, b.p);
    assert_eq!(a.c, b.c);
    assert_eq!(a.v, b.v);
    assert_eq!(a.q, b.q);
}

#[test]
fn arithmetic_runs_natively_on_each_profile_and_single_step_stays_direct() {
    for isa in [V4, V5, V55, V60, V62, V65, V66, V67, V68, V69] {
        for endian in [Endianness::Little, Endianness::Big] {
            for level in [O0, O1, O2] {
                let (_, ram, initial) = machine(0xf301_c200, 0xffff_ffff, 0x1000, endian);
                let mut cpu = HexagonVcpu::new(0, ram, isa, endian);
                cpu.set_state(&CpuState::hexagon(initial.clone())).unwrap();
                assert!(cpu.step_insn().unwrap().is_none());
                let direct = regs(&cpu);
                assert_eq!(direct.r[0], 0x1122_3343);
                native(&cpu, 0);
                cpu.set_state(&CpuState::hexagon(initial)).unwrap();
                assert!(cpu.step_jit(level).unwrap().is_none());
                same(&direct, &regs(&cpu));
                native(&cpu, 1);
            }
        }
    }
}

fn parity(words: &[u32], level: OptLevel, expect_native: bool) {
    let (mut reference, ram, mut initial) = machine(words[0], 0, 0x1000, Endianness::Little);
    for (i, word) in words.iter().enumerate() {
        ram.write_obj(word.to_le(), GuestAddress(0x1000 + 4 * i as u64))
            .unwrap();
    }
    let mut cpu = HexagonVcpu::new(0, ram, V68, Endianness::Little);
    for seed in 0..16u32 {
        for (index, r) in initial.r.iter_mut().enumerate() {
            *r = (seed + index as u32)
                .wrapping_mul(0x9e37_79b9)
                .rotate_right(seed);
        }
        if seed & 1 != 0 {
            initial.r[2] = initial.r[1];
        }
        if seed & 2 != 0 {
            initial.r[3] = initial.r[1];
        }
        initial.p = 0xfdfe_0100u32.rotate_left(seed).to_le_bytes();
        initial.c[8] = 0x0080_0403;
        initial.c[18] = u32::MAX;
        initial.v[7].fill(0xff00_0123);
        initial.q[1].fill(0x8034_bcd1);
        let state = CpuState::hexagon(initial.clone());
        reference.set_state(&state).unwrap();
        cpu.set_state(&state).unwrap();
        let direct = reference.step_insn().unwrap();
        let result = cpu.step_jit(level).unwrap();
        assert_eq!(
            format!("{result:?}"),
            format!("{direct:?}"),
            "{words:08x?} {level:?}"
        );
        if expect_native && std::env::var_os("RAX_NO_JIT").is_none() {
            assert_eq!(
                cpu.jit_stats().native_packets,
                u64::from(seed) + 1,
                "{words:08x?} {level:?} {:?}",
                cpu.jit_stats()
            );
        }
        same(&regs(&reference), &regs(&cpu));
        assert_eq!(reference.instruction_count(), cpu.instruction_count());
    }
    native(&cpu, if expect_native { 16 } else { 0 });
    if expect_native && std::env::var_os("RAX_NO_JIT").is_none() {
        let s = cpu.jit_stats();
        assert_eq!((s.compilations, s.cache_hits, s.fallbacks), (1, 15, 0));
    }
}

#[test]
fn full_packets_preserve_old_and_forwarded_results_and_wrapping_pairs() {
    // LLVM 22.1.8 V68. Include a reversed compare order and a duplex.
    for words in [
        &[0xb001_40a1, 0xf323_4108, 0xf201_4200, 0xfb05_e30a][..],
        &[0xfb05_630a, 0xf201_c200],
        &[0xf201_4200, 0x3a44_3a55],
        &[0x8c09_4348, 0x8c07_4144, 0x2845_2856],
        &[0x0123_5159, 0x7800_c708],
        &[0x0fff_7fbf, 0x6a49_dc00],
        &[0xd306_c8e4],                                        // pair add
        &[0xe508_c904],                                        // signed multiply into a pair
        &[0xf508_c904],                                        // combine
        &[0x8006_e004],                                        // pair arithmetic shift by 32
        &[0xf407_c804],                                        // predicate mux
        &[0x8dc5_cb24],                                        // signed extract
        &[0x8f07_cca4],                                        // insert
        &[0x8124_d5a2],                                        // unsigned pair extract
        &[0xed02_c304],                                        // low multiply
        &[0x7e00_40c4, 0x7e80_c0e4],                           // same GPR, complementary guards
        &[0xf201_4200, 0xf201_4301, 0x7e00_60a4, 0x7e20_e0c4], // dynamic collision
    ] {
        for level in [O0, O1, O2] {
            parity(words, level, true);
        }
    }
}

#[test]
fn no_visible_native_prefix_before_a_data_fault_or_suspended_input() {
    // Duplex { r3=add(r0,#1); r4=memw(r5) }.
    for level in [O0, O1, O2] {
        let (mut cpu, _, mut initial) = machine(0x5103_0054, 0, 0x1000, Endianness::Little);
        initial.r[5] = 0x2001;
        cpu.set_state(&CpuState::hexagon(initial.clone())).unwrap();
        let before = regs(&cpu);
        assert!(cpu.step_jit(level).is_err());
        same(&before, &regs(&cpu));
        assert_eq!(cpu.instruction_count(), 0);

        initial.r[5] = 0xf000_0000;
        cpu.set_state(&CpuState::hexagon(initial.clone())).unwrap();
        for _ in 0..2 {
            assert!(matches!(
                cpu.step_jit(level).unwrap(),
                Some(VcpuExit::MmioRead { size: 4, .. })
            ));
            assert_eq!(regs(&cpu).r[3], initial.r[3]);
            assert_eq!(cpu.instruction_count(), 0);
        }
        cpu.complete_io_in(&0x1234_5678u32.to_le_bytes());
        assert!(cpu.step_jit(level).unwrap().is_none());
        let after = regs(&cpu);
        assert_eq!(
            (after.r[3], after.r[4], cpu.instruction_count()),
            (1, 0x1234_5678, 1)
        );
        native(&cpu, 0);
        if std::env::var_os("RAX_NO_JIT").is_none() {
            // The first invocation reports an alignment fault directly.
            // Only the MMIO request hands off to the resumable CPU.
            let stats = cpu.jit_stats();
            assert_eq!(
                (stats.compilations, stats.cache_hits, stats.fallbacks),
                (1, 1, 1)
            );
        }
    }
}

#[test]
fn patched_second_word_and_level_change_replace_cached_code() {
    let (mut cpu, ram, initial) = machine(0x7800_4220, 0, 0x1000, Endianness::Little);
    let mut visits = 0;
    for (level, word, value) in [
        (O0, 0x7800_dfe1u32, 255),
        (O0, 0x7800_dfc1, 254),
        (O2, 0x7800_dfc1, 254),
    ] {
        ram.write_obj(word.to_le(), GuestAddress(0x1004)).unwrap();
        for _ in 0..2 {
            cpu.set_state(&CpuState::hexagon(initial.clone())).unwrap();
            assert!(cpu.step_jit(level).unwrap().is_none());
            assert_eq!(&regs(&cpu).r[..2], &[17, value]);
            visits += 1;
            native(&cpu, visits);
        }
    }
    if std::env::var_os("RAX_NO_JIT").is_none() {
        let s = cpu.jit_stats();
        assert_eq!((s.compilations, s.replacements, s.cache_hits), (3, 2, 3));
    }
    cpu.clear_jit_cache();
    cpu.set_state(&CpuState::hexagon(initial)).unwrap();
    assert!(cpu.step_jit(O2).unwrap().is_none());
    native(&cpu, 7);
    if std::env::var_os("RAX_NO_JIT").is_none() {
        assert_eq!(cpu.jit_stats().compilations, 4);
    }
}

/// Run `{ r0 = add(r0,#1) }`, the packets of `body` and a jump back to the
/// first one until R0 is 14.
fn count_to_14(endian: Endianness, iterations: u32, body: &[u32]) -> HexagonVcpu {
    let (mut cpu, ram, mut initial) = machine(0xb000_c020, 0, 0x1000, endian);
    // { p0 = cmp.eq(r0,#14) ; if (!p0.new) jump:t .-4 }, with a longer jump
    // over the body, and TRAP0.
    let compare = 0x1070_eefeu32 - 2 * body.len() as u32;
    let code = body.iter().copied().chain([compare, 0x5400_c000]);
    for (address, word) in (0x1004..).step_by(4).zip(code) {
        let bytes = match endian {
            Endianness::Little => word.to_le_bytes(),
            Endianness::Big => word.to_be_bytes(),
        };
        ram.write_slice(&bytes, GuestAddress(address)).unwrap();
    }
    initial.r[0] = 14u32.wrapping_sub(iterations);
    initial.r[5] = 0x3100;
    cpu.set_state(&CpuState::hexagon(initial)).unwrap();
    let before = cpu.instruction_count();
    assert!(matches!(cpu.run().unwrap(), VcpuExit::Shutdown));
    assert_eq!(regs(&cpu).r[0], 14);
    let retired = cpu.instruction_count() - before;
    let is_last = |word: &&u32| matches!(**word >> 14 & 3, 0 | 3);
    let packets = 2 + body.iter().filter(is_last).count() as u32;
    assert_eq!(retired, u64::from(packets * iterations + 1));
    cpu
}

#[test]
fn run_promotes_hot_loops_to_a_region_and_retires_each_packet_once() {
    for endian in [Endianness::Little, Endianness::Big] {
        let cpu = count_to_14(endian, 14, &[]);
        if std::env::var_os("RAX_NO_JIT").is_some() {
            native(&cpu, 0);
            continue;
        }
        let stats = cpu.jit_stats();
        // The region starts on the twelfth visit. RAX_JIT_VERIFY repeats its
        // packets in the interpreter and counts them separately.
        let packets = stats.region_packets + stats.verified_packets;
        assert_eq!((stats.regions, packets), (1, 6), "{endian:?} {stats:?}");
        assert_eq!(stats.region_callouts, 1);
        assert_eq!((stats.compilations, stats.fallbacks), (0, 0));
    }
}

/// A region leaves a write of USR to the vCPU if it changes which packets
/// PKTCOUNT counts, and an instruction beside the write needs the packet
/// transaction. The packet stays between those of the region. Its own code
/// computes the operands.
#[test]
fn run_promotes_hot_packets_that_regions_leave_to_the_vcpu() {
    // { usr = r6 ; r6 = xor(r6,r5) }
    const WRITE: [u32; 2] = [0x6226_4008, 0xf166_c506];
    let cpu = count_to_14(Endianness::Little, 60, &WRITE);
    let regs = regs(&cpu);
    assert_eq!((regs.r[6], regs.c[8] & 0x3100), (0, 0x3100));
    if std::env::var_os("RAX_NO_JIT").is_some() {
        native(&cpu, 0);
        return;
    }
    let stats = cpu.jit_stats();
    // Iterations 12 to 60 of the other two packets, and 48 to 60 of this one.
    let packets = stats.region_packets + stats.verified_packets;
    assert_eq!((stats.regions, packets), (1, 98), "{stats:?}");
    assert_eq!(stats.region_callouts, 50);
    assert_eq!(stats.native_packets - stats.region_packets, 13);
    assert_eq!((stats.compilations, stats.cache_hits), (1, 12));
    // The TRAP0 that ends the machine needs no transaction.
    assert_eq!((stats.fallbacks, stats.short_callouts), (0, 1));
}

/// ICINVA alone in its packet needs neither the transaction nor native code.
#[test]
fn run_executes_a_cache_instruction_between_the_packets_of_a_region() {
    const ICINVA: u32 = 0x56c5_c000; // { icinva(r5) }
    let cpu = count_to_14(Endianness::Little, 60, &[ICINVA]);
    if std::env::var_os("RAX_NO_JIT").is_some() {
        native(&cpu, 0);
        return;
    }
    let stats = cpu.jit_stats();
    let packets = stats.region_packets + stats.verified_packets;
    assert_eq!((stats.regions, packets), (1, 98), "{stats:?}");
    assert_eq!(stats.region_callouts, 50);
    // The last one is the TRAP0 that ends the machine.
    assert_eq!((stats.short_callouts, stats.compilations), (50, 0));
    let verified = match std::env::var_os("RAX_JIT_VERIFY") {
        Some(_) => 50,
        None => 0,
    };
    assert_eq!(stats.verified_callouts, verified);
}

#[test]
fn widening_product_runs_natively_and_trap_keeps_the_same_frontier() {
    for level in [O0, O1, O2] {
        parity(&[0x1c02_c186], level, true);
        parity(&[0x5400_c000], level, false);
    }
}

#[test]
fn duplex_finishes_across_the_end_of_the_guest_address_space() {
    // The full compare precedes a duplex, and the fallthrough is 0x4.
    use std::sync::Arc;
    use vm_memory::GuestMemoryMmap;
    for level in [O0, O1, O2] {
        let ram = Arc::new(
            GuestMemoryMmap::from_ranges(&[
                (GuestAddress(0), 0x1000),
                (GuestAddress(0xffff_f000), 0x1000),
            ])
            .unwrap(),
        );
        ram.write_obj(0xf201_4200u32.to_le(), GuestAddress(0xffff_fffc))
            .unwrap();
        ram.write_obj(0x3a44_3a55u32.to_le(), GuestAddress(0))
            .unwrap();
        let mut initial = HexagonRegisters::default();
        initial.set_pc(0xffff_fffc);
        let mut cpu = HexagonVcpu::new(0, ram.clone(), V68, Endianness::Little);
        cpu.set_state(&CpuState::hexagon(initial.clone())).unwrap();
        assert!(cpu.step_jit(level).unwrap().is_none());
        assert_eq!(regs(&cpu).pc(), 4);
        assert_eq!(regs(&cpu).p[0], 0xff);
        native(&cpu, 1);
        // Keep the first word and remove the final fetch mapping. No
        // new result may be visible on a fault during packet admission.
        let unmapped =
            Arc::new(GuestMemoryMmap::from_ranges(&[(GuestAddress(0xffff_f000), 0x1000)]).unwrap());
        unmapped
            .write_obj(0xf201_4200u32.to_le(), GuestAddress(0xffff_fffc))
            .unwrap();
        let mut cpu = HexagonVcpu::new(0, unmapped, V68, Endianness::Little);
        cpu.set_state(&CpuState::hexagon(initial.clone())).unwrap();
        assert!(cpu.step_jit(level).is_err());
        same(&initial, &regs(&cpu));
        native(&cpu, 0);
    }
}

#[test]
fn hvm_native_retirement_and_save_restore_include_guest_time_once() {
    use rax::vm::snapshot::EmulatorState;
    for level in [O0, O1, O2] {
        let (_, ram, mut initial) = machine(0xf301_c200, 17, 0x1000, Endianness::Little);
        ram.write_obj(0x5480_c118u32.to_le(), GuestAddress(0x1004))
            .unwrap(); // vmgettime
        initial.c[8] = 1 << 11; // PCGME
        let make = || HexagonVcpu::new_hvm(0, ram.clone(), V68, Endianness::Little);
        let mut cpu = make();
        cpu.set_state(&CpuState::hexagon(initial)).unwrap();
        assert!(cpu.step_jit(level).unwrap().is_none());
        native(&cpu, 1);
        let state = cpu.get_state().unwrap();
        let before = regs(&cpu);
        assert_eq!(
            (before.r[0], before.c[14], before.c[18]),
            (0x1122_3355, 6, 1)
        );
        let saved = cpu.capture_backend_context().unwrap().unwrap();
        let mut fresh = make();
        fresh
            .restore_checkpoint_context(&state, &EmulatorState::default(), Some(&saved))
            .unwrap();
        native(&fresh, 0);
        assert!(fresh.step_jit(level).unwrap().is_none());
        let after = regs(&fresh);
        assert_eq!(&after.r[..2], &[6, 0]);
        assert_eq!(after.c[14], 12);
        native(&fresh, 0);
    }
}

#[test]
fn sticky_overflow_publishes_only_on_success_and_uses_packet_old_inputs() {
    for level in [O0, O1, O2] {
        // The coissued USR read occupies slot 3. Only the next packet
        // observes the new bit.
        {
            let words = [0x6a08_4007, 0xf645_c604u32];
            let (mut cpu, ram, mut initial) = machine(words[0], 0, 0x1000, Endianness::Little);
            ram.write_obj(words[1].to_le(), GuestAddress(0x1004))
                .unwrap();
            for (i, (a, b, old, out, new)) in [
                (0x7fff_ffff, 1, 0, 0x7fff_ffff, 1),
                (4, 3, 0, 7, 0),
                (4, 3, 1, 7, 1),
                (0x8000_0000, u32::MAX, 0, 0x8000_0000, 1),
            ]
            .into_iter()
            .enumerate()
            {
                initial.r[5] = a;
                initial.r[6] = b;
                initial.c[8] = 0x0040_0002 | old;
                cpu.set_state(&CpuState::hexagon(initial.clone())).unwrap();
                assert!(cpu.step_jit(level).unwrap().is_none());
                let after = regs(&cpu);
                assert_eq!(after.r[4], out);
                assert_eq!(after.r[7], initial.c[8]);
                assert_eq!(after.c[8], 0x0040_0002 | new);
                native(&cpu, (i + 1) as u64);
            }
        }

        // Reversing the words would displace the slot-3 control transfer.
        let (mut invalid, ram, initial) = machine(0xf645_4604, 1, 0x1000, Endianness::Little);
        ram.write_obj(0x6a08_c007u32.to_le(), GuestAddress(0x1004))
            .unwrap();
        assert!(invalid.step_jit(level).is_err());
        same(&initial, &regs(&invalid));
        native(&invalid, 0);

        // Raw encoding: competing conditional write to R4. Only the
        // comparison result P0.new determines whether it is active.
        let (mut cpu, ram, mut initial) = machine(0xf645_4604, 1, 0x1000, Endianness::Little);
        ram.write_obj(0xf201_4200u32.to_le(), GuestAddress(0x1004))
            .unwrap();
        ram.write_obj(0x7e00_e0a4u32.to_le(), GuestAddress(0x1008))
            .unwrap();
        initial.r[5] = 0x7fff_ffff;
        initial.r[6] = 1;
        initial.r[2] = 1;
        cpu.set_state(&CpuState::hexagon(initial.clone())).unwrap();
        assert!(matches!(
            cpu.step_jit(level).unwrap(),
            Some(VcpuExit::Exception(0x1d))
        ));
        same(&initial, &regs(&cpu));
        native(&cpu, 1);
        initial.r[2] = 0;
        cpu.set_state(&CpuState::hexagon(initial.clone())).unwrap();
        assert!(cpu.step_jit(level).unwrap().is_none());
        assert_eq!(regs(&cpu).c[8], 1);
        native(&cpu, 2);

        // A later misaligned load leaves no partial arithmetic effects.
        ram.write_obj(0x9183_c007u32.to_le(), GuestAddress(0x1004))
            .unwrap();
        initial.r[3] = 0x2001;
        cpu.set_state(&CpuState::hexagon(initial.clone())).unwrap();
        assert!(cpu.step_jit(level).is_err());
        same(&initial, &regs(&cpu));
        native(&cpu, 2);
    }
}

#[test]
fn native_fp_traps_only_after_committing_results_and_sticky_flags() {
    // When the source is a signaling NaN, sfclass does not set FPINVF.
    // It still samples all five accrued flags, including ones from an
    // earlier packet. Integer conversion saturates before the trap.
    for level in [O0, O1, O2] {
        for endian in [Endianness::Little, Endianness::Big] {
            for (word, input, raised, expected) in [
                (0x85e2_c500, 0x7f80_0001, 0, 0x1234),    // p0=sfclass(r2,#5)
                (0xc7e2_c460, 0x7f80_0001, 0x02, 0x1234), // p0=sfcmp.eq(r2,r4)
                (0x8b82_c004, 0x7f80_0000, 0x02, 0x7fff_ffff), // r4=convert_sf2w(r2)
                (0x8b82_c004, 0x3fc0_0000, 0x20, 2),
            ] {
                let (mut cpu, _, mut initial) = machine(word, 0, 0x1000, endian);
                initial.r[2] = input;
                initial.r[4] = 0x1234;
                initial.c[18] = 93;
                for flags in [0, 2, 4, 8, 16, 32] {
                    for enable in 0..32 {
                        let usr = 1 | (1 << 10) | flags | (enable << 25);
                        initial.set_usr(usr);
                        cpu.set_state(&CpuState::hexagon(initial.clone())).unwrap();
                        let exit = cpu.step_jit(level).unwrap();
                        let trap = (flags | raised) & (enable << 1) != 0;
                        if trap {
                            assert!(matches!(exit, Some(VcpuExit::Exception(0xbf))), "{exit:?}");
                        } else {
                            assert!(exit.is_none(), "{exit:?}");
                        }
                        let after = regs(&cpu);
                        assert_eq!(after.pc(), 0x1004);
                        assert_eq!(after.r[4], expected);
                        assert_eq!(after.usr(), usr | raised);
                        assert_eq!(after.c[18], if trap { 93 } else { 94 });
                    }
                }
                native(&cpu, 6 * 32);
            }
        }
    }
}

#[test]
fn native_fp_reads_entry_operands_across_aliases() {
    for level in [O0, O1, O2] {
        for word in [
            0xe8c2_c464, // r5:4=dfmin(r3:2,r5:4)
            0x8822_c022, // r2=convert_ud2sf(r3:2)
            0x8b82_c002, // r2=convert_sf2w(r2)
        ] {
            parity(&[word], level, true);
        }
    }
}

#[test]
fn native_fp_collision_rolls_back_before_an_enabled_postcommit_trap() {
    // r4=convert_sf2w(r2) / p0=cmp.eq(r1,r2) / if(p0.new) r4=#5.
    for level in [O0, O1, O2] {
        let (mut cpu, ram, mut initial) =
            machine(0x8b82_4004, 0x7f80_0001, 0x1000, Endianness::Little);
        ram.write_obj(0xf201_4200u32.to_le(), GuestAddress(0x1004))
            .unwrap();
        ram.write_obj(0x7e00_e0a4u32.to_le(), GuestAddress(0x1008))
            .unwrap();
        initial.r[2] = initial.r[1];
        initial.r[4] = 0x1234;
        initial.set_usr(1 << 25);
        cpu.set_state(&CpuState::hexagon(initial.clone())).unwrap();
        assert!(matches!(
            cpu.step_jit(level).unwrap(),
            Some(VcpuExit::Exception(0x1d))
        ));
        same(&initial, &regs(&cpu));
        native(&cpu, 1);
        initial.r[1] = 0;
        cpu.set_state(&CpuState::hexagon(initial)).unwrap();
        assert!(matches!(
            cpu.step_jit(level).unwrap(),
            Some(VcpuExit::Exception(0xbf))
        ));
        let result = regs(&cpu);
        assert_eq!(result.r[4], u32::MAX);
        assert_eq!(result.usr(), (1 << 25) | 2);
        assert_eq!(result.pc(), 0x100c);
        native(&cpu, 2);
    }
}

#[test]
fn native_fp_rounding_and_enables_cross_packet_boundaries_independently() {
    for level in [O0, O1, O2] {
        let (_, ram, mut before) = machine(0x6224_c008, 0x3f80_0000, 0x1000, Endianness::Little);
        // usr=r4 / r0=sfadd(r1,r2) / isync / r0=sfadd(r1,r2).
        for (i, w) in [0xeb01_c200u32, 0x57c0_c002, 0xeb01_c200]
            .into_iter()
            .enumerate()
        {
            ram.write_obj(w.to_le(), GuestAddress(0x1004 + 4 * i as u64))
                .unwrap();
        }
        before.r[2] = 0x3380_0000;
        before.r[4] = (1 << 29) | (3 << 22);
        for isa in [V5, V55, V60, V62, V65, V66, V67, V68, V69] {
            let mut cpu = HexagonVcpu::new(0, ram.clone(), isa, Endianness::Little);
            cpu.set_state(&CpuState::hexagon(before.clone())).unwrap();
            assert!(cpu.step_jit(level).unwrap().is_none());
            assert!(cpu.step_jit(level).unwrap().is_none());
            assert_eq!(regs(&cpu).r[0], 0x3f80_0001);
            assert_eq!(regs(&cpu).usr(), before.r[4] | 0x20);
            native(&cpu, 2);
            assert!(cpu.step_jit(level).unwrap().is_none());
            assert!(matches!(
                cpu.step_jit(level).unwrap(),
                Some(VcpuExit::Exception(0xbf))
            ));
            assert_eq!(regs(&cpu).pc(), 0x1010);
            native(&cpu, 4);
        }
        let mut v4 = HexagonVcpu::new(0, ram, V4, Endianness::Little);
        before.set_pc(0x1004);
        v4.set_state(&CpuState::hexagon(before.clone())).unwrap();
        assert!(v4.step_jit(level).is_err());
        same(&before, &regs(&v4));
        native(&v4, 0);
    }
}

#[test]
fn native_fp_multiple_results_aliases_and_two_slots() {
    for level in [O0, O1, O2] {
        for words in [
            &[0xeb05_c604][..],          // r4=sfadd(r5,r6)
            &[0xebe1_c281],              // r1,p0=sfrecipa(r1,r2)
            &[0x8be1_c001],              // r1,p0=sfinvsqrta(r1)
            &[0xef61_c2e4],              // r4+=sfmpy(r1,r2,p3):scale
            &[0xef01_c2c4],              // r4+=sfmpy(r1,r2):lib
            &[0xea80_c264],              // r5:4+=dfmpyhh(r1:0,r3:2)
            &[0xeb05_4604, 0xeb01_c200], // two independent SFADD operations
        ] {
            parity(words, level, true);
        }
    }
}
