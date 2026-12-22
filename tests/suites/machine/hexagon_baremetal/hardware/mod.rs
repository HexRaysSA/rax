//! Monitor-mode transfers use the old GPR and old S file for the whole packet.
use super::packet_memory::{context, function_at, regs};
use rax::config::{Endianness, HexagonIsa};
use rax::isa::hexagon::{HexagonHardware, HexagonPrivilege, HexagonVcpu};
use rax::smir::ir::context::ArchRegState;
use rax::smir::optimize::OptLevel;
use rax::smir::{BlockResult, ExitReason, FlatMemory, SmirInterpreter};
use rax::vm::snapshot::EmulatorState;
use rax::vm::vcpu::{CpuState, HexagonRegisters, VCpu, VcpuExit};
use std::sync::Arc;
use vm_memory::{Bytes, GuestAddress, GuestMemoryMmap};

const LEVELS: [OptLevel; 3] = [OptLevel::O0, OptLevel::O1, OptLevel::O2];
const READ: u32 = 0x6e80_c000;
const WRITE: u32 = 0x6700_c000;

fn image(words: &[u32], endian: Endianness) -> Arc<GuestMemoryMmap> {
    let ram = Arc::new(GuestMemoryMmap::from_ranges(&[(GuestAddress(0), 0x4000)]).unwrap());
    for (i, &word) in words.iter().enumerate() {
        let bytes = match endian {
            Endianness::Little => word.to_le_bytes(),
            Endianness::Big => word.to_be_bytes(),
        };
        ram.write_slice(&bytes, GuestAddress(4 * i as u64)).unwrap();
    }
    ram
}

#[test]
fn reset_and_privilege_are_derived_from_the_saved_ssr() {
    use HexagonIsa::*;
    for (isa, rev) in [
        (V4, 4),
        (V5, 5),
        (V55, 0x55),
        (V60, 0x60),
        (V62, 0x62),
        (V65, 0x65),
        (V66, 0x66),
        (V67, 0x67),
        (V68, 0x68),
        (V69, 0x69),
    ] {
        for endian in [Endianness::Little, Endianness::Big] {
            let words = [
                0x6e86_c001,
                0x6e9d_c002,
                0x6e9b_c003,
                0x6e91_c004,
                0x6705_c006,
                0x6e80_c006,
            ];
            for (flags, mode) in [
                (0, HexagonPrivilege::Monitor),
                (0xb_0000, HexagonPrivilege::Monitor),
                (0x1_0000, HexagonPrivilege::User),
                (0x9_0000, HexagonPrivilege::Guest),
            ] {
                let mut cpu = HexagonVcpu::new_hardware(0, image(&words, endian), isa, endian);
                let mut start = HexagonRegisters::default();
                start.r[5] = flags;
                cpu.set_state(&CpuState::hexagon(start)).unwrap();
                for _ in 0..5 {
                    assert!(cpu.step_insn().unwrap().is_none());
                }
                assert_eq!(&regs(&cpu).r[1..5], &[0x20000, 0x8d00 | rev, 0xde00, 1]);
                assert_eq!(cpu.hardware().unwrap().privilege(), mode);
                let result = cpu.step_insn().unwrap();
                if mode == HexagonPrivilege::Monitor {
                    assert!(result.is_none());
                } else {
                    assert!(result.is_none());
                    assert_eq!(cpu.hardware().unwrap().read(6), flags | 0x2_001b);
                    assert_eq!(cpu.hardware().unwrap().read(3), 20);
                    assert_eq!(cpu.current_pc(), 8);
                    assert_eq!(cpu.instruction_count(), 5);
                }
            }
        }
    }
}

fn traced(words: &[u32], initial: HexagonRegisters) -> (HexagonRegisters, Box<HexagonHardware>) {
    traced_revision(words, initial, HexagonIsa::V68)
}

fn traced_revision(
    words: &[u32],
    initial: HexagonRegisters,
    isa: HexagonIsa,
) -> (HexagonRegisters, Box<HexagonHardware>) {
    let mut last = None;
    for level in LEVELS {
        let mut cpu =
            HexagonVcpu::new_hardware(0, image(words, Endianness::Little), isa, Endianness::Little);
        cpu.set_state(&CpuState::hexagon(initial.clone())).unwrap();
        let mut ctx = context(&initial);
        let ArchRegState::Hexagon(h) = &mut ctx.arch_regs else {
            unreachable!()
        };
        h.hardware = Some(Box::new(HexagonHardware::new(isa)));
        let mut mem = FlatMemory::new(0x4000);
        #[cfg(all(
            feature = "smir-jit",
            any(target_arch = "x86_64", target_arch = "aarch64")
        ))]
        let mut native = {
            let mut n = HexagonVcpu::new_hardware(
                0,
                image(words, Endianness::Little),
                isa,
                Endianness::Little,
            );
            n.set_state(&CpuState::hexagon(initial.clone())).unwrap();
            n
        };
        let mut start = 0;
        for (i, &word) in words.iter().enumerate() {
            if !matches!(word >> 14 & 3, 0 | 3) {
                continue;
            }
            let pc = start as u64 * 4;
            let packet = &words[start..=i];
            let f = function_at(packet, level, isa, pc);
            assert!(
                cpu.step_insn().unwrap().is_none(),
                "{level:?} {pc:x} {packet:x?}"
            );
            let result =
                SmirInterpreter::new().execute_block(&mut ctx, &mut mem, f.entry_block().unwrap());
            assert!(
                matches!(result, BlockResult::Exit(ExitReason::Halt)),
                "{level:?} {pc:x} {result:?}"
            );
            let after = regs(&cpu);
            let ArchRegState::Hexagon(h) = &ctx.arch_regs else {
                unreachable!()
            };
            assert_eq!(h.r, after.r, "{level:?} {pc:x} {packet:x?}");
            assert_eq!(h.p, after.p, "{level:?} {pc:x} {packet:x?}");
            hvx::check_projection(h, &after);
            assert_eq!(&h.dma, cpu.dma(), "{level:?} {pc:x} {packet:x?}");
            assert_eq!(ctx.pc, cpu.current_pc());
            assert_eq!(
                h.hardware.as_deref(),
                cpu.hardware(),
                "{level:?} {pc:x} {packet:x?}"
            );
            #[cfg(all(
                feature = "smir-jit",
                any(target_arch = "x86_64", target_arch = "aarch64")
            ))]
            {
                let was = native.jit_stats().native_packets;
                assert!(native.step_jit(level).unwrap().is_none());
                if std::env::var_os("RAX_NO_JIT").is_none() {
                    assert_eq!(
                        native.jit_stats().native_packets,
                        was + 1,
                        "{level:?} at {pc:x} {packet:x?}"
                    );
                }
                assert_eq!(
                    regs(&native).r,
                    after.r,
                    "{level:?} native {pc:x} {packet:x?}"
                );
                assert_eq!(
                    regs(&native).p,
                    after.p,
                    "{level:?} native predicate {pc:x} {packet:x?}"
                );
                assert_eq!(
                    regs(&native).v,
                    after.v,
                    "{level:?} native vectors {pc:x} {packet:x?}"
                );
                assert_eq!(
                    regs(&native).q,
                    after.q,
                    "{level:?} native vector predicates {pc:x} {packet:x?}"
                );
                assert_eq!(
                    native.dma(),
                    cpu.dma(),
                    "{level:?} native DMA {pc:x} {packet:x?}"
                );
                assert_eq!(
                    native.hardware(),
                    cpu.hardware(),
                    "{level:?} native {pc:x} {packet:x?}"
                );
            }
            start = i + 1;
            last = Some((after, h.hardware.clone().unwrap()));
        }
        assert_eq!(start, words.len());
    }
    last.unwrap()
}

#[test]
fn old_pair_exchange_read_and_write_share_packet_entry() {
    let mut initial = HexagonRegisters::default();
    initial.r[2..6].copy_from_slice(&[0x1122_3344, 0x89ab_cdef, 0xfeed_beef, 0x8765_4321]);
    let (after, hw) = traced(
        &[
            0x6d02_c000, // S1:0=R3:2
            0x6d84_c000, // crswap(R5:4,S1:0)
            0x6502_c000, // crswap(R2,S0)
            0x6523_c000, // crswap(R3,S1)
            0x6f00_c006, // R7:6=S1:0
            0x6702_4000,
            0x7800_c6e2, // S0=R2, R2=#55
            0x6e80_c008, // R8=S0
        ],
        initial,
    );
    assert_eq!(
        &after.r[2..9],
        &[
            55,
            0x8765_4321,
            0x1122_3344,
            0x89ab_cdef,
            0x1122_3344,
            0x89ab_cdef,
            0xfeed_beef
        ]
    );
    assert_eq!(hw.read(0), 0xfeed_beef);
    assert_eq!(hw.read(1), 0x89ab_cdef);
}

#[test]
fn protected_bits_bvs_and_reserved_addresses() {
    let mut initial = HexagonRegisters::default();
    initial.r[2] = u32::MAX;
    initial.r[3] = 0x1234;
    initial.r[4] = 0x5678;
    initial.r[5] = 1 << 22;
    let (after, hw) = traced(
        &[
            0x6702_c01d,
            0x6702_c002,
            0x6702_c003,
            0x6702_c010,
            0x6702_c07f,
            0x6703_c004,
            0x6704_c005,
            0x6e89_c006,
            0x6705_c006,
            0x6e89_c007,
            0x6eff_c009,
        ],
        initial,
    );
    assert_eq!(&after.r[6..8], &[0x1234, 0x5678]);
    assert_eq!(after.r[9], 0);
    assert_eq!(hw.read(29), 0x8d68);
    assert_eq!(hw.read(2), 0x00ff_00ff);
    assert_eq!(hw.read(3), 0xffff_fffc);
    assert_eq!(hw.read(16), 0xffff_ff00);
    assert_eq!(hw.read(127), 0);
    assert_eq!(hw.read(255), 0);
}

#[test]
fn companion_fault_discards_system_write() {
    let words = [0x6702_4000, 0x9183_c004]; // S0=R2, R4=memw(R3)
    let mut initial = HexagonRegisters::default();
    initial.r[2] = 0x7654_3210;
    initial.r[3] = 0x1001;
    let mut cpu = HexagonVcpu::new_hardware(
        0,
        image(&words, Endianness::Little),
        HexagonIsa::V68,
        Endianness::Little,
    );
    for level in LEVELS {
        cpu.set_state(&CpuState::hexagon(initial.clone())).unwrap();
        // Reset has EX set. The misaligned load therefore enters the
        // double-exception vector with the precise load cause in DIAG.
        assert!(cpu.step_insn().unwrap().is_none());
        let hw = cpu.hardware().unwrap();
        assert_eq!(hw.read(0), 0);
        assert_eq!(hw.read(6), 0x2_0003);
        assert_eq!(hw.read(28), 0x20);
        assert_eq!(hw.read(3), 0);
        assert_eq!(cpu.current_pc(), 8);
        assert_eq!(cpu.instruction_count(), 0);
        let mut ctx = context(&initial);
        let ArchRegState::Hexagon(h) = &mut ctx.arch_regs else {
            unreachable!()
        };
        h.hardware = Some(Box::new(HexagonHardware::new(HexagonIsa::V68)));
        let f = function_at(&words, level, HexagonIsa::V68, 0);
        let result = SmirInterpreter::new().execute_block(
            &mut ctx,
            &mut FlatMemory::new(0x4000),
            f.entry_block().unwrap(),
        );
        assert!(matches!(result, BlockResult::Continue(8)), "{result:?}");
        let ArchRegState::Hexagon(h) = &ctx.arch_regs else {
            unreachable!()
        };
        assert_eq!(h.hardware.as_deref(), cpu.hardware());
        assert_eq!(ctx.insn_count, 0);
    }
}

#[test]
fn suspended_io_reconstructs_old_inputs_and_rejects_foreign_or_modified_images() {
    let isa = HexagonIsa::V68;
    for input in [true, false] {
        let io = if input { 0x9184_c002 } else { 0xa184_c000 };
        let words = [0x6702_4000, io, 0x6e80_c003];
        let ram = image(&words, Endianness::Little);
        let make = || HexagonVcpu::new_hardware(0, ram.clone(), isa, Endianness::Little);
        let mut cpu = make();
        let mut initial = HexagonRegisters::default();
        initial.r[2] = 0x1234_5678;
        initial.r[4] = 0xf000_0000;
        cpu.set_state(&CpuState::hexagon(initial)).unwrap();
        let exit = cpu.step_insn().unwrap().unwrap();
        assert!(matches!(
            (exit, input),
            (VcpuExit::MmioRead { .. }, true) | (VcpuExit::MmioWrite { .. }, false)
        ));
        assert_eq!(cpu.hardware().unwrap().read(0), 0);
        let state = cpu.get_state().unwrap();
        let saved = cpu.capture_backend_context().unwrap().unwrap();
        assert_eq!(&saved.data[..8], b"RAXHS002");
        let emulator = EmulatorState::default();
        for mut other in [
            HexagonVcpu::new(0, ram.clone(), isa, Endianness::Little),
            HexagonVcpu::new_hvm(0, ram.clone(), isa, Endianness::Little),
            HexagonVcpu::new_hardware(0, ram.clone(), HexagonIsa::V69, Endianness::Little),
        ] {
            assert!(
                other
                    .restore_checkpoint_context(&state, &emulator, Some(&saved))
                    .is_err()
            );
        }
        let mut restored = make();
        assert!(
            restored
                .restore_checkpoint_context(&state, &emulator, None)
                .is_err()
        );
        let mut corrupt = saved.clone();
        // Header, clock/access fields, then the immutable REV cell.
        corrupt.data[12 + 4 * 29] ^= 1;
        assert!(
            restored
                .restore_checkpoint_context(&state, &emulator, Some(&corrupt))
                .is_err()
        );
        assert_eq!(restored.hardware().unwrap().read(0), 0);
        // Replay must not decode a newer RAM image.
        ram.write_slice(&0x7f00_c000u32.to_le_bytes(), GuestAddress(0))
            .unwrap();
        restored
            .restore_checkpoint_context(&state, &emulator, Some(&saved))
            .unwrap();
        assert_eq!(restored.hardware().unwrap().read(0), 0);
        if input {
            assert!(matches!(
                restored.step_insn(),
                Ok(Some(VcpuExit::MmioRead { .. }))
            ));
            restored.complete_io_in(&0xaaaa_5555u32.to_le_bytes());
        }
        assert!(restored.step_insn().unwrap().is_none());
        assert_eq!(restored.instruction_count(), 1);
        assert_eq!(restored.hardware().unwrap().read(0), 0x1234_5678);
        assert!(restored.step_insn().unwrap().is_none());
        assert_eq!(regs(&restored).r[3], 0x1234_5678);
        if input {
            assert_eq!(regs(&restored).r[2], 0xaaaa_5555);
        }
    }
}

#[test]
fn monitor_forwarding_and_privilege_checks_precede_peer_memory() {
    for level in LEVELS {
        for mode in [0u32, 1 << 16, 9 << 16] {
            let words = [0x6702_c000, 0x6705_c006, 0x6e80_4001, 0xa1a3_d200]; // S0=R2, SSR=R5, {R1=S0,memw(R3)=R1.new}
            let mut initial = HexagonRegisters::default();
            initial.r[2] = 0x1234_5678;
            initial.r[3] = if mode == 0 { 0x2000 } else { 0x2001 };
            initial.r[5] = mode;
            let ram = image(&words, Endianness::Little);
            let mut cpu =
                HexagonVcpu::new_hardware(0, ram.clone(), HexagonIsa::V68, Endianness::Little);
            let mut ctx = context(&initial);
            let ArchRegState::Hexagon(h) = &mut ctx.arch_regs else {
                unreachable!()
            };
            h.hardware = Some(Box::new(HexagonHardware::new(HexagonIsa::V68)));
            cpu.set_state(&CpuState::hexagon(initial)).unwrap();
            let mut mem = FlatMemory::new(0x4000);
            for (pc, packet) in [(0, &words[..1]), (4, &words[1..2]), (8, &words[2..])] {
                let f = function_at(packet, level, HexagonIsa::V68, pc);
                let result = SmirInterpreter::new().execute_block(
                    &mut ctx,
                    &mut mem,
                    f.entry_block().unwrap(),
                );
                #[cfg(all(
                    feature = "smir-jit",
                    any(target_arch = "x86_64", target_arch = "aarch64")
                ))]
                let step = cpu.step_jit(level).unwrap();
                #[cfg(not(all(
                    feature = "smir-jit",
                    any(target_arch = "x86_64", target_arch = "aarch64")
                )))]
                let step = cpu.step_insn().unwrap();
                if mode != 0 && pc == 8 {
                    assert!(step.is_none());
                    assert_eq!(cpu.hardware().unwrap().read(6), mode | 0x2_001b);
                    assert_eq!(cpu.hardware().unwrap().read(3), 8);
                    assert!(matches!(result, BlockResult::Continue(8)), "{result:?}");
                } else {
                    assert!(step.is_none());
                    assert!(
                        matches!(result, BlockResult::Exit(ExitReason::Halt)),
                        "{result:?}"
                    );
                }
                let ArchRegState::Hexagon(h) = &ctx.arch_regs else {
                    unreachable!()
                };
                assert_eq!(h.hardware.as_deref(), cpu.hardware());
                assert_eq!(h.r, regs(&cpu).r);
                assert_eq!(ctx.pc, cpu.current_pc());
            }
            let mut bytes = [0; 4];
            ram.read_slice(&mut bytes, GuestAddress(0x2000)).unwrap();
            assert_eq!(
                u32::from_le_bytes(bytes),
                if mode == 0 { 0x1234_5678 } else { 0 }
            );
            use rax::smir::ir::memory::SmirMemory;
            let mut ir = [0; 4];
            mem.read(0x2000, &mut ir).unwrap();
            assert_eq!(bytes, ir);
            #[cfg(all(
                feature = "smir-jit",
                any(target_arch = "x86_64", target_arch = "aarch64")
            ))]
            if std::env::var_os("RAX_NO_JIT").is_none() {
                assert_eq!(
                    cpu.jit_stats().native_packets,
                    if mode == 0 { 3 } else { 2 },
                    "{level:?} mode={mode:x}"
                );
            }
        }
    }
}

#[test]
fn pcycle_counts_only_packets_that_started_with_the_clock_enabled() {
    let mut initial = HexagonRegisters::default();
    initial.r[2] = 64;
    initial.r[4] = u32::MAX - 2;
    let (after, hw) = traced(
        &[
            0x6d04_c01e, // PCYCLE=0xffff_fffd
            0x6702_c012, // SYSCFG.PCYCLEEN=1
            0x6f1e_c006, // read old count, then carry
            0x6700_c012, // disable the clock, final increment
            0x6f1e_c008, // read stopped clock
        ],
        initial,
    );
    assert_eq!(&after.r[6..10], &[u32::MAX - 2, 0, 3, 1]);
    assert_eq!([hw.read(30), hw.read(31)], [3, 1]);
}

const LOAD_PHYS: u32 = 0x9200_e102; // R2=memw_phys(R0,R1)
const DC_KILL: u32 = 0xa200_c000;
const IC_KILL: u32 = 0x56c0_d000;
const L2_KILL: u32 = 0xa820_c000;

#[test]
fn monitor_cache_reset_and_physical_config_reads() {
    // PRM V69 p.334 forces PA[1:0] to zero. R0 and R1 each have junk
    // above their 11- and 25-bit fields. Rd may alias either source.
    for offset in 0..4 {
        let mut initial = HexagonRegisters::default();
        initial.r[0] = 0xffff_f800 | 0x2c | offset;
        initial.r[1] = 0xfe00_0000 | (0xde00_0000 >> 11);
        initial.r[3] = initial.r[1];
        let (after, _) = traced(
            &[
                DC_KILL,
                IC_KILL,
                L2_KILL,
                LOAD_PHYS,
                LOAD_PHYS - 1,
                0x9200_e300,
            ],
            initial,
        );
        assert_eq!(&after.r[..3], &[128, 128, 128]);
    }
}

#[test]
fn monitor_physical_word_uses_the_entire_36_bit_address() {
    use Endianness::*;
    const HIGH: u64 = 0xf_1234_5000;
    for endian in [Little, Big] {
        for mapped in [true, false] {
            let mut ranges = vec![
                (GuestAddress(0), 0x1000),
                (GuestAddress(0x1234_5000), 0x1000),
            ];
            if mapped {
                ranges.push((GuestAddress(HIGH), 0x1000));
            }
            let ram = Arc::new(GuestMemoryMmap::from_ranges(&ranges).unwrap());
            let bytes = match endian {
                Little => LOAD_PHYS.to_le_bytes(),
                Big => LOAD_PHYS.to_be_bytes(),
            };
            ram.write_slice(&bytes, GuestAddress(0)).unwrap();
            ram.write_slice(&[0x55; 4], GuestAddress(0x1234_57fc))
                .unwrap();
            if mapped {
                ram.write_slice(&[0x12, 0x34, 0x56, 0x78], GuestAddress(HIGH + 0x7fc))
                    .unwrap();
            }
            let mut initial = HexagonRegisters::default();
            initial.r[0] = u32::MAX;
            initial.r[1] = (HIGH >> 11) as u32;
            initial.r[2] = 0xcafe;
            for level in [
                None,
                Some(OptLevel::O0),
                Some(OptLevel::O1),
                Some(OptLevel::O2),
            ] {
                let mut cpu = HexagonVcpu::new_hardware(0, ram.clone(), HexagonIsa::V68, endian);
                cpu.set_state(&CpuState::hexagon(initial.clone())).unwrap();
                let result = match level {
                    #[cfg(all(
                        feature = "smir-jit",
                        any(target_arch = "x86_64", target_arch = "aarch64")
                    ))]
                    Some(level) => {
                        let step = cpu.step_jit(level);
                        if mapped && std::env::var_os("RAX_NO_JIT").is_none() {
                            assert_eq!(
                                cpu.jit_stats().native_packets,
                                1,
                                "{level:?} {endian:?} {step:?}"
                            );
                        }
                        step
                    }
                    #[cfg(not(all(
                        feature = "smir-jit",
                        any(target_arch = "x86_64", target_arch = "aarch64")
                    )))]
                    Some(_) => continue,
                    None => cpu.step_insn(),
                };
                if mapped {
                    assert!(matches!(result, Ok(None)), "{result:?}");
                    assert_eq!(
                        regs(&cpu).r[2],
                        match endian {
                            Little => 0x7856_3412,
                            Big => 0x1234_5678,
                        }
                    );
                } else {
                    assert!(result.is_err());
                    assert_eq!(cpu.current_pc(), 0);
                    assert_eq!(cpu.instruction_count(), 0);
                    assert_eq!(regs(&cpu).r, initial.r);
                }
            }
        }
    }
}

#[test]
fn monitor_cache_and_physical_access_require_privilege_and_solo_issue() {
    for word in [DC_KILL, IC_KILL, L2_KILL, LOAD_PHYS] {
        for prefix in [None, Some(0x7f00_4000)] {
            let words: Vec<_> = prefix.into_iter().chain([word]).collect();
            let ram = image(&words, Endianness::Little);
            let mut cpu = HexagonVcpu::new(0, ram, HexagonIsa::V68, Endianness::Little);
            let result = cpu.step_insn();
            if prefix.is_some() {
                assert!(result.is_err(), "{word:x} {result:?}");
            } else {
                assert!(
                    matches!(result, Ok(Some(VcpuExit::Exception(0x1b)))),
                    "{word:x} {result:?}"
                );
            }
            assert_eq!(cpu.current_pc(), 0);
            assert_eq!(cpu.instruction_count(), 0);
        }
    }
}

#[test]
fn smir_physical_top_word_preserves_operand_alias_and_fault_state() {
    let isa = HexagonIsa::V68;
    const TOP: u64 = 0xf_ffff_fffc;
    for level in LEVELS {
        let f = function_at(&[LOAD_PHYS - 1], level, isa, 0);
        for (monitor, base) in [(true, TOP), (true, 0xffff_fffc), (false, TOP)] {
            let mut initial = HexagonRegisters::default();
            initial.r[..2].fill(u32::MAX);
            let mut ctx = context(&initial);
            if let ArchRegState::Hexagon(h) = &mut ctx.arch_regs {
                h.hardware = monitor.then(|| Box::new(HexagonHardware::new(isa)));
            }
            let mut mem = FlatMemory::with_base(base, 4);
            mem.load(0, &0x8765_4321u32.to_le_bytes());
            let result =
                SmirInterpreter::new().execute_block(&mut ctx, &mut mem, f.entry_block().unwrap());
            let ArchRegState::Hexagon(h) = &ctx.arch_regs else {
                unreachable!()
            };
            if monitor && base == TOP {
                assert!(
                    matches!(result, BlockResult::Exit(ExitReason::Halt)),
                    "{result:?}"
                );
                assert_eq!(h.r[1], 0x8765_4321);
                assert_eq!(ctx.pc, 4);
                assert_eq!(ctx.insn_count, 1);
            } else {
                if monitor {
                    assert!(
                        matches!(
                            result,
                            BlockResult::Exit(ExitReason::MemoryFault {
                                addr: TOP,
                                write: false
                            })
                        ),
                        "{result:?}"
                    );
                } else {
                    assert!(
                        matches!(
                            result,
                            BlockResult::Exit(ExitReason::Interrupt { vector: 0x1b })
                        ),
                        "{result:?}"
                    );
                }
                assert_eq!(h.r, initial.r);
                assert_eq!((ctx.pc, ctx.insn_count), (0, 0));
            }
        }
    }
}

#[cfg(all(
    feature = "smir-jit",
    any(target_arch = "x86_64", target_arch = "aarch64")
))]
#[test]
fn instruction_invalidation_evicts_the_native_packet_at_retirement() {
    for (word, hits) in [(IC_KILL, 0), (DC_KILL, 1), (L2_KILL, 1)] {
        let mut cpu = HexagonVcpu::new_hardware(
            0,
            image(&[word], Endianness::Little),
            HexagonIsa::V68,
            Endianness::Little,
        );
        for _ in 0..2 {
            cpu.set_state(&CpuState::hexagon(HexagonRegisters::default()))
                .unwrap();
            assert!(cpu.step_jit(OptLevel::O2).unwrap().is_none());
        }
        let stats = cpu.jit_stats();
        if std::env::var_os("RAX_NO_JIT").is_none() {
            assert_eq!(stats.cache_hits, hits, "{word:x}");
            assert_eq!(stats.native_packets, 2);
        } else {
            assert_eq!(stats.native_packets, 0);
        }
    }
}

mod tlb;

mod cache_tags;
mod direct_guest;
mod dma;
mod events;
mod guest;
mod hvx;
mod icache;
mod ifetch;
mod interrupts;
mod l2_global;
mod l2_lock;
mod mmu;
mod packet_count;
mod priority;
mod single_step;
mod subsystem;
mod threads;
mod vtcm;
