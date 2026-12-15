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
                    assert!(matches!(result, Some(VcpuExit::Exception(0x1b))));
                    assert_eq!(cpu.current_pc(), 20);
                    assert_eq!(cpu.instruction_count(), 5);
                }
            }
        }
    }
}

fn traced(words: &[u32], initial: HexagonRegisters) -> (HexagonRegisters, Box<HexagonHardware>) {
    let isa = HexagonIsa::V68;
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
        assert!(matches!(
            cpu.step_insn(),
            Err(rax::error::Error::AlignmentFault {
                address: 0x1001,
                ..
            })
        ));
        assert_eq!(cpu.hardware().unwrap().read(0), 0);
        assert_eq!(cpu.current_pc(), 0);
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
        assert!(
            matches!(result, BlockResult::Exit(ExitReason::AlignmentFault { .. })),
            "{result:?}"
        );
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
        assert_eq!(&saved.data[..8], b"RAXHS001");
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
                    assert!(matches!(step, Some(VcpuExit::Exception(0x1b))));
                    assert!(
                        matches!(
                            result,
                            BlockResult::Exit(ExitReason::Interrupt { vector: 0x1b })
                        ),
                        "{result:?}"
                    );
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
