//! V69 PRM pp.128,309–310. The G file has its own privilege check.
use super::*;

const ISA: HexagonIsa = HexagonIsa::V68;
const SSR: u32 = 0x6700_c006;
const WRITE_G01: u32 = 0x6302_c000;
const READ_G01: u32 = 0x6820_c006;

fn seed(mode: u32) -> HexagonRegisters {
    let mut r = HexagonRegisters::default();
    r.r[0] = mode;
    r.r[2] = 0x1234_567b;
    r.r[3] = 0xabc0_def9;
    r.r[4] = 0x1000;
    r.r[5] = 0xf000_0000;
    r
}

#[test]
fn hardware_and_guest_share_a_record_with_full_width_and_aligned_pairs() {
    for mode in [0, 0x2_0000, 0x9_0000] {
        let start = seed(mode);
        let (r, _) = traced(
            &[
                SSR,
                WRITE_G01,
                READ_G01,
                0x6202_c003, // G3=R2
                0x6203_c002, // G2=R3
                0x6822_c008, // R9:8=G3:2
                0x6a22_c00a,
                0x6a23_c00b,
            ],
            start.clone(),
        );
        let [a, b] = [start.r[2], start.r[3]];
        assert_eq!(&r.r[6..12], &[a, b, b, a, b, a]);
    }
}

#[test]
fn guest_read_forwards_to_new_store_and_writes_sample_old_sources() {
    // { G1:0=R3:2; R2=memw(R4) } then { R5=G0; memw(R4)=R5.new }.
    let start = seed(0x9_0000);
    let (r, _) = traced(
        &[
            SSR,
            WRITE_G01 & !0x8000,
            0x9184_c002,
            0x6a20_4005,
            0xa1a4_d200,
            0x9184_c009,
            READ_G01,
        ],
        start.clone(),
    );
    assert_eq!(r.r[2], 0);
    assert_eq!(&r.r[6..8], &start.r[2..4]);
    assert_eq!(r.r[5], start.r[2]);
    assert_eq!(r.r[9], start.r[2]);
}

#[test]
fn user_g4_raises_guest_privilege_before_an_unaligned_peer() {
    for word in [0x6202_c000, WRITE_G01, 0x6a20_c006, READ_G01, 0x6a3f_c006] {
        for level in LEVELS {
            let code = [SSR, word & !0x8000, 0x9184_c008];
            let mut initial = seed(0x1_0000);
            initial.r[4] = 0x1001;
            let mut cpu = HexagonVcpu::new_hardware(
                0,
                image(&code, Endianness::Little),
                ISA,
                Endianness::Little,
            );
            cpu.set_state(&CpuState::hexagon(initial.clone())).unwrap();
            assert!(cpu.step_insn().unwrap().is_none());
            let mut ctx = context(&regs(&cpu));
            if let ArchRegState::Hexagon(h) = &mut ctx.arch_regs {
                h.hardware = Some(Box::new(cpu.hardware().unwrap().clone()));
            }
            let f = function_at(&code[1..], level, ISA, 4);
            let result = SmirInterpreter::new().execute_block(
                &mut ctx,
                &mut FlatMemory::new(0x4000),
                f.entry_block().unwrap(),
            );
            assert!(
                matches!(result, BlockResult::Continue(8)),
                "{word:x} {result:?}"
            );
            assert!(cpu.step_insn().unwrap().is_none());
            let hw = cpu.hardware().unwrap();
            assert_eq!(hw.read(3), 4);
            assert_eq!(hw.read(6), 0x3_001a);
            assert_eq!(cpu.current_pc(), 8);
            assert_eq!(cpu.instruction_count(), 1);
            let ArchRegState::Hexagon(h) = &ctx.arch_regs else {
                unreachable!()
            };
            assert_eq!(h.hardware.as_deref(), Some(hw));
            assert_eq!(h.r, initial.r);
            assert_eq!(regs(&cpu).r, initial.r);
        }
    }
}

#[test]
fn counter_aliases_obey_ce_and_pe_without_accepting_guest_writes() {
    for ce in [false, true] {
        for pe in [false, true] {
            let start = seed((u32::from(ce) << 23) | (u32::from(pe) << 24));
            let (r, _) = traced(
                &[
                    0x6d02_c01e,
                    0x6d02_c030,
                    SSR,
                    0x6304_c018,
                    0x6304_c01a, // writes cannot change S counters
                    0x6838_c006,
                    0x683a_c008,
                    0x6a38_c00a,
                    0x6a3b_c00b,
                ],
                start.clone(),
            );
            assert_eq!(&r.r[6..8], if ce { &start.r[2..4] } else { &[0, 0] });
            assert_eq!(&r.r[8..10], if pe { &start.r[2..4] } else { &[0, 0] });
            assert_eq!(r.r[10], r.r[6]);
            assert_eq!(r.r[11], r.r[9]);
        }
    }
}

#[test]
fn guest_mailboxes_share_the_named_system_registers() {
    // PRM V69 pp.309,346. G16/17 are ISDBMBXIN/OUT on these profiles.
    let start = seed(0);
    let (r, hw) = traced(
        &[
            0x6302_c010, // G17:16=R3:2
            0x6f28_c006, // R7:6=S41:40
            0x6702_c029, // S41=R2
            0x6830_c008, // R9:8=G17:16
        ],
        start.clone(),
    );
    assert_eq!(&r.r[6..10], &[0, start.r[3], 0, start.r[2]]);
    assert_eq!(hw.read_guest(16), 0);
    assert_eq!(hw.read_guest(17), start.r[2]);
    assert_eq!(hw.read_guest(255), 0);
}

#[test]
fn checkpoint_validates_g_write_at_mmio_and_reconstructs_both_sources() {
    for endian in [Endianness::Little, Endianness::Big] {
        for input in [true, false] {
            for mode in [0, 0x9_0000] {
                let io = if input { 0x9185_c002 } else { 0xa185_c300 };
                let ram = image(&[SSR, WRITE_G01 & !0x8000, io, READ_G01], endian);
                let make = || HexagonVcpu::new_hardware(0, ram.clone(), ISA, endian);
                let mut cpu = make();
                let initial = seed(mode);
                cpu.set_state(&CpuState::hexagon(initial.clone())).unwrap();
                assert!(cpu.step_insn().unwrap().is_none());
                let step = cpu.step_insn().unwrap();
                assert!(matches!(
                    (step, input),
                    (Some(VcpuExit::MmioRead { .. }), true)
                        | (Some(VcpuExit::MmioWrite { .. }), false)
                ));
                let state = cpu.get_state().unwrap();
                let saved = cpu.capture_backend_context().unwrap().unwrap();
                assert_eq!(&saved.data[..8], b"RAXHS004");
                let mut restored = make();
                let emu = EmulatorState::default();
                for index in [12, 13 + 6 * 4 + 2] {
                    let mut damaged = saved.clone();
                    damaged.data[index] = if index == 12 { 2 } else { 1 };
                    assert!(
                        restored
                            .restore_checkpoint_context(&state, &emu, Some(&damaged))
                            .is_err()
                    );
                    assert_eq!(restored.current_pc(), 0);
                }
                restored
                    .restore_checkpoint_context(&state, &emu, Some(&saved))
                    .unwrap();
                assert_eq!(restored.hardware().unwrap().read_guest(0), 0);
                if input {
                    restored.complete_io_in(&[0x5a; 4]);
                }
                assert!(restored.step_insn().unwrap().is_none());
                assert_eq!(restored.current_pc(), 12);
                assert_eq!(restored.hardware().unwrap().read_guest(1), initial.r[3]);
                let state = restored.get_state().unwrap();
                let saved = restored.capture_backend_context().unwrap().unwrap();
                let mut final_cpu = make();
                final_cpu
                    .restore_checkpoint_context(&state, &emu, Some(&saved))
                    .unwrap();
                assert!(final_cpu.step_insn().unwrap().is_none());
                let out = regs(&final_cpu);
                assert_eq!(&out.r[6..8], &initial.r[2..4]);
                assert_eq!(out.r[2], if input { 0x5a5a_5a5a } else { initial.r[2] });
            }
        }
    }
}

#[test]
fn later_alignment_exception_discards_the_entire_guest_pair() {
    for mode in [0, 0x9_0000] {
        for level in LEVELS {
            let code = [SSR, WRITE_G01, 0x6304_4000, 0x9184_c008];
            let mut initial = seed(mode);
            initial.r[4] = 0x1001;
            let mut cpu = HexagonVcpu::new_hardware(
                0,
                image(&code, Endianness::Little),
                ISA,
                Endianness::Little,
            );
            cpu.set_state(&CpuState::hexagon(initial.clone())).unwrap();
            for _ in 0..2 {
                assert!(cpu.step_insn().unwrap().is_none());
            }
            let mut ctx = context(&regs(&cpu));
            if let ArchRegState::Hexagon(h) = &mut ctx.arch_regs {
                h.hardware = Some(Box::new(cpu.hardware().unwrap().clone()));
            }
            let f = function_at(&code[2..], level, ISA, 8);
            let result = SmirInterpreter::new().execute_block(
                &mut ctx,
                &mut FlatMemory::new(0x4000),
                f.entry_block().unwrap(),
            );
            assert!(matches!(result, BlockResult::Continue(8)), "{result:?}");
            #[cfg(all(
                feature = "smir-jit",
                any(target_arch = "x86_64", target_arch = "aarch64")
            ))]
            let result = cpu.step_jit(level);
            #[cfg(not(all(
                feature = "smir-jit",
                any(target_arch = "x86_64", target_arch = "aarch64")
            )))]
            let result = cpu.step_insn();
            assert!(matches!(result, Ok(None)));
            let hw = cpu.hardware().unwrap();
            assert_eq!(hw.read(3), 8);
            assert_eq!(hw.read(6) & 0xff, 0x20);
            assert_eq!(hw.read_guest(0), initial.r[2]);
            assert_eq!(hw.read_guest(1), initial.r[3]);
            let ArchRegState::Hexagon(h) = &ctx.arch_regs else {
                unreachable!()
            };
            assert_eq!(h.hardware.as_deref(), Some(hw));
            assert_eq!(regs(&cpu).r, initial.r);
        }
    }
}

#[test]
fn low_cycle_write_does_not_mix_old_high_bits_into_either_alias() {
    let mut r = seed(1 << 23);
    r.r[2] = 0x8000_0000;
    r.r[3] = 0x1234_5678;
    r.r[4] = 0x40;
    let (out, hw) = traced(
        &[0x6d02_c01e, SSR, 0x6704_c01e, 0x6838_c006, 0x6f1e_c008],
        r,
    );
    assert_eq!(&out.r[6..10], &[0x40, 0x1234_5678, 0x40, 0x1234_5678]);
    assert_eq!(hw.read_guest(24), 0x40);
    assert_eq!(hw.read_guest(25), 0x1234_5678);
}
