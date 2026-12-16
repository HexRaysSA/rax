//! HVM Table 5-1 and Linux v6.12 arch/hexagon/kernel/vm_entry.S.
//! LLVM 22 G4_tfrgcpp, G4_tfrgcrr, G4_tfrgpcp and G4_tfrgrcr.
//! The trap ABI and the V4+ instructions must observe a single event record.
use super::*;

const FRAME: [u32; 4] = [0x1480, 0xc000_00a5, 0x7ffc, 0xaff0_0247];

#[test]
fn scalar_and_double_transfers_share_the_event_record_with_vmgetregs() {
    for level in LEVELS {
        for pair in [false, true] {
            for index in (0u32..4).step_by(if pair { 2 } else { 1 }) {
                for r in (0u32..32).step_by(if pair { 2 } else { 1 }) {
                    let n = 1 + usize::from(pair);
                    let read = if pair { 0x6820_c000 } else { 0x6a20_c000 } | (index << 16) | r;
                    let write = if pair { 0x6300_c000 } else { 0x6200_c000 } | (r << 16) | index;
                    let mut g = Guest::new(level, &[(0x1000, &[SETREGS, read, write, GETREGS])], 0);
                    g.args(&FRAME);
                    g.step(0x1004, true);
                    let mut initial = std::array::from_fn::<_, 32, _>(|i| 0x5120_0000 + i as u32);
                    g.args(&initial);
                    let i = index as usize;
                    let j = r as usize;
                    let mut expected = initial;
                    expected[j..j + n].copy_from_slice(&FRAME[i..i + n]);
                    assert_eq!(g.step(0x1008, true).r, expected, "{read:08x}");
                    initial[j] |= 0x8000;
                    g.args(&initial);
                    assert_eq!(g.step(0x100c, true).r, initial, "{write:08x}");
                    let mut frame = FRAME;
                    frame[i..i + n].copy_from_slice(&initial[j..j + n]);
                    initial[..4].copy_from_slice(&frame);
                    assert_eq!(g.step(0x1010, true).r, initial, "{write:08x}");
                }
            }
        }
    }
}

#[test]
fn linux_entry_saves_original_pair_then_writes_resume_record_and_returns() {
    for level in LEVELS {
        // The middle packet stores R1:0 from the preceding event read as
        // it fetches G3:2. Restore with direct G writes, then use vmrte.
        let mut g = Guest::enter_user_on_map(
            level,
            &[TRAP],
            &[],
            &[
                0x6820_c000,
                0x6822_4002,
                0xa1c4_c000,
                0x9184_c006,
                0x9184_c027,
                0x6300_c000,
                0x6302_c002,
                RTE,
            ],
            0xe25, // Table 9-4, XWRU for the handler's stack save and reload.
        );
        g.step(0x1814, true);
        let link = [0x1404, ENABLED_USER | 0xa5];
        assert_eq!(&g.step(0x1818, true).r[..2], &link);
        assert_eq!(&g.step(0x1820, true).r[2..4], &[0x5000, 0x2a]);
        g.step(0x1824, true);
        assert_eq!(&g.step(0x1828, true).r[6..8], &link);
        g.args(&FRAME);
        g.step(0x182c, true);
        g.step(0x1830, true);
        assert_eq!(g.step(0x1480, true).r[29], FRAME[2]);
    }
}

#[test]
fn packet_old_and_forwarded_inputs_are_distinct() {
    for level in LEVELS {
        for (store, expected) in [(0xa184_c500, 7), (0xa1a4_d200, FRAME[3])] {
            let mut g = Guest::new(
                level,
                &[(
                    0x1000,
                    &[
                        SETREGS,
                        0x6a23_4005,
                        store,
                        0x9184_c006,
                        0x6302_4002,
                        0x7800_c083,
                        GETREGS,
                    ],
                )],
                0,
            );
            g.args(&FRAME);
            g.step(0x1004, true);
            g.args(&[0, 0, 9, 10, 0x6000, 7]);
            assert_eq!(g.step(0x100c, true).r[5], FRAME[3]);
            assert_eq!(g.step(0x1010, true).r[6], expected);
            // G3:2=R3:2 || R3=#4
            assert_eq!(g.step(0x1018, true).r[3], 4);
            assert_eq!(&g.step(0x101c, true).r[2..4], &[9, 10]);
        }
    }
}

#[test]
fn user_access_faults_before_any_guest_or_general_register_changes() {
    for level in LEVELS {
        for word in [0x6a20_c007, 0x6820_c006, 0x6204_c002, 0x6304_c002] {
            let mut g = Guest::enter_user(level, &[word], &[GETREGS], &[]);
            let before = regs(&g.cpu);
            let mut expected = before.r;
            expected[29] = 0x4000;
            assert_eq!(g.step(0x1808, false).r, expected, "{word:08x}");
            assert_eq!(
                &g.step(0x180c, true).r[..4],
                &[0x1400, ENABLED_USER | 0x1b, 0x5000, 0x2a]
            );
        }
    }
}

#[test]
fn later_alignment_fault_discards_an_earlier_event_write() {
    for level in LEVELS {
        // The exception publishes a new GELR, GSR and GBADVA. Because
        // the handler was in Guest mode it must preserve the old GOSP.
        let mut g = Guest::new(
            level,
            &[
                (0x1000, &[SETVEC, SETREGS, 0x6302_4002, 0x9184_c005]),
                (0x1808, &[GETREGS]),
            ],
            0,
        );
        g.step(0x1004, true);
        g.args(&FRAME);
        g.step(0x1008, true);
        g.args(&[0, 0, 0x7777, 0x5555, 0x6001, 0xdead]);
        assert_eq!(g.step(0x1808, false).r[5], 0xdead);
        assert_eq!(
            &g.step(0x180c, true).r[..4],
            &[0x1008, 0x20, FRAME[2], 0x6001]
        );
    }
}

#[test]
fn checkpoint_at_device_exit_retains_event_write_and_old_source() {
    for input in [true, false] {
        let access = if input { 0x9184_c002 } else { 0xa184_c000 };
        let mut g = Guest::new(
            OptLevel::O0,
            &[(0x1000, &[0x6302_4002, access, GETREGS])],
            0,
        );
        g.args(&[1, 2, FRAME[2], FRAME[3], 0xf000_0000]);
        let request = g.cpu.step_insn().unwrap().unwrap();
        assert_eq!(g.cpu.instruction_count(), 0);
        g.restore_cpu();
        if input {
            assert!(matches!(
                request,
                VcpuExit::MmioRead {
                    addr: 0xf000_0000,
                    size: 4
                }
            ));
            assert!(matches!(
                g.cpu.step_insn(),
                Ok(Some(VcpuExit::MmioRead { .. }))
            ));
            g.cpu.complete_io_in(&0x7654_3210u32.to_le_bytes());
        } else {
            assert!(matches!(
                request,
                VcpuExit::MmioWrite {
                    addr: 0xf000_0000,
                    ..
                }
            ));
        }
        assert!(g.cpu.step_insn().unwrap().is_none());
        assert_eq!(
            regs(&g.cpu).r[2],
            if input { 0x7654_3210 } else { FRAME[2] }
        );
        assert!(g.cpu.step_insn().unwrap().is_none());
        assert_eq!(&regs(&g.cpu).r[2..4], &FRAME[2..4]);
        assert_eq!(g.cpu.instruction_count(), 2);
    }
}

#[test]
fn old_checkpoint_preserves_a_complete_record_and_rejects_an_idle_pending_write() {
    let mut g = Guest::new(OptLevel::O0, &[(0x1000, &[SETREGS, 0x6822_c006])], 0);
    g.args(&FRAME);
    g.step(0x1004, true);
    g.args(&[0; 8]);
    let state = g.cpu.get_state().unwrap();
    let mut legacy = g.cpu.capture_backend_context().unwrap().unwrap();
    // V5 appends a u64 and four u32 timer fields to V4.
    assert_eq!(&legacy.data[..8], b"RAXHM005");
    legacy.data.truncate(legacy.data.len() - 24);
    legacy.data[..8].copy_from_slice(b"RAXHM004");
    g.cpu
        .restore_checkpoint_context(&state, &EmulatorState::default(), Some(&legacy))
        .unwrap();
    // V4 keeps V3 byte for byte and appends the pending G4 option.
    assert_eq!(legacy.data.pop(), Some(0));
    let mut corrupt = legacy.clone();
    corrupt.data.extend_from_slice(&[1, 2, 2, 1, 1]);
    let mut restore = |image| {
        g.cpu
            .restore_checkpoint_context(&state, &EmulatorState::default(), Some(image))
    };
    assert!(restore(&corrupt).is_err());
    legacy.data[..8].copy_from_slice(b"RAXHM003");
    restore(&legacy).unwrap();
    assert_eq!(&g.step(0x1008, true).r[6..8], &FRAME[2..]);
}

#[test]
fn unimplemented_g_numbers_fault_without_aliasing_the_event_record() {
    for level in LEVELS {
        for word in [0x6a24_c006, 0x683e_c006, 0x6202_c01f, 0x6302_c004] {
            let mut g = Guest::new(level, &[(0x1000, &[SETVEC, word]), (0x1808, &[GETREGS])], 0);
            g.step(0x1004, true);
            g.args(&[0, 0, 123, 456, 0, 0, 789]);
            assert_eq!(g.step(0x1808, false).r[6], 789);
            assert_eq!(&g.step(0x180c, true).r[..4], &[0x1004, 0x15, 0, 0]);
        }
    }
}

#[test]
fn smir_reads_the_live_record_across_packets_and_faults_on_flat_user_access() {
    use rax::smir::ir::ops::OpKind;
    for level in LEVELS {
        let words = [0x6302_c002, 0x6822_c006];
        let f = function_at(&words, level, HexagonIsa::V68, 0x1000);
        let b = f.entry_block().unwrap();
        let mut transfers = 0;
        for op in &b.ops {
            if matches!(
                op.kind,
                OpKind::HexagonGuestRead { .. } | OpKind::HexagonGuestWrite { .. }
            ) {
                transfers += 1;
                assert!(!op.is_jit_safe() && !op.kind.is_jit_safe());
                assert!(op.kind.has_side_effects());
            }
        }
        assert_eq!(transfers, 4);
        let mut g = Guest::new(level, &[(0x1000, &words)], 0);
        g.args(&FRAME);
        let result = SmirInterpreter::new().execute_block(&mut g.ctx, &mut g.mem, b);
        assert!(matches!(result, BlockResult::Exit(ExitReason::Halt)));
        let ArchRegState::Hexagon(h) = &g.ctx.arch_regs else {
            panic!()
        };
        assert_eq!(&h.r[6..8], &FRAME[2..]);
        assert_eq!((g.ctx.pc, g.ctx.insn_count), (0x1008, 2));
        let mut flat = context(&regs(&g.cpu));
        assert!(matches!(
            SmirInterpreter::new().execute_block(&mut flat, &mut g.mem, b),
            BlockResult::Exit(ExitReason::Interrupt { vector: 0x1a })
        ));
        assert_eq!((flat.pc, flat.insn_count), (0x1000, 0));
    }
}

#[test]
fn paired_guest_words_preserve_half_order_in_both_endian_profiles() {
    // The pair is an even/odd register tuple in both byte orders.
    let words = [0x6300_c000u32, 0x6302_c002, 0x6820_c01c, 0x6822_c01e];
    for order in [Endianness::Little, Endianness::Big] {
        let bytes: Vec<u8> = words
            .iter()
            .flat_map(|w| match order {
                Endianness::Little => w.to_le_bytes(),
                Endianness::Big => w.to_be_bytes(),
            })
            .collect();
        let ram = Arc::new(GuestMemoryMmap::from_ranges(&[(GuestAddress(0), 0x2000)]).unwrap());
        ram.write_slice(&bytes, GuestAddress(0x1000)).unwrap();
        let mut initial = HexagonRegisters::default();
        initial.set_pc(0x1000);
        initial.r[..4].copy_from_slice(&FRAME);
        let mut flat = HexagonVcpu::new(0, ram.clone(), HexagonIsa::V68, order);
        flat.set_state(&CpuState::hexagon(initial.clone())).unwrap();
        assert!(matches!(
            flat.step_insn(),
            Ok(Some(VcpuExit::Exception(0x1a)))
        ));
        assert_eq!((flat.current_pc(), flat.instruction_count()), (0x1000, 0));
        let mut cpu = HexagonVcpu::new_hvm(0, ram, HexagonIsa::V68, order);
        cpu.set_state(&CpuState::hexagon(initial.clone())).unwrap();
        for _ in words {
            assert!(cpu.step_insn().unwrap().is_none());
        }
        assert_eq!(&regs(&cpu).r[28..], &FRAME);
        for level in LEVELS {
            let f = function_at(&words, level, HexagonIsa::V68, 0x1000);
            let mut ctx = context(&initial);
            let ArchRegState::Hexagon(h) = &mut ctx.arch_regs else {
                panic!()
            };
            h.hvm = Some(HexagonHvm::new(order));
            let mut mem = FlatMemory::new(0x2000);
            mem.load(0x1000, &bytes);
            let result =
                SmirInterpreter::new().execute_block(&mut ctx, &mut mem, f.entry_block().unwrap());
            assert!(matches!(result, BlockResult::Exit(ExitReason::Halt)));
            let ArchRegState::Hexagon(h) = &ctx.arch_regs else {
                panic!()
            };
            assert_eq!(&h.r[28..], &FRAME);
            assert_eq!((h.sp, h.fp, h.lr), (FRAME[1], FRAME[2], FRAME[3]));
        }
    }
}

#[test]
#[cfg(all(
    feature = "smir-jit",
    any(target_arch = "x86_64", target_arch = "aarch64")
))]
fn packet_lowerer_uses_the_current_guest_record_across_every_profile() {
    use HexagonIsa::*;
    let words = [
        0x6300_c000u32,
        0x6302_c002,
        0x6820_c01c,
        0x6822_c01e,
        0x6201_c003,
        0x6a23_c00b,
    ];
    for isa in [V4, V5, V55, V60, V62, V65, V66, V67, V68, V69] {
        for order in [Endianness::Little, Endianness::Big] {
            let code: Vec<_> = words
                .into_iter()
                .flat_map(|w| match order {
                    Endianness::Little => w.to_le_bytes(),
                    Endianness::Big => w.to_be_bytes(),
                })
                .collect();
            let ram = Arc::new(GuestMemoryMmap::from_ranges(&[(GuestAddress(0), 0x2000)]).unwrap());
            ram.write_slice(&code, GuestAddress(0x1000)).unwrap();
            for level in LEVELS {
                let mut cpu = HexagonVcpu::new_hvm(0, ram.clone(), isa, order);
                for k in [0, 0x5aa5_1234] {
                    let mut r = HexagonRegisters::default();
                    let expected = FRAME.map(|w| w ^ k);
                    r.r[..4].copy_from_slice(&expected);
                    r.set_pc(0x1000);
                    cpu.set_state(&CpuState::hexagon(r)).unwrap();
                    for word in words {
                        let count = cpu.jit_stats().native_packets;
                        assert!(cpu.step_jit(level).unwrap().is_none());
                        if std::env::var_os("RAX_NO_JIT").is_none() {
                            assert_eq!(
                                cpu.jit_stats().native_packets,
                                count + 1,
                                "{word:x} {isa:?} {level:?}"
                            );
                        }
                    }
                    assert_eq!(&regs(&cpu).r[28..32], &expected);
                    assert_eq!(regs(&cpu).r[11], expected[1]);
                }
            }
        }
    }
}
