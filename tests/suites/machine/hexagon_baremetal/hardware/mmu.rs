//! Software-managed JTLB. Raw encodings assembled with LLVM 22 for V68.
//! PRM Table 8-15 determines exception priority and the saved packet PC.
use super::*;

const ISA: HexagonIsa = HexagonIsa::V68;
const BASE: u32 = 0x4000_0000;
const EVB: u32 = 0x800;
const START: u32 = 24;
const PREFIX: [u32; 6] = [
    0x6c04_c000, // TLBW(R5:4,R0) maps the low code page
    0x6c06_c800, // TLBW(R7:6,R8)
    0x6c0a_c900, // TLBW(R11:10,R9)
    0x670e_c010, // EVB=R14
    0x670f_c012, // SYSCFG=R15
    0x6701_c006, // SSR=R1
];
const LOAD: u32 = 0x9183_c002;
const STORE: u32 = 0xa183_c200;

fn mapped(mode: u32, entry: u32) -> HexagonRegisters {
    let mut r = HexagonRegisters::default();
    r.r[1] = mode;
    r.r[2] = 0x1234_5678;
    r.r[3] = BASE;
    r.r[4] = 0xf700_0001;
    r.r[5] = 0xc000_0000;
    r.r[6] = entry;
    r.r[7] = 0x8124_0000;
    r.r[8] = 1;
    r.r[9] = 2;
    r.r[14] = EVB;
    r.r[15] = 1;
    r
}

fn step(cpu: &mut HexagonVcpu, level: Option<OptLevel>) -> Option<VcpuExit> {
    #[cfg(all(
        feature = "smir-jit",
        any(target_arch = "x86_64", target_arch = "aarch64")
    ))]
    if let Some(level) = level {
        let before = cpu.jit_stats().fallbacks;
        let result = cpu.step_jit(level).unwrap();
        if std::env::var_os("RAX_NO_JIT").is_none() {
            assert_eq!(
                cpu.jit_stats().fallbacks,
                before,
                "{level:?} PC {:#x}",
                cpu.current_pc()
            );
        }
        return result;
    }
    cpu.step_insn().unwrap()
}

fn run(initial: &HexagonRegisters, body: &[u32], check: impl Fn(&HexagonVcpu, &GuestMemoryMmap)) {
    let code: Vec<_> = PREFIX.into_iter().chain(body.iter().copied()).collect();
    for level in [
        None,
        Some(OptLevel::O0),
        Some(OptLevel::O1),
        Some(OptLevel::O2),
    ] {
        let ram = image(&code, Endianness::Little);
        ram.write_slice(&0xdead_beefu32.to_le_bytes(), GuestAddress(0x2000))
            .unwrap();
        let mut cpu = HexagonVcpu::new_hardware(0, ram.clone(), ISA, Endianness::Little);
        cpu.set_state(&CpuState::hexagon(initial.clone())).unwrap();
        let mut ctx = context(initial);
        let ArchRegState::Hexagon(h) = &mut ctx.arch_regs else {
            unreachable!()
        };
        h.hardware = Some(Box::new(HexagonHardware::new(ISA)));
        let mut mem = FlatMemory::new(0x4000);
        mem.load(0x2000, &0xdead_beefu32.to_le_bytes());
        let mut start = 0;
        for (i, w) in code.iter().enumerate() {
            if (w >> 14) & 3 != 3 {
                continue;
            }
            let pc = cpu.current_pc();
            assert!(step(&mut cpu, level).is_none());
            if let Some(level) = level {
                let f = function_at(&code[start..=i], level, ISA, pc);
                let result = SmirInterpreter::new().execute_block(
                    &mut ctx,
                    &mut mem,
                    f.entry_block().unwrap(),
                );
                assert!(
                    matches!(
                        result,
                        BlockResult::Exit(ExitReason::Halt) | BlockResult::Continue(_)
                    ),
                    "{pc:x} {result:?}"
                );
                let ArchRegState::Hexagon(h) = &ctx.arch_regs else {
                    unreachable!()
                };
                assert_eq!(h.hardware.as_deref(), cpu.hardware(), "{pc:x} {level:?}");
                assert_eq!(h.r, regs(&cpu).r, "{pc:x} {level:?}");
                assert_eq!(h.p, regs(&cpu).p, "{pc:x} {level:?}");
                assert_eq!(
                    (ctx.pc, ctx.insn_count),
                    (cpu.current_pc(), cpu.instruction_count()),
                    "{pc:x} {level:?}"
                );
                let mut value = [0; 4];
                rax::smir::ir::memory::SmirMemory::read(&mut mem, 0x2000, &mut value).unwrap();
                assert_eq!(
                    u32::from_le_bytes(value),
                    ram.read_obj::<u32>(GuestAddress(0x2000)).unwrap()
                );
            }
            start = i + 1;
        }
        check(&cpu, &ram);
    }
}

fn assert_fault(cpu: &HexagonVcpu, cause: u32, vector: u32, address: u32) {
    let hw = cpu.hardware().unwrap();
    assert_eq!(hw.read(6) & 0x0072_00ff, 0x0012_0000 | cause);
    assert_eq!(hw.read(3), START);
    assert_eq!(hw.read(4), address);
    assert_eq!(hw.read(9), address);
    assert_eq!(cpu.current_pc(), u64::from(EVB + 4 * vector));
    assert_eq!(cpu.instruction_count(), 6);
    assert_eq!(
        hw.read(18) & 0x800,
        if vector == 4 || vector == 6 { 0x800 } else { 0 }
    );
}

#[test]
fn permissions_and_misses_have_slot_precise_syndromes() {
    for mode in [0u32, 0x1_0000, 0x9_0000] {
        for permissions in [
            0,
            0x1000_0000,
            0x2000_0000,
            0x4000_0000,
            0x6000_0000,
            0x7000_0000,
        ] {
            for store in [false, true] {
                let write = u32::from(store);
                let denied = if mode == 0 {
                    None
                } else if permissions & (1 << (29 + write)) == 0 {
                    Some(0x22 + write)
                } else if mode == 0x1_0000 && permissions & (1 << 28) == 0 {
                    Some(0x24 + write)
                } else {
                    None
                };
                let initial = mapped(mode | 0x1200, permissions | 0x0700_0005);
                run(&initial, &[if store { STORE } else { LOAD }], |cpu, ram| {
                    if let Some(cause) = denied {
                        assert_fault(cpu, cause, 2, BASE);
                        assert_eq!(regs(cpu).r, initial.r);
                    } else {
                        assert_eq!(cpu.current_pc(), 28);
                        assert_eq!(
                            regs(cpu).r[2],
                            if store { 0x1234_5678 } else { 0xdead_beef }
                        );
                    }
                    assert_eq!(
                        ram.read_obj::<u32>(GuestAddress(0x2000)).unwrap(),
                        if store && denied.is_none() {
                            0x1234_5678
                        } else {
                            0xdead_beef
                        }
                    );
                });
            }
        }
        for (word, cause) in [(0x9b83_c021, 0x70), (STORE, 0x71)] {
            let initial = mapped(mode | 0x1300, 0xf700_0005);
            run(&initial, &[word], |cpu, _| {
                assert_fault(cpu, cause, 6, BASE);
                assert_eq!(regs(cpu).r, initial.r);
            });
        }
    }
}

#[test]
fn multiple_matches_complete_the_first_access_before_the_event() {
    let mut initial = mapped(0x1200, 0xf700_0005);
    initial.r[10] = 0xf700_0007;
    initial.r[11] = 0xc004_0000;
    run(&initial, &[LOAD], |cpu, _| {
        let hw = cpu.hardware().unwrap();
        assert_eq!(regs(cpu).r[2], 0xdead_beef);
        assert_eq!(hw.read(3), START + 4);
        assert_eq!(hw.read(6) & 0xff, 0x44);
        assert_eq!(cpu.current_pc(), u64::from(EVB + 4));
        assert_eq!(cpu.instruction_count(), 7);
    });
}

const HIGH: u64 = 0xf_1234_5000;
const LOW: u64 = 0x1234_5000;
const LL: u32 = 0x9203_c002;
const INC: u32 = 0xb002_c022;
const SC: u32 = 0xa0a3_c200;
const JUMP: u32 = 0x528d_c000;
const IMM: u32 = 0x7800_c542; // R2=#42

fn high_case(endian: Endianness, level: Option<OptLevel>) -> (Arc<GuestMemoryMmap>, HexagonVcpu) {
    let ram = Arc::new(
        GuestMemoryMmap::from_ranges(&[
            (GuestAddress(0), 0x1000),
            (GuestAddress(LOW), 0x1000),
            (GuestAddress(HIGH), 0x1000),
        ])
        .unwrap(),
    );
    let put = |at, w: u32| {
        let bytes = match endian {
            Endianness::Little => w.to_le_bytes(),
            Endianness::Big => w.to_be_bytes(),
        };
        ram.write_slice(&bytes, GuestAddress(at)).unwrap();
    };
    for (i, w) in PREFIX.into_iter().chain([LL, INC, SC, JUMP]).enumerate() {
        put((4 * i) as u64, w);
    }
    put(HIGH, 0x7654_32ff);
    put(HIGH + 4, IMM);
    put(LOW, 0xdead_beef);
    put(LOW + 4, 0xffff_ffff);
    // PA[35] is PTE[61]. PA[34:12] occupy PTE[23:1].
    let mut initial = mapped(0x1_1200, 0xf700_0001 | ((HIGH >> 11) as u32 & 0x00ff_fffe));
    initial.r[7] |= 1 << 29;
    initial.r[13] = BASE + 4;
    let mut cpu = HexagonVcpu::new_hardware(0, ram.clone(), ISA, endian);
    cpu.set_state(&CpuState::hexagon(initial)).unwrap();
    for _ in PREFIX {
        assert!(step(&mut cpu, level).is_none());
    }
    (ram, cpu)
}

#[test]
fn locked_high_physical_page_survives_restore_and_executes_without_aliasing() {
    for endian in [Endianness::Little, Endianness::Big] {
        for level in [
            None,
            Some(OptLevel::O0),
            Some(OptLevel::O1),
            Some(OptLevel::O2),
        ] {
            let (ram, mut cpu) = high_case(endian, level);
            assert!(step(&mut cpu, level).is_none());
            assert_eq!(regs(&cpu).r[2], 0x7654_32ff);
            let state = cpu.get_state().unwrap();
            let saved = cpu.capture_backend_context().unwrap().unwrap();
            assert_eq!(
                &saved.data[..15],
                &[
                    b'R', b'A', b'X', b'H', b'S', b'0', b'0', b'3', 0, 0, 0, 0xff, 15, 0, 0
                ]
            );
            let mut restored = HexagonVcpu::new_hardware(0, ram.clone(), ISA, endian);
            let emulator = EmulatorState::default();
            for (index, bad) in [(12, 0), (12, 0x10), (12, 0x8f), (13, 1), (14, 0xff)] {
                let mut corrupt = saved.clone();
                corrupt.data[index] = bad;
                assert!(
                    restored
                        .restore_checkpoint_context(&state, &emulator, Some(&corrupt))
                        .is_err()
                );
                assert_eq!(restored.current_pc(), 0);
            }
            for len in [8, 12, 13, 14, 15, saved.data.len() - 1] {
                let mut short = saved.clone();
                short.data.truncate(len);
                assert!(
                    restored
                        .restore_checkpoint_context(&state, &emulator, Some(&short))
                        .is_err()
                );
            }
            restored
                .restore_checkpoint_context(&state, &emulator, Some(&saved))
                .unwrap();
            assert!(step(&mut restored, level).is_none());
            assert!(step(&mut restored, level).is_none());
            assert_eq!(regs(&restored).p[0], 0xff);
            for (at, value) in [(HIGH, 0x7654_3300u32), (LOW, 0xdead_beef)] {
                let mut bytes = [0; 4];
                ram.read_slice(&mut bytes, GuestAddress(at)).unwrap();
                assert_eq!(
                    bytes,
                    match endian {
                        Endianness::Little => value.to_le_bytes(),
                        Endianness::Big => value.to_be_bytes(),
                    }
                );
            }
            assert!(step(&mut restored, level).is_none());
            assert_eq!(restored.current_pc(), u64::from(BASE + 4));
            assert!(step(&mut restored, level).is_none());
            assert_eq!(regs(&restored).r[2], 42);
            assert_eq!(restored.current_pc(), u64::from(BASE + 8));
        }
    }
}

#[test]
fn smir_keeps_all_physical_bits_for_instruction_data_and_exclusive_access() {
    use rax::smir::ir::memory::SmirMemory;
    for level in LEVELS {
        let (_, cpu) = high_case(Endianness::Little, None);
        let mut initial = regs(&cpu);
        initial.set_pc(BASE + 0x100);
        let mut ctx = context(&initial);
        let ArchRegState::Hexagon(h) = &mut ctx.arch_regs else {
            unreachable!()
        };
        h.hardware = cpu.hardware().cloned().map(Box::new);
        let mut mem = FlatMemory::with_base(HIGH, 0x1000);
        mem.write(HIGH, &0x5678_ffffu32.to_le_bytes()).unwrap();
        for (i, word) in [LL, INC, SC, LOAD].into_iter().enumerate() {
            let pc = u64::from(BASE + 0x100) + 4 * i as u64;
            let f = function_at(&[word], level, ISA, pc);
            let result =
                SmirInterpreter::new().execute_block(&mut ctx, &mut mem, f.entry_block().unwrap());
            assert!(
                matches!(result, BlockResult::Exit(ExitReason::Halt)),
                "{word:x} {result:?}"
            );
        }
        let ArchRegState::Hexagon(h) = &ctx.arch_regs else {
            unreachable!()
        };
        assert_eq!(h.r[2], 0x5679_0000);
        let mut data = [0; 4];
        mem.read(HIGH, &mut data).unwrap();
        assert_eq!(u32::from_le_bytes(data), 0x5679_0000);
    }
}

fn after_prefix(
    initial: HexagonRegisters,
    body: &[u32],
    level: Option<OptLevel>,
) -> (Arc<GuestMemoryMmap>, HexagonVcpu) {
    let code: Vec<_> = PREFIX.into_iter().chain(body.iter().copied()).collect();
    let ram = image(&code, Endianness::Little);
    let mut cpu = HexagonVcpu::new_hardware(0, ram.clone(), ISA, Endianness::Little);
    cpu.set_state(&CpuState::hexagon(initial)).unwrap();
    for _ in PREFIX {
        assert!(step(&mut cpu, level).is_none());
    }
    (ram, cpu)
}

#[test]
fn fetch_permission_first_page_miss_and_second_word_miss_are_distinct() {
    for (pc, entry, mode, cause, vector, bad) in [
        (BASE, 0x7700_0005, 0x1_1200, 0x11, 2, BASE),
        (BASE, 0x0700_0005, 0x1_1200, 0x11, 2, BASE),
        (BASE, 0x8700_0005, 0x1_1200, 0x12, 2, BASE),
        (BASE, 0x0700_0005, 0x9_1200, 0x11, 2, BASE),
        (BASE, 0xf700_0005, 0x9_1300, 0x60, 4, BASE),
        (BASE + 4, 0xf700_0005, 0x1_1300, 0x60, 4, BASE + 4),
        (0xffc, 0xf700_0005, 0x1_1200, 0x61, 4, 0x1000),
    ] {
        for level in LEVELS {
            let (ram, mut cpu) = after_prefix(mapped(mode, entry), &[], Some(level));
            let words = &[0x0abc_778cu32, 0x7800_c662];
            ram.write_slice(&words[0].to_le_bytes(), GuestAddress(0xffc))
                .unwrap();
            let mut initial = regs(&cpu);
            initial.set_pc(pc);
            cpu.set_state(&CpuState::hexagon(initial.clone())).unwrap();
            let mut ctx = context(&initial);
            let ArchRegState::Hexagon(h) = &mut ctx.arch_regs else {
                unreachable!()
            };
            h.hardware = cpu.hardware().cloned().map(Box::new);
            assert!(step(&mut cpu, Some(level)).is_none());
            let hw = cpu.hardware().unwrap();
            assert_eq!(hw.read(3), pc);
            assert_eq!(hw.read(4), bad);
            assert_eq!(hw.read(6) & 0xff, cause);
            assert_eq!(regs(&cpu).r, initial.r);
            assert_eq!(cpu.current_pc(), u64::from(EVB + 4 * vector));
            assert_eq!(cpu.instruction_count(), 6);
            let f = function_at(words, level, ISA, pc.into());
            let mut mem = FlatMemory::new(0x4000);
            let result =
                SmirInterpreter::new().execute_block(&mut ctx, &mut mem, f.entry_block().unwrap());
            assert!(
                matches!(result,BlockResult::Continue(to) if to==cpu.current_pc()),
                "{pc:x} {result:?}"
            );
            let ArchRegState::Hexagon(h) = &ctx.arch_regs else {
                unreachable!()
            };
            assert_eq!(h.hardware.as_deref(), Some(hw));
            assert_eq!(h.r, initial.r);
            assert_eq!(ctx.insn_count, 0);
        }
    }
}

#[test]
fn duplicate_mmio_hit_waits_for_completion_across_checkpoint() {
    let mut initial = mapped(0x1200, 0xf71e_0001); // UART0
    initial.r[10] = 0xf700_0007;
    initial.r[11] = 0xc004_0000;
    let (ram, mut cpu) = after_prefix(initial, &[LOAD], None);
    assert!(matches!(
        cpu.step_insn().unwrap(),
        Some(VcpuExit::MmioRead {
            addr: 0xf000_0000,
            size: 4
        })
    ));
    assert_eq!(cpu.current_pc(), u64::from(START));
    let state = cpu.get_state().unwrap();
    let saved = cpu.capture_backend_context().unwrap().unwrap();
    assert_eq!(&saved.data[..8], b"RAXHS003");
    assert_eq!(saved.data[12], 0x10);
    let mut next = HexagonVcpu::new_hardware(0, ram, ISA, Endianness::Little);
    next.restore_checkpoint_context(&state, &EmulatorState::default(), Some(&saved))
        .unwrap();
    next.complete_io_in(&0x6543_21abu32.to_le_bytes());
    assert!(next.step_insn().unwrap().is_none());
    assert_eq!(next.current_pc(), u64::from(EVB + 4));
    assert_eq!(regs(&next).r[2], 0x6543_21ab);
    assert_eq!(next.hardware().unwrap().read(3), START + 4);
    assert_eq!(next.hardware().unwrap().read(6) & 0xff, 0x44);
    assert_eq!(next.instruction_count(), 7);
}

#[test]
fn fault_in_second_store_discards_the_first_before_event_entry() {
    let mut initial = mapped(0x1_1200, 0xf700_0005);
    initial.r[13] = BASE + 0x1000;
    run(&initial, &[0xa183_4200, 0xa18d_c200], |cpu, ram| {
        assert_fault(cpu, 0x71, 6, BASE + 0x1000);
        assert_eq!(
            ram.read_obj::<u32>(GuestAddress(0x2000)).unwrap(),
            0xdead_beef
        );
    });
}

#[test]
fn suspended_dual_store_publishes_the_high_physical_address_once() {
    // Slot 1 is RAM above 4 GiB. Slot 0 writes the external UART.
    let ram = Arc::new(
        GuestMemoryMmap::from_ranges(&[
            (GuestAddress(0), 0x1000),
            (GuestAddress(LOW), 0x1000),
            (GuestAddress(HIGH), 0x1000),
        ])
        .unwrap(),
    );
    for (i, w) in PREFIX
        .into_iter()
        .chain([0xa183_4200, 0xa18d_c200])
        .enumerate()
    {
        ram.write_slice(&w.to_le_bytes(), GuestAddress((4 * i) as u64))
            .unwrap();
    }
    let mut initial = mapped(0x1200, 0xf700_0001 | ((HIGH >> 11) as u32 & 0x00ff_fffe));
    initial.r[7] |= 1 << 29;
    initial.r[10] = 0xf71e_0001;
    initial.r[11] = 0x8124_0001;
    initial.r[13] = BASE + 0x1000;
    let make = || HexagonVcpu::new_hardware(0, ram.clone(), ISA, Endianness::Little);
    let mut cpu = make();
    cpu.set_state(&CpuState::hexagon(initial)).unwrap();
    for _ in PREFIX {
        assert!(cpu.step_insn().unwrap().is_none());
    }
    assert!(matches!(
        cpu.step_insn().unwrap(),
        Some(VcpuExit::MmioWrite {
            addr: 0xf000_0000,
            ..
        })
    ));
    let state = cpu.get_state().unwrap();
    let saved = cpu.capture_backend_context().unwrap().unwrap();
    assert_eq!(&saved.data[..8], b"RAXHS003");
    assert_eq!(&saved.data[12..16], &[0, 1, 0, 15]);
    let mut next = make();
    for value in [0, 1, 16] {
        let mut bad = saved.clone();
        bad.data[15] = value;
        assert!(
            next.restore_checkpoint_context(&state, &EmulatorState::default(), Some(&bad))
                .is_err()
        );
    }
    assert_eq!(ram.read_obj::<u32>(GuestAddress(HIGH)).unwrap(), 0);
    next.restore_checkpoint_context(&state, &EmulatorState::default(), Some(&saved))
        .unwrap();
    assert!(next.step_insn().unwrap().is_none());
    assert_eq!(
        ram.read_obj::<u32>(GuestAddress(HIGH)).unwrap(),
        0x1234_5678
    );
    assert_eq!(ram.read_obj::<u32>(GuestAddress(LOW)).unwrap(), 0);
    assert_eq!(next.instruction_count(), 7);
    assert_eq!(next.current_pc(), u64::from(START + 8));
}

#[test]
fn guest_file_and_high_physical_reservation_share_a_checkpoint() {
    // Reuse the hardware page geometry with Guest privilege, then
    // checkpoint after LL. The upper PA nibble must survive beside G2.
    for endian in [Endianness::Little, Endianness::Big] {
        let (ram, _) = high_case(endian, None);
        for (i, w) in [0x6202_c002u32, LL, INC, SC, 0x6a22_c012]
            .into_iter()
            .enumerate()
        {
            let bytes = match endian {
                Endianness::Little => w.to_le_bytes(),
                Endianness::Big => w.to_be_bytes(),
            };
            ram.write_slice(&bytes, GuestAddress(u64::from(START) + 4 * i as u64))
                .unwrap();
        }
        let mut initial = mapped(0x9_1200, 0xf700_0001 | ((HIGH >> 11) as u32 & 0x00ff_fffe));
        initial.r[7] |= 1 << 29;
        let make = || HexagonVcpu::new_hardware(0, ram.clone(), ISA, endian);
        let mut cpu = make();
        cpu.set_state(&CpuState::hexagon(initial)).unwrap();
        for _ in 0..PREFIX.len() + 2 {
            assert!(cpu.step_insn().unwrap().is_none());
        }
        let state = cpu.get_state().unwrap();
        let saved = cpu.capture_backend_context().unwrap().unwrap();
        assert_eq!(&saved.data[..8], b"RAXHS004");
        assert_eq!(&saved.data[12..16], &[1, 15, 0, 0]);
        let mut next = make();
        let mut bad = saved.clone();
        bad.data[12] = 0;
        assert!(
            next.restore_checkpoint_context(&state, &EmulatorState::default(), Some(&bad))
                .is_err()
        );
        assert_eq!(next.current_pc(), 0);
        next.restore_checkpoint_context(&state, &EmulatorState::default(), Some(&saved))
            .unwrap();
        for _ in 0..3 {
            assert!(next.step_insn().unwrap().is_none());
        }
        assert_eq!(regs(&next).p[0], 0xff);
        assert_eq!(regs(&next).r[18], 0x1234_5678);
        let mut bytes = [0; 4];
        ram.read_slice(&mut bytes, GuestAddress(HIGH)).unwrap();
        assert_eq!(
            bytes,
            match endian {
                Endianness::Little => 0x7654_3300u32.to_le_bytes(),
                Endianness::Big => 0x7654_3300u32.to_be_bytes(),
            }
        );
    }
}

// LLVM 22 for V68, ICINVA(R3). PRM pp.129,326,358. A fetch
// permission failure cancels invalidation, a miss is a precise event.
const ICINVA: u32 = 0x56c3_c000;

#[test]
fn icinva_reports_the_operand_on_a_miss_and_never_reads_the_target_data() {
    for mode in [0, 0x1_0000, 0x9_0000] {
        let mut initial = mapped(mode | 0x1300, 0x9700_0005);
        initial.r[3] = BASE + 0xfff;
        run(&initial, &[ICINVA], |cpu, _| {
            assert_fault(cpu, 0x62, 4, BASE + 0xfff);
            assert_eq!(regs(cpu).r, initial.r);
        });
        // The target PA is outside the RAM image, including PA[35].
        // A permitted operation uses the VA index without reading the PA.
        for permissions in [0, 0x1000_0000, 0x8000_0000, 0x9000_0000] {
            let mut initial = mapped(mode | 0x1200, permissions | 0x07ff_fffd);
            initial.r[7] |= 1 << 29;
            initial.r[3] |= 0xfff;
            run(&initial, &[ICINVA], |cpu, _| {
                assert_eq!(cpu.current_pc(), u64::from(START + 4));
                assert_eq!(regs(cpu).r, initial.r);
                assert_eq!(cpu.instruction_count(), 7);
            });
        }
    }
}

#[test]
fn icinva_duplicate_match_is_imprecise() {
    let mut initial = mapped(0x1_1200, 0x9700_0005);
    initial.r[10] = 0x9700_0007;
    initial.r[11] = 0xc004_0000;
    run(&initial, &[ICINVA], |cpu, _| {
        let hw = cpu.hardware().unwrap();
        assert_eq!(hw.read(3), START + 4);
        assert_eq!(hw.read(6) & 0xff, 0x44);
        assert_eq!(cpu.current_pc(), u64::from(EVB + 4));
        assert_eq!(cpu.instruction_count(), 7);
    });
}

#[cfg(all(
    feature = "smir-jit",
    any(target_arch = "x86_64", target_arch = "aarch64")
))]
#[test]
fn icinva_evicts_every_matching_word_only_when_permitted() {
    const NOP: u32 = 0x7f00_c000;
    // The packet at 28 spans two lines. PC 36 shares only the second
    // line, and PC 64 shares neither. The target is on a different page.
    let mut body = [NOP; 11];
    body[..3].copy_from_slice(&[ICINVA, 0x7f00_4000, 0x7800_c085]);
    for (mode, permission, enabled) in [
        (0, 0, true),
        (0x1_0000, 0x9000_0000, true),
        (0x1_0000, 0x8000_0000, false),
        (0x1_0000, 0x1000_0000, false),
        (0x9_0000, 0x8000_0000, true),
        (0x9_0000, 0, false),
    ] {
        for level in LEVELS {
            for action in [None, Some(level)] {
                let mut initial = mapped(mode | 0x1200, permission | 0x0700_0005);
                initial.r[3] = BASE + 0x3f;
                let (_, mut cpu) = after_prefix(initial.clone(), &body, None);
                let mut execute = |pc, level| {
                    initial.set_pc(pc);
                    cpu.set_state(&CpuState::hexagon(initial.clone())).unwrap();
                    let before = cpu.jit_stats().cache_hits;
                    assert!(step(&mut cpu, level).is_none());
                    assert_eq!(
                        cpu.current_pc(),
                        u64::from(pc) + if pc == 28 { 8 } else { 4 }
                    );
                    cpu.jit_stats().cache_hits - before
                };
                for pc in [28, 36, 64] {
                    assert_eq!(execute(pc, Some(level)), 0);
                }
                execute(START, action);
                for pc in [28, 36, 64] {
                    let hit = (!enabled || pc == 64) && std::env::var_os("RAX_NO_JIT").is_none();
                    assert_eq!(
                        execute(pc, Some(level)),
                        u64::from(hit),
                        "{mode:x} {permission:x} {pc}"
                    );
                }
            }
        }
    }
}

#[test]
fn l2_address_operations_translate_the_line_and_cancel_faulting_peers() {
    // L2LOCKA and L2UNLOCKA use R3, denoting 0x40000000 in ASID 0x12.
    for command in [0xa0e3_e001, 0xa663_c000] {
        let mut r = mapped(0x1300, 0x0700_0005);
        r.p[1] = 0x55;
        r.r[3] += 0x7f;
        run(&r, &[0x7800_4022, command], |cpu, _| {
            assert_fault(cpu, 0x70, 6, BASE + 0x7f);
            assert_eq!(regs(cpu).p[1], 0x55);
            assert_eq!(regs(cpu).r[2], 0x1234_5678);
        });
        for mode in [0x10000, 0x90000] {
            let r = mapped(mode | 0x1300, 0x0700_0005);
            run(&r, &[command], |cpu, _| {
                let hw = cpu.hardware().unwrap();
                assert_eq!(hw.read(6) & 255, 0x1b);
                assert_eq!(hw.read(3), START);
                assert_eq!(hw.read(18) & 0x800, 0);
                assert_eq!(regs(cpu).p[1], 0);
            });
        }
    }

    // Two virtual pages alias PA 0x8_0000_2000. Reading the physical
    // tag through set 0x40 distinguishes PA[35] from its low RAM alias.
    let mut r = mapped(0x1200, 0x0700_0005);
    r.r[7] |= 1 << 29;
    r.r[10] = r.r[6];
    r.r[11] = r.r[7] + 1;
    r.r[12] = BASE + 0x107f;
    r.r[13] = 0x4000;
    run(
        &r,
        &[0xa0e3_e001, 0xa46d_c010, 0xa66c_c000, 0xa46d_c011],
        |cpu, _| {
            let after = regs(cpu);
            assert_eq!(after.p[1], 255);
            assert_eq!(&after.r[16..18], &[0x1000_0014, 0x1000_0004]);
        },
    );

    let mut r = mapped(0x1200, 0x0700_0005);
    r.r[10] = 0x0700_0007;
    r.r[11] = 0xc004_0000;
    run(&r, &[0xa0e3_e001], |cpu, _| {
        assert_eq!(regs(cpu).p[1], 255);
        let hw = cpu.hardware().unwrap();
        assert_eq!(hw.read(3), START + 4);
        assert_eq!(hw.read(6) & 255, 0x44);
        assert_eq!(cpu.current_pc(), u64::from(EVB + 4));
    });
}

#[test]
fn jtlb_physical_bit_ten_cannot_turn_an_unrelated_entry_into_a_multiple_hit() {
    // The test_tlb_mmu firmware writes 0xc001a001_01000400 while
    // executing from a low identity page. Neither fetch nor the mapped
    // data at BASE may also match this unrelated global entry.
    for ppd in [0x400, 0x800, 0x80_0000, 0xff_fc00] {
        let mut initial = mapped(0x1_1200, 0xf700_0005);
        initial.r[10] = 0x0100_0000 | ppd;
        initial.r[11] = 0xc001_a001;
        run(&initial, &[LOAD], |cpu, _| {
            assert_eq!(cpu.current_pc(), u64::from(START + 4), "PPD {ppd:#x}");
            assert_eq!(cpu.hardware().unwrap().read(6), 0x1_1200);
            assert_eq!(regs(cpu).r[2], 0xdead_beef);
            assert_eq!(cpu.instruction_count(), 7);
        });
    }
}

#[test]
fn jtlb_empty_size_field_preserves_physical_bit_twenty_one() {
    // PPD[10] maps to PA[21]. Exercise the last full word of that
    // 4 KiB page through the CPU and the independent SMIR memory path.
    let physical = 1u64 << 21;
    let mut initial = mapped(0x1_1200, 0xf700_0400);
    initial.r[3] = BASE + 0xffc;
    for level in std::iter::once(None).chain(LEVELS.map(Some)) {
        let ram = Arc::new(
            GuestMemoryMmap::from_ranges(&[
                (GuestAddress(0), 0x1000),
                (GuestAddress(physical), 0x1000),
            ])
            .unwrap(),
        );
        for (i, word) in PREFIX.into_iter().chain([LOAD]).enumerate() {
            ram.write_slice(&word.to_le_bytes(), GuestAddress(4 * i as u64))
                .unwrap();
        }
        let bytes = 0xffac_3189u32.to_le_bytes();
        ram.write_slice(&bytes, GuestAddress(physical + 0xffc))
            .unwrap();
        let mut cpu = HexagonVcpu::new_hardware(0, ram, ISA, Endianness::Little);
        cpu.set_state(&CpuState::hexagon(initial.clone())).unwrap();
        for _ in PREFIX {
            assert!(step(&mut cpu, level).is_none());
        }
        if let Some(level) = level {
            let mut ctx = context(&regs(&cpu));
            let ArchRegState::Hexagon(h) = &mut ctx.arch_regs else {
                unreachable!()
            };
            h.hardware = cpu.hardware().cloned().map(Box::new);
            let mut mem = FlatMemory::new(physical as usize + 0x1000);
            mem.load(physical as usize + 0xffc, &bytes);
            let f = function_at(&[LOAD], level, ISA, cpu.current_pc());
            let result =
                SmirInterpreter::new().execute_block(&mut ctx, &mut mem, f.entry_block().unwrap());
            assert!(
                matches!(result, BlockResult::Exit(ExitReason::Halt)),
                "{result:?}"
            );
            let ArchRegState::Hexagon(h) = &ctx.arch_regs else {
                unreachable!()
            };
            assert_eq!(h.r[2], 0xffac_3189);
        }
        assert!(step(&mut cpu, level).is_none());
        assert_eq!(regs(&cpu).r[2], 0xffac_3189);
        assert_eq!(cpu.current_pc(), u64::from(START + 4));
    }
}
