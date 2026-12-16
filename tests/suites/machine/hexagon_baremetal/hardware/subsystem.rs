//! Board wiring tests. Words assembled by LLVM 22 for V68.
use super::*;
use rax::isa::hexagon::HexagonCore;

const ISA: HexagonIsa = HexagonIsa::V68;
const AC: u32 = 0xfc90_0000;
const FRAME: u32 = 0xfc92_1000;
const VIC: u32 = 0xfc91_0000;
const LOAD: u32 = 0x9188_c002; // r2=memw(r8)
const STORE: u32 = 0xa188_c700; // memw(r8)=r7
const NOP: u32 = 0x7f00_c000;
const WAIT: u32 = 0x6444_c000;
const SSR: u32 = 0x6702_c006;

fn board(words: &[u32], initial: &HexagonRegisters) -> HexagonVcpu {
    let endian = Endianness::Little;
    let mut cpu = HexagonCore::new(ISA, 1)
        .unwrap()
        .vcpu(0, image(words, endian), endian)
        .unwrap();
    cpu.set_state(&CpuState::hexagon(initial.clone())).unwrap();
    cpu
}

// The final packet may fault or poll a sleeping processor. Compare the
// complete S file and peripherals, even when no guest packet retires.
fn run(words: &[u32], initial: &HexagonRegisters, check: impl Fn(&HexagonVcpu)) {
    for level in LEVELS {
        let mut cpu = board(words, initial);
        let mut ctx = context(initial);
        let ArchRegState::Hexagon(h) = &mut ctx.arch_regs else {
            unreachable!()
        };
        h.hardware = cpu.hardware_snapshot().unwrap();
        let mut mem = FlatMemory::new(0x4000);
        #[cfg(all(
            feature = "smir-jit",
            any(target_arch = "x86_64", target_arch = "aarch64")
        ))]
        let mut native = board(words, initial);
        let mut from = 0;
        for (i, &word) in words.iter().enumerate() {
            if word >> 14 & 3 != 3 {
                continue;
            }
            let pc = 4 * from as u64;
            assert_eq!(cpu.current_pc(), pc);
            let f = function_at(&words[from..=i], level, ISA, pc);
            let exit = cpu.step_insn().unwrap();
            assert!(matches!(exit, None | Some(VcpuExit::Hlt)));
            let result =
                SmirInterpreter::new().execute_block(&mut ctx, &mut mem, f.entry_block().unwrap());
            assert!(
                matches!(
                    result,
                    BlockResult::Exit(ExitReason::Halt) | BlockResult::Continue(_)
                ),
                "{pc:#x} {result:?}"
            );
            let ArchRegState::Hexagon(h) = &ctx.arch_regs else {
                unreachable!()
            };
            assert_eq!(h.hardware.as_deref(), cpu.hardware(), "{pc:#x} {level:?}");
            let r = regs(&cpu);
            assert_eq!(h.r, r.r, "{pc:#x} {level:?}");
            assert_eq!(h.utimer, u64::from(r.c[30]) | (u64::from(r.c[31]) << 32));
            assert_eq!(
                (ctx.pc, ctx.insn_count),
                (cpu.current_pc(), cpu.instruction_count())
            );
            #[cfg(all(
                feature = "smir-jit",
                any(target_arch = "x86_64", target_arch = "aarch64")
            ))]
            {
                let ret = native.step_jit(level).unwrap();
                assert_eq!(ret.is_some(), exit.is_some());
                if std::env::var_os("RAX_NO_JIT").is_none() {
                    assert_eq!(native.jit_stats().fallbacks, 0, "{pc:#x} {level:?}");
                }
                assert_eq!(native.hardware(), cpu.hardware(), "{pc:#x} {level:?}");
                let n = regs(&native);
                assert_eq!(n.r, r.r);
                assert_eq!(n.c, r.c);
                assert_eq!(n.p, r.p);
                assert_eq!(n.v, r.v);
                assert_eq!(n.q, r.q);
                assert_eq!(
                    (native.current_pc(), native.instruction_count()),
                    (ctx.pc, ctx.insn_count)
                );
            }
            from = i + 1;
        }
        assert_eq!(from, words.len());
        check(&cpu);
    }
}

#[test]
fn masked_noshuf_forwarding_observes_register_semantics() {
    // ISTAT is read-only. CVAL_HI has 24 bits. Neither read should see
    // the reserved bits of its paired store.
    for (offset, value, expected) in [(0x2c, 6, 2), (0x24, 0xff12_3456, 0x12_3456)] {
        let mut r = HexagonRegisters::default();
        r.r[8] = FRAME + offset;
        r.r[7] = value;
        r.r[9] = r.r[8];
        run(&[STORE & !0x8000, LOAD, 0x9189_c003], &r, |cpu| {
            assert_eq!(&regs(cpu).r[2..4], &[expected; 2]);
        });
    }
}

#[test]
fn timer_interrupt_ends_wait_at_the_first_eligible_deadline() {
    let mut r = HexagonRegisters::default();
    r.r[1] = 0x1000;
    r.r[2] = 1 << 18; // SSR.IE
    r.r[3] = 0x10; // SYSCFG.GIE, PCYCLE disabled
    r.r[7] = 4;
    r.r[8] = VIC + 0x200;
    r.r[10] = FRAME + 0x28;
    r.r[11] = 19;
    r.r[12] = FRAME + 0x2c;
    r.r[13] = 1;
    let words = [
        0x6701_c010,
        SSR,
        0x6703_c012,
        STORE,
        0xa18a_cb00,
        0xa18c_cd00,
        WAIT,
        NOP,
    ];
    run(&words, &r, |cpu| {
        let hw = cpu.hardware().unwrap();
        assert_eq!(cpu.instruction_count(), 7);
        assert_eq!(cpu.current_pc(), 0x1048);
        assert_eq!(hw.read(3), 28);
        assert_eq!(hw.read(6) & 0xff, 0xc2);
        assert_eq!(hw.read(21) & 0x3ff, 2);
        assert_eq!((hw.read(101), hw.read(102)), (0, 4));
        assert_eq!(&regs(cpu).c[30..32], &[19, 0]);
        assert_eq!(&regs(cpu).c[14..16], &[0, 0]);
    });
    r.r[13] = 3; // timer masked
    run(&words, &r, |cpu| {
        assert_eq!(cpu.instruction_count(), 7);
        assert_eq!(cpu.current_pc(), 28);
        assert_eq!(cpu.hardware().unwrap().read(56), 0);
    });
}

#[test]
fn attached_timer_shares_the_counter_and_preserves_partial_ticks_on_restore() {
    let mut words = [NOP; 125];
    words[11] = LOAD;
    words[12] = 0x6eb8_c003; // R3=S56
    let mut r = HexagonRegisters::default();
    r.r[8] = FRAME;
    r.c[30] = u32::MAX;
    r.c[31] = 0x00ff_ffff;
    let mut cpu = board(&words, &r);
    for _ in 0..10 {
        assert!(cpu.step_insn().unwrap().is_none());
    }
    assert_eq!(regs(&cpu).c[30], u32::MAX);
    let public = cpu.get_state().unwrap();
    let raw = cpu.capture_backend_context().unwrap().unwrap();
    assert_eq!(&raw.data[..8], b"RAXHS012");
    let mut copy = board(&words, &Default::default());
    let mut sim = HexagonVcpu::new_hardware(
        0,
        image(&words, Endianness::Little),
        ISA,
        Endianness::Little,
    );
    assert!(
        sim.restore_checkpoint_context(&public, &EmulatorState::default(), Some(&raw))
            .is_err()
    );
    copy.restore_checkpoint_context(&public, &EmulatorState::default(), Some(&raw))
        .unwrap();
    for retired in 11..=125 {
        for c in [&mut cpu, &mut copy] {
            assert!(c.step_insn().unwrap().is_none());
            assert_eq!(regs(c).c[30], retired * 12 / 125 - 1);
        }
        assert_eq!(cpu.hardware(), copy.hardware());
    }
    assert_eq!(&regs(&copy).r[2..4], &[0, 0]);
    assert_eq!(&regs(&copy).c[30..32], &[11, 0]);
}

#[test]
fn forbidden_ports_are_precise_and_a_later_fault_cancels_the_first_store() {
    // Drop reset EX before inducing faults. All other slots must roll back.
    for (word, address, cause) in [
        (0x9108_c004, FRAME, 1),    // memb
        (0x9148_c004, FRAME, 1),    // memh
        (0x91c8_c004, FRAME, 1),    // memd
        (0x9208_c004, FRAME, 1),    // memw_locked
        (0x2808_c000, FRAME, 0x26), // vmem
        (STORE, FRAME + 0x10, 1),   // read-only frequency
        (LOAD, FRAME + 0x18, 1),    // reserved
    ] {
        let mut r = HexagonRegisters::default();
        r.r[2] = 1 << 31; // SSR.XE
        r.r[8] = address;
        run(&[SSR, word], &r, |cpu| {
            let hw = cpu.hardware().unwrap();
            assert_eq!(hw.read(6) & 255, cause, "word {word:#x}");
            assert_eq!((cpu.instruction_count(), hw.read(3)), (1, 4));
            if cause == 1 {
                assert_eq!(hw.read(4), address);
            }
        });
    }
    let mut r = HexagonRegisters::default();
    r.r[8] = VIC + 0x100;
    r.r[7] = u32::MAX;
    r.r[6] = FRAME + 0x10;
    run(&[SSR, STORE & !0x8000, 0xa186_c500], &r, |cpu| {
        let hw = cpu.hardware().unwrap();
        assert_eq!(
            (hw.read(6) & 255, hw.read(3), hw.read(4)),
            (1, 4, FRAME + 0x10)
        );
        assert_eq!(cpu.instruction_count(), 1);
    });
    // Put the exception handler at 0x1008, separate from the faulting packet.
    let mut handler = vec![NOP; 0x1008 / 4 + 1];
    handler[..4].copy_from_slice(&[0x6701_c010, SSR, STORE & !0x8000, 0xa186_c500]);
    handler[0x1008 / 4] = LOAD;
    r.r[1] = 0x1000;
    let mut cpu = board(&handler, &r);
    for _ in 0..3 {
        assert!(cpu.step_insn().unwrap().is_none());
    }
    assert_eq!(cpu.current_pc(), 0x1008);
    assert!(cpu.step_insn().unwrap().is_none());
    assert_eq!(regs(&cpu).r[2], 0);
}

#[test]
fn access_control_is_per_frame_for_physical_and_virtual_loads() {
    for word in [LOAD, 0x9208_e904] {
        let mut r = HexagonRegisters::default();
        r.r[8] = FRAME + 0x10;
        r.r[9] = FRAME >> 11;
        r.r[10] = AC + 0x40;
        r.r[11] = 0x3b;
        run(&[SSR, 0xa18a_cb00, word], &r, |cpu| {
            let hw = cpu.hardware().unwrap();
            assert_eq!(
                (hw.read(6) & 255, hw.read(3), hw.read(4)),
                (1, 8, FRAME + 0x10)
            );
            assert_eq!(cpu.instruction_count(), 2);
        });
        r.r[8] += 0x1000;
        r.r[9] = r.r[8] >> 11;
        run(&[SSR, 0xa18a_cb00, word], &r, |cpu| {
            assert_eq!(regs(cpu).r[if word == LOAD { 2 } else { 4 }], 19_200_000);
        });
    }
}

#[test]
fn jtlb_aliases_select_devices_after_translation_and_never_truncate_high_ram() {
    // TLBW(R5:4,R0), TLBW(R7:6,R1), SYSCFG=R15. The data descriptor is
    // deliberately cacheable, so its physical address must still select MMIO.
    let words = [0x6c04_c000, 0x6c06_c100, 0x670f_c012, LOAD];
    let mut r = HexagonRegisters::default();
    r.r[1] = 1;
    r.r[4] = 0xf700_0001;
    r.r[5] = 0xc000_0000;
    r.r[6] = 0xf700_0001 | (AC >> 11);
    r.r[7] = 0xc004_0000;
    r.r[8] = 0x4000_0000;
    r.r[15] = 1;
    run(&words, &r, |cpu| assert_eq!(regs(cpu).r[2], 19_200_000));
    let high = 0x8_fc90_0000u64;
    let mem = Arc::new(
        GuestMemoryMmap::from_ranges(&[(GuestAddress(0), 0x4000), (GuestAddress(high), 0x1000)])
            .unwrap(),
    );
    for (i, w) in words.iter().enumerate() {
        mem.write_slice(&w.to_le_bytes(), GuestAddress(4 * i as u64))
            .unwrap();
    }
    mem.write_slice(&0x7654_3210u32.to_le_bytes(), GuestAddress(high))
        .unwrap();
    r.r[7] |= 1 << 29;
    let mut cpu = HexagonCore::new(ISA, 1)
        .unwrap()
        .vcpu(0, mem, Endianness::Little)
        .unwrap();
    cpu.set_state(&CpuState::hexagon(r)).unwrap();
    for _ in words {
        assert!(cpu.step_insn().unwrap().is_none());
    }
    assert_eq!(regs(&cpu).r[2], 0x7654_3210);
}

#[test]
fn device_write_survives_suspended_uart_packet_without_early_publication() {
    let words = [STORE & !0x8000, 0xa186_c500, LOAD];
    let mut r = HexagonRegisters::default();
    r.r[8] = VIC + 0x100;
    r.r[7] = 0x1122_3344;
    r.r[6] = 0xf000_0000;
    r.r[5] = b'Z'.into();
    let mut cpu = board(&words, &r);
    let entry = cpu.hardware_snapshot().unwrap();
    assert!(matches!(
        cpu.step_insn().unwrap(),
        Some(VcpuExit::MmioWrite {
            addr: 0xf000_0000,
            ..
        })
    ));
    assert_eq!(cpu.hardware(), entry.as_deref());
    let saved = cpu.capture_backend_context().unwrap().unwrap();
    let mut copy = board(&words, &Default::default());
    copy.restore_checkpoint_context(
        &cpu.get_state().unwrap(),
        &EmulatorState::default(),
        Some(&saved),
    )
    .unwrap();
    for c in [&mut cpu, &mut copy] {
        assert_eq!(c.hardware(), entry.as_deref());
        assert!(c.step_insn().unwrap().is_none());
        assert_eq!(c.instruction_count(), 1);
        assert!(c.step_insn().unwrap().is_none());
        assert_eq!(regs(c).r[2], 0x1122_3344);
    }
    assert_eq!(cpu.hardware(), copy.hardware());
}

#[test]
fn icinva_probes_the_translation_but_fetches_never_read_a_timer() {
    // The address is unaligned and its frame offset is inaccessible.
    let mut r = HexagonRegisters::default();
    r.r[3] = FRAME + 0x19;
    run(&[SSR, 0x56c3_c000], &r, |cpu| {
        assert_eq!((cpu.current_pc(), cpu.instruction_count()), (8, 2));
        assert_eq!(cpu.hardware().unwrap().read(6), 0);
    });
    for config in [0, 2] {
        r.r[15] = config;
        let mut cpu = board(&[SSR, 0x670f_c012], &r);
        for _ in 0..2 {
            assert!(cpu.step_insn().unwrap().is_none());
        }
        let mut at = regs(&cpu);
        at.set_pc(FRAME);
        cpu.update_state(&CpuState::hexagon(at)).unwrap();
        assert!(cpu.step_insn().unwrap().is_none());
        let hw = cpu.hardware().unwrap();
        assert_eq!(
            (hw.read(6) & 255, hw.read(3), hw.read(4)),
            (1, FRAME, FRAME)
        );
        assert_eq!(cpu.instruction_count(), 2);
    }
}

#[test]
fn big_endian_word_order_and_old_simulator_images() {
    let words = [STORE, LOAD, 0x9189_c003, 0x9208_e904];
    let mut r = HexagonRegisters::default();
    r.r[7] = 0x1234_5678;
    r.r[8] = VIC + 0x100;
    r.r[9] = AC;
    for endian in [Endianness::Little, Endianness::Big] {
        let ram = image(&words, endian);
        let mut sim = HexagonVcpu::new_hardware(0, ram.clone(), ISA, endian);
        sim.set_state(&CpuState::hexagon(r.clone())).unwrap();
        let raw = sim.capture_backend_context().unwrap().unwrap();
        let mut cpu = HexagonCore::new(ISA, 1)
            .unwrap()
            .vcpu(0, ram, endian)
            .unwrap();
        cpu.restore_checkpoint_context(
            &sim.get_state().unwrap(),
            &EmulatorState::default(),
            Some(&raw),
        )
        .unwrap();
        for _ in 0..3 {
            assert!(cpu.step_insn().unwrap().is_none());
        }
        let after = regs(&cpu);
        assert_eq!(after.r[2], r.r[7]);
        let hz = 19_200_000u32;
        assert_eq!(
            after.r[3],
            if endian == Endianness::Little {
                hz
            } else {
                hz.swap_bytes()
            }
        );
        let mut arg = after;
        arg.r[9] = VIC >> 11;
        cpu.update_state(&CpuState::hexagon(arg)).unwrap();
        assert!(cpu.step_insn().unwrap().is_none());
        assert_eq!(regs(&cpu).r[4], r.r[7]);
    }
}
