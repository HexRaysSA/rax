//! Instruction fetch is an observable part of the Monitor cache. Execute
//! the same virtual packet with deliberately different backing RAM, array
//! and lifted bytes. LLVM 22 for V69 supplies the encodings below.
use super::*;

const CONFIG: u32 = 0x6700_c012;
const FIRST: u32 = 0x7800_c022;
const SECOND: u32 = 0x7800_c042;
const THIRD: u32 = 0x7800_c062;
const ICINVA: u32 = 0x56c4_c000;
const DATA_WRITE: u32 = 0x55c4_e700;
const DATA_READ: u32 = 0x55a4_c003;
const TAG_READ: u32 = 0x55e4_c003;
const KILL: u32 = 0x56c0_d000;
const CODE: u32 = 0x80;

fn program() -> Vec<u32> {
    let mut code = vec![0x7f00_c000; 64];
    code[0] = CONFIG;
    code[16..21].copy_from_slice(&[ICINVA, DATA_WRITE, DATA_READ, TAG_READ, KILL]);
    code[32] = FIRST;
    code
}

fn start() -> HexagonRegisters {
    let mut r = HexagonRegisters::default();
    r.r[0] = 2;
    r.r[4] = CODE;
    r.r[7] = THIRD;
    r
}

fn issue(cpu: &mut HexagonVcpu, pc: u32, level: Option<OptLevel>) -> HexagonRegisters {
    let mut r = regs(cpu);
    r.set_pc(pc);
    cpu.set_state(&CpuState::hexagon(r)).unwrap();
    #[cfg(all(
        feature = "smir-jit",
        any(target_arch = "x86_64", target_arch = "aarch64")
    ))]
    if let Some(level) = level {
        let before = cpu.jit_stats();
        assert!(cpu.step_jit(level).unwrap().is_none());
        if std::env::var_os("RAX_NO_JIT").is_none() {
            assert_eq!(
                cpu.jit_stats().native_packets,
                before.native_packets + 1,
                "{pc:x}"
            );
        }
        return regs(cpu);
    }
    assert!(cpu.step_insn().unwrap().is_none());
    regs(cpu)
}

#[test]
fn demand_hit_uses_filled_bytes_until_address_maintenance() {
    for isa in [
        HexagonIsa::V4,
        HexagonIsa::V5,
        HexagonIsa::V55,
        HexagonIsa::V60,
        HexagonIsa::V62,
        HexagonIsa::V65,
        HexagonIsa::V66,
        HexagonIsa::V67,
        HexagonIsa::V68,
        HexagonIsa::V69,
    ] {
        for endian in [Endianness::Little, Endianness::Big] {
            for level in [
                None,
                Some(OptLevel::O0),
                Some(OptLevel::O1),
                Some(OptLevel::O2),
            ] {
                let ram = image(&program(), endian);
                let mut cpu = HexagonVcpu::new_hardware(0, ram.clone(), isa, endian);
                cpu.set_state(&CpuState::hexagon(start())).unwrap();
                issue(&mut cpu, 0, level);
                assert_eq!(issue(&mut cpu, CODE, level).r[2], 1);
                let bytes = match endian {
                    Endianness::Little => SECOND.to_le_bytes(),
                    Endianness::Big => SECOND.to_be_bytes(),
                };
                ram.write_slice(&bytes, GuestAddress(CODE.into())).unwrap();
                assert_eq!(
                    issue(&mut cpu, CODE, level).r[2],
                    1,
                    "{isa:?} {level:?} {endian:?}"
                );
                assert_eq!(issue(&mut cpu, 0x48, level).r[3], FIRST);
                assert_eq!(issue(&mut cpu, 0x4c, level).r[3] & 2, 2);
                if matches!(
                    isa,
                    HexagonIsa::V66 | HexagonIsa::V67 | HexagonIsa::V68 | HexagonIsa::V69
                ) {
                    issue(&mut cpu, 0x44, level);
                    assert_eq!(issue(&mut cpu, CODE, level).r[2], 3);
                }
                issue(&mut cpu, 0x40, level);
                assert_eq!(issue(&mut cpu, CODE, level).r[2], 2);
                assert_eq!(issue(&mut cpu, 0x48, level).r[3], SECOND);
            }
        }
    }
}

#[test]
fn stale_smir_packet_stops_before_writing_a_register_or_counter() {
    let mut code = program();
    code[7] = 0x7f00_4000;
    code[8] = FIRST;
    for level in LEVELS {
        let mut ctx = context(&start());
        let ArchRegState::Hexagon(h) = &mut ctx.arch_regs else {
            unreachable!()
        };
        h.hardware = Some(Box::new(HexagonHardware::new(HexagonIsa::V69)));
        let mut mem = FlatMemory::new(0x4000);
        mem.load(
            0,
            &code
                .iter()
                .flat_map(|w| w.to_le_bytes())
                .collect::<Vec<_>>(),
        );
        let run =
            |pc: u64, words: &[u32], ctx: &mut rax::smir::SmirContext, mem: &mut FlatMemory| {
                let f = function_at(words, level, HexagonIsa::V69, pc);
                SmirInterpreter::new().execute_block(ctx, mem, f.entry_block().unwrap())
            };
        assert!(matches!(
            run(0, &[CONFIG], &mut ctx, &mut mem),
            BlockResult::Exit(ExitReason::Halt)
        ));
        assert!(matches!(
            run(28, &code[7..9], &mut ctx, &mut mem),
            BlockResult::Exit(ExitReason::Halt)
        ));
        mem.load(32, &SECOND.to_le_bytes());
        let stale = run(28, &[code[7], SECOND], &mut ctx, &mut mem);
        assert!(
            matches!(
                stale,
                BlockResult::Exit(ExitReason::Unsupported { addr: 28, .. })
            ),
            "{stale:?}"
        );
        assert_eq!((ctx.pc, ctx.insn_count), (28, 2));
        let ArchRegState::Hexagon(h) = &ctx.arch_regs else {
            unreachable!()
        };
        assert_eq!(h.r[2], 1);
        assert!(matches!(
            run(28, &code[7..9], &mut ctx, &mut mem),
            BlockResult::Exit(ExitReason::Halt)
        ));
        assert!(matches!(
            run(0x50, &[KILL], &mut ctx, &mut mem),
            BlockResult::Exit(ExitReason::Halt)
        ));
        assert!(matches!(
            run(28, &[code[7], SECOND], &mut ctx, &mut mem),
            BlockResult::Exit(ExitReason::Halt)
        ));
        let ArchRegState::Hexagon(h) = &ctx.arch_regs else {
            unreachable!()
        };
        assert_eq!(h.r[2], 2);
    }
}

#[test]
fn checkpoint_restores_the_instruction_image_independently_of_ram() {
    for isa in [
        HexagonIsa::V62,
        HexagonIsa::V65,
        HexagonIsa::V66,
        HexagonIsa::V68,
        HexagonIsa::V69,
    ] {
        let ram = image(&program(), Endianness::Little);
        let make = || HexagonVcpu::new_hardware(0, ram.clone(), isa, Endianness::Little);
        let mut cpu = make();
        cpu.set_state(&CpuState::hexagon(start())).unwrap();
        issue(&mut cpu, 0, None);
        issue(&mut cpu, CODE, None);
        let saved = cpu.capture_backend_context().unwrap().unwrap();
        assert_eq!(&saved.data[..8], b"RAXHS006");
        let state = cpu.get_state().unwrap();
        let emu = EmulatorState::default();
        ram.write_obj(SECOND.to_le(), GuestAddress(CODE.into()))
            .unwrap();
        let mut restored = make();
        // One 38-byte row followed by the count and {key, PA} of its origin.
        let origin = 13 + 128 * 4 + 128 * 8 + 4 * 4 + 8 + 38 + 8;
        assert_eq!(
            saved.data[origin + 2..origin + 10],
            u64::from(CODE).to_le_bytes()
        );
        for (byte, mask) in [
            (origin, 1),
            (origin + 2, 1),
            (origin + 2, 0x20),
            (origin + 6, 0x10),
        ] {
            let mut damaged = saved.clone();
            damaged.data[byte] ^= mask;
            assert!(
                restored
                    .restore_checkpoint_context(&state, &emu, Some(&damaged))
                    .is_err(),
                "{isa:?} {byte}"
            );
            assert_eq!(restored.current_pc(), 0);
            assert_eq!(restored.hardware(), Some(&HexagonHardware::new(isa)));
        }
        restored
            .restore_checkpoint_context(&state, &emu, Some(&saved))
            .unwrap();
        assert_eq!(
            restored.capture_backend_context().unwrap().unwrap().data,
            saved.data
        );
        assert_eq!(issue(&mut restored, CODE, Some(OptLevel::O2)).r[2], 1);
        issue(&mut restored, 0x50, None);
        assert_eq!(issue(&mut restored, CODE, Some(OptLevel::O2)).r[2], 2);
    }
}

const VA: u32 = 0x4000_0000;
const LOW: u64 = 0x2000;
const HIGH: u64 = 0x8_0000_2000;

fn paged(
    isa: HexagonIsa,
    cache: u32,
    level: Option<OptLevel>,
) -> (HexagonVcpu, Arc<GuestMemoryMmap>) {
    let ram = Arc::new(
        GuestMemoryMmap::from_ranges(&[(GuestAddress(0), 0x4000), (GuestAddress(HIGH), 0x1000)])
            .unwrap(),
    );
    // Map the code and operand pages, clear EX, enable the JTLB and I$.
    // The following two words permit changing the PTE and dropping privilege.
    let setup = [
        0x6c04_c000u32,
        0x6c06_c800,
        0x6700_c006,
        0x670f_c012,
        0x6c0a_c800,
        0x6701_c006,
    ];
    for (i, w) in setup.into_iter().enumerate() {
        ram.write_obj(w.to_le(), GuestAddress(i as u64 * 4))
            .unwrap();
    }
    ram.write_obj(FIRST.to_le(), GuestAddress(LOW)).unwrap();
    ram.write_obj(SECOND.to_le(), GuestAddress(HIGH)).unwrap();
    let mut r = HexagonRegisters::default();
    r.r[1] = 0x10000;
    r.r[4] = 0xf700_0001;
    r.r[5] = 0xc000_0000;
    r.r[6] = 0xf000_0005 | (cache << 24);
    r.r[7] = 0xc004_0000;
    r.r[8] = 1;
    r.r[10] = r.r[6];
    r.r[11] = 0xe004_0000;
    r.r[15] = 3;
    let mut cpu = HexagonVcpu::new_hardware(0, ram.clone(), isa, Endianness::Little);
    cpu.set_state(&CpuState::hexagon(r)).unwrap();
    for pc in [0, 4, 8, 12] {
        issue(&mut cpu, pc, level);
    }
    (cpu, ram)
}

#[test]
fn equal_read_port_tags_do_not_alias_physical_bit_35() {
    for isa in [
        HexagonIsa::V65,
        HexagonIsa::V66,
        HexagonIsa::V67,
        HexagonIsa::V68,
    ] {
        for level in [
            None,
            Some(OptLevel::O0),
            Some(OptLevel::O1),
            Some(OptLevel::O2),
        ] {
            let (mut cpu, _) = paged(isa, 7, level);
            assert_eq!(issue(&mut cpu, VA, level).r[2], 1);
            issue(&mut cpu, 16, level);
            assert_eq!(issue(&mut cpu, VA, level).r[2], 2, "{isa:?}");
            let saved = cpu.capture_backend_context().unwrap().unwrap();
            assert_eq!(&saved.data[..8], b"RAXHS006");
        }
    }
}

#[test]
fn instruction_caching_depends_on_the_page_policy() {
    for (cache, expected) in [(0, 1), (1, 1), (4, 2), (5, 1), (6, 2), (7, 1)] {
        let level = Some(OptLevel::O2);
        let (mut cpu, ram) = paged(HexagonIsa::V69, cache, level);
        assert_eq!(issue(&mut cpu, VA, level).r[2], 1);
        ram.write_obj(SECOND.to_le(), GuestAddress(LOW)).unwrap();
        assert_eq!(issue(&mut cpu, VA, level).r[2], expected, "C={cache}");
    }
}

#[test]
fn cached_virtual_hit_still_requires_execute_permission() {
    for (permission, cause) in [(0x7000_0000, 0x11), (0x8000_0000, 0x12)] {
        let (mut cpu, _) = paged(HexagonIsa::V69, 7, None);
        let mut r = issue(&mut cpu, VA, None);
        r.r[10] = permission | 0x0700_0005;
        r.r[11] = 0xc004_0000;
        cpu.set_state(&CpuState::hexagon(r)).unwrap();
        issue(&mut cpu, 16, None);
        issue(&mut cpu, 20, None);
        let count = cpu.instruction_count();
        let mut r = regs(&cpu);
        r.r[2] = 0xdead_beef;
        r.set_pc(VA);
        cpu.set_state(&CpuState::hexagon(r)).unwrap();
        assert!(cpu.step_insn().unwrap().is_none());
        let hw = cpu.hardware().unwrap();
        assert_eq!(hw.read(3), VA);
        assert_eq!(hw.read(4), VA);
        assert_eq!(hw.read(6) & 255, cause);
        assert_eq!(regs(&cpu).r[2], 0xdead_beef);
        assert_eq!(cpu.instruction_count(), count);
    }
}

#[test]
fn an_asid_change_hides_a_private_virtual_line_but_not_a_global_one() {
    // Program local and global tag values explicitly. No JTLB walk
    // occurs in this test, so the only change is the current ASID.
    for global in [false, true] {
        let mut code = program();
        code[21] = 0x55c4_c600; // ictagw(R4,R6)
        code[22] = 0x6701_c006; // SSR=R1
        let mut initial = start();
        initial.r[1] = 0x1200;
        initial.r[6] = 0x4000_0000 | if global { 1 << 27 } else { 0x12 << 20 };
        let ram = image(&code, Endianness::Little);
        let mut cpu = HexagonVcpu::new_hardware(0, ram, HexagonIsa::V69, Endianness::Little);
        cpu.set_state(&CpuState::hexagon(initial)).unwrap();
        let level = Some(OptLevel::O2);
        for pc in [0x44, 0x54] {
            issue(&mut cpu, pc, level);
        }
        assert_eq!(cpu.hardware().unwrap().cached_instruction_word(CODE), None);
        issue(&mut cpu, 0, level);
        let hw = cpu.hardware().unwrap();
        assert_eq!(hw.cached_instruction_word(CODE + 1), None);
        assert_eq!(hw.cached_instruction_word(CODE), global.then_some(THIRD));
        issue(&mut cpu, 0x58, level);
        let before = cpu.capture_backend_context().unwrap().unwrap();
        assert_eq!(
            cpu.hardware().unwrap().cached_instruction_word(CODE),
            Some(THIRD)
        );
        assert_eq!(
            before.data,
            cpu.capture_backend_context().unwrap().unwrap().data
        );
        assert_eq!(issue(&mut cpu, CODE, level).r[2], 3);
    }
}

#[test]
fn a_mapped_word_at_the_end_of_an_incomplete_line_can_retire() {
    // A speculative 32-byte fill cannot impose a new 32-byte mapping
    // requirement on an otherwise readable four-byte instruction.
    let ram = Arc::new(GuestMemoryMmap::from_ranges(&[(GuestAddress(0), 0x84)]).unwrap());
    ram.write_obj(CONFIG.to_le(), GuestAddress(0)).unwrap();
    ram.write_obj(FIRST.to_le(), GuestAddress(CODE.into()))
        .unwrap();
    let mut cpu = HexagonVcpu::new_hardware(0, ram.clone(), HexagonIsa::V69, Endianness::Little);
    cpu.set_state(&CpuState::hexagon(start())).unwrap();
    issue(&mut cpu, 0, None);
    assert_eq!(issue(&mut cpu, CODE, None).r[2], 1);
    assert_eq!(cpu.hardware().unwrap().cached_instruction_word(CODE), None);
    ram.write_obj(SECOND.to_le(), GuestAddress(CODE.into()))
        .unwrap();
    assert_eq!(issue(&mut cpu, CODE, None).r[2], 2);
}

#[test]
fn a_fill_and_array_writes_publish_the_same_state_in_lifted_packets() {
    let code = program();
    for isa in [HexagonIsa::V66, HexagonIsa::V68, HexagonIsa::V69] {
        for level in LEVELS {
            let initial = start();
            let ram = image(&code, Endianness::Little);
            let mut cpu = HexagonVcpu::new_hardware(0, ram.clone(), isa, Endianness::Little);
            cpu.set_state(&CpuState::hexagon(initial.clone())).unwrap();
            let mut ctx = context(&initial);
            let ArchRegState::Hexagon(h) = &mut ctx.arch_regs else {
                unreachable!()
            };
            h.hardware = Some(Box::new(HexagonHardware::new(isa)));
            let mut mem = FlatMemory::new(0x4000);
            mem.load(
                0,
                &code
                    .iter()
                    .flat_map(|w| w.to_le_bytes())
                    .collect::<Vec<_>>(),
            );
            for (pc, word) in [
                (0, CONFIG),
                (CODE, FIRST),
                (0x48, DATA_READ),
                (0x44, DATA_WRITE),
                (CODE, THIRD),
                (0x40, ICINVA),
                (CODE, SECOND),
            ] {
                if pc == 0x48 {
                    ram.write_obj(SECOND.to_le(), GuestAddress(CODE.into()))
                        .unwrap();
                    mem.load(CODE as usize, &SECOND.to_le_bytes());
                }
                let after = issue(&mut cpu, pc, Some(level));
                let f = function_at(&[word], level, isa, pc.into());
                let result = SmirInterpreter::new().execute_block(
                    &mut ctx,
                    &mut mem,
                    f.entry_block().unwrap(),
                );
                assert!(
                    matches!(result, BlockResult::Exit(ExitReason::Halt)),
                    "{pc:x} {result:?}"
                );
                let ArchRegState::Hexagon(h) = &ctx.arch_regs else {
                    unreachable!()
                };
                assert_eq!(h.r, after.r);
                assert_eq!(
                    h.hardware.as_deref(),
                    cpu.hardware(),
                    "{pc:x} {isa:?} {level:?}"
                );
                assert_eq!(
                    (ctx.pc, ctx.insn_count),
                    (cpu.current_pc(), cpu.instruction_count())
                );
            }
        }
    }
}

#[test]
fn active_cache_rejects_missing_or_malformed_packet_images_before_execution() {
    use HexagonIsa::V69;
    use rax::smir::OpKind;
    let mut ctx = context(&start());
    let ArchRegState::Hexagon(h) = &mut ctx.arch_regs else {
        unreachable!()
    };
    h.hardware = Some(Box::new(HexagonHardware::new(V69)));
    let mut mem = FlatMemory::new(0x4000);
    mem.load(CODE as usize, &FIRST.to_le_bytes());
    let run =
        |block: &rax::smir::ir::SmirBlock,
         ctx: &mut rax::smir::SmirContext,
         mem: &mut FlatMemory| SmirInterpreter::new().execute_block(ctx, mem, block);
    let enable = function_at(&[CONFIG], OptLevel::O0, V69, 0);
    assert!(matches!(
        run(enable.entry_block().unwrap(), &mut ctx, &mut mem),
        BlockResult::Exit(ExitReason::Halt)
    ));
    for replacement in [
        OpKind::HexagonPacketCommit,
        OpKind::HexagonEncodedCommit {
            isa: V69,
            words: [FIRST, SECOND, 0, 0],
        },
        OpKind::HexagonEncodedCommit {
            isa: V69,
            words: [FIRST & !0x8000, 0, 0, 0],
        },
        OpKind::HexagonEncodedCommit {
            isa: HexagonIsa::V68,
            words: [FIRST, 0, 0, 0],
        },
    ] {
        let f = function_at(&[FIRST], OptLevel::O2, V69, CODE.into());
        let mut block = f.entry_block().unwrap().clone();
        block.ops.last_mut().unwrap().kind = replacement;
        let result = run(&block, &mut ctx, &mut mem);
        assert!(
            matches!(
                result,
                BlockResult::Exit(ExitReason::Unsupported { addr: 0x80, .. })
            ),
            "{result:?}"
        );
        assert_eq!((ctx.pc, ctx.insn_count), (u64::from(CODE), 1));
        let ArchRegState::Hexagon(h) = &ctx.arch_regs else {
            unreachable!()
        };
        assert_eq!(h.r[2], 0);
        assert_eq!(
            h.hardware.as_ref().unwrap().cached_instruction_word(CODE),
            None
        );
    }
}
