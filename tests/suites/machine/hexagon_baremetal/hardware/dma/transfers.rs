//! Independent descriptor layouts from Qualcomm hexagon-arch-tests test_dma.rs.
use super::*;
use rax::smir::ir::memory::SmirMemory;

const START: u32 = 0xa601_c020; // DMSTART(R1)
const LINK: u32 = 0xa601_c240; // DMLINK(R1,R2)
const WAIT: u32 = 0xa800_c023; // R3=DMWAIT
const POLL: u32 = 0xa800_c044; // R4=DMPOLL
const PAUSE: u32 = 0xa800_c065; // R5=DMPAUSE
const RESUME: u32 = 0xa605_c080; // DMRESUME(R5)
const DONE: u32 = 1 << 31;

fn put(memory: &mut [u8], at: usize, words: &[u32]) {
    for (chunk, word) in memory[at..].chunks_exact_mut(4).zip(words) {
        chunk.copy_from_slice(&word.to_le_bytes());
    }
}

fn word(memory: &[u8], at: usize) -> u32 {
    u32::from_le_bytes(memory[at..at + 4].try_into().unwrap())
}

fn prepared(program: &[u32]) -> (Vec<u8>, HexagonRegisters) {
    let mut ram = vec![0; 0x4000];
    put(&mut ram, 0, program);
    let mut r = HexagonRegisters::default();
    r.r[1] = 0x100;
    r.r[2] = 0x120;
    r.r[3..6].fill(u32::MAX);
    for (i, b) in ram[0x800..0x1800].iter_mut().enumerate() {
        *b = (i as u8).wrapping_mul(37).wrapping_add(0x31);
    }
    ram[0x1800..].fill(0xa5);
    (ram, r)
}

#[test]
fn dma_user_linked_linear_and_strided_copies() {
    let program = [START, LINK, WAIT, POLL, PAUSE, RESUME];
    let (mut original, initial) = prepared(&program);
    put(&mut original, 0x100, &[0, 0x2000_001d, 0xff3, 0x1ff7]);
    put(
        &mut original,
        0x120,
        &[
            0,
            0x5100_0000,
            0x801,
            0x2103,
            0,
            (7 << 16) | 37,
            (71 << 16) | 61,
            0,
        ],
    );
    let mut expected = original.clone();
    put(&mut expected, 0x100, &[0x120, 0xa000_001d]);
    put(&mut expected, 0x124, &[0xd100_0000]);
    expected.copy_within(0xff3..0xff3 + 29, 0x1ff7);
    for n in 0..7 {
        let start = 0x801 + 61 * n;
        expected.copy_within(start..start + 37, 0x2103 + 71 * n);
    }
    for isa in [HexagonIsa::V68, HexagonIsa::V69] {
        for level in LEVELS {
            let make = || {
                let ram = image(&[], Endianness::Little);
                ram.write_slice(&original, GuestAddress(0)).unwrap();
                let mut cpu = HexagonVcpu::new(0, ram.clone(), isa, Endianness::Little);
                cpu.set_state(&CpuState::hexagon(initial.clone())).unwrap();
                (cpu, ram)
            };
            let (mut cpu, ram) = make();
            let mut ctx = context(&initial);
            let mut mem = FlatMemory::new(original.len());
            mem.write(0, &original).unwrap();
            let mut actual = vec![0; original.len()];
            let mut other = actual.clone();
            #[cfg(all(
                feature = "smir-jit",
                any(target_arch = "x86_64", target_arch = "aarch64")
            ))]
            let (mut native, nram) = make();
            for (i, &insn) in program.iter().enumerate() {
                assert!(cpu.step_insn().unwrap().is_none(), "{insn:x}");
                let after = regs(&cpu);
                let f = function_at(&[insn], level, isa, 4 * i as u64);
                let result = SmirInterpreter::new().execute_block(
                    &mut ctx,
                    &mut mem,
                    f.entry_block().unwrap(),
                );
                assert!(
                    matches!(result, BlockResult::Exit(ExitReason::Halt)),
                    "{result:?}"
                );
                let ArchRegState::Hexagon(h) = &ctx.arch_regs else {
                    unreachable!()
                };
                assert_eq!(h.r, after.r);
                assert_eq!(&h.dma, cpu.dma());
                ram.read_slice(&mut actual, GuestAddress(0)).unwrap();
                mem.read(0, &mut other).unwrap();
                assert!(actual == other, "SMIR after {insn:x}");
                #[cfg(all(
                    feature = "smir-jit",
                    any(target_arch = "x86_64", target_arch = "aarch64")
                ))]
                {
                    assert!(native.step_jit(level).unwrap().is_none());
                    if std::env::var_os("RAX_NO_JIT").is_none() {
                        assert_eq!(native.jit_stats().native_packets, i as u64 + 1);
                    }
                    assert_eq!(regs(&native).r, after.r);
                    assert_eq!(native.dma(), cpu.dma());
                    nram.read_slice(&mut other, GuestAddress(0)).unwrap();
                    assert!(actual == other, "native after {insn:x}");
                }
            }
            assert_eq!(&regs(&cpu).r[3..6], &[0, 0, 0]);
            assert_eq!(word(&actual, 0x104) & DONE, DONE);
            assert!(
                actual == expected,
                "first mismatch at {:?}",
                actual.iter().zip(&expected).position(|(a, b)| a != b)
            );
        }
    }
}

fn primary(data: &[u8], r: &HexagonRegisters) -> (HexagonVcpu, Arc<GuestMemoryMmap>) {
    let ram = image(&[], Endianness::Little);
    ram.write_slice(data, GuestAddress(0)).unwrap();
    let mut cpu = HexagonVcpu::new(0, ram.clone(), HexagonIsa::V68, Endianness::Little);
    cpu.set_state(&CpuState::hexagon(r.clone())).unwrap();
    (cpu, ram)
}

#[test]
fn busy_checkpoint_restores_exact_progress_and_rejects_bad_envelopes() {
    let (mut original, r) = prepared(&[START, 0x7f00_c000, WAIT]);
    put(
        &mut original,
        0x100,
        &[
            0,
            0x0100_0000,
            0x800,
            0x2100,
            0,
            (3 << 16) | 500,
            (600 << 16) | 520,
            0,
        ],
    );
    let (mut cpu, ram) = primary(&original, &r);
    for _ in 0..2 {
        assert!(cpu.step_insn().unwrap().is_none());
    }
    let mut memory = vec![0; original.len()];
    ram.read_slice(&mut memory, GuestAddress(0)).unwrap();
    assert_eq!(&memory[0x2100..0x2200], &original[0x800..0x900]);
    assert_eq!(memory[0x2200], 0xa5);
    assert_eq!(word(&memory, 0x104) & DONE, 0);
    let record = cpu.capture_backend_context().unwrap().unwrap();
    let state = cpu.get_state().unwrap();
    assert_eq!(&record.data[..8], b"RAXHD002");
    assert_eq!(word(&record.data, 12), 0x101);
    assert_eq!(word(&record.data, 20), 256);
    let (mut restored, copy) = primary(&memory, &r);
    let before = restored.capture_backend_context().unwrap().unwrap();
    for (offset, value) in [
        (8, 0),
        (12, 0),
        (12, 0x103),
        (12, 0x1111_1115),
        (16, 2),
        (20, u32::MAX),
        (24, 1),
        (24, 2),
    ] {
        let mut bad = record.clone();
        put(&mut bad.data, offset, &[value]);
        assert!(
            restored
                .restore_checkpoint_context(&state, &EmulatorState::default(), Some(&bad))
                .is_err(),
            "{offset} {value}"
        );
        assert_eq!(
            before.data,
            restored.capture_backend_context().unwrap().unwrap().data
        );
    }
    restored
        .restore_checkpoint_context(&state, &EmulatorState::default(), Some(&record))
        .unwrap();
    assert_eq!(restored.dma(), cpu.dma());
    // Changing bytes after publication exposes a restart from offset zero.
    copy.write_slice(&[0x21; 256], GuestAddress(0x800)).unwrap();
    assert!(restored.step_insn().unwrap().is_none());
    copy.read_slice(&mut memory, GuestAddress(0)).unwrap();
    for row in 0..3 {
        let src = 0x800 + row * 520;
        let dst = 0x2100 + row * 600;
        assert_eq!(&memory[dst..dst + 500], &original[src..src + 500]);
        assert_eq!(&memory[dst + 500..dst + 600], &[0xa5; 100]);
    }
    assert_eq!(word(&memory, 0x104), 0x8100_0000);
    assert_eq!(regs(&restored).r[3], 0);
    assert_eq!(restored.dma().configuration(0), 0);
    assert_eq!(
        &restored.capture_backend_context().unwrap().unwrap().data[..5],
        b"RAXHX"
    );
}

#[test]
fn malformed_dma_is_sticky_until_paused_and_restores_from_dm0() {
    let program = [
        START,
        POLL,
        0xa602_c020,
        LINK,
        0xa602_c080,
        PAUSE,
        RESUME,
        WAIT,
        PAUSE,
        0xa602_c020,
        WAIT,
    ];
    for (offset, info, attr, strides) in [
        (0, 0x0200_0000, 0, 0x0040_0040),
        (0, 0x0100_0000, 0, 0x0020_0040),
        (0, 0x0100_0000, 0, 0x0040_0020),
        (0, 0x0100_0000, 1, 0x0040_0040),
        (16, 0x0100_0000, 0, 0x0040_0040),
    ] {
        let (mut original, mut r) = prepared(&program);
        r.r[1] += offset;
        r.r[2] = 0x140;
        put(
            &mut original,
            r.r[1] as usize,
            &[0, info, 0x800, 0x2000, attr, 0x0002_0040, strides, 0],
        );
        put(&mut original, 0x140, &[0, 4, 0x800, 0x2000]);
        let (mut cpu, ram) = primary(&original, &r);
        for (i, &insn) in program.iter().enumerate() {
            assert!(cpu.step_insn().unwrap().is_none(), "{insn:x}");
            if i >= 1 {
                assert_eq!(cpu.dma().configuration(4), 1);
                let status = match i {
                    5 | 8 | 10 => 0,
                    9 => 0x141,
                    _ => r.r[1] | 2,
                };
                assert_eq!(cpu.dma().configuration(0), status, "{i}");
            }
            if i < 10 {
                assert_eq!(
                    ram.read_obj::<u32>(GuestAddress(0x2000)).unwrap(),
                    0xa5a5_a5a5
                );
            }
        }
        assert_eq!(regs(&cpu).r[4], r.r[1] | 2);
        assert_eq!(regs(&cpu).r[5], r.r[1] | 2);
        assert_eq!(
            ram.read_obj::<u32>(GuestAddress(u64::from(r.r[1])))
                .unwrap(),
            0
        );
        assert_eq!(
            ram.read_obj::<u32>(GuestAddress(0x2000)).unwrap(),
            word(&original, 0x800)
        );
    }
}

#[test]
fn revision_and_privilege_cover_all_user_commands() {
    use HexagonIsa::*;
    for word in [START, LINK, WAIT, POLL, PAUSE, RESUME] {
        for isa in [V4, V5, V55, V60, V62, V65, V66, V67, V68, V69] {
            for ssr in [0, 0x10000, 0x90000] {
                let program = [0x6707_c006, word];
                let mut r = HexagonRegisters::default();
                r.r[7] = ssr;
                if matches!(isa, V68 | V69) {
                    let (_, hw) = traced_revision(&program, r, isa);
                    assert_eq!(hw.read(6), ssr);
                } else {
                    let mut cpu = HexagonVcpu::new_hardware(
                        0,
                        image(&program, Endianness::Little),
                        isa,
                        Endianness::Little,
                    );
                    cpu.set_state(&CpuState::hexagon(r)).unwrap();
                    for _ in 0..2 {
                        assert!(cpu.step_insn().unwrap().is_none());
                    }
                    assert_eq!(cpu.hardware().unwrap().read(6) & 255, 0x15);
                }
            }
        }
    }
}

fn examine(
    program: &[u32],
    original: &[u8],
    initial: &HexagonRegisters,
    check: impl Fn(&HexagonVcpu, &[u8]),
) {
    let isa = HexagonIsa::V68;
    for level in [
        None,
        Some(OptLevel::O0),
        Some(OptLevel::O1),
        Some(OptLevel::O2),
    ] {
        let ram = image(&[], Endianness::Little);
        ram.write_slice(original, GuestAddress(0)).unwrap();
        let mut cpu = HexagonVcpu::new_hardware(0, ram.clone(), isa, Endianness::Little);
        cpu.set_state(&CpuState::hexagon(initial.clone())).unwrap();
        let mut ctx = context(initial);
        let ArchRegState::Hexagon(h) = &mut ctx.arch_regs else {
            unreachable!()
        };
        h.hardware = Some(Box::new(HexagonHardware::new(isa)));
        let mut mem = FlatMemory::new(original.len());
        mem.write(0, original).unwrap();
        let mut actual = vec![0; original.len()];
        let mut other = actual.clone();
        for &insn in program {
            let pc = cpu.current_pc();
            assert_eq!(word(original, pc as usize), insn, "{pc:x}");
            #[cfg(all(
                feature = "smir-jit",
                any(target_arch = "x86_64", target_arch = "aarch64")
            ))]
            let native = level;
            #[cfg(not(all(
                feature = "smir-jit",
                any(target_arch = "x86_64", target_arch = "aarch64")
            )))]
            let native: Option<OptLevel> = None;
            #[cfg(all(
                feature = "smir-jit",
                any(target_arch = "x86_64", target_arch = "aarch64")
            ))]
            if let Some(level) = native {
                assert!(cpu.step_jit(level).unwrap().is_none());
                if std::env::var_os("RAX_NO_JIT").is_none() {
                    assert_eq!(cpu.jit_stats().fallbacks, 0);
                }
            }
            if native.is_none() {
                assert!(cpu.step_insn().unwrap().is_none());
            }
            ram.read_slice(&mut actual, GuestAddress(0)).unwrap();
            if let Some(level) = level {
                let f = function_at(&[insn], level, isa, pc);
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
                assert_eq!(h.r, regs(&cpu).r, "{insn:x}");
                assert_eq!(h.hardware.as_deref(), cpu.hardware(), "{pc:x} {level:?}");
                assert_eq!(&h.dma, cpu.dma());
                assert_eq!(
                    (ctx.pc, ctx.insn_count),
                    (cpu.current_pc(), cpu.instruction_count())
                );
                mem.read(0, &mut other).unwrap();
                assert!(actual == other, "{level:?} after {insn:x}");
            }
        }
        check(&cpu, &actual);
    }
}

#[test]
fn dma_uses_user_permissions_even_for_monitor_and_faults_on_wait() {
    const DESC: u32 = 0x4000_0000;
    const SOURCE: u32 = DESC + 0x1000;
    const DEST: u32 = DESC + 0x2000;
    // Allow only the required XWRU bits. Execute permission is absent
    // everywhere but the instruction page.
    for (desc, source, dest, cause, badva) in [
        (7, 3, 5, 0, 0),
        (5, 3, 5, 0x22, DESC),
        (3, 3, 5, 0x23, DESC),
        (6, 3, 5, 0x24, DESC),
        (7, 1, 5, 0x22, SOURCE),
        (7, 2, 5, 0x24, SOURCE),
        (7, 3, 1, 0x23, DEST),
        (7, 3, 4, 0x25, DEST),
        (0, 3, 5, 0x70, DESC),
        (7, 0, 5, 0x70, SOURCE),
        (7, 3, 0, 0x71, DEST),
    ] {
        let program = [
            0x6c04_c000,
            0x6c06_c800,
            0x6c0a_c900,
            0x6c0c_d000,
            0x670e_c010,
            0x670f_c012,
            0x6711_c006,
            START,
            WAIT,
        ];
        let (mut original, mut r) = prepared(&program);
        r.r[1] = DESC;
        r.r[4] = 0xf700_0001;
        r.r[5] = 0xc000_0000;
        for (page, index, permissions) in [(1, 6, desc), (2, 10, source), (3, 12, dest)] {
            r.r[index] = permissions << 28 | 0x0700_0001 | page << 1;
            r.r[index + 1] = if permissions == 0 {
                0
            } else {
                0xc004_0000 + (page - 1)
            };
        }
        r.r[8] = 1;
        r.r[9] = 2;
        r.r[16] = 3;
        r.r[14] = 0x800;
        r.r[15] = 1;
        put(&mut original, 0x1000, &[0, 0x3000_0025, SOURCE, DEST]);
        original[0x2000..0x2025].fill(0x71);
        examine(&program, &original, &r, |cpu, mem| {
            let hw = cpu.hardware().unwrap();
            assert_eq!(hw.read(6) & 0xff, cause, "{desc} {source} {dest}");
            if cause == 0 {
                assert_eq!(cpu.current_pc(), 36);
                assert_eq!(regs(cpu).r[3], 0);
                assert_eq!(&mem[0x3000..0x3025], &[0x71; 37]);
                assert_eq!(word(mem, 0x1004), 0xb000_0025);
            } else {
                assert_eq!(hw.read(3), 32);
                assert_eq!(hw.read(4), badva);
                assert_eq!(cpu.current_pc(), if cause >= 0x70 { 0x818 } else { 0x808 });
                assert_eq!(cpu.instruction_count(), 8);
                assert_eq!(regs(cpu).r[3], u32::MAX);
                assert_eq!(cpu.dma().configuration(0), DESC | 1);
                assert_eq!(word(mem, 0x1004), 0x3000_0025);
                assert_eq!(&mem[0x3000..0x3025], &[0xa5; 37]);
            }
        });
    }
}

#[test]
fn dma_writes_break_reservations_including_same_value_and_done_stores() {
    // R2=memw_locked(R3), DMSTART(R1), NOP, memw_locked(R3,P0)=R2.
    let program = [0x9203_c002, START, 0x7f00_c000, 0xa0a3_c200];
    for (address, success) in [(0x2000, 0), (0x104, 0), (0x2040, 0xff)] {
        let (mut original, mut r) = prepared(&program);
        r.r[3] = address;
        put(&mut original, 0x100, &[0, 4, 0x800, 0x2000]);
        original[0x800..0x804].fill(0xa5);
        examine(&program, &original, &r, |cpu, mem| {
            assert_eq!(regs(cpu).p[0], success, "{address:x}");
            assert_eq!(word(mem, 0x104), DONE | 4);
            assert_eq!(word(mem, 0x2000), 0xa5a5_a5a5);
        });
    }
}

#[test]
fn dma_fault_is_reported_once_and_error_state_remains_visible() {
    // The first Poll enters vector 2. A second Poll there observes the
    // stopped engine. A repeated exception would enter the double-fault path.
    let setup = [0x6707_c006, 0x6708_c010, 0xa809_cac0, START, POLL];
    let handler = [POLL, WAIT, PAUSE, 0xa80b_c0ac, 0xa80b_c0c0, 0xa80b_c0ad];
    let (mut original, mut r) = prepared(&setup);
    put(&mut original, 0x808, &handler);
    r.r[8] = 0x800;
    r.r[9] = 2;
    r.r[10] = 0x240;
    r.r[11] = 4;
    put(&mut original, 0x100, &[0, 0x0200_0000, 0x800, 0x2000]);
    let program: Vec<_> = setup.into_iter().chain(handler).collect();
    examine(&program, &original, &r, |cpu, mem| {
        assert_eq!(cpu.hardware().unwrap().read(6) & 255, 0x28);
        assert_eq!(cpu.hardware().unwrap().read(3), 16);
        assert_eq!(&regs(cpu).r[3..6], &[0x102; 3]);
        assert_eq!(&regs(cpu).r[12..14], &[1, 0]);
        assert_eq!(cpu.dma().configuration(0), 0);
        assert_eq!(cpu.dma().configuration(4), 0);
        assert_eq!(word(mem, 0x104), 0x0200_0000);
    });
}

#[test]
fn descriptors_follow_guest_byte_order_and_payloads_remain_bytes() {
    let program = [0x5480_c10c, 0xa606_c020, WAIT]; // VMNEWMAP then DMSTART(R6)
    for endian in [Endianness::Little, Endianness::Big] {
        let ram = image(&program, endian);
        let mut r = HexagonRegisters::default();
        r.r[0] = 0x2000;
        r.r[1] = 1;
        r.r[6] = 0x100;
        let encode = |x: u32| match endian {
            Endianness::Little => x.to_le_bytes(),
            Endianness::Big => x.to_be_bytes(),
        };
        // Bootstrap is supervisor-only. Install an XWRU first page and
        // a write-only User destination before touching a descriptor.
        for (at, value) in [(0x2000, 0x3000), (0x3000, 0xe20), (0x3004, 0x1420)] {
            ram.write_slice(&encode(value), GuestAddress(at)).unwrap();
        }
        for (i, x) in [0, 5, 0x801, 0x1803].into_iter().enumerate() {
            ram.write_slice(&encode(x), GuestAddress(0x100 + i as u64 * 4))
                .unwrap();
        }
        ram.write_slice(&[1, 2, 3, 4, 5], GuestAddress(0x801))
            .unwrap();
        let mut cpu = HexagonVcpu::new_hvm(0, ram.clone(), HexagonIsa::V69, endian);
        cpu.set_state(&CpuState::hexagon(r)).unwrap();
        for _ in 0..2 {
            assert!(cpu.step_insn().unwrap().is_none());
        }
        let checkpoint = cpu.capture_backend_context().unwrap().unwrap();
        assert_eq!(&checkpoint.data[..8], b"RAXHD002");
        let mut other = HexagonVcpu::new_hvm(0, ram.clone(), HexagonIsa::V69, endian);
        other
            .restore_checkpoint_context(
                &cpu.get_state().unwrap(),
                &EmulatorState::default(),
                Some(&checkpoint),
            )
            .unwrap();
        assert!(other.step_insn().unwrap().is_none());
        assert_eq!(regs(&other).r[3], 0);
        assert_eq!(other.dma().configuration(0), 0);
        let mut dst = [0; 7];
        ram.read_slice(&mut dst, GuestAddress(0x1802)).unwrap();
        assert_eq!(dst, [0, 1, 2, 3, 4, 5, 0]);
        let mut info = [0; 4];
        ram.read_slice(&mut info, GuestAddress(0x104)).unwrap();
        assert_eq!(info, encode(DONE | 5));
    }
}

#[test]
fn wait_yields_at_the_same_pc_and_resumes_a_tall_rectangle() {
    // One byte per row requires >1,024 scheduler fragments. Preserve
    // padding in every row, and count only the successful WAIT.
    let (mut original, r) = prepared(&[START, WAIT]);
    put(
        &mut original,
        0x100,
        &[
            0,
            0x0100_0000,
            0x800,
            0x2000,
            0,
            (1100 << 16) | 1,
            (2 << 16) | 1,
            0,
        ],
    );
    examine(&[START, WAIT, WAIT], &original, &r, |cpu, mem| {
        assert_eq!(cpu.current_pc(), 8);
        assert_eq!(cpu.instruction_count(), 2);
        assert_eq!(regs(cpu).r[3], 0);
        assert_eq!(word(mem, 0x104), 0x8100_0000);
        for row in 0..1100 {
            assert_eq!(mem[0x2000 + row * 2], original[0x800 + row]);
            assert_eq!(mem[0x2001 + row * 2], 0xa5);
        }
    });
}

#[test]
fn appending_during_transfer_and_pausing_keep_the_next_descriptor() {
    let program = [START, LINK, PAUSE, RESUME, WAIT];
    let (mut original, r) = prepared(&program);
    put(&mut original, 0x100, &[0, 1000, 0x800, 0x2000]);
    put(&mut original, 0x120, &[0, 0x4000_03e8, 0x2000, 0x3000]);
    examine(&program, &original, &r, |cpu, mem| {
        assert_eq!(word(mem, 0x100), 0x120);
        assert_eq!(word(mem, 0x104), DONE | 1000);
        assert_eq!(word(mem, 0x124), 0xc000_03e8);
        assert_eq!(regs(cpu).r[5], 0x121);
        assert_eq!(regs(cpu).r[3], 0);
        assert_eq!(&mem[0x3000..0x3000 + 1000], &original[0x800..0x800 + 1000]);
    });
}

#[test]
fn independent_thread_contexts_share_ram_but_never_dma_status() {
    let (mut original, r) = prepared(&[START, WAIT]);
    put(&mut original, 0x100, &[0, 0x0200_0000, 0x800, 0x2000]);
    put(&mut original, 0x120, &[0, 0x25, 0x800, 0x2100]);
    let (mut first, ram) = primary(&original, &r);
    let mut second = HexagonVcpu::new(1, ram.clone(), HexagonIsa::V68, Endianness::Little);
    let mut other = r;
    other.r[1] = 0x120;
    second.set_state(&CpuState::hexagon(other)).unwrap();
    for _ in 0..2 {
        assert!(first.step_insn().unwrap().is_none());
    }
    assert_eq!(first.dma().configuration(0), 0x102);
    assert_eq!(second.dma().configuration(0), 0);
    for _ in 0..2 {
        assert!(second.step_insn().unwrap().is_none());
    }
    assert_eq!(first.dma().configuration(0), 0x102);
    assert_eq!(first.dma().configuration(4), 1);
    assert_eq!(second.dma().configuration(0), 0);
    assert_eq!(second.dma().configuration(4), 0);
    let mut actual = [0; 0x25];
    ram.read_slice(&mut actual, GuestAddress(0x2100)).unwrap();
    assert_eq!(&actual, &original[0x800..0x825]);
}
