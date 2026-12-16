//! V69 HVX §§3.2–3.4. The same virtual page may name VTCM or DDR.
//! Put the physical code page next to VTCM to keep the SMIR backing small.
use super::*;

const ISA: HexagonIsa = HexagonIsa::V68;
const VTCM: u32 = 0xd840_0000;
const CODE: u32 = VTCM - 0x1000;
const DDR: u32 = VTCM - 0x2000;
const VA: u32 = 0x4000_0000;
const PREFIX: [u32; 6] = [
    0x6c04_c000, // TLBW(R5:4,R0)
    0x6c06_c800, // TLBW(R7:6,R8)
    0x6c0a_c900, // TLBW(R11:10,R9)
    0x670e_c010, // EVB=R14
    0x670f_c012, // SYSCFG=R15
    0x6701_c006, // SSR=R1 (XE, Monitor, EX clear)
];
const PC: u32 = 24;
const GATHER: [u32; 2] = [0x2f03_4001, 0x282c_c022]; // Vtmp.w=vgather(R3,M0,V1.w).w, VMEM(R12)=Vtmp.new
const SCATTER: u32 = 0x2f23_c102;
const MASKED: u32 = 0x2f83_c122; // if (Q1) vscatter(R3,M0,V1.w).w=V2
const VLOAD: u32 = 0x2803_c000;
const VSTORE: u32 = 0x2823_c002;
const VMEMU_LOAD: u32 = 0x2803_c0e0;
const VMEMU_STORE: u32 = 0x2823_c0e2;
const LL: u32 = 0x9203_c002;
const SC: u32 = 0xa0a3_c200;

fn page(physical: u32) -> u32 {
    0xf600_0001 | physical >> 11
}

fn setup(first: u32, second: u32) -> HexagonRegisters {
    let mut r = HexagonRegisters::default();
    r.r[1] = 1 << 31;
    r.r[3] = VA;
    r.r[4] = page(CODE);
    r.r[5] = 0xc000_0000;
    r.r[6] = page(first);
    r.r[7] = 0xc004_0000;
    r.r[8] = 1;
    r.r[9] = 2;
    r.r[10] = page(second);
    r.r[11] = 0xc004_0001;
    r.r[12] = VA + 0x1000;
    r.r[14] = 0x800;
    r.r[15] = 1;
    r.p[0] = 0xff;
    r.c[6] = 127;
    r.v[1] = std::array::from_fn(|i| i as u32 * 4);
    r.v[2] = std::array::from_fn(|i| WORD + i as u32);
    r
}

fn issue(cpu: &mut HexagonVcpu, level: Option<OptLevel>) {
    #[cfg(all(
        feature = "smir-jit",
        any(target_arch = "aarch64", target_arch = "x86_64")
    ))]
    if let Some(level) = level {
        let before = cpu.jit_stats().fallbacks;
        assert!(cpu.step_jit(level).unwrap().is_none());
        assert_eq!(cpu.jit_stats().fallbacks, before);
        return;
    }
    assert!(cpu.step_insn().unwrap().is_none());
}

fn run(initial: HexagonRegisters, words: &[u32], check: impl Fn(&HexagonVcpu, &GuestMemoryMmap)) {
    let code: Vec<_> = PREFIX.iter().chain(words).copied().collect();
    let bytes: Vec<_> = code.iter().flat_map(|w| w.to_le_bytes()).collect();
    for level in [
        None,
        Some(OptLevel::O0),
        Some(OptLevel::O1),
        Some(OptLevel::O2),
    ] {
        let ram = Arc::new(
            GuestMemoryMmap::from_ranges(&[
                (GuestAddress(0), 0x4000),
                (GuestAddress(DDR.into()), 0x2000),
                (GuestAddress(VTCM.into()), 0x400000),
            ])
            .unwrap(),
        );
        let mut mem = if initial.r[15] == 0 {
            FlatMemory::new(0x4000)
        } else {
            FlatMemory::with_base(DDR.into(), 0x4000)
        };
        for (addr, data) in [
            (0, bytes.as_slice()),
            (CODE, &bytes[..]),
            (VTCM, &[0x55; 128][..]),
            (DDR, &[0x33; 128][..]),
        ] {
            ram.write_slice(data, GuestAddress(addr.into())).unwrap();
            if (initial.r[15] == 0) == (addr == 0) {
                mem.write(addr.into(), data).unwrap();
            }
        }
        let core = HexagonCore::new(ISA, 1).unwrap();
        let mut cpu = core.vcpu(0, ram.clone(), Endianness::Little).unwrap();
        cpu.set_state(&CpuState::hexagon(initial.clone())).unwrap();
        let mut ctx = context(&initial);
        let ArchRegState::Hexagon(h) = &mut ctx.arch_regs else {
            unreachable!()
        };
        h.hardware = cpu.hardware().cloned().map(Box::new);
        let mut start = 0;
        for (i, &word) in code.iter().enumerate() {
            if word >> 14 & 3 != 3 {
                continue;
            }
            let pc = 4 * start as u64;
            assert_eq!(cpu.current_pc(), pc);
            issue(&mut cpu, level);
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
                        BlockResult::Continue(_) | BlockResult::Exit(ExitReason::Halt)
                    ),
                    "{pc:#x} {word:#010x} {level:?} {result:?}"
                );
                let ArchRegState::Hexagon(h) = &ctx.arch_regs else {
                    unreachable!()
                };
                assert_eq!(
                    (ctx.pc, ctx.insn_count),
                    (cpu.current_pc(), cpu.instruction_count()),
                    "{word:x} {level:?}"
                );
                assert_eq!(h.hardware.as_deref(), cpu.hardware(), "{word:x} {level:?}");
                let expected = regs(&cpu);
                assert_eq!(h.r, expected.r);
                assert_eq!(h.p, expected.p);
                super::super::hvx::check_projection(h, &expected);
            }
            start = i + 1;
        }
        check(&cpu, &ram);
        if level.is_some() {
            let at = if initial.r[15] == 0 { 0 } else { DDR as u64 };
            let mut a = vec![0; 0x4000];
            let mut b = vec![0; 0x4000];
            ram.read_slice(&mut a, GuestAddress(at)).unwrap();
            mem.read(at, &mut b).unwrap();
            assert!(a == b, "different memory after {words:x?} at {level:?}");
        }
    }
}

fn fault(cpu: &HexagonVcpu, cause: u32, address: u32, pc: u32) {
    let hw = cpu.hardware().unwrap();
    assert_eq!(hw.read(6) & 0xff, cause, "unexpected SSR {:#x}", hw.read(6));
    assert_eq!(hw.read(3), pc);
    assert_eq!(hw.read(4), address);
    assert_eq!(cpu.current_pc(), 0x808);
    assert_eq!(cpu.instruction_count(), u64::from(pc / 4));
}

fn read(ram: &GuestMemoryMmap, address: u32) -> u32 {
    u32::from_le(ram.read_obj::<u32>(GuestAddress(address.into())).unwrap())
}

#[test]
fn indexed_data_and_gather_destination_must_be_in_vtcm_even_with_empty_masks() {
    for packet in [&[SCATTER][..], &[MASKED], &GATHER] {
        run(setup(DDR, VTCM), packet, |cpu, ram| {
            fault(cpu, 0x26, VA, PC);
            assert_eq!(read(ram, DDR), 0x33333333);
            assert_eq!(read(ram, VTCM), 0x55555555);
        });
    }
    run(setup(VTCM, DDR), &GATHER, |cpu, ram| {
        fault(cpu, 0x26, VA + 0x1000, PC);
        assert_eq!(read(ram, DDR), 0x33333333);
    });
}

#[test]
fn vtcm_and_ddr_allow_contiguous_vectors_but_only_vtcm_supports_indexed_regions() {
    for physical in [VTCM, DDR] {
        run(
            setup(physical, VTCM + 4096),
            &[VSTORE, VLOAD],
            |cpu, ram| {
                assert_eq!(cpu.current_pc(), u64::from(PC + 8));
                assert_eq!(regs(cpu).v[0], regs(cpu).v[2]);
                for i in 0..32 {
                    assert_eq!(read(ram, physical + 4 * i), WORD + i);
                }
            },
        );
    }
    run(
        setup(VTCM, VTCM + 4096),
        &[SCATTER, GATHER[0], GATHER[1]],
        |cpu, ram| {
            assert_eq!(cpu.current_pc(), u64::from(PC + 12));
            for i in 0..32 {
                assert_eq!(read(ram, VTCM + 4096 + 4 * i), WORD + i);
            }
        },
    );
}

#[test]
fn mixed_unaligned_vector_load_and_store_fault_without_partial_data() {
    for (first, second) in [(VTCM, DDR), (DDR, VTCM)] {
        for word in [VMEMU_LOAD, VMEMU_STORE] {
            let mut r = setup(first, second);
            r.r[3] += 0x1000 - 64;
            run(r, &[word], |cpu, ram| {
                fault(cpu, 0x26, VA + 0x1000, PC);
                assert_eq!(read(ram, first + 0xffc), 0);
                assert_eq!(regs(cpu).v[0], [0; 32]);
            });
        }
    }
    let mut r = setup(VTCM, VTCM + 4096);
    r.r[3] += 0x1000 - 64;
    run(r, &[VMEMU_STORE, VMEMU_LOAD], |cpu, _| {
        assert_eq!(cpu.current_pc(), u64::from(PC + 8));
        assert_eq!(regs(cpu).v[0], regs(cpu).v[2]);
    });
}

#[test]
fn page_size_cannot_exceed_the_physical_bank() {
    for (word, cause) in [(VLOAD, 0x26), (0x9183_c002, 0x01)] {
        let mut r = setup(VTCM, DDR);
        r.r[3] = VA + 0x400000;
        r.r[6] = 0xf600_0040 | (0xd800_0000 >> 11); // 16 MiB
        r.r[11] = 0; // no overlapping entry
        run(r, &[word], |cpu, _| fault(cpu, cause, VA + 0x400000, PC));
    }
}

#[test]
fn disabled_translation_suppresses_only_an_active_vector_transfer() {
    let mut r = setup(VTCM, DDR);
    r.r[15] = 0;
    r.r[3] = 0x2000;
    run(r, &[0x2883_c060, VLOAD], |cpu, _| {
        fault(cpu, 0x26, 0x2000, PC + 4)
    });
}

#[test]
fn exclusive_requests_cannot_acquire_a_vtcm_line() {
    run(setup(VTCM, DDR), &[LL], |cpu, _| fault(cpu, 0x01, VA, PC));
    // First reserve DDR, then request SC at the same offset in VTCM.
    run(
        setup(DDR, VTCM),
        &[LL, (SC & !(31 << 16)) | (12 << 16)],
        |cpu, ram| {
            fault(cpu, 0x01, VA + 4096, PC + 4);
            assert_eq!(read(ram, VTCM), 0x55555555);
        },
    );
}

fn check_blocked(cpu: &mut HexagonVcpu, word: u32, level: Option<OptLevel>, address: u32) {
    let count = cpu.instruction_count();
    let pc = cpu.current_pc();
    let mut ctx = context(&regs(cpu));
    ctx.insn_count = count;
    let ArchRegState::Hexagon(h) = &mut ctx.arch_regs else {
        unreachable!()
    };
    h.hardware = cpu.hardware_snapshot().unwrap();
    issue(cpu, level);
    let hw = cpu.hardware().unwrap();
    assert_eq!((cpu.current_pc(), cpu.instruction_count()), (0x808, count));
    assert_eq!(
        (hw.read(6) & 255, hw.read(3), hw.read(4)),
        (1, pc as u32, address)
    );
    if let Some(level) = level {
        let f = function_at(&[word], level, ISA, pc);
        let mut mem = FlatMemory::new(0x4000);
        let result =
            SmirInterpreter::new().execute_block(&mut ctx, &mut mem, f.entry_block().unwrap());
        assert!(
            matches!(result, BlockResult::Continue(_)),
            "{level:?} {result:?}"
        );
        let ArchRegState::Hexagon(h) = &ctx.arch_regs else {
            unreachable!()
        };
        assert_eq!((ctx.pc, ctx.insn_count), (0x808, count));
        assert_eq!(h.hardware.as_deref(), Some(hw));
        assert_eq!(h.r, regs(cpu).r);
    }
}

#[test]
fn fetching_vtcm_is_invalid_before_a_cache_fill_or_instruction_issue() {
    const NOP: u32 = 0x7f00_c000;
    for config in [0, 1, 2, 3] {
        for level in [
            None,
            Some(OptLevel::O0),
            Some(OptLevel::O1),
            Some(OptLevel::O2),
        ] {
            let code = [PREFIX[0], PREFIX[1], PREFIX[3], PREFIX[5], PREFIX[4]];
            let ram = image(&code, Endianness::Little);
            let mut r = setup(VTCM, DDR);
            r.r[15] = config;
            // Keep the program in low RAM while translating the target.
            r.r[4] = page(0);
            let mut cpu = HexagonCore::new(ISA, 1)
                .unwrap()
                .vcpu(0, ram, Endianness::Little)
                .unwrap();
            cpu.set_state(&CpuState::hexagon(r)).unwrap();
            for _ in code {
                issue(&mut cpu, level);
            }
            let target = if config & 1 == 0 { VTCM } else { VA };
            let mut entry = regs(&cpu);
            entry.set_pc(target);
            cpu.update_state(&CpuState::hexagon(entry)).unwrap();
            check_blocked(&mut cpu, NOP, level, target);
        }
    }
}

#[test]
fn physical_read_depends_on_started_threads_not_configured_capacity() {
    const START: u32 = 0x6464_c020;
    for level in [
        None,
        Some(OptLevel::O0),
        Some(OptLevel::O1),
        Some(OptLevel::O2),
    ] {
        let code = [PREFIX[3], 0x6702_c006, LOAD_PHYS, START, LOAD_PHYS];
        let core = HexagonCore::new(ISA, 2).unwrap();
        let mut cpu = core
            .vcpu(0, image(&code, Endianness::Little), Endianness::Little)
            .unwrap();
        let mut r = HexagonRegisters::default();
        r.r[1] = VTCM >> 11;
        r.r[4] = 2;
        r.r[14] = 0x800;
        cpu.set_state(&CpuState::hexagon(r)).unwrap();
        for _ in 0..4 {
            issue(&mut cpu, level);
        }
        assert_eq!(cpu.current_pc(), 16);
        check_blocked(&mut cpu, LOAD_PHYS, level, VTCM);
    }
}

#[test]
fn physical_classification_keeps_high_bits_and_accepts_a_bank_sized_mapping() {
    // PA[32] is PPD[21]. A zero Q1 suppresses every lane, including any
    // access to actual backing, but cannot turn this alias into VTCM.
    let mut high = setup(VTCM, DDR);
    high.r[6] |= 1 << 21;
    run(high, &[MASKED], |cpu, _| fault(cpu, 0x26, VA, PC));

    let mut full = setup(VTCM, DDR);
    full.r[6] = 0xf600_0020 | (VTCM >> 11); // 4 MiB, exactly the V68N bank
    full.r[11] = 0;
    run(full, &[SCATTER], |cpu, ram| {
        assert_eq!(cpu.current_pc(), u64::from(PC + 4));
        assert_eq!(read(ram, VTCM + 124), WORD + 31);
    });
}

#[test]
fn translation_permissions_precede_the_indexed_memory_kind_check() {
    for (packet, bit, cause) in [(&GATHER[..], 29, 0x22), (&[SCATTER][..], 30, 0x23)] {
        let mut r = setup(DDR, VTCM);
        r.r[1] |= 1 << 16; // user mode
        r.r[6] &= !(1 << bit);
        run(r, packet, |cpu, ram| {
            fault(cpu, cause, VA, PC);
            assert_eq!(read(ram, DDR), 0x33333333);
            assert_eq!(read(ram, VTCM), 0x55555555);
        });
    }
}
