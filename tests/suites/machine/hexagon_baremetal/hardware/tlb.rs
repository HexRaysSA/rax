//! V69 PRM pp.318–319,344–345. Packed access operands are captured
//! before writing any destination, even when Rd aliases Rss or Rt.
use super::*;

const WRITE_ENTRY: u32 = 0x6c04_c600; // TLBW(R5:4,R6)
const READ_ENTRY: u32 = 0x6c46_c008; // R9:8=TLBR(R6)
const TLB_LOCK: u32 = 0x6c20_c020;
const TLB_UNLOCK: u32 = 0x6c20_c040;
const K0_LOCK: u32 = 0x6c20_c060;
const K0_UNLOCK: u32 = 0x6c20_c080;
const MISS: u32 = 0x8000_0000;

fn registers() -> HexagonRegisters {
    let mut r = HexagonRegisters::default();
    r.r[4..8].copy_from_slice(&[0x7400_0101, 0x8124_0000, 0x89, 0x0124_0000]);
    r
}

#[test]
fn tlb_roundtrip_invalidate_rewrite_and_pair_alias() {
    let mut initial = registers();
    initial.r[18] = 9;
    let (result, _) = traced(
        &[
            WRITE_ENTRY,
            READ_ENTRY,
            0x6c87_c00a, // R10=TLBP(R7)
            0x6ca7_c000, // TLBINVASID(R7)
            0x6c52_c00c, // R13:12=TLBR(R18)
            0x6c87_c00e, // R14=TLBP(R7)
            0x6cc4_c60f, // R15=CTLBW(R5:4,R6)
            0x6ce4_c010, // R16=TLBOC(R5:4)
            0x6cc4_c604, // R4=CTLBW(R5:4,R6) collides with itself
            0x6c46_c006, // R7:6=TLBR(R6)
        ],
        initial,
    );
    assert_eq!(
        &result.r[4..11],
        &[
            9,
            0x8124_0000,
            0x7400_0101,
            0x8124_0000,
            0x7400_0101,
            0x8124_0000,
            9
        ]
    );
    assert_eq!(
        &result.r[12..17],
        &[0x7400_0101, 0x0124_0000, MISS, MISS, 9]
    );
}

#[test]
fn overlap_uses_all_resident_sizes_and_only_resident_global_bit() {
    let mut initial = registers();
    initial.r[12..21].copy_from_slice(&[
        0x7400_0103,
        0xc234_0001,
        127,
        0,
        4,
        0x4124_0000, // 64 KiB with incoming G=1,V=0 and matching ASID
        4,
        0x4134_0000, // 64 KiB with another ASID
        0x0234_0001,
    ]);
    let (r, _) = traced(
        &[
            WRITE_ENTRY,
            0x6cf2_c015, // R21=TLBOC(R19:18), incoming global ignored
            0x6cf0_c016, // R22=TLBOC(R17:16), incoming valid forced
            0x6c0c_ce00, // TLBW(R13:12,R14)
            0x6cf0_c017, // R23=TLBOC(R17:16)
            0x6cd0_ce18, // R24=CTLBW(R17:16,R14)
            0x6cb4_c000, // TLBINVASID(R20), must not clear global
            0x6cf2_c019, // R25=TLBOC(R19:18)
            0x6c94_c01a, // R26=TLBP(R20)
            0x6c4e_c01c, // R29:28=TLBR(R14)
        ],
        initial,
    );
    assert_eq!(&r.r[21..27], &[MISS, 9, u32::MAX, u32::MAX, 127, 127]);
    assert_eq!(&r.r[28..30], &[0x7400_0103, 0xc234_0001]);
}

#[test]
fn lock_ownership_survives_syscfg_writes_and_blocks_reentry() {
    let (regs_after, hw) = traced(
        &[
            TLB_LOCK,
            K0_LOCK,
            0x6700_c012, // SYSCFG=R0
            0x6e92_c001,
            TLB_UNLOCK,
            0x6e92_c002,
            K0_UNLOCK,
            0x6e92_c003,
        ],
        HexagonRegisters::default(),
    );
    assert_eq!(&regs_after.r[1..4], &[0x1800, 0x1000, 0]);
    assert_eq!(hw.read(18), 0);
    for acquire in [TLB_LOCK, K0_LOCK] {
        let ram = image(&[acquire, acquire], Endianness::Little);
        let mut cpu = HexagonVcpu::new_hardware(0, ram, HexagonIsa::V68, Endianness::Little);
        assert!(cpu.step_insn().unwrap().is_none());
        for _ in 0..2 {
            assert!(matches!(cpu.step_insn(), Ok(Some(VcpuExit::Hlt))));
            assert_eq!(cpu.current_pc(), 4);
            assert_eq!(cpu.instruction_count(), 1);
        }
    }
}

#[test]
fn monitor_tlb_checkpoint_restores_exact_entry_and_held_locks() {
    let ram = image(
        &[WRITE_ENTRY, TLB_LOCK, K0_LOCK, READ_ENTRY],
        Endianness::Little,
    );
    let make = || HexagonVcpu::new_hardware(0, ram.clone(), HexagonIsa::V68, Endianness::Little);
    let mut cpu = make();
    cpu.set_state(&CpuState::hexagon(registers())).unwrap();
    for _ in 0..3 {
        assert!(cpu.step_insn().unwrap().is_none());
    }
    let saved = cpu.capture_backend_context().unwrap().unwrap();
    assert_eq!(&saved.data[..8], b"RAXHS002");
    let state = cpu.get_state().unwrap();
    let mut restored = make();
    let emu = EmulatorState::default();
    restored
        .restore_checkpoint_context(&state, &emu, Some(&saved))
        .unwrap();
    assert_eq!(restored.hardware(), cpu.hardware());
    assert_eq!(restored.hardware().unwrap().read(18), 0x1800);
    assert!(restored.step_insn().unwrap().is_none());
    assert_eq!(&regs(&restored).r[8..10], &[0x7400_0101, 0x8124_0000]);
    let mut invalid = saved.clone();
    invalid.data.pop();
    let before = restored.hardware().cloned();
    assert!(
        restored
            .restore_checkpoint_context(&state, &emu, Some(&invalid))
            .is_err()
    );
    assert_eq!(restored.hardware(), before.as_ref());
    // HS001 carried only the four S banks. Recreate that exact wire layout.
    let mut old = saved;
    old.data[..8].copy_from_slice(b"RAXHS001");
    old.data.drain(12 + 4 * 128..12 + 4 * 128 + 128 * 8);
    assert!(
        restored
            .restore_checkpoint_context(&state, &emu, Some(&old))
            .is_err()
    );
    old.data[12 + 18 * 4..12 + 19 * 4].fill(0);
    restored
        .restore_checkpoint_context(&state, &emu, Some(&old))
        .unwrap();
    assert!(restored.step_insn().unwrap().is_none());
    assert_eq!(&regs(&restored).r[8..10], &[0, 0]);
}

#[test]
fn tlb_instructions_require_a_monitor_on_every_profile() {
    use HexagonIsa::*;
    for isa in [V4, V5, V55, V60, V62, V65, V66, V67, V68, V69] {
        for endian in [Endianness::Little, Endianness::Big] {
            for word in [
                WRITE_ENTRY,
                READ_ENTRY,
                0x6c87_c00a,
                0x6ca7_c000,
                0x6cc4_c60f,
                0x6ce4_c010,
                TLB_LOCK,
                TLB_UNLOCK,
                K0_LOCK,
                K0_UNLOCK,
            ] {
                let ram = image(&[word], endian);
                let mut user = HexagonVcpu::new(0, ram.clone(), isa, endian);
                user.set_state(&CpuState::hexagon(registers())).unwrap();
                assert!(
                    matches!(user.step_insn(), Ok(Some(VcpuExit::Exception(0x1b)))),
                    "{isa:?} {word:x}"
                );
                assert_eq!(user.current_pc(), 0);
                assert_eq!(user.instruction_count(), 0);
                assert_eq!(regs(&user).r, registers().r);
                let mut monitor = HexagonVcpu::new_hardware(0, ram, isa, endian);
                monitor.set_state(&CpuState::hexagon(registers())).unwrap();
                assert!(monitor.step_insn().unwrap().is_none());
                assert_eq!(monitor.current_pc(), 4);
                let written = matches!(word, WRITE_ENTRY | 0x6cc4_c60f);
                assert_eq!(
                    monitor.hardware().unwrap().tlb_entry(9),
                    if written { 0x8124_0000_7400_0101 } else { 0 }
                );
            }
        }
    }
}

#[test]
fn lock_wait_does_not_consume_a_native_or_smir_packet() {
    for word in [TLB_LOCK, K0_LOCK] {
        for level in LEVELS {
            let isa = HexagonIsa::V68;
            let mut ctx = context(&HexagonRegisters::default());
            let ArchRegState::Hexagon(h) = &mut ctx.arch_regs else {
                unreachable!()
            };
            h.hardware = Some(Box::new(HexagonHardware::new(isa)));
            let mut mem = FlatMemory::new(8);
            let mut cpu = HexagonVcpu::new_hardware(
                0,
                image(&[word, word], Endianness::Little),
                isa,
                Endianness::Little,
            );
            for pc in [0, 4, 4] {
                let f = function_at(&[word], level, isa, pc);
                let result = SmirInterpreter::new().execute_block(
                    &mut ctx,
                    &mut mem,
                    f.entry_block().unwrap(),
                );
                assert!(matches!(result, BlockResult::Exit(ExitReason::Halt)));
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
                if pc == 0 {
                    assert!(step.is_none())
                } else {
                    assert!(matches!(step, Some(VcpuExit::Hlt)))
                }
                assert_eq!((cpu.current_pc(), cpu.instruction_count()), (4, 1));
                assert_eq!((ctx.pc, ctx.insn_count), (4, 1));
                let ArchRegState::Hexagon(h) = &ctx.arch_regs else {
                    unreachable!()
                };
                assert_eq!(h.hardware.as_deref(), cpu.hardware());
            }
        }
    }
}

#[test]
fn jtlb_zero_size_markers_do_not_inherit_the_physical_page_number() {
    // At PPD[10], treating physical address bits as page-size markers
    // would select 2^(12 + 2*10) bytes, covering the entire VA space.
    for low in [
        0x0100_0000,
        0x0100_0400,
        0x0100_0800,
        0x0180_0000,
        0xf7ff_fc00,
    ] {
        let mut initial = registers();
        initial.r[4] = low;
        initial.r[5] = 0xc001_a001;
        initial.r[6] = 60;
        initial.r[7] = 0x1_a001;
        initial.r[12] = initial.r[7] - 1;
        initial.r[13] = initial.r[7] + 1;
        initial.r[16] = 1;
        initial.r[17] = initial.r[13];
        initial.r[18] = 61;
        let (r, _) = traced(
            &[
                WRITE_ENTRY,
                READ_ENTRY,
                0x6c87_c00a, // R10=TLBP(R7)
                0x6c8c_c00b, // R11=TLBP(R12)
                0x6c8d_c00e, // R14=TLBP(R13)
                0x6cf0_c00f, // R15=TLBOC(R17:16)
                0x6cd0_d213, // R19=CTLBW(R17:16,R18)
                0x6c52_c014, // R21:20=TLBR(R18)
            ],
            initial,
        );
        assert_eq!(&r.r[8..12], &[low, 0xc001_a001, 60, MISS], "{low:#x}");
        assert_eq!(&r.r[14..16], &[MISS, MISS]);
        assert_eq!(&r.r[19..22], &[MISS, 1, 0x1_a002]);
    }
}
