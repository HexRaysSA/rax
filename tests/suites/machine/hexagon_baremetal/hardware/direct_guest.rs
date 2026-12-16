//! V69 PRM pp.128,366 and the V68N firmware Guest-mode tests.
//! Assert state at GEVB before a handler can change it.
use super::*;

const ISA: HexagonIsa = HexagonIsa::V68;
const GUEST: u32 = 0x9_1200;
const USER: u32 = 0x1_1200;
const GEVB: u32 = 0x1000;
const EVB: u32 = 0x800;
const GRE: u32 = 1 << 27;
const GEE: u32 = 1 << 26;
const GTE: u32 = 1 << 25;
const GIE: u32 = 1 << 24;
const PREFIX: [u32; 7] = [
    0x6701_c00b, // GEVB = R1
    0x6706_c010, // EVB = R6
    0x6708_c003, // ELR = R8
    0x6302_c000, // G1:0 = R3:2
    0x6304_c002, // G3:2 = R5:4
    0x6709_c007, // CCR = R9
    0x6700_c006, // SSR = R0
];
const HERE: u32 = 4 * PREFIX.len() as u32;

fn trap1(reg: u32, number: u32) -> u32 {
    0x5480_c000 | (reg << 16) | ((number >> 3) << 8) | ((number & 7) << 2)
}

fn boot(ssr: u32, ccr: u32, gsr: u32, word: u32) -> (Arc<GuestMemoryMmap>, HexagonVcpu) {
    let code: Vec<_> = PREFIX.into_iter().chain([word]).collect();
    let mem = image(&code, Endianness::Little);
    let mut cpu = HexagonVcpu::new_hardware(0, mem.clone(), ISA, Endianness::Little);
    let mut start = HexagonRegisters::default();
    start.r = std::array::from_fn(|i| 0xcafe_ba80 + i as u32);
    start.r[..10].copy_from_slice(&[
        ssr,
        GEVB,
        0x901,
        gsr,
        0x89ab_cdef,
        0xaa55_cc33,
        EVB,
        0x345,
        0x4454,
        ccr,
    ]);
    cpu.set_state(&CpuState::hexagon(start)).unwrap();
    for _ in PREFIX {
        assert!(cpu.step_insn().unwrap().is_none());
    }
    assert_eq!(cpu.current_pc(), u64::from(HERE));
    (mem, cpu)
}

#[test]
fn gre_only_accelerates_the_four_guest_services() {
    for number in 0..=255 {
        for (ssr, ccr) in [(0, GRE), (USER, GRE), (GUEST, 0), (GUEST, GRE)] {
            let (_, mut cpu) = boot(ssr, ccr, 0x8000_0000, trap1(7, number));
            assert!(cpu.step_insn().unwrap().is_none());
            let hw = cpu.hardware().unwrap();
            if ssr == GUEST && ccr == GRE && matches!(number, 1 | 3 | 4 | 6) {
                assert_eq!(hw.read(3), 0x4454);
                assert_eq!(hw.read(6), if number == 1 { USER } else { GUEST });
                assert_eq!(
                    cpu.current_pc(),
                    if number == 1 {
                        0x900
                    } else {
                        u64::from(HERE + 4)
                    }
                );
            } else {
                assert_eq!(hw.read(3), HERE + 4);
                assert_eq!(hw.read(6), ssr | 0x2_0000 | number);
                assert_eq!(cpu.current_pc(), u64::from(EVB + 36));
            }
            assert_eq!(cpu.instruction_count(), PREFIX.len() as u64 + 1);
        }
    }
}

#[test]
fn virtual_calls_read_the_selected_register_and_keep_all_aliases_in_sync() {
    for reg in 0..32 {
        for (number, ccr, gsr) in [
            (3, GRE | GIE, 0),
            (3, GRE, 0),
            (4, GRE | GIE, 0),
            (6, GRE, 0),
            (6, GRE, 0x8000_0000),
        ] {
            let word = trap1(reg, number);
            let (_, mut cpu) = boot(GUEST, ccr, gsr, word);
            let input = regs(&cpu);
            let mut expected = input.r;
            let source = expected[reg as usize];
            let mut next_ccr = ccr;
            let mut osp = 0x89ab_cdef;
            match number {
                3 | 4 => {
                    expected[reg as usize] = u32::from(ccr & GIE != 0);
                    if number == 3 {
                        next_ccr = (ccr & !GIE) | ((source & 1) << 24);
                    }
                }
                6 if gsr >> 31 != 0 => std::mem::swap(&mut osp, &mut expected[reg as usize]),
                _ => {}
            }
            let initial = cpu.hardware().unwrap().clone();
            assert!(cpu.step_insn().unwrap().is_none());
            assert_eq!(regs(&cpu).r, expected);
            assert_eq!(cpu.hardware().unwrap().read_guest(2), osp);
            assert_eq!(cpu.hardware().unwrap().read(7), next_ccr);
            for level in LEVELS {
                let mut ctx = context(&input);
                let ArchRegState::Hexagon(h) = &mut ctx.arch_regs else {
                    unreachable!()
                };
                h.hardware = Some(Box::new(initial.clone()));
                let f = function_at(&[word], level, ISA, HERE.into());
                let result = SmirInterpreter::new().execute_block(
                    &mut ctx,
                    &mut FlatMemory::new(0x4000),
                    f.entry_block().unwrap(),
                );
                assert!(
                    matches!(result,BlockResult::Continue(pc) if pc==u64::from(HERE+4)),
                    "{result:?}"
                );
                let ArchRegState::Hexagon(h) = &ctx.arch_regs else {
                    unreachable!()
                };
                assert_eq!(h.hardware.as_deref(), cpu.hardware());
                assert_eq!(h.r, expected);
                assert_eq!([h.sp, h.fp, h.lr], expected[29..]);
            }
        }
    }
}

#[test]
fn trap0_enters_guest_and_returns_to_the_interrupted_mode() {
    for (mode, um) in [(GUEST, 0), (USER, 1 << 31)] {
        for gie in [0, GIE] {
            let control = GRE | GTE | gie;
            let (mem, mut cpu) = boot(mode | 0x55, control, u32::MAX, 0x5400_cf0c); // trap0(#123)
            mem.write_slice(&trap1(0, 1).to_le_bytes(), GuestAddress((GEVB + 32).into()))
                .unwrap();
            assert!(cpu.step_insn().unwrap().is_none());
            let hw = cpu.hardware().unwrap();
            assert_eq!(hw.privilege(), HexagonPrivilege::Guest);
            assert_eq!(hw.read(6), GUEST | 123);
            assert_eq!(hw.read(7), GRE | GTE);
            assert_eq!(hw.read(3), 0x4454);
            assert_eq!(hw.read_guest(0), HERE + 4);
            assert_eq!(hw.read_guest(1), um | (gie << 6) | 123);
            assert_eq!(hw.read_guest(3), 0xaa55_cc33);
            assert_eq!(cpu.current_pc(), u64::from(GEVB + 32));
            assert!(cpu.step_insn().unwrap().is_none());
            let hw = cpu.hardware().unwrap();
            assert_eq!(hw.read(6), mode | 123);
            assert_eq!(hw.read(7), control);
            assert_eq!(cpu.current_pc(), u64::from(HERE + 4));
        }
    }
}

#[test]
fn faults_keep_the_uncommitted_pc_and_only_data_faults_replace_gbadva() {
    for (word, cause, addr) in [
        (READ | 17 << 16 | 7, 0x1b, 0xaa55_cc33),
        (0x9187_c007, 0x20, 0x345),
    ] {
        let (_, mut cpu) = boot(USER, GEE | GIE, 0, word);
        assert!(cpu.step_insn().unwrap().is_none());
        let hw = cpu.hardware().unwrap();
        assert_eq!(hw.privilege(), HexagonPrivilege::Guest);
        assert_eq!(hw.read(3), 0x4454);
        assert_eq!(hw.read_guest(0), HERE);
        assert_eq!(hw.read_guest(1), 0xc000_0000 | cause);
        assert_eq!(hw.read_guest(3), addr);
        assert_eq!(regs(&cpu).r[7], 0x345);
        assert_eq!(cpu.current_pc(), u64::from(GEVB + 8));
        assert_eq!(cpu.instruction_count(), PREFIX.len() as u64);
    }
}

#[test]
fn enabled_fp_exception_saves_post_commit_state_in_the_guest_frame() {
    let (_, mut cpu) = boot(USER, GEE, 0, 0xeb01_c200);
    let mut input = regs(&cpu);
    input.r[1] = 0x3f80_0000;
    input.r[2] = 0x3380_0000;
    input.c[8] = 0x20c0_0000;
    cpu.set_state(&CpuState::hexagon(input)).unwrap();
    assert!(cpu.step_insn().unwrap().is_none());
    let hw = cpu.hardware().unwrap();
    assert_eq!(hw.privilege(), HexagonPrivilege::Guest);
    assert_eq!(hw.read_guest(0), HERE + 4);
    assert_eq!(hw.read_guest(1), 0x8000_00bf);
    assert_eq!(hw.read_guest(3), 0xaa55_cc33);
    assert_eq!(regs(&cpu).r[0], 0x3f80_0001);
    assert_eq!(cpu.current_pc(), u64::from(GEVB + 44));
}

#[test]
fn gre_does_not_change_the_legacy_immediate_only_trap1_contract() {
    // V62 TRAP lists unconditional TRAP "1". V65 added Rx and the
    // virtual service test, including the Rx=R0 shorthand.
    use HexagonIsa::*;
    for isa in [V4, V5, V55, V60, V62, V65, V66, V67, V68, V69] {
        let words = [0x6709_c007, 0x6701_c006, trap1(0, 4)];
        let mut cpu = HexagonVcpu::new_hardware(
            0,
            image(&words, Endianness::Little),
            isa,
            Endianness::Little,
        );
        let mut input = HexagonRegisters::default();
        input.r[9] = GRE | GIE;
        input.r[1] = GUEST;
        input.r[0] = 0x1234;
        cpu.set_state(&CpuState::hexagon(input)).unwrap();
        for _ in words {
            assert!(cpu.step_insn().unwrap().is_none());
        }
        let (pc, value, ssr) = if matches!(isa, V4 | V5 | V55 | V60 | V62) {
            (36, 0x1234, GUEST | 0x2_0004)
        } else {
            (12, 1, GUEST)
        };
        assert_eq!(cpu.current_pc(), pc, "{isa:?}");
        assert_eq!(regs(&cpu).r[0], value);
        assert_eq!(cpu.hardware().unwrap().read(6), ssr);
    }
}

#[test]
fn vmrte_aligns_gelr_consumes_gsr_bit_28_and_keeps_v68_ssr_bit_15_reserved() {
    let (mem, mut cpu) = boot(GUEST, GRE, 0x9000_1234, trap1(0, 1));
    mem.write_slice(&trap1(0, 0xaf).to_le_bytes(), GuestAddress(0x900))
        .unwrap();
    assert!(cpu.step_insn().unwrap().is_none());
    assert_eq!(cpu.current_pc(), 0x900);
    assert_eq!(cpu.hardware().unwrap().read_guest(1), 0x8000_1234);
    assert!(cpu.step_insn().unwrap().is_none());
    assert_eq!(cpu.hardware().unwrap().read(6), 0x3_12af);
}

#[test]
fn a_virtual_instruction_preserves_the_reservation_but_guest_entry_clears_it() {
    const LL: u32 = 0x9203_c006;
    const SC: u32 = 0xa0a3_c700;
    for (word, target, stored) in [
        (trap1(2, 4), HERE + 8, true),
        (0x5400_cf0c, GEVB + 32, false),
    ] {
        let (mem, mut cpu) = boot(GUEST, GRE | GTE, 0x2000, LL);
        mem.write_slice(&word.to_le_bytes(), GuestAddress((HERE + 4).into()))
            .unwrap();
        mem.write_slice(&SC.to_le_bytes(), GuestAddress(target.into()))
            .unwrap();
        for _ in 0..3 {
            assert!(cpu.step_insn().unwrap().is_none());
        }
        assert_eq!(regs(&cpu).p[0], if stored { 0xff } else { 0 });
        assert_eq!(
            mem.read_obj::<u32>(GuestAddress(0x2000)).unwrap(),
            if stored { 0x345 } else { 0 }
        );
    }
}
