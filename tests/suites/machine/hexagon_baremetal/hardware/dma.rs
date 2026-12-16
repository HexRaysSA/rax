//! Qualcomm hexagon-arch-tests test_dma.rs uses raw words for these
//! Monitor ports. Firmware constants do not depend on the RAX decoder.
use super::*;

const READ_DM: u32 = 0xa801_c0a0; // R0=DMCFGRD(R1)
const WRITE_DM: u32 = 0xa801_c2c0; // DMCFGWR(R1,R2)
const SYNC: u32 = 0xa800_c0e0;
const TLB_SYNC: u32 = 0xa800_c1e0;
const CONFIG: u32 = 0x3412_037b;

#[test]
fn dma_monitor_registers_and_sync_ports() {
    for isa in [HexagonIsa::V68, HexagonIsa::V69] {
        for (index, reset, written) in [
            (0, 0, 0),
            (1, 0, 0),
            (2, 0x40, CONFIG),
            (3, 0, 0),
            (4, 0, 0),
            (5, 0, 0),
            (0x102, 0, 0),
            (u32::MAX, 0, 0),
        ] {
            let mut r = HexagonRegisters::default();
            r.r[1] = index;
            r.r[2] = CONFIG;
            r.r[3..9].fill(u32::MAX);
            let (after, _) = traced_revision(
                &[
                    READ_DM | 3,
                    WRITE_DM,
                    READ_DM | 0x3f04,
                    SYNC | 0x001f_3e05,
                    TLB_SYNC | 0x001f_3e06,
                    0xa801_c0c0,
                    READ_DM | 7, // write zero from R0
                ],
                r,
                isa,
            );
            assert_eq!(
                &after.r[3..8],
                &[reset, written, 0, 0, 0],
                "{isa:?} {index}"
            );
            assert_eq!(&after.r[1..3], &[index, CONFIG]);
        }
    }
}

#[test]
fn register_aliasing_masks_and_non_operand_bits() {
    let mut r = HexagonRegisters::default();
    r.r[31] = 2;
    r.r[30] = u32::MAX;
    let (after, _) = traced(
        &[
            0xa81f_fedf, // DMCFGWR(R31,R30), all dash bits set
            0xa81f_ffbf, // R31=DMCFGRD(R31)
        ],
        r,
    );
    assert_eq!(after.r[31], 0xffff_037b);
}

#[test]
fn monitor_dma_requires_v68_solo_issue_and_privilege() {
    use HexagonIsa::*;
    for word in [READ_DM, WRITE_DM, SYNC, TLB_SYNC] {
        for isa in [V4, V5, V55, V60, V62, V65, V66, V67, V68, V69] {
            for (ssr, peer) in [(0, false), (0x10000, false), (0x90000, false), (0, true)] {
                let mut words = vec![0x6703_c006];
                if peer {
                    words.push(0x7800_4028);
                }
                words.push(word);
                let mut r = HexagonRegisters::default();
                r.r[1] = 2;
                r.r[2] = CONFIG;
                r.r[3] = ssr;
                let mut cpu = HexagonVcpu::new_hardware(
                    0,
                    image(&words, Endianness::Little),
                    isa,
                    Endianness::Little,
                );
                cpu.set_state(&CpuState::hexagon(r)).unwrap();
                for _ in 0..2 {
                    assert!(cpu.step_insn().unwrap().is_none());
                }
                let cause = if peer || !matches!(isa, V68 | V69) {
                    0x15
                } else if ssr != 0 {
                    0x1b
                } else {
                    0
                };
                assert_eq!(
                    cpu.hardware().unwrap().read(6) & 255,
                    cause,
                    "{word:x} {isa:?} {ssr:x}"
                );
                assert_eq!(cpu.instruction_count(), if cause == 0 { 2 } else { 1 });
                assert_eq!(regs(&cpu).r[8], 0);
            }
        }
    }
}

#[test]
fn nondefault_dma_control_wraps_one_complete_monitor_record() {
    let code = [WRITE_DM, READ_DM, 0xa801_c3c0];
    let make = |isa| {
        HexagonVcpu::new_hardware(0, image(&code, Endianness::Little), isa, Endianness::Little)
    };
    let mut cpu = make(HexagonIsa::V68);
    let mut r = HexagonRegisters::default();
    r.r[1] = 2;
    r.r[2] = CONFIG;
    r.r[3] = 0x40;
    cpu.set_state(&CpuState::hexagon(r)).unwrap();
    assert!(cpu.step_insn().unwrap().is_none());
    let saved = cpu.capture_backend_context().unwrap().unwrap();
    let state = cpu.get_state().unwrap();
    assert_eq!(&saved.data[..8], b"RAXHD001");
    assert_eq!(&saved.data[8..12], &CONFIG.to_le_bytes());
    assert_eq!(&saved.data[12..20], b"RAXHS002");
    let mut restored = make(HexagonIsa::V68);
    let before = restored.capture_backend_context().unwrap().unwrap();
    for (offset, bytes) in [
        (8, 0x40u32.to_le_bytes().to_vec()),
        (8, u32::MAX.to_le_bytes().to_vec()),
        (12, b"RAXHD001".to_vec()),
        (12, b"RAXHM009".to_vec()),
    ] {
        let mut bad = saved.clone();
        bad.data[offset..offset + bytes.len()].copy_from_slice(&bytes);
        assert!(
            restored
                .restore_checkpoint_context(&state, &EmulatorState::default(), Some(&bad))
                .is_err()
        );
        assert_eq!(
            restored.capture_backend_context().unwrap().unwrap().data,
            before.data
        );
    }
    for end in 0..21 {
        let mut bad = saved.clone();
        bad.data.truncate(end);
        assert!(
            restored
                .restore_checkpoint_context(&state, &EmulatorState::default(), Some(&bad))
                .is_err()
        );
    }
    assert!(
        make(HexagonIsa::V67)
            .restore_checkpoint_context(&state, &EmulatorState::default(), Some(&saved))
            .is_err()
    );
    restored
        .restore_checkpoint_context(&state, &EmulatorState::default(), Some(&saved))
        .unwrap();
    assert_eq!(restored.dma().configuration(2), CONFIG);
    assert_eq!(
        restored.capture_backend_context().unwrap().unwrap().data,
        saved.data
    );
    for _ in 0..2 {
        assert!(restored.step_insn().unwrap().is_none());
    }
    assert_eq!(regs(&restored).r[0], CONFIG);
    assert_eq!(restored.dma().configuration(2), 0x40);
    assert_eq!(
        &restored.capture_backend_context().unwrap().unwrap().data[..8],
        b"RAXHS002"
    );
}

#[test]
fn lifted_dma_controls_cannot_enable_older_hardware() {
    let mut r = HexagonRegisters::default();
    r.r[1] = 2;
    r.r[2] = CONFIG;
    for level in LEVELS {
        let f = function_at(&[WRITE_DM], level, HexagonIsa::V68, 0);
        let mut ctx = context(&r);
        let ArchRegState::Hexagon(h) = &mut ctx.arch_regs else {
            unreachable!()
        };
        h.hardware = Some(Box::new(HexagonHardware::new(HexagonIsa::V67)));
        let mut mem = FlatMemory::new(0x4000);
        let _ = SmirInterpreter::new().execute_block(&mut ctx, &mut mem, f.entry_block().unwrap());
        let ArchRegState::Hexagon(h) = &ctx.arch_regs else {
            unreachable!()
        };
        assert_eq!(h.dma.configuration(2), 0x40);
        assert_eq!(ctx.insn_count, 0);
        // Initial SSR.EX is set. An invalid instruction enters the
        // double exception vector with the original failure in DIAG.
        assert_eq!(ctx.pc, 8);
        assert_eq!(h.hardware.as_ref().unwrap().read(28) & 255, 0x15);
    }
}

mod transfers;
