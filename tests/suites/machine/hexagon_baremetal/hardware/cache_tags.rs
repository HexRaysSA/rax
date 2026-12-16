//! V68 PRM Data cache maintenance monitor instructions, L2 cache
//! operations by index, L2 tag read/write. Use raw words on all cores.
use super::*;

const DW: u32 = 0xa404_c600; // dctagw(r4,r6)
const DR: u32 = 0xa424_c002;
const DC: u32 = 0xa224_c000;
const DI: u32 = 0xa244_c000;
const DCI: u32 = 0xa264_c000;
const DK: u32 = 0xa200_c000;
const LW: u32 = 0xa444_c600;
const LR: u32 = 0xa464_c002;
const LC: u32 = 0xa624_c000;
const LI: u32 = 0xa644_c000;
const LCI: u32 = 0xa864_c000;
const LK: u32 = 0xa820_c000;
const ALL: [u32; 10] = [DW, DR, DC, DI, DCI, LW, LR, LC, LI, LCI];

fn inputs(index: u32, value: u32) -> HexagonRegisters {
    let mut r = HexagonRegisters::default();
    r.r[4] = index;
    r.r[6] = value;
    r
}

#[test]
fn data_tag_selectors_state_encoding_and_dash_bits() {
    use HexagonIsa::*;
    for (isa, mask, alias) in [
        (V4, 0xfe7, 0x1008),
        (V5, 0xfe7, 0x1008),
        (V55, 0xfe7, 0x1008),
        (V60, 0xfe7, 0x1008),
        (V62, 0xfe7, 0x1008),
        (V65, 0xfe7, 0x1008),
        (V66, 0x7e3, 0x804),
        (V67, 0x7e3, 0x804),
        (V68, 0x7e3, 0x804),
        (V69, 0x7e3, 0x804),
    ] {
        for state in 0..4 {
            let value = 0x9fab_cdef | (state << 29);
            let mut r = inputs(mask, value);
            r.r[5] = mask ^ alias;
            r.r[7] = mask ^ (mask & 0x7);
            let (after, _) = traced_revision(
                &[
                    DW | 0x20ff,
                    DR | 0x3fe0,
                    DR | 1 << 16 | 1,
                    (DR & !31) | 3 << 16 | 8,
                    DC,
                    (DR & !31) | 9,
                    DCI,
                    (DR & !31) | 10,
                ],
                r,
                isa,
            );
            let expected = 0xab_cdef
                | (if mask == 0x7e3 && state == 3 {
                    1
                } else {
                    state
                }) << 29;
            assert_eq!(after.r[2], expected, "{isa:?} {state}");
            assert_eq!(after.r[3], expected);
            assert_eq!(after.r[8], 0);
            assert_eq!(after.r[9], expected);
            assert_eq!(after.r[10], 0xab_cdef);
        }
    }
}

#[test]
fn l2_preserves_attributes_tag_lock_and_reserve_and_cleans_only_dirty_state() {
    for state in 0..8 {
        for bits in [0, 0x8, 0x10, 0x18] {
            let mut r = inputs(0x3ff07, 0xffff_ffe0 | bits | state);
            r.r[5] = 0xffff_ffff; // ignored upper bits, low three way bits
            let (after, _) = traced(
                &[
                    LW | 0xff,
                    LR | 0x3fe0,
                    LC | 1 << 16,
                    LR | 1,
                    LI | 1 << 16,
                    (LR & !31) | 8,
                ],
                r,
            );
            let fields = 0xdfff_ff00 | bits;
            assert_eq!(after.r[2], fields | state);
            assert_eq!(after.r[3], fields | if state == 6 { 4 } else { state });
            assert_eq!(after.r[8], fields);
        }
    }
    for bad in [8, 0xff, 0x40000, 0x8000_0000] {
        let mut r = inputs(0, 0xfedc_ba96);
        r.r[5] = bad;
        r.r[7] = 4;
        let (after, _) = traced(&[LW, LW | 1 << 16 | 1 << 8, LR | 1 << 16, LR | 1], r);
        assert_eq!(after.r[2], 0);
        assert_eq!(after.r[3], 0xdedc_ba16);
    }
}

#[test]
fn independent_arrays_and_full_kills_preserve_diagnostic_tags() {
    let (r, _) = traced(
        &[
            DW,
            LW,
            DK,
            DR,
            LR | 1,
            DW,
            LK,
            (DR & !31) | 8,
            (LR & !31) | 9,
        ],
        inputs(1, 0x20ab_cd06),
    );
    assert_eq!(r.r[2], 0xab_cd06);
    assert_eq!(r.r[3], 0xab_cd06);
    assert_eq!(r.r[8], 0x20ab_cd06);
    assert_eq!(r.r[9], 0xab_cd00);
}

#[test]
fn indexed_maintenance_uses_packet_old_inputs_and_allows_alu_peers() {
    for (write, read, clean, invalidate, both, value, cleaned, invalid) in [
        (DW, DR, DC, DI, DCI, 0x2012_3400, 0x2012_3400, 0x0012_3400),
        (LW, LR, LC, LI, LCI, 0x1012_3406, 0x1012_3404, 0x1012_3400),
    ] {
        for (op, expected) in [
            (read, value),
            (clean, cleaned),
            (invalidate, invalid),
            (both, invalid),
        ] {
            let mut r = inputs(0, value);
            r.r[5] = 0;
            let (after, _) = traced(&[write, 0x7800_4024, op, read | 1 << 16 | 1], r);
            assert_eq!(after.r[4], 1);
            if op == read {
                assert_eq!(after.r[2], value);
            }
            assert_eq!(after.r[3], expected, "{op:x}");
        }
    }
}

#[test]
fn extended_alu_and_xtype_peers_use_old_operands_for_the_entire_packet() {
    // LLVM 22, -mcpu=hexagonv68. The multiply reads old R2 before the tag
    // load overwrites it. Likewise the tag load uses R4 before the shift.
    for (write, read, value) in [(DW, DR, 0x20ab_cd01), (LW, LR, 0x11ab_cd04)] {
        let mut r = inputs(1, value);
        r.r[2] = 3;
        r.r[3] = 7;
        r.r[5] = 20;
        let (after, _) = traced(
            &[
                write,
                0xed02_4309,
                read, // R9=mpyi(R2,R3)
                0x8c09_4144,
                read, // R4=asl(R9,#1)
            ],
            r.clone(),
        );
        assert_eq!((after.r[2], after.r[4], after.r[9]), (value, 42, 21));
        let (after, _) = traced(&[write, 0x0612_4d15, 0x7800_44e9, read], r.clone());
        assert_eq!((after.r[2], after.r[9]), (value, 0x6123_4567));
        let (after, _) = traced(&[write, 0xed04_4208, 0xf305_4409, read], r);
        assert_eq!((after.r[2], after.r[8], after.r[9]), (value, 3, 21));
    }
}

#[test]
fn each_tag_operation_checks_privilege_and_packet_shape() {
    for cmd in ALL {
        for (status, peer, cause) in [
            (0x10000, None, 0x1b),
            (0x90000, None, 0x1b),
            (0, Some(0x9181_4001), 0x15),
            (0, Some(0xeb01_4203), 0x15), // SFADD is an FPU XTYPE
            (
                0x90000,
                Some(0x7800_4024),
                if matches!(cmd, DW | LW) { 0x15 } else { 0x1b },
            ),
            (0, Some(0x6e80_4001), 0x15),
            (
                0,
                Some(0x7800_4024),
                if matches!(cmd, DW | LW) { 0x15 } else { 0 },
            ),
        ] {
            let mut words = vec![0x6702_c006];
            words.extend(peer);
            words.push(cmd);
            let mut cpu = HexagonVcpu::new_hardware(
                0,
                image(&words, Endianness::Little),
                HexagonIsa::V68,
                Endianness::Little,
            );
            let mut r = inputs(0, 0x2000_0123);
            r.r[1] = 0xf000_0000;
            r.r[2] = status;
            cpu.set_state(&CpuState::hexagon(r)).unwrap();
            for _ in 0..2 {
                assert!(cpu.step_insn().unwrap().is_none());
            }
            assert_eq!(
                cpu.hardware().unwrap().read(6) & 255,
                cause,
                "{cmd:x} {peer:x?}"
            );
            assert_eq!(cpu.instruction_count(), if cause == 0 { 2 } else { 1 });
            assert_eq!(regs(&cpu).r[4], u32::from(cause == 0));
        }
    }
}

#[test]
fn l2_write_requires_its_fixed_zero_bit() {
    let words = [0x6700_c006, LW | 0x2000];
    let mut cpu = HexagonVcpu::new_hardware(
        0,
        image(&words, Endianness::Little),
        HexagonIsa::V68,
        Endianness::Little,
    );
    cpu.set_state(&CpuState::hexagon(inputs(1, 0x1012_3406)))
        .unwrap();
    for _ in 0..2 {
        assert!(cpu.step_insn().unwrap().is_none());
    }
    assert_eq!(cpu.hardware().unwrap().read(6), 0x2_0015);
    assert_eq!(cpu.instruction_count(), 1);
}

#[test]
fn duplicate_result_is_precise_and_indexed_read_can_overwrite_its_selector() {
    for (write, read, value) in [(DW, DR, 0x20ab_cd01), (LW, LR, 0x11ab_cd04)] {
        let r = inputs(1, value);
        let (after, _) = traced(&[write, (read & !31) | 4], r.clone());
        assert_eq!(after.r[4], value);
        let words = [0x6700_c006, write, 0x7800_4022, read]; // R2=#1 and tag load to R2
        let mut cpu = HexagonVcpu::new_hardware(
            0,
            image(&words, Endianness::Little),
            HexagonIsa::V68,
            Endianness::Little,
        );
        cpu.set_state(&CpuState::hexagon(r)).unwrap();
        for _ in 0..3 {
            assert!(cpu.step_insn().unwrap().is_none());
        }
        let hw = cpu.hardware().unwrap();
        assert_eq!(hw.read(6), 0x2_001d);
        assert_eq!(hw.read(3), 8);
        assert_eq!(regs(&cpu).r[2], 0);
        assert_eq!(cpu.instruction_count(), 2);
    }
}

#[test]
fn ordered_sparse_rows_survive_idle_and_invalid_versions_fail_atomically() {
    let words = [DW, DW | 1 << 16 | 1 << 8, LW, 0x6444_c000, DR, LR | 1]; // WAIT, then both reads
    for endian in [Endianness::Little, Endianness::Big] {
        let ram = image(&words, endian);
        let make = || HexagonVcpu::new_hardware(0, ram.clone(), HexagonIsa::V68, endian);
        let mut cpu = make();
        let mut r = inputs(0, 0x2034_ab06);
        r.r[5] = 1;
        r.r[7] = 0x2012_aa11;
        cpu.set_state(&CpuState::hexagon(r)).unwrap();
        for _ in 0..3 {
            assert!(cpu.step_insn().unwrap().is_none());
        }
        assert!(matches!(cpu.step_insn(), Ok(Some(VcpuExit::Hlt))));
        let state = cpu.get_state().unwrap();
        let saved = cpu.capture_backend_context().unwrap().unwrap();
        assert_eq!(&saved.data[..8], b"RAXHS008");
        let mut restored = make();
        let before = restored.capture_backend_context().unwrap().unwrap();
        // Header, S file, JTLB, G file, two empty I-cache vectors.
        let count = 13 + 128 * 4 + 128 * 8 + 4 * 4 + 2 * 8;
        let first = count + 8;
        let second = first + 6;
        let unified = second + 6 + 8;
        assert_eq!(saved.data[count..first], 2u64.to_le_bytes());
        assert_eq!(saved.data[second..second + 2], 1u16.to_le_bytes());
        assert_eq!(
            saved.data[unified + 2..unified + 6],
            0x0034_ab06u32.to_le_bytes()
        );
        for (start, bytes) in [
            (0, b"RAXHS007".to_vec()),
            (first + 2, vec![0; 4]),
            (second, vec![0, 0]),     // duplicate
            (second, vec![0, 1]),     // D key 256
            (second + 5, vec![0x60]), // noncanonical WT state
            (second + 5, vec![0x21]), // reserved high tag bits
            (unified, vec![0, 32]),
            (unified + 2, vec![0x26]),
        ] {
            let mut bad = saved.clone();
            bad.data[start..start + bytes.len()].copy_from_slice(&bytes);
            assert!(
                restored
                    .restore_checkpoint_context(&state, &EmulatorState::default(), Some(&bad))
                    .is_err(),
                "{start} {bytes:x?}"
            );
            assert_eq!(
                restored.capture_backend_context().unwrap().unwrap().data,
                before.data
            );
        }
        restored
            .restore_checkpoint_context(&state, &EmulatorState::default(), Some(&saved))
            .unwrap();
        assert!(matches!(restored.step_insn(), Ok(Some(VcpuExit::Hlt))));
        assert_eq!(
            restored.capture_backend_context().unwrap().unwrap().data,
            saved.data
        );
        restored.wake();
        for _ in 0..2 {
            assert!(restored.step_insn().unwrap().is_none());
        }
        assert_eq!(regs(&restored).r[2], 0x2034_ab06);
        assert_eq!(regs(&restored).r[3], 0x0034_ab06);
    }
}

#[test]
fn zero_rows_disappear_and_plain_monitor_snapshot_stays_canonical() {
    let r = inputs(1, 0x2012_3404);
    let mut cpu = HexagonVcpu::new_hardware(
        0,
        image(&[DW, LW, DW & !0x1f00, LW & !0x1f00], Endianness::Little),
        HexagonIsa::V68,
        Endianness::Little,
    );
    cpu.set_state(&CpuState::hexagon(r)).unwrap();
    for version in [b"RAXHS008", b"RAXHS008", b"RAXHS008", b"RAXHS002"] {
        assert!(cpu.step_insn().unwrap().is_none());
        assert_eq!(
            &cpu.capture_backend_context().unwrap().unwrap().data[..8],
            version
        );
    }
}
