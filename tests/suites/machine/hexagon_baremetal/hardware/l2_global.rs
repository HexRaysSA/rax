//! V69 PRM pp.329-332. Only explicit tag operations populate these rows.
use super::*;

const KILL: u32 = 0xa820_c000;
const UNLOCK: u32 = 0xa820_c800;
const CLEAN: u32 = 0xa820_d000;
const FLUSH: u32 = 0xa820_d800;
const SELECT_CLEAN: u32 = 0xa6a0_c000;
const SELECT_FLUSH: u32 = 0xa6c0_c000;
const STATUS: u32 = 0x6e92_c000;
const ACTIVE: u32 = 1 << 31;

fn put(index: u32, tag: u32) -> u32 {
    0xa440_c000 | index << 16 | tag << 8
}

fn get(index: u32, dst: u32) -> u32 {
    0xa460_c000 | index << 16 | dst
}

#[test]
fn global_operations_respect_each_state_and_only_unlock_the_lock_bit() {
    use HexagonIsa::*;
    for isa in [V4, V5, V55, V60, V62, V65, V66, V67, V68, V69] {
        let mut r = HexagonRegisters::default();
        let mut words = Vec::new();
        for way in 0..8 {
            r.r[way] = 0x3ff00 | way as u32;
            r.r[way + 8] = 0xdfff_ff18 | way as u32;
            words.push(put(way as u32, way as u32 + 8));
        }
        // Non-operand bits take both values. Preserve reserved and locked
        // states independently, including a locked but invalid line.
        words.push(CLEAN | 0x001f_23ff);
        for way in 0..8 {
            words.push(get(way, way + 16));
        }
        words.extend([
            UNLOCK,
            get(6, 24),
            get(0, 25),
            FLUSH,
            get(6, 26),
            get(7, 27),
            STATUS | 28,
        ]);
        let (after, _) = traced_revision(&words, r, isa);
        assert_eq!(
            &after.r[16..24],
            &[
                0xdfff_ff18,
                0xdfff_ff19,
                0xdfff_ff1a,
                0xdfff_ff1b,
                0xdfff_ff1c,
                0xdfff_ff1d,
                0xdfff_ff1c,
                0xdfff_ff1f
            ]
        );
        assert_eq!(
            &after.r[24..29],
            &[0xdfff_ff0c, 0xdfff_ff08, 0xdfff_ff08, 0xdfff_ff08, 0]
        );
    }
}

#[test]
fn range_uses_physical_page_bits_from_both_the_tag_and_the_set() {
    // PA 0x8_1234_5000 and 0x8_1234_7000 differ only in a set bit.
    // 0x0_1234_5000 has the same set and differs in the top PA bit.
    // The last entry is another way in the first page.
    for (mask, match_value, hits) in [
        (0x00ff_ffff, 0x0081_2345, [true, false, false, true]),
        (0xabff_ffff, 0x6181_2347, [false, true, false, false]),
        (0x0080_0000, 0, [false, false, true, false]),
        (0x0000_0007, 5, [true, false, true, true]),
        (0, 0, [true; 4]),
        (0, 1, [false; 4]), // match is not ANDed with the mask
        (0x800000, 0x800001, [false; 4]),
    ] {
        for (command, state) in [(SELECT_CLEAN, 4), (SELECT_FLUSH, 0)] {
            for pair in [0u32, 6, 30] {
                let mut r = HexagonRegisters::default();
                r.r[pair as usize] = mask;
                r.r[pair as usize + 1] = match_value;
                r.r[8..12].copy_from_slice(&[0xa000, 0xe003, 0xa004, 0xa007]);
                r.r[12] = 0xd024_681e;
                r.r[13] = 0xc024_681e;
                let (after, _) = traced(
                    &[
                        put(8, 12),
                        put(9, 12),
                        put(10, 13),
                        put(11, 12),
                        command | pair << 8 | 0x001f_20ff,
                        get(8, 16),
                        get(9, 17),
                        get(10, 18),
                        get(11, 19),
                    ],
                    r,
                );
                for (i, hit) in hits.into_iter().enumerate() {
                    let tag = if i == 2 { 0xc024_6818 } else { 0xd024_6818 };
                    assert_eq!(
                        after.r[16 + i],
                        tag | if hit { state } else { 6 },
                        "{pair} {i} {mask:x} {match_value:x}"
                    );
                }
                assert_eq!(
                    (after.r[pair as usize], after.r[pair as usize + 1]),
                    (mask, match_value)
                );
            }
        }
    }
}

#[test]
fn activity_is_read_only_and_each_new_global_operation_restarts_it() {
    for command in [KILL, UNLOCK, CLEAN, FLUSH, SELECT_CLEAN, SELECT_FLUSH] {
        let mut r = HexagonRegisters::default();
        r.r[3] = ACTIVE | 0x40;
        let (after, hw) = traced(
            &[
                0x6703_c012,
                STATUS | 8,
                command,
                STATUS | 9,
                STATUS | 10,
                command,
                KILL,
                STATUS | 11,
                STATUS | 12,
            ],
            r,
        );
        assert_eq!(
            &after.r[8..13],
            &[0x40, ACTIVE | 0x40, 0x40, ACTIVE | 0x40, 0x40]
        );
        assert_eq!(hw.read(18), 0x40);
    }
}

#[test]
fn global_commands_are_solo_privileged_and_take_even_pairs_only() {
    for command in [UNLOCK, CLEAN, FLUSH, SELECT_CLEAN, SELECT_FLUSH] {
        for (ssr, peer, odd, cause) in [
            (0x1_0000, false, false, 0x1b),
            (0x9_0000, false, false, 0x1b),
            (0, true, false, 0x15),
            (0, false, true, 0x15),
        ] {
            if odd && !matches!(command, SELECT_CLEAN | SELECT_FLUSH) {
                continue;
            }
            let mut words = vec![0x6702_c006];
            if peer {
                words.push(0x7800_4022);
            }
            words.push(command | if odd { 31 << 8 } else { 0 });
            let mut cpu = HexagonVcpu::new_hardware(
                0,
                image(&words, Endianness::Little),
                HexagonIsa::V68,
                Endianness::Little,
            );
            let mut r = HexagonRegisters::default();
            r.r[2] = ssr;
            cpu.set_state(&CpuState::hexagon(r)).unwrap();
            for _ in 0..2 {
                assert!(cpu.step_insn().unwrap().is_none());
            }
            assert_eq!(cpu.hardware().unwrap().read(6) & 255, cause, "{command:x}");
            assert_eq!(cpu.hardware().unwrap().read(18) & ACTIVE, 0);
            assert_eq!(cpu.instruction_count(), 1);
            assert_eq!(regs(&cpu).r[2], ssr);
        }
    }
}

#[test]
fn active_global_status_survives_a_checkpoint_without_replaying_the_operation() {
    for populate in [false, true] {
        let words = [
            if populate { put(4, 6) } else { 0x7f00_c000 },
            CLEAN,
            STATUS | 8,
            STATUS | 9,
            get(4, 10),
        ];
        let make = || {
            HexagonVcpu::new_hardware(
                0,
                image(&words, Endianness::Little),
                HexagonIsa::V68,
                Endianness::Little,
            )
        };
        let mut cpu = make();
        let mut r = HexagonRegisters::default();
        r.r[6] = 0xd024_681e;
        cpu.set_state(&CpuState::hexagon(r)).unwrap();
        for _ in 0..2 {
            assert!(cpu.step_insn().unwrap().is_none());
        }
        let state = cpu.get_state().unwrap();
        let saved = cpu.capture_backend_context().unwrap().unwrap();
        assert_eq!(&saved.data[..8], b"RAXHS009");
        let mut restored = make();
        let before = restored.capture_backend_context().unwrap().unwrap();
        for (start, bytes) in [
            (0, b"RAXHS008".to_vec()),
            (13 + 18 * 4, 0u32.to_le_bytes().to_vec()),
            (13 + 17 * 4, 0u32.to_le_bytes().to_vec()),
        ] {
            let mut bad = saved.clone();
            bad.data[start..start + bytes.len()].copy_from_slice(&bytes);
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
        restored
            .restore_checkpoint_context(&state, &EmulatorState::default(), Some(&saved))
            .unwrap();
        assert_eq!(
            restored.capture_backend_context().unwrap().unwrap().data,
            saved.data
        );
        for _ in 0..3 {
            assert!(restored.step_insn().unwrap().is_none());
        }
        assert_eq!(
            &regs(&restored).r[8..11],
            &[ACTIVE, 0, if populate { 0xd024_681c } else { 0 }]
        );
        let stable = restored.capture_backend_context().unwrap().unwrap();
        assert_eq!(
            &stable.data[..8],
            if populate { b"RAXHS008" } else { b"RAXHS002" }
        );
    }
}
