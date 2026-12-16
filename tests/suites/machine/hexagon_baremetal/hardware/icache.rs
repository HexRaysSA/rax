//! LLVM 22 encodings and PRM instruction-cache maintenance tables. The
//! per-revision reference here is intentionally independent of the model.
use super::*;
use HexagonIsa::*;

const RT: u32 = 0x55e4_c000; // Rd=ictagr(R4)
const RD: u32 = 0x55a4_c000; // Rd=icdatar(R4)
const WT: u32 = 0x55c4_c600; // ictagw(R4,R6)
const WD: u32 = 0x55c4_e700; // icdataw(R4,R7)
const INV: u32 = 0x56c4_c800; // icinvidx(R4)
const VA: u32 = 0x56c5_c000; // icinva(R5)
const KILL: u32 = 0x56c0_d000;

fn init() -> HexagonRegisters {
    let mut r = HexagonRegisters::default();
    r.r[4] = 0xf000_00a9; // set 5, word 2, way 1
    r.r[5] = 0x4000_00bf;
    r.r[6] = 0xcbb5_5aa6;
    r.r[7] = 0x1234_abcd;
    r.r[8] = 0xa8; // the other way
    r.r[9] = 0xad; // next word
    r.r[10] = 0xe9; // other set
    r
}

fn with_index(op: u32, rs: u32) -> u32 {
    (op & !0x001f_0000) | (rs << 16)
}

fn tag(isa: HexagonIsa, value: u32) -> u32 {
    let bits = match isa {
        V65 => (value & 0x007f_ffff) << 9,
        V66 | V67 | V68 => (value & 0x001f_ffff) << 10,
        V4 | V5 | V55 | V60 | V62 | V69 => (value & 0x0fff_ffff) << 4,
    };
    bits | ((value >> 31) & 1) | ((value >> 29) & 2)
}

#[test]
fn indexed_tag_format_distinguishes_ways_and_validity_on_every_revision() {
    for isa in [V4, V5, V55, V60, V62, V65, V66, V67, V68, V69] {
        for value in [0xcbb5_5aa6, 0x4000_0000, 0x8000_0000, 0x3fff_ffff, u32::MAX] {
            let mut r = init();
            r.r[6] = value;
            let (after, _) = traced_revision(
                &[
                    RT,
                    WT,
                    RT | 1,
                    with_index(RT, 8) | 2,
                    with_index(RT, 9) | 3,
                    with_index(RT, 10) | 11,
                    VA,
                    RT | 4,
                ],
                r,
                isa,
            );
            let want = tag(isa, value);
            assert_eq!(
                &after.r[..5],
                &[0, want, 0, want, want & !2],
                "{isa:?} {value:08x}"
            );
            assert_eq!(after.r[11], 0);
        }
    }
}

#[test]
fn indexed_data_survives_clear_and_is_separate_from_tag_and_adjacent_words() {
    for isa in [V66, V67, V68, V69] {
        let r = init();
        let data = r.r[7];
        let saved = tag(isa, r.r[6]);
        let (after, _) = traced_revision(
            &[
                RD,
                WD,
                WT,
                RD | 1,
                with_index(RD, 8) | 2,
                with_index(RD, 9) | 3,
                with_index(RD, 10) | 11,
                RT | 12,
                KILL,
                RT | 13,
                RD | 4,
            ],
            r,
            isa,
        );
        assert_eq!(&after.r[..5], &[0, data, 0, 0, data]);
        assert_eq!(&after.r[11..14], &[0, saved, saved & !2]);
    }
}

#[test]
fn indexed_invalidate_does_not_translate_and_only_touches_the_selected_ways() {
    for isa in [V62, V65, V66, V67, V68, V69] {
        let mut r = init();
        // V66 takes the 8-bit index from Rs[13:6], while its tag
        // instructions take the 8-bit index from Rs[12:5].
        r.r[12] = if isa == V66 { 5 << 6 } else { 5 << 5 };
        r.r[12] |= 0xff00_0000;
        let tag = tag(isa, r.r[6]);
        let (after, _) = traced_revision(
            &[
                WT,
                with_index(WT, 8),
                with_index(WT, 10),
                with_index(INV, 12),
                RT,
                with_index(RT, 8) | 1,
                with_index(RT, 10) | 2,
            ],
            r,
            isa,
        );
        assert_eq!(&after.r[..3], &[tag & !2, tag & !2, tag], "{isa:?}");
    }
}

#[test]
fn index_ops_are_privileged_and_ecc_writes_require_v66() {
    for isa in [V4, V5, V55, V60, V62, V65, V66, V67, V68, V69] {
        for word in [WT, WD, RT | 2, RD | 2, INV] {
            let available = word != WD || matches!(isa, V66 | V67 | V68 | V69);
            let mut user = HexagonVcpu::new(
                0,
                image(&[word], Endianness::Little),
                isa,
                Endianness::Little,
            );
            let result = user.step_insn();
            if available {
                assert!(
                    matches!(result, Ok(Some(VcpuExit::Exception(0x1b)))),
                    "{isa:?} {word:x} {result:?}"
                );
            } else {
                assert!(
                    matches!(result, Err(rax::error::Error::Emulator(ref reason)) if reason.contains("ICDATAW requires V66")),
                    "{isa:?} {word:x} {result:?}"
                );
            }
            assert_eq!(user.instruction_count(), 0);
            assert_eq!(user.current_pc(), 0);
            for mode in [0x10000, 0x90000] {
                let mut initial = init();
                initial.r[0] = mode;
                let mut cpu = HexagonVcpu::new_hardware(
                    0,
                    image(&[0x6700_c006, word], Endianness::Little),
                    isa,
                    Endianness::Little,
                );
                cpu.set_state(&CpuState::hexagon(initial.clone())).unwrap();
                for _ in 0..2 {
                    assert!(cpu.step_insn().unwrap().is_none());
                }
                let hw = cpu.hardware().unwrap();
                assert_eq!(
                    hw.read(6) & 255,
                    if available { 0x1b } else { 0x15 },
                    "{isa:?} {word:x}"
                );
                assert_eq!(hw.read(3), 4);
                assert_eq!(regs(&cpu).r, initial.r);
                assert_eq!(cpu.instruction_count(), 1);
            }
        }
    }
}

#[test]
fn indexed_state_preserves_array_contents_across_restore_and_rejects_bad_rows() {
    for endian in [Endianness::Little, Endianness::Big] {
        let ram = image(&[WT, WD, with_index(WT, 10), RT | 1, RD | 2], endian);
        let make = || HexagonVcpu::new_hardware(0, ram.clone(), V68, endian);
        let mut cpu = make();
        let initial = init();
        cpu.set_state(&CpuState::hexagon(initial.clone())).unwrap();
        for _ in 0..3 {
            assert!(cpu.step_insn().unwrap().is_none());
        }
        let state = cpu.get_state().unwrap();
        let saved = cpu.capture_backend_context().unwrap().unwrap();
        assert_eq!(&saved.data[..8], b"RAXHS005");
        // Header, bus flag, S file, JTLB, G file, row count. The first
        // row is keyed by set 5 and way 1. Tags use the read-port layout.
        let row = 13 + 128 * 4 + 128 * 8 + 4 * 4 + 8;
        assert_eq!(saved.data[row..row + 2], 0xa1u16.to_le_bytes());
        let emu = EmulatorState::default();
        let mut next = make();
        for (byte, mask) in [(12, 2), (row, 4), (row + 2, 4), (row + 38, 0x40)] {
            let mut damaged = saved.clone();
            damaged.data[byte] ^= mask;
            assert!(
                next.restore_checkpoint_context(&state, &emu, Some(&damaged))
                    .is_err(),
                "{byte}"
            );
            assert_eq!(next.current_pc(), 0);
            assert_eq!(next.hardware(), Some(&HexagonHardware::new(V68)));
        }
        next.restore_checkpoint_context(&state, &emu, Some(&saved))
            .unwrap();
        assert_eq!(next.hardware(), cpu.hardware());
        assert_eq!(
            next.capture_backend_context().unwrap().unwrap().data,
            saved.data
        );
        assert!(next.step_insn().unwrap().is_none());
        assert!(next.step_insn().unwrap().is_none());
        assert_eq!(regs(&next).r[1], tag(V68, initial.r[6]));
        assert_eq!(regs(&next).r[2], initial.r[7]);
    }
}

#[test]
fn indexed_data_addresses_cover_every_word_and_way() {
    for (isa, ways) in [(V66, 4), (V67, 2), (V68, 2), (V69, 4)] {
        let mut r = init();
        let mut words = Vec::new();
        // Exercise all eight words and distinct payloads, then read
        // through a different way with identical upper selector bits.
        for n in 0..8 {
            r.r[8 + n] = 0xff00_0120 + 4 * n as u32 + ways - 1;
            r.r[16 + n] = 0x8000_0040 + n as u32;
            words.push(with_index(WD & !0x1f00, 8 + n as u32) | ((16 + n as u32) << 8));
        }
        for n in 0..8 {
            words.push(with_index(RD, 8 + n) | n);
        }
        r.r[31] = 0x120;
        words.push(with_index(RD, 31) | 30);
        let (after, _) = traced_revision(&words, r, isa);
        assert_eq!(&after.r[..8], &after.r[16..24]);
        assert_eq!(after.r[30], 0);
    }
}

#[test]
fn old_revision_rejects_an_ecc_write_even_when_lifted_for_a_later_revision() {
    for level in LEVELS {
        let f = function_at(&[WD], level, V69, 0);
        let mut ctx = context(&init());
        let ArchRegState::Hexagon(h) = &mut ctx.arch_regs else {
            unreachable!()
        };
        h.hardware = Some(Box::new(HexagonHardware::new(V65)));
        let result = SmirInterpreter::new().execute_block(
            &mut ctx,
            &mut FlatMemory::new(0x4000),
            f.entry_block().unwrap(),
        );
        // Reset has EX set. An illegal instruction becomes a double
        // exception with the original 0x15 recorded in DIAG.
        assert!(matches!(result, BlockResult::Continue(8)), "{result:?}");
        let ArchRegState::Hexagon(h) = &ctx.arch_regs else {
            unreachable!()
        };
        assert_eq!(h.hardware.as_ref().unwrap().read(28), 0x15);
        assert_eq!(ctx.insn_count, 0);
        assert_eq!(h.r, init().r);
    }
}

#[test]
fn an_indexed_change_and_a_suspended_guest_write_share_the_same_checkpoint() {
    let code = [WT, 0x6302_4000, 0x9185_c002, RT | 1]; // { G1:0=R3:2, R2=memw(R5) }
    let mem = image(&code, Endianness::Little);
    let make = || HexagonVcpu::new_hardware(0, mem.clone(), V69, Endianness::Little);
    let mut cpu = make();
    let mut r = init();
    r.r[2] = 0xff00_ffee;
    r.r[3] = 0x1122_3344;
    r.r[5] = 0xf000_0000;
    cpu.set_state(&CpuState::hexagon(r.clone())).unwrap();
    assert!(cpu.step_insn().unwrap().is_none());
    assert!(matches!(
        cpu.step_insn(),
        Ok(Some(VcpuExit::MmioRead { .. }))
    ));
    let saved = cpu.capture_backend_context().unwrap().unwrap();
    assert_eq!(&saved.data[..8], b"RAXHS005");
    let state = cpu.get_state().unwrap();
    let mut resumed = make();
    resumed
        .restore_checkpoint_context(&state, &EmulatorState::default(), Some(&saved))
        .unwrap();
    assert_eq!(resumed.hardware().unwrap().read_guest(0), 0);
    resumed.complete_io_in(&[1, 2, 3, 4]);
    assert!(resumed.step_insn().unwrap().is_none());
    assert_eq!(resumed.hardware().unwrap().read_guest(0), r.r[2]);
    assert_eq!(resumed.hardware().unwrap().read_guest(1), r.r[3]);
    assert_eq!(regs(&resumed).r[2], 0x0403_0201);
    assert!(resumed.step_insn().unwrap().is_none());
    assert_eq!(regs(&resumed).r[1], tag(V69, r.r[6]));
}

#[test]
fn revision_specific_high_selector_bits_and_paired_lines() {
    for isa in [V62, V65, V66, V67, V68, V69] {
        let mut r = init();
        r.r[8] = r.r[4] ^ (1 << 13);
        r.r[9] = r.r[4] ^ (1 << 5);
        r.r[12] = if isa == V66 { 5 << 6 } else { 5 << 5 };
        let saved = tag(isa, r.r[6]);
        let (after, _) = traced_revision(
            &[
                WT,
                with_index(RT, 8),
                with_index(WT, 9),
                with_index(INV, 12),
                with_index(RT, 9) | 1,
            ],
            r,
            isa,
        );
        assert_eq!(after.r[0], if isa == V62 { 0 } else { saved }, "{isa:?}");
        assert_eq!(
            after.r[1],
            if matches!(isa, V67 | V68) {
                saved & !2
            } else {
                saved
            },
            "{isa:?}"
        );
    }
    for isa in [V66, V67, V68, V69] {
        let mut r = init();
        r.r[8] = r.r[4] ^ (1 << 10);
        r.r[9] = r.r[4] ^ (1 << 13);
        let data = r.r[7];
        let (after, _) = traced_revision(&[WD, with_index(RD, 8), with_index(RD, 9) | 1], r, isa);
        assert_eq!(after.r[0], if isa == V66 { data } else { 0 });
        assert_eq!(after.r[1], if matches!(isa, V67 | V68) { 0 } else { data });
    }
}

#[cfg(all(
    feature = "smir-jit",
    any(target_arch = "x86_64", target_arch = "aarch64")
))]
#[test]
fn indexed_invalidate_evicts_only_native_packets_in_the_selected_index() {
    for isa in [V62, V65, V66, V67, V68, V69] {
        let ram = image(&[INV], Endianness::Little);
        let addresses = [0x40, 0x60, 0x80, 0x1040];
        for pc in addresses {
            ram.write_obj(0x7f00_c000u32.to_le(), GuestAddress(pc))
                .unwrap();
        }
        let mut cpu = HexagonVcpu::new_hardware(0, ram, isa, Endianness::Little);
        let mut input = init();
        input.r[4] = if isa == V66 { 0x80 } else { 0x40 };
        let mut issue = |pc: u64| {
            input.set_pc(pc as u32);
            cpu.set_state(&CpuState::hexagon(input.clone())).unwrap();
            let before = cpu.jit_stats();
            assert!(cpu.step_jit(OptLevel::O2).unwrap().is_none());
            let after = cpu.jit_stats();
            assert_eq!(cpu.current_pc(), pc + 4);
            if std::env::var_os("RAX_NO_JIT").is_none() {
                assert_eq!(after.fallbacks, before.fallbacks);
            }
            after.cache_hits > before.cache_hits
        };
        for pc in addresses {
            assert!(!issue(pc));
        }
        assert!(!issue(0));
        for pc in addresses {
            let evict = pc == 0x40 || (pc == 0x60 && matches!(isa, V67 | V68));
            assert_eq!(
                issue(pc),
                !evict && std::env::var_os("RAX_NO_JIT").is_none(),
                "{isa:?} {pc:x}"
            );
        }
    }
}
