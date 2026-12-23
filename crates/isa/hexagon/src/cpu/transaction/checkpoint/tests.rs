//! Actual packet continuation and admission, including private forwarding state.
use super::*;
use crate::memory_access::{DEBUG_MMIO_BASE, SERIAL_MMIO_BASE};
use vm_memory::Bytes;

fn cpu(words: &[u32], isa: HexagonIsa, endian: Endianness) -> HexagonVcpu {
    let mem = Arc::new(GuestMemoryMmap::from_ranges(&[(GuestAddress(0), 0x10000)]).unwrap());
    for (i, word) in words.iter().enumerate() {
        let bytes = match endian {
            Endianness::Little => word.to_le_bytes(),
            Endianness::Big => word.to_be_bytes(),
        };
        mem.write_slice(&bytes, GuestAddress(0x1000 + 4 * i as u64))
            .unwrap();
    }
    let mut cpu = HexagonVcpu::new(2, mem, isa, endian);
    cpu.set_pc(0x1000);
    cpu
}
fn m(words: &[u32]) -> HexagonVcpu {
    cpu(words, HexagonIsa::V68, Endianness::Little)
}
fn restore(source: &HexagonVcpu, target: &mut HexagonVcpu) {
    target
        .restore_private(
            &source.get_state().unwrap(),
            &EmulatorState::default(),
            &source.capture_private(false).unwrap(),
        )
        .unwrap();
}
fn read(cpu: &HexagonVcpu, at: u64) -> u32 {
    let mut b = [0; 4];
    cpu.mem.read_slice(&mut b, GuestAddress(at)).unwrap();
    u32::from_le_bytes(b)
}

#[test]
fn all_isa_and_endian_profiles_preserve_retirement_without_replacing_target_memory() {
    use HexagonIsa::*;
    for isa in [V4, V5, V55, V60, V62, V65, V66, V67, V68, V69] {
        for endian in [Endianness::Little, Endianness::Big] {
            let mut source = cpu(&[0x7800_c540, 0x7800_c540], isa, endian);
            source.step_insn().unwrap();
            let mut target = cpu(&[0x7800_c540, 0x7800_c540], isa, endian);
            let owner = target.mem.clone();
            restore(&source, &mut target);
            assert!(Arc::ptr_eq(&owner, &target.mem));
            assert_eq!(
                target.capture_private(false).unwrap().data,
                source.capture_private(false).unwrap().data
            );
            target.step_insn().unwrap();
            assert_eq!(target.instruction_count(), 2);
            assert_eq!(target.regs.r[0], 42);
        }
    }
}
#[test]
fn pending_input_retains_earlier_gpr_forwarding_until_packet_commit() {
    // LLVM 23 hexagonv68: {r24=#1; r1=memw(r2)}.
    let words = [0x7800_4038, 0x9182_c001];
    let mut source = m(&words);
    source.regs.r[2] = 0xf000_0000;
    assert!(matches!(
        source.step_insn().unwrap(),
        Some(VcpuExit::MmioRead { size: 4, .. })
    ));
    assert_eq!(source.old_regs().r[24], 0);
    let mut target = m(&words);
    restore(&source, &mut target);
    for c in [&mut source, &mut target] {
        c.complete_io_in(&0x1122_3344u32.to_le_bytes());
        assert!(c.step_insn().unwrap().is_none());
        assert_eq!(c.regs.r[24], 1);
        assert_eq!(c.regs.r[1], 0x1122_3344);
        assert_eq!(c.packets, 1);
    }
}
#[test]
fn pending_duplex_uses_its_original_word_after_guest_code_changes() {
    // LLVM 23 hexagonv68: {r0=memb(r2); r1=memb(r3)}.
    let word = 0x3020_1031;
    let mut source = m(&[word]);
    source.regs.r[2] = 0xf000_0000;
    source.regs.r[3] = 0x2000;
    source
        .mem
        .write_slice(&[0x7f], GuestAddress(0x2000))
        .unwrap();
    assert!(matches!(
        source.step_insn().unwrap(),
        Some(VcpuExit::MmioRead { size: 1, .. })
    ));
    assert_eq!(
        source.pending_packet.as_ref().unwrap().pending_duplex,
        Some(word)
    );
    let raw = source.capture_private(false).unwrap();
    let state = source.get_state().unwrap();
    let mut target = m(&[word]);
    target
        .mem
        .write_slice(&[0x7f], GuestAddress(0x2000))
        .unwrap();
    for c in [&source, &target] {
        c.mem
            .write_slice(&0xffff_ffffu32.to_le_bytes(), GuestAddress(0x1000))
            .unwrap();
    }
    target
        .restore_private(&state, &EmulatorState::default(), &raw)
        .unwrap();
    for c in [&mut source, &mut target] {
        c.complete_io_in(&[42]);
        assert!(c.step_insn().unwrap().is_none());
        assert_eq!((c.regs.r[0], c.regs.r[1], c.packets), (42, 127, 1));
    }
}
#[test]
fn hvx_result_survives_a_later_suspended_scalar_input() {
    // LLVM 23 hexagonv68,+hvx,+hvx-length128b: {v7.w=vadd(v1.w,v2.w); r0=memb(r2)}.
    let words = [0x1c42_4107, 0x9102_c000];
    let mut source = m(&words);
    source.regs.r[2] = 0xf000_0000;
    source.regs.v[1] = std::array::from_fn(|i| i as u32);
    source.regs.v[2] = [2; 32];
    source.regs.v[7] = [0x7777_7777; 32];
    assert!(matches!(
        source.step_insn().unwrap(),
        Some(VcpuExit::MmioRead { .. })
    ));
    assert_eq!(source.old_regs().v[7], [0x7777_7777; 32]);
    let mut target = m(&words);
    restore(&source, &mut target);
    for c in [&mut source, &mut target] {
        c.complete_io_in(&[42]);
        assert!(c.step_insn().unwrap().is_none());
        assert_eq!(c.regs.v[7], std::array::from_fn(|i| i as u32 + 2));
        assert_eq!(c.packets, 1);
    }
}
#[test]
fn returned_mmio_outputs_are_not_replayed_by_restoration() {
    // LLVM 23 hexagonv68: {memw(r2)=r3; memw(r4)=r5}.
    let words = [0xa023_0045];
    let mut source = m(&words);
    source.regs.r[2] = 0xf000_0000;
    source.regs.r[3] = 0x1122_3344;
    source.regs.r[4] = 0xf000_0004;
    source.regs.r[5] = 0x5566_7788;
    let first = source.step_insn().unwrap();
    assert!(matches!(
        first,
        Some(VcpuExit::MmioWrite {
            addr: 0xf000_0000,
            ..
        })
    ));
    assert_eq!(source.packets, 0);
    let mut target = m(&words);
    restore(&source, &mut target);
    for c in [&mut source, &mut target] {
        let Some(VcpuExit::MmioWrite { addr, data }) = c.step_insn().unwrap() else {
            panic!()
        };
        assert_eq!(addr, 0xf000_0004);
        assert_eq!(data, 0x5566_7788u32.to_le_bytes());
        assert!(c.step_insn().unwrap().is_none());
        assert_eq!(c.packets, 1);
    }
}
#[test]
fn deferred_ram_publishes_after_the_already_returned_output_without_replay() {
    let words = [0xa023_0045];
    let mut source = m(&words);
    source.regs.r[2] = 0x2000;
    source.regs.r[3] = 0x1122_3344;
    source.regs.r[4] = 0xf000_0004;
    source.regs.r[5] = 0x5566_7788;
    assert!(matches!(
        source.step_insn().unwrap(),
        Some(VcpuExit::MmioWrite {
            addr: 0xf000_0004,
            ..
        })
    ));
    assert_eq!(read(&source, 0x2000), 0);
    let mut target = m(&words);
    restore(&source, &mut target);
    assert_eq!(read(&target, 0x2000), 0);
    for c in [&mut source, &mut target] {
        assert!(c.step_insn().unwrap().is_none());
        assert_eq!(read(c, 0x2000), 0x1122_3344);
        assert_eq!(c.packets, 1);
    }
}
#[test]
fn cancellation_and_foreign_scope_cannot_enable_candidate_entry() {
    let mut source = m(&[0x7800_c540, 0x7800_c540]);
    source.step_insn().unwrap();
    let target = m(&[0x7800_c540, 0x7800_c540]);
    let before = target.capture_private(false).unwrap().data;
    let mut candidate = target
        .prepare_private(
            &source.get_state().unwrap(),
            &EmulatorState::default(),
            &source.capture_private(false).unwrap(),
        )
        .unwrap();
    assert!(candidate.capture_private(false).is_err());
    assert!(candidate.step_insn().is_err());
    assert!(candidate.run_retirement_budget(0).is_ok());
    {
        let bindings = CheckpointBindings::new(&source.mem, vec![]);
        let scope = bindings.enter().unwrap();
        assert!(candidate.publication(&scope).is_err());
    }
    {
        let bindings = CheckpointBindings::new(&target.mem, vec![]);
        let scope = bindings.enter().unwrap();
        drop(candidate.publication(&scope).unwrap());
    }
    assert!(candidate.step_insn().is_err());
    assert_eq!(target.capture_private(false).unwrap().data, before);
    {
        let bindings = CheckpointBindings::new(&target.mem, vec![]);
        let scope = bindings.enter().unwrap();
        candidate.publication(&scope).unwrap().commit();
    }
    candidate.step_insn().unwrap();
    assert_eq!(candidate.packets, 2);
}
#[test]
fn private_projection_profile_and_phase_conflicts_reject_without_mutation() {
    let source = m(&[0x7800_c540]);
    let mut target = m(&[0x7800_c540]);
    let before = target.capture_private(false).unwrap().data;
    let state = source.get_state().unwrap();
    let raw = source.capture_private(false).unwrap();
    for mutation in 0..5 {
        let mut bad = raw.clone();
        if mutation == 0 {
            bad.data[0] ^= 1;
        } else {
            let mut current: CurrentImage = rax_core::codec::deserialize(&bad.data[8..]).unwrap();
            let image = &mut current.core;
            match mutation {
                1 => image.id += 1,
                2 => image.isa = HexagonIsa::V4,
                3 => image.producers.push(255),
                4 => image.finished = Some(Finished::Continue),
                _ => unreachable!(),
            }
            bad.data.truncate(8);
            bad.data
                .extend(rax_core::codec::serialize(&current).unwrap());
        }
        assert!(
            target
                .restore_private(&state, &EmulatorState::default(), &bad)
                .is_err()
        );
        assert_eq!(target.capture_private(false).unwrap().data, before);
    }
    let mut state = state;
    let CpuState::Hexagon(ref mut h) = state else {
        unreachable!()
    };
    h.regs.r[0] ^= 1;
    assert!(
        target
            .restore_private(&state, &EmulatorState::default(), &raw)
            .is_err()
    );
    assert_eq!(target.capture_private(false).unwrap().data, before);
}

#[test]
fn oversized_packet_collection_counts_reject_before_reading_elements() {
    for which in 0..3 {
        let source = m(&[0x7800_c540]);
        let mut image = Image::capture(&source).unwrap();
        match which {
            0 => {
                image.writes = (0..=MAX_WRITES)
                    .map(|_| WriteImage {
                        upper: 0,
                        address: 0,
                        data: vec![],
                    })
                    .collect()
            }
            1 => {
                image.outputs = (0..=MAX_OUTPUTS)
                    .map(|_| OutputImage {
                        address: 0xf000_0000,
                        data: vec![],
                    })
                    .collect()
            }
            2 => image.producers = vec![0; 5],
            _ => unreachable!(),
        }
        let raw = rax_core::codec::serialize(&image).unwrap();
        let error = rax_core::codec::deserialize_limited::<Image, MAX_PAYLOAD>(&raw)
            .err()
            .expect("oversized field decoded")
            .to_string();
        assert!(error.contains("collection count exceeds bound"), "{error}");
    }
}

#[test]
fn non_duplex_parse_bits_reject_before_any_target_mutation() {
    let mut source = m(&[0x3020_1031]);
    source.regs.r[2] = 0xf000_0000;
    source.regs.r[3] = 0x2000;
    assert!(matches!(
        source.step_insn().unwrap(),
        Some(VcpuExit::MmioRead { size: 1, .. })
    ));
    let state = source.get_state().unwrap();
    let raw = source.capture_private(false).unwrap();
    let mut target = m(&[0x3020_1031]);
    let before = target.capture_private(false).unwrap().data;
    for parse in [1u32, 2, 3] {
        let mut current: CurrentImage = rax_core::codec::deserialize(&raw.data[8..]).unwrap();
        let image = &mut current.core;
        image.packet.as_mut().unwrap().pending_duplex = Some(0x3020_1031 | (parse << 14));
        let mut bad = raw.clone();
        bad.data.truncate(8);
        bad.data
            .extend(rax_core::codec::serialize(&current).unwrap());
        let error = target
            .restore_private(&state, &EmulatorState::default(), &bad)
            .err()
            .expect("a normal-word classification was accepted as retained duplex")
            .to_string();
        assert!(error.contains("not duplex"), "{error}");
        assert_eq!(target.capture_private(false).unwrap().data, before);
    }
}

#[test]
fn host_register_and_pc_overlays_preserve_idle_local_rights() {
    let mut source = m(&[0x9202_c001, 0xa0a2_c300]);
    source.regs.r[2] = 0x2000;
    source.regs.r[3] = 0x5566_7788;
    source.step_insn().unwrap();
    let mut state = source.get_state().unwrap();
    let CpuState::Hexagon(ref mut h) = state else {
        unreachable!()
    };
    h.regs.r[10] = 7;
    source.update_state(&state).unwrap();
    source.set_current_pc(0x1004).unwrap();
    assert!(source.step_insn().unwrap().is_none());
    assert_eq!(source.regs.p[0], 255);
    assert_eq!(source.regs.r[10], 7);
    assert_eq!(source.packets, 2);
    assert_eq!(read(&source, 0x2000), 0x5566_7788);
}
#[test]
fn pending_host_edits_reject_and_identical_controls_preserve_saved_work() {
    let mut source = m(&[0x7800_4038, 0x9182_c001]);
    source.regs.r[2] = 0xf000_0000;
    source.step_insn().unwrap();
    let before = source.capture_private(false).unwrap().data;
    let state = source.get_state().unwrap();
    source.update_state(&state).unwrap();
    source.set_current_pc(0x1000).unwrap();
    assert_eq!(source.capture_private(false).unwrap().data, before);
    assert!(source.set_current_pc(0x1004).is_err());
    assert_eq!(source.capture_private(false).unwrap().data, before);
    let mut state = state;
    let CpuState::Hexagon(ref mut h) = state else {
        unreachable!()
    };
    h.regs.r[10] = 7;
    assert!(source.update_state(&state).is_err());
    assert_eq!(source.capture_private(false).unwrap().data, before);
    source.complete_io_in(&0x1122_3344u32.to_le_bytes());
    source.step_insn().unwrap();
    assert_eq!(source.regs.r[24], 1);
    assert_eq!(source.regs.r[1], 0x1122_3344);
    assert_eq!(source.packets, 1);
}

#[test]
fn scalar_history_preserves_nonwriters_and_data_destinations_at_mmio() {
    // The compare has no GPR result. The load writes R1 (address) and R4
    // (data), and the store must select R4, even after input was delivered.
    let words = [0x7505_4000, 0x9b81_4024, 0xa1a2_d200];
    for delivered in [false, true] {
        let mut source = m(&words);
        source.regs.r[1] = DEBUG_MMIO_BASE as u32;
        source.regs.r[2] = 0x2000;
        assert!(matches!(
            source.step_insn().unwrap(),
            Some(VcpuExit::MmioRead { size: 4, .. })
        ));
        let input = 0x1122_3344u32.to_le_bytes();
        if delivered {
            source.complete_io_in(&input);
        }
        let raw = source.capture_private(false).unwrap();
        assert_eq!(&raw.data[..8], b"RAXHX006");
        let current: CurrentImage = rax_core::codec::deserialize(&raw.data[8..]).unwrap();
        assert_eq!(current.core.producers, [NO_SCALAR_RESULT, 4]);
        let mut target = m(&words);
        restore(&source, &mut target);
        if !delivered {
            target.complete_io_in(&input);
        }
        assert!(target.step_insn().unwrap().is_none());
        assert_eq!(read(&target, 0x2000), 0x1122_3344);
        assert_eq!(target.regs.r[1], DEBUG_MMIO_BASE as u32 + 4);
        assert_eq!(target.instruction_count(), 1);
    }
}

#[test]
fn legacy_checkpoint_admits_idle_state_but_rejects_ambiguous_forwarding() {
    let words = [0x9b81_4024, 0xa1a2_d200];
    let mut source = m(&words);
    source.regs.r[1] = DEBUG_MMIO_BASE as u32;
    source.regs.r[2] = 0x2000;
    let mut target = m(&words);
    let emulator = EmulatorState::default();
    let mut legacy = source.capture_private(false).unwrap();
    legacy.data = LEGACY_TAG.to_vec();
    legacy
        .data
        .extend(rax_core::codec::serialize(&Image::capture(&source).unwrap()).unwrap());
    target
        .restore_private(&source.get_state().unwrap(), &emulator, &legacy)
        .unwrap();
    let before = target.capture_private(false).unwrap().data;
    assert!(matches!(
        source.step_insn().unwrap(),
        Some(VcpuExit::MmioRead { .. })
    ));
    let mut image = Image::capture(&source).unwrap();
    // A v1 writer selected the lower register number, R1, dropping R4.
    image.producers = vec![1];
    legacy.data.truncate(8);
    legacy
        .data
        .extend(rax_core::codec::serialize(&image).unwrap());
    assert!(
        target
            .restore_private(&source.get_state().unwrap(), &emulator, &legacy)
            .is_err()
    );
    assert_eq!(target.capture_private(false).unwrap().data, before);
}

#[test]
fn suspended_fp_packet_reports_a_single_post_commit_trap_after_restore() {
    // { R0=sfadd(R1,R2); R3=memw(R4) } or { ...; memw(R4)=R3 }.
    // Exact 1 + 1 leaves the existing enabled sticky unchanged. Comparing
    // old and working USR cannot recover whether an FP slot issued.
    for (second, read) in [(0x9184_c003, true), (0xa184_c300, false)] {
        let words = [0xeb01_4200, second, 0x7f00_c000];
        let mut source = m(&words);
        source.regs.r[1] = 0x3f80_0000;
        source.regs.r[2] = 0x3f80_0000;
        source.regs.r[3] = 99;
        source.regs.r[4] = DEBUG_MMIO_BASE as u32;
        source.regs.c[8] = 0x0200_0002;
        let exit = source.step_insn().unwrap();
        assert!(matches!(
            (read, exit),
            (true, Some(VcpuExit::MmioRead { size: 4, .. }))
                | (false, Some(VcpuExit::MmioWrite { .. }))
        ));
        assert_eq!(source.old_regs().r[0], 0);
        assert_eq!(source.instruction_count(), 0);
        let mut target = m(&words);
        restore(&source, &mut target);
        for c in [&mut source, &mut target] {
            if read {
                c.complete_io_in(&77u32.to_le_bytes());
            }
            assert!(matches!(
                c.step_insn().unwrap(),
                Some(VcpuExit::Exception(0xbf))
            ));
            assert_eq!(c.instruction_count(), 1);
            assert_eq!(c.regs.pc(), 0x1008);
            assert_eq!(c.regs.r[0], 0x4000_0000);
            assert_eq!(c.regs.r[3], if read { 77 } else { 99 });
            assert_eq!(c.regs.usr(), 0x0200_0002);
            assert!(c.step_insn().unwrap().is_none());
            assert_eq!(c.instruction_count(), 2);
        }
    }
}

#[test]
fn checkpoint_validates_fp_phase_and_admits_unambiguous_v2() {
    let words = [0xeb01_4200, 0x9184_c003];
    let mut source = m(&words);
    source.regs.r[4] = DEBUG_MMIO_BASE as u32;
    source.regs.c[8] = 0x0200_0002;
    let mut target = m(&words);
    let emulator = EmulatorState::default();
    let mut raw = source.capture_private(false).unwrap();
    let idle = target.capture_private(false).unwrap().data;
    let mut image: CurrentImage = rax_core::codec::deserialize(&raw.data[8..]).unwrap();
    image.floating_point = true;
    raw.data.truncate(8);
    raw.data.extend(rax_core::codec::serialize(&image).unwrap());
    assert!(
        target
            .restore_private(&source.get_state().unwrap(), &emulator, &raw)
            .is_err()
    );
    assert_eq!(target.capture_private(false).unwrap().data, idle);
    raw.data = V2_TAG.to_vec();
    raw.data
        .extend(rax_core::codec::serialize(&image.core).unwrap());
    target
        .restore_private(&source.get_state().unwrap(), &emulator, &raw)
        .unwrap();
    let before = target.capture_private(false).unwrap().data;
    assert!(matches!(
        source.step_insn().unwrap(),
        Some(VcpuExit::MmioRead { .. })
    ));
    raw.data.truncate(8);
    raw.data
        .extend(rax_core::codec::serialize(&Image::capture(&source).unwrap()).unwrap());
    let error = target
        .restore_private(&source.get_state().unwrap(), &emulator, &raw)
        .unwrap_err();
    assert!(
        error
            .to_string()
            .contains("ambiguous legacy floating-point trap"),
        "{error}"
    );
    assert_eq!(target.capture_private(false).unwrap().data, before);
}

#[test]
fn legacy_rights_with_ambiguous_size_cannot_be_promoted_on_restore() {
    let words = [0x9201_d004, 0xa0e1_c200];
    let mut source = m(&words);
    source.regs.r[1] = 0x2000;
    source.regs.r[2] = 0x1122_3344;
    source.regs.r[3] = 0x5566_7788;
    let emulator = EmulatorState::default();
    let mut target = m(&words);
    let mut raw = source.capture_private(false).unwrap();
    let idle: CurrentImage = rax_core::codec::deserialize(&raw.data[8..]).unwrap();
    raw.data = V3_TAG.to_vec();
    raw.data.extend(
        rax_core::codec::serialize(&V3Image {
            core: idle.core,
            floating_point: idle.floating_point,
        })
        .unwrap(),
    );
    target
        .restore_private(&source.get_state().unwrap(), &emulator, &raw)
        .unwrap();
    let before = target.capture_private(false).unwrap().data;
    source.step_insn().unwrap();
    let live = source.capture_private(false).unwrap();
    let mut image: CurrentImage = rax_core::codec::deserialize(&live.data[8..]).unwrap();
    assert_eq!(image.reservation_size, Some(8));
    assert_eq!(image.core.reservation, Some(0x2000));
    let state = source.get_state().unwrap();
    for (size, address) in [
        (None, 0x2000),
        (Some(2), 0x2000),
        (Some(8), 0x2004),
        (Some(8), 0x10000),
    ] {
        image.reservation_size = size;
        image.core.reservation = Some(address);
        let mut bad = live.clone();
        bad.data.truncate(8);
        bad.data.extend(rax_core::codec::serialize(&image).unwrap());
        assert!(target.restore_private(&state, &emulator, &bad).is_err());
        assert_eq!(target.capture_private(false).unwrap().data, before);
    }
    image.core.reservation = Some(0x2000);
    for tag in [LEGACY_TAG, V2_TAG, V3_TAG] {
        let mut old = live.clone();
        old.data = tag.to_vec();
        old.data
            .extend(rax_core::codec::serialize(&image.core).unwrap());
        if tag == V3_TAG {
            old.data.extend(rax_core::codec::serialize(&false).unwrap());
        }
        assert!(target.restore_private(&state, &emulator, &old).is_err());
        assert_eq!(target.capture_private(false).unwrap().data, before);
    }
    restore(&source, &mut target);
    assert_eq!(
        target.monitor.get(),
        Some(Reservation {
            address: 0x2000,
            size: 8
        })
    );
    target.step_insn().unwrap();
    assert_eq!(target.regs.p[0], 0xff);
    assert_eq!(read(&target, 0x2000), 0x1122_3344);
    assert_eq!(read(&target, 0x2004), 0x5566_7788);
}

#[test]
fn interrupted_packet_cannot_resurrect_a_reservation_lost_during_mmio() {
    let words = [0x9201_c004, 0x9186_4005, 0xa187_c200];
    let mut source = m(&words);
    source.regs.r[1] = 0x2000;
    source.regs.r[6] = DEBUG_MMIO_BASE as u32;
    source.regs.r[7] = 0x2001;
    source.step_insn().unwrap();
    assert!(matches!(
        source.step_insn().unwrap(),
        Some(VcpuExit::MmioRead { .. })
    ));
    let mut target = m(&words);
    restore(&source, &mut target);
    for cpu in [&mut source, &mut target] {
        assert!(cpu.monitor.get().is_some());
        rax_memory::reservations::write(&cpu.mem, 0x2001, &[0]).unwrap();
        cpu.complete_io_in(&[0; 4]);
        assert!(matches!(cpu.step_insn(), Err(Error::AlignmentFault { .. })));
        assert!(cpu.monitor.get().is_none());
        assert_eq!(cpu.instruction_count(), 1);
    }
}

#[test]
fn suspended_vector_store_uses_admitted_words_and_selected_producer() {
    // LLVM 22 V69 { v2.w=vadd(v0.w,v1.w); v3=vxor(v4,v5);
    //               r0=memb(r2); vmem(r4)=v2.new }. Os=4 selects V2.
    let words = [0x1c41_4002, 0x1c25_44e3, 0x9102_4000, 0x2824_c024];
    let mut source = m(&words);
    source.regs.r[2] = SERIAL_MMIO_BASE as u32;
    source.regs.r[4] = 0x2000;
    for (r, value) in [(0, 1), (1, 2), (4, 4), (5, 3)] {
        source.regs.v[r].fill(value);
    }
    assert!(matches!(
        source.step_insn().unwrap(),
        Some(VcpuExit::MmioRead { size: 1, .. })
    ));
    let mut target = m(&words);
    let public = source.get_state().unwrap();
    let raw = source.capture_private(false).unwrap();
    let before = target.capture_private(false).unwrap().data;
    for corruption in 0..6 {
        let mut current: CurrentImage = rax_core::codec::deserialize(&raw.data[8..]).unwrap();
        let mut bad = raw.clone();
        bad.data.truncate(8);
        match corruption {
            0 => current.core.last_v = Some(3),
            1 => current.admitted[3] = Some(0x2824_c022),
            2 => current.admitted[1] = None,
            3 => current.admitted[3] = Some(0x2824_4024),
            4 => current.admitted[2] = Some(0x9102_c000),
            _ => {}
        }
        if corruption == 5 {
            bad.data = V4_TAG.to_vec();
            bad.data.extend(
                rax_core::codec::serialize(&V4Image {
                    core: current.core,
                    floating_point: false,
                    reservation_size: None,
                })
                .unwrap(),
            );
        } else {
            bad.data
                .extend(rax_core::codec::serialize(&current).unwrap());
        }
        assert!(
            target
                .restore_private(&public, &EmulatorState::default(), &bad)
                .is_err(),
            "corruption {corruption}"
        );
        assert_eq!(target.capture_private(false).unwrap().data, before);
    }
    restore(&source, &mut target);
    for c in [&mut source, &mut target] {
        // Replacing Os with 2 in RAM would otherwise choose V3.
        c.mem
            .write_slice(&0x2824_c022u32.to_le_bytes(), GuestAddress(0x100c))
            .unwrap();
        c.complete_io_in(&[42]);
        assert!(c.step_insn().unwrap().is_none());
        assert_eq!(
            (c.regs.r[0], c.regs.v[2][0], c.regs.v[3][0], c.packets),
            (42, 3, 7, 1)
        );
        for lane in 0..32 {
            assert_eq!(read(c, 0x2000 + 4 * lane), 3);
        }
    }
}

#[test]
fn suspended_current_load_uses_the_single_forwarded_read_after_restore() {
    let words = [0x9102_4000, 0x2804_c020];
    let mut source = m(&words);
    source.regs.r[2] = SERIAL_MMIO_BASE as u32;
    source.regs.r[4] = 0x2000;
    source
        .mem
        .write_slice(&[0x5a; 128], GuestAddress(0x2000))
        .unwrap();
    assert!(matches!(
        source.step_insn().unwrap(),
        Some(VcpuExit::MmioRead { size: 1, .. })
    ));
    let mut target = m(&words);
    let mut raw = source.capture_private(false).unwrap();
    let mut current: CurrentImage = rax_core::codec::deserialize(&raw.data[8..]).unwrap();
    current.core.new_v_tmp[0] = None;
    raw.data.truncate(8);
    raw.data
        .extend(rax_core::codec::serialize(&current).unwrap());
    assert!(
        target
            .restore_private(
                &source.get_state().unwrap(),
                &EmulatorState::default(),
                &raw
            )
            .is_err()
    );
    restore(&source, &mut target);
    for c in [&mut source, &mut target] {
        c.mem
            .write_slice(&[0x77; 128], GuestAddress(0x2000))
            .unwrap();
        c.complete_io_in(&[41]);
        assert!(c.step_insn().unwrap().is_none());
        assert_eq!(c.regs.v[0], [0x5a5a_5a5a; 32]);
        assert_eq!((c.regs.r[0], c.packets), (41, 1));
    }
}

#[test]
fn previous_checkpoint_can_resume_a_final_mmio_word() {
    let words = [0x9102_c000];
    let mut source = m(&words);
    let mut target = m(&words);
    source.regs.r[2] = SERIAL_MMIO_BASE as u32;
    assert!(matches!(
        source.step_insn().unwrap(),
        Some(VcpuExit::MmioRead { size: 1, .. })
    ));
    let mut raw = source.capture_private(false).unwrap();
    raw.data = V4_TAG.to_vec();
    raw.data.extend(
        rax_core::codec::serialize(&V4Image {
            core: Box::new(Image::capture(&source).unwrap()),
            floating_point: false,
            reservation_size: None,
        })
        .unwrap(),
    );
    target
        .restore_private(
            &source.get_state().unwrap(),
            &EmulatorState::default(),
            &raw,
        )
        .unwrap();
    target.complete_io_in(&[43]);
    assert!(target.step_insn().unwrap().is_none());
    assert_eq!((target.regs.r[0], target.packets), (43, 1));
}

#[test]
fn scatter_add_after_mmio_restores_the_addend_and_uses_live_ram_once() {
    // LLVM 22 { memw(r5)=r0; vscatter(r4,m0,v1.w).w+=v2 }.
    let words = [0xa185_4000, 0x2f24_c182, 0x7f00_c000];
    let mut source = m(&words);
    source.regs.r[4] = 0x2000;
    source.regs.r[5] = DEBUG_MMIO_BASE as u32;
    source.regs.c[6] = 3;
    source.regs.v[1].fill(3); // unaligned, rounds down to the same word
    source.regs.v[2].fill(1);
    assert!(matches!(
        source.step_insn().unwrap(),
        Some(VcpuExit::MmioWrite { .. })
    ));
    assert_eq!(read(&source, 0x2000), 0);
    let mut target = m(&words);
    let before = target.capture_private(false).unwrap().data;
    let raw = source.capture_private(false).unwrap();
    let state = source.get_state().unwrap();
    for corruption in 0..4 {
        let mut current: CurrentImage = rax_core::codec::deserialize(&raw.data[8..]).unwrap();
        assert_eq!(current.scatter_adds, 32);
        match corruption {
            0 => current.scatter_adds = 33,
            1 => current.core.writes[31].address += 1,
            2 => current.core.writes[31].data.truncate(1),
            _ => current.core.writes[0].data.truncate(2),
        }
        let mut bad = raw.clone();
        bad.data.truncate(8);
        bad.data
            .extend(rax_core::codec::serialize(&current).unwrap());
        assert!(
            target
                .restore_private(&state, &EmulatorState::default(), &bad)
                .is_err()
        );
        assert_eq!(target.capture_private(false).unwrap().data, before);
    }
    restore(&source, &mut target);
    for c in [&mut source, &mut target] {
        // A writer intervenes while the MMIO output is being delivered.
        c.mem
            .write_slice(&0xffff_fff0u32.to_le_bytes(), GuestAddress(0x2000))
            .unwrap();
        assert!(c.step_insn().unwrap().is_none());
        assert_eq!(read(c, 0x2000), 16);
        assert!(c.step_insn().unwrap().is_none());
        assert_eq!(read(c, 0x2000), 16);
        assert_eq!(c.packets, 2);
    }
}

#[test]
fn previous_word_image_restores_ordinary_stores_without_reinterpreting_data() {
    let words = [0xa185_4000, 0xa184_c000];
    let mut source = m(&words);
    source.regs.r[4] = 0x2000;
    source.regs.r[5] = DEBUG_MMIO_BASE as u32;
    source.regs.r[0] = 23;
    assert!(matches!(
        source.step_insn().unwrap(),
        Some(VcpuExit::MmioWrite { .. })
    ));
    let mut raw = source.capture_private(false).unwrap();
    let current: CurrentImage = rax_core::codec::deserialize(&raw.data[8..]).unwrap();
    raw.data = V5_TAG.to_vec();
    raw.data.extend(
        rax_core::codec::serialize(&V5Image {
            core: current.core,
            admitted: current.admitted,
            floating_point: current.floating_point,
            reservation_size: current.reservation_size,
        })
        .unwrap(),
    );
    let mut target = m(&words);
    target
        .mem
        .write_slice(&17u32.to_le_bytes(), GuestAddress(0x2000))
        .unwrap();
    target
        .restore_private(
            &source.get_state().unwrap(),
            &EmulatorState::default(),
            &raw,
        )
        .unwrap();
    assert!(target.step_insn().unwrap().is_none());
    assert_eq!(read(&target, 0x2000), 23);
}

#[test]
fn hvm_state_requires_the_same_profile_and_a_well_formed_root() {
    use crate::hvm::{Hvm, mmu::AddressSpace};
    let mut source = m(&[0x5480_c10c, 0x7800_c6e8]);
    source.hvm = Some(Hvm::default());
    source.regs.r[0] = 0x2000;
    source.regs.r[1] = 1;
    source.step_insn().unwrap();
    let raw = source.capture_private(false).unwrap();
    let state = source.get_state().unwrap();
    let mut target = m(&[0x5480_c10c, 0x7800_c6e8]);
    target.hvm = Some(Hvm::default());
    let initial = target.capture_private(false).unwrap().data;
    for bad_endian in [false, true] {
        let mut bad = raw.clone();
        let mut image: HvmV5Image = rax_core::codec::deserialize_strict(&bad.data[8..]).unwrap();
        let vm = &mut image.previous.previous.vm;
        if bad_endian {
            vm.endian = Endianness::Big;
        } else {
            vm.map = AddressSpace::Linear(0x1001);
        }
        bad.data = HVM_TAG.to_vec();
        bad.data.extend(rax_core::codec::serialize(&image).unwrap());
        assert!(
            target
                .restore_private(&state, &EmulatorState::default(), &bad)
                .is_err()
        );
        assert_eq!(target.capture_private(false).unwrap().data, initial);
    }
    restore(&source, &mut target);
    assert_eq!(
        target.hvm.as_ref().unwrap().map,
        AddressSpace::Table(0x2000)
    );
    // The target owns the page table. An empty leaf denies execution.
    assert!(matches!(
        target.step_insn(),
        Err(Error::PageFault {
            vaddr: 0x1004,
            error_code: 0x11
        })
    ));
}

#[test]
fn hvm_user_mode_cannot_install_or_invalidate_address_maps() {
    for word in [0x5480_c108, 0x5480_c10c] {
        let mut user = m(&[word]);
        let mut vm = crate::HexagonHvm::default();
        vm.user = true;
        vm.map = crate::hvm::mmu::AddressSpace::Table(0x2000);
        // 4 MiB identity mapping with U and X, no data permission.
        user.mem
            .write_slice(&0x825u32.to_le_bytes(), GuestAddress(0x2000))
            .unwrap();
        user.hvm = Some(vm);
        user.regs.r[0] = 0x3000;
        user.regs.r[1] = 1;
        let before = user.capture_private(false).unwrap().data;
        assert!(matches!(
            user.step_insn().unwrap(),
            Some(VcpuExit::Exception(0x1b))
        ));
        assert!(matches!(user.step_insn(), Ok(Some(VcpuExit::Shutdown))));
        // The only change is the unhandled-event stop. Neither the active
        // map nor any packet output may have changed.
        user.hvm.as_mut().unwrap().events.stopped = false;
        assert_eq!(user.capture_private(false).unwrap().data, before);
    }
}

#[test]
fn hvm_v1_map_migrates_with_disabled_interrupts_and_no_vector() {
    use crate::hvm::{Hvm, mmu::AddressSpace};
    let mut source = m(&[0x5480_c010, 0x5400_c004]); // vmgetie, trap0(#1)
    source.hvm = Some(Hvm::default());
    source.regs.r[0] = 23;
    let mut raw = source.capture_private(false).unwrap();
    let current: HvmV5Image = rax_core::codec::deserialize_strict(&raw.data[8..]).unwrap();
    let image = current.previous.previous;
    let legacy = HvmV1Image {
        endian: Endianness::Little,
        map: AddressSpace::Bootstrap,
        user: false,
        cpu: image.cpu,
    };
    raw.data = HVM_V1_TAG.to_vec();
    raw.data
        .extend(rax_core::codec::serialize(&legacy).unwrap());
    let mut target = m(&[0x5480_c010, 0x5400_c004]);
    target.hvm = Some(Hvm::default());
    target
        .restore_private(
            &source.get_state().unwrap(),
            &EmulatorState::default(),
            &raw,
        )
        .unwrap();
    assert!(matches!(target.step_insn(), Ok(None)));
    assert_eq!(target.regs.r[0], 0);
    assert!(matches!(target.step_insn(), Ok(Some(VcpuExit::Shutdown))));
    assert!(target.hvm.unwrap().events.stopped);
}

#[test]
fn hvm_pre_vector_packet_error_changes_only_the_stop_state() {
    use crate::hvm::Hvm;
    let mut source = m(&[0x7800_46e8, 0x5480_c10c]);
    source.hvm = Some(Hvm::default());
    source.regs.r[0] = 0x2000;
    source.regs.r[1] = 1;
    let before = source.capture_private(false).unwrap().data;
    assert!(matches!(
        source.step_insn(),
        Err(Error::InvalidInstruction { .. })
    ));
    assert!(source.hvm.as_ref().unwrap().events.stopped);
    let mut target = m(&[0x7800_46e8, 0x5480_c10c]);
    target.hvm = Some(Hvm::default());
    restore(&source, &mut target);
    assert!(matches!(target.step_insn(), Ok(Some(VcpuExit::Shutdown))));
    target.hvm.as_mut().unwrap().events.stopped = false;
    assert_eq!(target.capture_private(false).unwrap().data, before);
}

#[test]
fn hvm_v2_retains_the_vector_and_ie_but_starts_with_an_empty_controller() {
    use crate::hvm::Hvm;
    let words = [0x5480_c008, 0x5480_c00c, 0x5480_c010, 0x5400_c004];
    let mut source = m(&words);
    source.hvm = Some(Hvm::default());
    source.regs.r[0] = 0x1800;
    source.step_insn().unwrap();
    source.regs.r[0] = 1;
    source.step_insn().unwrap();
    let mut raw = source.capture_private(false).unwrap();
    let current: HvmV5Image = rax_core::codec::deserialize_strict(&raw.data[8..]).unwrap();
    let image = current.previous.previous;
    // V2 serialized the HVM fields as a nested record in this exact order.
    let old = (
        (
            image.vm.endian,
            image.vm.map,
            image.vm.user,
            image.vm.events,
        ),
        image.cpu,
    );
    raw.data = HVM_V2_TAG.to_vec();
    raw.data.extend(rax_core::codec::serialize(&old).unwrap());
    let mut target = m(&words);
    target.hvm = Some(Hvm::default());
    assert!(target.post_hvm_interrupt(31));
    target
        .restore_private(
            &source.get_state().unwrap(),
            &EmulatorState::default(),
            &raw,
        )
        .unwrap();
    // V2 has neither a clock nor a controller. Check both reset,
    // while all fields of the original event record remain intact.
    let mut expected = source.hvm.unwrap();
    assert_ne!(expected.time, Default::default());
    expected.time = Default::default();
    assert_eq!(target.hvm.as_ref(), Some(&expected));
    assert!(target.step_insn().unwrap().is_none());
    assert_eq!(target.regs.r[0], 1);
    assert!(target.step_insn().unwrap().is_none());
    assert_eq!(target.current_pc(), 0x1814);
}

#[test]
fn interrupt_wait_cannot_coexist_with_a_user_or_stopped_cpu() {
    use crate::hvm::Hvm;
    let mut target = m(&[0x5480_c200]);
    target.hvm = Some(Hvm::default());
    let raw = target.capture_private(false).unwrap();
    let state = target.get_state().unwrap();
    for user in [false, true] {
        let mut bad = raw.clone();
        let mut image: HvmV5Image = rax_core::codec::deserialize_strict(&raw.data[8..]).unwrap();
        let vm = &mut image.previous.previous.vm;
        vm.interrupts.waiting = true;
        vm.events.stopped = !user;
        vm.user = user;
        bad.data = HVM_TAG.to_vec();
        bad.data.extend(rax_core::codec::serialize(&image).unwrap());
        assert!(
            target
                .restore_private(&state, &EmulatorState::default(), &bad)
                .is_err()
        );
        assert_eq!(target.capture_private(false).unwrap().data, raw.data);
    }
}

#[test]
fn suspended_packets_cannot_bypass_supervisor_privilege_at_restore() {
    // Replace R1=R3 with a same-destination privileged read. The UART
    // input could never have been issued by the altered packet.
    // The trailing store keeps the UART access in the middle of
    // the packet, where the checkpoint retains its complete word image.
    let words = [0x7063_4001, 0x9102_4000, 0xa185_c400];
    let mut source = m(&words);
    source.regs.r[5] = 0x2000;
    source.regs.r[2] = SERIAL_MMIO_BASE as u32;
    assert!(matches!(
        source.step_insn().unwrap(),
        Some(VcpuExit::MmioRead { size: 1, .. })
    ));
    let mut raw = source.capture_private(false).unwrap();
    let mut image: CurrentImage = rax_core::codec::deserialize(&raw.data[8..]).unwrap();
    assert_eq!(image.admitted[0], Some(words[0]));
    image.admitted[0] = Some(0x6e92_4001);
    raw.data.truncate(8);
    raw.data.extend(rax_core::codec::serialize(&image).unwrap());
    let mut target = m(&words);
    let before = target.capture_private(false).unwrap().data;
    let error = target
        .restore_private(
            &source.get_state().unwrap(),
            &EmulatorState::default(),
            &raw,
        )
        .unwrap_err();
    assert!(
        error.to_string().contains("retained supervisor transfer"),
        "{error}"
    );
    assert_eq!(target.capture_private(false).unwrap().data, before);
}

#[test]
fn suspended_packets_recheck_predicate_dependencies_before_installation() {
    // LLVM 22 { P0=cmp.eq(R1,R1); R0=memb(R2); if(P0.new) memw(R5)=R4 }.
    let words = [0xf201_4100, 0x9102_4000, 0x4285_c400];
    let mut source = m(&words);
    source.regs.r[2] = SERIAL_MMIO_BASE as u32;
    source.regs.r[4] = 0xcafe_beef;
    source.regs.r[5] = 0x2000;
    assert!(matches!(
        source.step_insn().unwrap(),
        Some(VcpuExit::MmioRead { size: 1, .. })
    ));
    let raw = source.capture_private(false).unwrap();
    let state = source.get_state().unwrap();
    let mut target = m(&words);
    let before = target.capture_private(false).unwrap().data;
    for producer in [0xf201_4101, 0x6324_4004, 0xd202_6760] {
        let mut current: CurrentImage = rax_core::codec::deserialize(&raw.data[8..]).unwrap();
        current.admitted[0] = Some(producer);
        let mut bad = raw.clone();
        bad.data.truncate(8);
        bad.data
            .extend(rax_core::codec::serialize(&current).unwrap());
        let error = target
            .restore_private(&state, &EmulatorState::default(), &bad)
            .unwrap_err();
        assert!(error.to_string().contains("predicate"), "{error}");
        assert_eq!(target.capture_private(false).unwrap().data, before);
    }
    restore(&source, &mut target);
    for cpu in [&mut source, &mut target] {
        cpu.complete_io_in(&[0x5a]);
        assert!(cpu.step_insn().unwrap().is_none());
        assert_eq!(
            (cpu.regs.r[0], cpu.regs.p[0], read(cpu, 0x2000), cpu.packets),
            (0x5a, 0xff, 0xcafe_beef, 1)
        );
    }
}
