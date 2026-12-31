use super::*;
use crate::riscv::cpu::*;
use rax_contracts::VCpu;
use rax_isa_riscv::{Isa, RiscVConfig};
use rax_memory::FlatTranslation;
use std::sync::Arc;
use vm_memory::{Bytes, GuestAddress, GuestMemoryMmap};

struct Identity;
impl FlatTranslation for Identity {
    fn translate(
        &self,
        address: u64,
        _access: rax_core::error::MemoryAccessKind,
    ) -> std::result::Result<u64, GuestMemoryFault> {
        Ok(address)
    }
}

fn fixture(mode: u8, config: RiscVConfig, code: &[u32]) -> RiscVVcpu {
    let mem = Arc::new(GuestMemoryMmap::from_ranges(&[(GuestAddress(0), 0x4000)]).unwrap());
    for (index, word) in code.iter().enumerate() {
        mem.write_slice(&word.to_le_bytes(), GuestAddress(0x100 + index as u64 * 4))
            .unwrap();
    }
    mem.write_slice(&0x1234_5678u32.to_le_bytes(), GuestAddress(0x800))
        .unwrap();
    let mut cpu = match mode {
        0 => RiscVVcpu::new_with_config(3, mem, config),
        1 => RiscVVcpu::new_embedded(3, mem, config),
        2 => RiscVVcpu::new_user(3, mem, config, Arc::new(Identity)),
        _ => unreachable!(),
    };
    let CpuState::RiscV(mut state) = cpu.get_state().unwrap() else {
        panic!()
    };
    state.regs.pc = 0x100;
    state.regs.x[10] = 0x800;
    cpu.set_state(&CpuState::RiscV(state)).unwrap();
    cpu
}

#[test]
fn rv32_rv64_system_embedded_and_process_reservations_resume_sc() {
    // LR.W t0,(a0); SC.W a1,t0,(a0), independently encoded by LLVM 23.
    let code = [0x1005_22af, 0x1855_25af];
    for config in [RiscVConfig::rv64gc(), RiscVConfig::rv32(Isa::rv64gc())] {
        for mode in 0..3 {
            let mut source = fixture(mode, config, &code);
            assert!(source.step_insn().unwrap().is_none());
            let raw = source.save_context().unwrap();
            let mut restored = fixture(mode, config, &code);
            restored.restore_context(&raw).unwrap();
            for cpu in [&mut source, &mut restored] {
                assert!(cpu.step_insn().unwrap().is_none());
                let CpuState::RiscV(state) = cpu.get_state().unwrap() else {
                    panic!()
                };
                assert_eq!(
                    state.regs.x[11], 0,
                    "SC must retain the successful LR reservation"
                );
                assert_eq!(cpu.instruction_count(), 2);
            }
            assert_eq!(
                source.save_context().unwrap(),
                restored.save_context().unwrap()
            );
        }
    }
}

fn vector_source(stride: u64, count: u64) -> RiscVVcpu {
    // VSSE8.V v1,(a0),a1; ADDI t0,zero,42. LLVM encoding retained with evidence.
    let mut cpu = fixture(0, RiscVConfig::rv64gc(), &[0x0ab5_00a7, 0x02a0_0293]);
    let CpuState::RiscV(mut state) = cpu.get_state().unwrap() else {
        panic!()
    };
    state.regs.x[10] = crate::riscv::platform::UART_BASE;
    state.regs.x[11] = stride;
    state.regs.csrs.iter_mut().find(|x| x.0 == 0x300).unwrap().1 = 1 << 9;
    let vector = state.regs.vector.as_mut().unwrap();
    vector.vl = count;
    vector.vtype = 0;
    vector.v[16..20].copy_from_slice(b"ABCD");
    cpu.set_state(&CpuState::RiscV(state)).unwrap();
    cpu
}

#[test]
fn vector_uart_events_remain_ordered_across_context_without_extra_retirement() {
    let mut source = vector_source(0, 4);
    assert!(
        matches!(source.step_insn().unwrap(), Some(rax_contracts::VcpuExit::MmioWrite { data, .. }) if data == b"A")
    );
    let raw = source.save_context().unwrap();
    let mut restored = vector_source(0, 4);
    restored.restore_context(&raw).unwrap();
    for cpu in [&mut source, &mut restored] {
        for expected in b"BCD" {
            assert!(
                matches!(cpu.step_insn().unwrap(), Some(rax_contracts::VcpuExit::MmioWrite { data, .. }) if data == [*expected])
            );
            assert_eq!(cpu.instruction_count(), 1);
            assert_eq!(cpu.current_pc(), 0x104);
        }
        assert!(cpu.step_insn().unwrap().is_none());
        assert_eq!(cpu.instruction_count(), 2);
        let CpuState::RiscV(state) = cpu.get_state().unwrap() else {
            panic!()
        };
        assert_eq!(state.regs.x[5], 42);
    }
    assert_eq!(
        source.save_context().unwrap(),
        restored.save_context().unwrap()
    );
}

#[test]
fn vector_store_fault_behind_uart_event_resumes_original_fault_and_halt() {
    let mut source = vector_source(0x100, 2);
    assert!(
        matches!(source.step_insn().unwrap(), Some(rax_contracts::VcpuExit::MmioWrite { data, .. }) if data == b"A")
    );
    let raw = source.save_context().unwrap();
    let mut restored = vector_source(0x100, 2);
    restored.restore_context(&raw).unwrap();
    for cpu in [&mut source, &mut restored] {
        let event = cpu.step_insn().unwrap();
        assert!(
            matches!(event, Some(rax_contracts::VcpuExit::Unknown(ref reason)) if reason.contains("cause=7") && reason.contains("tval=0x10000100")),
            "{event:?}"
        );
        assert_eq!(cpu.instruction_count(), 0);
        assert!(matches!(
            cpu.step_insn().unwrap(),
            Some(rax_contracts::VcpuExit::Hlt)
        ));
        let CpuState::RiscV(state) = cpu.get_state().unwrap() else {
            panic!()
        };
        assert_eq!(state.regs.csrs.iter().find(|x| x.0 == 0x342).unwrap().1, 7);
    }
    let halted = restored.save_context().unwrap();
    let mut again = vector_source(0x100, 2);
    again.restore_context(&halted).unwrap();
    assert!(matches!(
        again.step_insn().unwrap(),
        Some(rax_contracts::VcpuExit::Hlt)
    ));
    assert_eq!(again.save_context().unwrap(), halted);
}

#[test]
fn failed_tohost_store_does_not_publish_shutdown() {
    let mut cpu = fixture(0, RiscVConfig::rv64gc(), &[0x0055_3023]); // SD t0,0(a0)
    let CpuState::RiscV(mut state) = cpu.get_state().unwrap() else {
        panic!()
    };
    state.regs.x[5] = 1;
    state.regs.x[10] = 0x8000;
    state.regs.tohost_addr = Some(0x8000);
    cpu.set_state(&CpuState::RiscV(state)).unwrap();
    assert!(
        matches!(cpu.step_insn().unwrap(), Some(rax_contracts::VcpuExit::Unknown(reason)) if reason.contains("cause=7"))
    );
    assert_eq!(cpu.instruction_count(), 0);
}

#[test]
fn process_ecall_event_and_counter_are_retained_and_consumed_once() {
    let mut source = fixture(2, RiscVConfig::rv64gc(), &[0x0000_0073, 0x02a0_0293]);
    assert!(matches!(
        source.step_insn().unwrap(),
        Some(rax_contracts::VcpuExit::SystemCall)
    ));
    let raw = source.save_context().unwrap();
    let mut restored = fixture(2, RiscVConfig::rv64gc(), &[0x0000_0073, 0x02a0_0293]);
    restored.restore_context(&raw).unwrap();
    for cpu in [&mut source, &mut restored] {
        assert_eq!(cpu.take_user_trap(), Some(RvUserTrap::Ecall { pc: 0x100 }));
        assert_eq!(cpu.take_user_trap(), None);
        assert_eq!(cpu.instruction_count(), 1);
        assert!(cpu.step_insn().unwrap().is_none());
        assert_eq!(cpu.instruction_count(), 2);
    }
    assert_eq!(
        source.save_context().unwrap(),
        restored.save_context().unwrap()
    );
}

#[test]
fn profile_and_rv32_counter_high_halves_replace_target_configuration() {
    let config = RiscVConfig::rv32(Isa::rv_i());
    let mut source = fixture(1, config, &[0x0252_82b3]); // MUL t0,t0,t0: disabled M.
    let CpuState::RiscV(mut state) = source.get_state().unwrap() else {
        panic!()
    };
    for csr in [0xc00, 0xc01, 0xc02] {
        state.regs.csrs.iter_mut().find(|x| x.0 == csr).unwrap().1 = 0x1234_ffff_ffff;
    }
    source.set_state(&CpuState::RiscV(state)).unwrap();
    let raw = source.save_context().unwrap();
    let mut restored = fixture(1, RiscVConfig::rv64gc(), &[0x0252_82b3]);
    restored.restore_context(&raw).unwrap();
    assert_eq!(restored.riscv_configuration(), Some(config));
    assert_eq!(restored.instruction_count(), 0x1234_ffff_ffff);
    for cpu in [&mut source, &mut restored] {
        assert!(
            matches!(cpu.step_insn().unwrap(), Some(rax_contracts::VcpuExit::Unknown(reason)) if reason.contains("cause=2"))
        );
    }
    assert_eq!(
        source.save_context().unwrap(),
        restored.save_context().unwrap()
    );
}

#[test]
fn malformed_contexts_and_binding_changes_preserve_live_context() {
    let mut source = fixture(1, RiscVConfig::rv64gc(), &[0x1005_22af]);
    source.step_insn().unwrap();
    let raw = source.save_context().unwrap();
    let mut target = fixture(1, RiscVConfig::rv64gc(), &[0x02a0_0293]);
    let before = target.save_context().unwrap();
    for end in 0..raw.len() {
        assert!(target.restore_context(&raw[..end]).is_err(), "prefix {end}");
    }
    for offset in [0, 8, 9] {
        let mut bad = raw.clone();
        bad[offset] ^= 0x80;
        assert!(target.restore_context(&bad).is_err());
    }
    let mut trailing = raw.clone();
    trailing.push(0);
    assert!(target.restore_context(&trailing).is_err());
    assert_eq!(target.save_context().unwrap(), before);
    for mode in [0, 2] {
        let mut other = fixture(mode, RiscVConfig::rv64gc(), &[]);
        let before = other.save_context().unwrap();
        assert!(other.restore_context(&raw).is_err());
        assert_eq!(other.save_context().unwrap(), before);
    }
}

/// LR.W at 0x800 made the reservation. The encoded context holds its address in the
/// hart and in the physical record, each behind the tag of an `Option`.
#[test]
fn misaligned_reservations_are_rejected() {
    let address = |value: u64| [&[1][..], &value.to_le_bytes()].concat();
    let (aligned, misaligned) = (address(0x800), address(0x802));

    for mode in 0..3 {
        let mut source = fixture(mode, RiscVConfig::rv64gc(), &[0x1005_22af]);
        source.step_insn().unwrap();
        let mut raw = source.save_context().unwrap();
        let mut target = fixture(mode, RiscVConfig::rv64gc(), &[]);
        target.restore_context(&raw).unwrap();

        let mut replaced = 0;
        for start in 0..raw.len() - aligned.len() {
            let field = &mut raw[start..start + aligned.len()];
            if field == aligned {
                field.copy_from_slice(&misaligned);
                replaced += 1;
            }
        }
        assert_eq!(replaced, 2, "mode {mode}");
        assert!(target.restore_context(&raw).is_err(), "mode {mode}");
    }
}

#[test]
fn hardware_seip_and_software_injection_survive_adapter_restore_independently() {
    const SEIP: u64 = 1 << 9;
    const MIP: u16 = 0x344;
    const MIP_READ: u32 = 0x3440_22f3; // csrr t0,mip
    const NOP: u32 = 0x0000_0013;
    for cfg in [RiscVConfig::rv64gc(), RiscVConfig::rv32(Isa::rv64gc())] {
        for software in [0, SEIP] {
            for external in [false, true] {
                let mut source = fixture(0, cfg, &[MIP_READ, NOP]);
                source.cpu.set_interrupt_pending(SEIP, external);
                source.cpu.csr_write(MIP, software).unwrap();
                let public = source.get_state().unwrap();
                // A debugger update must not latch the visible external line.
                source.update_state(&public).unwrap();
                let saved = source.save_context().unwrap();

                let mut restored = fixture(0, cfg, &[MIP_READ, NOP]);
                restored.cpu.set_interrupt_pending(SEIP, !external);
                restored.cpu.csr_write(MIP, software ^ SEIP).unwrap();
                restored.validate_context_record(&public, &saved).unwrap();
                restored.restore_context(&saved).unwrap();
                assert_eq!(restored.save_context().unwrap(), saved);
                assert!(restored.step_insn().unwrap().is_none());
                assert_eq!(restored.cpu.x(5), software | (u64::from(external) * SEIP));
                restored.cpu.csr_write(MIP, 0).unwrap();
                assert_eq!(restored.cpu.csr_read(MIP), Ok(u64::from(external) * SEIP));

                // Re-restoring must replace the line even after the live
                // target and both source latches have been modified.
                restored.restore_context(&saved).unwrap();
                restored.cpu.set_interrupt_pending(SEIP, false);
                assert_eq!(restored.cpu.csr_read(MIP), Ok(software));
            }
        }
    }
}

#[test]
fn legacy_seip_has_only_the_preexisting_csr_bit() {
    const SEIP: u64 = 1 << 9;
    const MIP: u16 = 0x344;
    let cfg = RiscVConfig::rv64gc();
    let mut source = fixture(0, cfg, &[]);
    source.cpu.csr_write(MIP, SEIP).unwrap();
    let state = source.get_state().unwrap();
    let current = source.save_context().unwrap();
    // All historical adapters exposed the same mip software position and
    // had no VMM producer for a separate external supervisor line.
    for prefix in [&b"RAXRV003\0"[..], b"RAXRV002", b"RAXRV001"] {
        // Legacy v1 omits the leading bincode None reservation byte.
        let payload = if prefix == b"RAXRV001" {
            &current[Header::MAX_LEN + 1..]
        } else {
            &current[Header::MAX_LEN..]
        };
        let raw = [prefix, payload].concat();
        let mut target = fixture(0, cfg, &[]);
        target.cpu.set_interrupt_pending(SEIP, true);
        target.validate_context_record(&state, &raw).unwrap();
        target.restore_context(&raw).unwrap();
        assert_eq!(target.cpu.csr_read(MIP), Ok(SEIP));
        target.cpu.csr_write(MIP, 0).unwrap();
        assert_eq!(target.cpu.csr_read(MIP), Ok(0));
    }
}

#[test]
fn poisoned_adapter_locks_reject_before_any_context_field_changes() {
    for which in 0..3 {
        let mut source = fixture(2, RiscVConfig::rv64gc(), &[0x0000_0073]);
        source.step_insn().unwrap();
        let raw = source.save_context().unwrap();
        let mut target = fixture(2, RiscVConfig::rv64gc(), &[]);
        let before = target.save_context().unwrap();
        match which {
            0 => {
                let lock = target.pending.clone();
                let _ = std::thread::spawn(move || {
                    let _guard = lock.lock().unwrap();
                    panic!("owned poison fixture");
                })
                .join();
            }
            1 => {
                let lock = target.tohost_addr.clone();
                let _ = std::thread::spawn(move || {
                    let _guard = lock.lock().unwrap();
                    panic!("owned poison fixture");
                })
                .join();
            }
            2 => {
                let lock = target.user.as_ref().unwrap().last_fault.clone();
                let _ = std::thread::spawn(move || {
                    let _guard = lock.lock().unwrap();
                    panic!("owned poison fixture");
                })
                .join();
            }
            _ => unreachable!(),
        }
        assert!(target.restore_context(&raw).is_err());
        target.pending.clear_poison();
        target.tohost_addr.clear_poison();
        target.user.as_ref().unwrap().last_fault.clear_poison();
        assert_eq!(target.save_context().unwrap(), before);
    }
}

#[test]
fn expired_physical_reservations_are_not_resurrected_by_context_restore() {
    for peer_store in [false, true] {
        let mut source = fixture(1, RiscVConfig::rv64gc(), &[0x1005_22af, 0x1855_25af]);
        source.step_insn().unwrap();
        if peer_store {
            // Same-value tracked host/DMA store after LR.
            rax_memory::reservations::write(
                &source.physical_memory,
                0x800,
                &0x1234_5678u32.to_le_bytes(),
            )
            .unwrap();
        }
        let raw = source.save_context().unwrap();
        assert!(raw.starts_with(TAG));
        let mut target = fixture(1, RiscVConfig::rv64gc(), &[0x1005_22af, 0x1855_25af]);
        target.restore_context(&raw).unwrap();
        for cpu in [&mut source, &mut target] {
            assert!(cpu.step_insn().unwrap().is_none());
            assert_eq!(cpu.cpu.x(11) != 0, peer_store);
        }
    }
}

#[test]
fn address_only_legacy_contexts_reject_active_reservations_and_accept_empty_ones() {
    for active in [false, true] {
        let mut source = fixture(1, RiscVConfig::rv64gc(), &[0x1005_22af]);
        if active {
            source.step_insn().unwrap();
        }
        let new = source.save_context().unwrap();
        let context = Context::decode(&new, &source).unwrap();
        let mut legacy = LEGACY_TAG.to_vec();
        legacy.extend(rax_core::codec::serialize(&context).unwrap());
        let mut target = fixture(1, RiscVConfig::rv64gc(), &[0x1005_22af]);
        let before = target.save_context().unwrap();
        let result = target.restore_context(&legacy);
        assert_eq!(result.is_err(), active);
        if active {
            assert!(
                result
                    .unwrap_err()
                    .to_string()
                    .contains("legacy active LR reservation")
            );
            assert_eq!(target.save_context().unwrap(), before);
        }
    }
}

#[test]
fn detached_context_reservation_publishes_only_after_matching_ram() {
    let mut source = fixture(1, RiscVConfig::rv64gc(), &[0x1005_22af, 0x1855_25af]);
    source.step_insn().unwrap();
    let raw = source.save_context().unwrap();
    let target = fixture(1, RiscVConfig::rv64gc(), &[0x1005_22af, 0x1855_25af]);
    let mut candidate = target.prepare_context(&raw).unwrap();
    assert!(candidate.step_insn().is_err());
    assert!(candidate.save_context().is_err());
    assert_eq!(candidate.exclusive.get(), None);
    let foreign = fixture(1, RiscVConfig::rv64gc(), &[]);
    let bindings = CheckpointBindings::new(&foreign.physical_memory, Vec::new());
    let scope = bindings.enter().unwrap();
    assert!(candidate.publication(&scope).is_err());
    drop(scope);
    let bindings = CheckpointBindings::new(&target.physical_memory, Vec::new());
    let scope = bindings.enter().unwrap();
    let permit = candidate.publication(&scope).unwrap();
    scope.write(0x800, &0x1234_5678u32.to_le_bytes()).unwrap();
    assert_eq!(candidate.exclusive.get(), None);
    permit.commit();
    drop(scope);
    assert!(candidate.step_insn().unwrap().is_none());
    assert_eq!(candidate.cpu.x(11), 0);
}

#[test]
fn mapping_targets_preserve_retained_backing_and_reset_discards_reservations() {
    let mut source = fixture(1, RiscVConfig::rv64gc(), &[0x1005_22af, 0x1855_25af]);
    source.step_insn().unwrap();
    let raw = source
        .capture_backend_context_for_mapping(&source.physical_memory)
        .unwrap()
        .unwrap();
    let context = Context::decode(&raw.data, &source).unwrap();
    assert!(context.reservation.is_some());
    let changed = fixture(1, RiscVConfig::rv64gc(), &[]);
    let raw = source
        .capture_backend_context_for_mapping(&changed.physical_memory)
        .unwrap()
        .unwrap();
    let context = Context::decode(&raw.data, &source).unwrap();
    assert!(context.reservation.is_none());
    assert!(context.cpu.reservation_address().is_none());
    let state = source.get_state().unwrap();
    source.update_state(&state).unwrap();
    assert!(source.step_insn().unwrap().is_none());
    assert_eq!(
        source.cpu.x(11),
        0,
        "register updates preserve private state"
    );
    source.cpu.set_pc(0x100);
    source.step_insn().unwrap();
    let state = source.get_state().unwrap();
    source.set_state(&state).unwrap();
    assert!(source.step_insn().unwrap().is_none());
    assert_ne!(
        source.cpu.x(11),
        0,
        "public-state reset discards private rights"
    );
}

#[test]
fn setting_only_pc_preserves_the_complete_private_context() {
    let mut source = fixture(1, RiscVConfig::rv64gc(), &[0x1005_22af, 0x1855_25af]);
    source.step_insn().unwrap();
    let before = source.save_context().unwrap();
    source.set_current_pc(source.current_pc()).unwrap();
    assert_eq!(source.save_context().unwrap(), before);
    assert!(source.step_insn().unwrap().is_none());
    assert_eq!(source.cpu.x(11), 0);
}

#[test]
fn previous_reservation_contexts_migrate_to_explicit_legacy_platform_profile() {
    let source = fixture(1, RiscVConfig::rv64gc(), &[0x00000013]);
    let current = source.save_context().unwrap();
    let mut previous = PREVIOUS_TAG.to_vec();
    previous.extend_from_slice(&current[Header::MAX_LEN..]);
    let mut target = fixture(1, RiscVConfig::rv64gc(), &[0x00000013]);
    target.restore_context(&previous).unwrap();
    assert_eq!(target.save_context().unwrap(), current);
    for flag in [2, 0xff] {
        let mut invalid = current.clone();
        invalid[8] = flag;
        assert!(target.restore_context(&invalid).is_err());
        assert_eq!(target.save_context().unwrap(), current);
    }
}
