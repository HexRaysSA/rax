//! Admission cancellation, retained UART ownership and detached entry controls.
use super::*;
use crate::isa::arm::aarch32::events::EventGroup;
use crate::vm::memory::checkpoint::CheckpointBindings;
use crate::vm::vcpu::RetirementStop;
use vm_memory::{Bytes, GuestAddress, GuestMemoryMmap};

#[test]
fn cancelled_publication_preserves_uart_and_repeated_commit_does_not_rewind_input() {
    let memory = Arc::new(GuestMemoryMmap::from_ranges(&[(GuestAddress(0), 4096)]).unwrap());
    memory
        .write_slice(&0xe1a0_0000u32.to_le_bytes(), GuestAddress(0))
        .unwrap();
    let saved_uart = Arc::new(Mutex::new(S3cUart::new()));
    saved_uart.lock().unwrap().queue_input(&[0x39, 0xa6]);
    let mut source = Armv6Vcpu::new(0, memory.clone());
    source.attach_s3c_uart(saved_uart);
    let public = source.get_state().unwrap();
    let raw = source.capture_context_record().unwrap();
    let live = Arc::new(Mutex::new(S3cUart::new()));
    live.lock().unwrap().queue_input(&[0x77]);
    let mut target = Armv6Vcpu::new(0, memory.clone());
    target.attach_s3c_uart(live.clone());
    target
        .cpu
        .join_event_group(&Arc::new(EventGroup::default()));
    target.cpu.send_event(true);
    let pending_event = target.cpu.event_state();
    target.trace_log_budget = 7;
    target.bridge.inner.borrow_mut().watch_va = Some(0x1234);
    let mut prepared = target.prepare_context_replacement(&public, &raw).unwrap();
    assert!(Arc::ptr_eq(prepared.uart.get().unwrap(), &live));
    assert_eq!(prepared.trace_log_budget, 7);
    assert_eq!(prepared.bridge.inner.borrow().watch_va, Some(0x1234));
    assert!(prepared.step_insn().is_err());
    assert!(prepared.run().is_err());
    assert!(prepared.capture_context_record().is_err());
    let zero = prepared.run_retirement_budget(0).unwrap();
    assert_eq!(zero.retired, 0);
    assert!(matches!(zero.stop, RetirementStop::BudgetExhausted));
    let bindings = CheckpointBindings::new(&memory, vec![])
        .with_s3c_uarts(prepared.checkpoint_owned_s3c_uarts());
    {
        let scope = bindings.enter().unwrap();
        drop(prepared.publication(&scope).unwrap());
        assert_eq!(scope.capture_s3c_uart(&live).unwrap().read(0x24), 0x77);
        assert_eq!(target.cpu.event_state(), pending_event);
        assert!(prepared.step_insn().is_err());
    }
    assert_eq!(live.lock().unwrap().read(0x24), 0x77);
    {
        let scope = bindings.enter().unwrap();
        prepared.publication(&scope).unwrap().commit();
    }
    assert_eq!(live.lock().unwrap().read(0x24), 0x39);
    assert_eq!(target.cpu.event_state(), EventState::default());
    prepared.cpu.send_event(true);
    live.lock().unwrap().queue_input(&[0x5b]);
    {
        let scope = bindings.enter().unwrap();
        prepared.publication(&scope).unwrap().commit();
    }
    assert_eq!(target.cpu.event_state(), pending_event);
    let mut uart = live.lock().unwrap();
    assert_eq!(uart.read(0x24), 0xa6);
    assert_eq!(uart.read(0x24), 0x5b);
    assert_eq!(uart.read(0x10) & 1, 0);
    drop(uart);
    assert!(prepared.step_insn().is_ok());
    assert!(prepared.checkpoint_publication.is_none());
}

#[test]
fn unattached_cpu_requires_publication_and_foreign_uart_binding_rejects() {
    let memory = Arc::new(GuestMemoryMmap::from_ranges(&[(GuestAddress(0), 4096)]).unwrap());
    memory
        .write_slice(&0xe1a0_0000u32.to_le_bytes(), GuestAddress(0))
        .unwrap();
    let source = Armv6Vcpu::new(0, memory.clone());
    let public = source.get_state().unwrap();
    let raw = source.capture_context_record().unwrap();
    let mut prepared = source.prepare_context_replacement(&public, &raw).unwrap();
    assert!(prepared.step_insn().is_err());
    let bindings = CheckpointBindings::new(&memory, vec![]);
    {
        let scope = bindings.enter().unwrap();
        prepared.publication(&scope).unwrap().commit();
    }
    assert!(prepared.step_insn().is_ok());
    let mut source = Armv6Vcpu::new(0, memory.clone());
    source.attach_s3c_uart(Arc::new(Mutex::new(S3cUart::new())));
    let public = source.get_state().unwrap();
    let raw = source.capture_context_record().unwrap();
    let mut prepared = source.prepare_context_replacement(&public, &raw).unwrap();
    let unrelated = Arc::new(Mutex::new(S3cUart::new()));
    let bindings = CheckpointBindings::new(&memory, vec![]).with_s3c_uarts(vec![unrelated]);
    let scope = bindings.enter().unwrap();
    assert!(prepared.publication(&scope).is_err());
    assert!(prepared.step_insn().is_err());
}

#[test]
fn s3c_publication_installs_only_the_reservation_surviving_a_peer_store() {
    let code = S3C_RAM_BASE + 0x100;
    let data = S3C_RAM_BASE + 0x200;
    let program: Vec<u8> = [0xe192_1f9fu32, 0xe182_3f91, 0xe582_1000]
        .into_iter()
        .flat_map(u32::to_le_bytes)
        .collect();
    let memory = || {
        Arc::new(
            GuestMemoryMmap::from_ranges(&[(GuestAddress(u64::from(S3C_RAM_BASE)), 4096)]).unwrap(),
        )
    };
    for peer_store in [false, true] {
        let source_ram = memory();
        source_ram
            .write_slice(&program, GuestAddress(u64::from(code)))
            .unwrap();
        let mut source = Armv6Vcpu::new(0, source_ram.clone());
        source.cpu.regs[15] = code;
        source.cpu.regs[2] = data;
        assert!(source.step_insn().unwrap().is_none());
        assert_eq!(source.current_pc(), u64::from(code + 4));
        assert_eq!(source.instruction_count(), 1);
        if peer_store {
            let mut peer = Armv6Vcpu::new(1, source_ram.clone());
            peer.cpu.regs[15] = code + 8;
            peer.cpu.regs[1] = 0x1234_5678;
            peer.cpu.regs[2] = data;
            assert!(peer.step_insn().unwrap().is_none());
            assert_eq!(peer.instruction_count(), 1);
        }
        let source_binding = CheckpointBindings::new(&source_ram, vec![]);
        let source_scope = source_binding.enter().unwrap();
        let raw = source
            .capture_context_in_scope(Some(&source_scope))
            .unwrap();
        assert_eq!(raw.data.starts_with(PUBLIC_EXCLUSIVE_TAG), !peer_store);
        drop(source_scope);

        let target_ram = memory();
        let target = Armv6Vcpu::new(0, target_ram.clone());
        let public = source.get_state().unwrap();
        let mut prepared = target.prepare_context_replacement(&public, &raw).unwrap();
        assert!(prepared.step_insn().is_err());
        let saved_data = source_ram
            .read_obj::<u32>(GuestAddress(u64::from(data)))
            .unwrap();
        let binding = CheckpointBindings::new(&target_ram, vec![]);
        let scope = binding.enter().unwrap();
        let permit = prepared.publication(&scope).unwrap();
        scope.write(u64::from(code), &program).unwrap();
        scope
            .write(u64::from(data), &saved_data.to_ne_bytes())
            .unwrap();
        permit.commit();
        drop(scope);

        assert!(prepared.step_insn().unwrap().is_none());
        assert_eq!(prepared.current_pc(), u64::from(code + 8));
        assert_eq!(prepared.instruction_count(), 2);
        assert_eq!(prepared.cpu.regs[3], u32::from(peer_store));
        assert_eq!(
            target_ram
                .read_obj::<u32>(GuestAddress(u64::from(data)))
                .unwrap(),
            saved_data
        );
    }
}
