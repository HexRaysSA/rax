//! Checkpoint admission must precede changes to any live base checkpoint field.
use super::*;
use crate::config::{CliConfig, MemorySize};
use crate::snapshot::SnapshotBundle;
use std::sync::atomic::{AtomicU64, Ordering};
static NEXT: AtomicU64 = AtomicU64::new(0);
struct Fixture {
    kernel: std::path::PathBuf,
    vm: Vmm,
}
impl Fixture {
    fn new() -> Self {
        Self::with_memory(4096)
    }

    fn with_memory(size: u64) -> Self {
        Self::with_topology(size, 1)
    }

    fn with_topology(size: u64, cpus: u8) -> Self {
        let kernel = std::env::temp_dir().join(format!(
            "rax-admission-lock-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        std::fs::write(&kernel, [0; 64]).unwrap();
        let mut config = VmConfig::from_sources(
            CliConfig {
                arch: Some(ArchKind::X86_64),
                backend: Some(BackendKind::Emulator),
                vcpus: Some(cpus),
                kernel: Some(kernel.clone()),
                ..Default::default()
            },
            None,
        )
        .unwrap();
        config.memory = MemorySize(size);
        Self {
            kernel,
            vm: Vmm::new_resume(config).unwrap(),
        }
    }
}
impl Drop for Fixture {
    fn drop(&mut self) {
        let checkpoint = self.kernel.with_extension("rxc");
        if checkpoint.exists() {
            std::fs::remove_file(checkpoint).unwrap();
        }
        std::fs::remove_file(&self.kernel).unwrap();
    }
}

#[test]
fn checkpoint_samples_all_lapic_countdowns_at_the_saved_vm_clock() {
    const TIMER_ORIGIN_NANOS: u64 = 10_000;
    for cpus in [1, 2, 4] {
        let fixture = Fixture::with_topology(128 << 20, cpus);
        let vm = &fixture.vm;
        let mut initial = vm.timing_context.checkpoint_state();
        initial.elapsed_nanos = TIMER_ORIGIN_NANOS;
        vm.timing_context
            .prepare_stopped_checkpoint_state(&initial)
            .unwrap()
            .commit();
        for timer in &vm.local_apics {
            let mut apic = timer.lock().unwrap();
            apic.write_register(0xf0, 0x1ff); // Enable the local APIC.
            apic.write_register(0x3e0, 0xb); // Divide by one.
            apic.write_register(0x320, 0x41); // Unmasked one-shot vector.
            apic.write_register(0x380, u32::MAX);
        }
        let now = rax_core::time::Instant::now();
        let start = now
            .checked_sub(std::time::Duration::from_millis(100))
            .unwrap_or(now);
        assert!(vm.timing_context.resume_wall_at(start));

        let expected_age = |elapsed: u64| {
            let expected_age = u128::from(elapsed.wrapping_sub(TIMER_ORIGIN_NANOS));
            assert!(expected_age >= now.duration_since(start).as_nanos());
            Some(expected_age)
        };
        let assert_ages = |bundle: &SnapshotBundle| {
            let age = expected_age(bundle.clock().unwrap().elapsed_nanos);
            let timers = &bundle.execution().unwrap().local_apics;
            assert_eq!(timers.len(), usize::from(cpus));
            for (id, timer) in timers.iter().enumerate() {
                assert_eq!(timer.timer_age_nanos, age, "CPU {id} of {cpus}");
            }
        };
        let saved = vm.take_snapshot_bundle(0).unwrap();
        assert_ages(&saved);
        let path = fixture.kernel.with_extension("rxc");
        saved.save(&path).unwrap();
        drop(saved);
        let detached = SnapshotBundle::load(&path).unwrap();
        drop(fixture);
        assert_ages(&detached);
        let config = VmConfig::from_checkpoint_bundle(&detached, CliConfig::default()).unwrap();
        let resumed = Vmm::new_resume_bundle(config, &detached).unwrap();
        let resumed_at = rax_core::time::Instant::now();
        let age = expected_age(resumed.timing_context.elapsed_nanos_at(Some(resumed_at)));
        assert_eq!(resumed.local_apics.len(), usize::from(cpus));
        for (id, timer) in resumed.local_apics.iter().enumerate() {
            let sampled = timer.lock().unwrap().checkpoint_at(resumed_at);
            assert_eq!(sampled.timer_age_nanos, age, "restored CPU {id} of {cpus}");
        }
    }
}

#[test]
fn console_checkpoint_preserves_input_before_the_hotkey_only() {
    let mut fixture = Fixture::new();
    let vm = &mut fixture.vm;
    vm.snapshot_out = fixture.kernel.with_extension("rxc");
    // Enable the FIFO and received-data interrupts on IRQ4.
    {
        let mut serial = vm.serial.lock().unwrap();
        IoDevice::write(&mut *serial, 0x3fa, 1); // FCR: enable FIFO
        IoDevice::write(&mut *serial, 0x3fc, 8); // MCR: OUT2
        IoDevice::write(&mut *serial, 0x3f9, 1); // IER: received data
    }
    vm.io_bus.get_mut().unwrap().write(0x21, &[0xef]).unwrap();
    let mut console = Console::from_bytes(b"A\x01\x01\x01sB");
    assert!(!vm.service_console(&mut console));

    let saved = crate::snapshot::SnapshotBundle::load(&vm.snapshot_out).unwrap();
    let mut saved_pic = saved.base().devices.pic.clone();
    assert_eq!(saved_pic.get_pending_vector(), Some(0x24));
    let mut live = vm.serial.lock().unwrap();
    assert_eq!(IoDevice::read(&mut *live, 0x3f8), b'A');
    assert_eq!(IoDevice::read(&mut *live, 0x3f8), 1);
    assert_eq!(IoDevice::read(&mut *live, 0x3f8), b'B');
    drop(live);

    // Read the restored UART through its real I/O bridge. Only the bytes
    // before the hotkey are available to a resumed guest.
    vm.restore_snapshot_bundle(&saved).unwrap();
    let mut read_port = |port| {
        port_io::read(
            vm.io_bus.get_mut().unwrap(),
            &vm.serial,
            vm.backend_kind,
            None,
            port,
            1,
            1,
        )
        .unwrap()[0]
    };
    assert_eq!(read_port(0x3f8), b'A');
    assert_eq!(read_port(0x3f8), 1);
    assert_eq!(read_port(0x3fd) & 1, 0);
}

#[test]
fn checkpoint_preserves_pic_input_high_after_acknowledgement() {
    let mut source = Fixture::new();
    let vm = &mut source.vm;
    vm.io_bus.get_mut().unwrap().write(0x21, &[0xf7]).unwrap();
    vm.pic.lock().unwrap().set_irq(3, true);
    assert_pic_checkpoint_does_not_create_edge(&mut source, 3, 3);
}

fn raise_com1(vm: &Vmm, byte: u8) {
    let mut serial = vm.serial.lock().unwrap();
    IoDevice::write(&mut *serial, 0x3fa, 1); // Enable FIFO.
    IoDevice::write(&mut *serial, 0x3fc, 8); // Gate the interrupt through OUT2.
    IoDevice::write(&mut *serial, 0x3f9, 1); // Enable the RX interrupt.
    serial.queue_input(&[byte]);
    drop(serial);
    vm.refresh_pc_irq_sources().unwrap();
}

#[test]
fn software_uart_irq4_checkpoint_rejects_inconsistent_routes() {
    let fixture = Fixture::new();
    let vm = &fixture.vm;
    let idle = vm.take_snapshot_bundle(0).unwrap();
    let mut idle_with_pic = vm.take_snapshot_bundle(0).unwrap();
    raise_com1(vm, b'A');
    let active = vm.take_snapshot_bundle(0).unwrap();

    let idle_pc = idle.execution().unwrap().pc.clone();
    let active_pc = active.execution().unwrap().pc.clone();
    for (mut bundle, pc) in [(idle, active_pc), (active, idle_pc)] {
        let mut execution = bundle.take_execution().unwrap();
        execution.pc = pc;
        let error = bundle.with_execution(execution).unwrap_err();
        assert!(error.to_string().contains("I/O APIC COM1"), "{error}");
    }

    let mut execution = idle_with_pic.take_execution().unwrap();
    let pc = execution.pc.take().unwrap();
    execution.pc = Some(pc.with_software_pic_inputs([1 << 4, 0]));
    let error = idle_with_pic.with_execution(execution).unwrap_err();
    assert!(error.to_string().contains("PIC COM1"), "{error}");
}

#[test]
fn software_uart_irq4_checkpoint_rebinds_a_held_legacy_pic_input() {
    use crate::vcpu::CheckpointIoReply;

    let mut source = Fixture::new();
    let path = source.kernel.with_extension("rxc");
    let vm = &mut source.vm;
    vm.io_bus.get_mut().unwrap().write(0x21, &[0xef]).unwrap();
    raise_com1(vm, b'A');
    assert_eq!(vm.pic.lock().unwrap().get_pending_vector(), Some(0x24));
    vm.io_bus.get_mut().unwrap().write(0x20, &[0x20]).unwrap();

    let mut saved = vm.take_snapshot_bundle(0).unwrap();
    let mut execution = saved.take_execution().unwrap();
    let pc = execution.pc.take().unwrap();
    let [master, slave] = vm.pic.lock().unwrap().irq_input_levels();
    assert_ne!(master & (1 << 4), 0);
    // Older PIC initialization could clear the input cache after acknowledgement.
    execution.pc = Some(pc.with_software_pic_inputs([master & !(1 << 4), slave]));
    saved
        .with_execution(execution)
        .unwrap()
        .save(&path)
        .unwrap();
    let saved = SnapshotBundle::load(&path).unwrap();
    drop(source);

    let mut target = Fixture::new();
    let vm = &mut target.vm;
    vm.restore_snapshot_bundle(&saved).unwrap();
    vm.refresh_pc_irq_sources().unwrap();
    assert_eq!(vm.pic.lock().unwrap().get_pending_vector(), None);
    assert!(matches!(
        vm.checkpoint_io_service(0, VcpuExit::IoIn { port: 0x3f8, size: 1 }).unwrap(),
        CheckpointIoReply::Input(bytes) if bytes == [b'A']
    ));
    assert_eq!(vm.pic.lock().unwrap().irq_input_levels()[0] & (1 << 4), 0);
    raise_com1(vm, b'B');
    assert_eq!(vm.pic.lock().unwrap().get_pending_vector(), Some(0x24));
}

fn queue_i8042_irq(vm: &Vmm, irq: u8, byte: u8) {
    use crate::vcpu::CheckpointIoReply;
    use rax_devices::input::i8042::{AUX_IRQ, DATA_PORT, STATUS_PORT};

    let mut sequence = vec![(STATUS_PORT, 0x60), (DATA_PORT, 1)];
    if irq == AUX_IRQ {
        sequence = vec![(STATUS_PORT, 0x60), (DATA_PORT, 2), (STATUS_PORT, 0xd3)];
    }
    sequence.push((DATA_PORT, byte));
    for (port, value) in sequence {
        assert!(matches!(
            vm.checkpoint_io_service(
                0,
                VcpuExit::IoOut {
                    port,
                    data: vec![value]
                }
            )
            .unwrap(),
            CheckpointIoReply::Output
        ));
    }
}

#[test]
fn software_i8042_checkpoint_rejects_inconsistent_routes() {
    use rax_devices::input::i8042::{AUX_IRQ, KEYBOARD_IRQ};

    for irq in [KEYBOARD_IRQ, AUX_IRQ] {
        let fixture = Fixture::new();
        let vm = &fixture.vm;
        let ioapic = &vm.pc_devices.as_ref().unwrap().ioapic;
        ioapic.lock().unwrap().set_irq(irq, true);
        let error = vm.take_snapshot_bundle(0).unwrap_err();
        assert!(
            error.to_string().contains("I/O APIC i8042"),
            "IRQ{irq}: {error}"
        );
        ioapic.lock().unwrap().set_irq(irq, false);

        vm.pic.lock().unwrap().restore_irq_input_level(irq, true);
        let error = vm.take_snapshot_bundle(0).unwrap_err();
        assert!(error.to_string().contains("PIC i8042"), "IRQ{irq}: {error}");
        vm.pic.lock().unwrap().restore_irq_input_level(irq, false);

        queue_i8042_irq(vm, irq, 0x69);
        vm.take_snapshot_bundle(0).unwrap();
        ioapic.lock().unwrap().set_irq(irq, false);
        let error = vm.take_snapshot_bundle(0).unwrap_err();
        assert!(
            error.to_string().contains("I/O APIC i8042"),
            "IRQ{irq}: {error}"
        );
    }
}

#[test]
fn software_i8042_checkpoint_rebinds_held_inputs_without_replaying_edges() {
    use crate::vcpu::CheckpointIoReply;
    use rax_devices::input::i8042::{AUX_IRQ, DATA_PORT, KEYBOARD_IRQ};

    for (irq, output) in [(KEYBOARD_IRQ, 0xfa), (AUX_IRQ, 0x69)] {
        let mut source = Fixture::new();
        let path = source.kernel.with_extension("rxc");
        let vm = &mut source.vm;
        vm.io_bus.get_mut().unwrap().write(0x21, &[0xf9]).unwrap();
        vm.io_bus.get_mut().unwrap().write(0xa1, &[0xef]).unwrap();
        let vector = 0x20 + irq;
        queue_i8042_irq(vm, irq, 0x69);
        assert_eq!(vm.pic.lock().unwrap().get_pending_vector(), Some(vector));
        if irq == AUX_IRQ {
            vm.io_bus.get_mut().unwrap().write(0xa0, &[0x20]).unwrap();
        }
        vm.io_bus.get_mut().unwrap().write(0x20, &[0x20]).unwrap();

        let mut saved = vm.take_snapshot_bundle(0).unwrap();
        let mut execution = saved.take_execution().unwrap();
        let pc = execution.pc.take().unwrap();
        let mut inputs = vm.pic.lock().unwrap().irq_input_levels();
        let bank = usize::from(irq / 8);
        let mask = 1 << (irq % 8);
        assert_ne!(inputs[bank] & mask, 0);
        inputs[bank] &= !mask;
        execution.pc = Some(pc.with_software_pic_inputs(inputs));
        saved
            .with_execution(execution)
            .unwrap()
            .save(&path)
            .unwrap();
        let saved = SnapshotBundle::load(&path).unwrap();
        drop(source);

        let mut target = Fixture::new();
        let vm = &mut target.vm;
        vm.restore_snapshot_bundle(&saved).unwrap();
        {
            let mut pic = vm.pic.lock().unwrap();
            let mut expected_inputs = inputs;
            expected_inputs[bank] |= mask;
            assert_eq!(pic.irq_input_levels(), expected_inputs);
            pic.set_irq(irq, true);
            assert_eq!(pic.get_pending_vector(), None);
        }
        assert!(matches!(
            vm.checkpoint_io_service(0, VcpuExit::IoIn { port: DATA_PORT, size: 1 }).unwrap(),
            CheckpointIoReply::Input(bytes) if bytes == [output]
        ));
        assert_eq!(vm.pic.lock().unwrap().irq_input_levels()[bank] & mask, 0);
        queue_i8042_irq(vm, irq, 0x74);
        assert_eq!(vm.pic.lock().unwrap().get_pending_vector(), Some(vector));
    }
}

#[test]
fn software_i8042_checkpoint_recovers_the_legacy_output_without_an_edge() {
    use rax_devices::bus::MmioDevice;
    use rax_devices::input::i8042::AUX_IRQ;
    use rax_devices::interrupt::ioapic::IOAPIC_BASE;

    for level_triggered in [false, true] {
        let mut source = Fixture::new();
        let path = source.kernel.with_extension("rxc");
        let vm = &mut source.vm;
        queue_i8042_irq(vm, AUX_IRQ, 0x69);
        let mut saved = vm.take_snapshot_bundle(0).unwrap();
        let pc = vm.pc_devices.as_ref().unwrap();
        {
            let mut ioapic = pc.ioapic.lock().unwrap();
            // Simulate a file written before the latch drove an IRQ wire.
            ioapic.set_irq(AUX_IRQ, false);
            ioapic.write(IOAPIC_BASE, &[0x10 + 2 * AUX_IRQ]);
            let route = 0x41u32 | (u32::from(level_triggered) << 15);
            ioapic.write(IOAPIC_BASE + 0x10, &route.to_le_bytes());
        }
        let legacy = pc.checkpoint_with(|image, _| Ok(image)).unwrap();
        assert_eq!(&legacy.encoded().unwrap()[..8], b"RAXPCD03");
        let mut execution = saved.take_execution().unwrap();
        execution.pc = Some(legacy);
        saved
            .with_execution(execution)
            .unwrap()
            .save(&path)
            .unwrap();
        let saved = SnapshotBundle::load(&path).unwrap();
        drop(source);

        let mut target = Fixture::new();
        let vm = &mut target.vm;
        vm.restore_snapshot_bundle(&saved).unwrap();
        let rebound = vm.take_snapshot_bundle(0).unwrap();
        assert!(rebound.execution().unwrap().pc.is_some());
        let ioapic = vm.pc_devices.as_ref().unwrap().ioapic.lock().unwrap();
        assert!(
            ioapic
                .checkpoint_state()
                .unwrap()
                .prepare()
                .unwrap()
                .line_asserted(AUX_IRQ)
        );
        let pending = ioapic.pending();
        assert_eq!(pending.len(), usize::from(level_triggered));
        if let Some(delivery) = pending.first() {
            assert_eq!(delivery.gsi, AUX_IRQ);
            assert_eq!(delivery.vector, 0x41);
            assert!(delivery.level_triggered);
        }
    }
}

#[test]
fn checkpoint_capture_rejects_a_stale_pic_rtc_input() {
    let fixture = Fixture::new();
    let vm = &fixture.vm;
    vm.pic
        .lock()
        .unwrap()
        .set_irq(rax_devices::timer::rtc::RTC_IRQ, true);
    assert!(
        matches!(vm.take_snapshot_bundle(0), Err(Error::InvalidConfig(message)) if message.contains("PIC RTC line differs from Register C"))
    );
    vm.pic
        .lock()
        .unwrap()
        .set_irq(rax_devices::timer::rtc::RTC_IRQ, false);
    assert!(vm.take_snapshot_bundle(0).is_ok());
}

#[test]
fn held_irq8_survives_pic_initialization_and_detached_restore() {
    use crate::vcpu::CheckpointIoReply;

    let mut source = Fixture::new();
    let path = source.kernel.with_extension("rxc");
    let vm = &mut source.vm;
    for (port, data) in [
        (0x21, &[0xfb][..]),
        (0xa1, &[0xfe][..]),
        (0x70, &[0x0b, 0xc2][..]),
    ] {
        vm.io_bus.get_mut().unwrap().write(port, data).unwrap();
    }
    let raise_rtc = |vm: &Vmm| {
        let rtc = &vm.pc_devices.as_ref().unwrap().rtc;
        assert!(rtc.lock().unwrap().tick(976_563));
        vm.sync_pc_rtc_irq(None).unwrap();
    };
    raise_rtc(vm);
    assert_eq!(vm.pic.lock().unwrap().get_pending_vector(), Some(0x28));
    for (port, value) in [
        (0x20, 0x20),
        (0xa0, 0x11),
        (0xa1, 0x28),
        (0xa1, 2),
        (0xa1, 1),
    ] {
        vm.io_bus.get_mut().unwrap().write(port, &[value]).unwrap();
    }
    assert_eq!(vm.pic.lock().unwrap().irq_input_levels()[1] & 1, 1);
    assert_eq!(vm.pic.lock().unwrap().get_pending_vector(), None);
    vm.take_snapshot_bundle(0).unwrap().save(&path).unwrap();

    let bundle = SnapshotBundle::load(&path).unwrap();
    drop(source);
    let mut target = Fixture::new();
    let vm = &mut target.vm;
    vm.restore_snapshot_bundle(&bundle).unwrap();
    assert_eq!(vm.pic.lock().unwrap().irq_input_levels()[1] & 1, 1);
    assert_eq!(vm.pic.lock().unwrap().get_pending_vector(), None);
    vm.io_bus.get_mut().unwrap().write(0x70, &[0x0c]).unwrap();
    assert!(matches!(
        vm.checkpoint_io_service(0, VcpuExit::IoIn { port: 0x71, size: 1 }).unwrap(),
        CheckpointIoReply::Input(bytes) if bytes == [0xc0]
    ));
    raise_rtc(vm);
    assert_eq!(vm.pic.lock().unwrap().get_pending_vector(), Some(0x28));
}

#[test]
fn checkpoint_preserves_pic_cascade_high_after_acknowledgement() {
    use crate::vcpu::CheckpointIoReply;
    let mut source = Fixture::new();
    let vm = &mut source.vm;
    let io = vm.io_bus.get_mut().unwrap();
    io.write(0x21, &[0xfb]).unwrap();
    io.write(0xa1, &[0xee]).unwrap();
    // Enable auxiliary IRQs and put a byte on the i8042 output latch.
    for (port, value) in [(0x64, 0x60), (0x60, 0x22), (0x64, 0xd3), (0x60, 0x5a)] {
        let reply = vm
            .checkpoint_io_service(
                0,
                VcpuExit::IoOut {
                    port,
                    data: vec![value],
                },
            )
            .unwrap();
        assert!(matches!(reply, CheckpointIoReply::Output));
    }
    assert_pic_checkpoint_does_not_create_edge(&mut source, 12, 8);
}

fn assert_pic_checkpoint_does_not_create_edge(source: &mut Fixture, irq: u8, next_irq: u8) {
    let vm = &mut source.vm;
    assert_eq!(
        vm.pic.lock().unwrap().get_pending_vector(),
        Some(0x20 + irq)
    );
    let path = source.kernel.with_extension("rxc");
    vm.take_snapshot_bundle(0).unwrap().save(&path).unwrap();
    let saved = SnapshotBundle::load(&path).unwrap();
    let mut target = Fixture::new();
    target.vm.restore_snapshot_bundle(&saved).unwrap();

    for (name, vm) in [("source", vm), ("restored", &mut target.vm)] {
        // IRQ3 stays high. A higher-priority slave request also leaves an
        // already-high cascade input high. Neither transition is a new edge.
        vm.pic.lock().unwrap().set_irq(next_irq, true);
        vm.io_bus.get_mut().unwrap().write(0x20, &[0x20]).unwrap();
        assert_eq!(
            vm.pic.lock().unwrap().get_pending_vector(),
            None,
            "{name} IRQ{irq}"
        );
    }
}

fn poison<T: Send + 'static>(lock: Arc<std::sync::Mutex<T>>) {
    assert!(
        std::thread::spawn(move || {
            let _guard = lock.lock().unwrap();
            panic!("owned device-lock fixture");
        })
        .join()
        .is_err()
    );
}
fn devices(vm: &Vmm) -> DeviceState {
    DeviceState {
        pic: vm.pic.lock().unwrap_or_else(|e| e.into_inner()).clone(),
        pit: vm.pit.lock().unwrap_or_else(|e| e.into_inner()).clone(),
        serial: vm.serial.lock().unwrap_or_else(|e| e.into_inner()).clone(),
        lapic: vm.lapic.lock().unwrap_or_else(|e| e.into_inner()).clone(),
    }
}
#[test]
fn every_poisoned_legacy_device_lock_rejects_before_any_assignment() {
    for which in 0..4 {
        let mut fixture = Fixture::new();
        let vm = &mut fixture.vm;
        vm.guest_mem.write_all(&[0xa5; 4096]).unwrap();
        let before_cpu = rax_core::codec::serialize(&vm.vcpus[0].get_state().unwrap()).unwrap();
        let before_private = rax_core::codec::serialize(&vm.vcpus[0].get_emulator_state()).unwrap();
        let before_devices = rax_core::codec::serialize(&devices(vm)).unwrap();
        let mut snapshot = vm.take_snapshot(41).unwrap();
        let CpuState::X86_64(cpu) = &mut snapshot.cpu_state else {
            unreachable!()
        };
        cpu.regs.rax = 0x12345678;
        snapshot.memory_data = zstd::encode_all(&[0x33; 4096][..], 3).unwrap();
        snapshot.devices.pic.set_irq(3, true);
        IoDevice::write(&mut snapshot.devices.serial, 0x3f9, 0x0f);
        match which {
            0 => poison(vm.pic.clone()),
            1 => poison(vm.pit.clone()),
            2 => poison(vm.serial.clone()),
            3 => poison(vm.lapic.clone()),
            _ => unreachable!(),
        }
        assert!(vm.restore_snapshot(&snapshot).is_err());
        assert_eq!(
            rax_core::codec::serialize(&vm.vcpus[0].get_state().unwrap()).unwrap(),
            before_cpu
        );
        assert_eq!(
            rax_core::codec::serialize(&vm.vcpus[0].get_emulator_state()).unwrap(),
            before_private
        );
        assert_eq!(
            rax_core::codec::serialize(&devices(vm)).unwrap(),
            before_devices
        );
        assert_eq!(vm.guest_mem.try_read_all().unwrap(), vec![0xa5; 4096]);
    }
}

#[cfg(unix)]
#[test]
fn legacy_restore_checks_all_ram_permissions_before_publication() {
    use vm_memory::mmap::MmapRegionBuilder;
    use vm_memory::{Bytes, GuestAddress, GuestMemoryMmap, GuestRegionMmap};

    const PAGE: usize = 4096;
    let mut fixture = Fixture::with_memory((2 * PAGE) as u64);
    let vm = &mut fixture.vm;
    let writable = MmapRegionBuilder::new(PAGE)
        .with_mmap_prot(libc::PROT_READ | libc::PROT_WRITE)
        .build()
        .unwrap();
    let readonly = MmapRegionBuilder::new(PAGE)
        .with_mmap_prot(libc::PROT_READ)
        .build()
        .unwrap();
    let backing = GuestMemoryMmap::from_regions(vec![
        GuestRegionMmap::new(writable, GuestAddress(0)).unwrap(),
        GuestRegionMmap::new(readonly, GuestAddress(PAGE as u64)).unwrap(),
    ])
    .unwrap();
    backing.write_slice(&[0xa5; PAGE], GuestAddress(0)).unwrap();
    vm.guest_mem = GuestMemoryWrapper::with_test_backing(backing, (2 * PAGE) as u64);

    let before_ram = vm.guest_mem.try_read_all().unwrap();
    assert_eq!(&before_ram[..PAGE], &[0xa5; PAGE]);
    assert_eq!(&before_ram[PAGE..], &[0; PAGE]);
    let before_cpu = rax_core::codec::serialize(&vm.vcpus[0].get_state().unwrap()).unwrap();
    let before_private = rax_core::codec::serialize(&vm.vcpus[0].get_emulator_state()).unwrap();
    let before_devices = rax_core::codec::serialize(&devices(vm)).unwrap();
    let before_retired = vm.coordinator.retired;
    let before_last_snapshot = vm.last_snapshot_insn;
    let mut snapshot = vm.take_snapshot(41).unwrap();
    let CpuState::X86_64(cpu) = &mut snapshot.cpu_state else {
        unreachable!()
    };
    cpu.regs.rax = 0x12345678;
    let private = &mut snapshot.emulator_state;
    private.halted = !private.halted;
    snapshot.memory_data = zstd::encode_all(&[0x33; 2 * PAGE][..], 3).unwrap();
    snapshot.devices.pic.set_irq(3, true);
    let bundle = crate::snapshot::SnapshotBundle::new(snapshot);

    for restore_bundle in [false, true] {
        let error = if restore_bundle {
            vm.restore_snapshot_bundle(&bundle).unwrap_err()
        } else {
            vm.restore_snapshot(bundle.base()).unwrap_err()
        };
        assert!(
            rax_core::codec::serialize(&vm.vcpus[0].get_state().unwrap()).unwrap() == before_cpu,
            "CPU state changed after rejected restore: {error}"
        );
        assert_eq!(
            rax_core::codec::serialize(&vm.vcpus[0].get_emulator_state()).unwrap(),
            before_private
        );
        assert_eq!(
            rax_core::codec::serialize(&devices(vm)).unwrap(),
            before_devices
        );
        assert_eq!(vm.guest_mem.try_read_all().unwrap(), before_ram);
        assert_eq!(vm.coordinator.retired, before_retired);
        assert_eq!(vm.last_snapshot_insn, before_last_snapshot);
        assert!(error.to_string().contains("checkpoint RAM destination"));
    }

    let mut writable = Fixture::with_memory((2 * PAGE) as u64);
    writable.vm.restore_snapshot_bundle(&bundle).unwrap();
    let CpuState::X86_64(cpu) = writable.vm.vcpus[0].get_state().unwrap() else {
        unreachable!()
    };
    assert_eq!(cpu.regs.rax, 0x12345678);
    assert_eq!(
        writable.vm.guest_mem.try_read_all().unwrap(),
        [0x33; 2 * PAGE]
    );
    assert_eq!(writable.vm.coordinator.retired, 41);
}

#[cfg(feature = "debug")]
#[test]
fn debugger_cache_failure_prevents_every_checkpoint_capture_before_publication() {
    use crate::vcpu::VCpu;
    struct FailureCpu {
        id: u32,
        state: CpuState,
    }
    impl VCpu for FailureCpu {
        fn id(&self) -> u32 {
            self.id
        }
        fn run(&mut self) -> Result<VcpuExit> {
            panic!("poisoned debugger must exclude guest entry")
        }
        fn get_state(&self) -> Result<CpuState> {
            Ok(self.state.clone())
        }
        fn set_state(&mut self, state: &CpuState) -> Result<()> {
            self.state = state.clone();
            Ok(())
        }
        fn complete_io_in(&mut self, _data: &[u8]) {}
        fn debug_memory_changed(&mut self, _pages: &[u64]) -> Result<()> {
            Err(Error::Emulator("scripted debugger cache failure".into()))
        }
    }
    for failure_index in 0..2 {
        let mut fixture = super::fixture::Fixture::new(2);
        let vm = &mut fixture.vm;
        // Valid snapshots establish that poison alone rejects capture and
        // import, independently of an adapter's private-state validation.
        let base = vm.take_snapshot(0).unwrap();
        let bundle = vm.take_snapshot_bundle(0).unwrap();
        assert!(vm.capture_cpu_states().is_ok());
        let before = vm.guest_mem.try_read_all().unwrap();
        let state = vm.vcpus[failure_index].get_state().unwrap();
        let original = std::mem::replace(
            &mut vm.vcpus[failure_index],
            Box::new(FailureCpu {
                id: failure_index as u32,
                state,
            }),
        );
        vm.debugger.physical_memory = true;
        assert!(vm.write_debug_memory(0x8000, b"ABCD").is_err());
        vm.vcpus[failure_index] = original;
        assert!(vm.gdb_stopped);
        let accepted = [
            vm.take_snapshot(0).is_ok(),
            vm.take_snapshot_bundle(0).is_ok(),
            vm.capture_cpu_states().is_ok(),
        ];
        assert_eq!(
            accepted, [false; 3],
            "global failure must fence base, bundle and CPU-set captures at CPU {failure_index}"
        );
        assert!(vm.capture_execution_state().is_err());
        assert!(vm.restore_snapshot(&base).is_err());
        assert!(vm.restore_snapshot_bundle(&bundle).is_err());
        assert!(vm.write_debug_memory(0x8000, b"EFGH").is_err());
        assert!(vm.execute_turn().is_err());
        assert_eq!(vm.guest_mem.try_read_all().unwrap(), before);
    }
}
