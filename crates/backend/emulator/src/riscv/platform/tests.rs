use super::*;
use rax_core::timing::ClockMode;
use rax_devices::timer::clint::{COMPARE, TIME};

fn fixture(count: u8) -> (Arc<TimingContext>, Platform) {
    let clock = Arc::new(TimingContext::with_mode(ClockMode::Retired));
    let platform = Platform::new(count, 0x8000000, clock.clone(), false).unwrap();
    (clock, platform)
}
fn clint_signals(platform: &Platform, id: u32) -> Option<(u64, bool, bool)> {
    platform
        .signals(id)
        .unwrap()
        .map(|s| (s.time, s.software, s.timer))
}

fn read(platform: &Platform, offset: u64, size: usize) -> u64 {
    let mut raw = [0; 8];
    platform.read(BASE + offset, &mut raw[..size]).unwrap();
    u64::from_le_bytes(raw)
}
fn write(platform: &Platform, offset: u64, value: u64, size: usize) {
    platform
        .write(BASE + offset, &value.to_le_bytes()[..size])
        .unwrap();
}
#[test]
fn msip_is_banked_low_bit_level_and_hart_identity_is_bounded() {
    let (_, platform) = fixture(4);
    for id in 0..4u32 {
        assert_eq!(clint_signals(&platform, id), Some((0, false, false)));
        write(&platform, u64::from(id) * 4, u64::MAX, 4);
        for other in 0..4u32 {
            assert_eq!(clint_signals(&platform, other).unwrap().1, other <= id);
        }
        assert_eq!(read(&platform, u64::from(id) * 4, 4), 1);
    }
    for id in 0..4u32 {
        write(&platform, u64::from(id) * 4, 0xffff_fffe, 4);
        assert!(!clint_signals(&platform, id).unwrap().1);
    }
    assert!(platform.signals(4).is_err());
    assert!(Platform::new(0, 0, Arc::new(TimingContext::new()), false).is_err());
}

#[test]
fn restored_platform_selects_the_saved_trap_policy() {
    const LIMIT: usize = 16_384;
    let (clock, legacy) = fixture(2);
    let extent = 0x8000000;
    let firmware = Platform::new(2, extent, clock, true).unwrap();
    let record = firmware
        .checkpoint()
        .unwrap()
        .unwrap()
        .encode(LIMIT)
        .unwrap();
    assert_eq!(record[0], FINISHER_VERSION);
    let saved = PlatformCheckpoint::decode::<LIMIT>(&record).unwrap();
    saved.validate(2, extent).unwrap();

    let old = legacy.checkpoint().unwrap();
    assert!(firmware.architectural_traps());
    assert!(firmware.sv39_enabled());
    assert!(!legacy.architectural_traps());
    assert!(
        legacy
            .restore_with(Some(saved.clone()), || Err::<(), _>(invalid("fixture")))
            .is_err()
    );
    assert!(!legacy.architectural_traps());
    assert!(!legacy.sv39_enabled());
    legacy.restore_with(Some(saved.clone()), || Ok(())).unwrap();
    assert!(legacy.architectural_traps());
    assert!(legacy.plic_enabled());
    assert!(legacy.sv39_enabled());

    let mut old_firmware = saved;
    old_firmware.version = SV39_VERSION;
    let old_record = old_firmware.encode(LIMIT).unwrap();
    let old_sv39 = PlatformCheckpoint::decode::<LIMIT>(&old_record).unwrap();
    legacy.restore_with(Some(old_sv39), || Ok(())).unwrap();
    assert!(legacy.sv39_enabled());
    assert!(!legacy.claims(FINISHER_BASE, 4));

    old_firmware.version = ARCHITECTURAL_TRAPS_VERSION;
    let old_record = old_firmware.encode(LIMIT).unwrap();
    let old_firmware = PlatformCheckpoint::decode::<LIMIT>(&old_record).unwrap();
    legacy.restore_with(Some(old_firmware), || Ok(())).unwrap();
    assert!(legacy.architectural_traps());
    assert!(!legacy.sv39_enabled());

    firmware.restore_with(old, || Ok(())).unwrap();
    assert!(!firmware.architectural_traps());
    assert!(!firmware.sv39_enabled());
    assert!(firmware.plic_enabled());
    legacy.restore_with(None, || Ok(())).unwrap();
    assert!(!legacy.architectural_traps());
    assert!(!legacy.plic_enabled());
}

#[test]
fn finisher_validates_the_access_and_restores_the_sticky_power_off() {
    const LIMIT: usize = 16_384;
    for size in [2, 4] {
        let (clock, legacy) = fixture(2);
        let platform = Platform::new(2, 0x8000000, clock, true).unwrap();
        let live = platform.checkpoint().unwrap();
        assert!(platform.claims(FINISHER_BASE - 1, 2));
        assert!(!platform.claims(FINISHER_BASE + FINISHER_LEN, 4));
        for (address, bad_size) in [
            (FINISHER_BASE, 1),
            (FINISHER_BASE, 8),
            (FINISHER_BASE + 1, size),
            (FINISHER_BASE + FINISHER_LEN - 1, size),
        ] {
            assert!(platform.probe(address, bad_size).is_err());
            assert!(platform.write(address, &[0; 8][..bad_size]).is_err());
        }
        for unsupported in [0x3333u32, 0x7777, 0x0001_5555] {
            assert!(
                platform
                    .write(FINISHER_BASE, &unsupported.to_le_bytes())
                    .is_err()
            );
        }
        assert_eq!(platform.checkpoint().unwrap(), live);
        let mut value = [0xff; 4];
        platform.read(FINISHER_BASE, &mut value).unwrap();
        assert_eq!(value, [0; 4]);

        platform
            .write(FINISHER_BASE + 4, &FINISHER_PASS.to_le_bytes()[..size])
            .unwrap();
        assert!(!platform.shutdown());
        platform
            .write(FINISHER_BASE, &FINISHER_PASS.to_le_bytes()[..size])
            .unwrap();
        assert!(platform.shutdown());
        assert!(!legacy.shutdown());
        let record = platform
            .checkpoint()
            .unwrap()
            .unwrap()
            .encode(LIMIT)
            .unwrap();
        let saved = PlatformCheckpoint::decode::<LIMIT>(&record).unwrap();
        let mut invalid_wire = record.clone();
        *invalid_wire.last_mut().unwrap() = 2;
        assert!(PlatformCheckpoint::decode::<LIMIT>(&invalid_wire).is_err());
        assert!(
            legacy
                .restore_with(Some(saved.clone()), || Err::<(), _>(invalid("fixture")))
                .is_err()
        );
        assert!(!legacy.shutdown());
        legacy.restore_with(Some(saved), || Ok(())).unwrap();
        assert!(legacy.shutdown());
        legacy.restore_with(live, || Ok(())).unwrap();
        assert!(!legacy.shutdown());
    }
}
#[test]
fn owned_clock_ticks_and_timer_threshold_are_independent_of_ambient_clock() {
    let (clock, platform) = fixture(2);
    let foreign = Arc::new(TimingContext::with_mode(ClockMode::Retired));
    let _foreign = foreign.enter();
    write(&platform, COMPARE + 8, 10, 8);
    clock.advance_retired(2999).unwrap();
    assert_eq!(clint_signals(&platform, 1), Some((9, false, false)));
    clock.advance_retired(1).unwrap();
    assert_eq!(clint_signals(&platform, 1), Some((10, false, true)));
    assert!(!clint_signals(&platform, 0).unwrap().2);
    write(&platform, COMPARE + 8, 11, 8);
    assert!(!clint_signals(&platform, 1).unwrap().2);
    assert_eq!(read(&platform, TIME, 8), 10);
}

#[test]
fn idle_timer_deadline_handles_fractional_phase_and_clock_epoch_wrap() {
    let clock = Arc::new(TimingContext::with_mode(ClockMode::RetiredWithIdle));
    let platform = Platform::new(1, 0x8000000, clock.clone(), false).unwrap();
    let mut saved = clock.checkpoint_state();
    saved.elapsed_nanos = 199;
    saved.subnanosecond_quanta = 2;
    clock.restore_checkpoint_state(&saved).unwrap();
    write(&platform, COMPARE, 2, 8);
    assert_eq!(clint_signals(&platform, 0), Some((1, false, false)));
    assert_eq!(platform.next_timer_assertion(0).unwrap(), Some(1));
    clock.advance_idle(1).unwrap();
    assert_eq!(clint_signals(&platform, 0), Some((2, false, true)));

    saved.elapsed_nanos = u64::MAX;
    for (offset, compare, delay) in [
        (u64::MAX, u64::MAX, Some(1)),
        (u64::MAX - 5, u64::MAX - 4, Some(301)),
        (0, u64::MAX, None),
    ] {
        clock.restore_checkpoint_state(&saved).unwrap();
        platform.controllers().unwrap().registers.clint.offset = offset;
        write(&platform, COMPARE, compare, 8);
        assert!(!clint_signals(&platform, 0).unwrap().2);
        assert_eq!(platform.next_timer_assertion(0).unwrap(), delay);
        if let Some(delay) = delay {
            if delay > 1 {
                clock.advance_idle(delay - 1).unwrap();
                assert!(!clint_signals(&platform, 0).unwrap().2);
            }
            clock.advance_idle(1).unwrap();
            assert_eq!(clint_signals(&platform, 0), Some((compare, false, true)));
        }
    }
}
#[test]
fn timer_halves_and_writable_time_preserve_other_bits_and_wrap() {
    let (clock, platform) = fixture(1);
    write(&platform, COMPARE, 0x1122334455667788, 8);
    write(&platform, COMPARE + 4, 0xaabbccdd, 4);
    assert_eq!(read(&platform, COMPARE, 8), 0xaabbccdd55667788);
    write(&platform, COMPARE, 0x12345678, 4);
    assert_eq!(read(&platform, COMPARE, 8), 0xaabbccdd12345678);
    write(&platform, TIME, 0x1122334455667788, 8);
    write(&platform, TIME + 4, 0xaabbccdd, 4);
    assert_eq!(read(&platform, TIME, 8), 0xaabbccdd55667788);
    assert_eq!(read(&platform, TIME + 4, 4), 0xaabbccdd);
    write(&platform, TIME, u64::MAX, 8);
    assert!(clint_signals(&platform, 0).unwrap().2);
    clock.advance_retired(300).unwrap();
    assert_eq!(read(&platform, TIME, 8), 0);
    assert!(!clint_signals(&platform, 0).unwrap().2);
}
/// The harts sample a copy of the controllers. It has to follow every change.
#[test]
fn sampled_inputs_follow_every_change_of_the_controllers() {
    const HARTS: u8 = 2;
    let clock = Arc::new(TimingContext::with_mode(ClockMode::Retired));
    let platform = Platform::new(HARTS, 0x8000000, clock.clone(), true).unwrap();
    let check = |change: &str| {
        let registers = platform.checkpoint().unwrap().unwrap();
        let ticks = clock.counter_ticks(FREQUENCY_HZ);
        for hart in 0..HARTS {
            let sampled = platform.signals(u32::from(hart)).unwrap().unwrap();
            let expected = registers.signals_at(usize::from(hart), ticks).unwrap();
            assert_eq!(sampled.time, expected.time, "{change}, hart {hart}");
            assert_eq!(sampled.software, expected.software, "{change}, hart {hart}");
            assert_eq!(sampled.timer, expected.timer, "{change}, hart {hart}");
            assert_eq!(sampled.external, expected.external, "{change}, hart {hart}");
        }
        assert_eq!(platform.time_after(0), Some(registers.clint.time(ticks)));
    };
    let plic = |offset: u64, value: u32| {
        platform
            .write(PLIC_BASE + offset, &value.to_le_bytes())
            .unwrap();
    };
    let external = |hart: u32| platform.signals(hart).unwrap().unwrap().external;

    check("reset");
    write(&platform, 4, 1, 4);
    check("software interrupt of hart 1");
    assert!(platform.signals(1).unwrap().unwrap().software);
    write(&platform, COMPARE, 5, 8);
    check("timer of hart 0");
    platform.sbi_set_timer(1, 0);
    check("SBI timer of hart 1");
    assert!(platform.signals(1).unwrap().unwrap().timer);
    write(&platform, TIME, 77, 8);
    check("written time");
    clock.advance_retired(900).unwrap();
    check("advanced time");
    write(&platform, 4, 0, 4);
    check("cleared software interrupt");
    platform.sbi_send_ipi(1, 0);
    check("SBI software interrupt of hart 0");
    assert!(platform.signals(0).unwrap().unwrap().software);

    // Source 3 has priority 1 and is enabled in the supervisor context of
    // hart 0 only.
    const SOURCE: u32 = 3;
    const SUPERVISOR_CONTEXT: u64 = 1;
    const CLAIM: u64 = 0x20_0004 + SUPERVISOR_CONTEXT * 0x1000;
    plic(u64::from(SOURCE) * 4, 1);
    plic(0x2000 + SUPERVISOR_CONTEXT * 0x80, 1 << SOURCE);
    check("configured external interrupt");
    assert_eq!(external(0), Some((false, false)));
    platform.set_irq_line(SOURCE, true).unwrap();
    check("raised line");
    assert_eq!(external(0), Some((false, true)));
    assert_eq!(external(1), Some((false, false)));
    let saved = platform.checkpoint().unwrap();
    let mut claimed = [0; 4];
    platform.read(PLIC_BASE + CLAIM, &mut claimed).unwrap();
    assert_eq!(u32::from_le_bytes(claimed), SOURCE);
    check("claimed interrupt");
    assert_eq!(external(0), Some((false, false)));
    platform.set_irq_line(SOURCE, false).unwrap();
    plic(CLAIM, SOURCE);
    check("completed interrupt");
    platform.restore_with(saved, || Ok(())).unwrap();
    check("restored controllers");
    assert_eq!(external(0), Some((false, true)));
}

#[test]
fn a_start_request_reaches_its_hart_once() {
    let (_, platform) = fixture(2);
    assert!(platform.take_hart_start(1).is_none());
    assert_eq!(platform.sbi_hart_stop(1), SBI_SUCCESS);
    assert_eq!(platform.sbi_hart_start(1, 0x8000_0000, 7), SBI_SUCCESS);
    assert!(platform.take_hart_start(0).is_none());
    let request = platform.take_hart_start(1).unwrap();
    assert_eq!((request.start_addr, request.opaque), (0x8000_0000, 7));
    assert!(platform.take_hart_start(1).is_none());
    assert!(platform.take_hart_start(2).is_none());
}

#[test]
fn unsupported_widths_crossings_and_alignment_reject_before_any_effect() {
    let (_, platform) = fixture(2);
    let before = platform.checkpoint().unwrap();
    for (address, size) in [
        (BASE, 1),
        (BASE, 2),
        (BASE, 8),
        (BASE + 2, 4),
        (BASE - 4, 8),
        (BASE + LEN - 4, 8),
        (BASE + TIME + 4, 8),
        (u64::MAX, 8),
    ] {
        let mut buffer = vec![0xa5; size];
        assert!(platform.read(address, &mut buffer).is_err());
        assert_eq!(buffer, vec![0xa5; size]);
        assert!(platform.write(address, &buffer).is_err());
        assert!(platform.probe(address, size).is_err());
        assert_eq!(platform.checkpoint().unwrap(), before);
    }
    for (base, len, name) in [(BASE, LEN, "CLINT"), (PLIC_BASE, PLIC_LEN, "PLIC")] {
        assert_eq!(overlapping_controller(base - 4, 8), Some(name));
        assert_eq!(overlapping_controller(base + len - 1, 8), Some(name));
        assert_eq!(overlapping_controller(base + len, 8), None);
        assert_eq!(overlapping_controller(base, 0), None);
    }
    assert_eq!(overlapping_controller(u64::MAX, 8), None);
}
#[test]
fn unimplemented_slots_are_reserved_and_never_touch_live_harts() {
    let (_, platform) = fixture(1);
    let before = platform.checkpoint().unwrap();
    for (offset, size) in [
        (4, 4),
        (0x3ffc, 4),
        (COMPARE + 8, 8),
        (0xbff0, 8),
        (0xc000, 8),
        (LEN - 8, 8),
    ] {
        write(&platform, offset, u64::MAX, size);
        assert_eq!(read(&platform, offset, size), 0);
    }
    assert_eq!(platform.checkpoint().unwrap(), before);
}
#[test]
fn failed_publication_and_invalid_topology_leave_platform_intact() {
    let (_, platform) = fixture(2);
    write(&platform, 4, 1, 4);
    let before = platform.checkpoint().unwrap();
    assert!(
        platform
            .restore_with(None, || Err::<(), _>(invalid("injected rejection")))
            .is_err()
    );
    assert!(platform.enabled());
    assert_eq!(platform.checkpoint().unwrap(), before);
    let mut malformed = before.clone().unwrap();
    malformed.clint.compare.pop();
    assert!(
        platform
            .restore_with(Some(malformed), || -> Result<()> {
                panic!("invalid state must not publish")
            })
            .is_err()
    );
    assert_eq!(platform.checkpoint().unwrap(), before);
    platform.restore_with(None, || Ok(())).unwrap();
    assert!(!platform.enabled());
    assert_eq!(clint_signals(&platform, 1), None);
    assert_eq!(platform.checkpoint().unwrap(), None);
    assert!(!platform.claims(BASE, 4));
    platform.restore_with(before.clone(), || Ok(())).unwrap();
    assert_eq!(platform.checkpoint().unwrap(), before);
}
#[test]
fn poisoned_state_rejects_access_capture_and_restore_without_running_commit() {
    let (_, platform) = fixture(1);
    let platform = Arc::new(platform);
    let other = platform.clone();
    assert!(
        std::thread::spawn(move || {
            let _held = other.state.lock().unwrap();
            panic!("owned poison fixture");
        })
        .join()
        .is_err()
    );
    assert!(platform.read(BASE, &mut [0; 4]).is_err());
    assert!(platform.write(BASE, &[1; 4]).is_err());
    assert!(platform.signals(0).is_err());
    assert!(platform.checkpoint().is_err());
    assert!(
        platform
            .restore_with(None, || -> Result<()> { panic!("poison must not publish") })
            .is_err()
    );
}

#[test]
fn plic_checkpoint_bounds_and_version_one_clint_only_mapping() {
    const LIMIT: usize = 16 * 1024;
    let (_, platform) = fixture(255);
    let saved = platform.checkpoint().unwrap().unwrap();
    let bytes = saved.encode(LIMIT).unwrap();
    assert_eq!(bytes.len(), 11_150);
    let exact = PlatformCheckpoint::decode::<LIMIT>(&bytes).unwrap();
    exact.validate(255, 0x8000000).unwrap();
    assert_eq!(exact, saved);
    for vector_prefix in [9, bytes.len() - 8 - 17 * 510] {
        let mut invalid = bytes.clone();
        invalid[vector_prefix..vector_prefix + 8].copy_from_slice(&u64::MAX.to_le_bytes());
        assert!(PlatformCheckpoint::decode::<LIMIT>(&invalid).is_err());
    }
    assert!(PlatformCheckpoint::decode::<LIMIT>(&bytes[..bytes.len() - 1]).is_err());

    let mut legacy = saved.clone();
    legacy.version = 1;
    legacy.plic = None;
    let old_wire = rax_core::codec::serialize(&legacy).unwrap();
    assert_eq!(legacy.encode(4096).unwrap(), old_wire);
    let legacy = PlatformCheckpoint::decode::<LIMIT>(&old_wire).unwrap();
    platform.restore_with(Some(legacy), || Ok(())).unwrap();
    assert!(platform.claims(BASE, 4));
    assert!(!platform.claims(PLIC_BASE, 4));
    assert_eq!(platform.signals(254).unwrap().unwrap().external, None);
}
