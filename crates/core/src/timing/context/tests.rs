//! Stopped import keeps its wire state until the owner's first-entry instant.
use super::*;
use std::time::Duration;

#[test]
fn stopped_import_retains_exact_state_across_delay_and_repeated_capture() {
    let clock = TimingContext::new();
    let mut saved = clock.checkpoint_state();
    saved.elapsed_nanos = u64::MAX - 9;
    saved.diagnostic_ticks = 123;
    saved.timer_pending = true;
    clock
        .prepare_stopped_checkpoint_state(&saved)
        .unwrap()
        .commit();
    for _ in 0..3 {
        std::thread::sleep(Duration::from_millis(2));
        assert_eq!(clock.checkpoint_state(), saved);
        assert!(clock.is_stopped_at(saved.elapsed_nanos));
    }
    assert_eq!(clock.counter_ticks(1_000_000_000), saved.elapsed_nanos);
}

#[test]
fn activation_counts_publication_work_from_the_supplied_instant_only_once() {
    let clock = TimingContext::new();
    let mut saved = clock.checkpoint_state();
    saved.elapsed_nanos = 1234;
    clock
        .prepare_stopped_checkpoint_state(&saved)
        .unwrap()
        .commit();
    std::thread::sleep(Duration::from_millis(3));
    let entry = Instant::now();
    std::thread::sleep(Duration::from_millis(2));
    assert_eq!(clock.elapsed_nanos(), 1234);
    assert!(clock.resume_wall_at(entry));
    let before = entry.elapsed().as_nanos() as u64;
    let observed = clock.elapsed_nanos().wrapping_sub(1234);
    let after = entry.elapsed().as_nanos() as u64;
    assert!((before..=after).contains(&observed));
    assert!(!clock.resume_wall_at(Instant::now()));
    assert!(clock.elapsed_nanos().wrapping_sub(1234) >= observed);
    assert!(!clock.is_stopped_at(1234));
}

#[test]
fn preparation_and_rejected_modes_do_not_publish_a_clock_prefix() {
    let clock = TimingContext::new();
    let saved = clock.checkpoint_state();
    let prepared = clock.prepare_stopped_checkpoint_state(&saved).unwrap();
    assert!(!clock.is_stopped_at(saved.elapsed_nanos));
    drop(prepared);
    let retired = TimingContext::with_mode(ClockMode::Retired);
    let retired_saved = retired.checkpoint_state();
    assert!(
        retired
            .prepare_stopped_checkpoint_state(&retired_saved)
            .is_err()
    );
    assert!(
        clock
            .prepare_stopped_checkpoint_state(&retired_saved)
            .is_err()
    );
    let mut malformed = saved;
    malformed.subnanosecond_quanta = 1;
    assert!(clock.prepare_stopped_checkpoint_state(&malformed).is_err());
    assert_eq!(retired.checkpoint_state(), retired_saved);
    assert!(!retired.resume_wall_at(Instant::now()));
}

#[test]
fn integer_rebase_and_diagnostic_reset_preserve_the_stopped_lifecycle() {
    let clock = TimingContext::new();
    let saved = clock.checkpoint_state();
    clock
        .prepare_stopped_checkpoint_state(&saved)
        .unwrap()
        .commit();
    clock.set_resume_base(456);
    clock.tick();
    clock.set_timer_pending();
    clock.reset();
    assert!(clock.is_stopped_at(456));
    assert_eq!(clock.instruction_count(), 0);
    assert!(!clock.is_timer_pending());
    std::thread::sleep(Duration::from_millis(2));
    assert_eq!(clock.elapsed_nanos(), 456);
    clock.restore_checkpoint_state(&saved).unwrap();
    assert!(!clock.is_stopped_at(saved.elapsed_nanos));
}

#[test]
fn a_counter_read_ahead_equals_the_counter_after_the_retirement() {
    const FREQUENCY_HZ: u64 = 10_000_000;
    let clock = TimingContext::with_mode(ClockMode::Retired);
    for delta in [0, 1, 2, 298, 299, 300, 301, 1 << 40, u64::MAX] {
        let ahead = clock.counter_ticks_after(FREQUENCY_HZ, delta);
        clock.advance_retired(delta).unwrap();
        assert_eq!(ahead, clock.counter_ticks(FREQUENCY_HZ), "{delta}");
    }

    let wall = TimingContext::new();
    let before = wall.counter_ticks(FREQUENCY_HZ);
    let ahead = wall.counter_ticks_after(FREQUENCY_HZ, u64::MAX);
    assert!((before..=wall.counter_ticks(FREQUENCY_HZ)).contains(&ahead));
}

#[test]
fn cycles_count_units_or_nanoseconds_of_the_innermost_scope() {
    use crate::timing::{counts_retirement, cycles, elapsed_nanos};

    let wall = Arc::new(TimingContext::new());
    let outer = wall.enter();
    assert!(!counts_retirement());
    let before = wall.elapsed_nanos();
    let observed = cycles(3);
    assert!((before * 3..=wall.elapsed_nanos() * 3).contains(&observed));
    {
        let retired = Arc::new(TimingContext::with_mode(ClockMode::Retired));
        retired.advance_retired(17).unwrap();
        let _inner = retired.enter();
        assert!(counts_retirement());
        assert_eq!(cycles(3), 17);
    }
    // A rebased clock has a base that the anchor alone does not tell.
    wall.set_resume_base(1 << 60);
    assert!(elapsed_nanos() >= 1 << 60 && cycles(3) >= 3 << 60);
    drop(outer);
    assert!(!counts_retirement());
}

#[test]
fn wall_counter_readers_follow_rebase_and_stopped_restore() {
    let clock = TimingContext::new();
    let mut saved = clock.checkpoint_state();
    saved.elapsed_nanos = 160;
    let base = 1u64 << 60;
    let barrier = std::sync::Barrier::new(4);
    std::thread::scope(|scope| {
        for _ in 0..3 {
            scope.spawn(|| {
                let initial = clock.counter_ticks(1_000_000_000);
                barrier.wait();
                barrier.wait();
                let rebased = clock.counter_ticks(1_000_000_000);
                barrier.wait();
                barrier.wait();
                assert!(initial < base);
                assert!(rebased >= base);
                assert_eq!(clock.counter_ticks(62_500_000), 10);
            });
        }
        barrier.wait();
        clock.set_resume_base(base);
        barrier.wait();
        barrier.wait();
        clock
            .prepare_stopped_checkpoint_state(&saved)
            .unwrap()
            .commit();
        barrier.wait();
    });
}
