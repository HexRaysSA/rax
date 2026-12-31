//! Writer exclusion, admission and single publication of reservation rights.

use super::*;
use std::sync::mpsc;
use std::time::Duration;
use vm_memory::{Bytes, GuestAddress};

#[test]
fn physical_publication_excludes_writers_from_another_map_view() {
    use rax_memory::reservations::write;
    use vm_memory::GuestRegionMmap;

    let shared = Arc::new(GuestRegionMmap::from_range(GuestAddress(0), 4096, None).unwrap());
    let extra = Arc::new(GuestRegionMmap::from_range(GuestAddress(8192), 4096, None).unwrap());
    let first = GuestMemoryMmap::from_arc_regions(vec![shared.clone()]).unwrap();
    let second = GuestMemoryMmap::from_arc_regions(vec![shared, extra]).unwrap();

    let bindings = CheckpointBindings::new(&first, vec![]);
    let scope = bindings.enter().unwrap();
    let (entered_tx, entered_rx) = mpsc::channel();
    let (done_tx, done_rx) = mpsc::channel();
    let worker = std::thread::spawn(move || {
        entered_tx.send(()).unwrap();
        write(&second, 128, &[0; 8]).unwrap();
        done_tx.send(()).unwrap();
    });
    entered_rx.recv_timeout(Duration::from_secs(5)).unwrap();
    assert!(matches!(
        done_rx.recv_timeout(Duration::from_millis(100)),
        Err(mpsc::RecvTimeoutError::Timeout)
    ));
    drop(scope);
    done_rx.recv_timeout(Duration::from_secs(5)).unwrap();
    worker.join().unwrap();
}

fn memory() -> GuestMemoryMmap {
    GuestMemoryMmap::from_ranges(&[(GuestAddress(0), 4096)]).unwrap()
}

#[test]
fn hexagon_threads_share_one_core_only_within_their_restore() {
    use rax_core::guest::HexagonIsa;

    let ram = memory();
    let bindings = CheckpointBindings::new(&ram, Vec::new());
    let first = HexagonCore::new(HexagonIsa::V68, 2).unwrap();
    let second = HexagonCore::new(HexagonIsa::V68, 1).unwrap();

    {
        let scope = bindings.enter().unwrap();
        let selected = scope.hexagon_core(&first);
        assert!(std::ptr::eq(selected, scope.hexagon_core(&second)));
        assert_eq!(selected.thread_count(), 2);
    }

    let next = bindings.enter().unwrap();
    assert_eq!(next.hexagon_core(&second).thread_count(), 1);
}

#[test]
fn foreign_domain_and_unmapped_rights_fail_before_publication() {
    let memory = memory();
    let foreign = self::memory();
    let monitor = MemoryDomain::for_memory(&memory).register();
    let other = MemoryDomain::for_memory(&foreign).register();
    monitor.mark(64, 4);
    let bindings = CheckpointBindings::new(&memory, vec![]);
    let scope = bindings.enter().unwrap();
    for (target, right) in [
        (other, None),
        (
            monitor.clone(),
            Some(Reservation {
                address: 4096,
                size: 4,
            }),
        ),
        // No CPU can reserve bytes of two blocks of 16 bytes.
        (
            monitor.clone(),
            Some(Reservation {
                address: 14,
                size: 4,
            }),
        ),
    ] {
        let active = Arc::new(AtomicBool::new(false));
        assert!(
            scope
                .prepare_aarch64(
                    target,
                    right,
                    None,
                    (Arc::new(AtomicBool::new(false)), false),
                    active.clone()
                )
                .is_err()
        );
        assert!(!active.load(Ordering::Acquire));
        assert_eq!(
            monitor.get(),
            Some(Reservation {
                address: 64,
                size: 4
            })
        );
    }
}

#[test]
fn duplicate_publication_cannot_restore_consumed_reservation_rights() {
    let memory = memory();
    let monitor = MemoryDomain::for_memory(&memory).register();
    let bindings = CheckpointBindings::new(&memory, vec![]);
    let scope = bindings.enter().unwrap();
    let active = Arc::new(AtomicBool::new(false));
    let event = Arc::new(AtomicBool::new(false));
    let prepare = || {
        scope
            .prepare_aarch64(
                monitor.clone(),
                Some(Reservation {
                    address: 64,
                    size: 4,
                }),
                None,
                (event.clone(), true),
                active.clone(),
            )
            .unwrap()
    };
    let first = prepare();
    let duplicate = prepare();
    first.commit();
    assert!(active.load(Ordering::Acquire));
    assert!(monitor.get().is_some());
    scope.write(64, &[9]).unwrap();
    assert!(monitor.get().is_none());
    event.store(false, Ordering::Release);
    duplicate.commit();
    assert!(
        !event.load(Ordering::Acquire),
        "duplicate activation must not replay an event"
    );
    assert!(monitor.get().is_none(), "activation must publish only once");
}

#[test]
fn dropping_a_permit_does_not_activate_or_change_reservations() {
    let memory = memory();
    let monitor = MemoryDomain::for_memory(&memory).register();
    let bindings = CheckpointBindings::new(&memory, vec![]);
    let scope = bindings.enter().unwrap();
    let active = Arc::new(AtomicBool::new(false));
    let permit = scope
        .prepare_aarch64(
            monitor.clone(),
            Some(Reservation {
                address: 64,
                size: 4,
            }),
            None,
            (Arc::new(AtomicBool::new(false)), false),
            active.clone(),
        )
        .unwrap();
    drop(permit);
    assert!(!active.load(Ordering::Acquire));
    assert!(monitor.get().is_none());
}

#[test]
fn skipping_an_identical_ram_copy_still_invalidates_the_old_exclusive_right() {
    let memory = memory();
    let monitor = MemoryDomain::for_memory(&memory).register();
    monitor.mark(64, 4);
    let bindings = CheckpointBindings::new(&memory, vec![]);
    let scope = bindings.enter().unwrap();
    scope.write(64, &[0; 4]).unwrap();
    assert!(monitor.get().is_none());
    let mut bytes = [1; 4];
    memory.read_slice(&mut bytes, GuestAddress(64)).unwrap();
    assert_eq!(bytes, [0; 4]);
}

#[test]
fn controlled_writer_waits_until_the_complete_publication_boundary_ends() {
    let memory = memory();
    let domain = MemoryDomain::for_memory(&memory);
    let monitor = domain.register();
    let bindings = CheckpointBindings::new(&memory, vec![]);
    let scope = bindings.enter().unwrap();
    let active = Arc::new(AtomicBool::new(false));
    let permit = scope
        .prepare_aarch64(
            monitor.clone(),
            Some(Reservation {
                address: 64,
                size: 4,
            }),
            None,
            (Arc::new(AtomicBool::new(false)), false),
            active.clone(),
        )
        .unwrap();
    scope.write(64, &[1; 4]).unwrap();
    permit.commit();
    let (started_tx, started_rx) = mpsc::channel();
    let (finished_tx, finished_rx) = mpsc::channel();
    let backing = memory.clone();
    let writer = std::thread::spawn(move || {
        started_tx.send(()).unwrap();
        domain.write(&backing, 64, &[2; 4]).unwrap();
        finished_tx.send(()).unwrap();
    });
    started_rx.recv_timeout(Duration::from_secs(5)).unwrap();
    assert!(matches!(
        finished_rx.recv_timeout(Duration::from_millis(30)),
        Err(mpsc::RecvTimeoutError::Timeout)
    ));
    assert!(active.load(Ordering::Acquire));
    assert!(monitor.get().is_some());
    drop(scope);
    finished_rx.recv_timeout(Duration::from_secs(5)).unwrap();
    writer.join().unwrap();
    assert!(monitor.get().is_none());
    let mut bytes = [0; 4];
    memory.read_slice(&mut bytes, GuestAddress(64)).unwrap();
    assert_eq!(bytes, [2; 4]);
}
