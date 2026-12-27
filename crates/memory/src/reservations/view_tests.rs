//! Shared allocation identity and live mapping-transfer witnesses.
use super::{MemoryDomain, write};
use std::sync::{Arc, mpsc};
use std::time::Duration;
use vm_memory::{GuestAddress, GuestMemoryMmap, GuestRegionMmap};

fn views() -> (GuestMemoryMmap, GuestMemoryMmap) {
    let shared = Arc::new(GuestRegionMmap::from_range(GuestAddress(0), 4096, None).unwrap());
    let extra = Arc::new(GuestRegionMmap::from_range(GuestAddress(8192), 4096, None).unwrap());
    (
        GuestMemoryMmap::from_arc_regions(vec![shared.clone()]).unwrap(),
        GuestMemoryMmap::from_arc_regions(vec![shared, extra]).unwrap(),
    )
}

#[test]
fn overlapping_views_share_allocation_locks_and_invalidation() {
    let (first, second) = views();
    let a = MemoryDomain::for_memory(&first);
    let b = MemoryDomain::for_memory(&second);
    assert!(!Arc::ptr_eq(&a, &b));
    assert!(a.allocations.iter().any(|allocation| {
        b.allocations
            .iter()
            .any(|other| Arc::ptr_eq(&allocation.state, &other.state))
    }));
    let monitor = a.register();
    monitor.read_exclusive(&first, 128, 8).unwrap();
    write(&second, 128, &[0; 8]).unwrap();
    assert!(!monitor.write_exclusive(&first, 128, &[1; 8]).unwrap());
    monitor.read_exclusive(&first, 128, 8).unwrap();
    write(&second, 8192, &[0; 8]).unwrap();
    assert!(monitor.write_exclusive(&first, 128, &[1; 8]).unwrap());
}

#[test]
fn a_domain_counts_the_monitors_of_all_views_of_its_memory() {
    let (first, second) = views();
    let [a, b] = [&first, &second].map(|memory| MemoryDomain::for_memory(memory));
    let state = |domain: &MemoryDomain| {
        let several = domain.has_several_monitors();
        assert_eq!(several, !domain.has_single_monitor());
        (several, domain.has_monitors_of_other_views())
    };
    assert_eq!((a.registrations(), b.registrations()), (0, 0));
    let own = a.register();
    assert_eq!((a.registrations(), b.registrations()), (1, 1));
    assert_eq!((state(&a), state(&b)), ((false, false), (false, true)));

    // A second processor with the same view, and one with another view.
    let peer = a.register();
    assert_eq!((a.registrations(), state(&a)), (2, (true, false)));
    let clone = peer.clone();
    drop(peer);
    assert_eq!((a.registrations(), state(&a)), (2, (true, false)));
    drop(clone);
    assert_eq!((a.registrations(), state(&a)), (1, (false, false)));
    let other = b.register();
    assert_eq!((a.registrations(), b.registrations()), (2, 3));
    assert_eq!((state(&a), state(&b)), ((true, true), (true, true)));
    drop(own);
    assert_eq!((state(&a), state(&b)), ((false, true), (false, false)));
    drop(other);
    assert_eq!((a.registrations(), b.registrations()), (0, 0));
}

#[test]
fn source_witness_rejects_a_write_before_target_reconstruction() {
    for intervening_write in [false, true] {
        let (first, second) = views();
        let source = MemoryDomain::for_memory(&first).register();
        source.read_exclusive(&first, 128, 8).unwrap();
        let witness = source.mapping_witness();
        if intervening_write {
            write(&first, 128, &[0; 8]).unwrap();
        }
        let target = MemoryDomain::for_memory(&second).register();
        // Reconstructing the saved CPU after a peer store must not manufacture
        // a surviving right; the live source witness carries that invalidation.
        target.mark(128, 8);
        assert_eq!(target.retain_from(&witness), !intervening_write);
        assert_eq!(
            target.write_exclusive(&second, 128, &[1; 8]).unwrap(),
            !intervening_write
        );
    }
}

#[test]
fn replaced_allocations_cannot_inherit_a_live_source_right() {
    let (first, _) = views();
    let replaced = GuestMemoryMmap::from_ranges(&[(GuestAddress(0), 4096)]).unwrap();
    let source = MemoryDomain::for_memory(&first).register();
    source.read_exclusive(&first, 128, 8).unwrap();
    let reservation = source.get().unwrap();
    assert!(!source.same_backing(&replaced, reservation));
    let target = MemoryDomain::for_memory(&replaced).register();
    target.mark(128, 8);
    assert!(!target.retain_from(&source.mapping_witness()));
    assert!(!target.write_exclusive(&replaced, 128, &[1; 8]).unwrap());
}

#[test]
fn sixteen_byte_reservation_tracks_every_fragmented_allocation() {
    let regions: Vec<_> = (0..16)
        .map(|address| {
            Arc::new(GuestRegionMmap::from_range(GuestAddress(address), 1, None).unwrap())
        })
        .collect();
    let memory = GuestMemoryMmap::from_arc_regions(regions).unwrap();
    let monitor = MemoryDomain::for_memory(&memory).register();
    monitor.read_exclusive(&memory, 0, 16).unwrap();
    write(&memory, 15, &[0]).unwrap();
    assert!(!monitor.write_exclusive(&memory, 0, &[1; 16]).unwrap());
}

#[test]
fn exact_and_granule_monitors_share_locks_but_have_distinct_footprints() {
    let (a, b) = views();
    let domain = MemoryDomain::for_memory(&a);
    let exact = domain.register_exact();
    let granule = domain.register();
    for (delta, survives) in [(0, false), (3, false), (4, true), (63, true)] {
        exact.read_exclusive(&a, 128, 4).unwrap();
        granule.read_exclusive(&a, 128, 4).unwrap();
        write(&b, 128 + delta, &[0]).unwrap();
        assert!(granule.get().is_none());
        assert_eq!(exact.write_exclusive(&a, 128, &[0; 4]).unwrap(), survives);
    }
}

#[test]
fn exact_monitor_tracks_the_final_byte_across_fragmented_mappings() {
    let regions = (0..9)
        .map(|address| {
            Arc::new(GuestRegionMmap::from_range(GuestAddress(address), 1, None).unwrap())
        })
        .collect();
    let memory = GuestMemoryMmap::from_arc_regions(regions).unwrap();
    let exact = MemoryDomain::for_memory(&memory).register_exact();
    for index in 0..=8 {
        exact.read_exclusive(&memory, 0, 8).unwrap();
        write(&memory, index, &[0]).unwrap();
        assert_eq!(
            exact.write_exclusive(&memory, 0, &[0; 8]).unwrap(),
            index == 8
        );
    }
}

#[test]
fn freeze_drains_an_already_admitted_writer_through_an_alias() {
    use std::sync::atomic::Ordering;
    let (first, second) = views();
    let owner = MemoryDomain::for_memory(&first);
    let alias = MemoryDomain::for_memory(&second);
    let host = owner.allocations[0].key.0;
    let (done_tx, done_rx) = mpsc::channel();
    let trackers = &owner.allocations[0].trackers;
    std::thread::scope(|scope| {
        alias.with_coherent_host_write(host, 1, || {
            // A write watch in a concurrent test makes this writer hold the
            // allocation lock instead. The freezer then waits for that lock
            // and cannot close admission until the write returns.
            let admitted_without_lock = trackers
                .page_writers
                .iter()
                .any(|writers| writers.load(Ordering::SeqCst) != 0);
            scope.spawn(|| {
                let _guard = owner.freeze();
                done_tx.send(()).unwrap();
            });
            let deadline = std::time::Instant::now() + Duration::from_secs(5);
            while admitted_without_lock && !trackers.frozen.load(Ordering::Acquire) {
                assert!(std::time::Instant::now() < deadline);
                std::thread::yield_now();
            }
            assert!(matches!(
                done_rx.recv_timeout(Duration::from_millis(100)),
                Err(mpsc::RecvTimeoutError::Timeout)
            ));
        });
        done_rx.recv_timeout(Duration::from_secs(5)).unwrap();
    });
    assert!(!trackers.frozen.load(Ordering::Acquire));
}
