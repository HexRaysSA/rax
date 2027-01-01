use super::write_watch::gate::{with_watches, without_watches};
use super::{MemoryDomain, Monitor, OpenGranule};
use crate::atomic_ram::contiguous_host_ptr;
use crate::mmio::MmioRmwOp;
use crate::riscv::AtomicOp;
use std::sync::atomic::{AtomicU64, Ordering};
use vm_memory::{GuestAddress, GuestMemoryMmap};

const PAGE: usize = 0x1000;
const WORD: u64 = 0x1048;

fn memory() -> GuestMemoryMmap {
    GuestMemoryMmap::from_ranges(&[(GuestAddress(0), 4 * PAGE)]).unwrap()
}

/// The exclusive accesses that compiled code makes to an aligned doubleword of an open
/// granule.
#[derive(Clone, Copy)]
struct Compiled<'a> {
    versions: &'a [AtomicU64; 2],
    word: &'a AtomicU64,
}

impl<'a> Compiled<'a> {
    fn open(monitor: &'a Monitor, address: u64) -> Option<Self> {
        let opened = monitor.open_granule(address)?;
        let offset = address & OpenGranule::OFFSET_MASK;
        let fields = [OpenGranule::VERSION_OFFSET, OpenGranule::ADDRESS_OFFSET];
        assert_eq!(fields, [0, 8]);
        // SAFETY: The table has an element of 64 bytes for each granule of a page, which
        // begins with two atomic doublewords. It lives as long as the memory of `monitor`,
        // like the aligned RAM at `host`.
        unsafe {
            Some(Self {
                versions: &*opened.table.byte_add(offset as usize).cast(),
                word: AtomicU64::from_ptr(opened.host as *mut u64),
            })
        }
    }

    fn is_open(&self) -> bool {
        self.versions[1].load(Ordering::SeqCst) == self.word.as_ptr() as u64 & !63
    }

    /// The version and the value, or nothing if the granule is not open.
    fn load(&self) -> Option<(u64, u64)> {
        let version = self.versions[0].load(Ordering::SeqCst) & !1;
        let is_open = self.is_open();
        is_open.then(|| (version, self.word.load(Ordering::SeqCst)))
    }

    fn store(&self, version: u64, value: u64) -> bool {
        let stored = self.versions[0]
            .compare_exchange(version, version + 1, Ordering::SeqCst, Ordering::SeqCst)
            .is_ok();
        if stored {
            self.word.store(value, Ordering::SeqCst);
            self.versions[0].store(version + 2, Ordering::SeqCst);
        }
        stored
    }
}

#[test]
fn compiled_code_shares_a_counter_with_all_other_writers() {
    const ADDITIONS: u64 = 20_000;
    const WRITERS: u64 = 4;

    let _gate = without_watches();
    let memory = memory();
    let domain = MemoryDomain::for_memory(&memory);
    let in_place: u64 = std::thread::scope(|scope| {
        let compiled = || {
            let monitor = domain.register();
            let mut in_place = 0;
            for _ in 0..ADDITIONS {
                loop {
                    let opened = Compiled::open(&monitor, WORD);
                    let loaded = opened.and_then(|word| Some((word, word.load()?)));
                    let Some((word, (version, value))) = loaded else {
                        std::hint::spin_loop();
                        continue;
                    };
                    if word.store(version, value + 1) {
                        in_place += 1;
                        break;
                    }
                }
            }
            in_place
        };
        let compiled = [scope.spawn(compiled), scope.spawn(compiled)];
        scope.spawn(|| {
            let monitor = domain.register();
            for _ in 0..ADDITIONS {
                loop {
                    let value = monitor.read_exclusive(&memory, WORD, 8).unwrap();
                    let value = u64::from_le_bytes(value.try_into().unwrap()) + 1;
                    let bytes = value.to_le_bytes();
                    if monitor.write_exclusive(&memory, WORD, &bytes).unwrap() {
                        break;
                    }
                }
            }
        });
        scope.spawn(|| {
            let monitor = domain.register();
            for _ in 0..ADDITIONS {
                monitor.atomic(&memory, WORD, 8, AtomicOp::Add(1)).unwrap();
            }
        });
        compiled.map(|thread| thread.join().unwrap()).iter().sum()
    });
    assert_eq!(in_place, 2 * ADDITIONS);
    let monitor = domain.register();
    let sum = monitor.atomic(&memory, WORD, 8, AtomicOp::Add(0)).unwrap();
    assert_eq!(sum, u128::from(WRITERS * ADDITIONS));
}

/// What stores to the granule, or has to learn of all stores to it.
type Access = fn(&GuestMemoryMmap, &Monitor, Compiled);

const ACCESSES: [(&str, Access); 11] = [
    ("the same value", |memory, monitor, _| {
        monitor.write(memory, WORD, &[0; 8]).unwrap();
    }),
    ("the last byte of the granule", |memory, monitor, _| {
        let last = WORD | 63;
        monitor.domain().write(memory, last, &[1]).unwrap();
    }),
    ("two granules", |memory, monitor, _| {
        let before = (WORD & !63) - 1;
        monitor.write(memory, before, &[1; 2]).unwrap();
    }),
    ("a device", |memory, monitor, _| {
        let domain = monitor.domain();
        domain.write_from_device(memory, WORD, &[1]).unwrap();
    }),
    ("through a host pointer", |_, monitor, word| {
        let host = word.word.as_ptr() as usize;
        monitor.domain().with_coherent_host_write(host, 8, || {
            assert!(!word.is_open(), "closed before the store");
        });
    }),
    ("an atomic operation", |memory, monitor, _| {
        monitor.atomic(memory, WORD, 8, AtomicOp::Add(1)).unwrap();
    }),
    ("an unaligned atomic operation", |memory, monitor, _| {
        monitor.atomic_add(memory, WORD + 1, 2, 1).unwrap();
    }),
    ("an operation of a device", |memory, monitor, _| {
        let domain = monitor.domain();
        let operation = MmioRmwOp::Exchange(0);
        domain
            .read_modify_write(memory, WORD, 4, operation)
            .unwrap();
    }),
    ("a checkpoint", |_, monitor, _| {
        drop(monitor.domain().freeze());
    }),
    ("a load-exclusive", |memory, monitor, _| {
        monitor.read_exclusive(memory, WORD, 8).unwrap();
    }),
    ("a reservation", |_, monitor, _| monitor.mark(WORD, 8)),
];

#[test]
fn everything_that_needs_the_lock_closes_the_granule() {
    let _gate = without_watches();
    for (name, access) in ACCESSES {
        let memory = memory();
        let domain = MemoryDomain::for_memory(&memory);
        let [own, other] = [domain.register(), domain.register()];
        let word = Compiled::open(&own, WORD).unwrap();
        let (version, _) = word.load().unwrap();
        assert!(own.has_open_granule(WORD));

        access(&memory, &other, word);
        assert!(!own.has_open_granule(WORD) && !word.is_open(), "{name}");
        assert_eq!(word.load(), None, "{name}");
        assert!(!own.adopt_open_granule(WORD, 8, version), "{name}");
        assert!(!word.store(version, 1), "{name}");
        // Only what the access itself has reserved is left.
        other.clear();
        let host = word.word.as_ptr() as usize;
        assert!(!domain.has_page_reservation(host), "{name}");
    }
}

#[test]
fn stores_to_other_granules_leave_a_granule_open() {
    let _gate = without_watches();
    let memory = memory();
    let domain = MemoryDomain::for_memory(&memory);
    let [own, other] = [domain.register(), domain.register()];
    let word = Compiled::open(&own, WORD).unwrap();
    let (version, _) = word.load().unwrap();
    let granule = WORD & !63;
    for neighbour in [granule - 1, granule + 64, WORD + PAGE as u64] {
        other.write(&memory, neighbour, &[1]).unwrap();
        other.read_exclusive(&memory, neighbour, 1).unwrap();
        assert!(other.write_exclusive(&memory, neighbour, &[2]).unwrap());
    }
    assert!(own.adopt_open_granule(WORD, 8, version));
}

#[test]
fn a_reservation_takes_the_place_of_an_unchanged_granule() {
    let _gate = without_watches();
    let memory = memory();
    let domain = MemoryDomain::for_memory(&memory);
    let [own, other] = [domain.register(), domain.register()];
    let host = contiguous_host_ptr(&memory, WORD, 8).unwrap() as usize;

    let word = Compiled::open(&own, WORD).unwrap();
    let (version, value) = word.load().unwrap();
    assert!(own.adopt_open_granule(WORD, 4, version));
    assert!(!word.is_open());
    assert_eq!(
        own.get().map(|own| (own.address, own.size)),
        Some((WORD, 4))
    );
    assert!(domain.has_page_reservation(host));
    assert!(own.write_exclusive(&memory, WORD, &[7; 4]).unwrap());
    assert!(!domain.has_page_reservation(host));

    // A store of the same value by compiled code counts as well.
    let word = Compiled::open(&other, WORD).unwrap();
    let (version, loaded) = word.load().unwrap();
    assert_eq!(loaded, value | 0x0707_0707);
    assert!(word.store(version, loaded));
    assert!(!own.adopt_open_granule(WORD, 8, version));
    assert!(!word.store(version, loaded));
    let (version, _) = word.load().unwrap();
    for (address, size) in [(WORD + 64, 8), (WORD + 4, 8), (WORD, 3)] {
        assert!(!own.adopt_open_granule(address, size, version));
    }
    assert!(own.adopt_open_granule(WORD, 8, version));
}

#[test]
fn a_granule_replaces_the_one_at_the_same_offset_of_another_page() {
    let _gate = without_watches();
    let memory = memory();
    let domain = MemoryDomain::for_memory(&memory);
    let [own, other] = [domain.register(), domain.register()];
    let first = Compiled::open(&own, WORD).unwrap();
    let (version, _) = first.load().unwrap();
    let neighbour = Compiled::open(&own, WORD + 64).unwrap();
    // Another processor finds it open, which changes nothing.
    assert!(Compiled::open(&other, WORD).unwrap().is_open());
    assert_eq!(first.load(), Some((version, 0)));

    let page = WORD + PAGE as u64;
    let second = Compiled::open(&other, page).unwrap();
    assert!(second.is_open() && neighbour.is_open() && !first.is_open());
    assert!(!first.store(version, 1));
    let host = first.word.as_ptr() as usize;
    assert!(domain.has_page_reservation(host), "the neighbour is open");
    own.readmit_direct_stores(host & !(PAGE - 1));
    assert!(!domain.has_page_reservation(host));
    assert!(second.is_open() && !neighbour.is_open());
}

#[test]
fn a_reservation_ends_when_its_granule_is_opened() {
    let _gate = without_watches();
    let memory = memory();
    let domain = MemoryDomain::for_memory(&memory);
    let [own, other] = [domain.register(), domain.register()];
    other.read_exclusive(&memory, WORD, 8).unwrap();
    assert!(Compiled::open(&own, WORD).unwrap().is_open());
    assert!(!other.write_exclusive(&memory, WORD, &[1; 8]).unwrap());
}

#[test]
fn a_page_with_an_open_granule_has_no_direct_stores_until_it_is_readmitted() {
    let _gate = without_watches();
    let memory = memory();
    let domain = MemoryDomain::for_memory(&memory);
    let [own, other] = [domain.register(), domain.register()];
    let word = Compiled::open(&own, WORD);
    assert!(word.is_some(), "no processor has stored directly yet");
    let host = contiguous_host_ptr(&memory, WORD, 1).unwrap() as usize;
    let page = host & !(PAGE - 1);

    let readmit_by_request = |monitor: &Monitor| monitor.readmit_direct_stores(page);
    let readmit_by_stores = |monitor: &Monitor| {
        for _ in 0..256 {
            monitor.write(&memory, WORD + 128, &[1]).unwrap();
        }
    };
    let readmissions: [&dyn Fn(&Monitor); 2] = [&readmit_by_request, &readmit_by_stores];
    for readmit in readmissions {
        other.begin_direct_stores();
        assert!(!other.admits_direct_stores(page) || !own.has_open_granule(WORD));
        readmit(&other);
        assert!(other.admits_direct_stores(page));
        assert!(!own.has_open_granule(WORD));
        other.end_direct_stores();

        // The other processor has to give up its pointers before the granule opens.
        assert!(Compiled::open(&own, WORD).unwrap().is_open());
        assert!(other.begin_direct_stores());
        assert!(!other.admits_direct_stores(page));
        other.end_direct_stores();
    }
}

#[test]
fn a_granule_needs_a_second_processor_and_no_write_watch() {
    let _gate = with_watches();
    let memory = memory();
    let domain = MemoryDomain::for_memory(&memory);
    let own = domain.register();
    assert!(own.open_granule(WORD).is_none(), "single processor");
    let other = domain.register();
    assert!(own.open_granule(4 * PAGE as u64).is_none(), "no memory");
    let word = Compiled::open(&own, WORD).unwrap();
    let watch = domain.watch_writes(0, 8).unwrap();
    assert!(!word.is_open());
    assert!(other.open_granule(WORD).is_none(), "write watch");
    drop(watch);
    assert!(other.open_granule(WORD).is_some());
}
