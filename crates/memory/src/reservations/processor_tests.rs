use super::write_watch::gate::{with_watches, without_watches};
use super::{MemoryDomain, Monitor};
use crate::atomic_ram::{contiguous_host_ptr, read_bytes_relaxed, write_bytes_relaxed_ptr};
use crate::riscv::AtomicOp;
use rax_core::sync::kick::{VcpuKick, kick_bits};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use vm_memory::{GuestAddress, GuestMemoryMmap};

const PAGE: u64 = 0x1000;

fn memory() -> GuestMemoryMmap {
    GuestMemoryMmap::from_ranges(&[(GuestAddress(0), 0x4000)]).unwrap()
}

fn host(memory: &GuestMemoryMmap, address: u64) -> usize {
    contiguous_host_ptr(memory, address, 1).unwrap() as usize
}

/// The calling test holds the gate, or a write watch of another test could stop
/// the direct stores of the whole process.
fn admits(monitor: &Monitor, page: usize) -> bool {
    monitor.admits_direct_stores(page)
}

#[test]
fn only_an_active_processor_gets_pointers() {
    let _gate = without_watches();
    let memory = memory();
    let monitor = MemoryDomain::for_memory(&memory).register();
    let page = host(&memory, PAGE);
    assert!(!admits(&monitor, page));
    monitor.begin_direct_stores();
    assert!(admits(&monitor, page));
    assert!(!admits(&monitor, page + 8));
    monitor.end_direct_stores();
    assert!(!admits(&monitor, page));
}

#[test]
fn a_reservation_invalidates_pointers_until_enough_stores_were_reported() {
    let _gate = without_watches();
    let memory = memory();
    let domain = MemoryDomain::for_memory(&memory);
    let (first, second) = (domain.register(), domain.register());
    let page = host(&memory, PAGE);
    let kick = Arc::new(VcpuKick::new());
    first.set_store_kick(kick.clone());
    first.begin_direct_stores();
    assert!(admits(&first, page));
    first.end_direct_stores();

    second.read_exclusive(&memory, PAGE, 8).unwrap();
    // The processor was not active, so it is told when it begins.
    assert_eq!(kick.peek(), 0);
    assert!(first.begin_direct_stores());
    assert!(!first.take_revocation());
    assert!(!admits(&first, page));
    assert!(admits(&first, page + PAGE as usize));

    first.write(&memory, PAGE, &[1; 8]).unwrap();
    assert!(!second.write_exclusive(&memory, PAGE, &[2; 8]).unwrap());
    let mut stores = 1;
    while !admits(&first, page) {
        first.write(&memory, PAGE + 64, &[1; 8]).unwrap();
        stores += 1;
        assert!(stores < 1000);
    }
    assert!(stores > 100, "{stores}");

    // A reservation keeps the page in its mode, however many stores there are.
    first.end_direct_stores();
    second.read_exclusive(&memory, PAGE, 8).unwrap();
    first.begin_direct_stores();
    for _ in 0..1000 {
        first.write(&memory, PAGE + 64, &[1; 8]).unwrap();
        assert!(!admits(&first, page));
    }
    assert!(second.write_exclusive(&memory, PAGE, &[2; 8]).unwrap());
}

#[test]
fn a_page_is_readmitted_once_no_monitor_has_a_reservation_in_it() {
    let _gate = without_watches();
    let memory = memory();
    let domain = MemoryDomain::for_memory(&memory);
    let (first, second) = (domain.register(), domain.register());
    let page = host(&memory, PAGE);
    first.begin_direct_stores();
    assert!(admits(&first, page));
    first.end_direct_stores();

    second.read_exclusive(&memory, PAGE + 64, 8).unwrap();
    first.begin_direct_stores();
    first.readmit_direct_stores(page);
    assert!(!admits(&first, page), "reserved");
    assert!(second.write_exclusive(&memory, PAGE + 64, &[2; 8]).unwrap());
    assert!(!admits(&first, page), "reported");
    first.readmit_direct_stores(page);
    assert!(admits(&first, page), "readmitted");
    first.end_direct_stores();

    // The next reservation takes the pointers away again.
    second.read_exclusive(&memory, PAGE, 8).unwrap();
    assert!(first.begin_direct_stores(), "revoked");
    assert!(!admits(&first, page), "reserved again");
}

#[test]
fn a_reservation_waits_for_an_active_processor() {
    let _gate = without_watches();
    let memory = memory();
    let domain = MemoryDomain::for_memory(&memory);
    let (first, second) = (domain.register(), domain.register());
    let page = host(&memory, PAGE);
    let kick = Arc::new(VcpuKick::new());
    first.set_store_kick(kick.clone());
    first.begin_direct_stores();
    assert!(admits(&first, page));
    let reserved = AtomicBool::new(false);
    std::thread::scope(|scope| {
        scope.spawn(|| {
            second.read_exclusive(&memory, PAGE, 8).unwrap();
            reserved.store(true, Ordering::SeqCst);
        });
        while kick.peek() & kick_bits::STORES == 0 {
            std::thread::yield_now();
        }
        // Reported stores take the locks of the domain in the meantime.
        first.write(&memory, 0, &[1; 8]).unwrap();
        std::thread::sleep(std::time::Duration::from_millis(20));
        assert!(!reserved.load(Ordering::SeqCst));
        assert!(first.take_revocation());
    });
    assert!(reserved.load(Ordering::SeqCst));
}

#[test]
fn a_processor_can_end_the_direct_stores_of_others_to_a_page() {
    let _gate = without_watches();
    let memory = memory();
    let domain = MemoryDomain::for_memory(&memory);
    let (first, second) = (domain.register(), domain.register());
    let page = host(&memory, PAGE);
    // Nobody stored directly so far.
    second.end_direct_stores_to(PAGE);
    first.begin_direct_stores();
    assert!(admits(&first, page));
    let is_done = AtomicBool::new(false);
    std::thread::scope(|scope| {
        scope.spawn(|| {
            second.end_direct_stores_to(PAGE + 0x123);
            is_done.store(true, Ordering::SeqCst);
        });
        while admits(&first, page) {
            std::thread::yield_now();
        }
        // The other thread waits for the pointer from before.
        assert!(!is_done.load(Ordering::SeqCst));
        first.end_direct_stores();
    });
    assert!(is_done.load(Ordering::SeqCst));
    assert!(first.begin_direct_stores());
    assert!(!admits(&first, page));
    assert!(admits(&first, page + PAGE as usize));
    first.end_direct_stores();
    // Its own reservation stays.
    second.read_exclusive(&memory, 0, 4).unwrap();
    second.end_direct_stores_to(PAGE);
    assert!(second.write_exclusive(&memory, 0, &[1; 4]).unwrap());
}

#[test]
fn a_processor_can_end_the_translations_of_the_others() {
    let _gate = without_watches();
    let memory = memory();
    let domain = MemoryDomain::for_memory(&memory);
    let (first, second) = (domain.register(), domain.register());
    let page = host(&memory, PAGE);
    // Nobody waits for a processor that uses no pointers.
    second.end_translations();
    assert_ne!(first.translation_changes(), 0);
    assert_eq!(second.translation_changes(), 0);
    assert!(first.begin_direct_stores());
    let changes = first.translation_changes();
    let is_done = AtomicBool::new(false);
    std::thread::scope(|scope| {
        scope.spawn(|| {
            second.end_translations();
            is_done.store(true, Ordering::SeqCst);
        });
        while first.translation_changes() == changes {
            std::thread::yield_now();
        }
        std::thread::sleep(std::time::Duration::from_millis(20));
        assert!(!is_done.load(Ordering::SeqCst));
        while !first.take_revocation() {
            std::thread::yield_now();
        }
    });
    assert!(is_done.load(Ordering::SeqCst));
    // The pages can still be written directly.
    assert!(admits(&first, page));
    first.end_direct_stores();
}

#[test]
fn observers_of_the_whole_memory_keep_pointers_out() {
    let _gate = with_watches();
    let memory = memory();
    let domain = MemoryDomain::for_memory(&memory);
    let monitor = domain.register();
    let page = host(&memory, PAGE);
    monitor.begin_direct_stores();
    assert!(admits(&monitor, page));
    monitor.end_direct_stores();

    let watch = domain.watch_writes(0, 8).unwrap();
    assert!(monitor.begin_direct_stores());
    assert!(!monitor.admits_direct_stores(page));
    monitor.end_direct_stores();
    drop(watch);

    let frozen = domain.freeze();
    assert!(monitor.begin_direct_stores());
    assert!(!monitor.admits_direct_stores(page));
    drop(frozen);
    assert!(admits(&monitor, page));
}

/// A processor that stores as compiled code does: directly when it has a
/// pointer to the page, with a look at its kick now and then.
struct Processor<'a> {
    memory: &'a GuestMemoryMmap,
    monitor: Monitor,
    kick: Arc<VcpuKick>,
    has_pointer: bool,
    direct_stores: u64,
}

impl<'a> Processor<'a> {
    fn new(memory: &'a GuestMemoryMmap, domain: &Arc<MemoryDomain>) -> Self {
        let monitor = domain.register();
        let kick = Arc::new(VcpuKick::new());
        monitor.set_store_kick(kick.clone());
        Self {
            memory,
            monitor,
            kick,
            has_pointer: false,
            direct_stores: 0,
        }
    }

    fn begin(&mut self) {
        self.has_pointer &= !self.monitor.begin_direct_stores();
    }

    fn poll(&mut self) {
        if self.kick.take(kick_bits::STORES) != 0 {
            self.has_pointer &= !self.monitor.take_revocation();
        }
    }

    fn store(&mut self, address: u64, value: u8) {
        let page = host(self.memory, address & !(PAGE - 1));
        self.has_pointer = self.has_pointer || self.monitor.admits_direct_stores(page);
        if self.has_pointer {
            let target = host(self.memory, address) as *mut u8;
            // SAFETY: The address is in the live memory, and other threads
            // access it atomically.
            unsafe { write_bytes_relaxed_ptr(target, &[value]) };
            self.direct_stores += 1;
        } else {
            self.monitor.write(self.memory, address, &[value]).unwrap();
        }
    }

    /// Try once to add `addend` to the word at `address` under a reservation.
    fn add_exclusive(&mut self, address: u64, addend: u64) -> bool {
        let old = self.monitor.read_exclusive(self.memory, address, 8);
        self.has_pointer &= !self.monitor.take_revocation();
        let new = u64::from_le_bytes(old.unwrap().try_into().unwrap()).wrapping_add(addend);
        self.monitor
            .write_exclusive(self.memory, address, &new.to_le_bytes())
            .unwrap()
    }
}

/// Every processor stores to its own byte of a word whose lower half all of
/// them count in with reservations and atomic additions. An update that missed
/// a store would write the old byte back.
#[test]
fn stores_of_processors_are_never_lost_to_updates_of_the_same_word() {
    const PROCESSORS: u64 = 4;
    const ROUNDS: u64 = 4000;
    let _gate = without_watches();
    let memory = memory();
    let domain = MemoryDomain::for_memory(&memory);
    let word = PAGE + 0x100;
    let updates = AtomicU64::new(0);
    let direct_stores = AtomicU64::new(0);
    std::thread::scope(|scope| {
        for id in 0..PROCESSORS {
            let (memory, domain) = (&memory, &domain);
            let (updates, direct_stores) = (&updates, &direct_stores);
            scope.spawn(move || {
                let mut processor = Processor::new(memory, domain);
                let own = word + 4 + id;
                for round in 0..ROUNDS {
                    processor.begin();
                    for step in 0..64 {
                        if step == 32 {
                            processor.poll();
                        }
                        let value = (round * 64 + step) as u8;
                        processor.store(own, value);
                        let mut seen = [0];
                        read_bytes_relaxed(memory, own, &mut seen).unwrap();
                        assert_eq!(seen, [value], "processor {id}, round {round}");
                    }
                    let done = if round % 8 == id {
                        processor.add_exclusive(word, 1)
                    } else {
                        let one = AtomicOp::Add(1);
                        processor.monitor.atomic(memory, word, 8, one).unwrap();
                        true
                    };
                    updates.fetch_add(u64::from(done), Ordering::Relaxed);
                    processor.monitor.end_direct_stores();
                }
                direct_stores.fetch_add(processor.direct_stores, Ordering::Relaxed);
            });
        }
    });
    let mut count = [0; 4];
    read_bytes_relaxed(&memory, word, &mut count).unwrap();
    let count = u64::from(u32::from_le_bytes(count));
    assert_eq!(count, updates.load(Ordering::Relaxed));
    assert_ne!(direct_stores.load(Ordering::Relaxed), 0);
}
