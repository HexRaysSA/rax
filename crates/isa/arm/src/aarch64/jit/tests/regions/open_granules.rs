//! Exclusive accesses with other ones in between, on a CPU of a cluster whose memory has
//! the monitors of the emulator. Native code for x86-64 hosts makes them in open granules.
//! An AArch64 host has a monitor of its own.

use rax_memory::reservations::{MemoryDomain, Monitor, OpenedGranule};
use vm_memory::{GuestAddress, GuestMemory, GuestMemoryMmap};

use super::exclusives::{
    ADD_X12_X9, ADDRESS, CLREX, FEW, LDXR_X9, ROUNDS, STXR_X12, configure, repeated,
};
use super::*;
use rax_model_arm::common::memory::{MemResult, MemoryError, MmioHandler};

const LDR_X5: u32 = 0xf940_0045; // ldr x5, [x2]
const GRANULE: u64 = 64;

/// The RAM of a virtual machine and the monitor of one of its CPUs.
#[derive(Debug)]
struct MonitoredMemory {
    ram: GuestMemoryMmap,
    monitor: Monitor,
    /// The memory opens no granule for a single CPU.
    other: Monitor,
    /// A read of the page at the first address makes the other CPU store what the
    /// doubleword at the second one has already.
    store_for_read: Option<(u64, u64)>,
}

impl MonitoredMemory {
    fn host(&self, address: u64) -> Option<*mut u8> {
        self.ram.get_host_address(GuestAddress(address)).ok()
    }

    fn snapshot(&self, address: u64, bytes: &mut [u8]) -> MemResult<()> {
        rax_memory::atomic_ram::read_bytes_relaxed(&self.ram, address, bytes)
            .map_err(failure(address))
    }

    /// The address to which the other CPU stores when this one reads at `address`.
    fn stored_for_read(&self, address: u64) -> Option<u64> {
        let (page, stored) = self.store_for_read?;
        (address & !0xfff == page).then_some(stored)
    }
}

/// Store what the doubleword at `address` has already.
fn store_equal_value(monitor: &Monitor, ram: &GuestMemoryMmap, address: u64) {
    let mut bytes = [0; 8];
    rax_memory::atomic_ram::read_bytes_relaxed(ram, address, &mut bytes).unwrap();
    monitor.domain().write(ram, address, &bytes).unwrap();
}

fn failure<E>(address: u64) -> impl Fn(E) -> MemoryError {
    move |_| MemoryError::BusError { addr: address }
}

impl ArmMemory for MonitoredMemory {
    fn has_allocation_tags(&self) -> bool {
        false
    }

    fn read(&self, address: u64, bytes: &mut [u8]) -> MemResult<()> {
        if let Some(stored) = self.stored_for_read(address) {
            store_equal_value(&self.other, &self.ram, stored);
        }
        self.snapshot(address, bytes)
    }

    fn write(&mut self, address: u64, bytes: &[u8]) -> MemResult<()> {
        let domain = self.monitor.domain();
        domain
            .write(&self.ram, address, bytes)
            .map_err(failure(address))
    }

    fn read_exclusive(&mut self, address: u64, size: usize) -> MemResult<Vec<u8>> {
        self.monitor
            .read_exclusive(&self.ram, address, size)
            .map_err(failure(address))
    }

    fn write_exclusive(&mut self, address: u64, bytes: &[u8]) -> MemResult<bool> {
        self.monitor
            .write_exclusive(&self.ram, address, bytes)
            .map_err(failure(address))
    }

    fn mark_exclusive(&mut self, address: u64, size: u8) {
        self.monitor.mark(address, size);
    }

    fn check_exclusive(&mut self, address: u64, size: u8) -> bool {
        self.monitor.check(address, size)
    }

    fn clear_exclusive(&mut self) {
        self.monitor.clear();
    }

    fn has_page_reservation(&self, page: u64) -> bool {
        // A cluster asks for pages above the RAM as well.
        self.host(page)
            .is_some_and(|host| self.monitor.domain().has_page_reservation(host as usize))
    }

    fn readmit_direct_stores(&mut self, page: u64) {
        let host = self.host(page).unwrap();
        self.monitor.readmit_direct_stores(host as usize);
    }

    fn open_granule(&mut self, address: u64) -> Option<OpenedGranule> {
        self.monitor.open_granule(address)
    }

    fn adopt_open_granule(&mut self, address: u64, size: u8, version: u64) -> bool {
        self.monitor.adopt_open_granule(address, size, version)
    }

    fn requires_alignment(&self) -> bool {
        false
    }

    fn jit_ram_snapshot(&self, address: u64, bytes: &mut [u8]) -> bool {
        self.snapshot(address, bytes).is_ok()
    }

    /// Lets native code call [`Self::read`] for a page without a host pointer.
    fn jit_admits_access(&self, address: u64, _length: usize, _write: bool) -> Option<bool> {
        self.stored_for_read(address).map(|_| true)
    }

    fn jit_ram_page_host_ptr(&self, page: u64, write: bool) -> Option<*mut u8> {
        let is_admitted = !write || !self.has_page_reservation(page);
        let has_effect = self.stored_for_read(page).is_some();
        self.host(page).filter(|_| is_admitted && !has_effect)
    }

    fn register_mmio(&mut self, _base: u64, _size: u64, _handler: Box<dyn MmioHandler>) {}

    fn unregister_mmio(&mut self, _base: u64) {}
}

/// Another CPU of the cluster, which only accesses the memory.
struct Peer {
    ram: GuestMemoryMmap,
    monitor: Monitor,
}

impl Peer {
    fn is_open(&self, address: u64) -> bool {
        self.monitor.has_open_granule(PHYSICAL + address)
    }

    fn store_equal_value(&self, address: u64) {
        store_equal_value(&self.monitor, &self.ram, PHYSICAL + address);
    }
}

/// Give `cpu` a peer and the kind of memory that both can share.
fn add_peer(cpu: &mut AArch64Cpu) -> Peer {
    add_storing_peer(cpu, None)
}

/// [`add_peer`] with the field `store_for_read` of [`MonitoredMemory`].
fn add_storing_peer(cpu: &mut AArch64Cpu, store_for_read: Option<(u64, u64)>) -> Peer {
    let mut bytes = vec![0; RAM_BYTES];
    cpu.memory.read(0, &mut bytes).unwrap();
    let ram = GuestMemoryMmap::from_ranges(&[(GuestAddress(0), RAM_BYTES)]).unwrap();
    let domain = MemoryDomain::for_memory(&ram);
    domain.write(&ram, 0, &bytes).unwrap();
    cpu.memory = Box::new(MonitoredMemory {
        ram: ram.clone(),
        monitor: domain.register(),
        other: domain.register(),
        store_for_read,
    });
    cpu.bind_cluster_coherency(Arc::new(Aarch64ClusterCoherency::new(2)));
    let monitor = domain.register();
    Peer { ram, monitor }
}

fn configure_with_peer(cpu: &mut AArch64Cpu) {
    add_peer(cpu);
    configure(cpu);
}

/// How often native code has called the CPU for an exclusive access.
fn exclusive_calls(cpu: &AArch64Cpu) -> u64 {
    cpu.jit.stats.as_ref().unwrap().exclusives
}

#[test]
fn sequences_with_other_accesses_stay_in_native_code() {
    let sizes = [
        ("byte", 0x085f_7c29, 0x080b_7c2c),
        ("halfword", 0x485f_7c29, 0x480b_7c2c),
        ("word", 0x885f_7c29, 0x880b_7c2c),
        ("doubleword", LDXR_X9, STXR_X12),
        ("ordered doubleword", 0xc85f_fc29, 0xc80b_fc2c),
        // ldxp w9, w10, [x1]; stxp w11, w12, w10, [x1]
        ("words", 0x887f_2829, 0x882b_282c),
    ];
    for (size, load, store) in sizes {
        // ldr x5, [x2, x9]
        let dependent = (size == "byte").then_some(("dependent load", 0xf869_6845));
        let accesses = [
            ("load", LDR_X5),
            ("ordered load", 0xc8df_fc45), // ldar x5, [x2]
            ("atomic", 0xf823_005f),       // stadd x3, [x2]
            ("vector load", 0x4c40_7040),  // ld1 { v0.16b }, [x2]
        ];
        for (name, access) in accesses.into_iter().chain(dependent) {
            let program = repeated(&[load, access, ADD_X12_X9, store]);
            for el in [0, 1] {
                let context = format!("{size}, {name}, EL{el}");
                let configure = |cpu: &mut AArch64Cpu| {
                    configure_with_peer(cpu);
                    if name == "atomic" {
                        // Native code calls the CPU for each store to an observed page.
                        cpu.set_x(2, OTHER_DATA);
                    }
                };
                let cpu = compare(&context, Setup::at(el), &program, configure);
                assert_eq!(cpu.get_x(13), 0, "{context}: failed stores");
                let calls = exclusive_calls(&cpu);
                assert!(calls <= FEW, "{context}: {calls} calls");
                let is_open = cpu.jit.fast_tlb.has_open_page(el, ADDRESS);
                assert!(is_open, "{context}: no open page");
            }
        }
    }
}

/// [`repeated`] with a sequence before `body` that opens the granule of X1. W14 has its
/// status.
fn repeated_after_opening(body: &[u32]) -> Vec<u32> {
    // ldr x5, [sp]; stxr w14, x12, [x1]
    let opening = [LDXR_X9, 0xf940_03e5, ADD_X12_X9, 0xc80e_7c2c];
    repeated(&[&opening[..], body].concat())
}

/// A store of the CPU itself to the granule is one that the monitor does not distinguish
/// from those of its peers. One next to the granule leaves the monitor armed.
#[test]
fn stores_to_the_granule_fail_the_store_exclusive() {
    let stores = [
        ("doubleword", 0xf900_00ca), // str x10, [x6]
        ("byte", 0x3900_00ca),       // strb w10, [x6]
        ("pair", 0xa900_28ca),       // stp x10, x10, [x6]
        ("vector", 0x3d80_00c0),     // str q0, [x6]
        ("ordered", 0xc89f_fcca),    // stlr x10, [x6]
        ("atomic", 0xf823_00df),     // stadd x3, [x6]
        ("swap", 0xf823_80c5),       // swp x3, x5, [x6]
        ("DC ZVA", 0xd50b_7426),     // dc zva, x6
    ];
    for (name, store) in stores {
        let program = repeated_after_opening(&[LDXR_X9, store, ADD_X12_X9, STXR_X12]);
        for (offset, fails) in [
            (0_u64, true),
            (0x30, true),
            (0_u64.wrapping_sub(16), false),
            (GRANULE, false),
        ] {
            let context = format!("{name} at offset {:#x}", offset as i64);
            let configure = |cpu: &mut AArch64Cpu| {
                configure_with_peer(cpu);
                cpu.set_x(6, ADDRESS.wrapping_add(offset));
            };
            let cpu = compare(&context, Setup::at(1), &program, configure);
            let failures = if fails { ROUNDS } else { 0 };
            assert_eq!(cpu.get_x(13), failures, "{context}: failed stores");
        }
    }
}

/// Another CPU stores an equal value while this one loads something else between its
/// load-exclusive and its store-exclusive, which has to fail.
#[test]
fn a_store_of_a_peer_during_another_access_fails_the_store_exclusive() {
    for (size, load, store) in [
        ("word", 0x885f_7c29, 0x880b_7c2c),
        ("doubleword", LDXR_X9, STXR_X12),
        // ldxp w9, w10, [x1]; stxp w11, w12, w10, [x1]
        ("words", 0x887f_2829, 0x882b_282c),
        // ldxp x9, x10, [x1]; stxp w11, x12, x10, [x1]
        ("doublewords", 0xc87f_2829, 0xc82b_282c),
    ] {
        let program = repeated_after_opening(&[load, LDR_X5, ADD_X12_X9, store]);
        for (stored, fails) in [(ADDRESS, true), (ADDRESS + GRANULE, false)] {
            let context = format!("{size}, store to {stored:#x}");
            let configure = |cpu: &mut AArch64Cpu| {
                let store_for_read = (PHYSICAL + OTHER_DATA, PHYSICAL + stored);
                add_storing_peer(cpu, Some(store_for_read));
                configure(cpu);
                cpu.set_x(2, OTHER_DATA);
            };
            let cpu = compare(&context, Setup::at(1), &program, configure);
            let failures = if fails { ROUNDS } else { 0 };
            assert_eq!(cpu.get_x(13), failures, "{context}: failed stores");
            // Otherwise the CPU would pass the monitor on for each load.
            let interpreted = cpu.jit.stats.as_ref().unwrap().fallback_instructions;
            assert!(interpreted <= FEW, "{context}: {interpreted} interpreted");
        }
    }
}

/// Native code takes an exit between a load-exclusive and its store-exclusive.
const BRANCHING: [u32; 7] = [
    LDXR_X9,
    LDR_X5,
    0xb500_0065, // cbnz x5, .+12
    STXR_X12,
    0xd503_201f, // nop
    UDF,
    STXR_X12,
];
/// The addresses of its `NOP`, its `UDF` and the last store.
const COMPLETE: u64 = CODE + 16;
const LEFT: u64 = CODE + 20;
const STORE: u64 = CODE + 24;

/// A CPU that has left [`BRANCHING`] at [`LEFT`] with an armed monitor. Its peer has stored
/// to `stored` after the load-exclusive.
fn cpu_with_an_armed_monitor(stored: Option<u64>) -> (AArch64Cpu, Peer) {
    let mut cpu = Setup::at(1).cpu(&BRANCHING, true);
    let store_for_read = stored.map(|stored| (PHYSICAL + OTHER_DATA, PHYSICAL + stored));
    let peer = add_storing_peer(&mut cpu, store_for_read);
    configure(&mut cpu);
    cpu.memory.write_u64(PHYSICAL + STACK, 0).unwrap();
    cpu.memory.write_u64(PHYSICAL + OTHER_DATA, 1).unwrap();
    cpu.set_x(2, STACK);
    for _ in 0..4 {
        cpu.set_pc(CODE);
        run_until(&mut cpu, COMPLETE, "complete sequence");
    }
    assert_eq!(cpu.get_x(11), 0, "status");
    assert!(peer.is_open(ADDRESS), "open granule");
    cpu.set_x(2, OTHER_DATA);
    cpu.set_pc(CODE);
    run_until(&mut cpu, LEFT, "exit");
    cpu.set_pc(STORE);
    (cpu, peer)
}

#[test]
fn an_armed_monitor_with_a_version_is_passed_on_at_an_exit() {
    for native in [false, true] {
        for (name, address, fails) in [
            ("nothing", None, false),
            ("another granule", Some(ADDRESS + GRANULE), false),
            ("an equal value", Some(ADDRESS), true),
            ("the end of the granule", Some(ADDRESS + GRANULE - 8), true),
        ] {
            for before_the_exit in [false, true] {
                let context =
                    format!("{name}, native store {native}, before the exit {before_the_exit}");
                let stored = address.filter(|_| before_the_exit);
                let (mut cpu, peer) = cpu_with_an_armed_monitor(stored);
                assert!(!peer.is_open(ADDRESS), "{context}: reserved");
                if let Some(address) = address.filter(|_| !before_the_exit) {
                    peer.store_equal_value(address);
                }
                cpu.set_x(12, 0x55);
                if native {
                    run_until(&mut cpu, STORE + 4, &context);
                } else {
                    cpu.step_system().unwrap();
                }
                assert_eq!(cpu.get_x(11), u64::from(fails), "{context}: status");
            }
        }
    }
}

/// A store of another CPU between two sequences closes the granule. The next sequence
/// opens it again.
#[test]
fn a_store_of_a_peer_closes_the_granule() {
    let program = repeated(&[LDXR_X9, LDR_X5, ADD_X12_X9, STXR_X12]);
    let stop = CODE + 4 * program.len() as u64;
    let mut cpu = Setup::at(1).cpu(&program, true);
    let peer = add_peer(&mut cpu);
    for (name, address, stays_open) in [
        ("the granule", ADDRESS + 8, false),
        ("another granule", ADDRESS + GRANULE, true),
    ] {
        configure(&mut cpu);
        cpu.set_pc(CODE);
        run_until(&mut cpu, stop, name);
        assert!(peer.is_open(ADDRESS), "{name}");
        peer.store_equal_value(address);
        assert_eq!(peer.is_open(ADDRESS), stays_open, "{name}: after the store");
    }
    // One in which a CPU has a reservation is not open either.
    peer.monitor
        .read_exclusive(&peer.ram, PHYSICAL + ADDRESS, 8)
        .unwrap();
    assert!(!peer.is_open(ADDRESS), "reservation of the peer");
}

/// Whatever removes the entries for stores removes that of the open granules as well.
#[test]
fn an_open_page_leaves_the_tlb_with_the_others() {
    let program = repeated(&[LDXR_X9, LDR_X5, ADD_X12_X9, STXR_X12]);
    let stop = CODE + 4 * program.len() as u64;
    let changes: [(&str, fn(&mut AArch64Cpu)); 4] = [
        ("data pointers", |cpu| cpu.forget_jit_data_pointers()),
        ("TLBI", |cpu| {
            cpu.jit_invalidate_translations(TlbInvalidation::All);
        }),
        ("observed page", |cpu| cpu.jit.forget_stores()),
        ("compiled code", |cpu| {
            cpu.jit_register_code_page(PHYSICAL + USER_DATA);
        }),
    ];
    for (name, change) in changes {
        let mut cpu = Setup::at(1).cpu(&program, true);
        configure_with_peer(&mut cpu);
        run_until(&mut cpu, stop, name);
        let has_page = |cpu: &AArch64Cpu| cpu.jit.fast_tlb.has_open_page(1, ADDRESS);
        assert!(has_page(&cpu), "{name}: first run");
        change(&mut cpu);
        assert!(!has_page(&cpu), "{name}");
        configure(&mut cpu);
        cpu.set_pc(CODE);
        run_until(&mut cpu, stop, name);
        // A store to the page has discarded the code.
        assert!(has_page(&cpu), "{name}: second run");
    }
}

/// Several locations at once: in one page, in pages that have the same entry of the TLB,
/// at the same offset of two pages, and through two mappings of one page.
#[test]
fn sequences_for_several_locations_have_a_monitor_each() {
    // ldxr x9, [x6]; ldr x5, [x2]; add x9, x9, #3; stxr w11, x9, [x6]
    let second = [0xc85f_7cc9, LDR_X5, 0x9100_0d29, 0xc80b_7cc9];
    let mut body = vec![LDXR_X9, LDR_X5, ADD_X12_X9, STXR_X12, CLREX];
    body.extend(second);
    let program = repeated(&body);
    for (name, first, second) in [
        ("one granule", ADDRESS, ADDRESS + 8),
        ("one page", ADDRESS, ADDRESS + 0x200),
        ("one entry", ADDRESS, OTHER_DATA + 0x140),
        ("one offset", ADDRESS, KERNEL_DATA + 0x80),
        ("one location", ALIAS + 0x80, ALIAS + 0x80),
    ] {
        let configure = |cpu: &mut AArch64Cpu| {
            configure_with_peer(cpu);
            cpu.set_x(1, first);
            cpu.set_x(2, STACK);
            cpu.set_x(6, second);
        };
        let cpu = compare(name, Setup::at(1), &program, configure);
        assert_eq!(cpu.get_x(13), 0, "{name}: failed stores");
    }
}

/// The store-exclusive has another address than the load-exclusive, or its page.
#[test]
fn a_store_exclusive_compares_the_address() {
    // stxr w11, x12, [x6]
    let program = repeated_after_opening(&[LDXR_X9, LDR_X5, ADD_X12_X9, 0xc80b_7ccc]);
    for (name, address) in [
        ("same granule", ADDRESS + 8),
        ("same page", ADDRESS + GRANULE),
        ("same offset", OTHER_DATA + 0x80),
    ] {
        let configure = |cpu: &mut AArch64Cpu| {
            configure_with_peer(cpu);
            cpu.set_x(6, address);
        };
        let cpu = compare(name, Setup::at(1), &program, configure);
        assert_eq!(cpu.get_x(13), ROUNDS, "{name}: failed stores");
    }
}

/// Many ordinary stores to the page, each of which has to be reported, close its granules
/// and admit direct stores again.
#[test]
fn a_page_with_many_other_stores_has_no_open_granule() {
    const STORES: u64 = 1000;
    let sequence = [LDXR_X9, LDR_X5, ADD_X12_X9, STXR_X12];
    // str x10, [x6]; subs x3, x3, #1; b.ne .-8
    let program = [&sequence[..], &[0xf900_00ca, 0xf100_0463, 0x54ff_ffc1]].concat();
    let mut cpu = Setup::at(1).cpu(&program, true);
    let peer = add_peer(&mut cpu);
    configure(&mut cpu);
    for _ in 0..4 {
        cpu.set_pc(CODE);
        cpu.set_x(3, 1);
        cpu.set_x(6, KERNEL_DATA);
        run_until(&mut cpu, CODE + 4 * program.len() as u64, "sequence");
    }
    assert!(peer.is_open(ADDRESS), "after the sequence");
    cpu.set_pc(CODE + 16);
    cpu.set_x(3, STORES);
    cpu.set_x(6, ADDRESS + 0x200);
    run_until(&mut cpu, CODE + 4 * program.len() as u64, "stores");
    assert!(!peer.is_open(ADDRESS), "after the stores");
    let direct = cpu.jit.fast_tlb.native_address(1, ADDRESS, true);
    assert!(direct.is_some(), "entry for stores");
}

/// Prints the time for a sequence if `RAX_A64_EXCLUSIVE_ROUNDS` says how often to run it.
/// The numbers need a build with optimization.
#[test]
fn nanoseconds_for_a_sequence() {
    let Ok(rounds) = std::env::var("RAX_A64_EXCLUSIVE_ROUNDS") else {
        return;
    };
    let rounds: u64 = rounds.parse().unwrap();
    let sequences: [(&str, &[u32]); 3] = [
        ("nothing in between", &[]),
        ("a load in between", &[LDR_X5]),
        ("a store in between", &[0xf900_004a]), // str x10, [x2]
    ];
    for (name, between) in sequences {
        let program = repeated(&[&[LDXR_X9], between, &[ADD_X12_X9, STXR_X12]].concat());
        let end = CODE + 4 * program.len() as u64;
        let mut cpu = Setup::at(1).cpu(&program, true);
        configure_with_peer(&mut cpu);
        cpu.set_x(2, OTHER_DATA);
        // It reads the clock at every return of native code.
        cpu.jit.stats = None;
        for count in [rounds / 10, rounds] {
            cpu.set_pc(CODE);
            cpu.set_x(3, count);
            let start = std::time::Instant::now();
            while cpu.get_pc() != end {
                cpu.step_system_accelerated(1 << 16).0.unwrap();
            }
            let time = start.elapsed().as_secs_f64() * 1e9 / count as f64;
            if count == rounds {
                println!("{name}: {time:.2} ns");
            }
        }
        assert_eq!(cpu.get_x(13), 0, "{name}: failed stores");
    }
}
