//! Accesses that native code performs without the runtime: in every region, on
//! both sides of the program, and in shared RAM while nobody observes it.

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

use rax_memory::reservations::{MemoryDomain, Monitor};
use rax_state::ebpf::{MM_BYTECODE_START, MM_HEAP_START, MM_INPUT_START};
use vm_memory::{Bytes, GuestAddress, GuestMemoryMmap};

use super::*;
use crate::memory::smir::{SbpfMemoryMapping, SbpfMemoryRegion};

const MOV64_IMM: u8 = 0xb7;
const ADD64_IMM: u8 = 0x07;
const ADD64_REG: u8 = 0x0f;
const JEQ_IMM: u8 = 0x15;
const LDXDW: u8 = 0x79;
const STXDW: u8 = 0x7b;
const ATOMIC64: u8 = 0xdb;
const CALL: u8 = 0x85;
const EXIT: u8 = 0x95;

/// Address of the program in the middle of its memory.
const TEXT: u64 = 0x2000;

/// Store `r6`, add to it atomically where the dialect can, and load it through
/// each of `r1` to `r5` and in the frame. `r0` is the sum of the loads.
fn touch_everything(atomics: bool) -> Vec<u8> {
    let mut program = vec![le(MOV64_IMM, 0, 0, 0, 0)];
    let pointers = (1..=5).map(|base| (base, 0));
    for (base, offset) in pointers.chain([(10, -8), (10, -4096)]) {
        program.push(le(STXDW, base, 6, offset, 0));
        if atomics {
            program.push(le(ATOMIC64, base, 6, offset, 0));
        }
        program.push(le(LDXDW, 7, base, offset, 0));
        program.push(le(ADD64_REG, 0, 7, 0, 0));
    }
    program.push(le(EXIT, 0, 0, 0, 0));
    program.concat()
}

/// Run a program at `text` twice with the addresses in `r1` to `r5` and the
/// frame pointer. Every access has to stay in native code.
fn assert_direct(
    config: &EbpfConfig,
    memory: &mut dyn EbpfMemory,
    text: u64,
    (addresses, frame): ([u64; 5], u64),
    r0: u64,
) {
    let mut jit = EbpfJit::new(EAGER);
    for _ in 0..2 {
        let mut cpu = EbpfCpu::new(config.clone());
        cpu.regs.pc = text;
        cpu.regs.r[1..6].copy_from_slice(&addresses);
        cpu.regs.r[6] = 1;
        cpu.regs.r[10] = frame;
        assert_eq!(jit.run(&mut cpu, memory), EbpfExit::Exit { r0 });
    }
    let stats = jit.stats();
    assert_eq!(stats.runtime_accesses, 0, "{stats:?}");
    assert_eq!(stats.interpreted_instructions, 0, "{stats:?}");
    assert_eq!(stats.activations, 2, "{stats:?}");
}

#[test]
fn both_sides_of_the_program_are_accessed_directly() {
    let program = touch_everything(true);
    let after = TEXT + program.len() as u64;
    let config = EbpfConfig::default();
    let addresses = [0, TEXT - 8, after, 0x5000, 0x7ff8];
    // The frame can be on either side as well.
    for frame in [TEXT, 0x1800, after + 4096, 0x8000] {
        let mut memory = FlatMemory::new(0x8000);
        memory.load(TEXT as usize, &program);
        assert_direct(&config, &mut memory, TEXT, (addresses, frame), 7 * 2);

        let ranges = [(GuestAddress(0), 0x8000)];
        let mut memory = GuestMemoryMmap::from_ranges(&ranges).unwrap();
        memory.write_slice(&program, GuestAddress(TEXT)).unwrap();
        assert_direct(&config, &mut memory, TEXT, (addresses, frame), 7 * 2);
    }
}

#[test]
fn every_region_is_accessed_directly() {
    let program = touch_everything(true);
    let ranges = [(0, 0x4000), (0x1_0000, 0x8000), (0x2_0000, 0x1000)];
    let ranges = ranges.map(|(start, len)| (GuestAddress(start), len));
    let addresses = [0x800, 0x3ff8, 0x1_0000, 0x1_7ff8, 0x2_0ff8];
    for frame in [0x4000, 0x1_4000, 0x2_1000] {
        let mut memory = GuestMemoryMmap::from_ranges(&ranges).unwrap();
        memory.write_slice(&program, GuestAddress(TEXT)).unwrap();
        let config = EbpfConfig::default();
        assert_direct(&config, &mut memory, TEXT, (addresses, frame), 7 * 2);
    }

    // Each account of a transaction is a region of its own.
    let program = touch_everything(false);
    let mut regions = vec![
        SbpfMemoryRegion::new_readonly(MM_BYTECODE_START, program),
        SbpfMemoryRegion::new_writable(MM_STACK_START, vec![0; 0x4000]),
        SbpfMemoryRegion::new_writable(MM_HEAP_START, vec![0; 0x100]),
    ];
    for account in 0..4 {
        let address = MM_INPUT_START + account * 0x1000;
        regions.push(SbpfMemoryRegion::new_writable(address, vec![0; 0x80]));
    }
    let mut memory = SbpfMemoryMapping::with_regions(regions);
    let input = |offset| MM_INPUT_START + offset;
    let addresses = [
        MM_HEAP_START,
        input(0x78),
        input(0x1000),
        input(0x2078),
        input(0x3000),
    ];
    let config = EbpfConfig::solana(SbpfVersion::V3);
    let text = MM_BYTECODE_START;
    for frame in [MM_STACK_START + 0x1000, MM_STACK_START + 0x4000] {
        assert_direct(&config, &mut memory, text, (addresses, frame), 7);
    }
}

#[test]
fn regions_beyond_the_table_use_the_runtime() {
    const REGIONS: u64 = 20;
    // r0 = sum of a load through each of the addresses in the first region.
    let mut program = vec![le(MOV64_IMM, 0, 0, 0, 0), le(MOV64_IMM, 1, 0, 0, 0)];
    for index in 0..REGIONS as i16 {
        program.push(le(LDXDW, 2, 1, 8 * index, 0));
        program.push(le(LDXDW, 3, 2, 0, 0));
        program.push(le(ADD64_REG, 0, 3, 0, 0));
    }
    program.push(le(EXIT, 0, 0, 0, 0));
    // The first region is the largest one.
    let region = |index| (index * 0x10_0000, (1 + REGIONS - index) as usize * 0x4000);
    let ranges: Vec<_> = (0..REGIONS)
        .map(region)
        .map(|(start, len)| (GuestAddress(start), len))
        .collect();
    let mut memory = GuestMemoryMmap::from_ranges(&ranges).unwrap();
    memory
        .write_slice(&program.concat(), GuestAddress(TEXT))
        .unwrap();
    for index in 0..REGIONS {
        let (start, len) = region(index);
        let last = start + len as u64 - 8;
        memory.write_obj(last, GuestAddress(8 * index)).unwrap();
        memory.write_obj(1u64 << index, GuestAddress(last)).unwrap();
    }
    let mut jit = EbpfJit::new(EAGER);
    let mut cpu = EbpfCpu::rfc9669();
    cpu.regs.pc = TEXT;
    let exit = jit.run(&mut cpu, &mut memory);
    let r0 = (1 << REGIONS) - 1;
    assert_eq!(exit, EbpfExit::Exit { r0 });
    let rows = rax_smir::abi::ebpf::REGION_ROWS as u64;
    assert_eq!(jit.stats().runtime_accesses, REGIONS - rows);
}

/// Count up at the address in `r1` until the word at `r2` is not zero.
fn count_until_stopped() -> Vec<u8> {
    [
        le(MOV64_IMM, 3, 0, 0, 0),
        le(ADD64_IMM, 3, 0, 0, 1),
        le(STXDW, 1, 3, 0, 0),
        le(LDXDW, 4, 2, 0, 0),
        le(JEQ_IMM, 4, 0, -4, 0),
        le(EXIT, 0, 0, 0, 0),
    ]
    .concat()
}

/// Wait until the counter at `address` has gone up by at least `steps`.
fn wait_for_progress(memory: &GuestMemoryMmap, address: GuestAddress, steps: u64) {
    let count = || memory.load::<u64>(address, Ordering::Acquire).unwrap();
    let start = count();
    while count() < start + steps {
        std::hint::spin_loop();
    }
}

#[test]
fn a_monitor_sees_every_store_after_its_registration() {
    const COUNTER: GuestAddress = GuestAddress(0x4000);
    const STOP: GuestAddress = GuestAddress(0x5000);
    for round in 0..20 {
        let ranges = [(GuestAddress(0), 0x8000)];
        let memory = GuestMemoryMmap::from_ranges(&ranges).unwrap();
        memory
            .write_slice(&count_until_stopped(), GuestAddress(TEXT))
            .unwrap();
        let mut guest = memory.clone();
        std::thread::scope(|scope| {
            let runner = scope.spawn(move || {
                let mut cpu = EbpfCpu::rfc9669();
                cpu.regs.pc = TEXT;
                cpu.regs.r[1] = COUNTER.0;
                cpu.regs.r[2] = STOP.0;
                let mut jit = EbpfJit::new(EAGER);
                let exit = jit.run(&mut cpu, &mut guest);
                assert_eq!(exit, EbpfExit::Exit { r0: 0 });
                *jit.stats()
            });
            // Register at different points of an activation.
            wait_for_progress(&memory, COUNTER, 1 + round * 1000);
            let monitor = MemoryDomain::for_memory(&memory).register();
            let read = monitor.read_exclusive(&memory, COUNTER.0, 8);
            // The second store starts after the notification of the first.
            wait_for_progress(&memory, COUNTER, 2);
            let reserved = monitor.check(COUNTER.0, 8);
            memory.store(1u64, STOP, Ordering::Release).unwrap();
            let stats = runner.join().unwrap();
            assert!(read.is_ok());
            assert!(!reserved, "a store went unnoticed in round {round}");
            // Before the registration, the stores were direct.
            let stores = (stats.native_instructions + stats.interpreted_instructions) / 4;
            assert!(stats.runtime_accesses < stores, "{stats:?}");
        });
    }
}

#[test]
fn a_helper_can_start_to_observe_stores() {
    const WATCHED: u64 = 0x4000;
    // Store, let a helper reserve the word, store, let a helper look.
    let program = [
        le(STXDW, 6, 6, 0, 0),
        le(CALL, 0, 0, 0, 1),
        le(STXDW, 6, 6, 8, 0),
        le(CALL, 0, 0, 0, 2),
        le(STXDW, 6, 6, 0, 0),
        le(CALL, 0, 0, 0, 2),
        le(EXIT, 0, 0, 0, 0),
    ]
    .concat();
    let ranges = [(GuestAddress(0), 0x8000)];
    let mut memory = GuestMemoryMmap::from_ranges(&ranges).unwrap();
    memory.write_slice(&program, GuestAddress(TEXT)).unwrap();
    let monitor: Arc<Mutex<Option<Monitor>>> = Arc::default();
    let seen = Arc::new(AtomicU64::new(0));
    let mut cpu = EbpfCpu::rfc9669();
    cpu.regs.pc = TEXT;
    cpu.regs.r[6] = WATCHED;
    {
        let monitor = monitor.clone();
        let memory = memory.clone();
        cpu.register_syscall(1, move |_, _| {
            let domain = MemoryDomain::for_memory(&memory);
            let registered = domain.register_exact();
            registered.mark(WATCHED, 8);
            *monitor.lock().unwrap() = Some(registered);
            Ok(0)
        });
    }
    {
        let seen = seen.clone();
        cpu.register_syscall(2, move |_, _| {
            let monitor = monitor.lock().unwrap();
            let reserved = monitor.as_ref().unwrap().get().is_some();
            let earlier = seen.load(Ordering::Relaxed);
            seen.store(earlier << 1 | u64::from(reserved), Ordering::Relaxed);
            Ok(0)
        });
    }
    let mut jit = EbpfJit::new(EAGER);
    let exit = jit.run(&mut cpu, &mut memory);
    assert_eq!(exit, EbpfExit::Exit { r0: 0 });
    // Only the last store touches the reservation.
    assert_eq!(seen.load(Ordering::Relaxed), 0b10);
    let stats = jit.stats();
    assert_eq!(stats.interpreted_instructions, 0, "{stats:?}");
    assert_eq!(stats.runtime_accesses, 2, "{stats:?}");
}

#[test]
fn one_engine_keeps_its_code_for_equal_programs() {
    const KEY: u32 = 0x1000;
    let program = [
        le(CALL, 0, 0, 0, KEY as i32),
        le(STXDW, 1, 0, 0, 0),
        le(EXIT, 0, 0, 0, 0),
        le(MOV64_IMM, 0, 0, 0, 7),
        le(EXIT, 0, 0, 0, 0),
    ]
    .concat();
    let mut jit = EbpfJit::new(EAGER);
    let mut run = |memory: &mut dyn EbpfMemory, address: u64| {
        // Another CPU with the same function each time.
        let mut cpu = EbpfCpu::solana(SbpfVersion::V0);
        cpu.register_function(KEY, TEXT + 24);
        cpu.regs.pc = TEXT;
        cpu.regs.r[1] = address;
        assert_eq!(jit.run(&mut cpu, memory), EbpfExit::Exit { r0: 7 });
        *jit.stats()
    };
    let ranges = [(GuestAddress(0), 0x8000)];
    let new_shared = || {
        let memory = GuestMemoryMmap::from_ranges(&ranges).unwrap();
        memory.write_slice(&program, GuestAddress(TEXT)).unwrap();
        memory
    };
    let new_flat = |bytes| {
        let mut memory = FlatMemory::new(bytes);
        memory.load(TEXT as usize, &program);
        memory
    };
    let (mut first, mut second) = (new_shared(), new_shared());
    let (mut third, mut fourth) = (new_flat(0x8000), new_flat(0x1_0000));
    let memories: [&mut dyn EbpfMemory; 4] = [&mut first, &mut second, &mut third, &mut fourth];
    let mut stats = EbpfJitStats::default();
    for (memory, address) in memories.into_iter().zip([0x4000, 0x5000, 0x6000, 0xfff8]) {
        for _ in 0..2 {
            stats = run(memory, address);
        }
        let little = Endian::Little;
        let width = rax_model_ebpf::decode::EbpfMemWidth::B8;
        assert_eq!(memory.load(address, width, false, little), Ok(7));
    }
    let changes = (stats.compilations, stats.invalidations);
    assert_eq!(changes, (1, 0), "{stats:?}");
    assert_eq!(stats.runtime_accesses, 0, "{stats:?}");
}
