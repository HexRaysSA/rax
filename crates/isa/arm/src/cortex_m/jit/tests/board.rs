//! Memory with a device whose reads have side effects, and with RAM that starts
//! and ends inside pages and reaches the end of the address space.
//!
//! The device logs every access, so that a repeated or a missing one shows even
//! if the registers agree.

use std::sync::{Arc, Mutex};

use rax_model_arm::common::memory::{ExclusiveMonitor, MemResult, MemoryError, MmioHandler};

use super::encodings::{Encoding, VARIANTS, narrow_encodings, wide_operations};
use super::stress::{Generator, budget, restart, run_with_interrupts, set_devices};
use super::*;
use crate::cortex_m::execute::Fault;
use crate::cortex_m::jit::kind::Kind;

/// The device follows the RAM at address 0.
const DEVICE: u32 = MEMORY_SIZE as u32;
const DEVICE_SIZE: u32 = 0x100;
/// The offsets from which the device refuses reads and all accesses.
const NO_READS: u32 = 0xE0;
const NO_ACCESSES: u32 = 0xF0;
/// RAM with one whole page between two incomplete ones.
const MIDDLE: u32 = 0x2000_0400;
const MIDDLE_SIZE: usize = 0x2000;
/// RAM up to the last address, whose first page is incomplete.
const TOP: u32 = 0xFFFF_E800;
const TOP_SIZE: usize = 0x1800;

/// An access of the device: offset, size and the written bytes.
type Access = (u32, usize, Option<Vec<u8>>);
type Log = Arc<Mutex<Vec<Access>>>;

#[derive(Debug)]
struct Board {
    ram: [FlatMemory; 3],
    log: Log,
    monitor: ExclusiveMonitor,
}

impl Board {
    fn new(log: &Log) -> Self {
        Board {
            ram: [
                FlatMemory::new(0, MEMORY_SIZE),
                FlatMemory::new(MIDDLE.into(), MIDDLE_SIZE),
                FlatMemory::new(TOP.into(), TOP_SIZE),
            ],
            log: Arc::clone(log),
            monitor: ExclusiveMonitor::new(),
        }
    }

    /// Logs an access and returns how many came before it. `None` if it is
    /// not inside the device or refused.
    fn access(&self, address: u64, size: usize, written: Option<&[u8]>) -> Option<usize> {
        let offset = address.checked_sub(DEVICE.into())?;
        if offset + size as u64 > DEVICE_SIZE.into() {
            return None;
        }
        let offset = offset as u32;
        let mut log = self.log.lock().unwrap();
        log.push((offset, size, written.map(<[u8]>::to_vec)));
        let limit = if written.is_some() {
            NO_ACCESSES
        } else {
            NO_READS
        };
        (offset < limit).then(|| log.len() - 1)
    }
}

impl ArmMemory for Board {
    fn read(&self, address: u64, bytes: &mut [u8]) -> MemResult<()> {
        if self.ram.iter().any(|ram| ram.read(address, bytes).is_ok()) {
            return Ok(());
        }
        let size = bytes.len();
        let Some(before) = self.access(address, size, None) else {
            return Err(MemoryError::OutOfBounds {
                addr: address,
                size,
            });
        };
        // Every read gives another value. Some are returns from exceptions, for
        // which native code gives up a PC load after the access.
        let value = match before % 4 {
            0 => 0xFFFF_FFF1 | (before as u32 & 4) << 1,
            _ => (before as u32).wrapping_mul(0x9E37_79B9) | 0x80,
        };
        for (byte, value) in bytes.iter_mut().zip(value.to_le_bytes().iter().cycle()) {
            *byte = *value;
        }
        Ok(())
    }

    fn write(&mut self, address: u64, bytes: &[u8]) -> MemResult<()> {
        let mut banks = self.ram.iter_mut();
        if banks.any(|ram| ram.write(address, bytes).is_ok())
            || self.access(address, bytes.len(), Some(bytes)).is_some()
        {
            return Ok(());
        }
        Err(MemoryError::OutOfBounds {
            addr: address,
            size: bytes.len(),
        })
    }

    fn mark_exclusive(&mut self, address: u64, size: u8) {
        self.monitor.mark_exclusive(address, size, 0);
    }

    fn check_exclusive(&mut self, address: u64, size: u8) -> bool {
        self.monitor.check_and_clear(address, size, 0)
    }

    fn clear_exclusive(&mut self) {
        self.monitor.clear();
    }

    fn jit_ram_snapshot(&self, address: u64, bytes: &mut [u8]) -> bool {
        self.ram
            .iter()
            .any(|ram| ram.jit_ram_snapshot(address, bytes))
    }

    fn jit_ram_page_host_ptr(&self, page: u64, write: bool) -> Option<*mut u8> {
        self.ram
            .iter()
            .find_map(|ram| ram.jit_ram_page_host_ptr(page, write))
    }

    fn register_mmio(&mut self, _base: u64, _size: u64, _handler: Box<dyn MmioHandler>) {}

    fn unregister_mmio(&mut self, _base: u64) {}
}

/// Two processors, each on its own board.
struct Boards {
    pair: Pair,
    logs: [Log; 2],
}

impl Boards {
    fn new(variant: CortexMVariant) -> Self {
        let logs = [Log::default(), Log::default()];
        let [native, interpreted] = logs
            .each_ref()
            .map(|log| new_cpu_with(variant, Board::new(log)));
        Boards {
            pair: Pair::of(native, interpreted),
            logs,
        }
    }

    /// Fills the RAM that [`Pair::prepare`] does not know.
    fn fill(&mut self, random: &mut Random) {
        for (base, size) in [(MIDDLE, MIDDLE_SIZE), (TOP, TOP_SIZE)] {
            let bytes: Vec<u8> = (0..size / 4)
                .flat_map(|_| word(random).to_le_bytes())
                .collect();
            self.pair
                .both(|cpu| cpu.memory_mut().write(base.into(), &bytes).unwrap());
        }
    }

    /// Compares the devices and the RAM that [`Pair::compare`] does not know.
    #[track_caller]
    fn compare(&self, context: impl Fn() -> String) {
        let [native, interpreted] = self.logs.each_ref().map(|log| log.lock().unwrap());
        assert_eq!(
            *native,
            *interpreted,
            "accesses of the device (native left) {}",
            context()
        );
        for (base, size) in [(MIDDLE, MIDDLE_SIZE), (TOP, TOP_SIZE)] {
            let [native, interpreted] = [&self.pair.native, &self.pair.interpreted].map(|cpu| {
                let mut bytes = vec![0; size];
                cpu.memory().read(base.into(), &mut bytes).unwrap();
                bytes
            });
            let difference = (0..size).find(|&index| native[index] != interpreted[index]);
            assert_eq!(difference, None, "RAM behind {base:#x} {}", context());
        }
    }

    /// Sends some registers to the boundaries of the RAM and the device.
    fn aim(&mut self, random: &mut Random, one_in: u32) {
        for register in 0..15 {
            if random.below(one_in) == 0 {
                // The stack pointer is a multiple of 4.
                let mask = if register == 13 { !3 } else { !0 };
                let value = address(random) & mask;
                self.pair.set(register, value);
            }
        }
    }
}

/// A value in memory: random, a return from an exception, or a function.
fn word(random: &mut Random) -> u32 {
    match random.below(8) {
        0 => 0xFFFF_FFE1 | random.below(4) << 2 | 0x10,
        1 => CODE | 1,
        _ => random.next(),
    }
}

/// An address close to one where the kind of memory changes.
fn address(random: &mut Random) -> u32 {
    const EDGES: [u32; 11] = [
        0,
        DEVICE,
        DEVICE + 0x40,
        DEVICE + NO_READS,
        DEVICE + NO_ACCESSES,
        DEVICE + DEVICE_SIZE,
        MIDDLE,
        0x2000_1000,
        0x2000_2000,
        MIDDLE + MIDDLE_SIZE as u32,
        TOP,
    ];
    let edge = EDGES[random.below(11) as usize];
    let distance = random.below(0x50);
    let mask = [!0, !3, !3, !7][random.below(4) as usize];
    edge.wrapping_add(distance).wrapping_sub(0x28) & mask
}

fn accesses_memory(kind: &Kind) -> bool {
    matches!(
        kind,
        Kind::Load { .. }
            | Kind::Store { .. }
            | Kind::LoadPc { .. }
            | Kind::LoadDual { .. }
            | Kind::StoreDual { .. }
            | Kind::LoadMulti { .. }
            | Kind::StoreMulti { .. }
            | Kind::LoadExclusive { .. }
            | Kind::StoreExclusive { .. }
            | Kind::TableBranch { .. }
    )
}

/// Every form of access, at every kind of boundary and in every mode.
#[test]
fn accesses_reach_the_device_once() {
    const SAMPLES: u32 = 2500;
    const ROUNDS: u64 = 10;
    let mut random = Random::new(0xB0A2D);
    let mut accesses = 0;
    let mut unchanged_rounds = 0;
    for variant in [CortexMVariant::CortexM0, CortexMVariant::CortexM4] {
        let of_memory = |encoding: &Encoding| accesses_memory(&encoding.kind(CODE, 0, variant));
        let narrow: Vec<_> = narrow_encodings().filter(of_memory).collect();
        let wide: Vec<_> = wide_operations().filter(of_memory).collect();
        let mut boards = Boards::new(variant);
        boards.pair.prepare(&mut random, &[]);
        boards.fill(&mut random);
        for sample in 0..SAMPLES {
            let from = if wide.is_empty() || sample % 3 == 0 {
                &narrow
            } else {
                &wide
            };
            let encoding = from[random.below(from.len() as u32) as usize];
            let mut code = vec![0x3001];
            code.extend(encoding.halfwords());
            code.extend([0x3101, BKPT]);
            boards.pair.code(CODE, &code);
            compile_eagerly(&mut boards.pair.native);
            boards.pair.native.jit.as_mut().unwrap().verify = sample % 8 == 0;
            let first_generation = boards.pair.native.code.generation();
            for round in 1..=ROUNDS {
                boards.pair.randomize(&mut random);
                boards.aim(&mut random, 2);
                let traps = random.below(2) == 0;
                boards.pair.both(|cpu| set_traps(cpu, traps, false));
                boards.pair.enter(CODE, 0);
                let kind = encoding.kind(CODE + 2, 0, variant);
                let context = || format!("{encoding:x?} {kind:?}, traps {traps}");
                boards.pair.run_described(4, context);
                boards.compare(context);
                boards.pair.both(|cpu| cpu.sleeping = false);

                // Each run starts a generation, and so does a store to compiled
                // code. An address whose code has changed is compiled again when
                // it is used for the second time.
                let native = &mut boards.pair.native;
                if native.code.generation() == first_generation + round {
                    unchanged_rounds += 1;
                } else {
                    native.jit.as_mut().unwrap().stats.cold = 0;
                }
                let counts = stats(native);
                let without_native_code = (counts.failed, counts.interpreted, counts.cold);
                assert_eq!(
                    without_native_code,
                    (0, 0, 0),
                    "{} at {:#x}",
                    context(),
                    native.pc
                );
            }
        }
        accesses += boards.logs[0].lock().unwrap().len();
    }
    println!("{accesses} accesses of the device, {unchanged_rounds} rounds without changed code");
    assert!(accesses > 5000);
    assert!(unchanged_rounds > 2 * u64::from(SAMPLES) * ROUNDS * 9 / 10);
}

/// Random programs whose registers often point to the device.
#[test]
fn programs_reach_the_device_once() {
    const PROGRAMS: u32 = 40;
    let mut random = Random::new(0xB0A2D_5EED);
    for variant in VARIANTS {
        let mut generator = Generator::new(variant, &mut random);
        let mut boards = Boards::new(variant);
        let mut native = 0;
        for number in 0..PROGRAMS {
            let program = generator.program(&mut random);
            boards.pair.prepare(&mut random, &[]);
            boards.fill(&mut random);
            for (address, code) in &program {
                boards.pair.code(*address, code);
            }
            set_devices(&mut boards.pair, &mut random);
            let jit = boards.pair.native.jit.as_mut().unwrap();
            let arrivals = random.below(4);
            jit.hot_arrivals = arrivals;
            jit.verify = random.below(4) == 0;
            boards.pair.enter(CODE, 0);
            for round in 0..40 {
                boards.aim(&mut random, 4);
                let limit = budget(&mut random);
                let context = || {
                    format!("{variant:?} program {number}, round {round} of {limit}: {program:x?}")
                };
                let stopped = if number % 2 == 0 {
                    let result = run_with_interrupts(&mut boards.pair, limit, &context());
                    !result.contains("MaxInstructions") && !result.contains("ExceptionTaken")
                } else {
                    boards.pair.run_described(limit, context).stop.is_some()
                };
                boards.compare(context);
                if stopped {
                    restart(&mut boards.pair, &mut random);
                }
            }
            let counts = stats(&boards.pair.native);
            native += counts.native;
            assert_eq!((counts.failed, counts.interpreted), (0, 0), "{program:x?}");
            assert!(arrivals != 0 || counts.cold == 0, "{program:x?}");
            compile_eagerly(&mut boards.pair.native);
            boards.pair.native.jit.as_mut().unwrap().stats = Stats::default();
        }
        let accesses = boards.logs[0].lock().unwrap().len();
        println!("{variant:?}: {native} native instructions, {accesses} accesses of the device");
        assert!(native > u64::from(PROGRAMS) * 200);
        assert!(accesses > 100);
    }
}

/// Code that ends at the last address or continues at address 0.
#[test]
fn code_reaches_the_end_of_the_address_space() {
    let endings: [&[u16]; 6] = [
        // adds r1, #1, behind which address 0 follows
        &[0x3101],
        // the first half of a 32-bit instruction
        &[0xF101],
        // bne loop
        &[0xD1FB],
        // ldr r2, [pc, #8] behind the last address
        &[0x4A02, 0x3101],
        // itt ne; addne r1, #1; the block ends behind the last address
        &[0xBF1C, 0x3101],
        // bl loop, whose return address is 0
        &[0xF7FF, 0xFFFB],
    ];
    for ending in endings {
        // loop: adds r0, #1; cmp r0, #40; nop
        let mut code = vec![0x3001, 0x2828, NOP];
        code.extend(ending);
        let start = 0u32.wrapping_sub(2 * code.len() as u32);
        for limit in [1, 3, 1000] {
            let mut boards = Boards::new(CortexMVariant::CortexM4);
            boards.pair.code(start, &code);
            // adds r3, #1; bkpt, instead of the first vector
            boards.pair.code(0, &[0x3301, BKPT]);
            boards.pair.enter(start, 0);
            let context = || format!("{ending:x?} in runs of {limit}");
            for _ in 0..1000 {
                if boards.pair.run_described(limit, context).stop.is_some() {
                    break;
                }
            }
            boards.compare(context);
            let counts = stats(&boards.pair.native);
            assert!(counts.native > 0, "{}", context());
            // Only the last word of the address space is interpreted.
            assert_eq!(counts.cold, 0, "{}", context());
        }
    }
}

/// Code on both sides of the start of a page changes itself with every kind of
/// store. The RAM in front of that page is not a whole page.
#[test]
fn stores_change_code_in_neighboring_pages() {
    const PAGE: u32 = 0x2000_1000;
    let stores: [&[u16]; 6] = [
        &[0x700B],         // strb r3, [r1]
        &[0x800B],         // strh r3, [r1]
        &[0x600B],         // str r3, [r1]
        &[0xE9C1, 0x3400], // strd r3, r4, [r1]
        &[0xE881, 0x0018], // stmia.w r1, {r3, r4}
        &[0xE881, 0x0418], // stmia.w r1, {r3, r4, r10}
    ];
    let mut random = Random::new(0x5E1F);
    for store in stores {
        for before in (0..40).step_by(4) {
            let mut code = vec![0x3001]; // loop: adds r0, #1
            code.extend(store);
            while code.len() < 16 {
                code.push(0x3601); // adds r6, #1
            }
            code.extend([0x2814, 0xD1ED, BKPT]); // cmp r0, #20; bne loop
            let start = PAGE - before;
            let mut boards = Boards::new(CortexMVariant::CortexM4);
            boards.pair.code(start, &code);
            boards.pair.set(0, 0);
            // adds r6, #n; adds r7, #n, and so on.
            boards.pair.set(3, 0x3701_3602);
            boards.pair.set(4, 0x3603_3702);
            boards.pair.set(10, 0x3704_3604);
            let context = || format!("{store:x?} {before} bytes in front of the page");
            boards.pair.enter(start, 0);
            while boards.pair.run_described(7, context).stop.is_none() {
                // Behind the store, aligned for STRD and STM, and in front of the
                // comparison.
                let target = start + 6 + 2 * random.below(6);
                boards.pair.set(1, (target + 3) & !3);
            }
            boards.compare(context);
            assert_eq!(boards.pair.native.regs[0], 20, "{}", context());
        }
    }
}

/// The device refuses some of its accesses. Each is made once and reported.
#[test]
fn refused_device_accesses_are_reported_once() {
    // ldr r0, [r1]; ldrsb.w r0, [r1]; ldrd r2, r3, [r1]; ldmia.w r1, {r2, r3, r4};
    // str r0, [r1]; strd r2, r3, [r1]; stmia.w r1, {r2, r3, r4}
    let accesses: [&[u16]; 7] = [
        &[0x6808],
        &[0xF991, 0x0000],
        &[0xE9D1, 0x2300],
        &[0xE891, 0x001C],
        &[0x6008],
        &[0xE9C1, 0x2300],
        &[0xE881, 0x001C],
    ];
    for access in accesses {
        for (offset, verify) in [
            (NO_READS - 4, false),
            (NO_READS, false),
            (NO_ACCESSES - 4, false),
            (NO_ACCESSES, false),
            (NO_ACCESSES, true),
            (0u32.wrapping_sub(8), false),
        ] {
            let mut code = vec![0x3501];
            code.extend(access);
            code.extend([0x3501, BKPT]);
            let mut boards = Boards::new(CortexMVariant::CortexM4);
            boards.pair.native.jit.as_mut().unwrap().verify = verify;
            boards.pair.code(CODE, &code);
            boards.pair.set(1, DEVICE.wrapping_add(offset));
            let context = || format!("{access:x?} at offset {offset:#x}");
            let stop = boards.pair.run_described(10, context).stop.unwrap();
            boards.compare(context);
            if let Err(fault) = stop.result {
                assert!(matches!(fault, Fault::Bus { .. }), "{fault:?}");
                assert_eq!(boards.pair.native.regs[5], 1);
            }
        }
    }
}
