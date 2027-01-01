//! Drivers whose accesses of a device stay in native code.

use std::sync::atomic::{AtomicU32, Ordering};
use std::time::Instant;

use rax_model_arm::common::cpu::CpuExit;
use rax_model_arm::common::memory::{MemResult, MemoryError, MmioHandler};

use super::*;
use crate::cortex_m::execute::Fault;

/// The device follows the RAM.
const DEVICE: u32 = MEMORY_SIZE as u32;
const DEVICE_SIZE: u32 = 0x40;
/// More RAM follows the device.
const UPPER: u32 = DEVICE + DEVICE_SIZE;
const UPPER_SIZE: usize = 0x100;

/// RAM and a device whose loads give different values.
#[derive(Debug)]
struct Registers {
    ram: FlatMemory,
    upper: FlatMemory,
    state: AtomicU32,
}

impl Registers {
    /// The state after an access, or an error outside the device.
    fn access(&self, address: u64, size: usize, value: u32) -> MemResult<u32> {
        let offset = address.wrapping_sub(DEVICE.into());
        if offset + size as u64 > DEVICE_SIZE.into() {
            return Err(MemoryError::OutOfBounds {
                addr: address,
                size,
            });
        }
        let state = self.state.load(Ordering::Relaxed);
        let next = state
            .wrapping_mul(0x9E37_79B1)
            .wrapping_add(value ^ offset as u32 ^ (size as u32) << 8);
        self.state.store(next, Ordering::Relaxed);
        Ok(next)
    }
}

impl ArmMemory for Registers {
    fn read(&self, address: u64, bytes: &mut [u8]) -> MemResult<()> {
        if address < DEVICE.into() {
            return self.ram.read(address, bytes);
        }
        if address >= UPPER.into() {
            return self.upper.read(address, bytes);
        }
        let value = self.access(address, bytes.len(), 0)?.to_be_bytes();
        bytes.copy_from_slice(&value[..bytes.len()]);
        Ok(())
    }

    fn write(&mut self, address: u64, bytes: &[u8]) -> MemResult<()> {
        if address < DEVICE.into() {
            return self.ram.write(address, bytes);
        }
        if address >= UPPER.into() {
            return self.upper.write(address, bytes);
        }
        let mut value = [0; 4];
        value[..bytes.len()].copy_from_slice(bytes);
        self.access(address, bytes.len(), u32::from_le_bytes(value))?;
        Ok(())
    }

    fn mark_exclusive(&mut self, _address: u64, _size: u8) {}

    fn check_exclusive(&mut self, _address: u64, _size: u8) -> bool {
        false
    }

    fn clear_exclusive(&mut self) {}

    fn jit_ram_snapshot(&self, address: u64, bytes: &mut [u8]) -> bool {
        self.ram.jit_ram_snapshot(address, bytes) || self.upper.jit_ram_snapshot(address, bytes)
    }

    fn jit_ram_page_host_ptr(&self, page: u64, write: bool) -> Option<*mut u8> {
        self.ram.jit_ram_page_host_ptr(page, write)
    }

    fn register_mmio(&mut self, _base: u64, _size: u64, _handler: Box<dyn MmioHandler>) {}

    fn unregister_mmio(&mut self, _base: u64) {}
}

/// A loop with accesses of the device at R6, which runs R0 times.
struct Driver {
    name: &'static str,
    code: &'static [u16],
}

const DRIVERS: [Driver; 4] = [
    Driver {
        name: "words",
        code: &[
            0x6831, // loop: ldr r1, [r6]
            0x6071, // str r1, [r6, #4]
            0x3801, // subs r0, #1
            0xD1FB, // bne loop
            BKPT,
        ],
    },
    Driver {
        name: "signed",
        code: &[
            0xF996, 0x1000, // loop: ldrsb.w r1, [r6]
            0xF9B6, 0x2004, // ldrsh.w r2, [r6, #4]
            0x1852, // adds r2, r2, r1
            0x3801, // subs r0, #1
            0xD1F8, // bne loop
            BKPT,
        ],
    },
    Driver {
        name: "pairs",
        code: &[
            0xE9D6, 0x1200, // loop: ldrd r1, r2, [r6]
            0xE9C6, 0x1202, // strd r1, r2, [r6, #8]
            0x3801, // subs r0, #1
            0xD1F9, // bne loop
            BKPT,
        ],
    },
    Driver {
        name: "lists",
        code: &[
            0xE896, 0x001E, // loop: ldmia.w r6, {r1, r2, r3, r4}
            0xE886, 0x002E, // stmia.w r6, {r1, r2, r3, r5}
            0x3801, // subs r0, #1
            0xD1F9, // bne loop
            BKPT,
        ],
    },
];

/// Loops with an instruction that native code can leave to the runtime. R5 holds
/// the address of the first instruction and R7 its first halfword.
const RUNTIME_DRIVERS: [Driver; 4] = [
    Driver {
        name: "calls",
        code: &[
            0xDF00, // loop: svc #0, whose handler is bx lr
            0x3801, // subs r0, #1
            0xD1FC, // bne loop
            BKPT,
        ],
    },
    Driver {
        name: "variable",
        code: &[
            0x7228, // loop: strb r0, [r5, #8], behind the BKPT
            0x3801, // subs r0, #1
            0xD1FC, // bne loop
            BKPT,
        ],
    },
    Driver {
        name: "exclusive",
        code: &[
            0xE856, 0x1F00, // loop: ldrex r1, [r6]
            0xE846, 0x1200, // strex r2, r1, [r6]
            0x3801, // subs r0, #1
            0xD1F9, // bne loop
            BKPT,
        ],
    },
    Driver {
        name: "code",
        code: &[
            0x802F, // loop: strh r7, [r5]
            0x3801, // subs r0, #1
            0xD1FC, // bne loop
            BKPT,
        ],
    },
];

impl Driver {
    fn start(&self, cpu: &mut CortexMCpu, count: u32) {
        write_code(cpu, CODE, self.code);
        write_code(cpu, HANDLER, &[0x4770]);
        cpu.takes_calls = true;
        cpu.set_pc(CODE.into());
        cpu.set_gpr(0, count.into());
        cpu.set_gpr(5, CODE.into());
        cpu.set_gpr(6, DEVICE.into());
        cpu.set_gpr(7, self.code[0].into());
    }
}

fn new_board(variant: CortexMVariant) -> CortexMCpu {
    let memory = Registers {
        ram: FlatMemory::new(0, MEMORY_SIZE),
        upper: FlatMemory::new(UPPER.into(), UPPER_SIZE),
        state: AtomicU32::new(1),
    };
    new_cpu_with(variant, memory)
}

fn new_boards() -> Pair {
    let [native, interpreted] = [CortexMVariant::CortexM4; 2].map(new_board);
    Pair::of(native, interpreted)
}

/// Every access of the drivers reaches the device from native code, in Thread
/// and in Handler mode.
#[test]
fn drivers_run_without_the_interpreter() {
    for driver in &DRIVERS {
        for handler in [false, true] {
            let mut pair = new_boards();
            pair.both(|cpu| {
                driver.start(cpu, 100);
                cpu.thread_mode = !handler;
            });
            let steps = pair.run(1_000_000).steps;
            let stats = stats(&pair.native);
            assert!(steps > 400, "{}: {steps} instructions", driver.name);
            // All but the BKPT.
            assert_eq!(stats.native, steps - 1, "{}, {handler}", driver.name);
        }
    }
}

/// LDREX of a device needs neither a fetch nor the interpreter, and native code
/// goes on behind it. Stores behind the code, and those that do not change it,
/// do not leave it.
#[test]
fn the_runtime_does_what_native_code_leaves() {
    const COUNT: u32 = 100;
    // The region that starts behind the first LDREX does not leave the others
    // to the runtime: control can reach its STREX without one. All have a BKPT.
    let calls_and_returns = 2 * u64::from(COUNT);
    for (driver, performed) in RUNTIME_DRIVERS.iter().zip([1 + calls_and_returns, 1, 2, 1]) {
        for handler in [false, true] {
            // An SVC in a handler has to have a lower priority than its own.
            if handler && driver.name == "calls" {
                continue;
            }
            let mut pair = new_boards();
            pair.both(|cpu| {
                driver.start(cpu, COUNT);
                cpu.thread_mode = !handler;
            });
            let steps = pair.run(1_000_000).steps;
            let stats = stats(&pair.native);
            assert_eq!(
                (stats.performed, stats.native, stats.interpreted, stats.cold),
                (performed, steps - performed, 0, 0),
                "{}, {handler}",
                driver.name
            );
            let [first, second] = [&pair.native, &pair.interpreted].map(|cpu| {
                let mut bytes = [0; 4];
                cpu.memory().read(DEVICE.into(), &mut bytes).unwrap();
                bytes
            });
            assert_eq!(first, second, "accesses of {}", driver.name);
        }
    }
}

/// An access that faults reports its address, and none of its registers has
/// changed. The interpreter does not have to find that out.
#[test]
fn faults_come_from_native_code() {
    // No memory follows the word in front of this address.
    const END: u32 = UPPER + UPPER_SIZE as u32;
    // The instruction and the bytes from R1 to the word that faults.
    let cases: [(&[u16], u32); 11] = [
        (&[0x680A], 0),          // ldr r2, [r1]
        (&[0xF991, 0x2000], 0),  // ldrsb.w r2, [r1]
        (&[0x600A], 0),          // str r2, [r1]
        (&[0xE9D1, 0x2300], 0),  // ldrd r2, r3, [r1]
        (&[0xE9D1, 0x2300], 4),  // ldrd r2, r3, [r1]
        (&[0xE9C1, 0x2300], 4),  // strd r2, r3, [r1]
        (&[0xE9C1, 0x2302], 8),  // strd r2, r3, [r1, #8]
        (&[0xE891, 0x003C], 8),  // ldmia.w r1, {r2, r3, r4, r5}
        (&[0xE891, 0x801C], 12), // ldmia.w r1, {r2, r3, r4, pc}
        (&[0xE881, 0x003C], 12), // stmia.w r1, {r2, r3, r4, r5}
        (&[0xE8A1, 0x001C], 8),  // stmia.w r1!, {r2, r3, r4}
    ];
    for (access, distance) in cases {
        let mut code = vec![0x3501]; // adds r5, #1
        code.extend(access);
        code.push(BKPT);
        let mut pair = new_boards();
        pair.code(CODE, &code);
        pair.set(1, END - distance);
        let stop = pair.run(10).stop.unwrap();
        assert!(
            matches!(stop.result, Err(Fault::Bus { address: END, .. })),
            "{access:x?}: {:x?}",
            stop.result
        );
        assert_eq!(stats(&pair.native).faults, 1, "{access:x?}");
    }
}

/// An access that has to be aligned and is not reports the address of its first
/// byte.
#[test]
fn alignment_faults_come_from_native_code() {
    let accesses: [&[u16]; 8] = [
        &[0x680A],         // ldr r2, [r1]
        &[0x5E0A],         // ldrsh r2, [r1, r0]
        &[0x800A],         // strh r2, [r1]
        &[0xE9D1, 0x2300], // ldrd r2, r3, [r1]
        &[0xE9C1, 0x2300], // strd r2, r3, [r1]
        &[0xE891, 0x001C], // ldmia.w r1, {r2, r3, r4}
        &[0xE891, 0x801C], // ldmia.w r1, {r2, r3, r4, pc}
        &[0xE881, 0x001C], // stmia.w r1, {r2, r3, r4}
    ];
    for access in accesses {
        for handler in [false, true] {
            let mut code = access.to_vec();
            code.push(BKPT);
            let mut pair = new_boards();
            pair.code(CODE, &code);
            pair.set(0, 0);
            pair.set(1, DATA + 1);
            pair.both(|cpu| {
                set_traps(cpu, true, false);
                cpu.thread_mode = !handler;
            });
            let stop = pair.run(10).stop.unwrap();
            let expected = Err(Fault::Unaligned { address: DATA + 1 });
            assert_eq!(stop.result, expected, "{access:x?}, {handler}");
            assert_eq!(stats(&pair.native).faults, 1, "{access:x?}, {handler}");
        }
    }
}

/// A register list starts in the device and changes compiled code behind it.
/// The device sees each word once.
#[test]
fn lists_reach_the_device_and_the_code_behind_it() {
    let lists: [&[u16]; 4] = [
        &[0xE881, 0x003C], // stmia.w r1, {r2, r3, r4, r5}
        &[0xE881, 0x003C], // the same, with one more word in the device
        &[0xE881, 0x000C], // stmia.w r1, {r2, r3}
        &[0xE9C1, 0x4500], // strd r4, r5, [r1]
    ];
    for (list, distance) in lists.into_iter().zip([8, 12, 4, 4]) {
        let mut code = vec![0x3001, 0x3601]; // loop: adds r0, #1; adds r6, #1
        code.extend(list);
        code.extend([0x2803, 0xD1F9]); // cmp r0, #3; bne loop
        code.extend([0x680F, BKPT]); // ldr r7, [r1]
        let mut pair = new_boards();
        pair.code(UPPER, &code);
        pair.set(0, 0);
        pair.set(1, UPPER - distance);
        // adds r0, #1; adds r6, #n
        for register in 2..6 {
            pair.set(register, 0x3603_3001 + (u32::from(register) << 16));
        }
        pair.enter(UPPER, 0);
        let progress = pair.run(100);
        assert_eq!(progress.stop.unwrap().result, Ok(CpuExit::Breakpoint(0)));
        assert_eq!(pair.native.regs[0], 3);
        assert!(pair.native.regs[6] > 3, "the code has not changed");
    }
}

/// A handler returns with a list that starts in the device and ends with the PC
/// in RAM. Native code looks at the PC first and may leave the list to the
/// runtime, but the device sees each word once.
#[test]
fn a_list_with_the_return_address_reads_the_device_once() {
    const COUNT: u32 = 50;
    /// The return of another function: bx lr.
    const FUNCTION: u32 = HANDLER + 0x20;
    let program = [
        0xDF00, // loop: svc #0
        0x4059, // eors r1, r3
        0x1853, // adds r3, r2, r1
        0x3801, // subs r0, #1
        0xD1FA, // bne loop
        BKPT,
    ];
    for (name, value) in [("exception", 0xFFFF_FFF9), ("function", FUNCTION | 1)] {
        for words_of_device in [0, 1, 2] {
            let mut pair = new_boards();
            pair.code(CODE, &program);
            // ldmia.w r6, {r1, r2, pc}
            pair.code(HANDLER, &[0xE896, 0x8006]);
            pair.code(FUNCTION, &[0x4770]);
            let base = UPPER - 4 * words_of_device;
            pair.both(|cpu| {
                cpu.takes_calls = true;
                let memory = cpu.memory_mut();
                for (word, value) in [(0, 0x1234), (4, 0x5678), (8, value)] {
                    if base + word >= UPPER {
                        memory.write_u32((base + word).into(), value).unwrap();
                    }
                }
            });
            pair.set(0, COUNT);
            pair.set(3, 0);
            pair.set(6, base);
            let label = format!("{name}, {words_of_device} words");
            for limit in [1, 2, 3, 7, 10_000] {
                pair.run_described(limit, || label.clone());
            }
            assert_eq!(pair.native.regs[0], 0, "{label}");
            let states = [&pair.native, &pair.interpreted].map(|cpu| {
                let mut bytes = [0; 4];
                cpu.memory().read(DEVICE.into(), &mut bytes).unwrap();
                bytes
            });
            assert_eq!(states[0], states[1], "accesses of {label}");
            let stats = stats(&pair.native);
            assert_eq!(
                (stats.interpreted, stats.cold),
                (0, 0),
                "{label}: {stats:?}"
            );
        }
    }
}

/// An address in the device, in RAM or at one of their ends.
fn address(random: &mut Random) -> u32 {
    match random.below(8) {
        0..=2 => DEVICE + 0x10 + random.below(4) * 4,
        3 => DEVICE - 8,
        4 => UPPER - 8,
        5 => UPPER + UPPER_SIZE as u32 - 12,
        6 => DATA + 0xFF8,
        _ => DATA + 0x100 + random.below(8),
    }
}

/// A load or store of R0 to R3 through R4 to R7, or an addition of R0 to R3.
fn driver_instruction(random: &mut Random) -> Vec<u16> {
    // LDR, LDRB, LDRH, LDRSB, LDRSH, STR, STRB and STRH with 12 bits of offset.
    const SINGLES: [u16; 8] = [
        0xF8D0, 0xF890, 0xF8B0, 0xF990, 0xF9B0, 0xF8C0, 0xF880, 0xF8A0,
    ];
    // With 8 bits: added or subtracted, before or after the access, the plain
    // negative offset, and the unprivileged forms.
    const SHORT_OFFSETS: [u16; 6] = [0xF00, 0xD00, 0xB00, 0x900, 0xC00, 0xE00];
    // LDRD and STRD with an offset, and with write-back before and after.
    const PAIRS: [u16; 8] = [
        0xE9D0, 0xE9C0, 0xE950, 0xE940, 0xE9F0, 0xE9E0, 0xE8F0, 0xE8E0,
    ];
    // LDMIA, STMIA, LDMDB and STMDB without and with write-back.
    const LISTS: [u16; 8] = [
        0xE890, 0xE880, 0xE910, 0xE900, 0xE8B0, 0xE8A0, 0xE930, 0xE920,
    ];
    let mut pick = |choices: &[u16]| choices[random.below(choices.len() as u32) as usize];
    let base = pick(&[4, 5, 6, 7]);
    let register = pick(&[0, 1, 2, 3]);
    let other = (register + pick(&[1, 2, 3])) % 4;
    let offset = pick(&[0, 4, 8, 12]);
    let rest = pick(&[0, 0, 0, 0, 0, 1, 2, 3]);
    let single = pick(&SINGLES);
    let short = single & !0x80;
    let transfer = register << 12;
    match random.below(12) {
        0..=3 => vec![single | base, transfer | offset + rest],
        4 | 5 => {
            let form = SHORT_OFFSETS[random.below(6) as usize];
            vec![short | base, transfer | form | offset + rest]
        }
        // The offset is R12, shifted by up to 3.
        6 => vec![short | base, transfer | (random.below(4) as u16) << 4 | 12],
        7 | 8 => {
            let pair = PAIRS[random.below(8) as usize];
            vec![pair | base, transfer | other << 8 | offset / 4]
        }
        9 | 10 => {
            let list = LISTS[random.below(8) as usize];
            vec![list | base, 1 << register | 1 << other | 1 << offset / 4]
        }
        _ => vec![0x1800 | other << 6 | register << 3 | register], // adds
    }
}

/// A loop of R12 rounds, each of which starts with the addresses of R8 to R11.
fn random_driver(random: &mut Random) -> Vec<u16> {
    // mov r4, r8; mov r5, r9; mov r6, r10; mov r7, r11
    let mut code = vec![0x4644, 0x464D, 0x4656, 0x465F];
    for _ in 0..12 {
        let mut length = 1;
        if random.below(5) == 0 {
            length += random.below(4);
            let mask = 1 << (4 - length);
            let choices = random.next() & 0xF & !(2 * mask - 1);
            let condition = random.below(14);
            code.push((0xBF00 | condition << 4 | choices | mask) as u16);
        }
        for _ in 0..length {
            code.extend(driver_instruction(random));
        }
    }
    let distance = code.len() as u16 + 4;
    // subs.w r12, r12, #1; bne
    code.extend([0xF1BC, 0x0C01, 0xD100 | distance.wrapping_neg() & 0xFF]);
    code
}

/// The device sees the same accesses, in the same order, and each of them once.
#[test]
fn random_drivers_agree_with_the_interpreter() {
    const PROGRAMS: u32 = 600;
    let mut random = Random::new(0xDE_71CE);
    for variant in [CortexMVariant::CortexM3, CortexMVariant::CortexM4] {
        let [native, interpreted] = [variant; 2].map(new_board);
        let mut pair = Pair::of(native, interpreted);
        let (mut steps, mut faults, mut native) = (0, 0, 0);
        for number in 0..PROGRAMS {
            let code = random_driver(&mut random);
            pair.prepare(&mut random, &code);
            let is_verified = random.below(8) == 0;
            pair.native.jit.as_mut().unwrap().verify = is_verified;
            let traps = random.below(4) == 0;
            pair.both(|cpu| set_traps(cpu, traps, false));
            let mut starts = true;
            for _ in 0..12 {
                if starts {
                    for register in 8..12 {
                        pair.set(register, address(&mut random));
                    }
                    pair.set(12, 20);
                    pair.enter(CODE, 0);
                }
                let limit = 1 + u64::from(random.below(120));
                let progress = pair
                    .run_described(limit, || format!("{variant:?} program {number}: {code:x?}"));
                steps += progress.steps;
                starts = progress.stop.is_some();
                faults += u32::from(progress.stop.is_some_and(|stop| stop.result.is_err()));
            }
            let [native_bytes, interpreted_bytes] = [&pair.native, &pair.interpreted].map(|cpu| {
                let mut bytes = [0; UPPER_SIZE + 4];
                cpu.memory()
                    .read(UPPER.into(), &mut bytes[..UPPER_SIZE])
                    .unwrap();
                // The value depends on all accesses before.
                cpu.memory()
                    .read(DEVICE.into(), &mut bytes[UPPER_SIZE..])
                    .unwrap();
                bytes
            });
            assert_eq!(
                native_bytes, interpreted_bytes,
                "program {number}: {code:x?}"
            );
            let stats = stats(&pair.native);
            assert_eq!(stats.failed, 0, "program {number}: {code:x?}");
            native += stats.native;
            // `prepare` keeps the counters.
            pair.native.jit.as_mut().unwrap().stats = Stats::default();
        }
        println!("{variant:?}: {native} of {steps} instructions ran natively, {faults} faults");
        assert!(native * 10 > steps * 7);
        assert!(faults > PROGRAMS);
    }
}

/// The time of an instruction in nanoseconds.
fn measure(cpu: &mut CortexMCpu, driver: &Driver) -> f64 {
    const LOOPS: u32 = 200_000;
    let mut times: Vec<f64> = (0..5)
        .map(|_| {
            driver.start(cpu, LOOPS);
            cpu.begin_run(None);
            let started = Instant::now();
            let steps = cpu.execute(u64::MAX, false).steps;
            let elapsed = started.elapsed();
            assert!(steps > 3 * u64::from(LOOPS));
            elapsed.as_secs_f64() * 1e9 / steps as f64
        })
        .collect();
    times.sort_by(f64::total_cmp);
    times[2]
}

/// Prints the time of the instructions of drivers. Needs a build with
/// optimization.
#[test]
#[ignore = "measures speed"]
fn measure_driver_loops() {
    for driver in DRIVERS.iter().chain(&RUNTIME_DRIVERS) {
        let [mut native, mut interpreted] = [CortexMVariant::CortexM4; 2].map(new_board);
        compile_eagerly(&mut native);
        interpreted.jit = None;
        println!(
            "[speed] guest=cortex-m host={} driver={}: native {:.1} ns, interpreted {:.1} ns \
             per instruction",
            std::env::consts::ARCH,
            driver.name,
            measure(&mut native, driver),
            measure(&mut interpreted, driver),
        );
    }
}
