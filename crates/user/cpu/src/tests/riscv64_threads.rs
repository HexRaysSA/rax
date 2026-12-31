//! RV64 threads of one process that run at the same time.

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Duration;

use rax_isa_riscv::RiscVConfig;
use rax_user_core::mm::{AddressSpace, Backing, Mapping, Perms, SharedObject, SpaceConfig};

use super::{RvExit, RvUserCpu};

const CODE: u64 = 0x1_0000;
const DATA: u64 = 0x2_0000;
const PAGE: u64 = 0x1000;
const FENCE: u32 = 0x0ff0_000f;
const ECALL: u32 = 0x0000_0073;

pub(super) const fn i_type(opcode: u32, funct3: u32, rd: u32, rs1: u32, imm: i32) -> u32 {
    (imm as u32 & 0xfff) << 20 | rs1 << 15 | funct3 << 12 | rd << 7 | opcode
}

pub(super) const fn addi(rd: u32, rs1: u32, imm: i32) -> u32 {
    i_type(0x13, 0, rd, rs1, imm)
}

const fn lw(rd: u32, rs1: u32) -> u32 {
    i_type(0x03, 2, rd, rs1, 0)
}

const fn sw(rs2: u32, rs1: u32) -> u32 {
    rs2 << 20 | rs1 << 15 | 2 << 12 | 0x23
}

pub(super) const fn bnez(rs1: u32, offset: i32) -> u32 {
    let imm = offset as u32;
    (imm >> 12 & 1) << 31
        | (imm >> 5 & 0x3f) << 25
        | rs1 << 15
        | 1 << 12
        | (imm >> 1 & 0xf) << 8
        | (imm >> 11 & 1) << 7
        | 0x63
}

/// A 32-bit atomic access with `.aqrl`.
const fn atomic_w(funct5: u32, rd: u32, rs1: u32, rs2: u32) -> u32 {
    funct5 << 27 | 3 << 25 | rs2 << 20 | rs1 << 15 | 2 << 12 | rd << 7 | 0x2f
}

const AMOSWAP: u32 = 0b00001;
const LR: u32 = 0b00010;
const SC: u32 = 0b00011;

fn space(program: &[u32], data_pages: u64) -> AddressSpace {
    let space = AddressSpace::new(SpaceConfig {
        va_limit: 1 << 32,
        arena_bytes: 1 << 20,
        reserved_phys: Vec::new(),
    })
    .unwrap();
    let writable = Perms::READ | Perms::WRITE;
    space
        .map(CODE, PAGE, Mapping::anonymous(writable | Perms::EXEC))
        .unwrap();
    let bytes: Vec<u8> = program.iter().flat_map(|word| word.to_le_bytes()).collect();
    space.write(CODE, &bytes).unwrap();
    space
        .map(DATA, data_pages * PAGE, Mapping::anonymous(writable))
        .unwrap();
    space
}

fn thread(space: &AddressSpace) -> RvUserCpu {
    let mut cpu = RvUserCpu::new(space, RiscVConfig::rv64gc());
    cpu.core_mut().set_pc(CODE);
    cpu
}

fn word(space: &AddressSpace, address: u64) -> u32 {
    let mut bytes = [0; 4];
    space.read(address, &mut bytes).unwrap();
    u32::from_le_bytes(bytes)
}

/// Threads take a lock with an atomic exchange and release it with an ordinary
/// store. A reserved word shares the page of the lock-protected counter.
#[test]
fn ordinary_stores_of_parallel_threads_are_not_lost() {
    const THREADS: u64 = 3;
    const ROUNDS: u64 = 3000;
    let (lock, protected, reserved, private) = (DATA, DATA + PAGE, DATA + PAGE + 64, 2);
    let program = [
        atomic_w(AMOSWAP, 5, 13, 14),
        bnez(5, -4),
        lw(7, 16),
        addi(7, 7, 1),
        sw(7, 16),
        FENCE,
        sw(0, 13),
        atomic_w(LR, 8, 18, 0),
        addi(8, 8, 1),
        atomic_w(SC, 9, 18, 8),
        bnez(9, -12),
        lw(8, 17),
        addi(8, 8, 1),
        sw(8, 17),
        addi(12, 12, -1),
        bnez(12, -60),
        ECALL,
    ];
    let space = space(&program, private + THREADS);
    let private_page = |id: u64| DATA + (private + id) * PAGE;
    std::thread::scope(|scope| {
        for id in 0..THREADS {
            let space = &space;
            let mut cpu = thread(space);
            for (register, value) in [
                (12, ROUNDS),
                (13, lock),
                (14, 1),
                (16, protected),
                (17, private_page(id)),
                (18, reserved),
            ] {
                cpu.core_mut().set_x(register, value);
            }
            let participant = space.ebr_domain().register();
            scope.spawn(move || {
                loop {
                    let _pin = participant.pin();
                    match cpu.run(10_000) {
                        RvExit::Yield => {}
                        exit => {
                            assert_eq!(exit, RvExit::Ecall { pc: CODE + 64 });
                            break;
                        }
                    }
                }
            });
        }
    });
    let total = (THREADS * ROUNDS) as u32;
    assert_eq!(
        (word(&space, protected), word(&space, reserved)),
        (total, total)
    );
    for id in 0..THREADS {
        assert_eq!(word(&space, private_page(id)), ROUNDS as u32, "thread {id}");
    }
}

/// Time of a lock, count and unlock sequence in a process with one thread. The
/// lock is taken with `LR.W` and `SC.W` as compilers do for a compare and
/// exchange. Run with `--ignored --nocapture --test-threads=1`.
#[test]
#[ignore = "measurement"]
fn measure_an_uncontended_lock() {
    const ROUNDS: u64 = 200_000;
    const REPETITIONS: usize = 9;
    let program = [
        atomic_w(LR, 5, 13, 0),
        bnez(5, 12),
        atomic_w(SC, 6, 13, 14),
        bnez(6, -12),
        lw(7, 16),
        addi(7, 7, 1),
        sw(7, 16),
        atomic_w(AMOSWAP, 0, 13, 0),
        addi(12, 12, -1),
        bnez(12, -36),
        ECALL,
    ];
    let space = space(&program, 2);
    let mut cpu = thread(&space);
    let participant = space.ebr_domain().register();
    let _pin = participant.pin();
    for (name, counter) in [("same page", DATA + 64), ("other page", DATA + PAGE)] {
        let mut samples: Vec<f64> = (0..REPETITIONS)
            .map(|_| {
                space.write(counter, &[0; 4]).unwrap();
                for (register, value) in [(12, ROUNDS), (13, DATA), (14, 1), (16, counter)] {
                    cpu.core_mut().set_x(register, value);
                }
                cpu.core_mut().set_pc(CODE);
                let start = std::time::Instant::now();
                let exit = cpu.run(u64::MAX);
                let elapsed = start.elapsed().as_nanos() as f64;
                assert_eq!(exit, RvExit::Ecall { pc: CODE + 40 });
                assert_eq!(word(&space, counter), ROUNDS as u32);
                elapsed / ROUNDS as f64
            })
            .collect();
        samples.sort_by(f64::total_cmp);
        println!(
            "[timing] host={} counter on the {name}: ns/round min={:.1} median={:.1} max={:.1}",
            std::env::consts::ARCH,
            samples[0],
            samples[REPETITIONS / 2],
            samples[REPETITIONS - 1],
        );
    }
}

/// Changes of the page at [`DATA`], which starts with the word 1. The page that
/// replaces it starts with 0.
fn replacements() -> [(&'static str, fn(&AddressSpace)); 4] {
    const RW: Perms = Perms::READ.union(Perms::WRITE);
    [
        ("discard", |space| space.discard(DATA, PAGE).unwrap()),
        ("map", |space| {
            space.map(DATA, PAGE, Mapping::anonymous(RW)).unwrap();
        }),
        ("move", |space| {
            space.remap(DATA + PAGE, PAGE, DATA).unwrap()
        }),
        ("remove write access", |space| {
            space.protect(DATA, PAGE, Perms::READ).unwrap();
        }),
    ]
}

/// A thread that stays in one run uses the new page, and so does the next run
/// of a thread that keeps its host pointers. The thread that replaces the page
/// has a CPU as well: `RAX_JIT_VERIFY` compares a run only while no other CPU
/// can change the memory.
#[test]
fn threads_notice_replaced_pages() {
    // Loads and stores until the first word is zero.
    let program = [lw(5, 13), sw(0, 14), bnez(5, -8), ECALL];
    let stored = DATA + 64;
    let finished = RvExit::Ecall { pc: CODE + 12 };
    for (name, replace) in replacements() {
        for while_running in [false, true] {
            let space = space(&program, 2);
            space.write(DATA, &1u32.to_le_bytes()).unwrap();
            space.write(DATA + PAGE, &0u32.to_le_bytes()).unwrap();
            let mut cpu = thread(&space);
            let _caller = thread(&space);
            cpu.core_mut().set_x(13, DATA);
            cpu.core_mut().set_x(14, stored);
            let participant = space.ebr_domain().register();
            let is_running = AtomicBool::new(false);
            let exit = std::thread::scope(|scope| {
                let runner = scope.spawn(|| {
                    for _ in 0..10 {
                        let _pin = participant.pin();
                        assert_eq!(cpu.run(10_000), RvExit::Yield);
                    }
                    if !while_running {
                        replace(&space);
                    }
                    is_running.store(true, Ordering::Release);
                    let _pin = participant.pin();
                    // Native code needs some seconds for this budget.
                    cpu.run(1 << 34)
                });
                while !is_running.load(Ordering::Acquire) {
                    std::thread::yield_now();
                }
                if while_running {
                    std::thread::sleep(Duration::from_millis(20));
                    replace(&space);
                }
                runner.join().unwrap()
            });
            match exit {
                RvExit::Fault(fault) if name == "remove write access" => {
                    assert_eq!(fault.addr, stored, "{name}, {while_running}");
                }
                exit => assert_eq!(exit, finished, "{name}, {while_running}"),
            }
        }
    }
}

/// Code generators can write through one mapping and execute through another.
/// They call `riscv_flush_icache` in between, which ends the run.
#[test]
fn a_system_call_makes_code_written_through_another_mapping_visible() {
    const FUNCTION: u64 = 0x3_0000;
    const CALLS: u64 = 1000;
    let jalr = |rd, rs1| i_type(0x67, 0, rd, rs1, 0);
    let program = [
        jalr(1, 20),
        addi(12, 12, -1),
        bnez(12, -8),
        sw(16, 21),
        ECALL,
        jalr(1, 20),
        ECALL,
    ];
    for thread_writes in [false, true] {
        let space = space(&program, 1);
        let object = Arc::new(SharedObject::anonymous(PAGE).unwrap());
        let writable = Perms::READ | Perms::WRITE;
        for (address, perms) in [(DATA, writable), (FUNCTION, Perms::READ | Perms::EXEC)] {
            let mut mapping = Mapping::anonymous(perms);
            mapping.shared = true;
            mapping.backing = Backing::Shared {
                object: object.clone(),
                offset: 0,
            };
            space.map(address, PAGE, mapping).unwrap();
        }
        for (address, word) in [(DATA, addi(5, 5, 1)), (DATA + 4, jalr(0, 1))] {
            space.write(address, &word.to_le_bytes()).unwrap();
        }
        let mut cpu = thread(&space);
        let changed = addi(5, 5, 100);
        let stored = if thread_writes {
            changed
        } else {
            addi(5, 5, 1)
        };
        for (register, value) in [
            (12, CALLS),
            (16, u64::from(stored)),
            (20, FUNCTION),
            (21, DATA),
        ] {
            cpu.core_mut().set_x(register, value);
        }
        assert_eq!(cpu.run(u64::MAX), RvExit::Ecall { pc: CODE + 16 });
        assert_eq!(cpu.core().x(5), CALLS);
        // Another process can write the object as well.
        space.write(DATA, &changed.to_le_bytes()).unwrap();
        cpu.core_mut().set_pc(CODE + 20);
        assert_eq!(cpu.run(u64::MAX), RvExit::Ecall { pc: CODE + 24 });
        assert_eq!(cpu.core().x(5), CALLS + 100, "{thread_writes}");
    }
}

/// A code generator writes a function and calls it behind FENCE.I. The fence
/// needs the runtime only when the function has changed.
#[test]
fn a_fence_finds_the_code_that_the_thread_has_written() {
    const FUNCTION: u64 = CODE + 0x800;
    const ROUNDS: u64 = 1000;
    const FENCE_I: u32 = 0x0000_100f;
    // xor x16, x16, x17
    const OTHER: u32 = 0x0118_4833;
    let jalr = |rd, rs1| i_type(0x67, 0, rd, rs1, 0);
    let program = [
        sw(16, 21),
        FENCE_I,
        jalr(1, 20),
        OTHER,
        addi(12, 12, -1),
        bnez(12, -20),
        ECALL,
    ];
    let words = [addi(5, 5, 1), addi(5, 5, 9)];
    for (stores_to, sum) in [(FUNCTION, ROUNDS / 2 * (1 + 9)), (DATA, ROUNDS)] {
        let space = space(&program, 1);
        for (address, word) in [(FUNCTION, words[0]), (FUNCTION + 4, jalr(0, 1))] {
            space.write(address, &word.to_le_bytes()).unwrap();
        }
        let mut cpu = thread(&space);
        for (register, value) in [
            (12, ROUNDS),
            (16, u64::from(words[1])),
            (17, u64::from(words[0] ^ words[1])),
            (20, FUNCTION),
            (21, stores_to),
        ] {
            cpu.core_mut().set_x(register, value);
        }
        assert_eq!(cpu.run(u64::MAX), RvExit::Ecall { pc: CODE + 24 });
        assert_eq!(cpu.core().x(5), sum, "{stores_to:#x}");
        #[cfg(all(
            feature = "smir-jit",
            any(target_arch = "x86_64", target_arch = "aarch64")
        ))]
        {
            let stats = cpu.core().jit_stats();
            // `RAX_JIT_VERIFY` leaves fences to the interpreter.
            assert!(
                stores_to == FUNCTION
                    || stats.runtime_instructions <= 40
                    || std::env::var_os("RAX_JIT_VERIFY").is_some(),
                "{stats:?}"
            );
        }
    }
}

/// A loop reads a private page of an object. One iteration writes the page, which
/// gives the process a copy, and later ones read what it wrote.
#[test]
fn a_loop_reads_the_copy_that_its_own_store_makes() {
    const WORDS: u64 = 512;
    const STORED: u64 = 1000;
    const PRIVATE: u64 = DATA + 2 * PAGE;
    // add x15, x15, x5
    const ADD: u32 = 0x0057_87b3;
    // bne x10, x14, 8
    const SKIP: u32 = 0x00e5_1463;
    // bne x10, x11, -20
    const REPEAT: u32 = 0xfeb5_16e3;
    let program = [
        lw(5, 10),
        ADD,
        SKIP,
        sw(13, 12),
        addi(10, 10, 4),
        REPEAT,
        ECALL,
    ];
    let space = space(&program, 1);
    let object = Arc::new(SharedObject::anonymous(PAGE).unwrap());
    let mut cpu = thread(&space);
    let mut run = |base: u64, expected: u64| {
        for (register, value) in [
            (10, base),
            (11, base + 4 * WORDS),
            (12, base + 4 * (WORDS - 1)),
            (13, STORED),
            (14, base + 4 * (WORDS / 2)),
            (15, 0),
        ] {
            cpu.core_mut().set_x(register, value);
        }
        cpu.core_mut().set_pc(CODE);
        assert_eq!(cpu.run(u64::MAX), RvExit::Ecall { pc: CODE + 24 });
        assert_eq!(cpu.core().x(15), expected, "{base:#x}");
    };
    // The loop is native code before the page is used.
    for _ in 0..200 {
        run(DATA, STORED);
        space.write(DATA + 4 * (WORDS - 1), &[0; 4]).unwrap();
    }
    for round in 0..4 {
        let mut mapping = Mapping::anonymous(Perms::READ | Perms::WRITE);
        mapping.backing = Backing::Shared {
            object: object.clone(),
            offset: 0,
        };
        space.map_copy_on_write(PRIVATE, PAGE, mapping).unwrap();
        run(PRIVATE, STORED);
        assert_eq!(word(&space, PRIVATE + 4 * (WORDS - 1)), STORED as u32);
        space.unmap(PRIVATE, PAGE).unwrap();
        assert!(round < 4);
    }
}

/// Time of a run that ends with a system call after it has read and written
/// some pages. Run with `--ignored --nocapture --test-threads=1`.
#[test]
#[ignore = "measurement"]
fn measure_system_calls() {
    const PAGES: u64 = 16;
    const RUNS: u32 = 200_000;
    let program = [
        lw(5, 13),
        addi(5, 5, 1),
        sw(5, 13),
        // add x13, x13, x15
        0x00f6_86b3,
        addi(12, 12, -1),
        bnez(12, -20),
        ECALL,
    ];
    let space = space(&program, PAGES);
    let mut cpu = thread(&space);
    cpu.core_mut().set_x(15, PAGE);
    let participant = space.ebr_domain().register();
    let mut run = |runs: u32| {
        let start = std::time::Instant::now();
        for _ in 0..runs {
            cpu.core_mut().set_x(12, PAGES);
            cpu.core_mut().set_x(13, DATA);
            cpu.core_mut().set_pc(CODE);
            let _pin = participant.pin();
            assert_eq!(cpu.run(u64::MAX), RvExit::Ecall { pc: CODE + 24 });
        }
        start.elapsed().as_nanos() as f64 / f64::from(runs)
    };
    run(RUNS);
    let mut samples: Vec<f64> = (0..9).map(|_| run(RUNS)).collect();
    samples.sort_by(f64::total_cmp);
    println!(
        "[timing] host={} {PAGES} pages and a system call: ns/run min={:.1} median={:.1} max={:.1}",
        std::env::consts::ARCH,
        samples[0],
        samples[4],
        samples[8],
    );
}

/// A thread that stays in one run notices that another one, which has a CPU as
/// well, removed a mapping.
#[test]
fn a_running_thread_notices_removed_mappings() {
    let load_loop = [lw(5, 13), sw(5, 14), addi(6, 6, 1), bnez(13, -12), ECALL];
    for removed in [DATA, DATA + PAGE] {
        let space = space(&load_loop, 2);
        let mut cpu = thread(&space);
        let _caller = thread(&space);
        cpu.core_mut().set_x(13, DATA);
        cpu.core_mut().set_x(14, DATA + PAGE);
        let participant = space.ebr_domain().register();
        let is_running = AtomicBool::new(false);
        std::thread::scope(|scope| {
            let runner = scope.spawn(|| {
                let _pin = participant.pin();
                // Compile the loop before the mapping goes away.
                assert_eq!(cpu.run(100_000), RvExit::Yield);
                is_running.store(true, Ordering::Release);
                // Native code needs some seconds for this budget.
                cpu.run(1 << 34)
            });
            while !is_running.load(Ordering::Acquire) {
                std::thread::yield_now();
            }
            std::thread::sleep(Duration::from_millis(20));
            space.unmap(removed, PAGE).unwrap();
            match runner.join().unwrap() {
                RvExit::Fault(fault) => assert_eq!(fault.addr, removed),
                exit => panic!("{exit:?}"),
            }
        });
    }
}
