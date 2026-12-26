//! Speed of scalar and HVX kernels in each engine. Set the `OPT_LEVEL` of the
//! `dev` and `test` profiles to 3 and their `DEBUG_ASSERTIONS` and
//! `OVERFLOW_CHECKS` to false (`CARGO_PROFILE_DEV_OPT_LEVEL=3`, ...), and pass
//! `--ignored --nocapture --test-threads=1` to the test.
use super::counters::{COUNTED, POLLED, TIMED};
use super::events::{TRANSFER, TRAPS, load_leaf};
use super::programs::*;
use super::runs::{Engine, Mode, Program, load_system};
use super::services::ADDITIONS;
use super::*;
use crate::hvm::mmu::AddressSpace;
use crate::jit::regions::HOT_REGION;
use std::time::{Duration, Instant};

const SAMPLES: usize = 9;

/// Median time of a packet, with the fastest and the slowest sample.
fn measure(mut run: impl FnMut(u64), packets: u64) -> [f64; 3] {
    // Compile everything before the first sample.
    run(200_000);
    let mut times: Vec<_> = (0..SAMPLES)
        .map(|_| {
            let start = Instant::now();
            run(packets);
            let elapsed: Duration = start.elapsed();
            elapsed.as_secs_f64() * 1e9 / packets as f64
        })
        .collect();
    times.sort_by(f64::total_cmp);
    [times[SAMPLES / 2], times[0], times[SAMPLES - 1]]
}

fn start(code: &[u32]) -> HexagonVcpu {
    start_as(code, Endianness::Little)
}

fn start_as(code: &[u32], endian: Endianness) -> HexagonVcpu {
    let ram = memory();
    let mut random = Random(0x0123_4567_89ab_cdef);
    let data: Vec<u8> = (0..0x1_0000).map(|_| random.next() as u8).collect();
    ram.write_slice(&data, GuestAddress(DATA.into())).unwrap();
    load_as(&ram, CODE, code, endian);
    let mut regs = HexagonRegisters::default();
    regs.set_pc(CODE);
    regs.r[29] = DATA + 0x1_0000;
    let mut cpu = HexagonVcpu::new(0, ram, HexagonIsa::V68, endian);
    cpu.jit.verify = false;
    cpu.set_state(&CpuState::hexagon(regs)).unwrap();
    cpu
}

/// Run `packets` in slices as long as those of the vCPU's run loop.
fn run_regions(cpu: &mut HexagonVcpu, packets: u64) {
    run_slices(cpu, packets, 100_000);
}

fn run_slices(cpu: &mut HexagonVcpu, packets: u64, slice: u64) {
    let mut left = packets;
    while left != 0 {
        let slice = left.min(slice);
        cpu.begin_regions();
        let mut rest = slice;
        while rest != 0 {
            rest -= cpu.step_regions(rest).unwrap().0;
        }
        left -= slice;
    }
}

/// Time of a compilation, which the thresholds `HOT` and `HOT_REGION` weigh
/// against the time of the interpreter.
#[test]
#[ignore = "measures time"]
fn speed_of_compilation() {
    for (name, code) in [
        ("scalar dot product", DOT_PRODUCT),
        ("calls and returns", CALLS),
        ("HVX filter", VECTOR_FILTER),
    ] {
        let mut single = start(code);
        let packet = measure(
            |packets| {
                for _ in 0..packets / 100 {
                    single.clear_jit_cache();
                    assert!(single.step_jit(OptLevel::O2).unwrap().is_none());
                }
            },
            100_000,
        );
        // A compilation counts as 100 packets here and below.
        let [median, least, most] = packet.map(|time| time / 10.0);
        println!(
            "[speed] host={} {name}, compilation of a packet: {median:.1} us ({least:.1} to {most:.1})",
            std::env::consts::ARCH,
        );
        for level in [OptLevel::O0, OptLevel::O1, OptLevel::O2] {
            let mut regions = start(code);
            regions.jit.region_threshold = 1;
            regions.jit.region_options.level = level;
            let region = measure(
                |packets| {
                    for _ in 0..packets / 100 {
                        regions.clear_jit_cache();
                        regions.begin_regions();
                        regions.step_regions(1).unwrap();
                    }
                },
                20_000,
            );
            let [median, least, most] = region.map(|time| time / 10.0);
            let run = measure(|packets| run_regions(&mut regions, packets), 20_000_000);
            println!(
                "[speed] host={} {name}, compilation of a region at {level:?}: {median:.1} us ({least:.1} to {most:.1}), {:.3} ns/packet",
                std::env::consts::ARCH,
                run[0],
            );
        }
    }
}

/// Speed of a program from a file, for example of compiled C code. The raw
/// image named by `RAX_HEXAGON_IMAGE` is loaded and entered at 0x1000.
#[test]
#[ignore = "measures time"]
fn speed_of_an_image() {
    let Some(path) = std::env::var_os("RAX_HEXAGON_IMAGE") else {
        println!("[speed] RAX_HEXAGON_IMAGE is not set");
        return;
    };
    let image = std::fs::read(path).expect("image");
    for (engine, level, packets) in [
        ("interpreter", None, 400_000),
        ("regions at O0", Some(OptLevel::O0), 40_000_000),
        ("regions at O2", Some(OptLevel::O2), 40_000_000),
    ] {
        let mut cpu = start(&[]);
        cpu.mem
            .write_slice(&image, GuestAddress(CODE.into()))
            .unwrap();
        cpu.jit.enabled = level.is_some();
        cpu.jit.region_options.level = level.unwrap_or(OptLevel::O0);
        let begin = Instant::now();
        run_regions(&mut cpu, 1_000_000);
        println!(
            "[speed] host={} {engine}: {:.1} ms for the first million packets",
            std::env::consts::ARCH,
            begin.elapsed().as_secs_f64() * 1e3,
        );
        let [median, least, most] = measure(|packets| run_regions(&mut cpu, packets), packets);
        println!(
            "[speed] host={} {engine}: {median:.3} ns/packet ({least:.3} to {most:.3}), {:?}",
            std::env::consts::ARCH,
            cpu.jit_stats(),
        );
        if level != Some(OptLevel::O0) {
            continue;
        }
        // The VMM runs 32768 packets in a turn, and fewer until the next
        // event of a device.
        for slice in [32_768, 4096] {
            let [median, least, most] =
                measure(|packets| run_slices(&mut cpu, packets, slice), packets);
            println!(
                "[speed] host={} {engine}, slices of {slice} packets: {median:.3} ns/packet ({least:.3} to {most:.3})",
                std::env::consts::ARCH,
            );
        }
    }
}

/// Programs with faults, interrupts and changes of their address space. They
/// need far more of them than an operating system does.
#[test]
#[ignore = "measures time"]
fn speed_of_systems() {
    let new = |code| Program::new(HexagonIsa::V68, code);
    let mut sections = CRITICAL.to_vec();
    sections[COUNT_GUEST] = 0x7f00_c000; // { nop }
    for (name, program) in [
        (
            "sections without interrupts",
            Program {
                mode: Mode::Virtual(SAVED_TICK, AddressSpace::Bootstrap),
                ..new(&sections)
            },
        ),
        (
            "a system call every 100 packets",
            Program {
                mode: Mode::Virtual(SERVICE, AddressSpace::Table(0x8000)),
                ..new(SYSTEM_CALLS)
            },
        ),
        (
            "a page table with a page fault for every page",
            Program {
                mode: Mode::Virtual(PAGER, AddressSpace::Table(0x8000)),
                ..new(PAGED_USER)
            },
        ),
        (
            "timer interrupts",
            Program {
                mode: Mode::Virtual(TICK, AddressSpace::Bootstrap),
                ..new(INTERRUPTED)
            },
        ),
        (
            "a Monitor with a user program",
            Program {
                mode: Mode::Monitor(MONITOR_EVENTS),
                ..new(MONITOR)
            },
        ),
        ("reads of counters", new(COUNTED)),
        (
            "reads of the time",
            Program {
                mode: Mode::Virtual(SAVED_TICK, AddressSpace::Bootstrap),
                ..new(TIMED)
            },
        ),
        (
            "a Monitor that polls interrupts and cycles",
            Program {
                mode: Mode::Monitor(&[]),
                ..new(POLLED)
            },
        ),
    ] {
        for (engine, packets) in [(Engine::Interpreter, 100_000), (Engine::Regions, 1_000_000)] {
            let mut machine = program.start(engine);
            load_system(&machine.ram);
            machine.cpu.jit.region_threshold = HOT_REGION;
            let times = measure(|packets| run_regions(&mut machine.cpu, packets), packets);
            let [median, least, most] = times;
            println!(
                "[speed] host={} {name}, {engine:?}: {median:.1} ns/packet ({least:.1} to {most:.1}), {:?}",
                std::env::consts::ARCH,
                machine.cpu.jit_stats(),
            );
        }
    }
}

/// Print the speed of one CPU in regions and in single packets, which is what
/// it has while regions are not allowed.
fn compare_with_single_packets(name: &str, new: impl Fn() -> HexagonVcpu) {
    let mut single = new();
    let packet = measure(
        |packets| {
            for _ in 0..packets {
                single.step_hot().unwrap();
            }
        },
        400_000,
    );
    let mut regions = new();
    let native = measure(|packets| run_regions(&mut regions, packets), 20_000_000);
    for (engine, [median, least, most]) in [("single packets", packet), ("regions", native)] {
        println!(
            "[speed] host={} {name}, {engine}: {median:.3} ns/packet ({least:.3} to {most:.3})",
            std::env::consts::ARCH,
        );
    }
}

/// The same for a CPU whose memory another one can use. An idle one is enough
/// for the order of the packets.
fn compare_in_shared_memory(name: &str, code: &[u32]) {
    let peers = std::cell::RefCell::new(Vec::new());
    compare_with_single_packets(&format!("{name}, shared memory"), || {
        let cpu = start(code);
        let (ram, endian) = (Arc::clone(&cpu.mem), Endianness::Little);
        let peer = HexagonVcpu::new(1, ram, HexagonIsa::V68, endian);
        peers.borrow_mut().push(peer);
        cpu
    });
}

#[test]
#[ignore = "measures time"]
fn speed_of_locked_accesses() {
    compare_with_single_packets("locked additions", || start(ADDITIONS));
    compare_in_shared_memory("locked additions", ADDITIONS);
}

/// Programs under conditions that change the code of the regions or stop them
/// often.
#[test]
#[ignore = "measures time"]
fn speed_of_special_conditions() {
    for (name, code) in [
        ("scalar dot product", DOT_PRODUCT),
        ("calls and returns", CALLS),
        ("HVX filter", VECTOR_FILTER),
        ("HVX tables", TABLES),
    ] {
        compare_with_single_packets(&format!("{name}, big-endian"), || {
            start_as(code, Endianness::Big)
        });
        compare_in_shared_memory(name, code);
    }
    compare_with_single_packets("HVX tables, masks of bytes", || {
        start(&tables_with_byte_masks())
    });
    for (name, code) in [("DMA transfers", TRANSFER), ("FP traps", TRAPS)] {
        compare_with_single_packets(name, || {
            let machine = Program::new(HexagonIsa::V68, code).start(Engine::Regions);
            load_leaf(&machine.ram, Endianness::Little);
            machine.cpu
        });
    }
}

#[test]
#[ignore = "measures time"]
fn speed_of_kernels() {
    for (name, code) in [
        ("scalar dot product", DOT_PRODUCT),
        ("calls and returns", CALLS),
        ("HVX filter", VECTOR_FILTER),
        ("HVX QFloat filter", QFLOAT_FILTER),
        ("HVX tables", TABLES),
    ] {
        let mut interpreter = start(code);
        interpreter.jit.enabled = false;
        let direct = measure(|packets| run_regions(&mut interpreter, packets), 400_000);
        let mut single = start(code);
        let packet = measure(
            |packets| {
                for _ in 0..packets {
                    assert!(single.step_hot().unwrap().is_none());
                }
            },
            400_000,
        );
        let mut loops = start(code);
        loops.jit.region_options.simd = false;
        let cells = measure(|packets| run_regions(&mut loops, packets), 20_000_000);
        let mut regions = start(code);
        let native = measure(|packets| run_regions(&mut regions, packets), 100_000_000);
        for (engine, [median, least, most]) in [
            ("interpreter", direct),
            ("single packets", packet),
            ("regions without SIMD", cells),
            ("regions", native),
        ] {
            println!(
                "[speed] host={} {name}, {engine}: {median:.3} ns/packet ({least:.3} to {most:.3})",
                std::env::consts::ARCH,
            );
        }
    }
}
