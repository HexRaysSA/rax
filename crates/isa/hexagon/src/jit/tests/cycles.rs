//! Host cycles and instructions per guest packet. Other work of the machine
//! changes them much less than the time that `speed` measures. Run the ignored
//! test of an optimized build with `--nocapture --test-threads=1`.
use super::counters::{COUNTED, POLLED, TICKS, TIMED};
use super::programs::*;
use super::runs::{Engine, Mode, Program, load_system};
use super::services::ADDITIONS;
use super::windows::{WINDOWS, open_windows};
use super::*;
use crate::hvm::mmu::AddressSpace;
use crate::jit::regions::HOT_REGION;

const SAMPLES: usize = 7;

/// Instructions and cycles that this process has used.
#[cfg(target_os = "macos")]
fn used() -> Option<[u64; 2]> {
    use std::ffi::c_int;

    /// `RUSAGE_INFO_V4` and the size of `struct rusage_info_v4` in cells of 64
    /// bits, from `<sys/resource.h>`.
    const FLAVOR: c_int = 4;
    const CELLS: usize = 37;
    const INSTRUCTIONS: usize = 31;
    const CYCLES: usize = 32;
    unsafe extern "C" {
        fn proc_pid_rusage(process: c_int, flavor: c_int, buffer: *mut u64) -> c_int;
    }
    let mut info = [0; CELLS];
    // SAFETY: The function writes one record of the requested flavor, which
    // has the size of `info` and only consists of integers.
    let status = unsafe { proc_pid_rusage(std::process::id() as c_int, FLAVOR, info.as_mut_ptr()) };
    (status == 0).then(|| [info[INSTRUCTIONS], info[CYCLES]])
}

#[cfg(not(target_os = "macos"))]
fn used() -> Option<[u64; 2]> {
    None
}

/// Whether to measure the kernel with this name. `RAX_HEXAGON_KERNEL` can hold
/// a part of the names of interest.
fn is_selected(name: &str) -> bool {
    std::env::var("RAX_HEXAGON_KERNEL").is_ok_and(|part| name.contains(&part))
        || std::env::var_os("RAX_HEXAGON_KERNEL").is_none()
}

/// Print the smallest number of cycles per packet of several runs.
fn count(name: &str, packets: u64, mut run: impl FnMut(u64)) {
    // Compile everything before the first sample.
    run(400_000);
    let mut best = [f64::MAX; 2];
    // More samples give a profiler something to look at.
    let samples = std::env::var("RAX_HEXAGON_SAMPLES").ok();
    let samples = samples.and_then(|samples| samples.parse().ok());
    for _ in 0..samples.unwrap_or(SAMPLES) {
        let Some(before) = used() else {
            println!("[cycles] the host does not count them");
            return;
        };
        run(packets);
        let after = used().expect("counters of the process");
        let sample = [1, 0].map(|index| (after[index] - before[index]) as f64 / packets as f64);
        if sample[0] < best[0] {
            best = sample;
        }
    }
    let [cycles, instructions] = best;
    println!(
        "[cycles] host={} {name}: {cycles:.2} cycles, {instructions:.2} instructions",
        std::env::consts::ARCH,
    );
}

fn run(cpu: &mut HexagonVcpu, packets: u64, slice: u64) {
    let mut left = packets;
    while left != 0 {
        let packets = left.min(slice);
        cpu.begin_regions();
        let mut rest = packets;
        while rest != 0 {
            rest -= cpu.step_regions(rest).unwrap().0;
        }
        left -= packets;
    }
}

#[test]
#[ignore = "measures cycles"]
fn measure_cycles_of_regions() {
    let new = |code| Program::new(HexagonIsa::V68, code);
    for (name, code) in [
        ("scalar dot product", DOT_PRODUCT),
        ("calls and returns", CALLS),
        ("HVX filter", VECTOR_FILTER),
        ("HVX QFloat filter", QFLOAT_FILTER),
        ("HVX tables", TABLES),
        ("control flow", FLOW),
        ("predicated accesses", CONDITIONAL),
        ("opposite predicates", CHOICES),
        ("locked additions", ADDITIONS),
        ("scalar floating point", FLOATS),
    ]
    .into_iter()
    .filter(|(name, _)| is_selected(name))
    {
        let mut machine = new(code).start(Engine::Regions);
        for slice in [100_000, 4096] {
            count(
                &format!("{name}, slices of {slice}"),
                8_000_000,
                |packets| {
                    run(&mut machine.cpu, packets, slice);
                },
            );
        }
        check_kernel(name, &machine.cpu);
    }
    let virtual_machine = |code, vectors, map| Program {
        mode: Mode::Virtual(vectors, map),
        ..new(code)
    };
    let monitor = |code, vectors| Program {
        mode: Mode::Monitor(vectors),
        ..new(code)
    };
    let table = AddressSpace::Table(0x8000);
    let local_tables = [LOCAL_MEMORY, TABLES].concat();
    for (name, program) in [
        ("HVX tables in local memory", monitor(&local_tables, &[])),
        (
            "system calls",
            virtual_machine(SYSTEM_CALLS, SERVICE, table),
        ),
        ("page faults", virtual_machine(PAGED_USER, PAGER, table)),
        (
            "timer interrupts",
            virtual_machine(INTERRUPTED, TICK, AddressSpace::Bootstrap),
        ),
        ("a Monitor with a user", monitor(MONITOR, MONITOR_EVENTS)),
        ("reads of counters", new(COUNTED)),
        ("reads of the timer", new(TICKS)),
        (
            "reads of the time",
            virtual_machine(TIMED, SAVED_TICK, AddressSpace::Bootstrap),
        ),
        ("a polling Monitor", monitor(POLLED, &[])),
        ("moved windows", monitor(WINDOWS, &[])),
    ]
    .into_iter()
    .filter(|(name, _)| is_selected(name))
    {
        let mut machine = program.start(Engine::Regions);
        if program.code == WINDOWS {
            open_windows(&mut machine, false, 1);
        } else {
            load_system(&machine.ram);
        }
        machine.cpu.jit.region_threshold = HOT_REGION;
        count(name, 4_000_000, |packets| {
            run(&mut machine.cpu, packets, 100_000);
        });
        check_kernel(name, &machine.cpu);
    }
    let name = "a refused system instruction";
    if is_selected(name) {
        // The host gets the exception, and the instruction runs again.
        const TLBW: u32 = 0x6c00_c200;
        let mut machine = new(&[TLBW]).start(Engine::Regions);
        count(name, 400_000, |packets| {
            run(&mut machine.cpu, packets, 100_000)
        });
        assert_eq!(machine.cpu.instruction_count(), 0);
    }
}

/// `run` ignores exits. A program that needs another mode would only measure
/// how often its first instruction is refused.
fn check_kernel(name: &str, cpu: &HexagonVcpu) {
    let stats = cpu.jit_stats();
    assert_ne!(stats.region_packets, 0, "{name}: {stats:?}");
}

/// The same for the image that `RAX_HEXAGON_IMAGE` names, which `speed`
/// describes.
#[test]
#[ignore = "measures cycles"]
fn measure_cycles_of_an_image() {
    let Some(path) = std::env::var_os("RAX_HEXAGON_IMAGE") else {
        println!("[cycles] RAX_HEXAGON_IMAGE is not set");
        return;
    };
    let image = std::fs::read(path).expect("image");
    let mut machine = Program::new(HexagonIsa::V68, &[]).start(Engine::Regions);
    machine
        .ram
        .write_slice(&image, GuestAddress(CODE.into()))
        .unwrap();
    machine.cpu.jit.region_threshold = HOT_REGION;
    for slice in [100_000, 32_768, 4096] {
        count(
            &format!("image, slices of {slice}"),
            20_000_000,
            |packets| run(&mut machine.cpu, packets, slice),
        );
    }
    println!("[cycles] {:?}", machine.cpu.jit_stats());
}
