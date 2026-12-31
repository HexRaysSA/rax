//! Compares what a recording restores with the machine itself.
//!
//! The registers and the memory come from the CPUs and the memory of the
//! machine, without anything of the recorder. The recording only shows where
//! they belong, because it tells when the state of a CPU was saved.

mod arm32;
mod paged;

use super::*;
use crate::config::{Arm32BoardKind, CliConfig, ImageAccess, ImageAttachment, MemorySize};
use crate::runtime::Vmm;
use crate::snapshot::{SnapshotBundle, SnapshotConfig};
use crate::vcpu::CpuState;
use paged::Guest;
use rax_core::timing::ClockMode;
use rax_record::audit::{audit, states};
use rax_record::chunk::Event;
use rax_record::file::{Lane, Profile, Recording};
use rax_record::session::Feature;
use rax_record::system::Stored;
use std::collections::VecDeque;
use std::path::{Path, PathBuf};
use vm_memory::{Bytes, GuestAddress, GuestMemoryMmap};

/// The registers of a CPU in the order of the cells of a recording.
struct Registers {
    counter: u64,
    /// Whether the cell belongs to a vector or floating-point register, and its
    /// contents.
    cells: Vec<(bool, u64)>,
}

impl Registers {
    fn of(cpu: &CpuState) -> Self {
        let scalar = |cell: u64| (false, cell);
        let vector = |cell: u64| (true, cell);
        match cpu {
            CpuState::X86_64(state) => {
                let regs = &state.regs;
                let general = [
                    regs.rax, regs.rcx, regs.rdx, regs.rbx, regs.rsp, regs.rbp, regs.rsi, regs.rdi,
                    regs.r8, regs.r9, regs.r10, regs.r11, regs.r12, regs.r13, regs.r14, regs.r15,
                ];
                // The recording leaves out the resume flag.
                let flags = regs.rflags & !(1 << 16);
                let others = [flags, state.sregs.fs.base, state.sregs.gs.base];
                let halves = regs.xmm.iter().zip(&regs.ymm_high);
                let vectors = halves.flat_map(|(low, high)| [low[0], low[1], high[0], high[1]]);
                let scalars = general.into_iter().chain(others).map(scalar);
                Self {
                    counter: regs.rip,
                    cells: scalars.chain(vectors.map(vector)).collect(),
                }
            }
            CpuState::Aarch64(state) => {
                let regs = &state.regs;
                let others = [regs.sp, regs.pstate, state.sregs.tpidr_el0];
                let scalars = regs.x.into_iter().chain(others).map(scalar);
                let vectors = regs.v.into_iter().flatten().map(vector);
                Self {
                    counter: regs.pc,
                    cells: scalars.chain(vectors).collect(),
                }
            }
            CpuState::RiscV(state) => {
                let regs = &state.regs;
                let control = scalar(u64::from(regs.fcsr));
                let general = regs.x.into_iter().skip(1).map(scalar);
                let floating = regs.f.into_iter().map(vector);
                Self {
                    counter: regs.pc,
                    cells: general.chain(floating).chain([control]).collect(),
                }
            }
            CpuState::Aarch32(state) => {
                let regs = &state.regs;
                let others = [regs.sp, regs.lr, regs.cpsr];
                let scalars = regs.r.into_iter().chain(others);
                let halves = regs.s.chunks_exact(2);
                let lower = halves.map(|half| u64::from(half[0]) | u64::from(half[1]) << 32);
                let vectors = lower.chain(regs.d_high).map(vector);
                Self {
                    counter: regs.pc.into(),
                    cells: scalars
                        .map(|cell| scalar(cell.into()))
                        .chain(vectors)
                        .collect(),
                }
            }
            _ => panic!("this CPU has no such test"),
        }
    }
}

/// What a machine had at one moment.
struct Seen {
    cpus: Vec<Registers>,
    /// Physical addresses and contents.
    memory: Vec<(u64, Vec<u8>)>,
}

impl Seen {
    fn load(path: &Path) -> Self {
        let snapshot = SnapshotBundle::load(path).unwrap();
        let cpus = snapshot.cpus().unwrap().entries().iter();
        let physical = snapshot.physical_memory().unwrap();
        let regions: Vec<_> = physical.layout().collect();
        let memory: Vec<_> = regions
            .iter()
            .map(|&(start, length)| (GuestAddress(start), length as usize))
            .collect();
        let memory = GuestMemoryMmap::from_ranges(&memory).unwrap();
        physical.restore(&memory).unwrap();
        Self {
            cpus: cpus.map(|cpu| Registers::of(&cpu.state)).collect(),
            memory: read(&memory, &regions),
        }
    }

    /// The byte at a physical address. Fails if the machine has none there.
    fn byte(&self, address: u64) -> u8 {
        let mut regions = self.memory.iter();
        let found = regions.find_map(|(start, bytes)| {
            let offset = address.checked_sub(*start)?;
            bytes.get(offset as usize)
        });
        *found.unwrap_or_else(|| panic!("the memory at {address:#x} was not saved"))
    }
}

fn read(memory: &GuestMemoryMmap, regions: &[(u64, u64)]) -> Vec<(u64, Vec<u8>)> {
    let read = |&(start, length): &(u64, u64)| {
        let mut bytes = vec![0; length as usize];
        memory.read_slice(&mut bytes, GuestAddress(start)).unwrap();
        (start, bytes)
    };
    regions.iter().map(read).collect()
}

/// A place in a lane at which the state of the machine was saved.
struct Place {
    /// Number of the instruction that follows.
    position: u64,
    /// What the machine has stored between this place and the instruction.
    later: Vec<(u64, u64)>,
    /// Whether an interrupt or another exception came first, which also changes
    /// the registers.
    is_interrupted: bool,
}

fn places(recording: &Recording<'_>, lane: &Lane) -> VecDeque<Place> {
    let mut found: VecDeque<Place> = VecDeque::new();
    for number in 0..lane.chunks() {
        let chunk = recording.chunk(lane, number).unwrap();
        for (at, event) in &chunk.events {
            let position = chunk.base() + u64::from(*at);
            let Event::Other { code, payload } = event else {
                continue;
            };
            let event = SystemEvent::decode(*code, payload).unwrap().unwrap();
            if let SystemEvent::Cpu {
                number: 0,
                change: Change::Saved,
            } = event
            {
                found.push_back(Place {
                    position,
                    later: Vec::new(),
                    is_interrupted: false,
                });
                continue;
            }
            let Some(last) = found.back_mut().filter(|last| last.position == position) else {
                continue;
            };
            match event {
                SystemEvent::Exception(_) => last.is_interrupted = true,
                SystemEvent::Stored { address, stored } => {
                    let length = match stored {
                        Stored::Bytes(bytes) => bytes.len() as u64,
                        Stored::Unknown(length) => length,
                    };
                    last.later.push((address, length));
                }
                _ => {}
            }
        }
    }
    found
}

/// Address and bytes of the instruction at `position`, or `None` behind the last
/// one.
fn code(recording: &Recording<'_>, lane: &Lane, position: u64) -> Option<(u64, Vec<u8>)> {
    let forms = recording.forms(lane).unwrap();
    let chunk = recording.chunk(lane, lane.chunk_of(position)?).unwrap();
    let path = chunk.path().unwrap();
    let form = path.get((position - chunk.base()) as usize)?;
    let site = &forms[chunk.forms[*form as usize] as usize].site;
    Some((site.address, site.bytes.clone()))
}

/// What [`compare`] has found.
#[derive(Debug, Default)]
struct Compared {
    /// States whose registers are the same.
    states: usize,
    /// Bytes that are the same, counted for each state.
    bytes: u64,
    /// Bytes of instructions that the memory has where the recording puts them.
    code: u64,
    /// Bytes that a recording with checkpoints does not know. A device answers
    /// there.
    unknown: u64,
}

/// Fails unless the recording restores the registers and the memory that the
/// machine had. `next` returns what it had at the next place.
fn compare(
    recording: &Recording<'_>,
    guest: Option<&Guest>,
    mut next: impl FnMut() -> Seen,
) -> Compared {
    let capabilities = recording.config.capabilities;
    for needed in [
        Capabilities::REGISTERS,
        Capabilities::READS,
        Capabilities::WRITES,
        Capabilities::EXTERNAL_WRITES,
        Capabilities::TRANSLATIONS,
    ] {
        assert!(capabilities.contains(needed), "{capabilities:?}");
    }
    let has_vectors = capabilities.contains(Capabilities::VECTORS);
    let [lane] = &*recording.lanes else {
        panic!("{} lanes", recording.lanes.len());
    };
    let mut left = places(recording, lane);
    let last = left.back().unwrap().position;
    let mut compared = Compared::default();
    states(recording, lane, |state| {
        let position = state.position();
        while left.front().is_some_and(|place| place.position == position) {
            let place = left.pop_front().unwrap();
            let mut seen = next();
            let expected = seen.cpus.swap_remove(state.context() as usize);
            // The walk through all instructions knows the registers, but not the
            // address. It is read again from time to time.
            if !place.is_interrupted {
                compared.states += 1;
                let is_checked = !seen.memory.is_empty();
                let code = is_checked.then(|| code(recording, lane, position));
                if let Some((address, bytes)) = code.flatten() {
                    assert_eq!(address, expected.counter, "at {position}");
                    for (address, byte) in (address..).zip(bytes) {
                        if let Some(found) = state.byte(address) {
                            assert_eq!(found, byte, "code {address:#x} at {position}");
                            compared.code += 1;
                        }
                    }
                }
                for (number, (is_vector, cell)) in (0..).zip(expected.cells) {
                    if has_vectors || !is_vector {
                        let found = state.registers().get(number);
                        assert_eq!(found, Some(cell), "cell {number} at {position}");
                    }
                }
            }
            if seen.memory.is_empty() {
                continue;
            }
            if capabilities.contains(Capabilities::CHECKPOINTS) {
                for (start, bytes) in &seen.memory {
                    for (address, expected) in (*start..).zip(bytes) {
                        let Some(found) = state.physical_byte(address) else {
                            compared.unknown += 1;
                            continue;
                        };
                        compared.bytes += 1;
                        let is_later = |later: &(u64, u64)| address.wrapping_sub(later.0) < later.1;
                        assert!(
                            found == *expected || place.later.iter().any(is_later),
                            "{address:#x} at {position}: {found:#x} instead of {expected:#x}"
                        );
                    }
                }
                continue;
            }
            for (address, found) in state.physical_memory() {
                compared.bytes += 1;
                let expected = seen.byte(address);
                let is_later = |later: &(u64, u64)| address.wrapping_sub(later.0) < later.1;
                assert!(
                    found == expected || place.later.iter().any(is_later),
                    "{address:#x} at {position}: {found:#x} instead of {expected:#x}"
                );
            }
        }
        if let Some(guest) = guest.filter(|_| position == last) {
            for &address in guest.known {
                assert_ne!(state.physical_byte(address), None, "{address:#x}");
            }
            for &(address, frame) in guest.pages {
                let page = state.page(address).map(|page| page.frame);
                assert_eq!(page, Some(frame), "{address:#x}");
            }
        }
    })
    .unwrap();
    assert!(left.is_empty(), "{} places are left", left.len());
    let audit = audit(recording).unwrap().unwrap();
    assert_eq!(audit.contradictions, 0, "{audit:?}");
    compared
}

/// A directory that exists until this value is dropped.
struct Directory(PathBuf);

impl Drop for Directory {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

/// Runs `guest` one instruction at a time while it is recorded with `profile` and
/// the vector registers. Returns the recording and what the machine had before
/// each step.
fn step(guest: &Guest, profile: Profile) -> (Vec<u8>, Vec<Seen>) {
    let name = format!("rax-vm-recording-{}", std::process::id());
    let directory = Directory(std::env::temp_dir().join(name));
    std::fs::create_dir(&directory.0).unwrap();
    let [kernel, disk, file] = ["kernel", "disk", "rxt"].map(|name| directory.0.join(name));
    std::fs::write(&kernel, &guest.image).unwrap();
    let tree = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../guests/microkernel/dtb/s3c6410-smdk6410.dtb"
    );
    let options = CliConfig {
        arch: Some(guest.arch),
        arm_board: (guest.arch == ArchKind::Armv5tej).then_some(Arm32BoardKind::VersatilePb),
        arm_dtb: (guest.arch == ArchKind::Armv7a).then(|| tree.into()),
        backend: Some(BackendKind::Emulator),
        memory: Some(MemorySize(128 << 20)),
        clock_mode: Some(ClockMode::Retired),
        kernel: Some(kernel),
        pci_devices: guest.has_disk,
        ..CliConfig::default()
    };
    let mut config = VmConfig::from_sources(options, None).unwrap();
    if guest.has_disk {
        std::fs::write(&disk, [0xb9; 16384]).unwrap();
        let image = ImageAttachment::capture(&disk, ImageAccess::CopyOnWrite, 16384);
        config.storage.ahci = Some(image.unwrap());
    }
    let mut vm = Vmm::new(config).unwrap();
    let settings = Settings {
        profile,
        with: vec![Feature::Vectors],
        // The first registers of a chunk come from the recorder, not from the
        // changes, so there should be several chunks. The same is true for
        // checkpoints.
        chunk_instructions: 1000,
        repeats_checkpoints: true,
        ..Settings::new(file.clone())
    };
    assert_eq!(vm.record(settings).unwrap(), None);
    // A turn ends where a snapshot is due. Nobody takes one here.
    vm.snapshot_config = Some(SnapshotConfig {
        interval: 1,
        ..SnapshotConfig::default()
    });
    let regions: Vec<_> = guest
        .memory
        .iter()
        .map(|&(start, length)| (start, length as u64))
        .collect();
    // As in a normal run, the devices use the clock of the machine.
    let _timing = vm.timing_context.enter();
    let mut seen = Vec::new();
    while !vm.pc_powered_off() {
        // The recording begins with the first instruction. It has no place for
        // what comes before.
        if vm.coordinator.retired != 0 {
            // Comparing the memory takes long, so it gets rarer.
            let count = seen.len();
            let has_memory = count % (count / 128 + 1).next_power_of_two() == 0;
            let regions = if has_memory { &*regions } else { &[] };
            seen.push(Seen {
                cpus: vec![Registers::of(&vm.vcpus[0].get_state().unwrap())],
                memory: read(vm.guest_mem.memory(), regions),
            });
            vm.change_cpu(0, Change::Saved);
        }
        if let Some(turn) = vm.execute_turn().unwrap()
            && vm.apply_execution_turn(turn, false).unwrap_or_else(|_| {
                panic!("the machine has failed after {} steps", seen.len());
            })
        {
            break;
        }
        vm.last_snapshot_insn = vm.coordinator.retired;
    }
    let totals = detach().unwrap().unwrap();
    assert_eq!(totals.omitted, 0);
    drop(vm);
    (std::fs::read(&file).unwrap(), seen)
}

/// A recording belongs to the process, and other tests run machines too.
/// Returns `false` after the test `name` has passed in a process of its own.
fn is_alone(name: &str) -> bool {
    const ALONE: &str = "RAX_TEST_ALONE";
    if std::env::var_os(ALONE).is_some() {
        return true;
    }
    let module = module_path!().split_once("::").unwrap().1;
    let output = std::process::Command::new(std::env::current_exe().unwrap())
        .args([&format!("{module}::{name}"), "--exact", "--nocapture"])
        .env(ALONE, "1")
        // Other machines do not know this one. Its CPUs handle their traps.
        .env("RAX_MACHINE", "riscv-virt")
        .output()
        .unwrap();
    let text = String::from_utf8_lossy(&output.stdout);
    let errors = String::from_utf8_lossy(&output.stderr);
    assert!(output.status.success(), "{text}{errors}");
    assert!(text.contains("1 passed"), "there is no test {name}");
    println!("{text}");
    false
}

fn check(guest: &Guest) {
    for profile in [Profile::Standard, Profile::Full] {
        let (bytes, seen) = step(guest, profile);
        let recording = Recording::open(&bytes).unwrap();
        assert!(recording.is_complete());
        recording.verify(|_| true).unwrap();
        let count = seen.len();
        let mut seen = seen.into_iter();
        let compared = compare(&recording, Some(guest), || seen.next().unwrap());
        assert_eq!(seen.len(), 0);
        println!(
            "{profile:?}: {} bytes, {count} steps, {compared:?}",
            bytes.len()
        );
        // Few steps deliver an interrupt.
        assert!(compared.states + 10 > count, "{compared:?} of {count}");
        assert!(compared.bytes > 10_000, "{compared:?}");
        assert_eq!(compared.unknown, 0);
        if profile == Profile::Full {
            // Checkpoints have the instructions, too.
            assert!(compared.code > 100, "{compared:?}");
            check_registers(&recording, guest);
        }
    }
}

/// Every chunk begins with the system registers of the CPU, except for the first
/// one, which has them behind its first instruction.
fn check_registers(recording: &Recording<'_>, guest: &Guest) {
    let lane = &recording.lanes[0];
    for number in 0..lane.chunks() {
        let chunk = recording.chunk(lane, number).unwrap();
        let mut found = chunk.events.iter().filter_map(|(at, event)| {
            let Event::Other { code, payload } = event else {
                return None;
            };
            match SystemEvent::decode(*code, payload).unwrap()? {
                SystemEvent::Registers { context, registers } => Some((*at, context, registers)),
                _ => None,
            }
        });
        let (at, context, registers) = found.next().unwrap();
        assert_eq!((at, context), (u32::from(number == 0), 0), "chunk {number}");
        assert!(found.next().is_none());
        let (name, length) = match guest.arch {
            ArchKind::X86_64 => ("cr3", 8),
            ArchKind::Riscv64 => ("satp", 8),
            ArchKind::Aarch64 => ("ttbr0_el1", 8),
            _ => ("ttbr0", 4),
        };
        let register = registers.iter().find(|register| register.name == name);
        assert_eq!(register.unwrap().bytes.len(), length);
    }
}

#[test]
fn a_recording_restores_every_state_of_an_x86_machine() {
    if is_alone("a_recording_restores_every_state_of_an_x86_machine") {
        check(&paged::x86_64());
    }
}

#[test]
fn a_recording_restores_every_state_of_an_aarch64_machine() {
    if is_alone("a_recording_restores_every_state_of_an_aarch64_machine") {
        check(&paged::aarch64());
    }
}

#[test]
fn a_recording_restores_every_state_of_a_riscv_machine() {
    if is_alone("a_recording_restores_every_state_of_a_riscv_machine") {
        check(&paged::riscv64());
    }
}

#[test]
fn a_recording_restores_every_state_of_an_armv6_machine() {
    if is_alone("a_recording_restores_every_state_of_an_armv6_machine") {
        check(&arm32::armv6());
    }
}

#[test]
fn a_recording_restores_every_state_of_an_armv5_machine() {
    if is_alone("a_recording_restores_every_state_of_an_armv5_machine") {
        check(&arm32::armv5());
    }
}

/// Checks files that somebody has made with the command line:
/// `RAX_TEST_RECORDING` is a recording, and `RAX_TEST_SNAPSHOTS` is the
/// directory that has exactly its snapshots. Without them there is nothing to
/// check, also when somebody runs all ignored tests.
#[test]
#[ignore = "needs a recording and its snapshots"]
fn a_recording_restores_the_state_of_its_snapshots() {
    let path = |name| std::env::var_os(name).map(PathBuf::from);
    let (Some(recording), Some(snapshots)) =
        (path("RAX_TEST_RECORDING"), path("RAX_TEST_SNAPSHOTS"))
    else {
        eprintln!("skipping: RAX_TEST_RECORDING and RAX_TEST_SNAPSHOTS are not set");
        return;
    };
    let bytes = std::fs::read(recording).unwrap();
    let files = std::fs::read_dir(snapshots).unwrap();
    let mut files: Vec<_> = files.map(|file| file.unwrap().path()).collect();
    files.sort();
    let mut files = files.iter();
    let recording = Recording::open(&bytes).unwrap();
    let compared = compare(&recording, None, || Seen::load(files.next().unwrap()));
    assert_eq!(files.len(), 0);
    println!("{compared:?}");
}
