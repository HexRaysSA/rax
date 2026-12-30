//! Compares the registers and the memory that a recording restores with those
//! that a debugger sees while the same process runs.
//!
//! The debugger interface reads the CPU and the memory of the process, and does
//! not use anything of the recorder. Each step of the debugger is one turn of
//! one instruction. A turn can do something else, for example deliver a signal,
//! so the debugger sees all states that the recording has, and a few others.

use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::AtomicBool;

use rax::user::debug::{UserDebugRunResult, UserDebugTarget};
use rax::user::linux::loader::ImageFile;
use rax::user::linux::{LinuxConfig, LinuxProcess};
use rax::user::mm::{Backing, Vma};
use rax::user::recording::{self, Settings};
use rax::user::sched::UserThreadingMode;
use rax_core::guest::ArchKind;
use rax_record::audit::{State, audit, states};
use rax_record::file::Profile;
use rax_record::session::Feature;
use rax_record::system::SystemEvent;

use super::fixtures::{ARM, COMPAT, I386, THUMB};
use super::recorded::{open, read, system};
use super::support::fixtures;

/// Holds the program that the test process has to run. A recording belongs to a
/// whole process, so each program gets a new one.
const PROGRAM: &str = "RAX_TEST_STATE_PROGRAM";
/// Set if the recording has to have checkpoints.
const CHECKPOINTS: &str = "RAX_TEST_STATE_CHECKPOINTS";

const NAME: &str = "state::a_recording_restores_what_a_debugger_sees";

/// The most states between two instructions of a thread that a recording does
/// not have.
const MOST_OTHERS: usize = 4;

/// The registers and the program counter of a thread, in the order of the cells
/// of a recording.
type Registers = (u64, Vec<u64>);

/// Address and contents of some memory, and whether only the process itself can
/// change it.
struct Memory {
    address: u64,
    bytes: Vec<u8>,
    is_private: bool,
}

/// A state in which the debugger has seen a thread.
struct Found {
    registers: Registers,
    memory: Vec<Memory>,
    /// After how many instructions at most the debugger sees the thread again,
    /// minus one.
    unseen: usize,
}

/// How much of the memory that the debugger has seen is in the recording.
#[derive(Debug, Default)]
struct Counts {
    compared: u64,
    known: u64,
    /// Bytes that only the process can change, but that the recording does not
    /// have.
    missing: u64,
}

impl Counts {
    fn compare(&mut self, state: &mut State<'_, '_>, found: &Memory, name: &str) {
        for (address, byte) in (found.address..).zip(&found.bytes) {
            self.compared += 1;
            let Some(restored) = state.byte(address) else {
                self.missing += u64::from(found.is_private);
                continue;
            };
            self.known += 1;
            let position = state.position();
            assert_eq!(
                restored, *byte,
                "{name}: {address:#x} at instruction {position}"
            );
        }
    }
}

fn registers(process: &LinuxProcess, thread: u64) -> Registers {
    let packet = process.read_registers(thread).unwrap();
    let word = |index: usize| u64::from_le_bytes(packet[index * 8..][..8].try_into().unwrap());
    let flags = |index: usize| {
        let bytes = packet[index * 8..][..4].try_into().unwrap();
        u64::from(u32::from_le_bytes(bytes))
    };
    match process.arch() {
        ArchKind::X86_64 => {
            // The packet has RAX, RBX, RCX, RDX, RSI, RDI, RBP and RSP.
            let first = [0, 2, 3, 1, 7, 6, 4, 5].map(word);
            // The recording leaves out the resume flag.
            let flags = flags(17) & !(1 << 16);
            let others = (8..16).map(word).chain([flags]);
            (word(16), first.into_iter().chain(others).collect())
        }
        // X0 to X30 and SP.
        ArchKind::Aarch64 => {
            let cells = (0..32).map(word).chain([flags(33)]);
            (word(32), cells.collect())
        }
        // The recording has no cell for X0, which is always zero.
        ArchKind::Riscv64 => (word(32), (1..32).map(word).collect()),
        // R0 to R14, the program counter and CPSR.
        ArchKind::Armv7a => {
            let words = packet.chunks_exact(4);
            let words = words.map(|word| u32::from_le_bytes(word.try_into().unwrap()).into());
            let mut cells: Vec<u64> = words.collect();
            // The entry address of a Thumb program is odd until it runs.
            (cells.remove(15) & !1, cells)
        }
        other => panic!("{other:?} has no such test"),
    }
}

/// Reads the memory around each address in a register, and from time to time all
/// memory that the program can change.
fn memory(process: &LinuxProcess, registers: &Registers, is_all: bool) -> Vec<Memory> {
    let space = process.address_space();
    let around = registers.1.iter().map(|value| (value & !63, 64));
    let mut ranges: Vec<(u64, u64)> = around.collect();
    let regions = space.layout().0;
    if is_all {
        let is_changeable = |vma: &&Vma| {
            vma.perms.contains(rax::user::mm::Perms::WRITE) && vma.end - vma.start <= 1 << 20
        };
        let changeable = regions.iter().filter(is_changeable);
        ranges.extend(changeable.map(|vma| (vma.start, vma.end - vma.start)));
    }
    let read = |(address, length): (u64, u64)| {
        let region = regions.iter().find(|vma| vma.contains(address))?;
        // This includes files that the process cannot change.
        let is_shared = region.shared || matches!(region.backing, Backing::Shared { .. });
        let mut bytes = vec![0; length as usize];
        let is_mapped = space.read_raw(address, &mut bytes).is_ok();
        is_mapped.then_some(Memory {
            address,
            bytes,
            is_private: !is_shared && address + length <= region.end,
        })
    };
    ranges.into_iter().filter_map(read).collect()
}

/// How many instructions the next turn needs if a thread continues with
/// `registers`. RISC-V and 32-bit Arm CPUs lose their reservation between turns,
/// so the load that makes it has to run in the same turn as its store.
fn turn(process: &LinuxProcess, (address, cells): &Registers) -> usize {
    const LONGEST: usize = 64;
    let mut code = [0; LONGEST];
    let decode = match process.arch() {
        ArchKind::Riscv64 => reservation_rv64,
        ArchKind::Armv7a if cells.last().unwrap() & 0x20 != 0 => reservation_thumb,
        ArchKind::Armv7a => reservation_arm,
        _ => return 1,
    };
    let space = process.address_space();
    if space.read_raw(*address, &mut code).is_err() {
        return 1;
    }
    let mut offset = 0;
    for count in 1.. {
        let Some(bytes) = code.get(offset..offset + 4) else {
            break;
        };
        let (length, reservation) = decode(u32::from_le_bytes(bytes.try_into().unwrap()));
        match (reservation, count) {
            (Some(Reservation::Used), 2..) => return count,
            (Some(Reservation::Made), 1) | (None, 2..) => offset += length,
            _ => break,
        }
    }
    1
}

/// What an instruction does with the reservation of its CPU.
enum Reservation {
    Made,
    Used,
}

/// The length of the instruction at the start of `word`, and what it does.
fn reservation_rv64(word: u32) -> (usize, Option<Reservation>) {
    let length = if word & 3 == 3 { 4 } else { 2 };
    // An atomic instruction with its function, without its order and width.
    let reservation = match (word & 0x7f, word >> 27) {
        (0x2f, 0b00010) => Some(Reservation::Made),
        (0x2f, 0b00011) => Some(Reservation::Used),
        _ => None,
    };
    (length, reservation)
}

/// Like [`reservation_rv64`], for LDREX and STREX of all sizes in A32.
fn reservation_arm(word: u32) -> (usize, Option<Reservation>) {
    let reservation = match word & 0x0f90_0ff0 {
        0x0190_0f90 => Some(Reservation::Made),
        0x0180_0f90 => Some(Reservation::Used),
        _ => None,
    };
    (4, reservation)
}

/// Like [`reservation_arm`], for Thumb.
fn reservation_thumb(word: u32) -> (usize, Option<Reservation>) {
    let (first, second) = (word & 0xffff, word >> 16);
    let length = if first >> 11 >= 0b11101 { 4 } else { 2 };
    // Those of bytes, halfwords and doublewords share their first half with
    // table branches.
    let is_word = first & 0xffe0 == 0xe840;
    let is_other = first & 0xffe0 == 0xe8c0 && second & 0xc0 == 0x40;
    let reservation = match first & 0x10 != 0 {
        _ if !is_word && !is_other => None,
        true => Some(Reservation::Made),
        false => Some(Reservation::Used),
    };
    (length, reservation)
}

/// Runs the process to its end, and returns the different states of each thread
/// in their order.
fn debug(process: &mut LinuxProcess) -> BTreeMap<u64, Vec<Found>> {
    let is_cancelled = AtomicBool::new(false);
    let mut found: BTreeMap<u64, Vec<Found>> = BTreeMap::new();
    loop {
        let threads = process.thread_ids();
        let mut length = 1;
        for &thread in &threads {
            let registers = registers(process, thread);
            length = length.max(turn(process, &registers));
            let states = found.entry(thread).or_default();
            if states
                .last()
                .is_some_and(|last| last.registers == registers)
            {
                continue;
            }
            // Other threads can write before this one continues.
            let memory = match threads.len() == 1 && states.len().is_multiple_of(16) {
                true => memory(process, &registers, states.len().is_multiple_of(4096)),
                false => Vec::new(),
            };
            states.push(Found {
                registers,
                memory,
                unseen: 0,
            });
        }
        // Any of the threads can run.
        for thread in &threads {
            let last = found.get_mut(thread).and_then(|states| states.last_mut());
            let last = last.unwrap();
            last.unseen = last.unseen.max(length - 1);
        }
        if let UserDebugRunResult::Exited(_) = process.step_slice(length as u64, &is_cancelled) {
            return found;
        }
    }
}

/// Runs `program` in a debugger while it is recorded, and compares both.
fn check(program: &Path, has_checkpoints: bool) {
    let name = program.file_name().unwrap().to_str().unwrap();
    let directory = std::env::temp_dir().join(format!("rax-user-state-{}", std::process::id()));
    std::fs::create_dir_all(&directory).unwrap();
    let path = directory.join("state.rxt");
    let mut config = LinuxConfig::new(
        program.to_str().unwrap(),
        vec![name.as_bytes().to_vec()],
        Vec::new(),
    );
    config.cwd = directory.to_str().unwrap().into();
    config.threading_mode = UserThreadingMode::Deterministic;
    let image = ImageFile::new(std::fs::read(program).unwrap(), config.exec_path.clone());
    let mut process = LinuxProcess::spawn(config, image).unwrap();
    let settings = Settings {
        profile: Profile::Standard,
        with: has_checkpoints
            .then_some(Feature::Checkpoints)
            .into_iter()
            .collect(),
        // The first registers of a chunk come from the recorder, not from the
        // changes, so there should be several chunks.
        chunk_instructions: 5000,
        repeats_checkpoints: has_checkpoints,
        ..Settings::new(path.clone())
    };
    let advice = recording::start(settings, process.arch(), UserThreadingMode::Deterministic);
    assert_eq!(advice, Ok(None));
    let found = debug(&mut process);
    drop(process);
    recording::detach().unwrap().unwrap();
    let bytes = std::fs::read(&path).unwrap();
    std::fs::remove_dir_all(&directory).unwrap();

    let recording = open(&bytes);
    assert!(recording.is_complete());
    let [lane] = &*recording.lanes else {
        panic!("{name}: {} lanes", recording.lanes.len());
    };
    let instructions = read(&recording, lane);
    let events = system(&recording, lane);
    let deliveries = events.iter().filter_map(|(position, event)| {
        matches!(event, SystemEvent::Exception(_)).then_some(*position)
    });
    let delivered: BTreeSet<u64> = deliveries.collect();
    // By thread: how many of the states that the debugger has seen are over, and
    // how many of the next instructions belong to a turn that it has seen.
    let mut positions: BTreeMap<u64, (usize, usize)> = BTreeMap::new();
    let (mut skipped, mut unseen, mut counts) = (0, 0, Counts::default());
    states(&recording, lane, |state| {
        let position = state.position() as usize;
        let thread = state.context();
        let cells = found[&thread][0].registers.1.len() as u16;
        let values = (0..cells).map(|cell| state.registers().get(cell).unwrap());
        let restored = (instructions[position].instruction.0, values.collect());
        let seen = &found[&thread];
        let (next, hidden) = positions.entry(thread).or_default();
        let is_hidden = *hidden > 0;
        *hidden = hidden.saturating_sub(1);
        // An instruction can leave all registers as they are, a jump to itself
        // for example.
        let last = next.checked_sub(1).map(|last| &seen[last]);
        if let Some(last) = last.filter(|last| last.registers == restored) {
            *hidden = last.unseen.max(*hidden);
            return;
        }
        let mut others = seen[*next..].iter().take(MOST_OTHERS + 1);
        let Some(distance) = others.position(|found| found.registers == restored) else {
            // The turn that delivers a signal also runs the first instruction
            // of its handler.
            if is_hidden || delivered.contains(&(position as u64)) {
                unseen += 1;
                return;
            }
            let seen = seen.get(*next).map(|found| &found.registers);
            panic!("{name}: instruction {position} finds {restored:x?}, not {seen:x?}");
        };
        let found = &seen[*next + distance];
        skipped += distance;
        *next += distance + 1;
        *hidden = found.unseen;
        for memory in &found.memory {
            counts.compare(state, memory, name);
        }
    })
    .unwrap();
    let Counts {
        compared,
        known,
        missing,
    } = counts;
    assert!(!has_checkpoints || missing == 0, "{name}: {counts:?}");
    let audit = audit(&recording).unwrap().unwrap();
    assert_eq!(audit.contradictions, 0, "{name}: {audit:?}");
    // Checkpoints after the first one find what the instructions have left.
    let has_several = has_checkpoints && instructions.len() > 5000;
    assert!(!has_several || audit.compared > 10_000, "{name}: {audit:?}");
    println!(
        "{name}: {} instructions, {} bytes, {skipped} other states, {unseen} unseen states, \
         {known} of {compared} bytes known, {missing} missing",
        instructions.len(),
        bytes.len()
    );
    assert!(skipped * 100 <= instructions.len(), "{name}: {skipped}");
    assert!(known > 1000, "{name}: {known} of {compared} bytes");
}

/// Checks one program if the environment names it.
#[test]
fn a_recording_restores_what_a_debugger_sees() {
    if let Some(program) = std::env::var_os(PROGRAM) {
        let has_checkpoints = std::env::var_os(CHECKPOINTS).is_some();
        check(&PathBuf::from(program), has_checkpoints);
    }
}

#[test]
fn a_recording_restores_x86_64_programs() {
    check_programs("x86_64");
}

#[test]
fn a_recording_restores_aarch64_programs() {
    check_programs("aarch64");
}

#[test]
fn a_recording_restores_riscv64_programs() {
    check_programs("riscv64");
}

#[test]
fn a_recording_restores_i386_programs() {
    check_programs(I386);
}

#[test]
fn a_recording_restores_arm_programs() {
    check_programs(ARM);
}

#[test]
fn a_recording_restores_thumb_programs() {
    check_programs(THUMB);
}

fn check_programs(arch: &str) {
    // The threads of others wait for each other in loops that do not end with
    // turns of one instruction.
    let own = [
        "fileio",
        "mman",
        "procmem",
        "shmem",
        "signals",
        "threadexit",
    ];
    // The compatibility architectures do not have all programs.
    let others: &[&str] = match arch {
        I386 => &[],
        ARM | THUMB => &["timers"],
        _ => &["iovec", "timers"],
    };
    let own = own.iter().chain(others);
    let corpus = [
        "cf_duff_device_parser",
        "cpp_coroutine_lifetime",
        "mem_unaligned_packed",
        "simd_string_search",
        "syscall_mmap",
        "syscall_signals",
    ];
    let own = own.map(|name| fixtures().join("bin").join(arch).join(name));
    let corpus = corpus.iter().filter(|_| !COMPAT.contains(&arch));
    let corpus = corpus.map(|name| fixtures().join("programs/bin").join(arch).join(name));
    let programs: Vec<PathBuf> = own.chain(corpus).collect();
    let runs = programs
        .iter()
        .flat_map(|program| [(program, false), (program, true)]);
    for (program, has_checkpoints) in runs {
        let mut command = Command::new(std::env::current_exe().unwrap());
        command
            .args(["--exact", NAME, "--nocapture"])
            .env(PROGRAM, program);
        if has_checkpoints {
            command.env(CHECKPOINTS, "1");
        }
        let result = command.output().unwrap();
        let output = String::from_utf8_lossy(&result.stdout);
        let errors = String::from_utf8_lossy(&result.stderr);
        let label = program.display();
        assert!(result.status.success(), "{label}: {output}\n{errors}");
        assert!(output.contains("bytes known"), "{label}: {output}");
        let lines = output.lines().filter(|line| line.contains("bytes known"));
        lines.for_each(|line| println!("{arch}/{line}"));
    }
}
