//! Execution recordings of machines, compared with paths that are written by
//! hand and with runs that are not recorded.

mod cpus;
mod guests;
#[path = "../../user/recorded.rs"]
mod recorded;

use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, ExitStatus, Stdio};
use std::sync::{Mutex, MutexGuard, PoisonError};
use std::time::{Duration, Instant};

use guests::{End, Executed, Guest};
use rax::config::{BackendKind, MemorySize, ThreadingMode, VmConfig};
use rax::vm::runtime::{Vmm, recording};
use rax::vm::timing::ClockMode;
use rax_digest::Sha256;
use rax_record::audit::{audit, states};
use rax_record::chunk::Outcome;
use rax_record::file::{Capabilities, EndReason, Profile};
use rax_record::image::Format;
use rax_record::page::PageKind;
use rax_record::session::{Feature, Place, Settings, Totals};
use rax_record::system::{Change, SystemEvent, Tables};
use recorded::{Files, Recorded, open, read, selections, system};

/// A process has one recording at a time.
static PROCESS: Mutex<()> = Mutex::new(());

fn lock() -> MutexGuard<'static, ()> {
    PROCESS.lock().unwrap_or_else(PoisonError::into_inner)
}

/// The kernel of a guest and the file of its recording. They exist until this
/// value is dropped.
struct Run {
    files: Files,
    kernel: PathBuf,
}

impl Run {
    fn new(guest: &Guest) -> Self {
        let files = Files::new();
        let kernel = files.recording.with_extension("kernel");
        std::fs::write(&kernel, &guest.file).unwrap();
        Self { files, kernel }
    }

    /// The virtual time depends on the instructions only, so each run of a
    /// guest is the same.
    fn config(&self, guest: &Guest) -> VmConfig {
        let mut options = guest.options.clone();
        options.kernel = Some(self.kernel.clone());
        options.backend = Some(BackendKind::Emulator);
        options.memory = Some(MemorySize(128 << 20));
        options.clock_mode = Some(ClockMode::Retired);
        VmConfig::from_sources(options, None).unwrap()
    }

    /// Without registers and memory, a lane has only the events that the guests
    /// describe.
    fn settings(&self) -> Settings {
        Settings {
            profile: Profile::Instructions,
            ..Settings::new(self.files.recording.clone())
        }
    }

    /// Runs `guest` until it stops the machine, and records it if there are
    /// `settings`.
    fn execute(&self, guest: &Guest, config: VmConfig, settings: Option<Settings>) -> Finished {
        let is_recorded = settings.is_some();
        let mut vm = Vmm::new(config).unwrap();
        if let Some(settings) = settings {
            vm.record(settings).unwrap();
        }
        let result = vm.run();
        assert_eq!(result.is_err(), guest.fails, "{}: {result:?}", guest.name);
        let totals = recording::detach().map(Result::unwrap);
        assert_eq!(totals.is_some(), is_recorded);
        let cpus = vm.capture_cpu_states().unwrap();
        Finished {
            state: cpus.iter().map(|cpu| format!("{:?}", cpu.state)).collect(),
            retired: vm.retired_units(),
            totals,
        }
    }

    /// The lanes of the recording.
    fn lanes(&self) -> Vec<(String, EndReason, Vec<Recorded>)> {
        let bytes = self.files.bytes();
        let recording = open(&bytes);
        assert!(recording.is_complete() && recording.directory.finished);
        let lanes = recording.lanes.iter().map(|lane| {
            let reason = lane.end.as_ref().unwrap().reason;
            (lane.start.name.clone(), reason, read(&recording, lane))
        });
        lanes.collect()
    }

    /// What a lane says about the machine, with the number of the instruction
    /// that follows.
    fn events(&self, lane: usize) -> Vec<(u64, SystemEvent)> {
        let bytes = self.files.bytes();
        let recording = open(&bytes);
        system(&recording, &recording.lanes[lane])
    }

    /// The only lane of the recording.
    fn lane(&self) -> (EndReason, Vec<Recorded>) {
        let mut lanes = self.lanes();
        assert_eq!(lanes.len(), 1);
        let (name, reason, lane) = lanes.remove(0);
        assert_eq!(name, "machine");
        (reason, lane)
    }
}

impl Drop for Run {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.kernel);
    }
}

/// How a machine stopped.
struct Finished {
    state: Vec<String>,
    retired: u64,
    totals: Option<Totals>,
}

impl Finished {
    /// Fails unless the CPUs have the state of those of `other`, apart from
    /// counters of the wall clock.
    fn expect_state(&self, other: &Self, name: &str) {
        let fields = |finished: &Self| -> Vec<String> {
            let mut is_time = false;
            let is_kept = |field: &&str| {
                let is_clock = field.contains("cntpct_el0") || field.contains("cntvct_el0");
                let is_value = is_time;
                // The register `time` of a hart is the pair of 0xc01 and its
                // value.
                is_time = field.ends_with("(3073");
                !is_clock && !is_value
            };
            let state = finished.state.join(", ");
            let kept = state.split(", ").filter(is_kept);
            kept.map(str::to_owned).collect()
        };
        let (actual, expected) = (fields(self), fields(other));
        let different = actual.iter().zip(&expected).find(|(a, b)| a != b);
        assert!(actual == expected, "{name}: other state {different:?}");
    }
}

fn executed(recorded: &Recorded) -> Executed {
    let (address, bytes) = recorded.instruction.clone();
    let end = match recorded.outcome {
        None => End::Retires,
        Some(Outcome::Faulted) => End::Faults,
        Some(other) => panic!("unexpected outcome {other:?} at {address:#x}"),
    };
    (address, bytes, recorded.mode, end)
}

fn show(path: &[Executed]) -> String {
    let line = |(address, bytes, mode, end): &Executed| {
        let fault = if *end == End::Faults { " faults" } else { "" };
        format!("{address:#x} {bytes:02x?} in mode {mode}{fault}\n")
    };
    path.iter().map(line).collect()
}

/// Fails unless the recording of `guest` has the path that it describes.
fn check(guest: &Guest) {
    let name = guest.name;
    let run = Run::new(guest);
    let finished = run.execute(guest, run.config(guest), Some(run.settings()));
    let (reason, lane) = run.lane();
    assert_eq!(reason, EndReason::GuestExit, "{name}");
    let mut actual: Vec<_> = lane.iter().map(executed).collect();
    let count = actual.len() as u64;
    let expected = guest.executed();
    if let Some(idle) = guest.idle {
        let is_idle = |(address, ..): &Executed| *address == guest.base + idle;
        let end = actual.iter().position(is_idle).unwrap_or(actual.len());
        assert!(actual[end..].iter().all(is_idle), "{name}");
        actual.truncate(end);
    }
    let (executed, path) = (show(&actual), show(&expected));
    assert!(
        actual == expected,
        "{name} executed\n{executed}instead of\n{path}"
    );
    let faults = expected.iter().filter(|(.., end)| *end == End::Faults);
    let faults = faults.count() as u64;
    let totals = finished.totals.unwrap();
    assert_eq!((totals.instructions, totals.omitted), (count, 0), "{name}");
    let events = run.events(0).into_iter().map(|(at, event)| match event {
        SystemEvent::Space(Some(_)) => (at, SystemEvent::Space(Some(Tables::default()))),
        event => (at, event),
    });
    let events: Vec<_> = events.collect();
    assert!(events == guest.events, "{name} has {events:#?}");
    // The counter of a hart does not include an ECALL.
    let uncounted = u64::from(name == "riscv64");
    assert_eq!(finished.retired + faults + uncounted, count, "{name}");
}

#[test]
fn every_cpu_records_the_instructions_that_it_executes() {
    let _lock = lock();
    guests::all().iter().for_each(check);
}

#[test]
fn a_hart_records_the_traps_that_the_guest_handles() {
    const MACHINE: &str = "RAX_MACHINE";
    if std::env::var(MACHINE).as_deref() == Ok("riscv-virt") {
        check(&guests::riscv_traps());
        return;
    }
    // The machine is a setting of the process.
    let name = "a_hart_records_the_traps_that_the_guest_handles";
    let mut command = Command::new(std::env::current_exe().unwrap());
    command.args([name, "--exact"]).env(MACHINE, "riscv-virt");
    let output = command.output().unwrap();
    let text = String::from_utf8_lossy(&output.stdout);
    assert!(output.status.success(), "{text}");
    assert!(text.contains("1 passed"), "{text}");
}

#[test]
fn a_recording_does_not_change_the_machine() {
    let _lock = lock();
    let mut all = guests::all();
    all.push(guests::harts(3));
    for guest in all {
        let run = Run::new(&guest);
        let mut config = run.config(&guest);
        assert_eq!(
            recording::prepare(&mut config).unwrap(),
            config.vcpus > 1,
            "{}",
            guest.name
        );
        let plain = run.execute(&guest, config.clone(), None);
        for profile in [Profile::Instructions, Profile::Full] {
            let settings = Settings {
                profile,
                ..run.settings()
            };
            let recorded = run.execute(&guest, config.clone(), Some(settings));
            assert_eq!(recorded.retired, plain.retired, "{}", guest.name);
            assert!(recorded.state == plain.state, "{}: other state", guest.name);
        }
    }
}

#[test]
fn a_file_tells_what_it_has_of_the_state() {
    let _lock = lock();
    let registers = Capabilities::REGISTERS
        .with(Capabilities::VECTORS)
        .with(Capabilities::EXTERNAL_REGISTERS);
    let memory = Capabilities::READS
        .with(Capabilities::WRITES)
        .with(Capabilities::EXTERNAL_WRITES)
        .with(Capabilities::TRANSLATIONS);
    for guest in guests::all() {
        let name = guest.name;
        let run = Run::new(&guest);
        let settings = Settings {
            profile: Profile::Full,
            ..run.settings()
        };
        run.execute(&guest, run.config(&guest), Some(settings));
        let bytes = run.files.bytes();
        let recording = open(&bytes);
        let capabilities = recording.config.capabilities;
        let has_registers = !["hexagon", "cortex-m"].contains(&name);
        let has_memory = has_registers;
        for (part, is_there) in [(registers, has_registers), (memory, has_memory)] {
            assert_eq!(capabilities.contains(part), is_there, "{name}: {part:?}");
        }
        let cells = recording.config.architecture.cells as u16;
        states(&recording, &recording.lanes[0], |state| {
            let registers = state.registers();
            let is_known = |cell| registers.get(cell).is_some() == has_registers;
            assert!((0..cells).all(is_known), "{name}");
        })
        .unwrap();
        let audit = audit(&recording).unwrap();
        assert_eq!(audit.is_some(), has_memory, "{name}");
        assert_eq!(audit.map_or(0, |audit| audit.contradictions), 0, "{name}");
    }
}

/// What a CPU cannot report is missing from the recording. A user who asks for it
/// by its name gets no recording at all.
#[test]
fn a_recording_lacks_what_the_cpu_does_not_report() {
    const ADVICE: &str = "cannot report registers and memory accesses";
    let _lock = lock();
    for guest in guests::all() {
        let name = guest.name;
        let lacks_state = ["hexagon", "cortex-m"].contains(&name);
        let run = Run::new(&guest);
        let mut vm = Vmm::new(run.config(&guest)).unwrap();
        let settings = Settings {
            profile: Profile::Standard,
            ..run.settings()
        };
        let advice = vm.record(settings).unwrap();
        recording::detach().unwrap().unwrap();
        let has_advice = advice.as_ref().is_some_and(|text| text.contains(ADVICE));
        assert_eq!(advice.is_some(), lacks_state, "{name}: {advice:?}");
        assert_eq!(has_advice, lacks_state, "{name}: {advice:?}");
        if lacks_state {
            let settings = Settings {
                with: vec![Feature::Memory],
                ..run.settings()
            };
            let mut vm = Vmm::new(run.config(&guest)).unwrap();
            let error = vm.record(settings).unwrap_err().to_string();
            assert!(
                error.contains("cannot report memory accesses"),
                "{name}: {error}"
            );
        }
    }
}

#[test]
fn a_filter_selects_one_cpu_of_a_machine() {
    let _lock = lock();
    let guest = guests::harts(4);
    let run = Run::new(&guest);
    let mut config = run.config(&guest);
    assert!(recording::prepare(&mut config).unwrap());
    let all = run.execute(&guest, config.clone(), Some(run.settings()));
    let (_, lane) = run.lane();
    for cpu in 0..4 {
        let mut settings = run.settings();
        settings.filter.contexts = vec![cpu];
        let one = run.execute(&guest, config.clone(), Some(settings));
        assert_eq!(one.state, all.state, "CPU {cpu}");
        let expected = lane.iter().filter(|recorded| recorded.context == cpu);
        let expected: Vec<_> = expected.collect();
        assert!(!expected.is_empty(), "CPU {cpu} did not run");
        let (_, selected) = run.lane();
        assert!(selected.iter().eq(expected), "CPU {cpu}");
        let totals = one.totals.unwrap();
        let others = lane.iter().filter(|recorded| recorded.context != cpu);
        let uncounted = others.map(executed).filter(is_ecall).count() as u64;
        let count = totals.instructions + totals.omitted + uncounted;
        assert_eq!(count, all.totals.as_ref().unwrap().instructions);
    }
}

/// Whether an instruction is an ECALL of RISC-V, which the counter of retired
/// instructions does not include.
fn is_ecall((_, bytes, ..): &Executed) -> bool {
    *bytes == [0x73, 0, 0, 0]
}

#[test]
fn parallel_cpus_have_lanes_of_their_own() {
    let _lock = lock();
    let guest = guests::harts(4);
    let run = Run::new(&guest);
    let mut config = run.config(&guest);
    config.clock_mode = Some(ClockMode::Wall);
    config.threading_mode = ThreadingMode::Parallel;
    // An explicit request takes precedence.
    assert!(!recording::prepare(&mut config).unwrap());
    assert_eq!(config.threading_mode, ThreadingMode::Parallel);
    let finished = run.execute(&guest, config, Some(run.settings()));
    let lanes = run.lanes();
    let mut contexts = Vec::new();
    let mut instructions = 0;
    for (name, _, lane) in &lanes {
        let context = lane[0].context;
        assert_eq!(*name, format!("CPU {context}"));
        assert!(lane.iter().all(|recorded| recorded.context == context));
        contexts.push(context);
        instructions += lane.len() as u64;
    }
    contexts.sort_unstable();
    assert_eq!(contexts, [0, 1, 2, 3]);
    assert_eq!(finished.totals.unwrap().instructions, instructions);
}

#[test]
fn the_guest_continues_after_the_end_of_the_recording() {
    let _lock = lock();
    for guest in guests::all() {
        let run = Run::new(&guest);
        let whole = run.execute(&guest, run.config(&guest), None);
        let path = guest.executed();
        let record = |settings: Settings, reason: EndReason, expected: &[Executed]| {
            let finished = run.execute(&guest, run.config(&guest), Some(settings));
            assert!(finished.state == whole.state, "{}", guest.name);
            assert_eq!(finished.retired, whole.retired, "{}", guest.name);
            let (actual, lane) = run.lane();
            assert_eq!(actual, reason, "{}", guest.name);
            let lane: Vec<_> = lane.iter().map(executed).collect();
            assert!(lane == expected, "{}: {}", guest.name, show(&lane));
        };
        let mut settings = run.settings();
        settings.plan.limit = Some(3);
        record(settings, EndReason::InstructionLimit, &path[..3]);
        // The start belongs to the recording, but the end does not.
        let mut settings = run.settings();
        settings.plan.start = Some(Place::Address(path[1].0));
        settings.plan.end = Some(Place::Address(path[3].0));
        record(settings, EndReason::EndAddress, &path[1..3]);
        let mut settings = run.settings();
        settings.base = Some(guest.base);
        settings.plan.start = Some(Place::Offset(path[2].0 - guest.base));
        settings.plan.limit = Some(1);
        record(settings, EndReason::InstructionLimit, &path[2..3]);
        let mut settings = run.settings();
        settings.plan.start = Some(Place::Address(0x7777_0000));
        record(settings, EndReason::NeverTriggered, &[]);
    }
}

#[test]
fn a_plan_selects_a_part_of_the_whole_recording() {
    let _lock = lock();
    for guest in guests::long() {
        let run = Run::new(&guest);
        let mut config = run.config(&guest);
        let path = || {
            let (_, mut lane) = run.lane();
            let idle = guest.idle.map(|idle| guest.base + idle);
            let is_idle = |recorded: &Recorded| Some(recorded.instruction.0) == idle;
            lane.truncate(lane.iter().position(is_idle).unwrap_or(lane.len()));
            lane
        };
        let whole = run.execute(&guest, config.clone(), Some(run.settings()));
        let selections = selections(&path());
        // With this clock, a turn has more than one instruction. What the plan
        // leaves out runs at full speed.
        config.clock_mode = Some(ClockMode::Wall);
        for (plan, expected) in selections {
            let name = format!("{} with {plan:?}", guest.name);
            let has_end = plan.end.is_some() || plan.limit.is_some();
            let mut settings = run.settings();
            settings.plan = plan;
            let part = run.execute(&guest, config.clone(), Some(settings));
            let actual = path();
            assert!(
                actual == expected,
                "{name}: {} instructions instead of {}",
                actual.len(),
                expected.len()
            );
            // Other machines are idle for some time.
            if guest.idle.is_none() {
                part.expect_state(&whole, &name);
                assert_eq!(part.retired, whole.retired, "{name}");
            }
            // Nothing is omitted behind the end of a recording.
            if guest.idle.is_none() && !has_end {
                let is_counted = |executed: &Executed| {
                    executed.3 == End::Retires && !(guest.name == "riscv64" && is_ecall(executed))
                };
                let expected = expected.iter().map(executed);
                let counted = expected.filter(is_counted).count() as u64;
                let omitted = part.totals.unwrap().omitted;
                assert_eq!(omitted + counted, whole.retired, "{name}");
            }
        }
    }
}

#[test]
fn a_coverage_profile_has_no_bytes() {
    let _lock = lock();
    let guest = &guests::all()[0];
    let run = Run::new(guest);
    let mut settings = run.settings();
    settings.profile = Profile::Coverage;
    run.execute(guest, run.config(guest), Some(settings));
    let (_, lane) = run.lane();
    let addresses = lane.iter().map(|recorded| recorded.instruction.0);
    assert!(addresses.eq(guest.executed().iter().map(|executed| executed.0)));
    assert!(
        lane.iter()
            .all(|recorded| recorded.instruction.1.is_empty())
    );
}

#[test]
fn unsuitable_machines_are_rejected() {
    let _lock = lock();
    let guest = guests::harts(2);
    let run = Run::new(&guest);
    let mut config = run.config(&guest);
    config.backend = BackendKind::Kvm;
    let error = recording::prepare(&mut config).unwrap_err().to_string();
    assert!(error.contains("--backend emulator"), "{error}");
    let mut settings = run.settings();
    settings.filter.contexts = vec![0, 2];
    let error = Vmm::new(run.config(&guest)).unwrap().record(settings);
    let error = error.unwrap_err().to_string();
    assert!(error.contains("--record-cpu 2"), "{error}");
    assert!(!run.files.recording.exists());
}

fn rax(run: &Run, options: &[&str]) -> Command {
    let mut command = Command::new(env!("CARGO_BIN_EXE_rax"));
    command.args(["--arch", "aarch64", "--memory", "128M", "--kernel"]);
    command.arg(&run.kernel).arg("--record");
    command.arg(&run.files.recording).args(options);
    command.stdin(Stdio::null());
    command
}

#[test]
fn the_command_reports_the_recording() {
    let guests = guests::all();
    let guest = &guests[1];
    assert_eq!(guest.name, "aarch64");
    let run = Run::new(guest);
    let options = ["--backend", "emulator", "--vcpus", "2", "--record-limit=4"];
    let output = rax(&run, &options).output().unwrap();
    let error = String::from_utf8(output.stderr).unwrap();
    assert!(output.status.success(), "{error}");
    assert!(error.contains("the CPUs take turns"), "{error}");
    let summary = "4 instructions recorded, 0 omitted; the instruction limit was reached";
    assert!(error.contains(summary), "{error}");
    let usage = format!("{} bytes, ", run.files.bytes().len());
    assert!(error.contains(&usage), "{error}");
    let (_, lane) = run.lane();
    let lane: Vec<_> = lane.iter().map(executed).collect();
    assert!(lane == guest.executed()[..4]);
    let error = |options: &[&str]| {
        let output = rax(&run, options).output().unwrap();
        assert!(!output.status.success(), "{options:?}");
        String::from_utf8(output.stderr).unwrap()
    };
    let error = error(&["--backend", "emulator", "--record-start-offset", "4"]);
    assert!(error.contains("--record-base"), "{error}");
}

/// Starts to record a guest that does not end by itself.
fn start_endless(options: &[&str]) -> (Run, Child) {
    let guest = guests::endless();
    let run = Run::new(&guest);
    let mut command = rax(&run, &[&["--backend", "emulator"], options].concat());
    command.stdin(Stdio::piped()).stdout(Stdio::piped());
    let mut child = command.stderr(Stdio::piped()).spawn().unwrap();
    // The guest has written this before its endless loop.
    let mut byte = [0];
    let mut console = child.stdout.take().unwrap();
    console.read_exact(&mut byte).unwrap();
    assert_eq!(byte, *b"!");
    (run, child)
}

/// Records a guest that runs until `stop` ends it, and returns how the program
/// has ended.
fn stop_endless(options: &[&str], stop: impl FnOnce(&mut Child)) -> ExitStatus {
    let (run, mut child) = start_endless(options);
    stop(&mut child);
    let output = child.wait_with_output().unwrap();
    let error = String::from_utf8(output.stderr).unwrap();
    assert!(error.contains("the recording was cancelled"), "{error}");
    let lanes = run.lanes();
    assert!(lanes.iter().any(|(.., lane)| lane.len() >= 4), "{error}");
    for (name, reason, _) in lanes {
        assert_eq!(reason, EndReason::Cancelled, "{name}: {error}");
    }
    output.status
}

const CPUS: [&[&str]; 2] = [&[], &["--vcpus", "2", "--threading-mode", "parallel"]];

#[test]
fn quitting_the_console_cancels_the_recording() {
    for options in CPUS {
        let status = stop_endless(options, |child| {
            child.stdin.as_mut().unwrap().write_all(b"\x01x").unwrap();
        });
        assert!(status.success(), "{options:?}: {status}");
    }
}

#[test]
fn a_recording_tells_about_snapshots() {
    let snapshot = Files::new().recording.with_extension("rxc");
    let path = snapshot.to_str().unwrap();
    let (run, mut child) = start_endless(&["--snapshot-out", path]);
    let mut console = child.stdin.take().unwrap();
    console.write_all(b"\x01s\x01x").unwrap();
    let output = child.wait_with_output().unwrap();
    let error = String::from_utf8(output.stderr).unwrap();
    assert!(output.status.success(), "{error}");
    let (_, lane) = run.lane();
    let saved = SystemEvent::Cpu {
        number: 0,
        change: Change::Saved,
    };
    let expected = (lane.len() as u64, saved);
    assert_eq!(run.events(0).last(), Some(&expected), "{error}");

    // The recording of a restored machine does not show how it began.
    let file = &run.files.recording;
    let mut command = Command::new(env!("CARGO_BIN_EXE_rax"));
    command.args(["--backend", "emulator", "--checkpoint", path, "--record"]);
    command
        .arg(file)
        .stdin(Stdio::piped())
        .stdout(Stdio::null());
    let mut child = command.stderr(Stdio::piped()).spawn().unwrap();
    let mut console = child.stdin.take().unwrap();
    console.write_all(b"\x01x").unwrap();
    let output = child.wait_with_output().unwrap();
    let error = String::from_utf8(output.stderr).unwrap();
    std::fs::remove_file(&snapshot).unwrap();
    assert!(output.status.success(), "{error}");
    let (description, ..) = describe("info", file);
    assert_eq!(value(&description, "start"), "snapshot");
}

#[test]
fn a_machine_can_name_its_image() {
    let guests = guests::all();
    let guest = &guests[4];
    assert_eq!(guest.name, "riscv64");
    let run = Run::new(guest);
    let record = |options: &[&str]| {
        let mut command = Command::new(env!("CARGO_BIN_EXE_rax"));
        command.args(["--arch", "riscv64", "--memory", "128M", "--kernel"]);
        command.arg(&run.kernel).arg("--record");
        command.arg(&run.files.recording).arg("--record-module");
        command.arg(&run.kernel).args(["--backend", "emulator"]);
        let output = command.args(options).stdin(Stdio::null()).output().unwrap();
        let error = String::from_utf8(output.stderr).unwrap();
        assert!(output.status.success(), "{error}");
        let first = run.events(0).into_iter().next();
        let Some((0, SystemEvent::Loaded(module))) = first else {
            panic!("{first:?} instead of the image");
        };
        assert_eq!(module.format, Format::Elf);
        assert_eq!(module.digest, Some(Sha256::digest(&guest.file)));
        assert_eq!(run.kernel.file_name().unwrap(), &*module.path);
        assert!(module.is_program);
        (module, run.lane().1)
    };
    let (module, lane) = record(&["--record-start-offset", "0x12"]);
    assert_eq!((module.base, module.preferred), (0x1000, 0x1000));
    assert_eq!(lane[0].instruction.0, 0x1012);
    let (listed, error, code) = describe("modules", &run.files.recording);
    assert_eq!((error.as_str(), code), ("", 0));
    assert!(listed.contains(&module.path), "{listed}");
    assert!(listed.contains("does not tell which other"), "{listed}");
    // The guest has moved its image.
    let options = ["--record-start-offset", "0", "--record-base", "0x1012"];
    let (module, lane) = record(&options);
    assert_eq!((module.base, module.preferred), (0x1012, 0x1000));
    assert_eq!(lane[0].instruction.0, 0x1012);
}

/// What `rax-recording` prints about a file, and its exit code.
fn describe(command: &str, file: &Path) -> (String, String, i32) {
    let mut tool = Command::new(env!("CARGO_BIN_EXE_rax-recording"));
    let output = tool.arg(command).arg(file).output().unwrap();
    let text = |bytes| String::from_utf8(bytes).unwrap();
    let code = output.status.code().unwrap();
    (text(output.stdout), text(output.stderr), code)
}

/// The value after `name` in a description.
fn value<'a>(description: &'a str, name: &str) -> &'a str {
    let mut lines = description.lines();
    let found = lines.find_map(|line| line.strip_prefix(name)?.strip_prefix(": "));
    found.unwrap_or_else(|| panic!("no {name:?} in {description}"))
}

#[test]
fn a_killed_recorder_leaves_the_beginning() {
    let (run, mut child) = start_endless(&[]);
    let file = &run.files.recording;
    // The file can be read while it grows.
    let deadline = Instant::now() + Duration::from_secs(60);
    let mut seen = 0;
    while seen == 0 && Instant::now() < deadline {
        std::thread::sleep(Duration::from_millis(20));
        let (description, ..) = describe("info", file);
        if !description.is_empty() {
            seen = value(&description, "instructions").parse().unwrap();
        }
    }
    child.kill().unwrap();
    child.wait().unwrap();
    assert_ne!(seen, 0, "no chunk was written");

    let check = |file: &Path| -> u64 {
        let (description, error, code) = describe("verify", file);
        assert_eq!((error.as_str(), code), ("", 0));
        assert_eq!(value(&description, "valid"), "yes");
        assert_eq!(value(&description, "complete"), "no");
        assert!(value(&description, "interrupted").starts_with("yes, "));
        value(&description, "instructions").parse().unwrap()
    };
    let rest = check(file);
    assert!(rest >= seen);
    let (description, ..) = describe("info", file);
    assert_eq!(value(&description, "omitted"), "unknown");
    let lane = format!("{rest} instructions; interrupted");
    assert_eq!(value(&description, "lane 0 (machine)"), lane);

    // The page that was being written is left out.
    let bytes = run.files.bytes();
    let whole = open(&bytes).directory.end as usize;
    for (length, instructions) in [(whole, rest), (whole - 1, rest)] {
        std::fs::write(file, &bytes[..length]).unwrap();
        assert!(check(file) <= instructions, "{length}");
    }
}

#[test]
fn the_tool_describes_and_checks_a_recording() {
    let guests = guests::all();
    let run = Run::new(&guests[1]);
    let options = ["--backend", "emulator", "--vcpus", "2", "--record-limit=4"];
    assert!(rax(&run, &options).output().unwrap().status.success());
    let file = &run.files.recording;
    let (description, error, code) = describe("info", file);
    assert_eq!((error.as_str(), code), ("", 0));
    let mut bytes = run.files.bytes();
    let size = format!("{} bytes", bytes.len());
    for (name, expected) in [
        ("complete", "yes"),
        ("instructions", "4"),
        ("omitted", "0"),
        ("windows", "1"),
        (
            "events",
            "register changes 1, translation changes 1, privilege changes 1, pages found 1",
        ),
        ("architecture", "aarch64"),
        ("profile", "standard"),
        ("size", &size),
        ("cpus", "2"),
    ] {
        assert_eq!(value(&description, name), expected, "{name}");
    }
    let end = "4 instructions, 0 omitted; the instruction limit was reached";
    assert!(description.contains(end), "{description}");
    let valid = "valid: yes\ncomplete: yes\ninstructions: 4\n\
                 memory: consistent, 0 of 0 loaded bytes were known before\n";
    assert_eq!(describe("verify", file), (valid.into(), String::new(), 0));

    // One wrong bit in the contents of a chunk.
    let recording = open(&bytes);
    let mut pages = recording.directory.pages.iter();
    let chunk = pages.find(|page| page.kind == PageKind::Chunk as u8);
    let last = chunk.map(|page| page.offset + page.length - 1).unwrap();
    bytes[last as usize] ^= 1;
    std::fs::write(file, &bytes).unwrap();
    let (description, error, code) = describe("verify", file);
    assert_eq!((description.as_str(), code), ("", 1));
    assert!(error.contains("digest"), "{error}");
    std::fs::write(file, "text").unwrap();
    assert_eq!(describe("info", file).2, 1);
    std::fs::remove_file(file).unwrap();
    assert_eq!(describe("info", file).2, 3);
}

#[cfg(unix)]
#[test]
fn an_interrupt_cancels_the_recording() {
    use std::os::unix::process::ExitStatusExt;

    for options in CPUS {
        let status = stop_endless(options, |child| {
            // SAFETY: `kill` takes integers, and nobody has waited for the
            // child yet.
            let result = unsafe { libc::kill(child.id() as libc::pid_t, libc::SIGINT) };
            assert_eq!(result, 0);
        });
        assert_eq!(status.signal(), Some(libc::SIGINT), "{options:?}: {status}");
    }
}
