//! Recordings of Linux programs (`rax-user --record`).

use std::collections::{BTreeMap, BTreeSet};
use std::time::Duration;

use rax::user::linux::abi::errno::Errno;
use rax_record::audit::audit;
use rax_record::chunk::{Event, Outcome};
use rax_record::file::{Capabilities, EndReason};
use rax_record::session::{Place, Plan};
use rax_record::system::{End, SystemEvent};

use super::fixtures::{ARCHES, ARM, COMPAT, Case, I386, cases, check_case, compat_cases};
use super::recorded::{
    Files, Instruction, State, counts, lane_process, missing, open, read, selections, system,
};
use super::sha256;
use super::support::{Run, fixtures, run, temp_file};

fn program(arch: &str, name: &str) -> String {
    let path = fixtures().join("bin").join(arch).join(name);
    path.to_str().unwrap().into()
}

/// Runs a program of the fixtures and compares its recording with its trace.
/// Returns the number of processes and threads that ran.
fn check_program(arch: &str, case: &Case, options: &[&str]) -> usize {
    let files = Files::new();
    let mut all = files.options().to_vec();
    all.extend_from_slice(options);
    check_case(arch, case, &all, &[]);
    let label = format!("{arch}/{} {options:?}", case.name);
    let threads = files.compare(&label);
    let history = files.history(&label);
    let bytes = files.bytes();
    let processes = open(&bytes).lanes.iter().filter_map(lane_process).collect();
    let ended: BTreeSet<_> = history.processes.into_keys().collect();
    assert_eq!(ended, processes, "{label}: ends of processes");
    threads
}

/// Thread, name and arguments of a call.
type Called = (u64, String, Vec<u64>);

/// The calls that `--strace` has printed with their values or the names of their
/// errors.
fn traced_calls(stderr: &str) -> Vec<(Called, Result<u64, String>)> {
    let mut waiting = BTreeMap::new();
    let mut calls = Vec::new();
    for line in stderr.lines() {
        let Some((thread, line)) = line
            .strip_prefix('[')
            .and_then(|line| line.split_once("] "))
        else {
            continue;
        };
        let Ok(thread) = thread.parse() else {
            continue;
        };
        let number = |text: &str| {
            let digits = text.trim().strip_prefix("0x").unwrap_or(text.trim());
            u64::from_str_radix(digits, 16).unwrap()
        };
        let parse = |line: &str| {
            let (name, arguments) = line.split_once('(').unwrap();
            let name = if name.starts_with("syscall_") {
                ""
            } else {
                name
            };
            let arguments = arguments.split(',').map(number).collect::<Vec<_>>();
            (name.to_owned(), arguments)
        };
        if let Some(line) = line.strip_suffix(") <unfinished ...>") {
            waiting.insert(thread, parse(line));
            continue;
        }
        let Some((call, result)) = line.split_once(" = ") else {
            continue;
        };
        let (name, arguments) = match call.starts_with("<... ") {
            true => waiting.remove(&thread).unwrap(),
            false => parse(call.strip_suffix(')').unwrap()),
        };
        let result = match result.strip_prefix("-1 ") {
            Some(error) => Err(error.to_owned()),
            None if result.starts_with("? ERESTART") => Err(INTERRUPTED.into()),
            // These do not return to the program.
            None if result.starts_with('?') || name.ends_with("sigreturn") => continue,
            None => Ok(number(result)),
        };
        calls.push(((thread, name, arguments), result));
    }
    calls
}

/// A signal has interrupted the call. The program sees `EINTR`, or the call is
/// made again.
const INTERRUPTED: &str = "interrupted";

#[test]
fn a_recording_has_the_calls_of_a_program() {
    let names = ["fileio", "signals", "exec", "memory", "timers", "threads"];
    for arch in ["x86_64", "aarch64", "riscv64", ARM] {
        for name in names {
            let label = format!("{arch}/{name}");
            let files = Files::new();
            let path = files.recording.to_str().unwrap();
            let program = program(arch, name);
            let mode = ["--threading-mode", "deterministic"];
            let options = ["--strace", mode[0], mode[1], "--record", path, &program];
            let run = run(&options, &[], None, Duration::from_secs(60));
            let history = files.history(&label);
            let traced = traced_calls(&run.stderr);
            assert!(traced.len() > 5, "{label}: {}", run.stderr);
            let is_interrupted =
                |result: &Result<u64, String>| matches!(result, Err(error) if error == INTERRUPTED);
            let interrupted = traced.iter().filter(|(_, result)| is_interrupted(result));
            let interrupted: BTreeSet<_> = interrupted.map(|(call, _)| call).collect();
            let mut recorded = Vec::new();
            for (call, result) in &history.calls {
                let Some(result) = result else {
                    continue;
                };
                let call = (call.context, call.name.clone(), call.arguments.clone());
                let result = match result.has_failed {
                    // Errors are negative numbers of 32 or 64 bits.
                    true => Err(Errno((result.value as i32).wrapping_neg())
                        .name()
                        .to_owned()),
                    false => Ok(result.value),
                };
                if result != Err("EINTR".into()) || !interrupted.contains(&call) {
                    recorded.push((call, result));
                }
            }
            let expected = traced.iter().filter(|(_, result)| !is_interrupted(result));
            // The order of returns differs from that of calls if there are
            // several threads.
            let expected = expected.map(|(call, result)| (call.clone(), result.clone()));
            let (recorded, expected) = (counts(recorded), counts(expected));
            let (more, less) = (missing(&recorded, &expected), missing(&expected, &recorded));
            assert!(
                more.is_empty() && less.is_empty(),
                "{label}: recorded {more:x?} instead of {less:x?}"
            );
            // Name and code of each signal. The trace also has those that no handler
            // of the program gets.
            let signals = run.stderr.lines().filter_map(|line| {
                let (_, signal) = line.split_once("] --- ")?;
                let (name, rest) = signal.split_once(' ')?;
                let (_, code) = rest.split_once("si_code=")?;
                Some((
                    name.to_owned(),
                    code.split_once(',')?.0.parse::<i64>().unwrap(),
                ))
            });
            let exceptions = history.exceptions.iter();
            let exceptions = exceptions.map(|signal| (signal.name.clone(), signal.detail as i64));
            let signals = counts(signals);
            for (signal, count) in counts(exceptions) {
                let traced = signals.get(&signal).copied().unwrap_or_default();
                assert!(count <= traced, "{label}: {signal:?} in {signals:?}");
            }
            // Some handlers leave with a jump instead.
            let returns = run.stderr.matches("sigreturn(").count();
            assert_eq!(history.resumed, returns, "{label}");
            assert!(name != "signals" || returns > 5, "{label}: {returns}");
        }
    }
}

fn named(arch: &str, names: &[&str]) -> Vec<Case> {
    let all = if COMPAT.contains(&arch) {
        compat_cases(arch)
    } else {
        cases()
    };
    let selected = all.into_iter().filter(|case| names.contains(&&*case.name));
    let selected: Vec<_> = selected.collect();
    assert_eq!(selected.len(), names.len(), "{arch}: {names:?}");
    selected
}

#[test]
fn a_recording_has_the_instructions_of_a_program() {
    for arch in ARCHES.iter().chain(&COMPAT) {
        for case in named(arch, &["hello", "fileio", "signals", "segv"]) {
            check_program(arch, &case, &[]);
        }
    }
}

#[test]
fn a_recording_tells_how_a_process_ends() {
    for name in ["segv", "abort", "trap"] {
        for arch in ["x86_64", "aarch64", "riscv64", ARM] {
            for mode in ["deterministic", "parallel"] {
                let label = format!("{arch}/{name} {mode}");
                let files = Files::new();
                let program = program(arch, name);
                let options = ["--threading-mode", mode, "--record"];
                let path = files.recording.to_str().unwrap();
                let options = [&options[..], &[path, &program]].concat();
                let run = run(&options, &[], None, Duration::from_secs(60));
                let ends: Vec<_> = files.history(&label).processes.into_values().collect();
                let [End::Killed(signal)] = *ends else {
                    panic!("{label}: {ends:?}");
                };
                assert_eq!(run.status, Some(128 + signal as i32), "{label}");
            }
        }
    }
}

#[test]
fn a_recording_has_all_processes_of_a_program() {
    for arch in ARCHES.iter().chain(&COMPAT) {
        for case in named(arch, &["fork"]) {
            assert!(check_program(arch, &case, &[]) > 1, "{arch}");
        }
    }
    // Several programs in one process, which may use the same addresses.
    for arch in ["x86_64", ARM] {
        for case in named(arch, &["exec"]) {
            check_program(arch, &case, &[]);
        }
    }
}

#[test]
fn a_recording_has_all_threads_of_a_program() {
    for arch in ARCHES.iter().chain(&[ARM]) {
        for case in named(arch, &["threadexit-leader", "threadexit-group"]) {
            for mode in ["deterministic", "parallel"] {
                let threads = check_program(arch, &case, &["--threading-mode", mode]);
                assert!(threads > 1, "{arch}: {mode}");
            }
        }
    }
}

/// Programs behave as on Linux while they are recorded, and each of their loads
/// finds what the recording has for the memory.
fn check_results(arch: &str, cases: Vec<Case>) {
    let path = temp_file(&format!("results-{arch}.rxt"), b"");
    let file = path.to_str().unwrap();
    // 32-bit ARM CPUs do not report memory accesses.
    let has_memory = ![ARM, "thumb"].contains(&arch);
    for case in cases {
        let label = format!("{arch}/{}", case.name);
        let profile = ["--record-profile", "standard"];
        check_case(
            arch,
            &case,
            &["--record", file, profile[0], profile[1]],
            &[],
        );
        let bytes = std::fs::read(&path).unwrap();
        let recording = open(&bytes);
        assert!(!recording.lanes.is_empty(), "{label}");
        let audit = audit(&recording).unwrap();
        assert_eq!(audit.is_some(), has_memory, "{label}");
        if let Some(audit) = audit {
            assert!(audit.loaded > 0 && audit.known > 0, "{label}");
            assert_eq!(audit.contradictions, 0, "{label}: {audit:?}");
        }
    }
    let _ = std::fs::remove_file(&path);
}

#[test]
fn x86_64_programs_can_be_recorded() {
    check_results("x86_64", cases());
}

#[test]
fn aarch64_programs_can_be_recorded() {
    check_results("aarch64", cases());
}

#[test]
fn riscv64_programs_can_be_recorded() {
    check_results("riscv64", cases());
}

#[test]
fn i386_programs_can_be_recorded() {
    check_results(I386, compat_cases(I386));
}

#[test]
fn arm_programs_can_be_recorded() {
    check_results(ARM, compat_cases(ARM));
}

#[test]
fn thumb_programs_can_be_recorded() {
    check_results("thumb", compat_cases("thumb"));
}

/// A run of `hello` whose recording is limited by options.
struct Limited {
    run: Run,
    trace: Vec<Instruction>,
    recorded: Windows,
}

/// What a recording says about its only lane.
#[derive(Debug, PartialEq, Eq)]
struct Windows {
    /// The recorded instructions of each window.
    windows: Vec<Vec<Instruction>>,
    reason: EndReason,
    omitted: u64,
}

impl std::ops::Deref for Limited {
    type Target = Windows;

    fn deref(&self) -> &Windows {
        &self.recorded
    }
}

fn limited(arch: &str, options: &[&str]) -> Limited {
    let hello = program(arch, "hello");
    let execute = |files: &Files, first: &[&str]| {
        let all = [first, options, &[&hello]].concat();
        let run = run(&all, &[], None, Duration::from_secs(60));
        assert_eq!(run.status, Some(41), "{options:?}: {}", run.stderr);
        (run, windows(files, options))
    };
    let files = Files::new();
    let (run, recorded) = execute(&files, &files.options());
    // The trace needs each instruction. Without it, those that the recording
    // does not need run at full speed.
    let alone = Files::new();
    let (_, other) = execute(&alone, &alone.options()[2..]);
    assert!(
        other == recorded,
        "{arch}: {options:?}: other without trace"
    );
    Limited {
        run,
        trace: files.trace(),
        recorded,
    }
}

fn windows(files: &Files, options: &[&str]) -> Windows {
    let bytes = files.bytes();
    let recording = open(&bytes);
    assert!(recording.is_complete() && recording.directory.finished);
    let [lane] = &*recording.lanes else {
        panic!("{options:?}: {} lanes", recording.lanes.len());
    };
    let mut windows: Vec<Vec<Instruction>> = Vec::new();
    for recorded in read(&recording, lane) {
        let window = recorded.window as usize;
        if window == windows.len() {
            windows.push(Vec::new());
        }
        assert_eq!(window + 1, windows.len(), "{options:?}: windows");
        windows[window].push(recorded.instruction);
    }
    let end = lane.end.as_ref().unwrap();
    Windows {
        windows,
        reason: end.reason,
        omitted: end.omitted.unwrap(),
    }
}

/// Positions of the instructions at `address`.
fn positions(trace: &[Instruction], address: u64) -> Vec<usize> {
    let here = |(position, instruction): (usize, &Instruction)| {
        (instruction.0 == address).then_some(position)
    };
    trace.iter().enumerate().filter_map(here).collect()
}

/// Two addresses of `hello`: one that runs often and one that runs once, after
/// the other has run several times.
fn landmarks(arch: &str) -> (u64, u64) {
    let trace = limited(arch, &[]).trace;
    let counts = counts(trace.iter().map(|instruction| instruction.0));
    let often = |address: &u64| counts[address] >= 8;
    let loops = trace.iter().map(|instruction| instruction.0).find(often);
    let loops = loops.expect("an instruction that runs often");
    let after = positions(&trace, loops)[5];
    let once = trace[after..]
        .iter()
        .find(|(address, _)| counts[address] == 1);
    (loops, once.expect("an instruction that runs once").0)
}

/// The page in which the first segment of a program without relocation starts.
fn image_start(arch: &str) -> u64 {
    use rax::user::image::elf::ElfImage;
    let bytes = std::fs::read(program(arch, "hello")).unwrap();
    let image = ElfImage::parse_self_described(&bytes).unwrap();
    let starts = image.load_segments().map(|segment| segment.p_vaddr);
    starts.min().unwrap() & !0xfff
}

#[test]
fn addresses_and_counts_limit_a_recording() {
    for arch in ["x86_64", "aarch64", "riscv64", ARM] {
        let (often, once) = landmarks(arch);
        let (often_text, once_text) = (format!("{often:#x}"), format!("{once:#x}"));

        // The start belongs to the recording, the end does not.
        let from = limited(arch, &["--record-start", &once_text]);
        let at = positions(&from.trace, once)[0];
        assert_eq!(from.windows, [&from.trace[at..]], "{arch}");
        assert_eq!(from.omitted, at as u64, "{arch}");
        assert_eq!(from.reason, EndReason::GuestExit, "{arch}");
        let until = limited(arch, &["--record-end", &once_text]);
        assert_eq!(until.windows, [&until.trace[..at]], "{arch}");
        assert_eq!(until.reason, EndReason::EndAddress, "{arch}");

        // The same address for both needs another encounter to stop.
        let options = ["--record-start", &*often_text, "--record-end", &often_text];
        let same = limited(arch, &options);
        let at = positions(&same.trace, often);
        assert_eq!(same.windows, [&same.trace[at[0]..at[1]]], "{arch}");
        assert_eq!(same.reason, EndReason::EndAddress, "{arch}");

        // A count applies from the start of the recording.
        let options = ["--record-start", &*often_text, "--record-limit", "1"];
        let one = limited(arch, &options);
        assert_eq!(one.windows, [&one.trace[at[0]..=at[0]]], "{arch}");
        assert_eq!(one.reason, EndReason::InstructionLimit, "{arch}");

        // The start address counts after a number of instructions.
        let after = (at[2] + 1).to_string();
        let options = [
            "--record-start-after",
            &*after,
            "--record-start",
            &often_text,
        ];
        let later = limited(arch, &options);
        assert_eq!(later.windows, [&later.trace[at[3]..]], "{arch}");

        // A program that never gets there still gives a valid recording.
        let never = limited(arch, &["--record-start", "1"]);
        assert!(never.windows.is_empty(), "{arch}");
        assert_eq!(never.reason, EndReason::NeverTriggered, "{arch}");
        assert_eq!(never.omitted, never.trace.len() as u64, "{arch}");
        assert!(
            never.run.stderr.contains("the start was never reached"),
            "{arch}: {}",
            never.run.stderr
        );
    }
}

#[test]
fn a_range_can_be_recorded_again_and_again() {
    let (often, _) = landmarks("x86_64");
    let start = format!("{often:#x}");
    let options = ["--record-start", &*start, "--record-limit", "3"];
    let repeat = ["--record-repeat", "--record-max-windows", "4"];
    let all = limited("x86_64", &[&options[..], &repeat[..1]].concat());
    let some = limited("x86_64", &[&options[..], &repeat].concat());
    let mut expected = Vec::new();
    let mut from = 0;
    for at in positions(&all.trace, often) {
        if at >= from {
            from = at + 3;
            expected.push(&all.trace[at..from]);
        }
    }
    assert!(expected.len() > 4);
    assert_eq!(all.windows, expected);
    assert_eq!(all.reason, EndReason::GuestExit);
    assert_eq!(some.windows, expected[..4]);
    assert_eq!(some.reason, EndReason::WindowLimit);
}

#[test]
fn ranges_select_instructions() {
    for arch in ["x86_64", "aarch64", "riscv64", ARM] {
        let (often, once) = landmarks(arch);
        let base = image_start(arch);
        // One range has addresses and one has offsets in the program.
        let addresses = format!("{often:#x}:{:#x}", often + 16);
        let offset = once - base;
        let offsets = format!("+{offset:#x}:+{:#x}", offset + 64);
        let options = ["--record-range", &*addresses, "--record-range", &offsets];
        let ranges = limited(arch, &options);
        let selected = |address: u64| {
            (often..often + 16).contains(&address) || (once..once + 64).contains(&address)
        };
        let expected = ranges
            .trace
            .iter()
            .filter(|(address, _)| selected(*address));
        let expected: Vec<_> = expected.cloned().collect();
        assert!(!expected.is_empty());
        let omitted = ranges.trace.len() - expected.len();
        assert_eq!(ranges.windows, [expected], "{arch}");
        assert_eq!(ranges.omitted, omitted as u64, "{arch}");

        let offset = format!("{offset:#x}");
        let from = limited(arch, &["--record-start-offset", &offset]);
        let at = positions(&from.trace, once)[0];
        assert_eq!(from.windows, [&from.trace[at..]], "{arch}");
    }
}

/// Options for a plan with addresses.
fn plan_options(plan: &Plan) -> Vec<String> {
    let text = |place: Place| match place {
        Place::Address(address) => format!("{address:#x}"),
        Place::Offset(_) => panic!("an offset"),
    };
    let mut options = vec![format!("--record-start-after={}", plan.start_after)];
    let start = plan
        .start
        .map(|start| format!("--record-start={}", text(start)));
    options.extend(start);
    let end = plan.end.map(|end| format!("--record-end={}", text(end)));
    options.extend(end);
    let limit = plan.limit.map(|limit| format!("--record-limit={limit}"));
    options.extend(limit);
    let ranges = plan.ranges.iter();
    options.extend(
        ranges.map(|range| format!("--record-range={}:{}", text(range.start), text(range.end))),
    );
    options
}

/// The program has loops that run in native code if the plan leaves them out.
#[test]
fn a_plan_selects_a_part_of_the_whole_recording() {
    for arch in ARCHES.iter().chain(&COMPAT) {
        let program = program(arch, "mman");
        let record = |options: &[String]| {
            let files = Files::new();
            let mut all = files.options()[2..].to_vec();
            all.extend(options.iter().map(String::as_str));
            all.push(&program);
            let run = run(&all, &[], None, Duration::from_secs(60));
            assert_eq!(run.status, Some(0), "{options:?}: {}", run.stderr);
            let bytes = files.bytes();
            let recording = open(&bytes);
            assert!(recording.is_complete(), "{arch}: {options:?}");
            let mut recorded = read(&recording, &recording.lanes[0]);
            // This is the number of the process on the host.
            recorded
                .iter_mut()
                .for_each(|recorded| recorded.context = 0);
            recorded
        };
        for (plan, expected) in selections(&record(&[])) {
            let options = plan_options(&plan);
            assert!(record(&options) == expected, "{arch}: {options:?}");
        }
    }
}

#[test]
fn a_limit_applies_to_all_processes_together() {
    let files = Files::new();
    let fork = program("x86_64", "fork");
    let limit = ["--record-limit", "50000", &fork];
    let options = [&files.options()[..], &limit].concat();
    let result = run(&options, &[], None, Duration::from_secs(60));
    assert_eq!(result.status, Some(0), "{}", result.stderr);
    let bytes = files.bytes();
    let recording = open(&bytes);
    assert!(recording.is_complete() && recording.directory.finished);
    assert!(recording.lanes.len() > 1);
    // An instruction that faults is in the file but does not count.
    let mut retired = 0;
    for lane in &recording.lanes {
        retired += lane.end.as_ref().unwrap().instructions;
        for number in 0..lane.chunks() {
            let chunk = recording.chunk(lane, number).unwrap();
            let faulted = Event::Outcome(Outcome::Faulted);
            let faults = chunk.events.iter().filter(|event| event.1 == faulted);
            retired -= faults.count() as u64;
        }
    }
    assert_eq!(retired, 50000);
    assert!(files.trace().len() > 50000);
}

#[test]
fn a_file_does_not_exceed_its_limit() {
    for arch in ["x86_64", "aarch64"] {
        let files = Files::new();
        let fork = program(arch, "fork");
        let full = run(
            &[&files.options()[..], &[&fork]].concat(),
            &[],
            None,
            Duration::from_secs(60),
        );
        assert!(files.bytes().len() > 100_000, "{arch}: {}", full.stderr);

        let files = Files::new();
        let limit = ["--record-max-size", "64K", &fork];
        let options = [&files.options()[..], &limit].concat();
        let result = run(&options, &[], None, Duration::from_secs(60));
        assert_eq!((result.status, &result.stdout), (full.status, &full.stdout));
        let message = "the size limit was reached";
        assert!(result.stderr.contains(message), "{}", result.stderr);
        let bytes = files.bytes();
        assert!(bytes.len() <= 64 << 10, "{arch}: {} bytes", bytes.len());
        let recording = open(&bytes);
        assert!(recording.is_complete() && recording.directory.finished);
        let ends = recording.lanes.iter().map(|lane| lane.end.as_ref());
        let is_full = |end: &EndReason| *end == EndReason::SizeLimit;
        assert!(ends.map(|end| end.unwrap().reason).any(|end| is_full(&end)));
    }
}

/// A program that consists of `code` at 0x10000, which it can change. The path has
/// no symbolic links, as that of a program in a recording. macOS has one in front
/// of its directory for temporary files.
fn program_with_code(name: &str, machine: u16, flags: u32, is_64_bit: bool, code: &[u8]) -> String {
    let (header, segment) = if is_64_bit { (64, 56) } else { (52, 32) };
    let base: u64 = 0x10000;
    let start = u64::from(header + segment);
    let size = start + code.len() as u64;
    let mut file = vec![0x7f, b'E', b'L', b'F', 1 + u8::from(is_64_bit), 1, 1];
    file.resize(16, 0);
    let short = |file: &mut Vec<u8>, value: u16| file.extend(value.to_le_bytes());
    let word = |file: &mut Vec<u8>, value: u32| file.extend(value.to_le_bytes());
    let native = |file: &mut Vec<u8>, value: u64| {
        file.extend(&value.to_le_bytes()[..if is_64_bit { 8 } else { 4 }]);
    };
    short(&mut file, 2);
    short(&mut file, machine);
    word(&mut file, 1);
    native(&mut file, base + start);
    native(&mut file, header.into());
    native(&mut file, 0);
    word(&mut file, flags);
    for value in [header, segment, 1, 0, 0, 0] {
        short(&mut file, value);
    }
    let everything_allowed = 7;
    word(&mut file, 1);
    if is_64_bit {
        word(&mut file, everything_allowed);
    }
    for value in [0, base, base, size, size] {
        native(&mut file, value);
    }
    if !is_64_bit {
        word(&mut file, everything_allowed);
    }
    native(&mut file, 0x1000);
    assert_eq!(file.len() as u64, start);
    file.extend(code);
    let path = temp_file(name, &file);
    use std::os::unix::fs::PermissionsExt;
    std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o755)).unwrap();
    path.canonicalize().unwrap().to_str().unwrap().into()
}

/// The programs add 1 to zero, change that instruction so that it adds 10, and
/// run it again. Their status is the sum. `patched` is the offset of the
/// instruction.
fn check_changed_code(name: &str, program: &str, header: u64, patched: u64, bytes: [&[u8]; 2]) {
    for options in [&[][..], &["--record-profile", "coverage"]] {
        let files = Files::new();
        let all = [&files.options()[..], options, &[program]].concat();
        let result = run(&all, &[], None, Duration::from_secs(60));
        assert_eq!(result.status, Some(11), "{name}: {}", result.stderr);
        let file = files.bytes();
        let recording = open(&file);
        let address = 0x10000 + header + patched;
        let lane = read(&recording, &recording.lanes[0]).into_iter();
        let lane = lane.map(|recorded| recorded.instruction);
        let seen: Vec<_> = lane.filter(|(at, _)| *at == address).collect();
        let expected = if options.is_empty() {
            bytes
        } else {
            [&[][..]; 2]
        };
        assert_eq!(
            seen,
            expected.map(|bytes| (address, bytes.to_vec())),
            "{name}"
        );
    }
}

fn words(words: &[u32]) -> Vec<u8> {
    words.iter().flat_map(|word| word.to_le_bytes()).collect()
}

#[test]
fn changed_code_is_recorded_as_it_ran() {
    let code = [
        &[0x31, 0xff][..],                           // xor edi, edi
        &[0x83, 0xc7, 0x01],                         // again: add edi, 1
        &[0x83, 0xff, 0x0a],                         // cmp edi, 10
        &[0x7d, 0x09],                               // jge done
        &[0xc6, 0x05, 0xf3, 0xff, 0xff, 0xff, 0x0a], // mov byte ptr [again + 2], 10
        &[0xeb, 0xef],                               // jmp again
        &[0xb8, 0x3c, 0, 0, 0],                      // done: mov eax, 60
        &[0x0f, 0x05],                               // syscall
    ];
    let program = program_with_code("changed-x86_64", 62, 0, true, &code.concat());
    let bytes = [&[0x83, 0xc7, 0x01][..], &[0x83, 0xc7, 0x0a]];
    check_changed_code("x86_64", &program, 120, 2, bytes);

    let code = words(&[
        0xd280_0000, // mov x0, #0
        0x9100_0400, // again: add x0, x0, #1
        0xf100_281f, // cmp x0, #10
        0x5400_014a, // b.ge done
        0x10ff_ffa1, // adr x1, again
        0x1800_0142, // ldr w2, changed
        0xb900_0022, // str w2, [x1]
        0xd50b_7b21, // dc cvau, x1
        0xd503_3b9f, // dsb ish
        0xd50b_7521, // ic ivau, x1
        0xd503_3b9f, // dsb ish
        0xd503_3fdf, // isb
        0x17ff_fff5, // b again
        0xd280_0ba8, // done: mov x8, #93
        0xd400_0001, // svc #0
        0x9100_2800, // changed: add x0, x0, #10
    ]);
    let program = program_with_code("changed-aarch64", 183, 0, true, &code);
    let bytes = [&code[4..8], &code[60..64]];
    check_changed_code("aarch64", &program, 120, 4, bytes);

    let code = words(&[
        0x0000_0513, // li a0, 0
        0x0015_0513, // again: addi a0, a0, 1
        0x00a0_0293, // li t0, 10
        0x0055_5c63, // bge a0, t0, done
        0x0000_0317, // auipc t1, 0
        0x01c3_2383, // lw t2, 28(t1)
        0xfe73_2a23, // sw t2, -12(t1)
        0x0000_100f, // fence.i
        0xfe5f_f06f, // j again
        0x05d0_0893, // done: li a7, 93
        0x0000_0073, // ecall
        0x00a5_0513, // changed: addi a0, a0, 10
    ]);
    let program = program_with_code("changed-riscv64", 243, 0, true, &code);
    let bytes = [&code[4..8], &code[44..48]];
    check_changed_code("riscv64", &program, 120, 4, bytes);

    let code = words(&[
        0xe3a0_4000, // mov r4, #0
        0xe284_4001, // again: add r4, r4, #1
        0xe354_000a, // cmp r4, #10
        0xaa00_0008, // bge done
        0xe24f_0014, // adr r0, again
        0xe59f_3024, // ldr r3, changed
        0xe580_3000, // str r3, [r0]
        0xe280_1004, // add r1, r0, #4
        0xe3a0_2000, // mov r2, #0
        0xe3a0_780f, // mov r7, #0xf0000
        0xe287_7002, // add r7, r7, #2, which is cacheflush
        0xef00_0000, // svc #0
        0xeaff_fff3, // b again
        0xe1a0_0004, // done: mov r0, r4
        0xe3a0_7001, // mov r7, #1
        0xef00_0000, // svc #0
        0xe284_400a, // changed: add r4, r4, #10
    ]);
    let program = program_with_code("changed-arm", 40, 0x0500_0000, false, &code);
    let bytes = [&code[4..8], &code[64..68]];
    check_changed_code(ARM, &program, 84, 4, bytes);
}

/// Offset of the only instruction of [`library`], which returns to the caller.
const RETURN: u64 = 120;

/// A library for x86-64.
fn library(name: &str) -> String {
    let path = program_with_code(name, 62, 0, true, &[0xc3]);
    let mut file = std::fs::read(&path).unwrap();
    file[16] = 3;
    std::fs::write(&path, file).unwrap();
    path
}

/// A program that maps the library at `path`, calls it and unmaps it, twice.
fn program_with_library(name: &str, path: &str) -> String {
    let code = [
        &[0x48, 0x8d, 0x3d, 0x54, 0, 0, 0][..], // lea rdi, [path]
        &[0x31, 0xf6],                          // xor esi, esi, which is O_RDONLY
        &[0xb8, 2, 0, 0, 0],                    // mov eax, 2, which is open
        &[0x0f, 0x05],                          // syscall
        &[0x89, 0xc3],                          // mov ebx, eax
        &[0xbd, 2, 0, 0, 0],                    // mov ebp, 2
        &[0x31, 0xff],                          // again: xor edi, edi
        &[0xbe, 0, 0x10, 0, 0],                 // mov esi, 0x1000
        &[0xba, 5, 0, 0, 0],                    // mov edx, 5, to read and execute
        &[0x41, 0xba, 2, 0, 0, 0],              // mov r10d, 2, which is MAP_PRIVATE
        &[0x41, 0x89, 0xd8],                    // mov r8d, ebx
        &[0x45, 0x31, 0xc9],                    // xor r9d, r9d
        &[0xb8, 9, 0, 0, 0],                    // mov eax, 9, which is mmap
        &[0x0f, 0x05],                          // syscall
        &[0x49, 0x89, 0xc4],                    // mov r12, rax
        &[0x48, 0x8d, 0x48, RETURN as u8],      // lea rcx, [rax + RETURN]
        &[0xff, 0xd1],                          // call rcx
        &[0x4c, 0x89, 0xe7],                    // mov rdi, r12
        &[0xbe, 0, 0x10, 0, 0],                 // mov esi, 0x1000
        &[0xb8, 11, 0, 0, 0],                   // mov eax, 11, which is munmap
        &[0x0f, 0x05],                          // syscall
        &[0xff, 0xcd],                          // dec ebp
        &[0x75, 0xc5],                          // jne again
        &[0x31, 0xff],                          // xor edi, edi
        &[0xb8, 60, 0, 0, 0],                   // mov eax, 60, which is exit
        &[0x0f, 0x05],                          // syscall
        path.as_bytes(),
        &[0],
    ];
    program_with_code(name, 62, 0, true, &code.concat())
}

#[test]
fn a_recording_tells_when_modules_are_loaded() {
    let library = library("module.so");
    let program = program_with_library("loads-a-module", &library);
    let files = Files::new();
    let all = [&files.options()[..], &[&program]].concat();
    let result = run(&all, &[], None, Duration::from_secs(60));
    assert_eq!(result.status, Some(0), "{}", result.stderr);
    let bytes = files.bytes();
    let recording = open(&bytes);
    for capability in [Capabilities::MODULES, Capabilities::MAPPINGS] {
        assert!(recording.config.capabilities.contains(capability));
    }
    let lane = &recording.lanes[0];
    let events = system(&recording, lane);
    let before = |position: u64| {
        let events = events.iter().filter(move |(at, _)| *at <= position);
        State::after(events.map(|(_, event)| event))
    };

    // The first instruction already has the program and its process.
    let start = before(0);
    let [module] = start.modules() else {
        panic!("{start:?}");
    };
    assert_eq!((&*module.path, module.base), (&*program, 0x10000));
    assert!(module.is_program);
    assert_eq!(start.process, lane_process(lane));
    let instructions = read(&recording, lane);
    let mut numbers = Vec::new();
    for (position, recorded) in instructions.iter().enumerate() {
        let state = before(position as u64);
        let address = recorded.instruction.0;
        let module = state.module_at(address).unwrap();
        if module.path == library {
            assert_eq!(address - module.base, RETURN);
            assert_eq!(state.modules().len(), 2);
            assert!(!module.is_program);
            let digest = sha256::hex(&std::fs::read(&library).unwrap());
            assert_eq!(hexadecimal(&module.digest.unwrap()), digest);
            numbers.push(module.number);
        } else {
            assert_eq!(module.path, program);
        }
    }
    // The library was loaded twice, even if it had the same address again.
    assert!(numbers.len() == 2 && numbers[0] != numbers[1]);
    assert_eq!(before(instructions.len() as u64).modules().len(), 1);
}

fn hexadecimal(bytes: &[u8]) -> String {
    bytes.iter().map(|byte| format!("{byte:02x}")).collect()
}

#[test]
fn offsets_can_refer_to_a_library() {
    let library = library("offsets.so");
    let name = std::path::Path::new(&library).file_name().unwrap();
    let program = program_with_library("uses-offsets", &library);
    let range = format!("+{RETURN}:+{}", RETURN + 1);
    for module in [&*library, name.to_str().unwrap()] {
        let files = Files::new();
        let options = ["--record-module", module, "--record-range", &range];
        let all = [&files.options()[2..], &options, &[&program]].concat();
        let result = run(&all, &[], None, Duration::from_secs(60));
        assert_eq!(result.status, Some(0), "{}", result.stderr);
        let bytes = files.bytes();
        let recording = open(&bytes);
        let recorded = read(&recording, &recording.lanes[0]).into_iter();
        let code: Vec<_> = recorded.map(|recorded| recorded.instruction.1).collect();
        assert_eq!(code, [[0xc3], [0xc3]], "{module}");
        // Each of the two finds everything that is loaded at that time.
        let events = system(&recording, &recording.lanes[0]);
        let state = State::after(events.iter().map(|(_, event)| event));
        let paths: Vec<_> = state.modules().iter().map(|module| &*module.path).collect();
        assert_eq!(paths, [&*program, &*library]);
    }
    let files = Files::new();
    let options = ["--record-module", "other.so", "--record-range", &range];
    let all = [&files.options()[2..], &options, &[&program]].concat();
    let result = run(&all, &[], None, Duration::from_secs(60));
    let advice = "no module with the name `other.so` was loaded";
    assert!(result.stderr.contains(advice), "{}", result.stderr);
}

#[test]
fn processes_have_modules_of_their_own() {
    for arch in ARCHES.iter().chain(&COMPAT) {
        for case in named(arch, &["fork", "exec"]) {
            let files = Files::new();
            check_case(arch, &case, &files.options()[2..], &[]);
            let label = format!("{arch}/{}", case.name);
            let mut places = files.places(&label);
            // Signal handlers return through code of the system.
            places.remove("[vdso]");
            assert!(places.contains(&program(arch, &case.name)), "{places:?}");
            // An `execve` gives a process another address space.
            let bytes = files.bytes();
            let recording = open(&bytes);
            let mut spaces = BTreeSet::new();
            for (_, event) in recording.lanes.iter().flat_map(|l| system(&recording, l)) {
                if let SystemEvent::Process { process, space } = event {
                    spaces.insert((process, space));
                }
            }
            assert!(spaces.len() > 1, "{label}");
        }
    }
}

#[test]
fn a_file_describes_its_recording() {
    let files = Files::new();
    let hello = program("x86_64", "hello");
    let path = files.recording.to_str().unwrap();
    let result = run(
        &["--record", path, "--record-profile", "coverage", &hello],
        &[],
        None,
        Duration::from_secs(60),
    );
    assert_eq!(result.status, Some(41), "{}", result.stderr);
    let bytes = files.bytes();
    let recording = open(&bytes);
    let property = |name| recording.config.property(name).unwrap();
    assert_eq!(property("program"), hello);
    assert_eq!(property("threading"), "deterministic");
    assert!(property("recorder").starts_with("rax-user "));
    let instructions = read(&recording, &recording.lanes[0]);
    assert!(instructions.iter().all(|i| i.instruction.1.is_empty()));
    // The user learns why threads run differently, and what was recorded.
    let notice = "guest threads take turns while they are recorded";
    assert!(result.stderr.contains(notice), "{}", result.stderr);
    let summary = format!("{path}: {} instructions recorded", instructions.len());
    assert!(result.stderr.contains(&summary), "{}", result.stderr);
    let usage = format!("{path}: {} bytes, ", bytes.len());
    assert!(result.stderr.contains(&usage), "{}", result.stderr);
}

#[test]
fn unusable_options_are_rejected_before_the_program_runs() {
    let hello = program("x86_64", "hello");
    let check = |options: &[&str], status, reason: &str| {
        let options = [options, &[&*hello]].concat();
        let result = run(&options, &[], None, Duration::from_secs(60));
        assert_eq!(result.status, Some(status), "{options:?}");
        assert!(result.stderr.contains(reason), "{}", result.stderr);
        assert!(result.stdout.is_empty(), "{options:?}");
    };
    check(&["--record", "/nonexistent/file.rxt"], 125, "cannot record");
    check(&["--record", "x", "--record-cpu", "0"], 125, "virtual CPUs");
    check(&["--record-limit", "5"], 2, "--record <FILE>");
    let both = ["--record-with", "memory", "--record-without", "memory"];
    let options = [&["--record", "x"][..], &both].concat();
    check(&options, 125, "name the same feature");
}

/// What the CPU of a guest cannot report is missing from the recording. A user
/// who asks for it by its name gets no recording at all.
#[test]
fn a_recording_lacks_what_the_cpu_does_not_report() {
    let files = Files::new();
    let path = files.recording.to_str().unwrap();
    // The default is the standard profile.
    let standard = ["--record", path];
    let without = [&standard[..], &["--record-without", "memory"]].concat();
    let instructions = ["--record-profile", "instructions"];
    let with = [&standard[..], &instructions, &["--record-with", "memory"]].concat();
    let record = |arch: &str, options: &[&str]| {
        let hello = program(arch, "hello");
        let options = [options, &[&*hello]].concat();
        run(&options, &[], None, Duration::from_secs(60))
    };
    let (registers, reads) = (Capabilities::REGISTERS, Capabilities::READS);
    let has = |capability| {
        let bytes = files.bytes();
        let recording = open(&bytes);
        recording.config.capabilities.contains(capability)
    };
    const ADVICE: &str = "cannot report memory accesses";
    for (arch, options, has_reads, has_advice) in [
        (ARM, &standard[..], false, true),
        (ARM, &without, false, false),
        ("x86_64", &standard, true, false),
        ("x86_64", &without, false, false),
    ] {
        let label = format!("{arch} {options:?}");
        let result = record(arch, options);
        assert_eq!(result.status, Some(41), "{label}: {}", result.stderr);
        assert_eq!(result.stderr.contains(ADVICE), has_advice, "{label}");
        assert_eq!((has(registers), has(reads)), (true, has_reads), "{label}");
    }
    let result = record("x86_64", &with);
    assert_eq!(result.status, Some(41), "{}", result.stderr);
    assert_eq!((has(registers), has(reads)), (false, true));
    let result = record(ARM, &with);
    assert_eq!(result.status, Some(125), "{}", result.stderr);
    assert!(
        result.stderr.contains("memory accesses"),
        "{}",
        result.stderr
    );
    assert!(result.stdout.is_empty());
}
