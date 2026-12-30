//! These tests act as the CPU of a guest and read their recordings back.

use super::*;
use crate::chunk::Event;
use crate::file::{Capabilities, Lane as Recorded, Profile, Recording};
use crate::image::Image;
use crate::system::{Call, Cause, Change, End, Exception, Module, Return, SystemEvent, Tables};
use std::fmt::Write;
use std::path::PathBuf;

/// A process has one recording, so the tests take turns.
static TURN: Mutex<()> = Mutex::new(());

pub(super) struct Test {
    path: PathBuf,
    _turn: MutexGuard<'static, ()>,
}

impl Test {
    pub fn new(name: &str, change: impl FnOnce(&mut Settings)) -> Self {
        Self::with_lanes(name, LaneKind::Process, change)
    }

    pub fn with_lanes(name: &str, lanes: LaneKind, change: impl FnOnce(&mut Settings)) -> Self {
        let turn = lock(&TURN);
        let name = format!("rax-record-{}-{name}.rxt", std::process::id());
        let path = std::env::temp_dir().join(name);
        let mut settings = Settings::new(path.clone());
        change(&mut settings);
        start(settings, Architecture::riscv64(), lanes).unwrap();
        Self { path, _turn: turn }
    }

    pub fn read(&self) -> Vec<u8> {
        std::fs::read(&self.path).unwrap()
    }

    /// Ends the recording and describes its lanes.
    fn end(self) -> (Totals, Vec<String>) {
        let totals = detach().unwrap().unwrap();
        assert!(!is_active());
        let bytes = self.read();
        let recording = Recording::open(&bytes).unwrap();
        assert!(recording.directory.finished);
        assert_eq!(recording.is_complete(), totals.reason.is_complete());
        (totals, describe(&bytes))
    }
}

impl Drop for Test {
    fn drop(&mut self) {
        let _ = detach();
        let _ = std::fs::remove_file(&self.path);
    }
}

/// Lists the instructions of each lane by address, with `w`, `c` and `g` for
/// windows, contexts and gaps, and `!` in front of a fault.
fn describe(bytes: &[u8]) -> Vec<String> {
    let recording = Recording::open(bytes).unwrap();
    recording.verify(|_| true).unwrap();
    let lanes = recording.lanes.iter();
    lanes.map(|lane| describe_lane(&recording, lane)).collect()
}

fn describe_lane(recording: &Recording<'_>, lane: &Recorded) -> String {
    let forms = recording.forms(lane).unwrap();
    let mut text = lane.start.name.clone();
    let mut last = (None, None);
    for number in 0..lane.chunks() {
        let chunk = recording.chunk(lane, number).unwrap();
        let path = chunk.path().unwrap();
        let mut events = chunk.events.iter().peekable();
        let mut now = (Some(chunk.window), Some(chunk.context()));
        for position in 0..=path.len() {
            let mut marks = String::new();
            while let Some((_, event)) = events.next_if(|event| event.0 as usize == position) {
                match event {
                    Event::Window { number } => now.0 = Some(*number),
                    Event::Switch { context } => now.1 = Some(*context),
                    Event::Gap { instructions } => {
                        write!(marks, " g{}", instructions.unwrap()).unwrap();
                    }
                    Event::Outcome(Outcome::Faulted) => marks.push_str(" !"),
                    Event::Outcome(Outcome::Emulated) => marks.push_str(" ~"),
                    Event::Other { code, payload } => {
                        let event = SystemEvent::decode(*code, payload).unwrap().unwrap();
                        marks.push_str(&describe_system(event));
                    }
                    event => panic!("{event:?}"),
                }
            }
            let Some(form) = path.get(position) else {
                text.push_str(&marks);
                continue;
            };
            if last.0 != now.0 {
                write!(text, " w{}", now.0.unwrap()).unwrap();
            }
            if last.1 != now.1 {
                write!(text, " c{}", now.1.unwrap()).unwrap();
            }
            last = now;
            let form = chunk.forms[*form as usize];
            let address = forms[form as usize].site.address;
            let space = if marks.ends_with(['!', '~']) { "" } else { " " };
            write!(text, "{marks}{space}{address:x}").unwrap();
        }
    }
    if let Some(end) = &lane.end {
        write!(text, " {:?} -{}", end.reason, end.omitted.unwrap()).unwrap();
    }
    text
}

/// Most tests have no address spaces, so that all of them have the number 0.
fn describe_system(event: SystemEvent) -> String {
    match event {
        SystemEvent::Process { space: 0, .. } => String::new(),
        SystemEvent::Process { process, space } => format!(" p{process}/{space}"),
        SystemEvent::Loaded(module) => format!(" +{}@{:x}", module.number, module.base),
        SystemEvent::Unloaded { module } => format!(" -{module}"),
        SystemEvent::Mapped(mapping) => format!(" [{:x}", mapping.address),
        SystemEvent::Unmapped { address, .. } => format!(" ]{address:x}"),
        SystemEvent::Called(call) => format!(" call:{}", call.context),
        SystemEvent::Returned(result) => format!(" return:{}={}", result.context, result.value),
        SystemEvent::Exception(exception) => format!(" exception:{}", exception.context),
        SystemEvent::ThreadStarted { context } => format!(" start:{context}"),
        SystemEvent::ProcessEnded { process, .. } => format!(" end:{process}"),
        SystemEvent::Resumed { context } => format!(" resumed:{context}"),
        SystemEvent::Space(None) => " space:-".into(),
        SystemEvent::Space(Some(tables)) => format!(" space:{:x}", tables.root),
        SystemEvent::Privilege { level } => format!(" level:{level}"),
        SystemEvent::Cpu { number, .. } => format!(" cpu:{number}"),
        event => panic!("{event:?}"),
    }
}

fn enter(process: u32, number: u64) {
    super::enter(Context {
        process,
        number,
        ..Context::default()
    });
}

/// Runs an instruction whose bytes are `bytes`.
fn step_with(address: u64, code: Option<u64>, bytes: &[u8], outcome: Option<Outcome>) {
    let here = Here {
        isa: Isa::Riscv64,
        address,
        mode: 0,
        code,
        domain: None,
    };
    let fetch = |buffer: &mut [u8; LONGEST]| {
        buffer[..bytes.len()].copy_from_slice(bytes);
        bytes.len()
    };
    if is_active()
        && let Some(step) = begin(here, fetch)
    {
        step.end(outcome);
    }
}

fn run(addresses: impl IntoIterator<Item = u64>) {
    for address in addresses {
        step_with(address, Some(0), &[0x13, 0, 0, 0], None);
    }
}

#[test]
fn a_recording_has_all_instructions_in_order() {
    let test = Test::new("order", |settings| settings.chunk_instructions = 3);
    enter(5, 5);
    run([1, 2, 3, 1, 2, 3, 4]);
    enter(5, 6);
    run([1]);
    step_with(2, Some(0), &[], Some(Outcome::Faulted));
    step_with(9, Some(0), &[0x73, 0, 0, 0], Some(Outcome::Emulated));
    let (totals, lanes) = test.end();
    let expected = "process 5 w0 c5 1 2 3 1 2 3 4 c6 1 !2 ~9 GuestExit -0";
    assert_eq!(lanes, [expected]);
    assert_eq!((totals.instructions, totals.windows), (10, 1));
    assert_eq!((totals.reason, totals.processes), (EndReason::GuestExit, 0));
}

#[test]
fn a_chunk_names_only_contexts_that_ran() {
    let test = Test::new("contexts", |settings| settings.chunk_instructions = 2);
    for context in [7, 8, 9] {
        enter(1, context);
        run([1, 2]);
    }
    detach().unwrap().unwrap();
    let bytes = test.read();
    let recording = Recording::open(&bytes).unwrap();
    let index = recording.index(&recording.lanes[0]).unwrap();
    let contexts = index[0].contexts.iter();
    let chunks = contexts.map(|(context, chunks)| (*context, chunks.iter().collect()));
    let expected: [(u64, Vec<usize>); 3] = [(7, vec![0]), (8, vec![1]), (9, vec![2])];
    assert_eq!(chunks.collect::<Vec<_>>(), expected);
}

#[test]
fn windows_and_gaps_are_marked() {
    let test = Test::new("windows", |settings| {
        settings.plan = Plan {
            start: Some(Place::Address(2)),
            end: Some(Place::Address(6)),
            repeat: true,
            max_windows: Some(2),
            ranges: vec!["2:3".parse().unwrap(), "5:9".parse().unwrap()],
            ..Plan::default()
        };
    });
    enter(1, 1);
    run(1..8);
    run(1..8);
    assert!(!is_active());
    // These follow the end of the recording.
    run(1..8);
    let (totals, lanes) = test.end();
    let expected = "process 1 w0 c1 2 g2 5 w1 2 g2 5 WindowLimit -8";
    assert_eq!(lanes, [expected]);
    assert_eq!((totals.windows, totals.omitted), (2, 8));
}

#[test]
fn other_contexts_do_not_interrupt_the_selected_one() {
    let test = Test::new("filter", |settings| {
        settings.filter.contexts = vec![2];
        settings.plan.start_after = 1;
    });
    enter(1, 1);
    // They neither count nor begin a window.
    run([1, 1, 1]);
    enter(1, 2);
    run([2, 3]);
    enter(1, 1);
    run([4]);
    enter(1, 2);
    run([5]);
    let (_, lanes) = test.end();
    assert_eq!(lanes, ["process 1 w0 c2 3 5 GuestExit -5"]);
}

#[test]
fn a_recording_without_instructions_says_why() {
    let test = Test::new("never", |settings| {
        settings.plan.start = Some(Place::Address(100));
    });
    enter(1, 1);
    run([1, 2, 3]);
    let (totals, lanes) = test.end();
    assert_eq!(lanes, ["process NeverTriggered -3"]);
    assert_eq!((totals.windows, totals.instructions), (0, 0));
}

#[test]
fn a_file_without_lanes_is_not_complete() {
    let test = Test::new("early", |_| {});
    let bytes = test.read();
    let recording = Recording::open(&bytes).unwrap();
    assert!(!recording.is_complete());
    // The first instruction is in memory, but its lane is already in the file.
    enter(1, 1);
    run([1]);
    let bytes = test.read();
    let recording = Recording::open(&bytes).unwrap();
    assert_eq!(recording.lanes.len(), 1);
    assert!(!recording.is_complete());
}

#[test]
fn offsets_follow_the_loaded_program() {
    let test = Test::new("offsets", |settings| {
        settings.plan.start = Some(Place::Offset(2));
        settings.plan.end = Some(Place::Offset(4));
        settings.plan.repeat = true;
    });
    run([2]);
    for start in [0x100, 0x200] {
        super::enter(Context {
            process: 1,
            number: 1,
            space: 0,
            program: Some(start),
        });
        run(start..start + 5);
    }
    let (_, lanes) = test.end();
    assert_eq!(lanes, ["process 1 w0 c1 102 103 w1 202 203 GuestExit -7"]);
}

pub(super) fn enter_space(process: u32, number: u64, space: u64) {
    super::enter(Context {
        process,
        number,
        space,
        program: None,
    });
}

/// The address space contains only code of these modules.
fn observe_modules(space: u64, version: u64, modules: &[(u64, &str)]) {
    let region = |(base, path): &(u64, &str)| {
        let mut image = Image::default();
        image.size = 0x100;
        Region {
            start: *base,
            end: base + 0x100,
            image: Some(Loaded {
                base: *base,
                image: image.into(),
                path: (*path).into(),
            }),
            ..Region::default()
        }
    };
    observe(space, version, || modules.iter().map(region).collect());
}

#[test]
fn the_first_instruction_finds_the_state_of_the_system() {
    let test = Test::new("system", |settings| {
        settings.plan.start = Some(Place::Address(0x101));
        settings.plan.end = Some(Place::Address(0x103));
        settings.plan.repeat = true;
    });
    enter_space(1, 1, 5);
    observe_modules(5, 0, &[(0x100, "a"), (0x200, "b")]);
    run([0x100]);
    observe_modules(5, 1, &[(0x100, "a")]);
    run([0x101]);
    observe_modules(5, 2, &[(0x100, "a"), (0x300, "c")]);
    run([0x102]);
    // Nothing is reported while no window is open.
    observe_modules(5, 3, &[(0x100, "a")]);
    run([0x103]);
    observe_modules(5, 4, &[(0x100, "a"), (0x400, "d")]);
    run([0x101]);
    // Another process has other modules, and the first one still knows its own.
    enter_space(2, 2, 6);
    observe_modules(6, 4, &[(0x100, "a")]);
    run([0x102]);
    enter_space(1, 1, 5);
    observe_modules(5, 4, &[]);
    run([0x102]);
    let (_, lanes) = test.end();
    let expected = "process 1 w0 c1 p1/5 +0@100 [100 101 +1@300 [300 102 \
                    w1 -1 +2@400 ]300 [400 101 c2 p2/6 +3@100 [100 102 c1 p1/5 102 GuestExit -2";
    assert_eq!(lanes, [expected]);
}

fn call(context: u64) {
    tell(|| {
        SystemEvent::Called(Call {
            context,
            ..Call::default()
        })
    });
}

fn answer(context: u64, value: u64) {
    tell(|| {
        SystemEvent::Returned(Return {
            context,
            value,
            ..Return::default()
        })
    });
}

#[test]
fn what_follows_a_recorded_instruction_is_recorded() {
    let test = Test::new("events", |settings| {
        settings.filter.contexts = vec![1, 2, 4];
        settings.plan.ranges = vec![Range {
            start: Place::Address(0x100),
            end: Place::Address(0x110),
        }];
    });
    enter(1, 1);
    call(1);
    run([0x100]);
    call(1);
    tell(|| SystemEvent::ThreadStarted { context: 2 });
    tell(|| SystemEvent::ThreadStarted { context: 3 });
    // The second thread is excluded while the call of the first one ends.
    enter(1, 2);
    run([0x200]);
    call(2);
    answer(2, 5);
    answer(1, 6);
    tell(|| SystemEvent::Resumed { context: 1 });
    tell(|| SystemEvent::Resumed { context: 2 });
    tell(|| SystemEvent::ThreadStarted { context: 4 });
    // This thread is not selected.
    enter(1, 3);
    run([0x100]);
    call(3);
    answer(3, 8);
    enter(1, 1);
    run([0x101]);
    tell(|| SystemEvent::ProcessEnded {
        process: 1,
        end: End::Exited(0),
    });
    let (_, lanes) = test.end();
    let expected = "process 1 w0 c1 100 call:1 start:2 return:1=6 resumed:1 g1 101 end:1 \
                    GuestExit -2";
    assert_eq!(lanes, [expected]);
}

/// Runs an instruction of a machine.
fn run_in(domain: Domain, address: u64) {
    let here = Here {
        isa: Isa::Riscv64,
        address,
        mode: 0,
        code: None,
        domain: Some(&domain),
    };
    begin(here, |_| 0).unwrap().end(None);
}

fn interrupt(context: u64) {
    tell(|| {
        SystemEvent::Exception(Exception {
            context,
            cause: Cause::Interrupt,
            ..Exception::default()
        })
    });
}

#[test]
fn a_machine_tells_about_its_cpus() {
    let test = Test::with_lanes("machine", LaneKind::Machine, |settings| {
        settings.image = Some(Module {
            base: 0x1000,
            ..Module::default()
        });
    });
    let domain = |privilege, root: Option<u64>| Domain {
        privilege,
        tables: root.map(|root| Tables {
            root,
            ..Tables::default()
        }),
    };
    assert!(!has_entered());
    enter(0, 0);
    assert!(has_entered());
    run_in(domain(3, None), 1);
    tell(|| SystemEvent::Cpu {
        number: 1,
        change: Change::Started,
    });
    // The second CPU has not run yet.
    enter(0, 1);
    interrupt(1);
    run_in(domain(3, None), 2);
    run_in(domain(1, Some(0x8000)), 3);
    run_in(domain(1, Some(0x8000)), 4);
    run_in(domain(0, Some(0x8000)), 5);
    enter(0, 0);
    run_in(domain(0, Some(0x9000)), 6);
    let (_, lanes) = test.end();
    let expected = "machine w0 c0 +0@1000 space:- level:3 1 c1 cpu:1 exception:1 2 \
                    space:8000 level:1 3 4 level:0 5 c0 space:9000 6 GuestExit -0";
    assert_eq!(lanes, [expected]);
}

#[test]
fn a_context_is_interrupted_while_others_run() {
    let test = Test::with_lanes("interrupts", LaneKind::Machine, |settings| {
        settings.filter.contexts = vec![1];
    });
    enter(0, 0);
    interrupt(0);
    run([9]);
    // The window begins with the first instruction of a selected context.
    enter(0, 1);
    interrupt(1);
    run([1]);
    enter(0, 0);
    interrupt(0);
    run([9]);
    interrupt(1);
    enter(0, 1);
    interrupt(1);
    run([2]);
    let (_, lanes) = test.end();
    let expected = "machine w0 c1 1 exception:1 exception:1 2 GuestExit -2";
    assert_eq!(lanes, [expected]);
}

#[test]
fn offsets_can_refer_to_a_module_by_its_name() {
    let test = Test::new("module", |settings| {
        settings.module = Some("b.so".into());
        settings.plan.start = Some(Place::Offset(1));
        settings.plan.end = Some(Place::Offset(2));
        settings.plan.repeat = true;
    });
    enter_space(1, 1, 5);
    run([1, 0x201]);
    observe_modules(5, 0, &[(0x100, "/a.so"), (0x200, "/b.so")]);
    run([1, 0x101, 0x201, 0x202]);
    // It is loaded somewhere else, and then unloaded.
    observe_modules(5, 1, &[(0x300, "/b.so")]);
    run([0x201, 0x301, 0x302]);
    observe_modules(5, 2, &[]);
    run([0x301]);
    let (totals, lanes) = test.end();
    let expected = "process 1 w0 c1 p1/5 +0@100 +1@200 [100 [200 201 \
                    w1 -0 -1 +2@300 ]100 [300 301 GuestExit -8";
    assert_eq!(lanes, [expected]);
    assert_eq!(totals.advice, None);
}

#[test]
fn a_module_that_is_missing_or_ambiguous_is_pointed_out() {
    let run_with = |modules: &[(u64, &str)]| {
        let test = Test::new("advice", |settings| {
            settings.module = Some("b.so".into());
            settings.plan.start = Some(Place::Offset(1));
        });
        enter_space(1, 1, 5);
        observe_modules(5, 0, modules);
        run([0x100]);
        test.end().0
    };
    let totals = run_with(&[(0x100, "/a.so")]);
    assert_eq!(totals.reason, EndReason::NeverTriggered);
    assert!(totals.to_string().contains("no module"), "{totals}");
    let totals = run_with(&[(0x100, "/a/b.so"), (0x200, "/b/b.so")]);
    assert!(totals.to_string().contains("several modules"), "{totals}");
}

#[test]
fn another_instruction_set_ends_the_recording() {
    let test = Test::new("isa", |settings| {
        settings.plan.ranges = vec!["1:3".parse().unwrap()];
    });
    let other = |address| Here {
        isa: Isa::X86_64,
        address,
        mode: 64,
        code: None,
        domain: None,
    };
    enter(1, 1);
    run([1]);
    // It is not selected, so its set does not matter.
    begin(other(9), |_| 0).unwrap().end(None);
    assert!(begin(other(1), |_| 0).is_none());
    run([2]);
    let bytes = test.read();
    let recording = Recording::open(&bytes).unwrap();
    let end = recording.lanes[0].end.as_ref().unwrap();
    assert_eq!(end.detail, "the next instruction is one of x86_64");
    let (totals, lanes) = test.end();
    assert_eq!(lanes, ["process 1 w0 c1 1 Unsupported -1"]);
    assert_eq!(totals.reason, EndReason::Unsupported);
}

#[test]
fn the_usage_covers_the_whole_recording() {
    let test = Test::new("usage", |settings| settings.chunk_instructions = 4);
    enter(1, 1);
    run(0..10);
    let size = |test: &Test| test.read().len() as u64;
    let totals = detach().unwrap().unwrap();
    let usage = totals.usage;
    assert_eq!((usage.size, usage.instructions), (size(&test), 10));
    // The last chunk is encoded while the guest waits.
    assert!(!usage.encoding.is_zero() && !usage.waiting.is_zero());
    assert!(usage.waiting <= usage.elapsed);
}

#[test]
fn changed_code_is_another_instruction() {
    let test = Test::new("code", |_| {});
    let (first, second) = ([0x13, 0, 0, 0], [0x93, 0, 0, 0]);
    enter(1, 1);
    step_with(1, Some(0), &first, None);
    // The version says that nothing has changed, so nothing is fetched.
    step_with(1, Some(0), &second, None);
    step_with(1, Some(1), &second, None);
    // Without a version, every instruction is compared.
    step_with(1, None, &first, None);
    step_with(1, None, &second, None);
    step_with(1, None, &second[..2], None);
    // Another address space counts on its own.
    super::enter(Context {
        process: 1,
        number: 1,
        space: 1,
        program: None,
    });
    step_with(1, Some(1), &first, None);
    detach().unwrap().unwrap();
    let bytes = test.read();
    let recording = Recording::open(&bytes).unwrap();
    let lane = &recording.lanes[0];
    let forms = recording.forms(lane).unwrap();
    let path = recording.chunk(lane, 0).unwrap().path().unwrap();
    let executed = path
        .iter()
        .map(|form| &forms[*form as usize].site.bytes[..]);
    let expected = [
        &first[..],
        &first,
        &second,
        &first,
        &second,
        &second[..2],
        &first,
    ];
    assert_eq!(executed.collect::<Vec<_>>(), expected);
    assert_eq!(forms.len(), 3);
}

#[test]
fn coverage_has_no_bytes() {
    let test = Test::new("coverage", |settings| settings.profile = Profile::Coverage);
    enter(1, 1);
    step_with(1, None, &[0x67, 0x80, 0, 0], None);
    detach().unwrap().unwrap();
    let bytes = test.read();
    let recording = Recording::open(&bytes).unwrap();
    let expected = Capabilities::OUTCOMES.with(Capabilities::TRANSITIONS);
    assert_eq!(recording.config.capabilities, expected);
    let forms = recording.forms(&recording.lanes[0]).unwrap();
    assert_eq!(forms[0].site.flow, crate::form::Flow::Return);
    assert!(forms[0].site.bytes.is_empty());
}

/// Someone who reads the old file must not lose its contents.
#[cfg(unix)]
#[test]
fn a_new_recording_replaces_the_file() {
    let test = Test::new("replaced", |_| {});
    enter(1, 1);
    step_with(1, None, &[0x67, 0x80, 0, 0], None);
    detach().unwrap().unwrap();
    let old = test.read();
    let mut reader = std::fs::File::open(&test.path).unwrap();
    // The path can also be a link, which stays one.
    let link = test.path.with_extension("link");
    std::os::unix::fs::symlink(&test.path, &link).unwrap();
    let settings = Settings::new(link.clone());
    start(settings, Architecture::riscv64(), LaneKind::Process).unwrap();
    detach().unwrap().unwrap();
    let is_link = link.is_symlink();
    std::fs::remove_file(link).unwrap();
    assert!(is_link);
    assert_ne!(test.read(), old);
    let mut seen = Vec::new();
    std::io::Read::read_to_end(&mut reader, &mut seen).unwrap();
    assert_eq!(seen, old);
}

#[test]
fn threads_write_lanes_of_their_own() {
    let test = Test::with_lanes("threads", LaneKind::Thread, |settings| {
        settings.chunk_instructions = 16;
        settings.plan.limit = Some(1000);
    });
    let worker = |thread: u64| {
        enter(1, thread);
        run((0..2000).map(|step| thread * 100 + step % 5));
        leave();
    };
    std::thread::scope(|scope| {
        for thread in 1..4 {
            scope.spawn(move || worker(thread));
        }
    });
    let totals = detach().unwrap().unwrap();
    assert_eq!(totals.instructions, 1000);
    assert_eq!(totals.reason, EndReason::InstructionLimit);
    let bytes = test.read();
    let recording = Recording::open(&bytes).unwrap();
    recording.verify(|_| true).unwrap();
    assert!(recording.is_complete());
    let recorded = recording.lanes.iter().map(|lane| {
        let end = lane.end.as_ref().unwrap();
        end.instructions
    });
    assert_eq!(recorded.sum::<u64>(), 1000);
    let mut epochs = Vec::new();
    for lane in &recording.lanes {
        let index = recording.index(lane).unwrap();
        epochs.extend(index[0].chunks.iter().map(|chunk| chunk.epoch));
        assert!(lane.start.name.starts_with("process 1, thread "));
    }
    epochs.sort_unstable();
    assert_eq!(epochs, (0..epochs.len() as u64).collect::<Vec<_>>());
}

/// Runs instructions, and those that need no announcement at once. Returns the
/// number of these.
fn run_fast(addresses: &[u64]) -> u64 {
    let (mut at, mut fast) = (0, 0);
    while at < addresses.len() {
        let left = &addresses[at..];
        let Some(skip) = skip(left[0], left.len() as u64) else {
            run([left[0]]);
            at += 1;
            continue;
        };
        let stop = left
            .iter()
            .position(|address| skip.stops.contains(*address));
        let count = stop.unwrap_or(left.len()).min(skip.count as usize);
        assert_ne!(count, 0);
        skipped(count as u64);
        at += count;
        fast += count as u64;
    }
    fast
}

#[test]
fn instructions_can_run_without_an_announcement() {
    let mut state = 7u64;
    let mut random = move |below: u64| {
        state = state
            .wrapping_mul(0x5851_f42d_4c95_7f2d)
            .wrapping_add(0x1405_7b7e_f767_814f);
        (state >> 33) % below
    };
    let (mut fast, mut recorded, mut windows) = (0, 0, 0);
    for round in 0..400 {
        let mut choose = |chance: u64, below: u64| (random(chance) == 0).then(|| random(below));
        let plan = Plan {
            start_after: choose(3, 700).unwrap_or(0),
            start: choose(2, 60).map(Place::Address),
            end: choose(3, 60).map(Place::Address),
            limit: choose(3, 100).map(|limit| limit + 1),
            repeat: choose(2, 1).is_some(),
            max_windows: choose(4, 5).map(|windows| windows + 1),
            ranges: (0..choose(2, 3).unwrap_or(0))
                .filter_map(|_| choose(1, 60))
                .map(|start| Range {
                    start: Place::Address(start),
                    end: Place::Address(start + 3),
                })
                .collect(),
        };
        let selected = choose(3, 2).into_iter().collect::<Vec<_>>();
        // Two threads that take turns, in loops that jump now and then.
        let mut address = 0;
        let turns = (0..12).map(|turn| {
            let length = random(200);
            let addresses = (0..length).map(|_| {
                address = match random(12) {
                    0 => random(400),
                    _ => address + 1,
                };
                address
            });
            (turn % 2, addresses.collect::<Vec<_>>())
        });
        let turns: Vec<_> = turns.collect();
        let record = |run: &mut dyn FnMut(&[u64])| {
            let test = Test::new("fast", |settings| {
                settings.plan = plan.clone();
                settings.filter.contexts = selected.clone();
            });
            for (thread, addresses) in &turns {
                enter(1, *thread);
                run(addresses);
            }
            test.end()
        };
        let mut expected = record(&mut |addresses| run(addresses.iter().copied()));
        let found = record(&mut |addresses| fast += run_fast(addresses));
        // Only the times may be different.
        expected.0.usage = Usage {
            size: expected.0.usage.size,
            ..found.0.usage
        };
        assert_eq!(found, expected, "round {round}: {plan:?}, {selected:?}");
        recorded += found.0.instructions;
        windows += found.0.windows;
    }
    // The comparison is worth something only if both kinds occur often.
    assert!(fast > 100_000, "{fast}");
    assert!(recorded > 20_000 && windows > 1000, "{recorded}, {windows}");
}

#[test]
fn nothing_is_skipped_that_another_thread_could_select() {
    let start = Plan {
        start: Some(Place::Address(500)),
        ..Plan::default()
    };
    let count = |lanes, plan: &Plan| {
        let test = Test::with_lanes("others", lanes, |settings| settings.plan = plan.clone());
        enter(1, 1);
        let count = run_fast(&(0..100).collect::<Vec<_>>());
        test.end();
        count
    };
    assert_eq!(count(LaneKind::Process, &start), 100);
    // The other thread can reach the start at any time.
    assert_eq!(count(LaneKind::Thread, &start), 0);
    // Then only the instructions in the range matter.
    let range = Range {
        start: Place::Address(20),
        end: Place::Address(30),
    };
    let ranges = Plan {
        ranges: vec![range],
        ..start
    };
    assert_eq!(count(LaneKind::Thread, &ranges), 90);
}

/// Addresses that do not compress well.
fn noise(seed: u64, count: u64) -> impl Iterator<Item = u64> {
    let next = |state: &u64| Some(state.wrapping_mul(0x5851_f42d_4c95_7f2d) + 1);
    std::iter::successors(Some(seed), next)
        .map(|state| state >> 20)
        .take(count as usize)
}

/// Addresses that a lane has executed, and its last page.
fn executed(recording: &Recording<'_>, lane: &Recorded) -> Vec<u64> {
    let forms = recording.forms(lane).unwrap();
    let chunks = (0..lane.chunks()).map(|number| recording.chunk(lane, number).unwrap());
    let addresses = chunks.flat_map(|chunk| {
        let path = chunk.path().unwrap().into_iter();
        let forms = path.map(|form| &forms[chunk.forms[form as usize] as usize]);
        forms.map(|form| form.site.address).collect::<Vec<_>>()
    });
    addresses.collect()
}

#[test]
fn a_file_stays_within_its_limit() {
    // With few instructions in a chunk, the file has several index pages.
    for (chunk, limit) in [
        (500, MIN_SIZE),
        (500, MIN_SIZE + 1),
        (500, 100_000),
        (500, 300_000),
        (20, MIN_SIZE),
        (20, 400_000),
    ] {
        let test = Test::new("size", |settings| {
            settings.chunk_instructions = chunk;
            settings.max_size = Some(limit);
        });
        enter(1, 1);
        let count = 60_000;
        run(noise(limit, count));
        assert!(!is_active());
        let totals = detach().unwrap().unwrap();
        assert_eq!(totals.reason, EndReason::SizeLimit);
        assert_eq!(totals.instructions % u64::from(chunk), 0);

        let bytes = test.read();
        let recording = Recording::open(&bytes).unwrap();
        recording.verify(|_| true).unwrap();
        assert!(recording.is_complete());
        let length = bytes.len() as u64;
        assert!(length <= limit, "{length} bytes instead of {limit}");
        assert!(length > limit * 7 / 10, "only {length} bytes of {limit}");
        let lane = &recording.lanes[0];
        let end = lane.end.as_ref().unwrap();
        assert_eq!(end.reason, EndReason::SizeLimit);
        assert_eq!(end.omitted, Some(totals.omitted));
        let expected: Vec<u64> = noise(limit, totals.instructions).collect();
        assert_eq!(executed(&recording, lane), expected);
    }
}

#[test]
fn nothing_after_a_chunk_without_room_is_recorded() {
    let test = Test::new("room", |settings| {
        settings.max_size = Some(MIN_SIZE);
        settings.plan.limit = Some(30_000);
    });
    enter(1, 1);
    run(noise(1, 30_100));
    // The limit was reached first, but its instructions are not in the file.
    let (totals, lanes) = test.end();
    assert_eq!(totals.reason, EndReason::SizeLimit);
    assert_eq!((totals.instructions, totals.omitted), (0, 30_000));
    assert_eq!(lanes, ["process 1 SizeLimit -30000"]);
}

#[test]
fn threads_share_the_limit_for_the_file() {
    let limit = 200_000;
    let test = Test::with_lanes("sizes", LaneKind::Thread, |settings| {
        settings.chunk_instructions = 300;
        settings.max_size = Some(limit);
    });
    std::thread::scope(|scope| {
        for thread in 1..5 {
            scope.spawn(move || {
                enter(1, thread);
                run(noise(thread, 20_000));
                leave();
            });
        }
    });
    let totals = detach().unwrap().unwrap();
    assert_eq!(totals.reason, EndReason::SizeLimit);
    let bytes = test.read();
    assert!(bytes.len() as u64 <= limit, "{} bytes", bytes.len());
    let recording = Recording::open(&bytes).unwrap();
    recording.verify(|_| true).unwrap();
    assert!(recording.is_complete());
    let mut instructions = 0;
    for lane in &recording.lanes {
        // The others can have used all of the space before this thread had
        // enough instructions for a chunk.
        if lane.chunks() == 0 {
            continue;
        }
        let context = recording.chunk(lane, 0).unwrap().context();
        let addresses = executed(&recording, lane);
        let expected: Vec<u64> = noise(context, addresses.len() as u64).collect();
        assert_eq!(addresses, expected);
        instructions += addresses.len() as u64;
    }
    assert_eq!(totals.instructions, instructions);
}

#[test]
fn a_limit_that_no_file_can_keep_is_refused() {
    let _turn = lock(&TURN);
    let mut settings = Settings::new(PathBuf::from("never-created.rxt"));
    settings.max_size = Some(MIN_SIZE - 1);
    let path = settings.path.clone();
    let result = start(settings, Architecture::riscv64(), LaneKind::Process);
    assert!(matches!(result, Err(FormatError::Invalid(_))));
    assert!(!is_active() && !path.exists());
}

#[test]
fn a_full_disk_ends_the_recording_but_not_the_guest() {
    let full = PathBuf::from("/dev/full");
    if !full.exists() {
        return;
    }
    let _turn = lock(&TURN);
    let settings = Settings::new(full);
    let result = start(settings, Architecture::riscv64(), LaneKind::Process);
    assert!(matches!(result, Err(FormatError::Io(_))));
    assert!(!is_active() && detach().is_none());
}

/// Whether this process only runs the test with this name. If it does not, the
/// test runs in a new process, and the caller has nothing left to do.
///
/// A test that forks needs this. Its child starts threads, which takes locks of
/// the standard library, and in the child nobody releases a lock that a thread
/// of another test had at that moment.
#[cfg(unix)]
fn is_alone(test: &str) -> bool {
    const ALONE: &str = "RAX_TEST_ALONE";
    if std::env::var_os(ALONE).is_some() {
        return true;
    }
    let output = std::process::Command::new(std::env::current_exe().unwrap())
        .args([&format!("session::tests::{test}"), "--exact"])
        .env(ALONE, "1")
        .output()
        .unwrap();
    let text = String::from_utf8_lossy(&output.stdout);
    let errors = String::from_utf8_lossy(&output.stderr);
    assert!(output.status.success(), "{text}{errors}");
    assert!(text.contains("1 passed"), "there is no test {test}");
    false
}

/// Forks. The child calls `run` and then ends without a trace of the tests.
/// The test must have asked `is_alone`.
#[cfg(unix)]
fn fork(run: impl FnOnce()) -> libc::pid_t {
    before_fork();
    // SAFETY: no thread of another test exists. The one that waits for the test
    // holds no lock that the child needs, and the child leaves with `_exit`.
    let child = unsafe { libc::fork() };
    if child == 0 {
        forked();
        let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(run));
        // SAFETY: this ends the process at once.
        unsafe { libc::_exit(result.is_err().into()) };
    }
    assert!(child > 0);
    child
}

/// Waits for a child that has to end without a panic or a signal.
#[cfg(unix)]
fn join(child: libc::pid_t) {
    assert_eq!(wait(child), 0, "status of the child");
}

#[cfg(unix)]
fn wait(child: libc::pid_t) -> libc::c_int {
    let mut status = 0;
    // SAFETY: `status` is writable.
    assert_eq!(unsafe { libc::waitpid(child, &mut status, 0) }, child);
    status
}

#[cfg(unix)]
#[test]
fn a_fork_continues_in_a_lane_of_its_own() {
    if !is_alone("a_fork_continues_in_a_lane_of_its_own") {
        return;
    }
    let test = Test::new("fork", |settings| settings.chunk_instructions = 4);
    enter(1, 1);
    run(1..7);
    let child = fork(|| {
        run([7]);
        enter(2, 2);
        run([8, 9, 1, 2, 3]);
        detach();
    });
    run([7]);
    join(child);
    enter(1, 1);
    run([10]);
    let (totals, lanes) = test.end();
    let mut lanes = lanes;
    lanes.sort_unstable();
    let expected = [
        "process 1 w0 c1 1 2 3 4 5 6 7 a GuestExit -0",
        "process 1 w0 c1 7 c2 8 9 1 2 3 GuestExit -0",
    ];
    assert_eq!(lanes, expected);
    assert_eq!(totals.instructions, 14);
}

#[cfg(unix)]
#[test]
fn both_processes_return_from_a_fork() {
    if !is_alone("both_processes_return_from_a_fork") {
        return;
    }
    let test = Test::new("fork-events", |_| {});
    enter(1, 1);
    run([1]);
    call(1);
    let child = fork(|| {
        enter(2, 2);
        answer(2, 0);
        run([2]);
        detach();
    });
    join(child);
    answer(1, 2);
    run([2]);
    let (_, mut lanes) = test.end();
    lanes.sort_unstable();
    let expected = [
        "process 1 w0 c1 1 call:1 return:1=2 2 GuestExit -0",
        "process 2 w0 c2 return:2=0 2 GuestExit -0",
    ];
    assert_eq!(lanes, expected);
}

/// Ends the current process without running an instruction.
fn end_process(process: u64) {
    tell(|| SystemEvent::ProcessEnded {
        process,
        end: End::Killed(9),
    });
}

#[cfg(unix)]
#[test]
fn a_process_can_end_before_its_first_instruction() {
    if !is_alone("a_process_can_end_before_its_first_instruction") {
        return;
    }
    let first = "process 1 w0 c1 1 GuestExit -0";
    let second = "process 2 return:2=0 end:2 GuestExit -0";
    for (selected, address, expected) in [
        (vec![], 1, vec![first, second]),
        // The second process is not recorded.
        (vec![1], 1, vec![first]),
        // The instruction that makes it is not in the range.
        (vec![], 5, vec!["process GuestExit -1"]),
    ] {
        let test = Test::new("fork-ends", |settings| {
            settings.filter.processes = selected.clone();
            settings.plan.ranges = vec![Range {
                start: Place::Address(1),
                end: Place::Address(2),
            }];
        });
        enter(1, 1);
        run([address]);
        let child = fork(|| {
            enter(2, 2);
            answer(2, 0);
            end_process(2);
            detach();
        });
        join(child);
        let (_, mut lanes) = test.end();
        lanes.sort_unstable();
        assert_eq!(lanes, expected, "{selected:?} {address}");
    }
}

#[test]
fn a_thread_can_end_before_its_first_instruction() {
    let first = "process 1 w0 c1 1 GuestExit -0";
    let second = "process 1 end:1 Completed -0";
    for (selected, has_ranges, expected) in [
        (vec![], false, vec![second, first]),
        (vec![1], false, vec![first]),
        // It is unknown whether the ranges have the first instruction.
        (vec![], true, vec![first]),
    ] {
        let test = Test::new("thread-ends", |settings| {
            settings.filter.contexts = selected.clone();
            if has_ranges {
                settings.plan.ranges = vec![Range {
                    start: Place::Address(0),
                    end: Place::Address(9),
                }];
            }
        });
        let end = || {
            std::thread::spawn(|| {
                enter(1, 2);
                end_process(1);
                leave();
            })
            .join()
            .unwrap();
        };
        // There is no window yet.
        end();
        enter(1, 1);
        run([1]);
        end();
        let (_, mut lanes) = test.end();
        lanes.sort_unstable();
        assert_eq!(lanes, expected, "{selected:?} {has_ranges}");
    }
}

#[cfg(unix)]
#[test]
fn processes_share_the_limit_for_the_file() {
    if !is_alone("processes_share_the_limit_for_the_file") {
        return;
    }
    let limit = 100_000;
    let test = Test::new("forks", |settings| {
        settings.chunk_instructions = 200;
        settings.max_size = Some(limit);
    });
    enter(1, 1);
    run(noise(1, 1000));
    let children = [2, 3].map(|process| {
        fork(|| {
            enter(process, 1);
            run(noise(process.into(), 9000));
            detach();
        })
    });
    children.map(join);
    run(noise(4, 9000));
    let totals = detach().unwrap().unwrap();
    assert_eq!(totals.reason, EndReason::SizeLimit);
    let bytes = test.read();
    assert!(bytes.len() as u64 <= limit, "{} bytes", bytes.len());
    let recording = Recording::open(&bytes).unwrap();
    recording.verify(|_| true).unwrap();
    assert!(recording.is_complete());
    let ends = recording
        .lanes
        .iter()
        .map(|lane| lane.end.as_ref().unwrap());
    let recorded: u64 = ends.map(|end| end.instructions).sum();
    assert_eq!(recorded, totals.instructions);
}

#[cfg(unix)]
#[test]
fn a_child_can_outlive_its_parent() {
    if !is_alone("a_child_can_outlive_its_parent") {
        return;
    }
    let test = Test::new("orphan", |settings| settings.plan.limit = Some(4));
    enter(1, 1);
    run([1]);
    let mut pipe = [0; 2];
    // SAFETY: the array holds two descriptors.
    assert_eq!(unsafe { libc::pipe(pipe.as_mut_ptr()) }, 0);
    let child = fork(|| {
        let mut byte = 0u8;
        // SAFETY: `byte` is writable, and the parent writes one byte.
        unsafe { libc::read(pipe[0], (&raw mut byte).cast(), 1) };
        run([2, 3, 4, 5, 6]);
        detach();
    });
    run([7]);
    let totals = detach().unwrap().unwrap();
    assert_eq!((totals.processes, totals.instructions), (1, 2));
    let bytes = test.read();
    assert!(!Recording::open(&bytes).unwrap().directory.finished);
    // SAFETY: the byte is readable.
    unsafe { libc::write(pipe[1], [0u8].as_ptr().cast(), 1) };
    join(child);
    let bytes = test.read();
    let recording = Recording::open(&bytes).unwrap();
    assert!(recording.directory.finished && recording.is_complete());
    // The limit holds for both processes.
    let expected = [
        "process 1 w0 c1 1 7 GuestExit -0",
        "process 1 w0 c1 2 3 InstructionLimit -0",
    ];
    assert_eq!(describe(&bytes), expected);
}

#[cfg(unix)]
#[test]
fn a_killed_process_leaves_an_interrupted_lane() {
    if !is_alone("a_killed_process_leaves_an_interrupted_lane") {
        return;
    }
    let test = Test::new("killed", |settings| settings.chunk_instructions = 2);
    enter(1, 1);
    run([1]);
    let child = fork(|| {
        run([2, 3, 4]);
        // SAFETY: this ends the process at once.
        unsafe { libc::raise(libc::SIGKILL) };
    });
    let status = wait(child);
    assert!(libc::WIFSIGNALED(status));
    run([5]);
    detach().unwrap().unwrap();
    let bytes = test.read();
    let recording = Recording::open(&bytes).unwrap();
    assert!(!recording.is_complete());
    let lanes = describe(&bytes);
    assert_eq!(lanes[0], "process 1 w0 c1 1 5 GuestExit -0");
    // Its encoder may not have written the first chunk yet.
    assert!(lanes[1] == "process 1" || lanes[1] == "process 1 w0 c1 2 3");
}
