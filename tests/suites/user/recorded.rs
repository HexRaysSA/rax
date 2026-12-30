//! Compares an execution recording (`rax-user --record`) with the text trace
//! of the same run (`rax-user --trace`).
//!
//! The trace is a reference for the recording: it prints each instruction right
//! before a CPU executes it, and shares no code with the recorder except for
//! the function that fetches the bytes of an instruction.
#![allow(dead_code, reason = "each suite that includes this uses a part of it")]

use std::collections::{BTreeMap, BTreeSet};
use std::path::PathBuf;
use std::sync::atomic::{AtomicU32, Ordering};

use rax_record::arch::Isa;
use rax_record::chunk::{Event, Outcome};
use rax_record::file::{Lane, Recording};
use rax_record::session::{Place, Plan, Range};
use rax_record::system::{Access, Call, End, Exception, Mapping, Module, Return, SystemEvent};

/// Address and bytes of an instruction.
pub type Instruction = (u64, Vec<u8>);

/// What a lane says about an instruction.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Recorded {
    pub context: u64,
    pub window: u64,
    pub instruction: Instruction,
    /// See `rax_record::flow`.
    pub mode: u8,
    /// `None` for an instruction that has retired.
    pub outcome: Option<Outcome>,
}

/// Files in which one run describes itself in both ways. They exist until this
/// value is dropped.
pub struct Files {
    text: PathBuf,
    pub recording: PathBuf,
}

impl Files {
    pub fn new() -> Self {
        static NEXT: AtomicU32 = AtomicU32::new(0);
        let number = NEXT.fetch_add(1, Ordering::Relaxed);
        let name = format!("rax-user-recorded-{}-{number}", std::process::id());
        let path = std::env::temp_dir().join(name);
        Self {
            text: path.with_extension("txt"),
            recording: path.with_extension("rxt"),
        }
    }

    /// Options that write both files.
    pub fn options(&self) -> [&str; 4] {
        let text = self.text.to_str().unwrap();
        let recording = self.recording.to_str().unwrap();
        ["--trace", text, "--record", recording]
    }

    /// The recording.
    pub fn bytes(&self) -> Vec<u8> {
        std::fs::read(&self.recording).unwrap()
    }

    /// The instructions of the text trace with the thread that a line names.
    fn lines(&self) -> Vec<(Option<u64>, Instruction)> {
        let text = std::fs::read_to_string(&self.text).unwrap();
        let parse = |line: &str| {
            let (thread, line) = match line.strip_prefix("[tid=") {
                Some(rest) => {
                    let (thread, line) = rest.split_once("] ")?;
                    (Some(thread.parse().ok()?), line)
                }
                None => (None, line),
            };
            let mut fields = line.strip_prefix("INS 0x")?.split_whitespace();
            let address = u64::from_str_radix(fields.next()?, 16).ok()?;
            let _isa = fields.next()?;
            let bytes = fields.map(|byte| u8::from_str_radix(byte, 16));
            Some((thread, (address, bytes.collect::<Result<_, _>>().ok()?)))
        };
        let parse = |line| parse(line).unwrap_or_else(|| panic!("line of a trace: {line}"));
        text.lines().map(parse).collect()
    }

    /// The instructions of the text trace.
    pub fn trace(&self) -> Vec<Instruction> {
        let lines = self.lines().into_iter();
        lines.map(|(_, instruction)| instruction).collect()
    }

    /// Fails unless the recording is complete and has the instructions of the
    /// text trace. Returns the number of processes and threads that ran.
    pub fn compare(&self, label: &str) -> usize {
        let bytes = self.bytes();
        let recording = open(&bytes);
        assert!(recording.is_complete(), "{label}: incomplete");
        assert!(recording.directory.finished, "{label}: no directory");
        let lanes = recording.lanes.iter().map(|lane| read(&recording, lane));
        let lanes: Vec<_> = lanes.collect();
        let lines = self.lines();
        assert!(!lines.is_empty(), "{label}: nothing ran");
        // Lines of different processes and threads are mixed, but each of them
        // stands for an instruction.
        let recorded = lanes.iter().flatten().map(|recorded| &recorded.instruction);
        let expected = counts(lines.iter().map(|(_, instruction)| instruction));
        assert!(counts(recorded) == expected, "{label}: other instructions");
        if let [lane] = &*lanes {
            let recorded = lane.iter().map(|recorded| &recorded.instruction);
            let expected = lines.iter().map(|(_, instruction)| instruction);
            assert!(recorded.eq(expected), "{label}: another order");
        }
        // A line that names a thread belongs to a parallel run.
        let threads = lines.iter().filter_map(|(thread, _)| *thread);
        for thread in counts(threads).into_keys() {
            let of_thread = |recorded: &&Recorded| recorded.context == thread;
            let recorded = lanes.iter().flatten().filter(of_thread);
            let recorded: Vec<_> = recorded.map(|recorded| &recorded.instruction).collect();
            let expected = lines.iter().filter(|line| line.0 == Some(thread));
            let expected: Vec<_> = expected.map(|(_, instruction)| instruction).collect();
            // The first thread runs without a name before there are others.
            assert!(
                recorded.ends_with(&expected),
                "{label}: thread {thread} has another order"
            );
        }
        let contexts = lanes.iter().enumerate().flat_map(|(number, lane)| {
            let contexts = lane.iter().map(move |recorded| (number, recorded.context));
            contexts.collect::<Vec<_>>()
        });
        counts(contexts).len()
    }

    /// The paths of the modules in which instructions ran, and the names of
    /// other memory in which some did. Fails if the recording does not tell the
    /// process or the mapping of an instruction.
    pub fn places(&self, label: &str) -> BTreeSet<String> {
        let bytes = self.bytes();
        let recording = open(&bytes);
        let mut places = BTreeSet::new();
        for lane in &recording.lanes {
            let events = system(&recording, lane);
            let mut events = events.iter().peekable();
            let mut state = State::default();
            for (position, recorded) in read(&recording, lane).iter().enumerate() {
                let is_due = |(at, _): &&(u64, SystemEvent)| *at <= position as u64;
                while let Some((_, event)) = events.next_if(is_due) {
                    state.apply(event);
                }
                assert_eq!(state.process, lane_process(lane), "{label}");
                let address = recorded.instruction.0;
                let mapping = state.mapping_at(address);
                let mapping = mapping.unwrap_or_else(|| panic!("{label}: {address:#x}"));
                // A call of a Windows function that RAX provides does not get
                // further than to its address.
                assert!(
                    mapping.access.contains(Access::EXECUTE)
                        || recorded.outcome == Some(Outcome::Faulted),
                    "{label}: instruction {position} at {address:#x} in {mapping:x?}"
                );
                let module = state.module_at(address);
                places.insert(module.map_or(&mapping.name, |module| &module.path).clone());
            }
        }
        places
    }
}

/// What a program has asked of the system, and what the system has done to it.
#[derive(Debug, Default)]
pub struct History {
    /// Calls and their results. Some calls do not return, and one that a signal
    /// interrupts can be made again.
    pub calls: Vec<(Call, Option<Return>)>,
    pub exceptions: Vec<Exception>,
    pub resumed: usize,
    /// Threads that have ended before their process.
    pub threads: BTreeMap<u64, End>,
    pub processes: BTreeMap<u64, End>,
}

impl History {
    /// The names of all calls.
    pub fn names(&self) -> BTreeSet<&str> {
        self.calls.iter().map(|(call, _)| &*call.name).collect()
    }
}

/// Whether an instruction calls the system.
fn is_call(isa: Isa, recorded: &Recorded) -> bool {
    match (isa, recorded.mode, &*recorded.instruction.1) {
        (Isa::X86_64, _, [0x0f, 0x05 | 0x34] | [0xcd, 0x80]) => true,
        (Isa::Riscv64, _, [0x73, 0, 0, 0]) => true,
        (Isa::Aarch64, _, [first, _, third, 0xd4]) => first & 0x1f == 1 && third & 0xe0 == 0,
        // SVC of A32 and T32.
        (Isa::Aarch32, 0, [_, _, _, last]) => last & 0x0f == 0x0f && *last < 0xf0,
        (Isa::Aarch32, 1, [_, 0xdf]) => true,
        _ => false,
    }
}

impl Files {
    /// Fails if the events of the recording do not fit to its instructions or to
    /// each other.
    pub fn history(&self, label: &str) -> History {
        let bytes = self.bytes();
        let recording = open(&bytes);
        let isa = recording.config.architecture.isa;
        let mut history = History::default();
        let (mut contexts, mut started) = (BTreeSet::new(), BTreeSet::new());
        for lane in &recording.lanes {
            let instructions = read(&recording, lane);
            let events = own_events(&recording, lane);
            let mut events = events.iter().peekable();
            // By context: the last instruction, whether it still has to be
            // followed by its call, and the calls that have not returned.
            let mut last: BTreeMap<u64, (&Recorded, bool)> = BTreeMap::new();
            let mut open: BTreeMap<u64, Vec<usize>> = BTreeMap::new();
            let mut can_return = lane.start.origin.is_some();
            for position in 0..=instructions.len() {
                let at = format!("{label}: lane {}, instruction {position}", lane.id);
                while let Some((_, event)) = events.next_if(|event| event.0 <= position as u64) {
                    match event {
                        SystemEvent::Called(call) => {
                            let (last, calls) = last.get_mut(&call.context).expect(&at);
                            // Windows functions that RAX provides have no code.
                            let is_function = last.outcome == Some(Outcome::Faulted);
                            assert!(*calls || is_function, "{at}: {call:?} after {last:?}");
                            *calls = false;
                            let calls = open.entry(call.context).or_default();
                            calls.push(history.calls.len());
                            history.calls.push((call.clone(), None));
                        }
                        SystemEvent::Returned(result) => {
                            let calls = open.entry(result.context).or_default();
                            if let Some(number) = calls.pop() {
                                let (call, answer) = &mut history.calls[number];
                                let is_same =
                                    result.number.is_none_or(|_| result.number == call.number);
                                assert!(is_same, "{at}: {result:?} of {call:?}");
                                *answer = Some(*result);
                            } else {
                                // A new process returns from the call of another.
                                assert!(can_return, "{at}: {result:?} without a call");
                                can_return = false;
                            }
                        }
                        SystemEvent::Exception(exception) => {
                            if let Some((_, calls)) = last.get_mut(&exception.context) {
                                *calls = false;
                            }
                            history.exceptions.push(exception.clone());
                        }
                        SystemEvent::Resumed { .. } => history.resumed += 1,
                        SystemEvent::ThreadStarted { context } => {
                            assert!(started.insert(*context), "{at}: {context} starts again");
                        }
                        SystemEvent::ThreadEnded { context, end } => {
                            let earlier = history.threads.insert(*context, *end);
                            assert_eq!(earlier, None, "{at}: {context} ends again");
                            last.remove(context);
                        }
                        SystemEvent::ProcessEnded { process, end } => {
                            let earlier = history.processes.insert(*process, *end);
                            assert_eq!(earlier, None, "{at}: {process} ends again");
                            assert_eq!(position, instructions.len(), "{at}: not at the end");
                            assert_eq!(lane_process(lane), Some(*process), "{at}");
                        }
                        _ => {}
                    }
                }
                let Some(instruction) = instructions.get(position) else {
                    break;
                };
                let calls = is_call(isa, instruction)
                    && instruction.outcome.is_none_or(Outcome::has_retired);
                let context = instruction.context;
                let before = last.insert(context, (instruction, calls));
                let is_missing = before.is_some_and(|(_, calls)| calls);
                assert!(!is_missing, "{at}: {before:?} has not called");
                contexts.insert(context);
            }
            assert_eq!(events.next(), None, "{label}: events after the end");
        }
        // Each process has a first thread that nothing starts.
        let processes: BTreeSet<_> = recording.lanes.iter().map(lane_process).collect();
        let others = contexts.difference(&started).count();
        assert!(
            others <= processes.len(),
            "{label}: {contexts:?} {started:?}"
        );
        history
    }
}

/// The process that the name of a lane contains.
pub fn lane_process(lane: &Lane) -> Option<u64> {
    let digits = lane.start.name.strip_prefix("process ")?;
    digits.split(',').next()?.parse().ok()
}

impl Drop for Files {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.text);
        let _ = std::fs::remove_file(&self.recording);
    }
}

/// Plans that leave out most of a run whose instructions are `whole`, each with
/// the instructions that it selects.
pub fn selections(whole: &[Recorded]) -> Vec<(Plan, Vec<Recorded>)> {
    let address = |recorded: &Recorded| recorded.instruction.0;
    let mut first = BTreeMap::new();
    for (position, recorded) in whole.iter().enumerate() {
        first.entry(address(recorded)).or_insert(position);
    }
    // An instruction in the middle, probably of a loop, and the last one that
    // has not run before.
    let middle = whole.len() / 2;
    let often = address(&whole[middle]);
    let last = *first.values().max().unwrap();
    let rare = address(&whole[last]);
    let retires = |recorded: &&Recorded| recorded.outcome.is_none_or(Outcome::has_retired);
    let start_after = whole[..middle].iter().filter(retires).count() as u64;
    let only = |address| Range {
        start: Place::Address(address),
        end: Place::Address(address + 1),
    };
    let at = |addresses: &[u64], from: usize| -> Vec<Recorded> {
        let is_selected = |recorded: &&Recorded| addresses.contains(&address(recorded));
        whole[from..].iter().filter(is_selected).cloned().collect()
    };
    let after = Plan {
        start_after,
        limit: Some(2),
        ..Plan::default()
    };
    let start = Plan {
        start: Some(Place::Address(rare)),
        ..Plan::default()
    };
    let until = Plan {
        start: Some(Place::Address(often)),
        end: Some(Place::Address(rare)),
        ..Plan::default()
    };
    let one = Plan {
        ranges: vec![only(often)],
        ..Plan::default()
    };
    let both = Plan {
        start_after,
        ranges: vec![only(often), only(rare)],
        ..Plan::default()
    };
    vec![
        (after, whole[middle..middle + 2].to_vec()),
        (start, whole[last..].to_vec()),
        (until, whole[first[&often]..last].to_vec()),
        (one, at(&[often], 0)),
        (both, at(&[often, rare], middle)),
    ]
}

/// Opens a recording and checks each of its pages.
pub fn open(bytes: &[u8]) -> Recording<'_> {
    let recording = Recording::open(bytes).unwrap();
    recording.verify(|_| true).unwrap();
    recording
}

/// Reads a lane from its chunks.
pub fn read(recording: &Recording<'_>, lane: &Lane) -> Vec<Recorded> {
    let forms = recording.forms(lane).unwrap();
    let mut instructions = Vec::new();
    for number in 0..lane.chunks() {
        let chunk = recording.chunk(lane, number).unwrap();
        let mut events = chunk.events.iter().peekable();
        let (mut context, mut window) = (chunk.context(), chunk.window);
        for (position, form) in chunk.path().unwrap().into_iter().enumerate() {
            let mut outcome = None;
            while let Some((_, event)) = events.next_if(|event| event.0 as usize == position) {
                match event {
                    Event::Switch { context: next } => context = *next,
                    Event::Window { number } => window = *number,
                    Event::Outcome(other) => outcome = Some(*other),
                    _ => {}
                }
            }
            let site = &forms[chunk.forms[form as usize] as usize].site;
            instructions.push(Recorded {
                context,
                window,
                instruction: (site.address, site.bytes.clone()),
                mode: site.mode,
                outcome,
            });
        }
    }
    instructions
}

/// What a lane says about the system, and the instruction before which it says
/// so. It begins with what the lane has from its origin.
pub fn system(recording: &Recording<'_>, lane: &Lane) -> Vec<(u64, SystemEvent)> {
    let mut events = Vec::new();
    if let Some(origin) = &lane.start.origin {
        let has_number = |lane: &&Lane| lane.id == origin.lane;
        let parent = recording.lanes.iter().find(has_number).unwrap();
        let inherited = system(recording, parent).into_iter();
        let is_earlier = |(at, _): &(u64, _)| *at < origin.instruction;
        events.extend(inherited.filter(is_earlier).map(|(_, event)| (0, event)));
    }
    events.extend(own_events(recording, lane));
    events
}

/// The part of [`system`] that the lane itself has.
fn own_events(recording: &Recording<'_>, lane: &Lane) -> Vec<(u64, SystemEvent)> {
    let mut events = Vec::new();
    for number in 0..lane.chunks() {
        let chunk = recording.chunk(lane, number).unwrap();
        for (position, event) in &chunk.events {
            if let Event::Other { code, payload } = event {
                let event = SystemEvent::decode(*code, payload).unwrap();
                events.push((chunk.base() + u64::from(*position), event.unwrap()));
            }
        }
    }
    events
}

/// What the events of a lane add up to.
#[derive(Debug, Default)]
pub struct State {
    pub process: Option<u64>,
    space: u64,
    /// Modules of each address space.
    modules: BTreeMap<u64, Vec<Module>>,
    /// Mappings of each address space.
    mappings: BTreeMap<u64, Vec<Mapping>>,
}

/// Removes `length` bytes from `address` on from `mappings`, and returns what
/// was there.
fn cut(mappings: &mut Vec<Mapping>, address: u64, length: u64) -> Vec<Mapping> {
    let mut removed = Vec::new();
    for mapping in std::mem::take(mappings) {
        let end = mapping.address + mapping.length;
        let part = |from: u64, to: u64| {
            let offset = mapping
                .offset
                .map(|offset| offset + (from - mapping.address));
            let (address, length) = (from, to - from);
            let mapping = mapping.clone();
            (from < to).then_some(Mapping {
                address,
                length,
                offset,
                ..mapping
            })
        };
        let first = address.clamp(mapping.address, end);
        let last = (address + length).clamp(mapping.address, end);
        mappings.extend(part(mapping.address, first));
        removed.extend(part(first, last));
        mappings.extend(part(last, end));
    }
    removed
}

impl State {
    pub fn apply(&mut self, event: &SystemEvent) {
        let modules = self.modules.entry(self.space).or_default();
        let mappings = self.mappings.entry(self.space).or_default();
        match event {
            SystemEvent::Process { process, space } => {
                (self.process, self.space) = (Some(*process), *space);
            }
            SystemEvent::Mapped(mapping) => {
                cut(mappings, mapping.address, mapping.length);
                mappings.push(mapping.clone());
            }
            SystemEvent::Unmapped { address, length } => {
                assert!(!cut(mappings, *address, *length).is_empty());
            }
            SystemEvent::Protected {
                address,
                length,
                access,
            } => {
                let mut changed = cut(mappings, *address, *length);
                let size: u64 = changed.iter().map(|mapping| mapping.length).sum();
                assert_eq!(size, *length, "protected memory is mapped");
                changed
                    .iter_mut()
                    .for_each(|mapping| mapping.access = *access);
                mappings.append(&mut changed);
            }
            SystemEvent::Loaded(module) => {
                assert!(modules.iter().all(|other| other.number != module.number));
                modules.push(module.clone());
            }
            SystemEvent::Unloaded { module } => {
                let count = modules.len();
                modules.retain(|other| other.number != *module);
                assert_eq!(modules.len() + 1, count, "module {module} is not loaded");
            }
            // The others happen and are over.
            _ => {}
        }
    }

    pub fn after<'a>(events: impl IntoIterator<Item = &'a SystemEvent>) -> Self {
        let mut state = Self::default();
        events.into_iter().for_each(|event| state.apply(event));
        state
    }

    /// The modules of the current address space.
    pub fn modules(&self) -> &[Module] {
        self.modules.get(&self.space).map_or(&[], Vec::as_slice)
    }

    /// The module to which `address` belongs.
    pub fn module_at(&self, address: u64) -> Option<&Module> {
        let holds = |module: &&Module| (module.base..module.base + module.size).contains(&address);
        self.modules().iter().find(holds)
    }

    /// The memory to which `address` belongs.
    pub fn mapping_at(&self, address: u64) -> Option<&Mapping> {
        let holds = |mapping: &&Mapping| {
            (mapping.address..mapping.address + mapping.length).contains(&address)
        };
        self.mappings.get(&self.space)?.iter().find(holds)
    }
}

/// The items of `from` that `other` does not have as often.
pub fn missing<T: Ord>(from: &BTreeMap<T, usize>, other: &BTreeMap<T, usize>) -> Vec<(T, usize)>
where
    T: Clone,
{
    let differs = |(item, count): &(&T, &usize)| other.get(item) != Some(count);
    let items = from.iter().filter(differs);
    items.map(|(item, count)| (item.clone(), *count)).collect()
}

pub fn counts<T: Ord>(items: impl IntoIterator<Item = T>) -> BTreeMap<T, usize> {
    let mut counts = BTreeMap::new();
    for item in items {
        *counts.entry(item).or_default() += 1;
    }
    counts
}
