//! Compares an execution recording (`rax-user --record`) with the text trace
//! of the same run (`rax-user --trace`).
//!
//! The trace is a reference for the recording: it prints each instruction right
//! before a CPU executes it, and shares no code with the recorder except for
//! the function that fetches the bytes of an instruction.
#![allow(dead_code, reason = "each suite that includes this uses a part of it")]

use std::collections::BTreeMap;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU32, Ordering};

use rax_record::chunk::{Event, Outcome};
use rax_record::file::{Lane, Recording};
use rax_record::session::{Place, Plan, Range};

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

pub fn counts<T: Ord>(items: impl IntoIterator<Item = T>) -> BTreeMap<T, usize> {
    let mut counts = BTreeMap::new();
    for item in items {
        *counts.entry(item).or_default() += 1;
    }
    counts
}
