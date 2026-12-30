//! `rax-recording`: tell what a recording contains, and check it.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write as _;
use std::io::{self, ErrorKind, IsTerminal, Write as _};
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::time::{Duration, Instant};

use clap::{Parser, Subcommand};
use rax_record::audit::audit;
use rax_record::chunk::{Event, Outcome};
use rax_record::file::{Capabilities, Lane, Recording};
use rax_record::page::PageKind;
use rax_record::system::{Module, SystemEvent, code};
use rax_record::wire::{FormatError, Result};

#[derive(Parser, Debug)]
#[command(
    name = "rax-recording",
    version,
    about = "Inspect and check recordings of `rax --record` and `rax-user --record`",
    after_help = "Exit status:
  0  Success. The recording can still be incomplete; both commands say so.
  1  The file is damaged, or not a recording
  2  The command line is wrong
  3  The file cannot be read, or the result cannot be written"
)]
struct Cli {
    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand, Debug)]
enum Command {
    /// Show what a recording contains, why it ended and what takes its space
    Info {
        #[arg(value_name = "FILE")]
        file: PathBuf,
    },
    /// List the loaded images that recorded instructions found, with their
    /// addresses, identity and lifetime
    Modules {
        #[arg(value_name = "FILE")]
        file: PathBuf,
    },
    /// Check every digest, restore every instruction, and compare what loads
    /// have found with everything that has changed the memory
    Verify {
        #[arg(value_name = "FILE")]
        file: PathBuf,
    },
}

const DAMAGED: u8 = 1;
const NOT_ACCESSIBLE: u8 = 3;

fn main() -> ExitCode {
    let (file, run): (_, fn(&[u8]) -> Result<String>) = match Cli::parse().command {
        Command::Info { file } => (file, info),
        Command::Modules { file } => (file, modules),
        Command::Verify { file } => (file, verify),
    };
    let fail = |path: &Path, error: &dyn std::fmt::Display, code| {
        let _ = writeln!(io::stderr(), "rax-recording: {}: {error}", path.display());
        ExitCode::from(code)
    };
    let bytes = match std::fs::read(&file) {
        Ok(bytes) => bytes,
        Err(error) => return fail(&file, &error, NOT_ACCESSIBLE),
    };
    let report = match run(&bytes) {
        Ok(report) => report,
        Err(error) => return fail(&file, &error, DAMAGED),
    };
    match io::stdout().write_all(report.as_bytes()) {
        // A reader such as `head` has seen enough.
        Err(error) if error.kind() != ErrorKind::BrokenPipe => {
            fail(Path::new("standard output"), &error, NOT_ACCESSIBLE)
        }
        _ => ExitCode::SUCCESS,
    }
}

fn yes_or_no(value: bool) -> &'static str {
    if value { "yes" } else { "no" }
}

/// Instructions of a lane. One without an end has those of its chunks.
fn instructions(recording: &Recording<'_>, lane: &Lane) -> Result<u64> {
    if let Some(end) = &lane.end {
        return Ok(end.instructions);
    }
    let Some(last) = lane.chunks().checked_sub(1) else {
        return Ok(0);
    };
    let chunk = recording.chunk(lane, last)?;
    Ok(chunk.base() + u64::from(chunk.instructions))
}

fn total(recording: &Recording<'_>) -> Result<u64> {
    let lanes = recording.lanes.iter();
    lanes.map(|lane| instructions(recording, lane)).sum()
}

/// The lines that both commands begin with.
fn summary(recording: &Recording<'_>, bytes: &[u8]) -> Result<String> {
    let mut text = String::new();
    let complete = yes_or_no(recording.is_complete());
    let _ = writeln!(text, "complete: {complete}");
    if !recording.directory.finished {
        let rest = bytes.len() as u64 - recording.directory.end;
        let _ = writeln!(
            text,
            "interrupted: yes, {rest} bytes at the end are not used"
        );
    }
    let _ = writeln!(text, "instructions: {}", total(recording)?);
    Ok(text)
}

fn info(bytes: &[u8]) -> Result<String> {
    let recording = Recording::open(bytes)?;
    let config = &recording.config;
    let mut text = summary(&recording, bytes)?;
    let omitted = recording
        .lanes
        .iter()
        .map(|lane| lane.end.as_ref()?.omitted);
    let omitted = match omitted.sum::<Option<u64>>() {
        Some(count) => count.to_string(),
        None => "unknown".into(),
    };
    let _ = writeln!(text, "omitted: {omitted}");
    let (windows, events) = events(&recording)?;
    let _ = writeln!(text, "windows: {windows}\nevents: {events}");
    let _ = writeln!(text, "architecture: {}", config.architecture.isa.name());
    let _ = writeln!(text, "profile: {}", config.profile.name());
    let known = Capabilities::NAMES.iter();
    let present = known.filter(|(capability, _)| config.capabilities.contains(*capability));
    let names: Vec<_> = present.map(|(_, name)| *name).collect();
    let _ = writeln!(text, "contains: {}", names.join(", "));
    let identity = hexadecimal(&recording.directory.identity);
    let _ = writeln!(text, "identity: {identity}\nsize: {} bytes", bytes.len());
    let count = total(&recording)?;
    if count != 0 {
        let bits = bytes.len() as f64 * 8.0 / count as f64;
        let _ = writeln!(text, "bits per instruction: {bits:.3}");
    }
    for (kind, name) in [
        (PageKind::Chunk, "execution"),
        (PageKind::Code, "code"),
        (PageKind::Index, "index"),
        (PageKind::Contents, "checkpoints"),
    ] {
        let pages = recording.directory.pages.iter();
        let lengths = pages.filter(|page| page.kind == kind as u8);
        let (count, size) = lengths.fold((0, 0), |(count, size), page| {
            (count + 1, size + page.length)
        });
        if count != 0 || kind != PageKind::Contents {
            let _ = writeln!(text, "{name}: {size} bytes, pages: {count}");
        }
    }
    for (name, value) in &config.properties {
        let _ = writeln!(text, "{}: {}", name.escape_debug(), value.escape_debug());
    }
    for lane in &recording.lanes {
        let name = lane.start.name.escape_debug();
        let count = instructions(&recording, lane)?;
        let _ = write!(text, "lane {} ({name}): {count} instructions", lane.id);
        if let Some(origin) = &lane.start.origin {
            let (parent, at) = (origin.lane, origin.instruction);
            let _ = write!(text, ", continues lane {parent} at its instruction {at}");
        }
        let Some(end) = &lane.end else {
            text.push_str("; interrupted\n");
            continue;
        };
        if let Some(omitted) = end.omitted {
            let _ = write!(text, ", {omitted} omitted");
        }
        let _ = write!(text, "; {}", end.reason);
        if !end.detail.is_empty() {
            let _ = write!(text, ": {}", end.detail.escape_debug());
        }
        text.push('\n');
    }
    Ok(text)
}

/// The number of windows with instructions, and the numbers of all events
/// between and around instructions.
fn events(recording: &Recording<'_>) -> Result<(usize, String)> {
    let mut windows = BTreeSet::new();
    let mut counts = BTreeMap::new();
    for lane in &recording.lanes {
        for number in 0..lane.chunks() {
            let chunk = recording.chunk(lane, number)?;
            if chunk.instructions != 0 {
                windows.insert(chunk.window);
            }
            for (position, event) in &chunk.events {
                if let Event::Window { number } = event {
                    if *position < chunk.instructions {
                        windows.insert(*number);
                    }
                    continue;
                }
                *counts.entry(kind(event)).or_insert(0u64) += 1;
            }
        }
    }
    let counts = counts.iter();
    let texts: Vec<_> = counts
        .map(|((_, name), count)| format!("{name} {count}"))
        .collect();
    let text = match texts.is_empty() {
        true => "none".into(),
        false => texts.join(", "),
    };
    Ok((windows.len(), text))
}

/// A number that determines the order, and a name.
fn kind(event: &Event) -> (u16, &'static str) {
    let code = event.code();
    let name = match event {
        Event::Switch { .. } => "context switches",
        Event::Registers(_) => "register changes",
        Event::Memory { .. } | Event::MemoryUnknown { .. } => return (3, "memory changes"),
        Event::Transfer { .. } | Event::KnownTransfer { .. } | Event::UnknownTransfer { .. } => {
            return (5, "separate accesses");
        }
        Event::Window { .. } => "windows",
        Event::Outcome(outcome) => match outcome {
            Outcome::Faulted => return (12, "faulted"),
            Outcome::Partial => return (13, "partly carried out"),
            Outcome::Emulated => return (14, "carried out by the system"),
            Outcome::Rewound => return (15, "undone"),
        },
        Event::Gap { .. } => "gaps",
        Event::Other { code, .. } => match *code {
            code::PROCESS => "process switches",
            code::SPACE => "translation changes",
            code::PRIVILEGE => "privilege changes",
            code::LOADED => "modules loaded",
            code::UNLOADED => "modules unloaded",
            code::MAPPED => "memory mapped",
            code::UNMAPPED => "memory unmapped",
            code::PROTECTED => "memory protected",
            code::CALLED => "calls",
            code::RETURNED => "call returns",
            code::EXCEPTION => "exceptions",
            code::RESUMED => "exception returns",
            code::THREAD => "thread starts and ends",
            code::ENDED => "process ends",
            code::CPU => "CPU changes",
            code::TRANSLATED => "pages found",
            code::STORED => "stores of the machine",
            code::CONTENTS => "parts of checkpoints",
            code::REGISTERS => "sets of system registers",
            _ => return (u16::MAX, "of an unknown kind"),
        },
    };
    (code, name)
}

fn hexadecimal(bytes: &[u8]) -> String {
    bytes.iter().fold(String::new(), |mut text, byte| {
        let _ = write!(text, "{byte:02x}");
        text
    })
}

/// A module, and the instructions of its lane during which it was loaded.
struct Loaded {
    module: Module,
    /// The process and its address space.
    place: Option<(u64, u64)>,
    first: u64,
    end: Option<u64>,
}

fn modules(bytes: &[u8]) -> Result<String> {
    let recording = Recording::open(bytes)?;
    let mut text = String::new();
    let mut count = 0;
    for lane in &recording.lanes {
        let _ = write!(text, "lane {}", lane.id);
        if let Some(origin) = &lane.start.origin {
            let (parent, at) = (origin.lane, origin.instruction);
            let _ = write!(text, ", which also has those of lane {parent} at {at}");
        }
        text.push('\n');
        for loaded in lane_modules(&recording, lane)? {
            count += 1;
            let module = &loaded.module;
            let last = module.base.wrapping_add(module.size).wrapping_sub(1);
            let path = module.path.escape_debug();
            let _ = write!(text, "  {:#x}-{last:#x} {path}\n    ", module.base);
            if let Some((process, _)) = loaded.place {
                let _ = write!(text, "process {process}, ");
            }
            let _ = write!(text, "from instruction {}", loaded.first);
            if let Some(end) = loaded.end {
                let _ = write!(text, " to {end}");
            }
            let _ = write!(text, ", linked for {:#x}", module.preferred);
            if module.is_program {
                text.push_str(", the program");
            }
            if !module.identity.is_empty() {
                let _ = write!(text, ", identity {}", hexadecimal(&module.identity));
            }
            if let Some(digest) = &module.digest {
                let _ = write!(text, ", SHA-256 {}", hexadecimal(digest));
            }
            text.push('\n');
        }
    }
    let capabilities = recording.config.capabilities;
    if !capabilities.contains(Capabilities::MODULES) {
        if count == 0 {
            return Ok("The recording does not tell which modules were loaded.\n".into());
        }
        // The machine has named its image, but knows no other.
        text.push_str("The recording does not tell which other modules were loaded.\n");
    }
    Ok(text)
}

/// Modules that a lane has reported itself.
fn lane_modules(recording: &Recording<'_>, lane: &Lane) -> Result<Vec<Loaded>> {
    let mut modules: Vec<Loaded> = Vec::new();
    let mut place = None;
    for number in 0..lane.chunks() {
        let chunk = recording.chunk(lane, number)?;
        for (position, event) in &chunk.events {
            let Event::Other { code, payload } = event else {
                continue;
            };
            let at = chunk.base() + u64::from(*position);
            match SystemEvent::decode(*code, payload)? {
                Some(SystemEvent::Process { process, space }) => {
                    place = Some((process, space));
                    // A process that runs another program has lost the modules
                    // of the previous one.
                    let is_gone = |loaded: &&mut Loaded| {
                        let place = loaded.place;
                        place.is_some_and(|place| place.0 == process && place.1 != space)
                    };
                    for loaded in modules.iter_mut().filter(is_gone) {
                        loaded.end.get_or_insert(at);
                    }
                }
                Some(SystemEvent::Loaded(module)) => modules.push(Loaded {
                    module,
                    place,
                    first: at,
                    end: None,
                }),
                Some(SystemEvent::Unloaded { module }) => {
                    let has_number = |loaded: &&mut Loaded| loaded.module.number == module;
                    if let Some(loaded) = modules.iter_mut().find(has_number) {
                        loaded.end = Some(at);
                    }
                }
                _ => {}
            }
        }
    }
    Ok(modules)
}

fn verify(bytes: &[u8]) -> Result<String> {
    let recording = Recording::open(bytes)?;
    let total = total(&recording)?;
    let is_visible = io::stderr().is_terminal();
    let mut last = Instant::now();
    let mut has_progress = false;
    let result = recording.verify(|done| {
        if is_visible && last.elapsed() >= Duration::from_secs(1) {
            last = Instant::now();
            has_progress = true;
            let _ = write!(io::stderr(), "\r{done} of {total} instructions");
        }
        true
    });
    if has_progress {
        let _ = writeln!(io::stderr());
    }
    result?;
    let mut text = format!("valid: yes\n{}", summary(&recording, bytes)?);
    if let Some(audit) = audit(&recording)? {
        if let Some(first) = audit.first {
            return Err(FormatError::Io(format!(
                "{} times a load or a checkpoint has found something else than what the recording \
                 has for the memory; the first time is at {:#x} for instruction {} of lane {}, \
                 {:#04x} instead of {:#04x}",
                audit.contradictions,
                first.address,
                first.instruction,
                first.lane,
                first.found,
                first.expected
            )));
        }
        let (loaded, known) = (audit.loaded, audit.known);
        let _ = write!(
            text,
            "memory: consistent, {known} of {loaded} loaded bytes were known before"
        );
        if audit.compared != 0 {
            let _ = write!(text, ", and {} bytes of checkpoints", audit.compared);
        }
        text.push('\n');
    }
    Ok(text)
}
