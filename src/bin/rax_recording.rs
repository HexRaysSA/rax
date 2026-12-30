//! `rax-recording`: tell what a recording contains, and check it.

use std::fmt::Write as _;
use std::io::{self, ErrorKind, IsTerminal, Write as _};
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::time::{Duration, Instant};

use clap::{Parser, Subcommand};
use rax_record::file::{Capabilities, Lane, Recording};
use rax_record::page::PageKind;
use rax_record::wire::Result;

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
    /// Check every digest and restore every instruction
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
    let _ = writeln!(text, "architecture: {}", config.architecture.isa.name());
    let _ = writeln!(text, "profile: {}", config.profile.name());
    let known = Capabilities::NAMES.iter();
    let present = known.filter(|(capability, _)| config.capabilities.contains(*capability));
    let names: Vec<_> = present.map(|(_, name)| *name).collect();
    let _ = writeln!(text, "contains: {}", names.join(", "));
    let _ = write!(text, "identity: ");
    for byte in recording.directory.identity {
        let _ = write!(text, "{byte:02x}");
    }
    let _ = writeln!(text, "\nsize: {} bytes", bytes.len());
    let count = total(&recording)?;
    if count != 0 {
        let bits = bytes.len() as f64 * 8.0 / count as f64;
        let _ = writeln!(text, "bits per instruction: {bits:.3}");
    }
    for (kind, name) in [
        (PageKind::Chunk, "execution"),
        (PageKind::Code, "code"),
        (PageKind::Index, "index"),
    ] {
        let pages = recording.directory.pages.iter();
        let lengths = pages.filter(|page| page.kind == kind as u8);
        let (count, size) = lengths.fold((0, 0), |(count, size), page| {
            (count + 1, size + page.length)
        });
        let _ = writeln!(text, "{name}: {size} bytes, pages: {count}");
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
    Ok(format!("valid: yes\n{}", summary(&recording, bytes)?))
}
