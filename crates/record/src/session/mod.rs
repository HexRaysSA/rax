//! Recording of a running guest.
//!
//! A process has at most one recording. [`start`] begins it and [`detach`]
//! ends it. A CPU announces every instruction with [`begin`] and reports what
//! became of it with [`Step::end`]. Each host thread that runs guest code
//! writes its own lane, so threads do not wait for each other.
//!
//! A process that forks calls [`before_fork`], and then [`forked`] in the
//! child. Both continue the same recording, and the last process to detach
//! completes the file.

mod control;
mod file;
mod lane;
mod plan;
#[cfg(test)]
mod tests;

pub use plan::{Place, Plan, Range, parse_number};

use crate::arch::{Architecture, Isa};
use crate::chunk::Outcome;
use crate::file::{Capabilities, Config, EndReason, LaneWriter, Profile, preamble};
use crate::page::Compression;
use crate::wire::{FormatError, Result};
use file::{Output, Shared};
use lane::Lane;
use plan::Points;
use std::cell::Cell;
use std::fs::OpenOptions;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};

/// Longest instruction that can be recorded, in bytes.
pub const LONGEST: usize = 16;

/// Instructions of a chunk by default. At 16 bytes for a row of a plain trace
/// this corresponds to 4 MiB.
pub const CHUNK_INSTRUCTIONS: u32 = 1 << 18;

/// Whether this process records. Every CPU reads it before it chooses how to
/// run, so it is not part of the session.
static IS_ACTIVE: AtomicBool = AtomicBool::new(false);
static SESSION: Mutex<Option<Arc<Session>>> = Mutex::new(None);

thread_local! {
    /// The lane of this thread. An instruction takes it for as long as it
    /// runs.
    static LANE: Cell<Option<Box<Lane>>> = const { Cell::new(None) };
}

/// The contexts to record. An empty list selects all.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Filter {
    pub processes: Vec<u32>,
    pub contexts: Vec<u32>,
}

impl Filter {
    fn selects(&self, process: u32, context: u32) -> bool {
        let is_in = |list: &[u32], number| list.is_empty() || list.contains(&number);
        is_in(&self.processes, process) && is_in(&self.contexts, context)
    }
}

/// What a lane corresponds to in the guest. It determines the name of the
/// lane.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum LaneKind {
    #[default]
    Process,
    Thread,
    Machine,
    Cpu,
}

#[derive(Clone, Debug)]
pub struct Settings {
    pub path: PathBuf,
    pub architecture: Architecture,
    pub profile: Profile,
    pub plan: Plan,
    pub filter: Filter,
    pub compression: Compression,
    pub chunk_instructions: u32,
    pub lanes: LaneKind,
    /// Start of the module to which offsets refer, if that is not the program
    /// of each process.
    pub base: Option<u64>,
    /// See [`Config::properties`].
    pub properties: Vec<(String, String)>,
}

impl Settings {
    /// Records everything that a guest of this architecture does.
    pub fn new(path: PathBuf, architecture: Architecture) -> Self {
        Self {
            path,
            architecture,
            profile: Profile::Instructions,
            plan: Plan::default(),
            filter: Filter::default(),
            compression: Compression::default(),
            chunk_instructions: CHUNK_INSTRUCTIONS,
            lanes: LaneKind::default(),
            base: None,
            properties: Vec::new(),
        }
    }

    fn capabilities(&self) -> Result<Capabilities> {
        match self.profile {
            Profile::Coverage => Ok(Capabilities::default()),
            Profile::Instructions => Ok(Capabilities::INSTRUCTION_BYTES),
            Profile::Standard | Profile::Full => Err(FormatError::Unsupported(format!(
                "the profile `{}` needs registers and memory, which cannot be recorded yet",
                self.profile.name()
            ))),
        }
    }
}

/// The recording of this process.
struct Session {
    architecture: Architecture,
    profile: Profile,
    plan: Plan,
    filter: Filter,
    compression: Compression,
    chunk_instructions: usize,
    lanes: LaneKind,
    control: Shared,
    output: Output,
    /// See [`Settings::base`].
    base: Option<u64>,
    /// Start of the program of this process.
    program: Mutex<Option<u64>>,
    /// Number of images that the process has loaded.
    image: AtomicU64,
    error: Mutex<Option<String>>,
}

fn lock<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(PoisonError::into_inner)
}

impl Session {
    fn points(&self) -> Points {
        self.plan.points(self.base.or(*lock(&self.program)))
    }

    fn lane_name(&self, process: u32, context: u32) -> String {
        match self.lanes {
            LaneKind::Process => format!("process {process}"),
            LaneKind::Thread => format!("process {process}, thread {context}"),
            LaneKind::Machine => "machine".into(),
            LaneKind::Cpu => format!("CPU {context}"),
        }
    }

    /// Ends the recording because of an error. The guest continues.
    fn fail(&self, error: &FormatError) {
        lock(&self.error).get_or_insert_with(|| error.to_string());
        self.control.stop(EndReason::Failed);
    }

    /// Why a lane ends that has nothing else to record.
    fn reason(&self) -> EndReason {
        let reason = self.control.reason();
        reason.unwrap_or(match self.control.windows() {
            0 => EndReason::NeverTriggered,
            _ => EndReason::GuestExit,
        })
    }

    /// Completes the file. No process writes to it any more.
    fn complete(&self) -> Result<()> {
        let control = &self.control;
        if control.lanes.load(Ordering::Acquire) == 0 {
            // The reason is worth knowing even if nothing was recorded.
            let name = match self.lanes {
                LaneKind::Process | LaneKind::Thread => "process",
                LaneKind::Machine | LaneKind::Cpu => "machine",
            };
            let (writer, mut pages) =
                LaneWriter::new(0, name, &self.architecture, self.compression)?;
            let omitted = control.omitted.load(Ordering::Acquire);
            pages.extend(writer.finish(self.reason(), Some(omitted), "")?);
            self.output.append(control, &pages)?;
        }
        self.output.finish(control)
    }
}

/// Starts the recording of this process.
pub fn start(settings: Settings) -> Result<()> {
    let config = Config {
        architecture: settings.architecture.clone(),
        profile: settings.profile,
        capabilities: settings.capabilities()?,
        chunk_instructions: settings.chunk_instructions,
        properties: settings.properties,
    };
    let mut session = lock(&SESSION);
    if session.is_some() {
        return Err(FormatError::Invalid("second recording of a process"));
    }
    let bytes = preamble(&config, settings.compression)?;
    let options = OpenOptions::new()
        .read(true)
        .write(true)
        .create(true)
        .truncate(true)
        .open(&settings.path);
    let output = Output::new(options?);
    let control = Shared::new()?;
    control.processes.store(1, Ordering::Release);
    output.append(&control, &[bytes])?;
    *session = Some(Arc::new(Session {
        architecture: settings.architecture,
        profile: settings.profile,
        plan: settings.plan,
        filter: settings.filter,
        compression: settings.compression,
        chunk_instructions: settings.chunk_instructions.max(1) as usize,
        lanes: settings.lanes,
        control,
        output,
        base: settings.base,
        program: Mutex::new(None),
        image: AtomicU64::new(0),
        error: Mutex::new(None),
    }));
    IS_ACTIVE.store(true, Ordering::Release);
    Ok(())
}

/// Whether instructions have to be announced. If so, a CPU must run them one
/// by one.
#[inline(always)]
pub fn is_active() -> bool {
    IS_ACTIVE.load(Ordering::Relaxed)
}

fn current() -> Option<Arc<Session>> {
    lock(&SESSION).clone()
}

/// The process has loaded a new program, whose first byte is at `start`.
pub fn image_loaded(isa: Isa, start: u64) {
    if !is_active() {
        return;
    }
    let Some(session) = current() else {
        return;
    };
    if session.architecture.isa != isa {
        session.control.stop(EndReason::Unsupported);
    }
    *lock(&session.program) = Some(start);
    session.image.fetch_add(1, Ordering::AcqRel);
}

/// This thread is about to run a context: a guest thread or a virtual CPU.
pub fn enter(process: u32, context: u32) {
    if !is_active() {
        return;
    }
    let lane = match LANE.take() {
        Some(mut lane) => {
            lane.enter(process, context);
            Some(lane)
        }
        None => current().map(|session| Box::new(Lane::new(session, process, context))),
    };
    LANE.set(lane);
}

/// An instruction that is about to run.
#[derive(Clone, Copy, Debug)]
pub struct Here {
    pub address: u64,
    /// See [`crate::flow`].
    pub mode: u8,
    /// A number that changes whenever the code can have changed, or `None` if
    /// that is not known.
    pub code: Option<u64>,
}

/// An instruction that runs now.
#[must_use = "an instruction has to end"]
pub struct Step(Box<Lane>);

/// Announces an instruction. `fetch` reads its bytes and returns their number;
/// it is only called if they are not known. Returns `None` if there is nothing
/// to report about the instruction.
#[inline]
pub fn begin(here: Here, fetch: impl FnOnce(&mut [u8; LONGEST]) -> usize) -> Option<Step> {
    let mut lane = match LANE.take() {
        Some(lane) => lane,
        None => Box::new(Lane::new(current()?, 0, 0)),
    };
    if lane.begin(here, fetch) {
        return Some(Step(lane));
    }
    // The guest can continue at full speed.
    IS_ACTIVE.store(false, Ordering::Release);
    let reason = lane.session().reason();
    lane.finish(reason);
    None
}

impl Step {
    /// Reports how the instruction ended. Without an outcome, it retired.
    #[inline]
    pub fn end(mut self, outcome: Option<Outcome>) {
        self.0.end(outcome);
        LANE.set(Some(self.0));
    }
}

/// This thread will not run guest code any more, at least for a while.
pub fn leave() {
    if let Some(lane) = LANE.take() {
        let reason = lane.session().control.reason();
        lane.finish(reason.unwrap_or(EndReason::Completed));
    }
}

/// This process, which has no other threads, is about to fork.
pub fn before_fork() {
    let Some(session) = current() else {
        return;
    };
    if let Some(mut lane) = LANE.take() {
        lane.before_fork();
        LANE.set(Some(lane));
    }
    session.control.processes.fetch_add(1, Ordering::AcqRel);
}

/// The fork after [`before_fork`] has failed.
pub fn fork_failed() {
    if let Some(session) = current() {
        session.control.processes.fetch_sub(1, Ordering::AcqRel);
    }
}

/// This process is the child of a fork.
pub fn forked() {
    if let Some(mut lane) = LANE.take() {
        lane.forked();
        LANE.set(Some(lane));
    }
}

/// Ends the recording at the request of the user.
pub fn cancel() {
    if let Some(session) = current() {
        session.control.stop(EndReason::Cancelled);
    }
}

/// What is known about a recording when a process detaches from it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Totals {
    /// Recorded instructions of all lanes that have ended.
    pub instructions: u64,
    /// Instructions that these lanes have not recorded, up to the end of the
    /// recording.
    pub omitted: u64,
    pub windows: u64,
    pub reason: EndReason,
    /// Other processes that still record.
    pub processes: u32,
}

/// Ends the part of this process in the recording, if there is one. The other
/// threads must have called [`leave`].
pub fn detach() -> Option<Result<Totals>> {
    IS_ACTIVE.store(false, Ordering::Release);
    let session = lock(&SESSION).take()?;
    let reason = session.reason();
    if let Some(lane) = LANE.take() {
        lane.finish(reason);
    }
    let control = &session.control;
    let processes = control.processes.fetch_sub(1, Ordering::AcqRel) - 1;
    let result = match processes {
        0 => session.complete(),
        _ => Ok(()),
    };
    let error = lock(&session.error).take().map(FormatError::Io);
    let totals = Totals {
        instructions: control.instructions.load(Ordering::Acquire),
        omitted: control.omitted.load(Ordering::Acquire),
        windows: control.windows(),
        reason,
        processes,
    };
    Some(match error {
        Some(error) => Err(error),
        None => result.map(|()| totals),
    })
}
