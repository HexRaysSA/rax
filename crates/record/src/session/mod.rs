//! Recording of a running guest.
//!
//! A process has at most one recording. [`start`] begins it and [`detach`]
//! ends it. A CPU announces every instruction with [`begin`] and reports what
//! became of it with [`Step::end`]. While nothing has to be recorded, [`skip`]
//! tells how far it can run without that. Each host thread that runs guest code
//! writes its own lane, so threads do not wait for each other.
//!
//! A process that forks calls [`before_fork`], and then [`forked`] in the
//! child. Both continue the same recording, and the last process to detach
//! completes the file.
//!
//! [`observe`] tells what the address space of the guest contains. A lane
//! reports it with its first instruction, and later what has changed.
//!
//! The CPUs of a machine have virtual addresses, but the memory that they share
//! with devices has physical ones. A [`Step`] therefore also reports the pages
//! that its instruction uses, and [`stored`] everything else that changes the
//! memory.
//!
//! Memory that no instruction has used yet is unknown. A recording can begin with
//! a checkpoint, for which [`checkpoint`] copies all of it. Without one, a process
//! still tells when it gets memory that has only zeros, see [`cleared`].

mod contents;
mod control;
mod file;
mod lane;
mod layout;
#[cfg(test)]
pub(crate) mod machine_tests;
mod memory;
mod pages;
mod plan;
mod queue;
mod registers;
mod settings;
#[cfg(test)]
mod state_tests;
#[cfg(test)]
mod tests;
mod track;
mod usage;

pub use contents::{Extent, GuestMemory};
pub use layout::{Loaded, Region, Source};
pub use pages::Translation;
pub use plan::{Place, Plan, Range, parse_number, parse_size};
pub use settings::{Feature, Filter, Settings};
pub use usage::Usage;

use crate::arch::{Architecture, Isa};
use crate::chunk::MAX_INSTRUCTIONS;
pub use crate::chunk::Outcome;
use crate::file::{Config, EndReason, LaneWriter, preamble};
use crate::system::{SystemEvent, SystemRegister};
use crate::wire::{FormatError, Result};
use file::{Output, Reserve, Shared};
use lane::Lane;
use memory::Elsewhere;
use rax_core::attempt::{Domain, Flush};
use rax_core::stops::StopRanges;
use rax_core::time::Instant;
use settings::Selection;
use std::cell::Cell;
use std::fmt;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};

/// Longest instruction that can be recorded, in bytes.
pub const LONGEST: usize = 16;

/// Instructions of a chunk by default. At 16 bytes for a row of a plain trace
/// this corresponds to 4 MiB.
pub const CHUNK_INSTRUCTIONS: u32 = 1 << 18;

/// Smallest limit for the size of a file. The parts that every file has need
/// much less.
pub const MIN_SIZE: u64 = 64 << 10;

/// Whether this process records. Every CPU reads it before it chooses how to
/// run, so it is not part of the session.
static IS_ACTIVE: AtomicBool = AtomicBool::new(false);
/// Whether the recording has the contents of the memory. Every store of some
/// CPUs reads it.
static HAS_MEMORY: AtomicBool = AtomicBool::new(false);
/// Whether the recording has checkpoints.
static HAS_CHECKPOINTS: AtomicBool = AtomicBool::new(false);
static SESSION: Mutex<Option<Arc<Session>>> = Mutex::new(None);

/// The address space, the address and the contents of a page.
type LoadedPage = (u64, u64, Box<[u8]>);

thread_local! {
    /// The lane of this thread. An instruction takes it for as long as it
    /// runs.
    static LANE: Cell<Option<Box<Lane>>> = const { Cell::new(None) };
    /// Whether an instruction has taken the lane.
    static IS_RUNNING: Cell<bool> = const { Cell::new(false) };
    /// Pages of files that this instruction has loaded, see [`loaded`]. Only a
    /// recording with checkpoints needs them.
    static LOADED: Cell<Vec<LoadedPage>> = const { Cell::new(Vec::new()) };
    /// Whether the last instruction of this thread is recorded. The next one
    /// probably is as well.
    static IS_RECORDING: Cell<bool> = const { Cell::new(false) };
    /// The address space, and its version, that the lane knows.
    static OBSERVED: Cell<Option<(u64, u64)>> = const { Cell::new(None) };
}

/// What a host thread runs: a guest thread or a virtual CPU.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Context {
    pub process: u32,
    /// Number of the guest thread or virtual CPU, below
    /// [`CONTEXTS`](crate::chunk::CONTEXTS).
    pub number: u64,
    /// Number of the address space. Each one has its own versions of the code,
    /// see [`Here::code`], and its own contents, see [`observe`].
    pub space: u64,
    /// Start of the program that the process runs.
    pub program: Option<u64>,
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

/// The recording of this process.
struct Session {
    settings: Settings,
    selection: Selection,
    architecture: Architecture,
    lanes: LaneKind,
    control: Shared,
    output: Output,
    /// Changes of guest memory by threads of this process without a lane.
    elsewhere: Elsewhere,
    started: Instant,
    error: Mutex<Option<String>>,
}

fn lock<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(PoisonError::into_inner)
}

impl Session {
    /// Whether contexts belong to processes of an emulated operating system.
    fn has_processes(&self) -> bool {
        matches!(self.lanes, LaneKind::Process | LaneKind::Thread)
    }

    fn lane_name(&self, context: Context) -> String {
        let (process, number) = (context.process, context.number);
        match self.lanes {
            LaneKind::Process => format!("process {process}"),
            LaneKind::Thread => format!("process {process}, thread {number}"),
            LaneKind::Machine => "machine".into(),
            LaneKind::Cpu => format!("CPU {number}"),
        }
    }

    /// Whether this host thread is the only one that runs a guest. It would
    /// have to stop to change that.
    fn is_alone(&self) -> bool {
        matches!(self.lanes, LaneKind::Process | LaneKind::Machine)
            && self.control.processes.load(Ordering::Acquire) == 1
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
                LaneWriter::new(0, name, &self.architecture, self.settings.compression)?;
            let omitted = control.omitted.load(Ordering::Acquire);
            pages.extend(writer.finish(self.reason(), Some(omitted), "")?);
            self.output.append(control, &pages, Reserve::default())?;
        }
        self.output.finish(control)
    }
}

/// Starts the recording of this process. Each host thread that runs guest code
/// writes a lane, which stands for a part of the guest according to `lanes`.
/// Returns what the user should know if the recording lacks a part of its
/// profile.
pub fn start(
    mut settings: Settings,
    architecture: Architecture,
    lanes: LaneKind,
) -> Result<Option<String>> {
    let sizes = 1..=MAX_INSTRUCTIONS as u32 - 1;
    let size = settings.chunk_instructions;
    settings.chunk_instructions = size.clamp(*sizes.start(), *sizes.end());
    let (selection, capabilities, advice) = settings.select(&architecture)?;
    let config = Config {
        architecture: architecture.clone(),
        profile: settings.profile,
        capabilities,
        chunk_instructions: settings.chunk_instructions,
        properties: std::mem::take(&mut settings.properties),
    };
    if settings.max_size.is_some_and(|size| size < MIN_SIZE) {
        return Err(FormatError::Invalid("limit for the size of the file"));
    }
    let mut session = lock(&SESSION);
    if session.is_some() {
        return Err(FormatError::Invalid("second recording of a process"));
    }
    let bytes = preamble(&config, settings.compression)?;
    let output = Output::new(file::create(&settings.path)?, settings.max_size);
    let control = Shared::new()?;
    control.processes.store(1, Ordering::Release);
    output.append(&control, &[bytes], Reserve::default())?;
    *session = Some(Arc::new(Session {
        settings,
        selection,
        architecture,
        lanes,
        control,
        output,
        elsewhere: Elsewhere::default(),
        started: Instant::now(),
        error: Mutex::new(None),
    }));
    HAS_MEMORY.store(selection.has_memory, Ordering::Release);
    HAS_CHECKPOINTS.store(selection.has_checkpoints, Ordering::Release);
    IS_ACTIVE.store(true, Ordering::Release);
    Ok(advice)
}

/// This process has nothing more to record, so its CPUs can run at full speed.
fn stop() {
    IS_ACTIVE.store(false, Ordering::Release);
    HAS_MEMORY.store(false, Ordering::Release);
    HAS_CHECKPOINTS.store(false, Ordering::Release);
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

/// This thread is about to run `context`.
pub fn enter(context: Context) {
    if !is_active() {
        return;
    }
    let lane = match LANE.take() {
        Some(mut lane) => {
            lane.enter(context);
            Some(lane)
        }
        None => new_lane(context),
    };
    LANE.set(lane);
}

fn new_lane(context: Context) -> Option<Box<Lane>> {
    OBSERVED.set(None);
    current().map(|session| Box::new(Lane::new(session, context)))
}

/// The address space with this number is in the state `version` before the next
/// instruction of this thread. `read` lists its regions in ascending order. It
/// is only called if this thread does not know that state.
#[inline]
pub fn observe(space: u64, version: u64, read: impl FnOnce() -> Vec<Region>) {
    if OBSERVED.get() != Some((space, version)) {
        observe_now(space, version, read);
    }
}

#[cold]
fn observe_now(space: u64, version: u64, read: impl FnOnce() -> Vec<Region>) {
    if let Some(mut lane) = LANE.take() {
        lane.observe(space, version, read);
        LANE.set(Some(lane));
        OBSERVED.set(Some((space, version)));
    }
}

/// Whether this thread has called [`enter`] since it started to record.
pub fn has_entered() -> bool {
    let lane = LANE.take();
    let has_entered = lane.is_some();
    LANE.set(lane);
    has_entered
}

/// Tells what has happened between the last instruction of a context and its
/// next one. This thread runs both, and it has called [`enter`]. The recording
/// contains it if it contains the last instruction, and if it has the call to
/// which a [`SystemEvent::Returned`] belongs. If the context has run no
/// instruction, the recording contains what follows a recorded instruction of
/// this thread, or happens during a window without ranges.
#[inline]
pub fn tell(event: impl FnOnce() -> SystemEvent) {
    if is_active() {
        tell_now(event);
    }
}

#[cold]
fn tell_now(event: impl FnOnce() -> SystemEvent) {
    if let Some(mut lane) = LANE.take() {
        lane.tell(event(), IS_RECORDING.get());
        LANE.set(Some(lane));
    }
}

/// An instruction that is about to run.
#[derive(Clone, Copy, Debug)]
pub struct Here<'a> {
    /// The recording ends when an instruction of another set than that of the
    /// recording has to be recorded.
    pub isa: Isa,
    pub address: u64,
    /// See [`crate::flow`].
    pub mode: u8,
    /// A number that changes whenever the code can have changed, or `None` if
    /// that is not known.
    pub code: Option<u64>,
    /// The state of a CPU of a machine. A program has none.
    pub domain: Option<&'a Domain>,
}

/// An instruction that runs now.
#[must_use = "an instruction has to end"]
pub struct Step(Box<Lane>);

/// Announces an instruction. `fetch` reads its bytes and returns their number;
/// it is only called if they are not known. Returns `None` if there is nothing
/// to report about the instruction.
#[inline]
pub fn begin(here: Here<'_>, fetch: impl FnOnce(&mut [u8; LONGEST]) -> usize) -> Option<Step> {
    let mut lane = match LANE.take() {
        Some(lane) => lane,
        None => new_lane(Context::default())?,
    };
    // The CPU can already load a page to find the instruction.
    IS_RUNNING.set(true);
    if lane.begin(here, fetch) {
        return Some(Step(lane));
    }
    IS_RUNNING.set(false);
    stop();
    let reason = lane.session().reason();
    lane.finish(reason);
    None
}

/// Instructions that can run without [`begin`].
#[derive(Clone, Debug)]
pub struct Skip {
    /// The most instructions that may retire.
    pub count: u64,
    /// The run has to end in front of these addresses. The next instruction is
    /// at none of them.
    pub stops: Arc<StopRanges>,
}

/// Asks what this thread can run at full speed. The next instruction is at
/// `address`, and at most `budget` instructions would run. The run has to be
/// reported with [`skipped`], also if it ends early. `None` means that the next
/// instruction has to be announced.
#[inline]
pub fn skip(address: u64, budget: u64) -> Option<Skip> {
    match IS_RECORDING.get() {
        true => None,
        false => skip_now(address, budget),
    }
}

fn skip_now(address: u64, budget: u64) -> Option<Skip> {
    let mut lane = LANE.take()?;
    let skip = lane.skip(address, budget);
    LANE.set(Some(lane));
    skip
}

/// `count` instructions have retired since [`skip`].
pub fn skipped(count: u64) {
    if let Some(mut lane) = LANE.take() {
        lane.omit(count);
        LANE.set(Some(lane));
    }
}

impl Step {
    /// Whether the instruction is recorded. The others only have to be counted.
    #[inline]
    pub fn is_recorded(&self) -> bool {
        self.0.records()
    }

    /// Whether the recording needs [`Self::checkpoint`] before the instruction.
    #[inline]
    pub fn needs_checkpoint(&self) -> bool {
        self.0.is_due()
    }

    /// Records the memory of the address space in front of the instruction of a
    /// program, or only its zeros. This comes before everything else that is
    /// reported about it.
    #[cold]
    pub fn checkpoint(&mut self, memory: &dyn GuestMemory) {
        self.0.checkpoint(memory, Vec::new);
    }

    /// Whether the recording needs the accesses of the instruction.
    #[inline]
    pub fn needs_accesses(&self) -> bool {
        self.is_recorded() && self.0.has_memory()
    }

    /// Tells the registers in front of the instruction. `read` copies them into
    /// cells, which the architecture of the recording describes. If there are
    /// only scalar cells, the vector registers are not needed. `read` is not
    /// called if the recording needs no registers.
    #[inline]
    pub fn before(&mut self, read: impl FnOnce(&mut [u64])) {
        if self.is_recorded() {
            self.0.before(read);
        }
    }

    /// Whether the recording needs [`Self::find_pages`], [`Self::use_code`],
    /// [`Self::use_pages`], [`Self::stored`] and [`Self::settle`].
    #[inline]
    pub fn needs_translations(&self) -> bool {
        self.is_recorded() && self.0.has_translations()
    }

    /// Finds out where the known pages are if this is not the CPU that has run the
    /// last instruction. `translation` describes the CPU after the instruction,
    /// and `has_stored` tells whether that could have changed its tables. This
    /// and the next three functions come before everything else that is reported
    /// about an instruction.
    #[inline]
    pub fn find_pages(&mut self, has_stored: bool, translation: &impl Translation) {
        if self.needs_translations() {
            self.0.find_pages(has_stored, translation);
        }
    }

    /// The instruction has `length` bytes at the virtual `address`. Tells which
    /// memory that is.
    #[inline]
    pub fn use_code(&mut self, address: u64, length: u64, translation: &impl Translation) {
        if self.needs_translations() {
            self.0.use_code((address, length), translation);
        }
    }

    /// The instruction loads or stores `length` bytes at the virtual `address`.
    /// This is reported for every access before the first one of them.
    #[inline]
    pub fn use_pages(
        &mut self,
        is_write: bool,
        address: u64,
        length: u64,
        translation: &impl Translation,
    ) {
        if self.needs_translations() {
            self.0.use_pages(is_write, (address, length), translation);
        }
    }

    /// The CPU has stored `bytes` at a physical `address` on its own, so that it
    /// could run the instruction.
    pub fn stored(&mut self, address: u64, bytes: &[u8]) {
        if self.needs_translations() {
            self.0.stored((address, bytes.len() as u64), |now| {
                now.copy_from_slice(bytes);
                true
            });
        }
    }

    /// Reports a load or store of up to eight bytes. Those that the
    /// instruction has completed are reported in their order, also if it fails
    /// afterwards.
    #[inline]
    pub fn word(&mut self, is_write: bool, address: u64, size: u8, value: u64) {
        if self.needs_accesses() {
            self.0.capture().access_word(is_write, address, size, value);
        }
    }

    /// Reports a load or store of any size, like [`Self::word`].
    pub fn bytes(&mut self, is_write: bool, address: u64, bytes: &[u8]) {
        if self.needs_accesses() {
            self.0.capture().access(is_write, address, bytes);
        }
    }

    /// Tells the registers after the instruction, like [`Self::before`].
    #[inline]
    pub fn after(&mut self, read: impl FnOnce(&mut [u64])) {
        if self.is_recorded() {
            self.0.after(read);
        }
    }

    /// Reports how the instruction ended. Without an outcome, it retired. An
    /// instruction that [`Outcome::Faulted`] after it has changed something is
    /// recorded as [`Outcome::Partial`].
    #[inline]
    pub fn end(mut self, outcome: Option<Outcome>) {
        if self.0.has_checkpoints() {
            // This is what the instruction has found, not what it has stored.
            for (space, address, bytes) in LOADED.take() {
                self.0.loaded(space, address, &bytes);
            }
        }
        self.0.end(outcome);
        self.release();
    }

    /// [`Self::end`] for a CPU of a machine. It has given up the cached
    /// translations `flushes` during the instruction, and `translation` describes
    /// it after that. Returns whether the recording needs [`checkpoint`] now.
    #[inline]
    #[must_use]
    pub fn settle(
        mut self,
        outcome: Option<Outcome>,
        flushes: &[Flush],
        translation: &impl Translation,
    ) -> bool {
        let needs_translations = self.needs_translations();
        let is_due = self.0.end(outcome);
        if needs_translations {
            self.0.settle_pages(flushes, translation);
        }
        self.release();
        is_due
    }

    /// Returns the lane to the thread.
    #[inline]
    fn release(self) {
        IS_RECORDING.set(self.is_recorded());
        IS_RUNNING.set(false);
        LANE.set(Some(self.0));
    }
}

/// Records the memory behind the last instruction of a machine, and the system
/// registers of its CPU. This is for [`Step::settle`].
#[cold]
pub fn checkpoint(memory: &dyn GuestMemory, registers: impl FnOnce() -> Vec<SystemRegister>) {
    if let Some(mut lane) = LANE.take() {
        lane.checkpoint(memory, registers);
        LANE.set(Some(lane));
    }
}

/// Something else than an instruction has changed `length` bytes at `address`
/// of the address space `space`, see [`Context::space`]. `read` copies the new
/// contents, and returns whether they are known. It is not called if nobody
/// needs them.
///
/// The accesses of a CPU can also end here. Those of an instruction that runs
/// now are ignored, because [`Step`] reports them.
#[inline]
pub fn changed(space: u64, address: u64, length: u64, read: impl FnOnce(&mut [u8]) -> bool) {
    if HAS_MEMORY.load(Ordering::Relaxed) {
        changed_now(space, address, length, read);
    }
}

#[cold]
fn changed_now(space: u64, address: u64, length: u64, read: impl FnOnce(&mut [u8]) -> bool) {
    if IS_RUNNING.get() {
        return;
    }
    match LANE.take() {
        Some(mut lane) => {
            lane.changed(space, (address, length), read);
            LANE.set(Some(lane));
        }
        None => {
            if let Some(session) = current() {
                session.elsewhere.change();
            }
        }
    }
}

/// The process has new memory from `address` on, whose `length` bytes are zero
/// and which it shares with nobody. The rest is like for [`changed`].
pub fn cleared(space: u64, address: u64, length: u64) {
    with_memory(|lane| lane.cleared(space, (address, length)));
}

/// The process has got the page at `address` from a file or from another address,
/// with the contents `bytes`. An instruction that runs now can have caused that.
/// The page belongs only to this process. The rest is like for [`changed`]. Only a
/// recording for which [`has_checkpoints`] is true needs this.
#[inline]
pub fn loaded(space: u64, address: u64, bytes: &[u8]) {
    if has_checkpoints() {
        loaded_now(space, address, bytes);
    }
}

#[cold]
fn loaded_now(space: u64, address: u64, bytes: &[u8]) {
    if let Some(mut lane) = LANE.take() {
        lane.loaded(space, address, bytes);
        LANE.set(Some(lane));
    } else if IS_RUNNING.get() {
        let mut pages = LOADED.take();
        pages.push((space, address, bytes.into()));
        LOADED.set(pages);
    }
}

/// The memory from `address` on goes away. Without pages, `had_pages` is `false`:
/// nobody has used it, or its contents are still those of the mapped file. The
/// rest is like for [`changed`].
pub fn unmapped(space: u64, address: u64, length: u64, had_pages: bool) {
    if has_memory() && has_entered() {
        with_memory(|lane| lane.unmapped(space, (address, length), had_pages));
    } else if had_pages {
        changed(space, address, length, |_| false);
    }
}

/// Number of register cells that the recording has, see [`Step::before`].
pub fn register_cells() -> usize {
    current().map_or(0, |session| session.selection.cells)
}

/// Whether the recording has the memory accesses of the instructions.
pub fn has_memory() -> bool {
    HAS_MEMORY.load(Ordering::Relaxed)
}

/// Whether the recording has all of the memory at some places.
pub fn has_checkpoints() -> bool {
    HAS_CHECKPOINTS.load(Ordering::Relaxed)
}

/// Something else than an instruction has changed `length` bytes at the physical
/// `address` since the last instruction of this thread. `read` is that of
/// [`changed`]. If it is not known where the change was, `length` is
/// [`u64::MAX`].
pub fn stored(address: u64, length: u64, read: impl FnOnce(&mut [u8]) -> bool) {
    with_memory(|lane| lane.stored((address, length), read));
}

/// A CPU has stored `bytes` at the virtual `address` since the last instruction
/// of this thread, for example to deliver an interrupt. `translation` describes
/// that CPU.
pub fn delivered(address: u64, bytes: &[u8], translation: &impl Translation) {
    with_memory(|lane| lane.delivered(address, bytes, translation));
}

/// The CPU that this thread runs next has given up the cached translations
/// `flushes`, but not during an instruction.
pub fn flushed(flushes: &[Flush]) {
    if !flushes.is_empty() {
        with_memory(|lane| lane.flushed(flushes));
    }
}

#[inline]
fn with_memory(tell: impl FnOnce(&mut Lane)) {
    if has_memory()
        && let Some(mut lane) = LANE.take()
    {
        tell(&mut lane);
        LANE.set(Some(lane));
    }
}

/// This thread will not run guest code any more, at least for a while.
pub fn leave() {
    if let Some(lane) = LANE.take() {
        let reason = lane.session().control.reason();
        lane.finish(reason.unwrap_or(EndReason::Completed));
    }
}

/// A host thread that runs guest code for a while. Its lane ends with it, see
/// [`leave`].
#[derive(Debug)]
pub struct Worker;

impl Drop for Worker {
    fn drop(&mut self) {
        leave();
    }
}

/// This process, which has no other threads, is about to fork. A child has
/// nothing to add to a recording that is over for this process.
pub fn before_fork() {
    let session = current().filter(|_| is_active());
    let Some(session) = session else {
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
    if let Some(session) = current().filter(|_| is_active()) {
        session.control.processes.fetch_sub(1, Ordering::AcqRel);
    }
}

/// This process is the child of a fork. It has to [`enter`] its context before
/// it can [`tell`] something.
pub fn forked() {
    if !is_active() {
        lock(&SESSION).take();
    }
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
#[derive(Clone, Debug, PartialEq, Eq)]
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
    /// What the user should know about the module to which offsets refer.
    pub advice: Option<String>,
    /// What this has cost. It is not a part of the text of the totals.
    pub usage: Usage,
}

impl fmt::Display for Totals {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{} instructions recorded", self.instructions)?;
        if self.windows > 1 {
            write!(f, " in {} windows", self.windows)?;
        }
        write!(f, ", {} omitted; {}", self.omitted, self.reason)?;
        if self.processes != 0 {
            write!(f, "; processes that still record: {}", self.processes)?;
        }
        if let Some(advice) = &self.advice {
            write!(f, "; {advice}")?;
        }
        Ok(())
    }
}

/// Ends the part of this process in the recording, if there is one. The other
/// threads must have called [`leave`].
pub fn detach() -> Option<Result<Totals>> {
    stop();
    let session = lock(&SESSION).take()?;
    if let Some(lane) = LANE.take() {
        lane.finish(session.reason());
    }
    // The last chunk can have exceeded the size of the file.
    let reason = session.reason();
    let control = &session.control;
    let processes = control.processes.fetch_sub(1, Ordering::AcqRel) - 1;
    let result = match processes {
        0 => session.complete(),
        _ => Ok(()),
    };
    let size = result.and_then(|()| session.output.size());
    let error = lock(&session.error).take().map(FormatError::Io);
    let instructions = control.instructions.load(Ordering::Acquire);
    let totals = |size| Totals {
        instructions,
        omitted: control.omitted.load(Ordering::Acquire),
        windows: control.windows(),
        reason,
        processes,
        advice: session
            .settings
            .module
            .as_ref()
            .and_then(|name| control.advice(name)),
        usage: Usage {
            size,
            instructions,
            elapsed: session.started.elapsed(),
            encoding: control.encoding.total(),
            waiting: control.waiting.total(),
        },
    };
    Some(match error {
        Some(error) => Err(error),
        None => size.map(totals),
    })
}
