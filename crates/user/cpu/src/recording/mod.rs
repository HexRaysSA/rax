//! Connects the CPU adapters and the personalities with an execution
//! recording, see [`rax_record::session`].

mod contents;
mod layout;

use rax_core::guest::ArchKind;
use rax_memory::log::{AccessLog, Contents, Part};
use rax_observability::memtrace;
use rax_record::arch::Architecture;
use rax_record::file::Capabilities;
use rax_record::session::{self, Context, Here, LaneKind};
use rax_user_core::mm::AddressSpace;
use rax_user_core::sched::UserThreadingMode;
use rax_user_core::trace;

use crate::memory::A32AddressSpace;

pub(crate) use rax_record::arch::Isa as RecordedIsa;
#[cfg(feature = "guest-arm")]
pub(crate) use rax_record::flow::{JAZELLE, THUMB};
pub(crate) use rax_record::session::{LONGEST, Outcome, Skip, Step, skipped};
pub use rax_record::session::{
    Settings, Totals, Worker, before_fork, detach, fork_failed, forked, is_active, tell,
};
pub use rax_record::system::{Call, Cause, End, Exception, Return, SystemEvent};

/// Starts to record a process whose program is for `guest`. Returns what the
/// user should know if the recording lacks a part of its profile.
pub fn start(
    mut settings: Settings,
    guest: ArchKind,
    threading: UserThreadingMode,
) -> Result<Option<String>, String> {
    let path = settings.path.clone();
    settings.reports = Capabilities::MODULES
        .with(Capabilities::MAPPINGS)
        .with(Capabilities::SYSTEM_CALLS)
        .with(Capabilities::EXCEPTIONS)
        .with(Capabilities::LIFECYCLE);
    settings.sources = Capabilities::REGISTERS.with(Capabilities::VECTORS);
    // The other CPUs do not have an access log yet.
    if matches!(
        guest,
        ArchKind::X86_64 | ArchKind::Aarch64 | ArchKind::Riscv64
    ) {
        settings.sources = settings
            .sources
            .with(Capabilities::READS)
            .with(Capabilities::WRITES);
    }
    // Threads of a deterministic process take turns on one host thread, so
    // their instructions have an exact order.
    let lanes = match threading {
        UserThreadingMode::Deterministic => LaneKind::Process,
        _ => LaneKind::Thread,
    };
    // A thread that runs at the same time as others does not know when they
    // write.
    if lanes == LaneKind::Process {
        settings.sources = settings.sources.with(Capabilities::EXTERNAL_WRITES);
    }
    session::start(settings, Architecture::of(guest), lanes)
        .map_err(|error| format!("cannot record to {}: {error}", path.display()))
}

/// `thread` of `process` runs next on this host thread. The first byte of its
/// program is at `program`.
pub fn enter(space: &AddressSpace, process: u32, thread: u64, program: u64) {
    session::enter(Context {
        process,
        number: thread,
        space: space.number(),
        program: Some(program),
    });
}

/// Tells an active recording what `space` contains before the next instruction.
#[inline]
fn observe(space: &impl A32AddressSpace) {
    if let Some(space) = space.a32_recorded_space() {
        session::observe(space.number(), space.layout_epoch(), || {
            layout::regions(space)
        });
    }
}

/// What a CPU at `address` of `space` can run at full speed, see
/// [`session::skip`]. Traces need every instruction.
#[inline]
pub(crate) fn skip(space: &impl A32AddressSpace, address: u64, budget: u64) -> Option<Skip> {
    if !is_active() || trace::is_enabled() || memtrace::is_active() {
        return None;
    }
    // A change can load the module that decides where the run has to end.
    observe(space);
    session::skip(address, budget)
}

/// The addresses around `address` that a run can use, as a half-open range.
/// They are among those that `owner` allows.
pub(crate) fn bounds(skip: &Skip, address: u64, owner: Option<(u64, u64)>) -> Option<(u64, u64)> {
    if skip.stops.is_empty() {
        return owner;
    }
    let (low, high) = skip.stops.gap_around(address)?;
    let (first, end) = owner.unwrap_or((0, u64::MAX));
    Some((low.max(first), high.min(end)))
}

/// Describes the instruction at `address` of `space`, which runs next.
#[inline]
pub(crate) fn here(
    isa: RecordedIsa,
    mode: u8,
    space: &impl A32AddressSpace,
    address: u64,
) -> Here<'static> {
    observe(space);
    let has_versions = space.a32_reports_code_changes();
    Here {
        domain: None,
        isa,
        address,
        mode,
        code: has_versions.then(|| space.a32_code_epoch()),
    }
}

/// Announces the instruction at `here` of `space`, see [`session::begin`].
#[inline]
pub(crate) fn begin(
    space: &impl A32AddressSpace,
    here: Here<'_>,
    fetch: impl FnOnce(&mut [u8; LONGEST]) -> usize,
) -> Option<Step> {
    let mut step = session::begin(here, fetch)?;
    if step.needs_checkpoint()
        && let Some(space) = space.a32_recorded_space()
    {
        step.checkpoint(&contents::Private(space));
    }
    Some(step)
}

/// Prepares `log` for the instruction of `step`.
#[inline]
pub(crate) fn watch(step: &Step, log: &mut AccessLog) {
    if step.needs_accesses() {
        log.clear();
        log.set(true);
    }
}

/// Reports what `log` has about the instruction of `step`, after [`watch`].
#[inline]
pub(crate) fn report_accesses(step: &mut Step, log: &mut AccessLog) {
    if !step.needs_accesses() {
        return;
    }
    // A personality that emulates something with the CPU does not need it.
    log.set(false);
    for access in log.accesses(Part::Instruction) {
        let (is_write, address) = (access.is_write, access.address);
        match access.contents {
            Contents::Word { size, value } => step.word(is_write, address, size, value),
            Contents::Bytes(bytes) => step.bytes(is_write, address, bytes),
        }
    }
}

/// Fetches from `address` until `bytes` is full or the guest cannot fetch any
/// further. Returns the number of bytes.
pub(crate) fn fetch(space: &impl A32AddressSpace, address: u64, bytes: &mut [u8]) -> usize {
    if space.fetch(address, bytes).is_ok() {
        return bytes.len();
    }
    let mut fetched = 0;
    while fetched < bytes.len()
        && space
            .fetch(
                address.wrapping_add(fetched as u64),
                &mut bytes[fetched..=fetched],
            )
            .is_ok()
    {
        fetched += 1;
    }
    fetched
}
