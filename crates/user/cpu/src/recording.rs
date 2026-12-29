//! Connects the CPU adapters and the personalities with an execution
//! recording, see [`rax_record::session`].

use rax_core::guest::ArchKind;
use rax_record::arch::Architecture;
use rax_record::session::{self, Context, Here, LaneKind};
use rax_user_core::mm::AddressSpace;
use rax_user_core::sched::UserThreadingMode;

use crate::memory::A32AddressSpace;

pub(crate) use rax_record::arch::Isa as RecordedIsa;
#[cfg(feature = "guest-arm")]
pub(crate) use rax_record::flow::{JAZELLE, THUMB};
pub(crate) use rax_record::session::{LONGEST, Outcome, Step, begin};
pub use rax_record::session::{
    Settings, Totals, Worker, before_fork, detach, fork_failed, forked, is_active,
};

/// Starts to record a process whose program is for `guest`.
pub fn start(
    settings: Settings,
    guest: ArchKind,
    threading: UserThreadingMode,
) -> Result<(), String> {
    let path = settings.path.clone();
    let architecture =
        Architecture::of(guest).ok_or_else(|| format!("{guest:?} programs cannot be recorded"))?;
    // Threads of a deterministic process take turns on one host thread, so
    // their instructions have an exact order.
    let lanes = match threading {
        UserThreadingMode::Deterministic => LaneKind::Process,
        _ => LaneKind::Thread,
    };
    session::start(settings, architecture, lanes)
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

/// Describes the instruction at `address`, which runs next.
#[inline]
pub(crate) fn here(isa: RecordedIsa, mode: u8, space: &impl A32AddressSpace, address: u64) -> Here {
    let has_versions = space.a32_reports_code_changes();
    Here {
        isa,
        address,
        mode,
        code: has_versions.then(|| space.a32_code_epoch()),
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
