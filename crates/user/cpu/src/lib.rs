//! Guest CPU adapters for user-mode execution.
//!
//! Each adapter binds one ISA core to an [`rax_user_core::mm::AddressSpace`] and runs it in its
//! unprivileged mode (x86-64 CPL 3, AArch64 EL0, AArch32 User mode, RISC-V
//! U-mode). A run ends at the first event an operating system must handle —
//! a system call, an exception, a memory fault — or when the instruction
//! budget of a time slice is spent. Adapters are OS-neutral: they report
//! *what the hardware did*, and an OS personality decides what that means (a
//! Linux signal, a system call, ...).
//!
//! Every adapter whose core caches code keeps the cache coherent with the
//! address space by applying [`rax_user_core::mm::AddressSpace::code_changes_since`] before it
//! resumes execution. Each adapter restores unprivileged execution state
//! after any trap the core models architecturally. AArch64 preserves an
//! exclusive reservation across a pure host budget yield; synchronous
//! exception exits and OS-level thread switches or asynchronous deliveries
//! clear it. Other ISA adapters retain their own reservation policies.
//!
//! Each adapter has a [`rax_core::sync::VcpuKick`], and its compiled code looks
//! at it after a few instructions. The adapter answers changes of memory itself
//! and continues. Every other reason, for example a signal, ends the run like
//! the end of a time slice, except that a run of one instruction executes it.
//! The scheduler has to take such a reason before it runs the CPU again.
//!
//! When a [`rax_user_core::trace`] sink, a [`rax_observability::memtrace`]
//! session or a [`recording`] is active, every adapter (`x86_64`/i386,
//! `aarch64`, `riscv64`, and `arm`/Thumb) bypasses native JIT bursts and
//! executes via single-instruction stepping so every retired instruction and
//! guest memory access is recorded in architectural order. Instructions that a
//! recording leaves out run natively as usual if no trace needs them, and a
//! recording that has ended does not slow the CPU any more. Setting
//! `RAX_NO_JIT=1` disables native compilation globally, and setting
//! `RAX_JIT_VERIFY=1` enables lockstep JIT-vs-interpreter verification.

pub mod debug;
mod execution;
pub mod memory;
pub use memory::CpuAddressSpace;
pub mod recording;

#[cfg(feature = "guest-arm")]
pub mod aarch32;
#[cfg(feature = "guest-arm")]
pub mod aarch64;
#[cfg(feature = "guest-riscv")]
pub mod riscv64;
#[cfg(feature = "guest-x86_64")]
pub mod x86_64;

#[cfg(all(
    test,
    feature = "guest-arm",
    feature = "guest-riscv",
    feature = "guest-x86_64"
))]
mod tests;

use rax_core::error::{GuestMemoryFault, MemoryAccessKind, MemoryFaultKind};
use rax_core::sync::{VcpuKick, kick_bits};
use rax_user_core::mm::CodeChanges;
#[cfg(feature = "guest-arm")]
use rax_user_core::trace;

pub use rax_user_core::isa::Isa;

/// A data or instruction access that faulted.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AccessFault {
    /// First inaccessible byte.
    pub addr: u64,
    /// Access direction.
    pub access: MemoryAccessKind,
    /// Why the access failed.
    pub kind: AccessFaultKind,
    /// Address of the faulting instruction.
    pub pc: u64,
}

/// Why an access failed.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AccessFaultKind {
    /// No mapping covers the address.
    Unmapped,
    /// The mapping forbids the access.
    Permission,
    /// The access violated an architectural alignment requirement.
    Alignment,
    /// The backing store could not supply the page (for example a file
    /// mapping past end of file) or no frame was available.
    Bus,
}

impl AccessFault {
    /// Builds a fault from an address-space translation failure.
    pub fn from_memory(fault: GuestMemoryFault, pc: u64) -> Self {
        AccessFault {
            addr: fault.address,
            access: fault.access,
            kind: match fault.kind {
                MemoryFaultKind::Unmapped => AccessFaultKind::Unmapped,
                MemoryFaultKind::Permission => AccessFaultKind::Permission,
                MemoryFaultKind::Other => AccessFaultKind::Bus,
            },
            pc,
        }
    }
}

/// Records the instruction at `pc` for a trace that is active.
///
/// Fetches at most `max_len` bytes through the guest address space, stopping
/// at the first byte the guest cannot fetch. The instruction is recorded even
/// with no bytes when the fetch faults, so the trace still names the address
/// that ended the run.
#[cfg(feature = "guest-arm")]
fn trace_instruction(isa: &str, space: &impl memory::A32AddressSpace, pc: u64, max_len: usize) {
    if !trace::is_enabled() {
        return;
    }
    let mut bytes = [0u8; 16];
    let limit = max_len.min(bytes.len());
    let fetched = recording::fetch(space, pc, &mut bytes[..limit]);
    trace::write_insn(isa, pc, &bytes[..fetched]);
}

/// Whether something observes single instructions, so that a CPU has to run them
/// one by one.
#[inline]
pub(crate) fn is_observed() -> bool {
    rax_user_core::trace::is_enabled()
        || rax_observability::memtrace::is_active()
        || recording::is_active()
}

/// Whether another thread wants the scheduler to get control of the CPU.
#[inline]
pub(crate) fn is_called(kick: &VcpuKick) -> bool {
    kick.peek() & !kick_bits::RUN_NOTIFICATIONS != 0
}

/// Takes the code changes a consumer at `epoch` has not applied yet and
/// advances `epoch`. Cheap (one atomic load) when nothing changed.
pub(crate) fn take_code_changes(space: &impl CpuAddressSpace, epoch: &mut u64) -> CodeChanges {
    if space.code_epoch() == *epoch {
        return CodeChanges::None;
    }
    let (changes, now) = space.code_changes_since(*epoch);
    *epoch = now;
    changes
}

/// Monotonic nanoseconds since the emulator's clock epoch, used to drive
/// guest-visible counters (`CNTVCT_EL0`, RISC-V `time`).
#[cfg(any(feature = "guest-arm", feature = "guest-riscv"))]
fn host_nanos() -> u64 {
    rax_core::timing::elapsed_nanos()
}
