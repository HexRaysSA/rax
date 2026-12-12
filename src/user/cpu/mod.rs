//! Guest CPU adapters for user-mode execution.
//!
//! Each adapter binds one ISA core to an [`AddressSpace`] and runs it in its
//! unprivileged mode (x86-64 CPL 3, AArch64 EL0, AArch32 User mode, RISC-V
//! U-mode). A run ends at the first event an operating system must handle —
//! a system call, an exception, a memory fault — or when the instruction
//! budget of a time slice is spent. Adapters are OS-neutral: they report
//! *what the hardware did*, and an OS personality decides what that means (a
//! Linux signal, a system call, ...).
//!
//! Every adapter whose core caches code keeps the cache coherent with the
//! address space by applying [`AddressSpace::code_changes_since`] before it
//! resumes execution. Each adapter restores unprivileged execution state
//! after any trap the core models architecturally. AArch64 preserves an
//! exclusive reservation across a pure host budget yield; synchronous
//! exception exits and OS-level thread switches or asynchronous deliveries
//! clear it. Other ISA adapters retain their own reservation policies.
//!
//! When a [`crate::user::trace`] sink or [`crate::observability::memtrace`]
//! session is active, every adapter (`x86_64`/i386, `aarch64`, `riscv64`, and
//! `arm`/Thumb) bypasses native JIT bursts and executes via single-instruction
//! stepping so every retired instruction and guest memory access is recorded
//! in architectural order. Setting `RAX_NO_JIT=1` disables native compilation
//! globally, and setting `RAX_JIT_VERIFY=1` enables lockstep JIT-vs-interpreter
//! verification.

mod execution;
pub mod memory;
pub use memory::CpuAddressSpace;

pub mod aarch64;
pub mod arm;
pub mod riscv64;
pub mod x86_64;

#[cfg(test)]
mod tests;

use std::fmt;

use crate::error::{GuestMemoryFault, MemoryAccessKind, MemoryFaultKind};
use crate::user::mm::{AddressSpace, CodeChanges};
use crate::user::trace;

/// Guest instruction-set architectures supported by user-mode emulation.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Isa {
    /// x86-64 (AMD64 / Intel 64) in 64-bit mode.
    X86_64,
    /// ARMv8-A and later in AArch64 state.
    Aarch64,
    /// 64-bit RISC-V (RV64GC plus the extensions the core implements).
    Riscv64,
    /// ARMv7-A and later in AArch32 state (ARM and Thumb).
    Arm,
}

impl Isa {
    /// Canonical short name (`uname -m` spelling on Linux).
    pub fn name(self) -> &'static str {
        match self {
            Isa::X86_64 => "x86_64",
            Isa::Aarch64 => "aarch64",
            Isa::Riscv64 => "riscv64",
            Isa::Arm => "arm",
        }
    }
}

impl fmt::Display for Isa {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.name())
    }
}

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
pub(crate) fn trace_instruction(
    isa: &str,
    space: &impl arm::A32AddressSpace,
    pc: u64,
    max_len: usize,
) {
    if !trace::is_enabled() {
        return;
    }
    let mut bytes = [0u8; 16];
    let limit = max_len.min(bytes.len());
    let mut fetched = 0;
    while fetched < limit
        && space
            .fetch(
                pc.wrapping_add(fetched as u64),
                &mut bytes[fetched..=fetched],
            )
            .is_ok()
    {
        fetched += 1;
    }
    trace::write_insn(isa, pc, &bytes[..fetched]);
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
pub(crate) fn host_nanos() -> u64 {
    crate::vm::timing::elapsed_nanos()
}
