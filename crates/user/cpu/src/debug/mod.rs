//! Process debugger interfaces, GDB server, target descriptions and register
//! packet codecs.

use std::collections::HashSet;
use std::sync::atomic::AtomicBool;

use rax_core::guest::ArchKind;
use rax_user_core::mm::AddressSpace;

#[cfg(feature = "guest-arm")]
pub mod arm;
#[cfg(feature = "guest-riscv")]
pub mod riscv64;
mod server;
mod target_description;
#[cfg(feature = "guest-x86_64")]
pub mod x86_64;

pub use server::UserGdbServer;
pub use target_description::user_target_xml;

/// Outcome of advancing a user-mode debug target.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum UserDebugRunResult {
    /// Execution stopped on `tid` with POSIX signal `signal` (e.g., 5 = SIGTRAP, 2 = SIGINT).
    Stopped { signal: u8, tid: u64 },
    /// Process exited cleanly with shell exit code.
    Exited(i32),
}

/// Personality-agnostic debug surface for a user-mode guest process.
pub trait UserDebugTarget {
    /// Guest architecture (selects `target.xml` and GDB register packing).
    fn arch(&self) -> ArchKind;
    /// All currently live guest thread IDs (ascending order).
    fn thread_ids(&self) -> Vec<u64>;
    /// Current instruction pointer of `tid`.
    fn thread_pc(&self, tid: u64) -> Option<u64>;
    /// Pack `tid`'s registers in little-endian GDB RSP `g` packet order.
    fn read_registers(&self, tid: u64) -> Option<Vec<u8>>;
    /// Unpack little-endian GDB RSP `G` packet bytes into `tid`.
    fn write_registers(&mut self, tid: u64, data: &[u8]) -> bool;
    /// Guest address space for debugger memory inspection/patching.
    fn address_space(&self) -> &AddressSpace;
    /// Step a single scheduler/instruction slice on the target.
    fn step_slice(&mut self, max_insns_per_turn: u64, cancelled: &AtomicBool)
    -> UserDebugRunResult;
    /// Execute until a breakpoint address is reached, `cancelled` is raised, or exit.
    fn continue_until(
        &mut self,
        breakpoints: &HashSet<u64>,
        cancelled: &AtomicBool,
    ) -> UserDebugRunResult;
    /// Run the target to completion after GDB detaches.
    fn finish_detached(&mut self) -> i32;
}

#[cfg(all(
    test,
    feature = "guest-arm",
    feature = "guest-riscv",
    feature = "guest-x86_64"
))]
mod tests;
