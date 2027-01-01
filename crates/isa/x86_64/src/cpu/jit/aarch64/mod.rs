//! Native regions of an x86 guest on an AArch64 host.
//!
//! A region covers the code that one entry point reaches within a window. The
//! host code comes from [`lower_x86_region`](rax_smir::lower::aarch64::lower_x86_region),
//! which translates every region: an instruction without a native form calls
//! `callout` and the region continues behind it. Calls, returns and indirect
//! branches continue in other regions through the tables of `jump_cache` and
//! `returns`. `verify` repeats native runs with the interpreter if the user asks
//! for it, and `stats` counts what native code and the interpreter execute.

mod arrivals;
mod callout;
mod compile;
mod context;
mod distances;
mod graph;
mod jump_cache;
mod levels;
mod memory;
mod returns;
mod run;
mod scattered;
mod stats;
mod system;
mod transfer;
mod verify;

use std::sync::OnceLock;

use rax_smir::runtime::distances::ExpectedDistances;
use rax_smir::runtime::page_changes::ScatteredAccesses;

pub(in crate::cpu) use super::source::RegionSource;
use super::{decoded, extensions, source};
use crate::cpu::X86_64Vcpu;
use arrivals::ArrivalTable;
use context::NativeContext;
use stats::NativeStats;
use verify::WriteLog;

/// Native execution state of a vCPU that is not part of the guest.
pub(in crate::cpu) struct NativeHost {
    /// Reused register buffers and jump caches.
    context: Option<Box<NativeContext>>,
    /// Advances when a region may no longer run because its code or its
    /// translation changed.
    code_generation: u64,
    /// Instructions of the last native run that the retirement clock has seen.
    recorded_retirement: u64,
    /// Compare every native run with the interpreter.
    pub(in crate::cpu) verify: bool,
    /// Original contents of the pages that a verified run has written.
    write_log: Option<WriteLog>,
    /// How well the addresses of loads can be expected.
    distances: ExpectedDistances,
    /// Which accesses change their page too often to look at the last one first.
    scattered: ScatteredAccesses,
    /// The registers at targets that get a region soon.
    arrivals: ArrivalTable,
    /// Counters for a report.
    stats: Option<Box<NativeStats>>,
    /// Instructions that native code has handed to the interpreter.
    #[cfg(test)]
    pub(in crate::cpu) interpreter_calls: u64,
    /// String instructions that native code has left to the runtime.
    #[cfg(test)]
    pub(in crate::cpu) string_calls: u64,
    /// Time stamps that the runtime has read without the interpreter.
    #[cfg(test)]
    pub(in crate::cpu) time_stamps: u64,
    /// How often native code got the vector state from the CPU.
    #[cfg(test)]
    pub(in crate::cpu) vector_entries: u64,
    /// How often the CPU has taken over a privilege level from native code, and
    /// how often it has changed the level for native code.
    #[cfg(test)]
    pub(in crate::cpu) followed_levels: u64,
    #[cfg(test)]
    pub(in crate::cpu) level_changes: u64,
}

impl Default for NativeHost {
    fn default() -> Self {
        Self {
            context: None,
            code_generation: 0,
            recorded_retirement: 0,
            verify: verification_requested(),
            write_log: None,
            distances: ExpectedDistances::new(distances::INSNS_PER_MISTAKE),
            scattered: ScatteredAccesses::new(scattered::CHANGE_COSTS),
            arrivals: ArrivalTable::default(),
            stats: NativeStats::from_environment(),
            #[cfg(test)]
            interpreter_calls: 0,
            #[cfg(test)]
            string_calls: 0,
            #[cfg(test)]
            time_stamps: 0,
            #[cfg(test)]
            vector_entries: 0,
            #[cfg(test)]
            followed_levels: 0,
            #[cfg(test)]
            level_changes: 0,
        }
    }
}

impl NativeHost {
    /// Make running and cached regions end at their next interpreter call or
    /// exit.
    pub(in crate::cpu) fn invalidate_code(&mut self) {
        self.code_generation = self.code_generation.wrapping_add(1);
    }
}

/// `RAX_JIT_VERIFY` repeats native runs with the interpreter.
fn verification_requested() -> bool {
    static REQUESTED: OnceLock<bool> = OnceLock::new();
    *REQUESTED.get_or_init(|| std::env::var_os("RAX_JIT_VERIFY").is_some())
}

/// `RAX_JIT_NO_MEM` hands every instruction that accesses memory to the
/// interpreter.
pub(in crate::cpu) fn native_memory_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| std::env::var_os("RAX_JIT_NO_MEM").is_none())
}

/// `RAX_JIT_NO_CALL` hands calls, returns and indirect branches to the
/// interpreter.
pub(in crate::cpu) fn native_calls_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| std::env::var_os("RAX_JIT_NO_CALL").is_none())
}
