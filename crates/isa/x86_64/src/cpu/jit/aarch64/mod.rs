//! Native regions of an x86 guest on an AArch64 host.
//!
//! A region covers the code that one entry point reaches within a window. The
//! host code comes from [`lower_x86_region`](rax_smir::lower::aarch64::lower_x86_region),
//! which translates every region: an instruction without a native form calls
//! `callout` and the region continues behind it. Calls, returns and indirect
//! branches continue in other regions through the tables of `jump_cache` and
//! `returns`. `verify` repeats native runs with the interpreter if the user asks
//! for it, and `stats` counts what native code and the interpreter execute.

mod callout;
mod compile;
mod context;
mod graph;
mod jump_cache;
mod memory;
mod returns;
mod run;
mod stats;
mod system;
mod transfer;
mod verify;

use std::sync::OnceLock;

use rax_core::error::Error;

pub(in crate::cpu) use super::source::RegionSource;
use super::{decoded, extensions, source};
use crate::cpu::X86_64Vcpu;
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
    /// Fault of the instruction at RIP, which the interpreter has attempted for
    /// native code. The run loop delivers it before anything else happens.
    fault: Option<Error>,
    /// Counters for a report.
    stats: Option<Box<NativeStats>>,
    /// Instructions that native code has handed to the interpreter.
    #[cfg(test)]
    pub(in crate::cpu) interpreter_calls: u64,
    /// How often native code got the vector state from the CPU.
    #[cfg(test)]
    pub(in crate::cpu) vector_entries: u64,
}

impl Default for NativeHost {
    fn default() -> Self {
        Self {
            context: None,
            code_generation: 0,
            recorded_retirement: 0,
            verify: verification_requested(),
            write_log: None,
            fault: None,
            stats: NativeStats::from_environment(),
            #[cfg(test)]
            interpreter_calls: 0,
            #[cfg(test)]
            vector_entries: 0,
        }
    }
}

impl NativeHost {
    /// Make running and cached regions end at their next interpreter call or
    /// exit.
    pub(in crate::cpu) fn invalidate_code(&mut self) {
        self.code_generation = self.code_generation.wrapping_add(1);
    }

    /// Whether the last native run has ended with a fault of the instruction at
    /// RIP.
    pub(in crate::cpu) fn has_fault(&self) -> bool {
        self.fault.is_some()
    }

    /// Take that fault. A caller that drops it has to repeat the instruction.
    pub(in crate::cpu) fn take_fault(&mut self) -> Option<Error> {
        self.fault.take()
    }
}

impl X86_64Vcpu {
    /// Take the fault of the instruction at RIP to report it. The attempt ends the
    /// interrupt shadow of the instruction in front of it.
    pub(in crate::cpu) fn jit_report_fault(&mut self) -> Option<Error> {
        let fault = self.jit_host.take_fault()?;
        self.interrupt_inhibit = false;
        self.attempted_rip = self.regs.rip;
        Some(fault)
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
