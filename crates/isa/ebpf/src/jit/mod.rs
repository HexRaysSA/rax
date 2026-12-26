//! Native execution of eBPF and SBPF programs.
//!
//! [`EbpfJit`] runs an [`EbpfCpu`] with the same results as
//! [`EbpfCpu::run`]: exits, registers, frames and the instruction count agree
//! at every point where the host sees them. It lifts the program to SMIR,
//! lowers whole call graphs with [`rax_smir::lower::cross::ebpf`], and keeps
//! the code until the program bytes or the parameters change. The interpreter
//! runs whatever has not been compiled and every instruction that native code
//! declines: traps of the instruction stream and stores to compiled code.

mod cache;
mod callbacks;
mod layout;
mod program;
mod run;
#[cfg(test)]
mod tests;
mod verify;
mod watch;

use std::fmt;
use std::sync::OnceLock;

use cache::CodeCache;
use layout::NativeLayout;
use run::{NativeState, Session};

use crate::cpu::{EbpfCpu, EbpfExit};
use crate::memory::{EbpfMemory, MemoryView};

/// Interpreted instructions before a program is compiled. Compilation costs
/// about as much as interpreting this many.
const WARM_UP: u64 = 1000;

/// Switches of an [`EbpfJit`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct EbpfJitOptions {
    /// Whether to run native code at all.
    pub enabled: bool,
    /// Whether to replay native code in the interpreter and compare. A replay
    /// undoes stores, which other threads on the same shared RAM must not see.
    pub verify: bool,
    /// Instructions to interpret before the first compilation.
    pub warm_up: u64,
}

impl Default for EbpfJitOptions {
    /// Native code, unless `RAX_NO_JIT` is set, with replays when
    /// `RAX_JIT_VERIFY` is set. Both variables are read once.
    fn default() -> Self {
        static OPTIONS: OnceLock<EbpfJitOptions> = OnceLock::new();
        *OPTIONS.get_or_init(|| Self {
            enabled: std::env::var_os("RAX_NO_JIT").is_none(),
            verify: std::env::var_os("RAX_JIT_VERIFY").is_some(),
            warm_up: WARM_UP,
        })
    }
}

/// What an [`EbpfJit`] did so far.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct EbpfJitStats {
    /// Instructions executed by native code.
    pub native_instructions: u64,
    /// Instructions executed by the interpreter.
    pub interpreted_instructions: u64,
    /// Loads, stores and atomics that native code left to the
    /// [`EbpfMemory`] methods.
    pub runtime_accesses: u64,
    /// Entries into native code.
    pub activations: u64,
    /// Compiled call graphs.
    pub compilations: u64,
    /// Bytes of native code.
    pub native_bytes: u64,
    /// Addresses whose code could not be compiled.
    pub rejections: u64,
    /// Times that a changed program dropped the native code.
    pub invalidations: u64,
}

/// Runs an [`EbpfCpu`] with native code.
///
/// An engine serves one program at a time: another program, memory or
/// configuration drops the code. It remembers the memory of its last run, and
/// keeps that mapped when it is shared RAM.
pub struct EbpfJit {
    options: EbpfJitOptions,
    cache: CodeCache,
    stats: EbpfJitStats,
    /// Description of the memory of the last run.
    view: MemoryView,
    /// What `state` holds about `view` and the compiled program.
    layout: NativeLayout,
    state: NativeState,
}

impl Default for EbpfJit {
    fn default() -> Self {
        Self::new(EbpfJitOptions::default())
    }
}

impl fmt::Debug for EbpfJit {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("EbpfJit")
            .field("options", &self.options)
            .field("stats", &self.stats)
            .finish_non_exhaustive()
    }
}

impl EbpfJit {
    /// Create an engine without compiled code.
    pub fn new(options: EbpfJitOptions) -> Self {
        Self {
            options,
            cache: CodeCache::new(options.warm_up),
            stats: EbpfJitStats::default(),
            view: MemoryView::default(),
            layout: NativeLayout::default(),
            state: NativeState::default(),
        }
    }

    /// Counters since the engine was created.
    pub fn stats(&self) -> &EbpfJitStats {
        &self.stats
    }

    /// Run until an [`EbpfExit`] occurs, as [`EbpfCpu::run`] does.
    pub fn run(&mut self, cpu: &mut EbpfCpu, memory: &mut dyn EbpfMemory) -> EbpfExit {
        loop {
            if let Some(exit) = self.run_bounded(cpu, memory, u64::MAX) {
                return exit;
            }
        }
    }

    /// Run at most `instructions` instructions. Returns the exit that ended
    /// execution, or `None` when all of them ran; the CPU is then at the next
    /// instruction and another call continues there.
    pub fn run_bounded(
        &mut self,
        cpu: &mut EbpfCpu,
        memory: &mut dyn EbpfMemory,
        instructions: u64,
    ) -> Option<EbpfExit> {
        if !self.options.enabled {
            return self.interpret(cpu, memory, instructions);
        }
        Session::new(self, cpu, instructions).run(memory)
    }

    fn interpret(
        &mut self,
        cpu: &mut EbpfCpu,
        memory: &mut dyn EbpfMemory,
        instructions: u64,
    ) -> Option<EbpfExit> {
        let before = cpu.insn_count;
        let mut exit = None;
        for _ in 0..instructions {
            exit = match cpu.step(memory) {
                Ok(exit) => exit,
                Err(trap) => Some(EbpfExit::Trap(trap)),
            };
            if exit.is_some() {
                break;
            }
        }
        self.stats.interpreted_instructions += cpu.insn_count.wrapping_sub(before);
        exit
    }
}
