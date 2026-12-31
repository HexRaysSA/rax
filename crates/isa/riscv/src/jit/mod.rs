//! Native execution of RISC-V code through SMIR.
//!
//! A region is the code reachable from an entry PC within a size limit. It is
//! lifted, optimized block by block and lowered for the host. For an instruction
//! that generated code cannot represent, such as a fence or a return from a trap,
//! it calls the runtime, which executes the decoded instruction. Every
//! instruction can therefore be part of a region.
//!
//! Compilation costs more than most code of a guest is worth. A region therefore
//! starts without branch sides that never ran and without larger procedures, and
//! is compiled again with the procedures when the hart spends much time in it. It
//! contains the usual targets of its indirect jumps as far as the hart knows them.
//!
//! | Module | Content |
//! |---|---|
//! | `plan` | Choice between generated code and a callout for one instruction |
//! | `csr` | Privileged CSRs that generated code accesses itself |
//! | `source` | Instruction reads ahead of execution and change detection |
//! | `region` | Control flow graph, optimization and lowering |
//! | `calls` | Return addresses and targets of indirect jumps inside a region |
//! | `cache` | Regions of a hart, hotness and code pages |
//! | `chains` | Table that a jump out of a region searches |
//! | `executed` | Code that the interpreter has reached, and targets of indirect jumps |
//! | `shared` | Compiled code that harts take from each other |
//! | `runtime` | Lookup, entry, exit and the run loops |
//! | `context`, `helpers`, `atomic` | Functions called by generated code |
//! | `devices` | Device accesses, and other memory instructions that native code leaves |
//! | `tlb` | Host pointers for inline loads and stores |
//! | `hash` | Maps by addresses and numbers |
//! | `verify` | Comparison with the interpreter |
//!
//! The code of direct execution stays the only implementation of traps and of
//! privileged state that generated code does not change itself. The memory of the
//! hart performs the accesses of devices, for both ways of execution. Registers,
//! counters and the PC are exact at every return.

mod atomic;
mod cache;
mod calls;
mod chains;
mod context;
mod csr;
mod devices;
mod executed;
mod hash;
mod helpers;
mod plan;
mod region;
mod runtime;
mod shared;
mod source;
mod spaces;
#[cfg(test)]
mod tests;
mod tlb;
mod transfer;
mod verify;

use std::sync::Arc;

use rax_core::stops::StopRanges;
use rax_model_riscv::RiscVExit;
use rax_smir::optimize::OptLevel;

pub(crate) use self::cache::RiscVJitCache;
pub use self::cache::RiscVJitStats;
#[cfg(test)]
pub(crate) use self::helpers::count_fetch;
/// Tests do not check how often native code runs or calls the runtime while this
/// is set. Every region runs alone then, leaves its memory accesses to the
/// runtime and is repeated by the interpreter.
#[cfg(test)]
pub(crate) use self::runtime::verify_enabled;
pub use self::runtime::{NativeOutcome, NativeRun};
use self::runtime::{Policy, TimeSource};
use crate::cpu::RiscVCpu;

/// Optimization level of regions that a caller does not choose.
const REGION_LEVEL: OptLevel = OptLevel::O2;

/// What [`RiscVCpu::run_native_slice`] does itself instead of returning to the
/// embedder.
#[derive(Clone, Copy, Debug, Default)]
pub struct SliceOptions {
    /// Report traps through the machine trap frame. The embedder is the
    /// supervisor and executes single steps with
    /// [`step_for_process`](RiscVCpu::step_for_process).
    pub process: bool,
    /// Continue in the guest's handler after a trap or an environment call. Each
    /// of them counts as an instruction that was started but did not retire.
    ///
    /// Supervisor calls are still returned while `mtvec` is zero. There is no
    /// machine firmware then, and the embedder answers them.
    pub continues_in_handlers: bool,
    pub time: SliceTime,
}

/// The value of `time` during a slice.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum SliceTime {
    /// The embedder sets it before the instruction that reads it, which
    /// therefore leaves native code.
    #[default]
    Sampled,
    /// It keeps the value that the hart has at the start of the slice.
    Fixed,
    /// [`time_after`](rax_model_riscv::Memory::time_after) computes it.
    Memory,
}

impl RiscVCpu {
    /// Fetch and execute one instruction, in native code when the lifter and
    /// the host lowerer support it and with the interpreter otherwise.
    pub fn step_jit(&mut self, level: OptLevel) -> RiscVExit {
        self.step_native(level)
    }

    /// Execute `max_insns` steps or stop at the first exit other than
    /// `Continue`, as [`run`](Self::run) does. Code is compiled when it is first
    /// reached.
    pub fn run_jit(&mut self, max_insns: u64, level: OptLevel) -> RiscVExit {
        let policy = Policy {
            level,
            eager: true,
            verify: runtime::verify_enabled(),
            defers_devices: false,
            time: TimeSource::Hart,
            continues_in_handlers: false,
            deliver: Self::deliver_trap,
        };
        self.run_regions(max_insns, &policy)
    }

    /// Execute `budget` steps or stop at the first exit other than `Continue`,
    /// with native code for frequently reached instructions. The run also ends in
    /// front of the instructions of
    /// [`set_native_stop_ranges`](Self::set_native_stop_ranges), except for the
    /// first one that it executes. Without native code it ignores them.
    pub fn run_user_jit(&mut self, budget: u64) -> RiscVExit {
        if !runtime::jit_enabled() {
            return self.run(budget);
        }
        let policy = Policy {
            level: REGION_LEVEL,
            eager: false,
            verify: runtime::verify_enabled(),
            defers_devices: false,
            time: TimeSource::Hart,
            continues_in_handlers: false,
            deliver: Self::deliver_trap,
        };
        self.run_regions(budget, &policy)
    }

    /// Execute native code from the PC for at most `budget` instructions.
    ///
    /// For embedders with devices: the memory decides with
    /// [`begin_device_access`](rax_model_riscv::Memory::begin_device_access)
    /// whether an instruction can access a device during the slice.
    /// [`NativeOutcome::Device`] is the result when the embedder then has to act.
    ///
    /// The slice ends before an instruction that the memory refuses, with the
    /// earlier ones retired. The embedder can then publish them and sample the
    /// inputs before the next slice. [`NativeOutcome::Interpret`] is the result
    /// when it has to execute one step with [`step`](Self::step): for an
    /// instruction that the memory refuses at the start of a slice or that reads
    /// a [`Sampled`](SliceTime::Sampled) time, for code that is not compiled and
    /// for an interrupt that has to be taken.
    pub fn run_native_slice(&mut self, budget: u64, options: &SliceOptions) -> NativeRun {
        let interpret = self.jit.interpret_next.take() == Some(self.pc);
        if budget == 0
            || interpret
            || !runtime::jit_enabled()
            || self.deliverable_interrupt().is_some()
        {
            return NativeRun::INTERPRET;
        }
        let policy = Policy {
            level: REGION_LEVEL,
            eager: false,
            verify: runtime::verify_enabled(),
            defers_devices: true,
            time: match options.time {
                SliceTime::Sampled => TimeSource::Embedder,
                SliceTime::Fixed => TimeSource::Hart,
                SliceTime::Memory => TimeSource::Memory {
                    slice_start: self.instret,
                },
            },
            continues_in_handlers: options.continues_in_handlers,
            deliver: if options.process {
                Self::enter_machine_trap
            } else {
                Self::deliver_trap
            },
        };
        let run = self.with_direct_stores(|hart| hart.run_handlers(budget, &policy));
        if run.outcome == NativeOutcome::Interpret && run.consumed != 0 {
            self.jit.interpret_next = Some(self.pc);
        }
        run
    }

    /// Leave the instructions at `pcs` out of native code. A native slice that
    /// reaches one of them returns before it, so the embedder can act there.
    pub fn set_native_stops(&mut self, pcs: &[u64]) {
        let stops = StopRanges::of_addresses(pcs.iter().copied());
        self.set_native_stop_ranges(&Arc::new(stops));
    }

    /// [`set_native_stops`](Self::set_native_stops) for ranges of addresses.
    pub fn set_native_stop_ranges(&mut self, stops: &Arc<StopRanges>) {
        self.jit.set_stops(stops);
    }

    /// Leave also the instruction at `pc` out of native code, for an embedder
    /// that changes this stop often. Code that does not contain it is kept.
    pub fn set_native_stop(&mut self, pc: Option<u64>) {
        self.jit.set_stop(pc);
    }

    /// Current JIT cache and execution counters.
    pub fn jit_stats(&self) -> RiscVJitStats {
        self.jit.stats()
    }

    /// Drop all native code and reset the counters.
    pub fn clear_jit_cache(&mut self) {
        self.jit.clear();
    }

    /// Whether `RAX_NO_JIT` is unset.
    pub fn jit_cfg_globally_enabled() -> bool {
        runtime::jit_enabled()
    }

    /// Forget host pointers into guest data. Call this when the data mappings
    /// may have changed. The memory reports changes of executable pages in
    /// [`code_epoch`](rax_model_riscv::Memory::code_epoch).
    pub fn forget_jit_data_pointers(&mut self) {
        self.jit.tlbs.flush();
    }

    /// Forget the translations of data and instruction pages, as an SFENCE.VMA
    /// for all addresses does, and where the memory has untranslated addresses.
    pub fn forget_jit_translations(&mut self) {
        self.jit.invalidate_translations();
    }

    /// Require every region to be compared with memory before it runs again, as
    /// a FENCE.I does.
    pub fn recheck_jit_code(&mut self) {
        self.jit.invalidate_code();
    }

    /// Forget host pointers and require every region to be compared with memory
    /// before it runs again. Call this after the address space or guest code
    /// changed outside the hart.
    pub fn invalidate_jit_fast_tlb(&mut self) {
        self.forget_jit_translations();
        self.recheck_jit_code();
    }
}
