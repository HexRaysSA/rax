//! ARMv5TEJ / ARM926EJ-S Hardware Jazelle Direct Bytecode Execution (DBX).
//!
//! Models both the CP14 (`opc1 = 7`) Jazelle control plane (`JIDR`, `JOSCR`, `JMCR`),
//! the 3-way `BXJ Rm` state transition, the 4-slot circular operand stack cache in
//! `R0..R3` (`R4` cursor/depth + `R6` `JSP`), and direct hardware execution of JVM
//! bytecodes in `CPSR.J = 1` state with coherent stack-cache flushing on ARM software
//! handler traps (`[R5 + opcode * 4]`) and precise exception entry/return.

pub mod bytecode;
pub mod cp14;
pub mod stack_cache;
#[cfg(test)]
mod tests;

use crate::isa::arm::aarch32::cpu::MemoryError;
pub use rax_model_arm::aarch32::jazelle::*;

/// Negative byte offset from `R5` for the Configuration-Invalid ARM handler vector.
pub const VEC_CONFIG_INVALID: i32 = -4;
/// Negative byte offset from `R5` for the hardware `NullPointerException` ARM handler vector.
pub const VEC_NULL_POINTER: i32 = -8;
/// Negative byte offset from `R5` for the hardware `ArrayIndexOutOfBoundsException` ARM handler vector.
pub const VEC_ARRAY_BOUNDS: i32 = -12;

/// Outcome of executing a single JVM bytecode step in `CPSR.J = 1` hardware state.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum JazelleStepResult {
    /// Hardware executed the bytecode and advanced `R14` (`JPC`) and `R15` (`PC`)
    /// to the returned byte address while remaining in `CPSR.J = 1`.
    Continue(u32),
    /// Flushed the `R0..R3` stack cache to `JSP` (`R6`), cleared `R4 = 0`, saved
    /// `R14 = jpc`, cleared `CPSR.J = 0, CPSR.T = 0`, and branched to the returned
    /// word-aligned ARM handler address (`[R5 + offset] & !3`).
    TrapToArm(u32),
    /// Instruction-stream byte fetch faulted at `addr` (Prefetch Abort). All CPU
    /// registers (`R0..R7`, `R14`, `R15`, `CPSR`) remain at the faulting boundary.
    PrefetchFault { addr: u32, err: MemoryError },
    /// Operand-stack spill/fill, local-variable access, or handler-table read
    /// faulted at `addr` (Data Abort). All CPU registers remain at the faulting boundary.
    DataFault {
        addr: u32,
        write: bool,
        err: MemoryError,
    },
}
