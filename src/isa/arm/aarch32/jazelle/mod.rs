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

/// ARM926EJ-S Jazelle Identity Register (`MRC p14, 7, Rt, c0, c0, 0`):
/// Implementer `0x41` (ARM), Subarchitecture `0x1`, Architecture `0x1` (Jazelle DBX v1).
pub const ARM926_JIDR: u32 = 0x4101_1010;

/// JOSCR.CD disables User-mode JIDR reads and configuration writes.
pub const JOSCR_CD: u32 = 1 << 0;
/// JOSCR.CV indicates that the hardware configuration is valid (DDI 0100I A2-64).
pub const JOSCR_CV: u32 = 1 << 1;
pub const JOSCR_MASK: u32 = JOSCR_CD | JOSCR_CV;

/// JMCR.JE enables the Jazelle extension.
pub const JMCR_JE: u32 = 1 << 0;
pub const JMCR_MASK: u32 = JMCR_JE;

/// Negative byte offset from `R5` for the Configuration-Invalid ARM handler vector.
pub const VEC_CONFIG_INVALID: i32 = -4;
/// Negative byte offset from `R5` for the hardware `NullPointerException` ARM handler vector.
pub const VEC_NULL_POINTER: i32 = -8;
/// Negative byte offset from `R5` for the hardware `ArrayIndexOutOfBoundsException` ARM handler vector.
pub const VEC_ARRAY_BOUNDS: i32 = -12;

/// CP14 (`opc1 = 7`) Jazelle DBX coprocessor state.
#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct JazelleState {
    /// `JIDR` (`c0, c0, 0`): Jazelle Identity Register (read-only).
    pub jidr: u32,
    /// `JOSCR` (`c1, c0, 0`): Jazelle OS Control Register (privileged RW).
    pub joscr: u32,
    /// `JMCR` (`c2, c0, 0`): Jazelle Main Configuration Register (privileged RW, User write-only when `JOSCR.CD == 0`).
    pub jmcr: u32,
}

impl Default for JazelleState {
    fn default() -> Self {
        Self::new()
    }
}

impl JazelleState {
    /// Reset state for ARM926EJ-S Jazelle DBX v1.
    #[inline]
    pub const fn new() -> Self {
        Self {
            jidr: ARM926_JIDR,
            joscr: 0,
            jmcr: 0,
        }
    }

    /// Returns `true` when all CP14 Jazelle registers hold their reset values.
    #[inline]
    pub const fn is_reset_default(&self) -> bool {
        self.jidr == ARM926_JIDR && self.joscr == 0 && self.jmcr == 0
    }

    /// `JMCR.JE == 1` (Jazelle Enable).
    #[inline]
    pub const fn enabled(&self) -> bool {
        (self.jmcr & JMCR_JE) != 0
    }

    /// `JOSCR.CV == 1` (Configuration Valid).
    #[inline]
    pub const fn config_valid(&self) -> bool {
        (self.joscr & JOSCR_CV) != 0
    }

    /// `JOSCR.CD == 1` (User-mode `JMCR` access disabled).
    #[inline]
    pub const fn user_config_disabled(&self) -> bool {
        (self.joscr & JOSCR_CD) != 0
    }

    /// Legacy snapshots used incompatible meanings for bit 1 in both
    /// control registers. Only inactive, reset saves can be read unchanged.
    pub fn validate_saved(self, j_bits: u8, legacy: bool) -> Result<(), &'static str> {
        if legacy && (self.joscr != 0 || self.jmcr != 0 || j_bits != 0) {
            return Err("legacy Jazelle state requires a fresh boot");
        }
        if self.joscr & !JOSCR_MASK != 0 || self.jmcr & !JMCR_MASK != 0 {
            return Err("invalid Jazelle control register bits");
        }
        Ok(())
    }
}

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
