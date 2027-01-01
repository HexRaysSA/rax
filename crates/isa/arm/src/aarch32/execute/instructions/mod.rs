//! ARM instruction execution handlers.
//!
//! This module implements the execution semantics for ARMv7 instructions,
//! providing handlers that operate on the Armv7Cpu state and memory.
//!
//! # Organization
//!
//! Instructions are grouped by category:
//! - Data processing (arithmetic, logical, shift, compare)
//! - Multiply operations
//! - Load/Store operations (including halfword, signed, exclusive)
//! - Branch operations
//! - System operations
//! - Coprocessor operations
//!
//! # Execution Pattern
//!
//! Each instruction handler follows this pattern:
//! 1. Decode operands from the instruction
//! 2. Read source operands (handling PC+8 for R15)
//! 3. Perform the operation
//! 4. Write destination (handling branch for R15)
//! 5. Optionally update flags if S bit is set

use crate::aarch32::cpu::{ArmMemory, Armv7Cpu, MemoryError, ProcessorMode};
use crate::aarch32::memory::log::Logged;
use rax_model_arm::decoder::{DecodedInsn, Mnemonic};

mod admit;
mod control;
mod coproc;
mod data;
mod decode;
pub use decode::*;
mod dsp;
mod execution;
mod fp_traps;
mod memory;
#[cfg(all(
    feature = "smir-jit",
    any(target_arch = "aarch64", target_arch = "x86_64")
))]
mod native_admission;
mod neon;
mod predicates;
pub use predicates::*;
#[cfg(test)]
mod prev6_tests;
mod registers;
#[cfg(test)]
mod tests;
mod wait;

/// Result of instruction execution.
#[derive(Clone, Debug)]
pub enum ExecResult {
    /// Instruction executed successfully, advance to next instruction.
    Continue,
    /// Branch taken to specified address.
    Branch(u32),
    /// Exception raised (SVC, UDF, etc.).
    Exception(ExceptionType),
    /// A represented FP access trap; the enclosing PE owns vector entry.
    FpAccessTrap {
        target_el: u8,
        syndrome: u32,
        undefined: bool,
    },
    /// CPU halted (WFI, WFE).
    Halt,
    /// Undefined instruction.
    Undefined,
    /// Memory error during execution.
    MemoryFault(MemoryError),
}

#[derive(Clone, Copy, Debug)]
struct NeonStructMem {
    addr: u32,
    /// The alignment the encoding asks for (1: none).
    align: u32,
    regs: u8,
    first: u8,
    inc: u8,
    ebytes: u8,
    writeback: bool,
    rn: usize,
    rm: usize,
}

#[derive(Clone, Copy, Debug)]
struct NeonAllLanesMem {
    addr: u32,
    /// The alignment the encoding asks for (1: none).
    align: u32,
    streams: u8,
    regs: u8,
    first: u8,
    inc: u8,
    ebytes: u8,
    writeback: bool,
    rn: usize,
    rm: usize,
}

#[derive(Clone, Copy, Debug)]
struct NeonSingleLaneMem {
    addr: u32,
    /// The alignment the encoding asks for (1: none).
    align: u32,
    streams: u8,
    first: u8,
    inc: u8,
    ebytes: u8,
    index: u8,
    writeback: bool,
    rn: usize,
    rm: usize,
}

/// Exception types that can be raised during execution.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ExceptionType {
    /// A Hyp trap or own-Hyp undefined entry with complete syndrome.
    HypervisorTrap { syndrome: u32, undefined: bool },
    /// Completed HVC with the guest's immediate argument.
    HypervisorCall(u16),
    /// Supervisor call (SVC/SWI).
    SupervisorCall(u32),
    /// Undefined instruction.
    UndefinedInstruction,
    /// Synchronous VFP exception flags; FPEXC carries the local guest report.
    FloatingPoint(u8),
    /// Prefetch abort.
    PrefetchAbort(u32),
    /// Data abort.
    DataAbort(u32),
    /// IRQ interrupt.
    Irq,
    /// FIQ fast interrupt.
    Fiq,
    /// Breakpoint (BKPT).
    Breakpoint(u16),
    /// Reset.
    Reset,
}

impl ExceptionType {
    /// Arm AArch32_CheckIllegalState for the standalone Armv8-A profile.
    pub fn for_illegal_aarch32_state(cpu: &Armv7Cpu) -> Option<Self> {
        if !cpu.cpsr.il || cpu.configured_fp_isa != Some(rax_core::guest::Aarch32Isa::V8A32) {
            return None;
        }
        let controls = cpu.fp_control_context();
        let own_hyp = controls.current_el == 2;
        let route_to_hyp =
            controls.current_el == 0 && controls.el2_enabled && controls.hcr & (1 << 27) != 0;
        Some(if own_hyp || route_to_hyp {
            // HSR.EC = 0x0e and HSR.IL = 1 independently of the instruction size.
            Self::HypervisorTrap {
                syndrome: (0x0e << 26) | (1 << 25),
                undefined: own_hyp,
            }
        } else {
            Self::UndefinedInstruction
        })
    }

    /// Get the exception vector offset for this exception.
    pub fn vector_offset(&self) -> u32 {
        match self {
            ExceptionType::HypervisorTrap { undefined, .. } => {
                if *undefined {
                    0x04
                } else {
                    0x14
                }
            }
            ExceptionType::HypervisorCall(_) => 0x14,
            ExceptionType::Reset => 0x00,
            ExceptionType::UndefinedInstruction | ExceptionType::FloatingPoint(_) => 0x04,
            ExceptionType::SupervisorCall(_) => 0x08,
            ExceptionType::PrefetchAbort(_) => 0x0C,
            ExceptionType::DataAbort(_) => 0x10,
            ExceptionType::Irq => 0x18,
            ExceptionType::Fiq => 0x1C,
            ExceptionType::Breakpoint(_) => 0x0C, // Uses prefetch abort vector
        }
    }

    /// Get the mode to enter for this exception.
    pub fn target_mode(&self) -> ProcessorMode {
        match self {
            ExceptionType::HypervisorTrap { .. } | ExceptionType::HypervisorCall(_) => {
                ProcessorMode::Hyp
            }
            ExceptionType::Reset | ExceptionType::SupervisorCall(_) => ProcessorMode::Supervisor,
            ExceptionType::UndefinedInstruction | ExceptionType::FloatingPoint(_) => {
                ProcessorMode::Undefined
            }
            ExceptionType::PrefetchAbort(_) | ExceptionType::Breakpoint(_) => ProcessorMode::Abort,
            ExceptionType::DataAbort(_) => ProcessorMode::Abort,
            ExceptionType::Irq => ProcessorMode::Irq,
            ExceptionType::Fiq => ProcessorMode::Fiq,
        }
    }
}

/// Exclusive monitor state for LDREX/STREX.
#[derive(Clone, Debug, Default)]
pub struct ExclusiveMonitor {
    /// Address being monitored (None if not monitoring).
    pub address: Option<u32>,
    /// Size of the monitored region (1, 2, 4, or 8 bytes).
    pub size: u8,
}

/// Decoded exclusive access for an enclosing PE's physical monitor bridge.
#[derive(Clone, Copy, Debug)]
pub struct ExclusiveAccess {
    pub address: u32,
    pub size: u8,
    pub status: Option<usize>,
    pub value: u64,
}

impl ExclusiveMonitor {
    pub fn new() -> Self {
        ExclusiveMonitor {
            address: None,
            size: 0,
        }
    }

    /// Mark an address as exclusive.
    pub fn mark_exclusive(&mut self, addr: u32, size: u8) {
        self.address = Some(addr);
        self.size = size;
    }

    /// Check if address is still exclusive and clear the monitor.
    pub fn check_and_clear(&mut self, addr: u32, size: u8) -> bool {
        if self.address == Some(addr) && self.size == size {
            self.address = None;
            true
        } else {
            self.address = None;
            false
        }
    }

    /// Clear the exclusive monitor.
    pub fn clear(&mut self) {
        self.address = None;
    }
}

/// Coprocessor interface for MRC/MCR instructions.
pub trait Coprocessor {
    /// Read from coprocessor register.
    fn read(&self, crn: u8, crm: u8, opc1: u8, opc2: u8) -> Option<u32>;
    /// Write to coprocessor register.
    fn write(&mut self, crn: u8, crm: u8, opc1: u8, opc2: u8, value: u32) -> bool;
}

/// Null coprocessor (returns all zeros, ignores writes).
pub struct NullCoprocessor;

impl Coprocessor for NullCoprocessor {
    fn read(&self, _crn: u8, _crm: u8, _opc1: u8, _opc2: u8) -> Option<u32> {
        Some(0)
    }
    fn write(&mut self, _crn: u8, _crm: u8, _opc1: u8, _opc2: u8, _value: u32) -> bool {
        true
    }
}

/// Instruction executor that ties together CPU state, memory, and decoded instructions.
pub struct Executor<'a, M: ArmMemory> {
    pub cpu: &'a mut Armv7Cpu,
    pub mem: Logged<'a, M>,
    /// Exclusive monitor for LDREX/STREX.
    pub exclusive_monitor: ExclusiveMonitor,
    /// Vector base address register (VBAR).
    pub vbar: u32,
}

// =============================================================================
// Tests
// =============================================================================

mod fp_register;

mod fp_access;
mod fp_system;
pub(crate) use fp_system::{transfer_trap, trap_condition};

mod short_vectors;
