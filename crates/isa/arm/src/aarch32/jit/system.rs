//! Execution of the instructions of a region that native code leaves to the
//! runtime.
//!
//! These instructions change the mode, the status or a system register, have
//! UNPREDICTABLE operands, or access memory in a way that native code does not.
//! Their effects are in the CPU and in RAM, so no device has to see them at
//! their exact time. The owner of the CPU executes them from their decoding
//! with [`execute`] and counts them with the native instructions around them.

use crate::aarch32::cpu::{ArmMemory, Armv7Cpu, MemoryError};
use crate::aarch32::execute::instructions::{
    ExceptionType, ExclusiveMonitor, ExecResult, Executor, thumb_restores_cpsr,
};
use rax_model_arm::decoder::{DecodedInsn, Mnemonic};

/// What became of an instruction in [`execute`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[must_use]
pub enum Outcome {
    /// It is done.
    Complete,
    /// It is done and has called the owner of the CPU, which ends the run.
    Ended,
    /// The core does not have the instruction, or not in its current state.
    Undefined,
    /// Something else keeps it from completing, for example an access that
    /// faults.
    Incomplete,
}

/// Executes the instruction at the PC, whose decoding is `insn`, and moves
/// the PC behind it or to the vector of the exception that the instruction
/// is there to take.
///
/// If the instruction does not complete, the registers and the monitor are
/// unchanged. A step of the owner of the CPU then runs it again and raises the
/// exception.
pub fn execute<M: ArmMemory>(
    cpu: &mut Armv7Cpu,
    memory: &mut M,
    monitor: &mut ExclusiveMonitor,
    insn: &DecodedInsn,
) -> Outcome {
    let pc = cpu.regs[15];
    let advances_it = cpu.cpsr.t && cpu.cpsr.in_it_block();
    let registers = (cpu.regs, cpu.cpsr.clone());
    let vbar = cpu.cp15.sctlr.vector_base();
    let mut executor = Executor::with_vbar(cpu, memory, vbar);
    executor.exclusive_monitor = monitor.clone();
    let result = executor.execute(insn);
    // An exception return whose condition fails does not branch.
    let restores_it = matches!(result, ExecResult::Branch(_)) && thumb_restores_cpsr(insn);
    let outcome = match result {
        ExecResult::Continue => {
            executor.cpu.regs[15] = pc.wrapping_add(u32::from(insn.size));
            Outcome::Complete
        }
        ExecResult::Branch(target) => {
            // RFE has loaded CPSR.T and leaves the alignment to the PC.
            let mask = u32::from(insn.mnemonic == Mnemonic::RFE);
            executor.cpu.regs[15] = target & !mask;
            Outcome::Complete
        }
        ExecResult::Exception(
            exception @ (ExceptionType::SupervisorCall(_)
            | ExceptionType::HypervisorCall(_)
            | ExceptionType::Breakpoint(_)),
        ) => {
            // The entry computes the return address from the PC, and it has
            // saved and ended the state of an IT block.
            executor.take_exception(exception);
            *monitor = executor.exclusive_monitor.clone();
            return Outcome::Complete;
        }
        ExecResult::Undefined | ExecResult::Exception(ExceptionType::UndefinedInstruction) => {
            Outcome::Undefined
        }
        _ => Outcome::Incomplete,
    };
    if outcome != Outcome::Complete {
        (cpu.regs, cpu.cpsr) = registers;
        return outcome;
    }
    *monitor = executor.exclusive_monitor.clone();
    if advances_it && !restores_it {
        cpu.cpsr.advance_it_state();
    }
    outcome
}

/// Why a load or store did not complete.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum NoTransfer {
    /// An access failed. The CPU takes a data abort.
    Fault(MemoryError),
    /// The core does not have the instruction with these operands.
    Undefined,
}

/// Executes the load or store at the PC, whose decoding is `insn`, and moves
/// the PC behind it or to where it branches. The core has the instruction in
/// its current state.
///
/// The accesses, their order and the monitor are those of the interpreter.
/// Accesses before one that fails have happened, and registers of a list that
/// they loaded have changed, but not the base.
pub fn transfer<M: ArmMemory>(
    cpu: &mut Armv7Cpu,
    memory: &mut M,
    monitor: &mut ExclusiveMonitor,
    insn: &DecodedInsn,
) -> Result<(), NoTransfer> {
    let pc = cpu.regs[15];
    let advances_it = cpu.cpsr.t && cpu.cpsr.in_it_block();
    let vbar = cpu.cp15.sctlr.vector_base();
    let mut executor = Executor::with_vbar(cpu, memory, vbar);
    std::mem::swap(&mut executor.exclusive_monitor, monitor);
    let result = executor.execute_transfer(insn);
    std::mem::swap(&mut executor.exclusive_monitor, monitor);
    match result {
        // STREX with the PC as its status register is UNPREDICTABLE and does
        // not branch.
        ExecResult::Continue => cpu.regs[15] = pc.wrapping_add(u32::from(insn.size)),
        ExecResult::Branch(target) => {
            let mask = u32::from(insn.mnemonic == Mnemonic::RFE);
            cpu.regs[15] = target & !mask;
        }
        ExecResult::MemoryFault(error) => return Err(NoTransfer::Fault(error)),
        _ => return Err(NoTransfer::Undefined),
    }
    if advances_it && !thumb_restores_cpsr(insn) {
        cpu.cpsr.advance_it_state();
    }
    Ok(())
}

/// Moves the PC and the state of an IT block behind the instruction at the PC,
/// whose decoding is `insn` and which does not branch.
pub fn pass(cpu: &mut Armv7Cpu, insn: &DecodedInsn) {
    cpu.regs[15] = cpu.regs[15].wrapping_add(u32::from(insn.size));
    if cpu.cpsr.t && cpu.cpsr.in_it_block() {
        cpu.cpsr.advance_it_state();
    }
}

/// Whether the instruction changes nothing but core registers and condition
/// flags, so that native code can go on after it without another look at the
/// CPU.
#[cfg(all(
    feature = "smir-jit",
    any(target_arch = "aarch64", target_arch = "x86_64")
))]
pub(super) fn only_reads_state(insn: &DecodedInsn) -> bool {
    match insn.mnemonic {
        // MRC p14, 0, <Rt>, c1, c0, 0 takes a word from the debug channel.
        Mnemonic::MRC => insn.raw & 0x00ef_0f00 != 0x0001_0e00,
        mnemonic => matches!(mnemonic, Mnemonic::MRRC | Mnemonic::MRS | Mnemonic::VMRS),
    }
}
