//! Execution of the instructions of a region that native code leaves to the
//! runtime.
//!
//! These instructions change the mode, the status or a system register, have
//! UNPREDICTABLE operands, or access memory in a way that native code does not.
//! Their effects are in the CPU and in RAM, so no device has to see them at
//! their exact time. The owner of the CPU executes them from their decoding
//! with [`execute`] and counts them with the native instructions around them.

use crate::aarch32::cpu::{ArmMemory, Armv7Cpu};
use crate::aarch32::execute::instructions::{
    ExceptionType, ExclusiveMonitor, ExecResult, Executor, thumb_restores_cpsr,
};
use rax_model_arm::decoder::{DecodedInsn, Mnemonic};

/// Executes the instruction at the PC, whose decoding is `insn`, and moves
/// the PC behind it or to the vector of the exception that the instruction
/// is there to take.
///
/// Returns `false` without a change of the registers and of the monitor if the
/// instruction does not complete, for example because an access faults. The
/// interpreter then runs it again and reports why.
pub fn execute<M: ArmMemory>(
    cpu: &mut Armv7Cpu,
    memory: &mut M,
    monitor: &mut ExclusiveMonitor,
    insn: &DecodedInsn,
) -> bool {
    let pc = cpu.regs[15];
    let advances_it = cpu.cpsr.t && cpu.cpsr.in_it_block();
    let registers = (cpu.regs, cpu.cpsr.clone());
    let vbar = cpu.cp15.sctlr.vector_base();
    let mut executor = Executor::with_vbar(cpu, memory, vbar);
    executor.exclusive_monitor = monitor.clone();
    let result = executor.execute(insn);
    let is_complete = match result {
        ExecResult::Continue => {
            executor.cpu.regs[15] = pc.wrapping_add(u32::from(insn.size));
            true
        }
        ExecResult::Branch(target) => {
            // RFE has loaded CPSR.T and leaves the alignment to the PC.
            let mask = u32::from(insn.mnemonic == Mnemonic::RFE);
            executor.cpu.regs[15] = target & !mask;
            true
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
            return true;
        }
        _ => false,
    };
    if !is_complete {
        (cpu.regs, cpu.cpsr) = registers;
        return false;
    }
    *monitor = executor.exclusive_monitor.clone();
    if advances_it && !thumb_restores_cpsr(insn) {
        cpu.cpsr.advance_it_state();
    }
    true
}

/// Whether the instruction changes nothing but core registers and condition
/// flags, so that native code can go on after it without another look at the
/// CPU.
#[cfg(all(
    feature = "smir-jit",
    any(target_arch = "aarch64", target_arch = "x86_64")
))]
pub(super) fn only_reads_state(insn: &DecodedInsn) -> bool {
    matches!(
        insn.mnemonic,
        Mnemonic::MRC | Mnemonic::MRRC | Mnemonic::MRS | Mnemonic::VMRS
    )
}
