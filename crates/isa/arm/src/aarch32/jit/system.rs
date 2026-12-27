//! Execution of the system instructions of a region.
//!
//! These instructions change the mode, the status or a system register. Their
//! effects are in the CPU and in RAM, so no device has to see them at their
//! exact time. The owner of the CPU executes them from their decoding with
//! [`execute`] and counts them with the native instructions around them.

use crate::aarch32::cpu::{ArmMemory, Armv7Cpu};
use crate::aarch32::execute::instructions::{
    ExceptionType, ExclusiveMonitor, ExecResult, Executor, thumb_restores_cpsr,
};
use rax_model_arm::decoder::{DecodedInsn, Mnemonic};

/// Executes the instruction at the PC, whose decoding is `insn`, and moves
/// the PC behind it or to the vector of the exception that the instruction
/// is there to take.
///
/// Returns `false` without a change of the registers if the instruction does
/// not complete, for example because an access faults. The interpreter then
/// runs it again and reports why.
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
    *monitor = executor.exclusive_monitor.clone();
    if !is_complete {
        (cpu.regs, cpu.cpsr) = registers;
        return false;
    }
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

/// The addresses of the first and the last byte that the instruction
/// accesses, if it accesses memory. They are at most 64 bytes apart.
#[cfg(all(
    feature = "smir-jit",
    any(target_arch = "aarch64", target_arch = "x86_64")
))]
pub(super) fn transfer_range(cpu: &mut Armv7Cpu, insn: &DecodedInsn) -> Option<[u32; 2]> {
    let base = cpu.regs[(insn.raw >> 16 & 15) as usize];
    let (base, words) = match insn.mnemonic {
        Mnemonic::RFE => (base, 2),
        Mnemonic::SRS => {
            let mode = (insn.raw & 0x1f) as u8;
            let mut memory = super::config::NoMemory;
            (Executor::new(cpu, &mut memory).banked_sp(mode), 2)
        }
        // LDM and STM with the S bit.
        _ if !insn.state.is_thumb() && insn.raw >> 25 & 7 == 0b100 => {
            (base, (insn.raw & 0xffff).count_ones())
        }
        _ => return None,
    };
    let bytes = words * 4;
    let (is_pre_indexed, goes_up, _) =
        Executor::<super::config::NoMemory>::return_transfer_indexing(insn);
    let first = match (is_pre_indexed, goes_up) {
        (false, true) => base,
        (true, true) => base.wrapping_add(4),
        (false, false) => base.wrapping_sub(bytes).wrapping_add(4),
        (true, false) => base.wrapping_sub(bytes),
    };
    Some([first, first.wrapping_add(bytes.max(1) - 1)])
}
