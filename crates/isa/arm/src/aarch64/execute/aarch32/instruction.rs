//! Fetch, decoding and execution of one instruction on an AArch32 register view.

use super::{memory, preflight};
use crate::aarch32::cpu::Armv7Cpu;
use crate::aarch32::execute::instructions::{
    ExceptionType, ExecResult, Executor, thumb_restores_cpsr,
};
use crate::aarch64::cpu::AArch64Cpu;
use rax_model_arm::aarch64::aarch32_state;
use rax_model_arm::common::cpu::{AccessType, ArmError, CpuExit, MemoryFaultInfo, MemoryFaultType};
use rax_model_arm::common::isa::ExecutionState;
use rax_model_arm::decoder::{DecodedInsn, Decoder, Mnemonic, ThumbDecoder};
use std::sync::atomic::Ordering;

/// The bytes of an instruction in the order of the memory.
#[derive(Clone, Copy, Debug)]
pub(super) struct InstructionBytes {
    bytes: [u8; 4],
    size: usize,
    thumb: bool,
}

impl InstructionBytes {
    pub(super) fn as_slice(&self) -> &[u8] {
        &self.bytes[..self.size]
    }

    /// The instruction as [`DecodedInsn::raw`] has it: the first halfword of a
    /// 32-bit T32 instruction is the upper one.
    fn raw(&self) -> u32 {
        let [first, second] = [[0, 1], [2, 3]]
            .map(|indices| u16::from_le_bytes(indices.map(|index| self.bytes[index])));
        match (self.thumb, self.size) {
            (true, 2) => u32::from(first),
            (true, _) => u32::from(first) << 16 | u32::from(second),
            (false, _) => u32::from_le_bytes(self.bytes),
        }
    }

    pub(super) fn decode(&self) -> Result<DecodedInsn, ArmError> {
        let raw = self.raw();
        let state = if self.thumb {
            ExecutionState::Thumb
        } else {
            ExecutionState::Arm
        };
        let decoded = Decoder::new(state)
            .decode(self.as_slice())
            .map_err(|_| ArmError::UndefinedInstruction(raw))?;
        if AArch64Cpu::lacks_aarch32_instruction(&decoded) {
            return Err(ArmError::UndefinedInstruction(raw));
        }
        Ok(decoded)
    }
}

/// What an instruction has changed that did not complete.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum PartialEffect {
    None,
    /// The registers that a load or store of several ones has reached, which the
    /// architecture permits.
    Registers,
    /// Status of the arithmetic whose exception is not enabled.
    FpStatus,
    /// As [`Self::FpStatus`], and FPEXC describes the exception.
    FpException,
}

/// An instruction that did not complete. The PC and the IT state are those before
/// it.
#[derive(Debug)]
struct Failure {
    error: ArmError,
    effect: PartialEffect,
}

impl From<ArmError> for Failure {
    fn from(error: ArmError) -> Self {
        Self {
            error,
            effect: PartialEffect::None,
        }
    }
}

impl AArch64Cpu {
    /// Whether this PE does not have the instruction `insn`, which other ones have.
    /// SWP and SWPB are optional in Armv8.
    pub(in crate::aarch64) fn lacks_aarch32_instruction(insn: &DecodedInsn) -> bool {
        insn.mnemonic == Mnemonic::SWP
    }

    /// Fetch and decode the instruction at `pc`.
    #[cfg(all(
        feature = "smir-jit",
        any(target_arch = "aarch64", target_arch = "x86_64")
    ))]
    pub(in crate::aarch64) fn decode_aarch32_instruction(
        &mut self,
        pc: u32,
        thumb: bool,
    ) -> Result<DecodedInsn, ArmError> {
        self.last_instruction_size = if thumb { 2 } else { 4 };
        self.fetch_aarch32_instruction(pc, thumb)?.decode()
    }

    /// Fetch the instruction at `pc`.
    pub(super) fn fetch_aarch32_instruction(
        &mut self,
        pc: u32,
        thumb: bool,
    ) -> Result<InstructionBytes, ArmError> {
        if pc & if thumb { 1 } else { 3 } != 0 {
            return Err(ArmError::MemoryError(MemoryFaultInfo {
                address: u64::from(pc),
                access: AccessType::InstructionFetch,
                fault_type: MemoryFaultType::Alignment,
                stage2: false,
            }));
        }
        let mut bytes = [0; 4];
        let mut size = 4;
        if thumb {
            let first = self.fetch_aarch32_halfword(pc)?;
            bytes[..2].copy_from_slice(&first);
            if ThumbDecoder::is_32bit_instruction(u16::from_le_bytes(first)) {
                let second = self.fetch_aarch32_halfword(pc.wrapping_add(2))?;
                bytes[2..].copy_from_slice(&second);
            } else {
                size = 2;
            }
        } else {
            bytes = self.fetch_aarch32_word(pc)?.to_le_bytes();
        }
        self.last_instruction_size = size as u8;
        Ok(InstructionBytes { bytes, size, thumb })
    }

    fn fetch_aarch32_word(&self, address: u32) -> Result<u32, ArmError> {
        #[cfg(all(
            feature = "smir-jit",
            any(target_arch = "aarch64", target_arch = "x86_64")
        ))]
        if let Some(word) = self.tlb_fetch(u64::from(address)) {
            return Ok(word);
        }
        self.read_instruction_word(u64::from(address))
    }

    fn fetch_aarch32_halfword(&self, address: u32) -> Result<[u8; 2], ArmError> {
        let va = u64::from(address);
        #[cfg(all(
            feature = "smir-jit",
            any(target_arch = "aarch64", target_arch = "x86_64")
        ))]
        if let Some(halfword) = self.tlb_fetch_halfword(va) {
            return Ok(halfword.to_le_bytes());
        }
        let pa = self.translate_address(va, false, true)?;
        let mut bytes = [0; 2];
        self.memory.fetch(pa, &mut bytes).map_err(|error| {
            self.physical_memory_error(error, va, pa, 2, AccessType::InstructionFetch)
        })?;
        Ok(bytes)
    }

    /// Forget what the last instruction has left for its exception.
    pub(in crate::aarch64) fn begin_aarch32_instruction(&mut self) {
        self.tbi_tag.store(0, Ordering::Relaxed);
        self.last_fault_level.store(0, Ordering::Relaxed);
    }

    /// Execute `insn`, which `state` has at its PC, once, and commit the result to
    /// the registers of this CPU.
    pub(super) fn execute_aarch32_once(
        &mut self,
        mut state: Armv7Cpu,
        insn: &DecodedInsn,
        honor_wait_controls: bool,
    ) -> Result<CpuExit, ArmError> {
        let failure = match self.execute_aarch32_on(&mut state, insn, honor_wait_controls) {
            Ok(exit) => {
                self.commit_aarch32_register_state(&mut state)?;
                return Ok(exit);
            }
            Err(failure) => failure,
        };
        match failure.effect {
            PartialEffect::None => {}
            PartialEffect::Registers => self.commit_aarch32_register_state(&mut state)?,
            PartialEffect::FpStatus => self.commit_aarch32_fpscr(&state),
            PartialEffect::FpException => {
                self.commit_aarch32_fpscr(&state);
                self.commit_aarch32_fpexc(&state);
            }
        }
        Err(failure.error)
    }

    /// Execute `insn`, which `state` has at its PC, on a `state` that stays in use
    /// and has the registers of this CPU, whose own ones do not change.
    #[cfg(all(
        feature = "smir-jit",
        any(target_arch = "aarch64", target_arch = "x86_64")
    ))]
    pub(in crate::aarch64) fn execute_aarch32_in_place(
        &mut self,
        state: &mut Armv7Cpu,
        insn: &DecodedInsn,
    ) -> Result<CpuExit, ArmError> {
        let before = (state.regs, state.cpsr.clone(), state.vfp.clone());
        let failure = match self.execute_aarch32_on(state, insn, true) {
            Ok(exit) => return Ok(exit),
            Err(failure) => failure,
        };
        if failure.effect != PartialEffect::Registers {
            if failure.effect == PartialEffect::FpException {
                self.commit_aarch32_fpexc(state);
            }
            let status = state.vfp.fpscr;
            (state.regs, state.cpsr, state.vfp) = before;
            if failure.effect != PartialEffect::None {
                state.vfp.fpscr = status;
            }
        }
        Err(failure.error)
    }

    /// Execute `insn`, which `state` has at its PC. `HVC` and the exception return
    /// of Hyp mode are not for this function.
    ///
    /// The caller commits `state`, all of it after success. What it has to keep
    /// after a [`Failure`] is in the failure.
    fn execute_aarch32_on(
        &mut self,
        state: &mut Armv7Cpu,
        insn: &DecodedInsn,
        honor_wait_controls: bool,
    ) -> Result<CpuExit, Failure> {
        let undefined = || Failure::from(ArmError::UndefinedInstruction(insn.raw));
        let in_it = state.cpsr.t && state.cpsr.in_it_block();
        let next_pc = state.regs[15].wrapping_add(u32::from(insn.size));
        let mut monitor = std::mem::take(&mut self.aarch32_monitor);
        let (result, fault, status, executes) = {
            let is_big_endian = state.cpsr.e;
            let mut memory = memory::Aarch32Memory::new(self, is_big_endian);
            let mut executor = Executor::new(state, &mut memory);
            executor.exclusive_monitor = monitor;
            let executes = executor.condition_matches(insn);
            let admitted = if executes {
                executor.mem.0.admit(insn, executor.cpu)
            } else {
                Ok(None)
            };
            let handled = match admitted {
                Ok(handled) => handled,
                Err(error) => {
                    self.aarch32_monitor = std::mem::take(&mut executor.exclusive_monitor);
                    return Err(error.into());
                }
            };
            if executes && handled.is_none() {
                executor.mem.0.access = executor.exclusive_access(insn);
            }
            let result = handled.unwrap_or_else(|| executor.execute(insn));
            monitor = std::mem::take(&mut executor.exclusive_monitor);
            let memory_state = &mut *executor.mem.0;
            let status = memory_state
                .access
                .and_then(|access| access.status)
                .filter(|_| memory_state.exclusive_failed);
            memory_state.finish(
                &mut monitor,
                matches!(result, ExecResult::Continue),
                executes && insn.mnemonic == Mnemonic::CLREX,
            );
            (result, memory.fault.take(), status, executes)
        };
        self.aarch32_monitor = monitor;
        if let Some(status) = status {
            state.regs[status] = 1;
        }
        let exit = match result {
            ExecResult::Continue => {
                state.regs[15] = next_pc;
                CpuExit::Continue
            }
            ExecResult::Branch(target) => {
                if target & 1 != 0 {
                    state.cpsr.t = true;
                }
                state.regs[15] = target & !1;
                CpuExit::Continue
            }
            ExecResult::Exception(ExceptionType::SupervisorCall(immediate)) => {
                state.regs[15] = next_pc;
                CpuExit::Svc(immediate)
            }
            ExecResult::Exception(ExceptionType::Breakpoint(immediate)) => {
                return Err(ArmError::ArchitecturalException {
                    ec: 0x38,
                    iss: u32::from(immediate),
                    target_el: Some(self.pauth_controls().local_exception_target()),
                }
                .into());
            }
            ExecResult::FpAccessTrap {
                target_el,
                syndrome,
                ..
            } => {
                // FP computation can accrue unenabled status before the
                // synchronous exception; an access trap has no such effect.
                let effect = if syndrome >> 26 == 0x28 {
                    PartialEffect::FpStatus
                } else {
                    PartialEffect::None
                };
                return Err(Failure {
                    error: ArmError::ArchitecturalException {
                        ec: (syndrome >> 26) as u8,
                        iss: syndrome & 0x01ff_ffff,
                        target_el: Some(target_el),
                    },
                    effect,
                });
            }
            ExecResult::Halt => {
                let is_event = insn.mnemonic == Mnemonic::WFE;
                let exit = self.execute_wait_hint(is_event, honor_wait_controls)?;
                state.regs[15] = next_pc;
                exit
            }
            ExecResult::MemoryFault(error) => {
                // Preserve architecturally permitted partial register completion
                // of the existing AArch32 executor; PC and IT do not retire.
                let error = fault.unwrap_or_else(|| {
                    memory::architectural_error(error, preflight::data_access(insn.mnemonic))
                });
                return Err(Failure {
                    error,
                    effect: PartialEffect::Registers,
                });
            }
            ExecResult::Exception(ExceptionType::FloatingPoint(_)) => {
                // Local FP traps update FPEXC even when the fault came from
                // User mode. Preserve the faulting PC, IT state and operands.
                return Err(Failure {
                    error: ArmError::UndefinedInstruction(insn.raw),
                    effect: PartialEffect::FpException,
                });
            }
            ExecResult::Undefined | ExecResult::Exception(ExceptionType::UndefinedInstruction) => {
                return Err(undefined());
            }
            other => {
                return Err(
                    ArmError::Unimplemented(format!("AArch32 executor exit: {other:?}")).into(),
                );
            }
        };
        if in_it && (!executes || !thumb_restores_cpsr(insn)) {
            state.cpsr.advance_it_state();
        }
        let destination = aarch32_state::mode_el(state.cpsr.mode);
        if destination.is_none_or(|el| el > self.current_el) || state.cpsr.mode == 0x16 {
            return Err(undefined());
        }
        if executes && insn.mnemonic == Mnemonic::SEV {
            self.memory.send_event()?;
        }
        if executes && matches!(insn.mnemonic, Mnemonic::SEV | Mnemonic::SEVL) {
            self.set_event();
        }
        Ok(exit)
    }
}
