//! Instructions that the runtime completes for native code, decoded when their
//! region is compiled.
//!
//! Native code passes one of them to its callout, which executes the function of
//! the instruction with the operands without fetching and decoding it again.
//! This is as correct as native code itself: the region ends or is dropped when
//! its code or mode changes.

use std::cell::RefCell;

use rax_contracts::VcpuExit;
use rax_core::error::Result;

use crate::cpu::operation::Operation;
use crate::cpu::{DecodeCacheEntry, MAX_INSN_LEN, X86_64Vcpu};

/// What an instruction concerns besides general-purpose registers, flags,
/// memory and address translations.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Scope {
    /// Nothing that native code keeps in registers or relies on.
    General,
    /// Vector, mask, MMX and x87 registers, MXCSR and PKRU.
    Extended,
    /// Segments, control registers, privilege and the state of the system, but
    /// no register of [`Self::Extended`].
    Environment,
    /// Any state of the CPU.
    Everything,
}

/// Instruction that native code hands to the runtime.
#[derive(Debug)]
pub(in crate::cpu) struct DecodedCall {
    guest_pc: u64,
    instruction: Instruction,
}

#[derive(Debug)]
enum Instruction {
    /// An operation and the length of the instruction in bytes.
    Operation(Operation, u64),
    /// The handler of the interpreter, which decodes the operands.
    Handler(Box<DecodeCacheEntry>),
}

impl DecodedCall {
    fn new(cpu: &X86_64Vcpu, entry: DecodeCacheEntry) -> Self {
        Self {
            guest_pc: entry.rip,
            instruction: match Operation::decode(cpu, &entry) {
                Some((operation, length)) => Instruction::Operation(operation, length),
                None => Instruction::Handler(Box::new(entry)),
            },
        }
    }

    /// Execute the instruction like [`X86_64Vcpu::step`]. RIP is at it, and
    /// nothing has changed the code or the mode since it was decoded.
    pub(super) fn step(&self, cpu: &mut X86_64Vcpu) -> Result<Option<VcpuExit>> {
        match &self.instruction {
            Instruction::Operation(operation, length) => cpu.step_operation(operation, *length),
            Instruction::Handler(entry) => cpu.step_decoded(entry),
        }
    }

    pub(super) fn scope(&self) -> Scope {
        match &self.instruction {
            Instruction::Operation(operation, _) => operation.scope(),
            Instruction::Handler(_) => Scope::Everything,
        }
    }
}

impl Operation {
    fn scope(&self) -> Scope {
        match self {
            // INTO is with the instructions that take the guest elsewhere.
            Self::Input { .. }
            | Self::Output { .. }
            | Self::StringInput(_)
            | Self::StringOutput(_)
            | Self::StoreSystemSelector { .. }
            | Self::VerifySelector { .. }
            | Self::QuerySelector { .. }
            | Self::StoreDescriptorTable { .. }
            | Self::AdjustPrivilegeLevel { .. }
            | Self::StoreStatusWord { .. }
            | Self::ReadControl { .. }
            | Self::ReadDebug { .. }
            | Self::InvalidatePage(_)
            | Self::InvalidateProcessContext { .. }
            | Self::MaintainCaches
            | Self::FlushCacheLine(_)
            | Self::MonitorAddress(_)
            | Self::WaitForDeadline { .. }
            | Self::Serialize
            | Self::EndTransaction
            | Self::ReadTimeStamp { .. }
            | Self::ReadPerformanceCounter
            | Self::Identify
            | Self::ReadModelSpecific
            | Self::ReadRandom { .. }
            | Self::EnterFrame(_)
            | Self::CheckBounds { .. } => Scope::General,
            // XGETBV can report which components are in use.
            Self::TransferState { .. } | Self::X87 { .. } | Self::ReadExtendedControl => {
                Scope::Extended
            }
            Self::MoveToSegment { .. }
            | Self::LoadFarPointer { .. }
            | Self::PopSegment { .. }
            | Self::LoadSystemSelector { .. }
            | Self::LoadDescriptorTable { .. }
            | Self::LoadStatusWord { .. }
            | Self::ClearTaskSwitched
            | Self::WriteControl { .. }
            | Self::WriteDebug { .. }
            | Self::WriteExtendedControl
            | Self::WriteModelSpecific
            | Self::TransferFar { .. }
            | Self::ReturnFar { .. }
            | Self::ReturnFromInterrupt { .. }
            | Self::Interrupt { .. }
            | Self::Breakpoint
            | Self::DebugTrap
            | Self::InterruptOnOverflow
            | Self::SystemCall
            | Self::SystemReturn { .. }
            | Self::SystemEnter
            | Self::SystemExit { .. } => Scope::Environment,
        }
    }
}

#[cfg(test)]
impl super::JitRegion {
    /// Whether the instruction at `pc` runs in the handler of the interpreter.
    pub(in crate::cpu::jit) fn runs_handler_at(&self, pc: u64) -> bool {
        let runs_handler = |call: &DecodedCall| matches!(call.instruction, Instruction::Handler(_));
        self._decoded_calls
            .iter()
            .any(|call| call.guest_pc == pc && runs_handler(call))
    }
}

/// The decoded instructions of a region under construction.
pub(super) struct Decoder<'a> {
    cpu: &'a X86_64Vcpu,
    /// Guest PC of the first one of `bytes`.
    entry: u64,
    bytes: &'a [u8],
    // Native code has the addresses of the elements.
    calls: RefCell<Vec<Box<DecodedCall>>>,
}

impl<'a> Decoder<'a> {
    pub(super) fn new(cpu: &'a X86_64Vcpu, entry: u64, bytes: &'a [u8]) -> Self {
        Self {
            cpu,
            entry,
            bytes,
            calls: RefCell::default(),
        }
    }

    /// Address of the [`DecodedCall`] for the instruction at `guest_pc`, or
    /// `None` if only the interpreter can fetch it: the end of the window may
    /// hide a part of the instruction.
    pub(super) fn address(&self, guest_pc: u64) -> Option<u64> {
        let mut calls = self.calls.borrow_mut();
        let known = calls.iter().position(|call| call.guest_pc == guest_pc);
        let index = match known {
            Some(index) => index,
            None => {
                let instruction = self.decode(guest_pc)?;
                calls.push(Box::new(DecodedCall::new(self.cpu, instruction)));
                calls.len() - 1
            }
        };
        Some(&raw const *calls[index] as u64)
    }

    fn decode(&self, guest_pc: u64) -> Option<DecodeCacheEntry> {
        let offset = usize::try_from(guest_pc.checked_sub(self.entry)?).ok()?;
        let bytes = self.bytes.get(offset..)?;
        if bytes.len() < MAX_INSN_LEN {
            return None;
        }
        self.cpu.decode_ahead(guest_pc, bytes)
    }

    /// Whether the chain executes the instruction at `guest_pc` behind a region
    /// that ends in front of it.
    #[cfg(all(test, target_arch = "x86_64"))]
    pub(super) fn runs_between_regions(&self, guest_pc: u64) -> bool {
        self.decode(guest_pc)
            .and_then(|instruction| Operation::decode(self.cpu, &instruction))
            .is_some_and(|(operation, _)| operation.runs_between_regions())
    }

    /// The instructions, which must live as long as the code of the region.
    pub(super) fn into_calls(self) -> Vec<Box<DecodedCall>> {
        self.calls.into_inner()
    }
}
