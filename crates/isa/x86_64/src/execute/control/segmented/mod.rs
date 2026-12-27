//! Far control transfers outside 64-bit mode: JMP, CALL, RET, IRET, task
//! switches and the software interrupts of virtual-8086 mode.
//!
//! In real mode and in virtual-8086 mode a selector is a paragraph number. In
//! protected mode and in compatibility mode it names a code segment, a call
//! gate, a task gate or a TSS.
//!
//! An instruction first reads its frame and its descriptors and checks them. Its
//! commit then writes memory and registers, so a fault leaves both unchanged. A
//! task switch is an exception: a fault of the segments of the new task occurs
//! in the new task.

mod stack;
mod task;
mod transfer;
mod virtual_8086;

pub(crate) use stack::{Frame, Stack};
pub(crate) use task::TaskSwitch;

use crate::cpu::X86_64Vcpu;
use crate::execute::system::{X86SystemDescriptorFault, x86_real_mode_segment};
use crate::privilege;
use rax_contracts::VcpuExit;
use rax_core::error::{Error, Result};
use rax_core::width::OpWidth;
use rax_state::snapshot::Segment;

use super::{X86FarCallLoadFault, X86FarJumpLoadFault, X86FarReturnLoadFault};

const EFER_LMA: u64 = 1 << 10;
/// L bit of a code descriptor. It is reserved outside IA-32e mode.
const LONG_CODE: u64 = 1 << 53;
/// S bit of a descriptor: a code or data segment.
const CODE_OR_DATA: u64 = 1 << 44;
const ACCESSED: u64 = 1 << 40;

const VECTOR_TS: u8 = 10;
const VECTOR_NP: u8 = 11;
const VECTOR_SS: u8 = 12;
const VECTOR_GP: u8 = 13;

/// Why a far transfer did not complete.
#[derive(Debug)]
pub(crate) enum TransferFault {
    Exception {
        vector: u8,
        error_code: u32,
    },
    /// A page fault, or an access that no part of the machine answers.
    Memory(Error),
}

impl TransferFault {
    pub(crate) fn general_protection(error_code: u32) -> Self {
        Self::exception(VECTOR_GP, error_code)
    }

    pub(crate) fn invalid_tss(error_code: u32) -> Self {
        Self::exception(VECTOR_TS, error_code)
    }

    pub(crate) fn not_present(error_code: u32) -> Self {
        Self::exception(VECTOR_NP, error_code)
    }

    pub(crate) fn stack(error_code: u32) -> Self {
        Self::exception(VECTOR_SS, error_code)
    }

    fn exception(vector: u8, error_code: u32) -> Self {
        Self::Exception { vector, error_code }
    }
}

impl From<Error> for TransferFault {
    fn from(error: Error) -> Self {
        match error {
            Error::GeneralProtection { error_code } => Self::general_protection(error_code as u32),
            error => Self::Memory(error),
        }
    }
}

impl From<X86SystemDescriptorFault> for TransferFault {
    fn from(fault: X86SystemDescriptorFault) -> Self {
        match fault {
            X86SystemDescriptorFault::GeneralProtection { error_code } => {
                Self::general_protection(error_code)
            }
            X86SystemDescriptorFault::SegmentNotPresent { error_code } => {
                Self::not_present(error_code)
            }
        }
    }
}

/// The interpreter asks for no native preflight, so it gets no such failure.
fn unexpected_deoptimization() -> TransferFault {
    TransferFault::Memory(Error::Emulator(
        "far transfer without a direct execution".into(),
    ))
}

impl From<X86FarJumpLoadFault> for TransferFault {
    fn from(fault: X86FarJumpLoadFault) -> Self {
        match fault {
            X86FarJumpLoadFault::Architectural(fault) => fault.into(),
            X86FarJumpLoadFault::StackSegment => Self::stack(0),
            X86FarJumpLoadFault::Memory(error) => error.into(),
            X86FarJumpLoadFault::NativeDeopt => unexpected_deoptimization(),
        }
    }
}

impl From<X86FarCallLoadFault> for TransferFault {
    fn from(fault: X86FarCallLoadFault) -> Self {
        match fault {
            X86FarCallLoadFault::Architectural(fault) => fault.into(),
            X86FarCallLoadFault::StackSegment { error_code } => Self::stack(error_code),
            X86FarCallLoadFault::InvalidTss { error_code } => Self::invalid_tss(error_code),
            X86FarCallLoadFault::Memory(error) => error.into(),
            X86FarCallLoadFault::NativeDeopt => unexpected_deoptimization(),
        }
    }
}

impl From<X86FarReturnLoadFault> for TransferFault {
    fn from(fault: X86FarReturnLoadFault) -> Self {
        match fault {
            X86FarReturnLoadFault::Architectural(fault) => fault.into(),
            X86FarReturnLoadFault::StackSegment { error_code } => Self::stack(error_code),
            X86FarReturnLoadFault::Memory(error) => error.into(),
            X86FarReturnLoadFault::NativeDeopt => unexpected_deoptimization(),
        }
    }
}

/// End an instruction that is a far transfer: deliver its exception.
pub(super) fn complete(
    vcpu: &mut X86_64Vcpu,
    result: std::result::Result<(), TransferFault>,
) -> Result<Option<VcpuExit>> {
    match result {
        Ok(()) => Ok(None),
        // The run loop delivers this one like that of a memory access.
        Err(TransferFault::Exception {
            vector: VECTOR_GP,
            error_code,
        }) => Err(Error::GeneralProtection {
            error_code: u64::from(error_code),
        }),
        Err(TransferFault::Exception { vector, error_code }) => {
            vcpu.inject_exception(vector, Some(u64::from(error_code)))?;
            Ok(None)
        }
        Err(TransferFault::Memory(error)) => Err(error),
    }
}

/// Width of an operand of `size` bytes outside 64-bit mode.
pub(super) fn operand_width(size: u8) -> OpWidth {
    if size == 2 {
        OpWidth::W16
    } else {
        OpWidth::W32
    }
}

/// A descriptor whose accessed bit a commit sets.
#[derive(Clone, Copy, Debug)]
pub(crate) struct DescriptorMark {
    address: u64,
    raw: u64,
}

impl DescriptorMark {
    pub(crate) fn new(address: u64, raw: u64) -> Self {
        Self { address, raw }
    }

    fn is_set(self) -> bool {
        self.raw & ACCESSED != 0
    }
}

/// A code segment and the offset of its next instruction, both valid.
#[derive(Debug)]
pub(crate) struct LoadedCode {
    pub(crate) segment: Segment,
    pub(crate) offset: u64,
    pub(crate) mark: DescriptorMark,
}

/// The stack of an inner privilege level.
#[derive(Debug)]
pub(crate) struct LoadedStack {
    pub(crate) stack: Stack,
    pub(crate) mark: DescriptorMark,
}

impl X86_64Vcpu {
    pub(crate) fn is_ia32e_mode(&self) -> bool {
        self.sregs.efer & EFER_LMA != 0
    }

    /// The descriptor that `selector` names, and its address.
    pub(crate) fn read_selected_descriptor(
        &mut self,
        selector: u16,
    ) -> std::result::Result<(u64, u64), TransferFault> {
        let address = self.far_jump_descriptor_address(selector, 8)?;
        let raw = self.mmu.read_u64_supervisor(address, &self.sregs)?;
        Ok((raw, address))
    }

    /// `raw` without the bits that are reserved in the current mode.
    pub(crate) fn code_descriptor_image(&self, raw: u64) -> u64 {
        if self.is_ia32e_mode() {
            raw
        } else {
            raw & !LONG_CODE
        }
    }

    pub(crate) fn preflight_descriptor_mark(&mut self, mark: DescriptorMark) -> Result<()> {
        if mark.is_set() {
            return Ok(());
        }
        let supervisor = privilege::supervisor(&self.sregs);
        self.mmu.preflight_write_range(mark.address, 8, &supervisor)
    }

    pub(crate) fn set_descriptor_mark(&mut self, mark: DescriptorMark) -> Result<()> {
        if mark.is_set() {
            return Ok(());
        }
        self.mmu
            .write_u64_supervisor(mark.address, mark.raw | ACCESSED, &self.sregs)
    }

    /// Continue at `selector`:`offset` in real mode or in virtual-8086 mode.
    fn enter_real_mode_code(
        &mut self,
        selector: u16,
        offset: u64,
    ) -> std::result::Result<(), TransferFault> {
        let segment = x86_real_mode_segment(selector, self.in_virtual_8086_mode());
        if offset > u64::from(segment.limit) {
            return Err(TransferFault::general_protection(0));
        }
        self.sregs.cs = segment;
        self.regs.rip = offset;
        Ok(())
    }
}

#[cfg(test)]
mod task_tests;
#[cfg(test)]
mod tests;
#[cfg(test)]
mod virtual_8086_tests;
