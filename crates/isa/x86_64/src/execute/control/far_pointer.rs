//! Far JMP and CALL through a pointer in the instruction or in memory.

use rax_contracts::VcpuExit;
use rax_core::error::{Error, Result};
use rax_core::width::OpWidth;

use super::segmented::{complete, operand_width};
use super::{X86FarCallLoadFault, X86FarJumpLoadFault};
use crate::cpu::{InsnContext, X86_64Vcpu};
use crate::decode::{MemoryOperand, Operand};
use crate::execute::system::deliver_descriptor_fault;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum FarTransfer {
    Jump,
    Call,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum FarPointer {
    Immediate { selector: u16, offset: u64 },
    Memory(MemoryOperand),
}

impl FarPointer {
    /// The pointer behind the opcodes 9A and EA.
    pub(crate) fn parse_immediate(ctx: &mut InsnContext) -> Result<Self> {
        let offset = match ctx.op_size {
            2 => u64::from(ctx.consume_u16()?),
            _ => u64::from(ctx.consume_u32()?),
        };
        let selector = ctx.consume_u16()?;
        Ok(Self::Immediate { selector, offset })
    }
}

/// Width of the offset in a far pointer of 64-bit code.
pub(super) fn long_mode_width(size: u8) -> Result<OpWidth> {
    match size {
        2 => Ok(OpWidth::W16),
        4 => Ok(OpWidth::W32),
        8 => Ok(OpWidth::W64),
        _ => Err(Error::Emulator(format!(
            "invalid operand size of a far transfer: {size}"
        ))),
    }
}

/// Far JMP or CALL with an offset of `offset_size` bytes. `length` is that of the
/// instruction.
#[cold]
#[inline(never)]
pub(crate) fn transfer_far(
    vcpu: &mut X86_64Vcpu,
    transfer: FarTransfer,
    pointer: &FarPointer,
    offset_size: u8,
    length: u64,
) -> Result<Option<VcpuExit>> {
    let next_rip = vcpu.regs.rip.wrapping_add(length);
    let (selector, offset) = match pointer {
        FarPointer::Immediate { .. } if vcpu.sregs.cs.l => {
            return vcpu.inject_undefined_instruction();
        }
        FarPointer::Immediate { selector, offset } => (*selector, *offset),
        FarPointer::Memory(operand) => {
            let address = operand.linear_address(vcpu);
            if vcpu.sregs.cs.l && vcpu.is_ia32e_mode() {
                let is_stack = operand.is_in_stack_segment();
                let width = long_mode_width(offset_size)?;
                return transfer_long_mode(vcpu, transfer, address, is_stack, width, next_rip);
            }
            read_far_pointer(vcpu, address, offset_size)?
        }
    };
    let width = operand_width(offset_size);
    let result = match transfer {
        FarTransfer::Jump => vcpu.jump_far_segmented(selector, offset, width, next_rip),
        FarTransfer::Call => vcpu.call_far_segmented(selector, offset, width, next_rip),
    };
    complete(vcpu, result)
}

/// Far JMP or CALL of 64-bit code through the pointer at `address`.
fn transfer_long_mode(
    vcpu: &mut X86_64Vcpu,
    transfer: FarTransfer,
    address: u64,
    is_stack: bool,
    width: OpWidth,
    next_rip: u64,
) -> Result<Option<VcpuExit>> {
    let delivery = match transfer {
        FarTransfer::Jump => match vcpu.jump_far_long_mode(address, width, is_stack, false) {
            Ok(()) => Ok(()),
            Err(X86FarJumpLoadFault::Architectural(fault)) => deliver_descriptor_fault(vcpu, fault),
            Err(X86FarJumpLoadFault::StackSegment) => vcpu.inject_exception(12, Some(0)),
            Err(X86FarJumpLoadFault::Memory(error)) => Err(error),
            Err(X86FarJumpLoadFault::NativeDeopt) => {
                unreachable!("direct long-mode far JMP does not request native preflight")
            }
        },
        FarTransfer::Call => {
            match vcpu.call_far_long_mode(address, width, is_stack, next_rip, false) {
                Ok(()) => Ok(()),
                Err(X86FarCallLoadFault::Architectural(fault)) => {
                    deliver_descriptor_fault(vcpu, fault)
                }
                Err(X86FarCallLoadFault::StackSegment { error_code }) => {
                    vcpu.inject_exception(12, Some(u64::from(error_code)))
                }
                Err(X86FarCallLoadFault::InvalidTss { error_code }) => {
                    vcpu.inject_exception(10, Some(u64::from(error_code)))
                }
                Err(X86FarCallLoadFault::Memory(error)) => Err(error),
                Err(X86FarCallLoadFault::NativeDeopt) => {
                    unreachable!("direct long-mode far CALL does not request native preflight")
                }
            }
        }
    };
    delivery.map(|()| None)
}

/// Read the far pointer at the linear address `address` outside 64-bit mode.
fn read_far_pointer(vcpu: &mut X86_64Vcpu, address: u64, offset_size: u8) -> Result<(u16, u64)> {
    let offset = vcpu.read_mem(address, offset_size)?;
    let selector_address = vcpu.segment_linear(address, u64::from(offset_size));
    let selector = vcpu.read_mem(selector_address, 2)? as u16;
    Ok((selector, offset))
}

/// Far JMP or CALL with a pointer in the instruction (EA and 9A).
fn transfer_immediate(
    vcpu: &mut X86_64Vcpu,
    ctx: &mut InsnContext,
    transfer: FarTransfer,
) -> Result<Option<VcpuExit>> {
    if vcpu.sregs.cs.l {
        return vcpu.inject_undefined_instruction();
    }
    let pointer = FarPointer::parse_immediate(ctx)?;
    transfer_far(vcpu, transfer, &pointer, ctx.op_size, ctx.cursor as u64)
}

/// Far JMP or CALL with a pointer in memory (FF /5 and FF /3). The cursor is at
/// the ModRM byte.
pub(super) fn transfer_indirect(
    vcpu: &mut X86_64Vcpu,
    ctx: &mut InsnContext,
    transfer: FarTransfer,
) -> Result<Option<VcpuExit>> {
    let (_, Operand::Memory(operand)) = ctx.parse_modrm(vcpu)? else {
        return vcpu.inject_undefined_instruction();
    };
    let pointer = FarPointer::Memory(operand);
    transfer_far(vcpu, transfer, &pointer, ctx.op_size, ctx.cursor as u64)
}

/// JMP FAR ptr16:16/ptr16:32 (0xEA)
pub fn jmp_far_ptr(vcpu: &mut X86_64Vcpu, ctx: &mut InsnContext) -> Result<Option<VcpuExit>> {
    transfer_immediate(vcpu, ctx, FarTransfer::Jump)
}

/// CALL FAR ptr16:16/ptr16:32 (0x9A)
pub fn call_far_ptr(vcpu: &mut X86_64Vcpu, ctx: &mut InsnContext) -> Result<Option<VcpuExit>> {
    transfer_immediate(vcpu, ctx, FarTransfer::Call)
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use vm_memory::{GuestAddress, GuestMemoryMmap};

    use crate::cpu::{MAX_INSN_LEN, X86_64Vcpu};
    use crate::decode::Decoder;

    #[test]
    fn long_mode_has_no_immediate_far_pointer() {
        const RIP: u64 = 0xFFFF_FFFF_8124_9EE0;
        let instructions: [&[u8]; 4] = [
            &[0xEA, 0x00, 0x00, 0x00, 0x00, 0x08, 0x00],
            &[0x66, 0xEA, 0x00, 0x00, 0x08, 0x00],
            &[0x9A, 0x00, 0x00, 0x00, 0x00, 0x08, 0x00],
            &[0x66, 0x9A, 0x00, 0x00, 0x08, 0x00],
        ];
        for instruction in instructions {
            let memory = GuestMemoryMmap::<()>::from_ranges(&[(GuestAddress(0), 0x10000)]).unwrap();
            let mut vcpu = X86_64Vcpu::new(0, Arc::new(memory));
            vcpu.regs.rip = RIP;
            vcpu.sregs.cs.l = true;
            let mut bytes = [0; MAX_INSN_LEN];
            bytes[..instruction.len()].copy_from_slice(instruction);
            let mut ctx = Decoder::decode_prefixes(bytes, instruction.len(), false, true).unwrap();
            let handler = match ctx.consume_u8().unwrap() {
                0xEA => super::jmp_far_ptr,
                _ => super::call_far_ptr,
            };

            let error = handler(&mut vcpu, &mut ctx).unwrap_err();

            assert!(format!("{error:?}").contains("IDT entry 6 not present"));
            assert_eq!(vcpu.regs.rip, RIP);
        }
    }
}
