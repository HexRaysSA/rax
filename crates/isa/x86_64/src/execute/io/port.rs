//! Port I/O instructions: IN, OUT.

use rax_contracts::VcpuExit;
use rax_core::error::Result;

use crate::cpu::{InsnContext, X86_64Vcpu};

/// Port operand of IN and OUT.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Port {
    Immediate(u8),
    Dx,
}

impl Port {
    fn number(self, vcpu: &X86_64Vcpu) -> u16 {
        match self {
            Self::Immediate(port) => u16::from(port),
            Self::Dx => vcpu.regs.rdx as u16,
        }
    }
}

/// Size of the data register of an instruction with AX or EAX.
pub(crate) fn ax_eax_size(op_size: u8) -> u8 {
    if op_size == 2 { 2 } else { 4 }
}

/// IN with `size` bytes in AL, AX or EAX. `length` is that of the instruction.
/// The owner of the CPU completes the input.
pub(crate) fn port_input(
    vcpu: &mut X86_64Vcpu,
    port: Port,
    size: u8,
    length: u64,
) -> Result<Option<VcpuExit>> {
    let port = port.number(vcpu);
    vcpu.check_io_permission(port, size)?;
    vcpu.regs.rip += length;
    vcpu.set_io_pending_reg(port, size);
    Ok(Some(VcpuExit::IoIn { port, size }))
}

/// OUT with `size` bytes of AL, AX or EAX. `length` is that of the instruction.
pub(crate) fn port_output(
    vcpu: &mut X86_64Vcpu,
    port: Port,
    size: u8,
    length: u64,
) -> Result<Option<VcpuExit>> {
    let port = port.number(vcpu);
    vcpu.check_io_permission(port, size)?;
    let data = vcpu.regs.rax.to_le_bytes()[..usize::from(size)].to_vec();
    vcpu.regs.rip += length;
    Ok(Some(VcpuExit::IoOut { port, data }))
}

/// IN AL, imm8 (0xE4)
pub fn in_al_imm8(vcpu: &mut X86_64Vcpu, ctx: &mut InsnContext) -> Result<Option<VcpuExit>> {
    let port = Port::Immediate(ctx.consume_u8()?);
    port_input(vcpu, port, 1, ctx.cursor as u64)
}

/// IN AX/EAX, imm8 (0xE5)
pub fn in_ax_imm8(vcpu: &mut X86_64Vcpu, ctx: &mut InsnContext) -> Result<Option<VcpuExit>> {
    let port = Port::Immediate(ctx.consume_u8()?);
    port_input(vcpu, port, ax_eax_size(ctx.op_size), ctx.cursor as u64)
}

/// IN AL, DX (0xEC)
pub fn in_al_dx(vcpu: &mut X86_64Vcpu, ctx: &mut InsnContext) -> Result<Option<VcpuExit>> {
    port_input(vcpu, Port::Dx, 1, ctx.cursor as u64)
}

/// IN AX/EAX, DX (0xED)
pub fn in_ax_dx(vcpu: &mut X86_64Vcpu, ctx: &mut InsnContext) -> Result<Option<VcpuExit>> {
    port_input(vcpu, Port::Dx, ax_eax_size(ctx.op_size), ctx.cursor as u64)
}

/// OUT imm8, AL (0xE6)
pub fn out_imm8_al(vcpu: &mut X86_64Vcpu, ctx: &mut InsnContext) -> Result<Option<VcpuExit>> {
    let port = Port::Immediate(ctx.consume_u8()?);
    port_output(vcpu, port, 1, ctx.cursor as u64)
}

/// OUT imm8, AX/EAX (0xE7)
pub fn out_imm8_ax(vcpu: &mut X86_64Vcpu, ctx: &mut InsnContext) -> Result<Option<VcpuExit>> {
    let port = Port::Immediate(ctx.consume_u8()?);
    port_output(vcpu, port, ax_eax_size(ctx.op_size), ctx.cursor as u64)
}

/// OUT DX, AL (0xEE)
pub fn out_dx_al(vcpu: &mut X86_64Vcpu, ctx: &mut InsnContext) -> Result<Option<VcpuExit>> {
    port_output(vcpu, Port::Dx, 1, ctx.cursor as u64)
}

/// OUT DX, AX/EAX (0xEF)
pub fn out_dx_ax(vcpu: &mut X86_64Vcpu, ctx: &mut InsnContext) -> Result<Option<VcpuExit>> {
    port_output(vcpu, Port::Dx, ax_eax_size(ctx.op_size), ctx.cursor as u64)
}
