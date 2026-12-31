//! Control register instructions: MOV r, CRn, MOV CRn, r, and Group 7.
//!
//! The functions with operands instead of an [`InsnContext`] take the length of
//! the instruction last. They complete an instruction for native code, too.

use rax_contracts::VcpuExit;
use rax_core::error::Result;

use crate::cpu::{InsnContext, X86_64Vcpu};
use crate::decode::{MemoryOperand, Operand};
use rax_model_x86_64::system::control_regs::{CR4_DE, CR4_UMIP};

pub(crate) use rax_model_x86_64::system::control_regs::{
    X86ControlWriteFault, X86ControlWriteState, validate_x86_control_write,
};

const CR0_TS: u64 = 1 << 3;
const DR6_BD: u64 = 1 << 13;
pub(crate) const DR7_GD: u64 = 1 << 13;

/// Current Privilege Level of the executing code.
///
/// Real mode has no privilege levels and executes as level 0. Virtual-8086 mode
/// is always level 3.
#[inline]
pub(super) fn current_cpl(vcpu: &X86_64Vcpu) -> u8 {
    vcpu.cpl()
}

/// Returns true if the current code is privileged (CPL == 0).
///
/// The privileged instructions are permitted in real-address mode. Protected,
/// compatibility and 64-bit modes require CPL0; virtual-8086 mode has effective
/// CPL3.
#[inline]
pub(super) fn is_cpl0(vcpu: &X86_64Vcpu) -> bool {
    current_cpl(vcpu) == 0
}

#[inline]
pub(super) fn umip_blocks_user_instruction(vcpu: &X86_64Vcpu) -> bool {
    vcpu.sregs.cr4 & CR4_UMIP != 0 && current_cpl(vcpu) > 0
}

/// Inject a #GP(0) (General Protection fault, vector 13, error code 0).
///
/// Exception delivery sets RIP to the fault handler, so callers MUST return
/// without advancing RIP past the faulting instruction.
#[inline]
pub(super) fn raise_gp0(vcpu: &mut X86_64Vcpu) -> Result<Option<VcpuExit>> {
    vcpu.inject_exception(13, Some(0))?;
    Ok(None)
}

/// XEND (0F 01 D5), which faults outside of a transaction. None is ever active.
pub(crate) fn end_transaction(vcpu: &mut X86_64Vcpu) -> Result<Option<VcpuExit>> {
    raise_gp0(vcpu)
}

/// Raise the fault-class #DB caused by DR7.GD on a debug-register access.
///
/// Intel specifies that DR6.BD is set before exception generation and that
/// DR7.GD is cleared upon entry to the #DB handler. Keep GD set if exception
/// delivery itself fails: no handler was entered in that case.
#[inline]
fn raise_debug_register_access(vcpu: &mut X86_64Vcpu) -> Result<Option<VcpuExit>> {
    vcpu.sregs.dr6 |= DR6_BD;
    vcpu.inject_exception(1, None)?;
    vcpu.sregs.dr7 &= !DR7_GD;
    Ok(None)
}

/// Register of SGDT, SIDT, LGDT and LIDT.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum DescriptorTableRegister {
    Global,
    Interrupt,
}

/// SGDT and SIDT.
pub(crate) fn store_descriptor_table(
    vcpu: &mut X86_64Vcpu,
    table: DescriptorTableRegister,
    destination: &MemoryOperand,
    length: u64,
) -> Result<Option<VcpuExit>> {
    if umip_blocks_user_instruction(vcpu) {
        return raise_gp0(vcpu);
    }
    let value = match table {
        DescriptorTableRegister::Global => &vcpu.sregs.gdt,
        DescriptorTableRegister::Interrupt => &vcpu.sregs.idt,
    };
    let (limit, base) = (value.limit, value.base);
    let address = destination.linear_address(vcpu);
    vcpu.write_descriptor_table_mem(address, limit, base)?;
    vcpu.regs.rip += length;
    Ok(None)
}

/// LGDT and LIDT with an operand size of `op_size` bytes.
pub(crate) fn load_descriptor_table(
    vcpu: &mut X86_64Vcpu,
    table: DescriptorTableRegister,
    source: &MemoryOperand,
    op_size: u8,
    length: u64,
) -> Result<Option<VcpuExit>> {
    if !is_cpl0(vcpu) {
        return raise_gp0(vcpu);
    }
    let address = source.linear_address(vcpu);
    let (limit, base) = vcpu.read_descriptor_table_mem(address, op_size)?;
    let register = match table {
        DescriptorTableRegister::Global => &mut vcpu.sregs.gdt,
        DescriptorTableRegister::Interrupt => &mut vcpu.sregs.idt,
    };
    register.limit = limit;
    register.base = base;
    vcpu.serialize_instructions();
    vcpu.regs.rip += length;
    Ok(None)
}

/// SMSW. A register receives `op_size` bytes of CR0.
pub(crate) fn store_status_word(
    vcpu: &mut X86_64Vcpu,
    destination: &Operand,
    op_size: u8,
    length: u64,
) -> Result<Option<VcpuExit>> {
    if umip_blocks_user_instruction(vcpu) {
        return raise_gp0(vcpu);
    }
    let value = vcpu.sregs.cr0;
    match destination {
        Operand::Register(register) => vcpu.set_reg(*register, value, op_size),
        Operand::Memory(memory) => {
            let address = memory.linear_address(vcpu);
            vcpu.mmu.write_u16(address, value as u16, &vcpu.sregs)?;
        }
    }
    vcpu.regs.rip += length;
    Ok(None)
}

/// LMSW: replace CR0[3:0] from a fixed 16-bit source.
pub(crate) fn load_status_word(
    vcpu: &mut X86_64Vcpu,
    source: &Operand,
    length: u64,
) -> Result<Option<VcpuExit>> {
    if !is_cpl0(vcpu) {
        return raise_gp0(vcpu);
    }
    let status = match source {
        Operand::Register(register) => vcpu.get_reg(*register, 2),
        Operand::Memory(memory) => {
            let address = memory.linear_address(vcpu);
            vcpu.mmu.read_u16(address, &vcpu.sregs)?.into()
        }
    };
    // LMSW can set PE (bit 0) but cannot clear it.
    let old_pe = vcpu.sregs.cr0 & 1;
    vcpu.sregs.cr0 = (vcpu.sregs.cr0 & !0xF) | (status & 0xF) | old_pe;
    vcpu.regs.rip += length;
    Ok(None)
}

/// INVLPG.
pub(crate) fn invalidate_page(
    vcpu: &mut X86_64Vcpu,
    operand: &MemoryOperand,
    length: u64,
) -> Result<Option<VcpuExit>> {
    if !is_cpl0(vcpu) {
        return raise_gp0(vcpu);
    }
    let address = operand.linear_address(vcpu);
    // In 64-bit mode Intel defines a non-canonical address as a successful NOP.
    // Compatibility mode follows protected-mode behavior; its ordinary 32-bit
    // offsets are already canonical.
    if !vcpu.sregs.cs.l || super::is_canonical_48(address) {
        vcpu.invalidate_linear_translation(address);
    }
    vcpu.regs.rip += length;
    Ok(None)
}

/// Group 7 - SGDT, SIDT, LGDT, LIDT, SMSW, LMSW, INVLPG, etc. (0x0F 0x01)
/// Note: Register-form (mod=11) instructions like MONITOR, MWAIT, SWAPGS are
/// handled in twobyte.rs dispatch before reaching this function.
pub fn group7(vcpu: &mut X86_64Vcpu, ctx: &mut InsnContext) -> Result<Option<VcpuExit>> {
    use DescriptorTableRegister::{Global, Interrupt};

    let group = (ctx.peek_u8()? >> 3) & 7;
    let (_, operand) = ctx.parse_modrm(vcpu)?;
    let (op_size, length) = (ctx.op_size, ctx.cursor as u64);
    match (group, &operand) {
        (0, Operand::Memory(memory)) => store_descriptor_table(vcpu, Global, memory, length),
        (1, Operand::Memory(memory)) => store_descriptor_table(vcpu, Interrupt, memory, length),
        (2, Operand::Memory(memory)) => {
            load_descriptor_table(vcpu, Global, memory, op_size, length)
        }
        (3, Operand::Memory(memory)) => {
            load_descriptor_table(vcpu, Interrupt, memory, op_size, length)
        }
        (4, operand) => store_status_word(vcpu, operand, op_size, length),
        (6, operand) => load_status_word(vcpu, operand, length),
        (7, Operand::Memory(memory)) => invalidate_page(vcpu, memory, length),
        _ => vcpu.inject_undefined_instruction(),
    }
}

/// CLTS - Clear Task-Switched Flag in CR0 (0x0F 0x06)
pub fn clts(vcpu: &mut X86_64Vcpu, ctx: &mut InsnContext) -> Result<Option<VcpuExit>> {
    clear_task_switched(vcpu, ctx.cursor as u64)
}

pub(crate) fn clear_task_switched(vcpu: &mut X86_64Vcpu, length: u64) -> Result<Option<VcpuExit>> {
    if !is_cpl0(vcpu) {
        return raise_gp0(vcpu);
    }
    vcpu.sregs.cr0 &= !CR0_TS;
    vcpu.regs.rip += length;
    Ok(None)
}

/// Control or debug register in ModRM.reg and general register in ModRM.rm.
///
/// Legacy REX.R and both REX2.R extensions extend the first number, and
/// REX2.B4/B3 extend the second one through R31. ModRM.mod has no effect.
pub(crate) fn parse_register_move(ctx: &mut InsnContext) -> Result<(u8, u8)> {
    let modrm = ctx.consume_u8()?;
    Ok((
        ((modrm >> 3) & 7) | ctx.any_rex_r(),
        (modrm & 7) | ctx.any_rex_b(),
    ))
}

/// Size of the general register of MOV with control and debug registers.
///
/// Outside 64-bit mode these instructions always have a 32-bit operand, and 66H
/// is ignored. A 32-bit GPR write zero-extends in the canonical register state,
/// while 64-bit mode writes the complete r64 destination.
fn system_move_size(vcpu: &X86_64Vcpu) -> u8 {
    if vcpu.sregs.cs.l { 8 } else { 4 }
}

/// Whether MOV has the control register. Its #UD precedes privilege checks,
/// source-dependent validation and architectural writes.
pub(crate) fn control_register_exists(vcpu: &X86_64Vcpu, control: u8) -> bool {
    matches!(control, 0 | 2 | 3 | 4) || (control == 8 && vcpu.sregs.cs.l)
}

/// MOV r32/r64, CRn (0x0F 0x20)
pub fn mov_r_cr(vcpu: &mut X86_64Vcpu, ctx: &mut InsnContext) -> Result<Option<VcpuExit>> {
    let (control, register) = parse_register_move(ctx)?;
    if !control_register_exists(vcpu, control) {
        return vcpu.inject_undefined_instruction();
    }
    read_control_register(vcpu, control, register, ctx.cursor as u64)
}

pub(crate) fn read_control_register(
    vcpu: &mut X86_64Vcpu,
    control: u8,
    register: u8,
    length: u64,
) -> Result<Option<VcpuExit>> {
    if !is_cpl0(vcpu) {
        return raise_gp0(vcpu);
    }
    let value = match control {
        0 => vcpu.sregs.cr0,
        2 => vcpu.sregs.cr2,
        3 => vcpu.sregs.cr3,
        4 => vcpu.sregs.cr4,
        _ => u64::from(vcpu.mmu.task_priority()? >> 4),
    };
    vcpu.set_reg(register, value, system_move_size(vcpu));
    vcpu.regs.rip += length;
    Ok(None)
}

/// Check an access to DR0 to DR7. Returns false if the guest has received an
/// exception.
fn may_access_debug_register(vcpu: &mut X86_64Vcpu, debug: u8) -> Result<bool> {
    // General detect protects every debug-register access and faults before
    // the MOV commits. DR6.BD is set before delivery; successful handler entry
    // clears DR7.GD so the handler can inspect the debug registers.
    if vcpu.sregs.dr7 & DR7_GD != 0 {
        raise_debug_register_access(vcpu)?;
        return Ok(false);
    }
    // DR4/DR5 are invalid when debug extensions are enabled. Otherwise they
    // retain the Intel386/Intel486 aliases to DR6/DR7.
    if matches!(debug, 4 | 5) && vcpu.sregs.cr4 & CR4_DE != 0 {
        vcpu.inject_undefined_instruction()?;
        return Ok(false);
    }
    if !is_cpl0(vcpu) {
        raise_gp0(vcpu)?;
        return Ok(false);
    }
    Ok(true)
}

/// MOV r32/r64, DRn (0x0F 0x21)
pub fn mov_r_dr(vcpu: &mut X86_64Vcpu, ctx: &mut InsnContext) -> Result<Option<VcpuExit>> {
    let (debug, register) = parse_register_move(ctx)?;
    // DR8-DR31 do not exist. This decode-time #UD precedes GD, DE, CPL, and
    // destination effects.
    if debug >= 8 {
        return vcpu.inject_undefined_instruction();
    }
    read_debug_register(vcpu, debug, register, ctx.cursor as u64)
}

/// The status flags, which Intel documents as undefined, keep their values.
pub(crate) fn read_debug_register(
    vcpu: &mut X86_64Vcpu,
    debug: u8,
    register: u8,
    length: u64,
) -> Result<Option<VcpuExit>> {
    if !may_access_debug_register(vcpu, debug)? {
        return Ok(None);
    }
    let value = match debug {
        0 => vcpu.sregs.dr0,
        1 => vcpu.sregs.dr1,
        2 => vcpu.sregs.dr2,
        3 => vcpu.sregs.dr3,
        4 | 6 => vcpu.sregs.dr6,
        _ => vcpu.sregs.dr7,
    };
    vcpu.set_reg(register, value, system_move_size(vcpu));
    vcpu.regs.rip += length;
    Ok(None)
}

/// MOV DRn, r32/r64 (0x0F 0x23)
pub fn mov_dr_r(vcpu: &mut X86_64Vcpu, ctx: &mut InsnContext) -> Result<Option<VcpuExit>> {
    let (debug, register) = parse_register_move(ctx)?;
    if debug >= 8 {
        return vcpu.inject_undefined_instruction();
    }
    write_debug_register(vcpu, debug, register, ctx.cursor as u64)
}

pub(crate) fn write_debug_register(
    vcpu: &mut X86_64Vcpu,
    debug: u8,
    register: u8,
    length: u64,
) -> Result<Option<VcpuExit>> {
    if !may_access_debug_register(vcpu, debug)? {
        return Ok(None);
    }
    // In 64-bit mode, setting any high-half bit while writing effective DR6/DR7
    // raises #GP(0); DR4/DR5 inherit the rule through their legacy aliases.
    let value = vcpu.get_reg(register, system_move_size(vcpu));
    if debug >= 4 && value >> 32 != 0 {
        return raise_gp0(vcpu);
    }
    match debug {
        0 => vcpu.sregs.dr0 = value,
        1 => vcpu.sregs.dr1 = value,
        2 => vcpu.sregs.dr2 = value,
        3 => vcpu.sregs.dr3 = value,
        4 | 6 => vcpu.sregs.dr6 = value,
        _ => vcpu.sregs.dr7 = value,
    }
    vcpu.serialize_instructions();
    vcpu.regs.rip += length;
    Ok(None)
}

/// MOV CRn, r32/r64 (0x0F 0x22)
pub fn mov_cr_r(vcpu: &mut X86_64Vcpu, ctx: &mut InsnContext) -> Result<Option<VcpuExit>> {
    let (control, register) = parse_register_move(ctx)?;
    if !control_register_exists(vcpu, control) {
        return vcpu.inject_undefined_instruction();
    }
    write_control_register(vcpu, control, register, ctx.cursor as u64)
}

pub(crate) fn write_control_register(
    vcpu: &mut X86_64Vcpu,
    control: u8,
    register: u8,
    length: u64,
) -> Result<Option<VcpuExit>> {
    if !is_cpl0(vcpu) {
        return raise_gp0(vcpu);
    }
    let value = vcpu.get_reg(register, system_move_size(vcpu));
    let effect = match validate_x86_control_write(
        control,
        value,
        X86ControlWriteState {
            cr0: vcpu.sregs.cr0,
            cr3: vcpu.sregs.cr3,
            cr4: vcpu.sregs.cr4,
            efer: vcpu.sregs.efer,
            cs_l: vcpu.sregs.cs.l,
            tr_type: vcpu.sregs.tr.type_,
        },
    ) {
        Ok(effect) => effect,
        Err(X86ControlWriteFault::GeneralProtection) => return raise_gp0(vcpu),
    };

    match control {
        0 => vcpu.sregs.cr0 = effect.value,
        2 => vcpu.sregs.cr2 = effect.value,
        3 => vcpu.sregs.cr3 = effect.value,
        4 => vcpu.sregs.cr4 = effect.value,
        _ => {
            vcpu.mmu.set_task_priority((effect.value << 4) as u32)?;
            vcpu.sregs.cr8 = effect.value;
        }
    }
    vcpu.sregs.efer = effect.efer;
    if effect.flush_tlb {
        vcpu.mmu
            .flush_tlb_after_control_write(control, effect.value);
    }
    if control != 8 {
        vcpu.serialize_instructions();
    }
    vcpu.regs.rip += length;
    Ok(None)
}
