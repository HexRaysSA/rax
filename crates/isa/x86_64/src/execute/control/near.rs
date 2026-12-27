//! Operand size, stack elements and target checks of near branches.

use rax_core::error::{Error, Result};

use crate::cpu::{InsnContext, X86_64Vcpu};
use crate::execute::system::is_canonical_48;

/// Operand size for near branches (CALL/RET near, JMP/Jcc near) and the stack
/// push/pop of the return address. A 64-bit code segment forces the operand
/// size of all near branches to 64 bits, regardless of 0x66 and REX.W (Intel
/// SDM Vol. 1 §6.4.7). In every other mode the general operand size
/// (`ctx.op_size`) applies. Using `ctx.op_size` directly is wrong in 64-bit
/// mode, where it is 32-bit without REX.W — a near CALL would then push a
/// 4-byte return address and misalign the callee's stack frame.
#[inline]
pub(super) fn near_branch_op_size(vcpu: &X86_64Vcpu, ctx: &InsnContext) -> u8 {
    if vcpu.sregs.cs.l { 8 } else { ctx.op_size }
}

/// The instruction pointer after a taken near branch to `address`, truncated to
/// the operand size.
///
/// The branch itself raises #GP(0) for a target that is not canonical or not in
/// the code segment, and its operands do not change then (Intel SDM 086 Vol. 2,
/// CALL, JMP, Jcc, LOOP, RET and XBEGIN).
#[inline]
pub(crate) fn near_branch_target(vcpu: &X86_64Vcpu, address: u64, op_size: u8) -> Result<u64> {
    let (target, is_valid) = if vcpu.sregs.cs.l {
        (address, is_canonical_48(address))
    } else {
        let mask = if op_size == 2 { 0xFFFF } else { 0xFFFF_FFFF };
        let target = address & mask;
        (target, target <= vcpu.code_limit())
    };
    if is_valid {
        Ok(target)
    } else {
        Err(Error::GeneralProtection { error_code: 0 })
    }
}

pub(super) fn pop_by_size(vcpu: &mut X86_64Vcpu, size: u8) -> Result<u64> {
    match size {
        2 => Ok(u64::from(vcpu.pop16()?)),
        4 => Ok(u64::from(vcpu.pop32()?)),
        8 => vcpu.pop64(),
        _ => Err(Error::Emulator(format!("invalid stack pop size: {size}"))),
    }
}

pub(super) fn push_by_size(vcpu: &mut X86_64Vcpu, size: u8, value: u64) -> Result<()> {
    match size {
        2 => vcpu.push16(value as u16),
        4 => vcpu.push32(value as u32),
        8 => vcpu.push64(value),
        _ => Err(Error::Emulator(format!("invalid stack push size: {size}"))),
    }
}
