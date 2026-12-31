//! Random numbers: RDRAND and RDSEED.

use std::time::UNIX_EPOCH;

use rax_contracts::VcpuExit;
use rax_core::error::Result;

use crate::cpu::{InsnContext, X86_64Vcpu};
use crate::decode::Operand;
use crate::flags::bits::{AF, CF, OF, PF, SF, ZF};

/// Write a number with `op_size` bytes to `register`. RDSEED has another
/// sequence than RDRAND. `length` is that of the instruction.
///
/// The number comes from the time of the host and the address of the instruction.
pub(crate) fn read_random(
    vcpu: &mut X86_64Vcpu,
    is_seed: bool,
    register: u8,
    op_size: u8,
    length: u64,
) -> Result<Option<VcpuExit>> {
    let (multiplier, without_time) = if is_seed {
        (0x2545_F491_4F6C_DD1D, 0xDEAD_BEEF_1234_5678)
    } else {
        (0x5851_F42D_4C95_7F2D, 0x1234_5678_DEAD_BEEF)
    };
    let time = rax_core::time::system_now()
        .duration_since(UNIX_EPOCH)
        .map_or(without_time, |time| time.as_nanos() as u64);
    let value = time.wrapping_mul(multiplier).wrapping_add(vcpu.regs.rip);
    vcpu.set_reg(register, value, op_size);

    // CF=1 reports a valid number. The other status flags are clear.
    vcpu.clear_lazy_flags();
    vcpu.regs.rflags &= !(CF | PF | AF | ZF | SF | OF);
    vcpu.regs.rflags |= CF;
    vcpu.regs.rip += length;
    Ok(None)
}

/// RDRAND (0F C7 /6) or RDSEED (0F C7 /7).
pub(crate) fn random(
    vcpu: &mut X86_64Vcpu,
    ctx: &mut InsnContext,
    is_seed: bool,
) -> Result<Option<VcpuExit>> {
    let (_, Operand::Register(register)) = ctx.parse_modrm(vcpu)? else {
        return vcpu.inject_undefined_instruction();
    };
    read_random(vcpu, is_seed, register, ctx.op_size, ctx.cursor as u64)
}
