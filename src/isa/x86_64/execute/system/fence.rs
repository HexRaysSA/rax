//! Memory fence instructions: LFENCE, MFENCE, SFENCE, PAUSE.

use std::sync::atomic::{Ordering, fence};

use crate::error::Result;
use crate::vm::vcpu::VcpuExit;

use crate::isa::x86_64::cpu::{InsnContext, X86_64Vcpu};

/// PAUSE - Spin-Loop Hint (F3 90)
pub fn pause(vcpu: &mut X86_64Vcpu, ctx: &mut InsnContext) -> Result<Option<VcpuExit>> {
    std::hint::spin_loop();
    vcpu.regs.rip += ctx.cursor as u64;
    Ok(None)
}

/// LFENCE - Load Fence (0x0F 0xAE /5)
pub fn lfence(vcpu: &mut X86_64Vcpu, ctx: &mut InsnContext) -> Result<Option<VcpuExit>> {
    fence(Ordering::Acquire);
    vcpu.regs.rip += ctx.cursor as u64;
    Ok(None)
}

/// MFENCE - Memory Fence (0x0F 0xAE /6)
pub fn mfence(vcpu: &mut X86_64Vcpu, ctx: &mut InsnContext) -> Result<Option<VcpuExit>> {
    fence(Ordering::SeqCst);
    vcpu.regs.rip += ctx.cursor as u64;
    Ok(None)
}

/// SFENCE - Store Fence (0x0F 0xAE /7)
pub fn sfence(vcpu: &mut X86_64Vcpu, ctx: &mut InsnContext) -> Result<Option<VcpuExit>> {
    fence(Ordering::Release);
    vcpu.regs.rip += ctx.cursor as u64;
    Ok(None)
}
