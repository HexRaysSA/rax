//! SYSENTER/SYSEXIT instructions.

use rax_contracts::VcpuExit;
use rax_core::error::Result;
use rax_state::snapshot::Segment;

use super::control_regs::{current_cpl, raise_gp0};
use crate::cpu::{InsnContext, X86_64Vcpu};

pub(crate) use rax_model_x86_64::system::sysenter::{
    X86FastSystemTransferEffect, X86FastSystemTransferFault, X86FastSystemTransferState,
    evaluate_x86_sysenter, evaluate_x86_sysexit,
};

fn build_cs(selector: u16, dpl: u8, l: bool, db: bool) -> Segment {
    Segment {
        base: 0,
        limit: 0xFFFF_FFFF, // 0xFFFFF pages
        selector,
        type_: 0x0B, // Execute/Read, accessed
        present: true,
        dpl,
        db,
        s: true,
        l,
        g: true,
        avl: false,
        unusable: false,
    }
}

fn build_ss(selector: u16, dpl: u8) -> Segment {
    Segment {
        base: 0,
        limit: 0xFFFF_FFFF, // 0xFFFFF pages
        selector,
        type_: 0x03, // Read/Write, accessed
        present: true,
        dpl,
        db: true,
        s: true,
        l: false,
        g: true,
        avl: false,
        unusable: false,
    }
}

/// Commit the fixed CS/SS cache image shared by direct and helper-backed
/// native execution. GPR, RIP, and RFLAGS commits remain execution-plane local
/// so a native helper never overwrites status flags still resident in host
/// RFLAGS.
pub(crate) fn commit_x86_fast_system_transfer_segments(
    vcpu: &mut X86_64Vcpu,
    effect: X86FastSystemTransferEffect,
) {
    vcpu.sregs.cs = build_cs(
        effect.cs_selector,
        effect.cpl,
        effect.cs_long,
        effect.cs_default_big,
    );
    vcpu.sregs.ss = build_ss(effect.ss_selector, effect.cpl);
}

fn transfer_state(vcpu: &X86_64Vcpu) -> X86FastSystemTransferState {
    X86FastSystemTransferState {
        cr0: vcpu.sregs.cr0,
        efer: vcpu.sregs.efer,
        cpl: current_cpl(vcpu),
        rflags: vcpu.regs.rflags,
        sysenter_cs: vcpu.sregs.sysenter_cs,
        sysenter_esp: vcpu.sregs.sysenter_esp,
        sysenter_eip: vcpu.sregs.sysenter_eip,
        rcx: vcpu.regs.rcx,
        rdx: vcpu.regs.rdx,
    }
}

fn commit_direct_transfer(vcpu: &mut X86_64Vcpu, effect: X86FastSystemTransferEffect) {
    vcpu.regs.rsp = effect.rsp;
    vcpu.regs.rip = effect.rip;
    vcpu.regs.rflags = effect.rflags;
    commit_x86_fast_system_transfer_segments(vcpu, effect);
}

/// SYSENTER (0x0F 0x34)
pub fn sysenter(vcpu: &mut X86_64Vcpu, ctx: &mut InsnContext) -> Result<Option<VcpuExit>> {
    execute_sysenter(vcpu, ctx.cursor as u64)
}

/// SYSENTER with `length` bytes.
pub(crate) fn execute_sysenter(vcpu: &mut X86_64Vcpu, length: u64) -> Result<Option<VcpuExit>> {
    // User mode: the embedder applies its own SYSENTER ABI. No register is
    // modified; RIP moves past the instruction.
    if vcpu.user_mode_enabled() {
        let insn_rip = vcpu.regs.rip;
        vcpu.regs.rip = insn_rip.wrapping_add(length);
        vcpu.record_user_trap(crate::user_mode::X86UserTrap::SystemCall {
            insn: crate::user_mode::X86SyscallInsn::Sysenter,
            insn_rip,
        });
        return Ok(Some(VcpuExit::SystemCall));
    }
    let effect = match evaluate_x86_sysenter(transfer_state(vcpu)) {
        Ok(effect) => effect,
        Err(X86FastSystemTransferFault::GeneralProtection) => return raise_gp0(vcpu),
    };
    commit_direct_transfer(vcpu, effect);
    Ok(None)
}

/// SYSEXIT (0x0F 0x35)
pub fn sysexit(vcpu: &mut X86_64Vcpu, ctx: &mut InsnContext) -> Result<Option<VcpuExit>> {
    execute_sysexit(vcpu, ctx.rex_w())
}

/// SYSEXIT, which REX.W returns to 64-bit code.
pub(crate) fn execute_sysexit(vcpu: &mut X86_64Vcpu, is_64: bool) -> Result<Option<VcpuExit>> {
    let effect = match evaluate_x86_sysexit(transfer_state(vcpu), is_64) {
        Ok(effect) => effect,
        Err(X86FastSystemTransferFault::GeneralProtection) => return raise_gp0(vcpu),
    };
    commit_direct_transfer(vcpu, effect);
    Ok(None)
}
