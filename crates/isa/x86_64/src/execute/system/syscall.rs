//! SYSCALL/SYSRET instruction support.

use rax_contracts::VcpuExit;
use rax_core::error::Result;
use rax_state::snapshot::Segment;

use super::control_regs::raise_gp0;
use crate::cpu::{InsnContext, X86_64Vcpu};
use crate::user_mode::{X86SyscallInsn, X86UserTrap};

const EFER_SCE: u64 = 1 << 0;
const EFER_LMA: u64 = 1 << 10;
const SYSRET_RFLAGS_MASK: u64 = 0x3C7FD7;

#[inline(always)]
fn is_canonical_48(addr: u64) -> bool {
    ((addr as i64) << 16 >> 16) as u64 == addr
}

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

/// Whether SYSCALL and SYSRET exist in the current mode.
pub(crate) fn has_syscall(vcpu: &X86_64Vcpu) -> bool {
    let in_long_mode = (vcpu.sregs.efer & EFER_LMA) != 0 && vcpu.sregs.cs.l;
    in_long_mode && (vcpu.sregs.efer & EFER_SCE) != 0
}

/// Whether `RAX_TRACE_FORK` is set. The variable is read once.
pub(crate) fn traces_process_creation() -> bool {
    use std::sync::OnceLock;
    static TRACE_FORK: OnceLock<bool> = OnceLock::new();
    *TRACE_FORK.get_or_init(|| std::env::var_os("RAX_TRACE_FORK").is_some())
}

/// Print a system call that creates a process or thread if `RAX_TRACE_FORK` is
/// set.
pub(crate) fn trace_process_creation(syscall_nr: u64, rip: u64) {
    if traces_process_creation() && matches!(syscall_nr, 56 | 57 | 58 | 435) {
        eprintln!(
            "[FORK/CLONE] syscall={syscall_nr} (clone=56,fork=57,vfork=58,clone3=435) RIP={rip:#x}"
        );
    }
}

/// CS and SS that SYSCALL loads for IA32_STAR.
pub(crate) fn system_call_segments(star: u64) -> [Segment; 2] {
    let code = ((star >> 32) as u16) & 0xFFFC;
    [
        build_cs(code, 0, true, false),
        build_ss(code.wrapping_add(8), 0),
    ]
}

/// CS and SS that SYSRET loads for IA32_STAR, for 64-bit code or compatibility
/// mode.
pub(crate) fn system_return_segments(star: u64, is_64: bool) -> [Segment; 2] {
    let base = (star >> 48) as u16;
    let code = if is_64 { base.wrapping_add(16) } else { base } | 0x3;
    let stack = base.wrapping_add(8) | 0x3;
    [build_cs(code, 3, is_64, !is_64), build_ss(stack, 3)]
}

/// The effect of a SYSCALL in front of `next_rip` in a system. The flags must be
/// materialized.
pub(crate) fn enter_system_call(vcpu: &mut X86_64Vcpu, next_rip: u64) {
    vcpu.regs.rcx = next_rip;
    vcpu.regs.r11 = vcpu.regs.rflags;
    vcpu.regs.rflags &= !vcpu.sregs.fmask;
    [vcpu.sregs.cs, vcpu.sregs.ss] = system_call_segments(vcpu.sregs.star);
    vcpu.regs.rip = vcpu.sregs.lstar;
}

/// The effect of a SYSRET to 64-bit code or compatibility mode. Returns false
/// without an effect if the instruction raises #GP(0).
pub(crate) fn return_from_system_call(vcpu: &mut X86_64Vcpu, is_64: bool) -> bool {
    // SDM Vol. 2B SYSRET operation: #GP(0) when CPL != 0, checked after the
    // #UD conditions and before RCX canonicality.
    if vcpu.cpl() != 0 {
        return false;
    }

    let new_rip = if is_64 {
        vcpu.regs.rcx
    } else {
        (vcpu.regs.rcx as u32) as u64
    };
    if is_64 && !is_canonical_48(new_rip) {
        return false;
    }

    vcpu.regs.rip = new_rip;
    vcpu.regs.rflags = (vcpu.regs.r11 & SYSRET_RFLAGS_MASK) | 0x2;
    // RFLAGS is restored wholesale from R11; discard any pending lazy-flags op so
    // the kernel's last ALU result does not leak into user-mode flag evaluation.
    vcpu.clear_lazy_flags();
    [vcpu.sregs.cs, vcpu.sregs.ss] = system_return_segments(vcpu.sregs.star, is_64);
    true
}

/// SYSCALL (0x0F 0x05)
pub fn syscall(vcpu: &mut X86_64Vcpu, ctx: &mut InsnContext) -> Result<Option<VcpuExit>> {
    execute_syscall(vcpu, ctx.cursor as u64)
}

/// SYSCALL with `length` bytes.
pub(crate) fn execute_syscall(vcpu: &mut X86_64Vcpu, length: u64) -> Result<Option<VcpuExit>> {
    if !has_syscall(vcpu) {
        return vcpu.inject_undefined_instruction();
    }
    trace_process_creation(vcpu.regs.rax, vcpu.regs.rip);

    // Materialize any pending lazy flags BEFORE snapshotting RFLAGS into R11, or
    // the saved (and later SYSRET-restored) flags would be stale. This also
    // clears the lazy-op so the kernel entry starts from authoritative RFLAGS.
    // (Same lazy-flags-staleness class as the IRET fix.)
    vcpu.materialize_flags();
    let next_rip = vcpu.regs.rip + length;

    // User mode: the embedder services the call. Leave the vCPU in the state
    // the handler's SYSRET would restore (RIP = RCX, RFLAGS from R11 through
    // the SYSRET mask) and report the trap.
    if vcpu.user_mode_enabled() {
        let insn_rip = vcpu.regs.rip;
        vcpu.regs.rcx = next_rip;
        vcpu.regs.r11 = vcpu.regs.rflags;
        vcpu.regs.rflags = (vcpu.regs.r11 & SYSRET_RFLAGS_MASK) | 0x2;
        vcpu.regs.rip = next_rip;
        vcpu.record_user_trap(X86UserTrap::SystemCall {
            insn: X86SyscallInsn::Syscall,
            insn_rip,
        });
        return Ok(Some(VcpuExit::SystemCall));
    }

    enter_system_call(vcpu, next_rip);
    Ok(None)
}

/// SYSRET (0x0F 0x07)
pub fn sysret(vcpu: &mut X86_64Vcpu, ctx: &mut InsnContext) -> Result<Option<VcpuExit>> {
    execute_sysret(vcpu, ctx.any_rex_w())
}

/// SYSRET, which REX.W returns to 64-bit code.
pub(crate) fn execute_sysret(vcpu: &mut X86_64Vcpu, is_64: bool) -> Result<Option<VcpuExit>> {
    if !has_syscall(vcpu) {
        return vcpu.inject_undefined_instruction();
    }
    if !return_from_system_call(vcpu, is_64) {
        return raise_gp0(vcpu);
    }
    Ok(None)
}
