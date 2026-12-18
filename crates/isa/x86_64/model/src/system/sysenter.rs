//! Fast system transfer validation.

use crate::flags;

const CR0_PE: u64 = 1 << 0;
const EFER_LMA: u64 = 1 << 10;

/// Architectural inputs shared by Intel SYSENTER and SYSEXIT.
///
/// RAX exposes the `GenuineIntel` CPUID profile and does not expose LA57 or
/// CET. Consequently, 64-bit targets use 48-bit paging canonicality and the
/// CET shadow-stack/IBT state transitions are inapplicable.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct X86FastSystemTransferState {
    pub cr0: u64,
    pub efer: u64,
    /// Effective CPL; virtual-8086 mode is represented as CPL3.
    pub cpl: u8,
    pub rflags: u64,
    pub sysenter_cs: u64,
    pub sysenter_esp: u64,
    pub sysenter_eip: u64,
    pub rcx: u64,
    pub rdx: u64,
}

/// Complete state committed by a successful fast system transfer. Segment
/// descriptor caches are fixed by the instruction and are reconstructed from
/// `cpl`, `cs_long`, and `cs_default_big` by each execution plane.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct X86FastSystemTransferEffect {
    pub rip: u64,
    pub rsp: u64,
    pub rflags: u64,
    pub cs_selector: u16,
    pub ss_selector: u16,
    pub cpl: u8,
    pub cs_long: bool,
    pub cs_default_big: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum X86FastSystemTransferFault {
    GeneralProtection,
}

/// Evaluate Intel SYSENTER without committing any state.
pub fn evaluate_x86_sysenter(
    state: X86FastSystemTransferState,
) -> core::result::Result<X86FastSystemTransferEffect, X86FastSystemTransferFault> {
    let cs_selector = (state.sysenter_cs as u16) & 0xFFFC;
    if state.cr0 & CR0_PE == 0 || cs_selector == 0 {
        return Err(X86FastSystemTransferFault::GeneralProtection);
    }

    let ia32e_active = state.efer & EFER_LMA != 0;
    let (rip, rsp) = if ia32e_active {
        // Architectural WRMSR validation normally makes these invariants. The
        // explicit checks keep externally supplied SMIR/vCPU state precise and
        // match this emulator's fixed four-level paging model.
        if !super::msr::is_canonical_48(state.sysenter_eip)
            || !super::msr::is_canonical_48(state.sysenter_esp)
        {
            return Err(X86FastSystemTransferFault::GeneralProtection);
        }
        (state.sysenter_eip, state.sysenter_esp)
    } else {
        (
            u64::from(state.sysenter_eip as u32),
            u64::from(state.sysenter_esp as u32),
        )
    };

    Ok(X86FastSystemTransferEffect {
        rip,
        rsp,
        rflags: state.rflags & !(flags::bits::VM | flags::bits::IF),
        cs_selector,
        ss_selector: cs_selector.wrapping_add(8),
        cpl: 0,
        cs_long: ia32e_active,
        cs_default_big: !ia32e_active,
    })
}

/// Evaluate Intel SYSEXIT without committing any state. `operand64` is true
/// only for the REX.W form decoded in 64-bit mode.
pub fn evaluate_x86_sysexit(
    state: X86FastSystemTransferState,
    operand64: bool,
) -> core::result::Result<X86FastSystemTransferEffect, X86FastSystemTransferFault> {
    let cs_base = (state.sysenter_cs as u16) & 0xFFFC;
    if state.cr0 & CR0_PE == 0 || cs_base == 0 || state.cpl != 0 {
        return Err(X86FastSystemTransferFault::GeneralProtection);
    }

    let (rip, rsp) = if operand64 {
        if !super::msr::is_canonical_48(state.rdx) || !super::msr::is_canonical_48(state.rcx) {
            return Err(X86FastSystemTransferFault::GeneralProtection);
        }
        (state.rdx, state.rcx)
    } else {
        (u64::from(state.rdx as u32), u64::from(state.rcx as u32))
    };

    let cs_selector = cs_base.wrapping_add(if operand64 { 32 } else { 16 }) | 3;
    Ok(X86FastSystemTransferEffect {
        rip,
        rsp,
        rflags: state.rflags,
        cs_selector,
        ss_selector: cs_selector.wrapping_add(8),
        cpl: 3,
        cs_long: operand64,
        cs_default_big: !operand64,
    })
}
