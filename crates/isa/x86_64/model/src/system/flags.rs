//! Interrupt flag privilege checks.

use crate::flags;

const CR0_PE: u64 = 1 << 0;
const CR4_VME: u64 = 1 << 0;
const CR4_PVI: u64 = 1 << 1;

/// Guest RFLAGS fields needed to evaluate virtualized interrupt-flag
/// instructions. Native execution carries these fields outside host RFLAGS:
/// user-mode PUSHFQ cannot round-trip IF/IOPL, and host VM/VIF/VIP are not
/// guest architectural state.
pub const X86_INTERRUPT_CONTROL_RFLAGS_MASK: u64 = flags::bits::IF
    | flags::bits::IOPL_MASK
    | flags::bits::VM
    | flags::bits::VIF
    | flags::bits::VIP;

/// Architectural inputs used by one CLI decision.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct X86CliState {
    pub cr0: u64,
    pub cr4: u64,
    pub rflags: u64,
    /// Effective CPL. Virtual-8086 mode is represented as CPL3.
    pub cpl: u8,
}

/// The single architectural flag bit cleared by a successful CLI.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum X86CliEffect {
    ClearIf,
    ClearVif,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum X86CliFault {
    GeneralProtection,
}

/// Architectural inputs used by one STI decision.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct X86StiState {
    pub cr0: u64,
    pub cr4: u64,
    pub rflags: u64,
    /// Effective CPL. Virtual-8086 mode is represented as CPL3.
    pub cpl: u8,
}

/// Architectural state change produced by a successful STI.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum X86StiEffect {
    /// Set IF. `inhibit_interrupts` is true exactly when IF was initially zero,
    /// requiring maskable external interrupts to remain blocked through the
    /// following instruction boundary.
    SetIf { inhibit_interrupts: bool },
    /// Set VIF through protected-mode or virtual-8086 interrupt virtualization.
    SetVif,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum X86StiFault {
    GeneralProtection,
}

/// Evaluate CLI without committing architectural state.
///
/// Real mode always clears IF. Protected mode clears IF when CPL is permitted
/// by IOPL. Otherwise virtual-8086 mode can redirect the write to VIF through
/// CR4.VME, and protected CPL3 can do so through CR4.PVI; every other case
/// faults with #GP(0).
pub fn evaluate_x86_cli(state: X86CliState) -> core::result::Result<X86CliEffect, X86CliFault> {
    if state.cr0 & CR0_PE == 0 {
        return Ok(X86CliEffect::ClearIf);
    }

    let iopl = ((state.rflags & flags::bits::IOPL_MASK) >> 12) as u8;
    if state.cpl <= iopl {
        return Ok(X86CliEffect::ClearIf);
    }

    if state.rflags & flags::bits::VM != 0 {
        return if state.cr4 & CR4_VME != 0 {
            Ok(X86CliEffect::ClearVif)
        } else {
            Err(X86CliFault::GeneralProtection)
        };
    }

    if state.cpl == 3 && state.cr4 & CR4_PVI != 0 {
        Ok(X86CliEffect::ClearVif)
    } else {
        Err(X86CliFault::GeneralProtection)
    }
}

/// Evaluate STI without committing architectural state.
///
/// Real mode sets IF. Protected and virtual-8086 modes set IF when CPL is
/// permitted by IOPL. Otherwise CR4.PVI or CR4.VME can redirect the update to
/// VIF, but a pending virtual interrupt (VIP=1) faults with #GP(0). The
/// one-instruction maskable-interrupt inhibition is produced only when STI
/// changes IF from zero to one; setting VIF never creates that physical
/// interrupt shadow.
pub fn evaluate_x86_sti(state: X86StiState) -> core::result::Result<X86StiEffect, X86StiFault> {
    let set_if = || X86StiEffect::SetIf {
        inhibit_interrupts: state.rflags & flags::bits::IF == 0,
    };

    if state.cr0 & CR0_PE == 0 {
        return Ok(set_if());
    }

    let iopl = ((state.rflags & flags::bits::IOPL_MASK) >> 12) as u8;
    if state.cpl <= iopl {
        return Ok(set_if());
    }

    let virtual_interrupts = if state.rflags & flags::bits::VM != 0 {
        state.cr4 & CR4_VME != 0
    } else {
        state.cpl == 3 && state.cr4 & CR4_PVI != 0
    };
    if !virtual_interrupts || state.rflags & flags::bits::VIP != 0 {
        return Err(X86StiFault::GeneralProtection);
    }

    Ok(X86StiEffect::SetVif)
}
