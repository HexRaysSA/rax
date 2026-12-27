//! AArch64 registers and serialized execution state.

mod encoding_map;
pub mod pauth;
mod pauth_keys;
mod pauth_serde;
pub mod sysregs;

pub use encoding_map::EncodingMap;
use serde::{Deserialize, Serialize};

/// AArch64 general-purpose and system registers.
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
pub struct Aarch64Registers {
    /// General-purpose registers X0-X30
    pub x: [u64; 31],
    /// Stack pointer (SP_EL0 or SP_ELx depending on mode)
    pub sp: u64,
    /// Program counter
    pub pc: u64,
    /// Process state (PSTATE/CPSR equivalent)
    pub pstate: u64,
    /// SIMD/FP registers V0-V31 (128-bit each, stored as [low, high])
    pub v: [[u64; 2]; 32],
    /// Floating-point control register
    pub fpcr: u32,
    /// Floating-point status register
    pub fpsr: u32,
}

impl Default for Aarch64Registers {
    fn default() -> Self {
        Aarch64Registers {
            x: [0u64; 31],
            sp: 0,
            pc: 0,
            pstate: 0x3C5, // EL1h mode, all interrupts masked
            v: [[0u64; 2]; 32],
            fpcr: 0,
            fpsr: 0,
        }
    }
}

// PSTATE bit definitions for AArch64
impl Aarch64Registers {
    // PSTATE condition flags
    pub const PSTATE_N: u64 = 1 << 31; // Negative
    pub const PSTATE_Z: u64 = 1 << 30; // Zero
    pub const PSTATE_C: u64 = 1 << 29; // Carry
    pub const PSTATE_V: u64 = 1 << 28; // Overflow

    // PSTATE interrupt masks
    pub const PSTATE_D: u64 = 1 << 9; // Debug mask
    pub const PSTATE_A: u64 = 1 << 8; // SError mask
    pub const PSTATE_I: u64 = 1 << 7; // IRQ mask
    pub const PSTATE_F: u64 = 1 << 6; // FIQ mask

    // PSTATE execution state
    pub const PSTATE_SS: u64 = 1 << 21; // Software step
    pub const PSTATE_IL: u64 = 1 << 20; // Illegal execution state
    #[allow(non_upper_case_globals, reason = "Arm nRW spelling")]
    pub const PSTATE_nRW: u64 = 1 << 4; // Execution state (0=AArch64, 1=AArch32)
    pub const PSTATE_EL_MASK: u64 = 0x3 << 2; // Exception level
    pub const PSTATE_SP: u64 = 1 << 0; // Stack pointer select

    // Security/Speculation
    pub const PSTATE_PAN: u64 = 1 << 22; // Privileged Access Never
    pub const PSTATE_UAO: u64 = 1 << 23; // User Access Override
    pub const PSTATE_DIT: u64 = 1 << 24; // Data Independent Timing
    pub const PSTATE_TCO: u64 = 1 << 25; // Tag Check Override
    pub const PSTATE_BTYPE_MASK: u64 = 0x3 << 10; // Branch Type (for BTI)
    pub const PSTATE_SSBS: u64 = 1 << 12; // Speculative Store Bypass Safe

    /// Get the link register (X30/LR)
    pub fn lr(&self) -> u64 {
        self.x[30]
    }

    /// Set the link register (X30/LR)
    pub fn set_lr(&mut self, value: u64) {
        self.x[30] = value;
    }

    /// Get the frame pointer (X29/FP)
    pub fn fp(&self) -> u64 {
        self.x[29]
    }

    /// Set the frame pointer (X29/FP)
    pub fn set_fp(&mut self, value: u64) {
        self.x[29] = value;
    }

    /// Get current exception level (0-3)
    pub fn el(&self) -> u8 {
        ((self.pstate >> 2) & 0x3) as u8
    }

    /// Set exception level
    pub fn set_el(&mut self, el: u8) {
        self.pstate = (self.pstate & !Self::PSTATE_EL_MASK) | (((el & 0x3) as u64) << 2);
    }

    /// Check if IRQs are masked
    pub fn irq_masked(&self) -> bool {
        (self.pstate & Self::PSTATE_I) != 0
    }

    /// Check if FIQs are masked
    pub fn fiq_masked(&self) -> bool {
        (self.pstate & Self::PSTATE_F) != 0
    }

    /// Get condition flags as (N, Z, C, V)
    pub fn flags(&self) -> (bool, bool, bool, bool) {
        (
            (self.pstate & Self::PSTATE_N) != 0,
            (self.pstate & Self::PSTATE_Z) != 0,
            (self.pstate & Self::PSTATE_C) != 0,
            (self.pstate & Self::PSTATE_V) != 0,
        )
    }

    /// Set condition flags
    pub fn set_flags(&mut self, n: bool, z: bool, c: bool, v: bool) {
        self.pstate &= !(Self::PSTATE_N | Self::PSTATE_Z | Self::PSTATE_C | Self::PSTATE_V);
        if n {
            self.pstate |= Self::PSTATE_N;
        }
        if z {
            self.pstate |= Self::PSTATE_Z;
        }
        if c {
            self.pstate |= Self::PSTATE_C;
        }
        if v {
            self.pstate |= Self::PSTATE_V;
        }
    }
}

/// AArch64 system registers.
#[derive(Clone, Debug, Default, Serialize, Deserialize, PartialEq, Eq)]
pub struct Aarch64SystemRegisters {
    /// System Control Register (EL1)
    pub sctlr_el1: u64,
    /// Translation Control Register (EL1)
    pub tcr_el1: u64,
    /// Translation Table Base Register 0 (EL1)
    pub ttbr0_el1: u64,
    /// Translation Table Base Register 1 (EL1)
    pub ttbr1_el1: u64,
    /// Memory Attribute Indirection Register (EL1)
    pub mair_el1: u64,
    /// Vector Base Address Register (EL1)
    pub vbar_el1: u64,
    /// Exception Syndrome Register (EL1)
    pub esr_el1: u64,
    /// Fault Address Register (EL1)
    pub far_el1: u64,
    /// Exception Link Register (EL1)
    pub elr_el1: u64,
    /// Saved Program Status Register (EL1)
    pub spsr_el1: u64,
    /// Stack Pointer (EL0)
    pub sp_el0: u64,
    /// Stack Pointer (EL1)
    pub sp_el1: u64,
    /// Thread ID Register (EL0, read-write)
    pub tpidr_el0: u64,
    /// Thread ID Register (EL1)
    pub tpidr_el1: u64,
    /// Thread ID Register (EL0, read-only)
    pub tpidrro_el0: u64,
    /// Counter-timer Physical Timer Control Register
    pub cntp_ctl_el0: u64,
    /// Counter-timer Physical Timer CompareValue Register
    pub cntp_cval_el0: u64,
    /// Counter-timer Virtual Timer Control Register
    pub cntv_ctl_el0: u64,
    /// Counter-timer Virtual Timer CompareValue Register
    pub cntv_cval_el0: u64,
    /// Complete software system-register state. Legacy fields above retain overlay
    /// authority for their named registers. Snapshots require this extension;
    /// `None` is available only to callers constructing a partial initial state.
    pub execution: Option<Box<Aarch64ExecutionState>>,
}

/// AArch64 state required for keyed authentication and exception return.
/// Keys and configuration are mandatory fields, never defaulted on decode.
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
pub struct Aarch64ExecutionState {
    pub features: u64,
    pub pauth: pauth::PauthConfig,
    pub sysregs: sysregs::SystemRegisters,
    pub sp_el2: u64,
    pub sp_el3: u64,
}

/// Complete AArch64 CPU state snapshot.
#[derive(Clone, Debug, Default, Serialize, Deserialize, PartialEq, Eq)]
pub struct Aarch64CpuState {
    pub regs: Aarch64Registers,
    pub sregs: Aarch64SystemRegisters,
}
