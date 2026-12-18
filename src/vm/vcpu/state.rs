//! Backend-agnostic CPU state types.

use serde::{Deserialize, Serialize};

pub use rax_state::arm::aarch32::{Aarch32CpuState, Aarch32Registers, Aarch32SystemRegisters};
pub use rax_state::arm::aarch64::Aarch64Registers;
pub use rax_state::arm::cortex_m::{CortexMCpuState, CortexMRegisters, CortexMSystemRegisters};
pub use rax_state::ebpf::EbpfCpuState;
pub use rax_state::hexagon::{HexagonCpuState, HexagonRegisters};
pub use rax_state::riscv::{RiscVCpuState, RiscVRegisters, RiscVVectorState};
pub use rax_state::x86_64::{DescriptorTable, Registers, Segment, SystemRegisters, X86_64CpuState};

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
    pub pauth: crate::isa::arm::aarch64::pauth::PauthConfig,
    pub sysregs: crate::isa::arm::aarch64::sysregs::SystemRegisters,
    pub sp_el2: u64,
    pub sp_el3: u64,
}

/// Complete AArch64 CPU state snapshot.
#[derive(Clone, Debug, Default, Serialize, Deserialize, PartialEq, Eq)]
pub struct Aarch64CpuState {
    pub regs: Aarch64Registers,
    pub sregs: Aarch64SystemRegisters,
}

/// Architecture-specific CPU state snapshot.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub enum CpuState {
    X86_64(X86_64CpuState),
    Hexagon(HexagonCpuState),
    Aarch64(Aarch64CpuState),
    Aarch32(Aarch32CpuState),
    CortexM(CortexMCpuState),
    RiscV(RiscVCpuState),
    Ebpf(EbpfCpuState),
}

impl CpuState {
    /// The architecture-appropriate program counter / instruction pointer.
    pub fn pc(&self) -> u64 {
        match self {
            CpuState::X86_64(s) => s.regs.rip,
            CpuState::Hexagon(s) => s.regs.pc() as u64,
            CpuState::Aarch64(s) => s.regs.pc,
            CpuState::Aarch32(s) => s.regs.pc as u64,
            CpuState::CortexM(s) => s.regs.pc as u64,
            CpuState::RiscV(s) => s.regs.pc,
            CpuState::Ebpf(s) => s.regs.pc,
        }
    }

    pub fn x86_64(regs: Registers, sregs: SystemRegisters) -> Self {
        CpuState::X86_64(X86_64CpuState { regs, sregs })
    }

    pub fn hexagon(regs: HexagonRegisters) -> Self {
        CpuState::Hexagon(HexagonCpuState { regs })
    }

    pub fn riscv(regs: RiscVRegisters) -> Self {
        CpuState::RiscV(RiscVCpuState { regs })
    }

    pub fn ebpf(regs: crate::isa::ebpf::EbpfRegisters) -> Self {
        CpuState::Ebpf(EbpfCpuState { regs })
    }

    pub fn as_ebpf(&self) -> Option<&EbpfCpuState> {
        match self {
            CpuState::Ebpf(state) => Some(state),
            _ => None,
        }
    }

    pub fn as_riscv(&self) -> Option<&RiscVCpuState> {
        match self {
            CpuState::RiscV(state) => Some(state),
            _ => None,
        }
    }

    pub fn aarch64(regs: Aarch64Registers, sregs: Aarch64SystemRegisters) -> Self {
        CpuState::Aarch64(Aarch64CpuState { regs, sregs })
    }

    pub fn aarch32(regs: Aarch32Registers, sregs: Aarch32SystemRegisters) -> Self {
        CpuState::Aarch32(Aarch32CpuState { regs, sregs })
    }

    pub fn cortex_m(regs: CortexMRegisters, sregs: CortexMSystemRegisters) -> Self {
        CpuState::CortexM(CortexMCpuState { regs, sregs })
    }

    pub fn as_aarch64(&self) -> Option<&Aarch64CpuState> {
        match self {
            CpuState::Aarch64(state) => Some(state),
            _ => None,
        }
    }

    pub fn as_aarch32(&self) -> Option<&Aarch32CpuState> {
        match self {
            CpuState::Aarch32(state) => Some(state),
            _ => None,
        }
    }

    pub fn as_cortex_m(&self) -> Option<&CortexMCpuState> {
        match self {
            CpuState::CortexM(state) => Some(state),
            _ => None,
        }
    }
}
