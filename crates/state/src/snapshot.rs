//! Backend-agnostic CPU state types.

use serde::{Deserialize, Serialize};

pub use crate::arm::aarch32::{Aarch32CpuState, Aarch32Registers, Aarch32SystemRegisters};
pub use crate::arm::aarch64::{
    Aarch64CpuState, Aarch64ExecutionState, Aarch64Registers, Aarch64SystemRegisters,
};
pub use crate::arm::cortex_m::{CortexMCpuState, CortexMRegisters, CortexMSystemRegisters};
pub use crate::ebpf::EbpfCpuState;
pub use crate::hexagon::{HexagonCpuState, HexagonRegisters};
pub use crate::riscv::{RiscVCpuState, RiscVRegisters, RiscVVectorState};
pub use crate::x86_64::{DescriptorTable, Registers, Segment, SystemRegisters, X86_64CpuState};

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

/// Public CPU state and the emulator projection for one checkpoint entry.
/// Backend-private execution state travels in a separate context record.
#[derive(Clone, Debug)]
pub struct CpuSnapshot {
    pub state: CpuState,
    pub emulator: crate::x86_64::emulator::EmulatorState,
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

    pub fn ebpf(regs: crate::ebpf::EbpfRegisters) -> Self {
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
