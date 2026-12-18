use serde::{Deserialize, Serialize};

/// RISC-V architectural register file (RV32/RV64; values stored XLEN-wide,
/// zero-extended to 64 bits on RV32).
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct RiscVRegisters {
    /// Integer registers `x0..x31` (`x0` is hardwired zero).
    pub x: [u64; 32],
    /// Program counter.
    pub pc: u64,
    /// Floating-point registers `f0..f31` (raw bits, NaN-boxed for single).
    pub f: [u64; 32],
    /// Floating-point control/status (`frm` || `fflags`).
    pub fcsr: u32,
    /// Optional HTIF `tohost` physical address for bare-metal test harnesses.
    #[serde(default)]
    pub tohost_addr: Option<u64>,
    /// Current privilege level: 0 (U), 1 (S), or 3 (M). `None` leaves the
    /// hart's privilege unchanged when the state is installed.
    #[serde(default)]
    pub privilege: Option<u8>,
    /// Control and status registers as (CSR number, value) pairs: the trap,
    /// delegation, and counter-enable CSRs the hart models, its read-only
    /// identification CSRs and counters, and any vendor CSRs it keeps. The
    /// views (`sstatus`, `sie`, `sip`), `fcsr` and its views, and the vector
    /// CSRs are carried elsewhere. Installing the state writes each listed
    /// CSR with its WARL rules; unlisted CSRs keep their values.
    #[serde(default)]
    pub csrs: Vec<(u16, u64)>,
    /// Vector extension state; `None` leaves the vector unit unchanged.
    #[serde(default)]
    pub vector: Option<RiscVVectorState>,
}

/// RISC-V vector extension state.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct RiscVVectorState {
    /// `vl`.
    pub vl: u64,
    /// `vtype` (including `vill`).
    pub vtype: u64,
    /// `vstart`.
    pub vstart: u64,
    /// `vxrm` (fixed-point rounding mode, 2 bits).
    pub vxrm: u8,
    /// `vxsat` (fixed-point saturation flag, 1 bit).
    pub vxsat: u8,
    /// The register file `v0..v31`, `vlenb` bytes each, element bytes in
    /// memory (little-endian) order.
    pub v: Vec<u8>,
}

impl Default for RiscVRegisters {
    fn default() -> Self {
        RiscVRegisters {
            x: [0u64; 32],
            pc: 0,
            f: [0u64; 32],
            fcsr: 0,
            tohost_addr: None,
            privilege: None,
            csrs: Vec::new(),
            vector: None,
        }
    }
}

impl RiscVRegisters {
    /// Program counter.
    pub fn pc(&self) -> u64 {
        self.pc
    }
    /// Set the program counter.
    pub fn set_pc(&mut self, pc: u64) {
        self.pc = pc;
    }
}

/// Complete RISC-V CPU state snapshot.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct RiscVCpuState {
    pub regs: RiscVRegisters,
}
