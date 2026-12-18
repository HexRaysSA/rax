use crate::{Isa, Xlen};

/// Configuration of a RISC-V hart.
#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct RiscVConfig {
    /// Register width.
    pub xlen: Xlen,
    /// Enabled extensions.
    pub isa: Isa,
}

impl Default for RiscVConfig {
    fn default() -> Self {
        RiscVConfig {
            xlen: Xlen::Rv64,
            isa: Isa::rv64gc(),
        }
    }
}

impl RiscVConfig {
    /// Standard RV64GC configuration.
    pub fn rv64gc() -> Self {
        RiscVConfig::default()
    }

    /// RV32 with the given ISA.
    pub fn rv32(isa: Isa) -> Self {
        RiscVConfig {
            xlen: Xlen::Rv32,
            isa,
        }
    }
}
