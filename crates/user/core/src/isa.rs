//! Guest architectures shared by CPU adapters and process ABIs.

use std::fmt;

/// Guest instruction-set architectures supported by user-mode emulation.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Isa {
    /// x86-64 (AMD64 / Intel 64) in 64-bit mode.
    X86_64,
    /// ARMv8-A and later in AArch64 state.
    Aarch64,
    /// 64-bit RISC-V (RV64GC plus the extensions the core implements).
    Riscv64,
    /// ARMv7-A and later in AArch32 state (ARM and Thumb).
    Arm,
}

impl Isa {
    /// Canonical short name (`uname -m` spelling on Linux).
    pub fn name(self) -> &'static str {
        match self {
            Isa::X86_64 => "x86_64",
            Isa::Aarch64 => "aarch64",
            Isa::Riscv64 => "riscv64",
            Isa::Arm => "arm",
        }
    }
}

impl fmt::Display for Isa {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.name())
    }
}
