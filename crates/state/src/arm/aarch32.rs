use serde::{Deserialize, Serialize};

/// AArch32 (ARM32) general-purpose registers.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Aarch32Registers {
    /// General-purpose registers R0-R12
    pub r: [u32; 13],
    /// Stack pointer (R13/SP)
    pub sp: u32,
    /// Link register (R14/LR)
    pub lr: u32,
    /// Program counter (R15/PC)
    pub pc: u32,
    /// Current Program Status Register
    pub cpsr: u32,
    /// Saved Program Status Register (for exception modes)
    pub spsr: u32,
    /// VFP/NEON single-precision registers S0-S31 (or D0-D15 pairs)
    pub s: [u32; 32],
    /// VFP/NEON double-precision high registers D16-D31 (ARMv7 NEON)
    pub d_high: [u64; 16],
    /// Floating-point Status and Control Register
    pub fpscr: u32,
}

impl Default for Aarch32Registers {
    fn default() -> Self {
        Aarch32Registers {
            r: [0u32; 13],
            sp: 0,
            lr: 0,
            pc: 0,
            cpsr: 0x1D3, // Supervisor mode, IRQ/FIQ disabled, ARM state
            spsr: 0,
            s: [0u32; 32],
            d_high: [0u64; 16],
            fpscr: 0,
        }
    }
}

// CPSR bit definitions for AArch32
impl Aarch32Registers {
    // Condition flags
    pub const CPSR_N: u32 = 1 << 31; // Negative
    pub const CPSR_Z: u32 = 1 << 30; // Zero
    pub const CPSR_C: u32 = 1 << 29; // Carry
    pub const CPSR_V: u32 = 1 << 28; // Overflow
    pub const CPSR_Q: u32 = 1 << 27; // Saturation (sticky)

    // IT block state (Thumb-2)
    pub const CPSR_IT_MASK: u32 = 0x0600FC00; // IT[7:0] in bits [26:25,15:10]

    // GE flags for SIMD
    pub const CPSR_GE_MASK: u32 = 0xF << 16;

    // Execution state and interrupts
    pub const CPSR_E: u32 = 1 << 9; // Endianness (0=LE, 1=BE)
    pub const CPSR_A: u32 = 1 << 8; // Async abort mask
    pub const CPSR_I: u32 = 1 << 7; // IRQ mask
    pub const CPSR_F: u32 = 1 << 6; // FIQ mask
    pub const CPSR_T: u32 = 1 << 5; // Thumb state

    // Processor modes
    pub const MODE_USR: u8 = 0b10000; // User
    pub const MODE_FIQ: u8 = 0b10001; // FIQ
    pub const MODE_IRQ: u8 = 0b10010; // IRQ
    pub const MODE_SVC: u8 = 0b10011; // Supervisor
    pub const MODE_MON: u8 = 0b10110; // Monitor (TrustZone)
    pub const MODE_ABT: u8 = 0b10111; // Abort
    pub const MODE_HYP: u8 = 0b11010; // Hypervisor
    pub const MODE_UND: u8 = 0b11011; // Undefined
    pub const MODE_SYS: u8 = 0b11111; // System

    /// Check if in Thumb state
    pub fn is_thumb(&self) -> bool {
        (self.cpsr & Self::CPSR_T) != 0
    }

    /// Set Thumb state
    pub fn set_thumb(&mut self, thumb: bool) {
        if thumb {
            self.cpsr |= Self::CPSR_T;
        } else {
            self.cpsr &= !Self::CPSR_T;
        }
    }

    /// Get processor mode (lower 5 bits of CPSR)
    pub fn mode(&self) -> u8 {
        (self.cpsr & 0x1F) as u8
    }

    /// Set processor mode
    pub fn set_mode(&mut self, mode: u8) {
        self.cpsr = (self.cpsr & !0x1F) | ((mode & 0x1F) as u32);
    }

    /// Check if IRQs are masked
    pub fn irq_masked(&self) -> bool {
        (self.cpsr & Self::CPSR_I) != 0
    }

    /// Check if FIQs are masked
    pub fn fiq_masked(&self) -> bool {
        (self.cpsr & Self::CPSR_F) != 0
    }

    /// Get condition flags as (N, Z, C, V)
    pub fn flags(&self) -> (bool, bool, bool, bool) {
        (
            (self.cpsr & Self::CPSR_N) != 0,
            (self.cpsr & Self::CPSR_Z) != 0,
            (self.cpsr & Self::CPSR_C) != 0,
            (self.cpsr & Self::CPSR_V) != 0,
        )
    }

    /// Set condition flags
    pub fn set_flags(&mut self, n: bool, z: bool, c: bool, v: bool) {
        self.cpsr &= !(Self::CPSR_N | Self::CPSR_Z | Self::CPSR_C | Self::CPSR_V);
        if n {
            self.cpsr |= Self::CPSR_N;
        }
        if z {
            self.cpsr |= Self::CPSR_Z;
        }
        if c {
            self.cpsr |= Self::CPSR_C;
        }
        if v {
            self.cpsr |= Self::CPSR_V;
        }
    }

    /// Get GE flags for SIMD byte operations
    pub fn ge_flags(&self) -> u8 {
        ((self.cpsr >> 16) & 0xF) as u8
    }

    /// Set GE flags
    pub fn set_ge_flags(&mut self, ge: u8) {
        self.cpsr = (self.cpsr & !Self::CPSR_GE_MASK) | (((ge & 0xF) as u32) << 16);
    }

    /// Check if in a privileged mode
    pub fn is_privileged(&self) -> bool {
        self.mode() != Self::MODE_USR
    }

    /// Get big-endian state
    pub fn is_big_endian(&self) -> bool {
        (self.cpsr & Self::CPSR_E) != 0
    }
}

/// AArch32 system registers (CP15).
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct Aarch32SystemRegisters {
    /// System Control Register (SCTLR)
    pub sctlr: u32,
    /// Translation Table Base Register 0
    pub ttbr0: u32,
    /// Translation Table Base Register 1
    pub ttbr1: u32,
    /// Translation Table Base Control Register
    pub ttbcr: u32,
    /// Domain Access Control Register
    pub dacr: u32,
    /// Data Fault Status Register
    pub dfsr: u32,
    /// Instruction Fault Status Register
    pub ifsr: u32,
    /// Data Fault Address Register
    pub dfar: u32,
    /// Instruction Fault Address Register
    pub ifar: u32,
    /// Vector Base Address Register
    pub vbar: u32,
    /// Context ID Register
    pub contextidr: u32,
    /// Primary Region Remap Register
    pub prrr: u32,
    /// Normal Memory Remap Register
    pub nmrr: u32,
}

/// Public AArch32 register projection. Additional banked/CP15/FP controls and
/// backend execution state require a complete backend context, such as
/// `Aarch32Vcpu::save_context`.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct Aarch32CpuState {
    pub regs: Aarch32Registers,
    pub sregs: Aarch32SystemRegisters,
}
