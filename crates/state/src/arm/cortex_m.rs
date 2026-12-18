use serde::{Deserialize, Serialize};

/// Cortex-M core registers.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct CortexMRegisters {
    /// General-purpose registers R0-R12
    pub r: [u32; 13],
    /// Main Stack Pointer (MSP) - R13 when using MSP
    pub msp: u32,
    /// Process Stack Pointer (PSP) - R13 when using PSP
    pub psp: u32,
    /// Link Register (R14/LR)
    pub lr: u32,
    /// Program Counter (R15/PC)
    pub pc: u32,
    /// Program Status Register (combines APSR, IPSR, EPSR)
    pub xpsr: u32,
    /// CONTROL register
    pub control: u32,
    /// Priority Mask Register
    pub primask: u32,
    /// Fault Mask Register (ARMv7-M and later)
    pub faultmask: u32,
    /// Base Priority Register (ARMv7-M and later)
    pub basepri: u32,
    /// FP registers S0-S31 (if FPU present, ARMv7-M and later)
    pub s: [u32; 32],
    /// Floating-point Status and Control Register
    pub fpscr: u32,
}

impl Default for CortexMRegisters {
    fn default() -> Self {
        CortexMRegisters {
            r: [0u32; 13],
            msp: 0,
            psp: 0,
            lr: 0xFFFF_FFFF, // Reset value indicating return to Thread mode
            pc: 0,
            xpsr: 0x0100_0000, // Thumb bit set (Cortex-M only runs Thumb)
            control: 0,
            primask: 0,
            faultmask: 0,
            basepri: 0,
            s: [0u32; 32],
            fpscr: 0,
        }
    }
}

// xPSR bit definitions for Cortex-M
impl CortexMRegisters {
    // APSR (Application PSR) - condition flags
    pub const XPSR_N: u32 = 1 << 31; // Negative
    pub const XPSR_Z: u32 = 1 << 30; // Zero
    pub const XPSR_C: u32 = 1 << 29; // Carry
    pub const XPSR_V: u32 = 1 << 28; // Overflow
    pub const XPSR_Q: u32 = 1 << 27; // Saturation (DSP extension)

    // GE flags (ARMv7E-M with DSP)
    pub const XPSR_GE_MASK: u32 = 0xF << 16;

    // ICI/IT state (for interrupt-continuable instructions and IT blocks)
    pub const XPSR_ICI_IT_MASK: u32 = 0x0600FC00;

    // EPSR
    pub const XPSR_T: u32 = 1 << 24; // Thumb bit (always 1 on Cortex-M)

    // IPSR - exception number
    pub const XPSR_EXCEPTION_MASK: u32 = 0x1FF;

    // CONTROL register bits
    pub const CONTROL_NPRIV: u32 = 1 << 0; // Thread mode privilege (0=privileged, 1=unprivileged)
    pub const CONTROL_SPSEL: u32 = 1 << 1; // Stack pointer select (0=MSP, 1=PSP)
    pub const CONTROL_FPCA: u32 = 1 << 2; // FP context active (M4F+)

    // Special EXC_RETURN values
    pub const EXC_RETURN_HANDLER_MSP: u32 = 0xFFFFFFF1;
    pub const EXC_RETURN_THREAD_MSP: u32 = 0xFFFFFFF9;
    pub const EXC_RETURN_THREAD_PSP: u32 = 0xFFFFFFFD;
    // With FPU (M4F+)
    pub const EXC_RETURN_HANDLER_MSP_FP: u32 = 0xFFFFFFE1;
    pub const EXC_RETURN_THREAD_MSP_FP: u32 = 0xFFFFFFE9;
    pub const EXC_RETURN_THREAD_PSP_FP: u32 = 0xFFFFFFED;

    // Exception numbers
    pub const EXC_RESET: u32 = 1;
    pub const EXC_NMI: u32 = 2;
    pub const EXC_HARDFAULT: u32 = 3;
    pub const EXC_MEMMANAGE: u32 = 4;
    pub const EXC_BUSFAULT: u32 = 5;
    pub const EXC_USAGEFAULT: u32 = 6;
    pub const EXC_SVCALL: u32 = 11;
    pub const EXC_DEBUGMON: u32 = 12;
    pub const EXC_PENDSV: u32 = 14;
    pub const EXC_SYSTICK: u32 = 15;
    pub const EXC_IRQ0: u32 = 16; // First external IRQ

    /// Get current stack pointer based on CONTROL.SPSEL
    pub fn sp(&self) -> u32 {
        if (self.control & Self::CONTROL_SPSEL) != 0 {
            self.psp
        } else {
            self.msp
        }
    }

    /// Set current stack pointer based on CONTROL.SPSEL
    pub fn set_sp(&mut self, value: u32) {
        if (self.control & Self::CONTROL_SPSEL) != 0 {
            self.psp = value;
        } else {
            self.msp = value;
        }
    }

    /// Check if in privileged mode
    pub fn is_privileged(&self) -> bool {
        // In Handler mode, always privileged
        // In Thread mode, check CONTROL.nPRIV
        self.in_handler_mode() || (self.control & Self::CONTROL_NPRIV) == 0
    }

    /// Check if in handler mode (processing an exception)
    pub fn in_handler_mode(&self) -> bool {
        (self.xpsr & Self::XPSR_EXCEPTION_MASK) != 0
    }

    /// Check if in thread mode
    pub fn in_thread_mode(&self) -> bool {
        !self.in_handler_mode()
    }

    /// Get current exception number (0 if in thread mode)
    pub fn exception_number(&self) -> u32 {
        self.xpsr & Self::XPSR_EXCEPTION_MASK
    }

    /// Get condition flags as (N, Z, C, V)
    pub fn flags(&self) -> (bool, bool, bool, bool) {
        (
            (self.xpsr & Self::XPSR_N) != 0,
            (self.xpsr & Self::XPSR_Z) != 0,
            (self.xpsr & Self::XPSR_C) != 0,
            (self.xpsr & Self::XPSR_V) != 0,
        )
    }

    /// Set condition flags
    pub fn set_flags(&mut self, n: bool, z: bool, c: bool, v: bool) {
        self.xpsr &= !(Self::XPSR_N | Self::XPSR_Z | Self::XPSR_C | Self::XPSR_V);
        if n {
            self.xpsr |= Self::XPSR_N;
        }
        if z {
            self.xpsr |= Self::XPSR_Z;
        }
        if c {
            self.xpsr |= Self::XPSR_C;
        }
        if v {
            self.xpsr |= Self::XPSR_V;
        }
    }

    /// Check if using PSP
    pub fn using_psp(&self) -> bool {
        (self.control & Self::CONTROL_SPSEL) != 0
    }
}

/// Cortex-M system registers (SCS - System Control Space).
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct CortexMSystemRegisters {
    /// Interrupt Control and State Register
    pub icsr: u32,
    /// Vector Table Offset Register
    pub vtor: u32,
    /// Application Interrupt and Reset Control Register
    pub aircr: u32,
    /// System Control Register
    pub scr: u32,
    /// Configuration and Control Register
    pub ccr: u32,
    /// System Handler Priority Registers
    pub shpr: [u32; 3],
    /// System Handler Control and State Register
    pub shcsr: u32,
    /// Configurable Fault Status Register
    pub cfsr: u32,
    /// HardFault Status Register
    pub hfsr: u32,
    /// Debug Fault Status Register
    pub dfsr: u32,
    /// MemManage Fault Address Register
    pub mmfar: u32,
    /// BusFault Address Register
    pub bfar: u32,
    /// Auxiliary Fault Status Register
    pub afsr: u32,
    /// Coprocessor Access Control Register
    pub cpacr: u32,
}

impl Default for CortexMSystemRegisters {
    /// The reset values: AIRCR reads VECTKEYSTAT with PRIGROUP 0, and
    /// CCR.STKALIGN is 1 (8-byte exception frame alignment, the Cortex-M4
    /// reset value); every other register is zero.
    fn default() -> Self {
        CortexMSystemRegisters {
            icsr: 0,
            vtor: 0,
            aircr: 0xFA05_0000,
            scr: 0,
            ccr: 0x0000_0200,
            shpr: [0; 3],
            shcsr: 0,
            cfsr: 0,
            hfsr: 0,
            dfsr: 0,
            mmfar: 0,
            bfar: 0,
            afsr: 0,
            cpacr: 0,
        }
    }
}

/// Complete Cortex-M CPU state snapshot.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct CortexMCpuState {
    pub regs: CortexMRegisters,
    pub sregs: CortexMSystemRegisters,
}
