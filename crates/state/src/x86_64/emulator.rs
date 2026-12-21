//! Software CPU checkpoint records and reset values shared with x86-64 execution.

use serde::{Deserialize, Serialize};

// The family-6 profile enables fast strings and MONITOR at reset.
// BTS and PEBS are unavailable, so their read-only bits are set.
const MISC_ENABLE_FAST_STRING: u64 = 1 << 0;
const MISC_ENABLE_BTS_UNAVAILABLE: u64 = 1 << 11;
const MISC_ENABLE_PEBS_UNAVAILABLE: u64 = 1 << 12;
const MISC_ENABLE_MONITOR: u64 = 1 << 18;
const MISC_ENABLE_READ_ONLY: u64 = MISC_ENABLE_BTS_UNAVAILABLE | MISC_ENABLE_PEBS_UNAVAILABLE;
pub const IA32_MISC_ENABLE_RESET: u64 =
    MISC_ENABLE_FAST_STRING | MISC_ENABLE_READ_ONLY | MISC_ENABLE_MONITOR;

/// Architectural IA32_PAT reset image: WB, WT, UC-, UC repeated twice.
pub const IA32_PAT_RESET: u64 = 0x0007_0406_0007_0406;

/// x87 FPU state for snapshots
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct FpuSnapshot {
    pub control_word: u16,
    pub status_word: u16,
    pub tag_word: u16,
    pub data_ptr: u64,
    pub instr_ptr: u64,
    pub last_opcode: u16,
    /// Physical registers R0-R7 in the exact 80-bit memory encoding.
    pub st: [[u8; 10]; 8],
    pub top: u8,
}

impl Default for FpuSnapshot {
    fn default() -> Self {
        FpuSnapshot {
            control_word: 0x037F,
            status_word: 0,
            tag_word: 0xFFFF,
            data_ptr: 0,
            instr_ptr: 0,
            last_opcode: 0,
            st: [[0; 10]; 8],
            top: 0,
        }
    }
}

/// Lazy flags state for snapshots
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct LazyFlagsSnapshot {
    /// 0=None, 1=Add, 2=Sub, 3=Logic, 4=Inc, 5=Dec
    pub op: u8,
    pub result: u64,
    pub src: u64,
    pub dst: u64,
    pub size: u8,
}

impl Default for LazyFlagsSnapshot {
    fn default() -> Self {
        LazyFlagsSnapshot {
            op: 0, // None
            result: 0,
            src: 0,
            dst: 0,
            size: 4,
        }
    }
}

/// Extended CPU state specific to the emulator
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct EmulatorState {
    pub fpu: FpuSnapshot,
    pub lazy_flags: LazyFlagsSnapshot,
    pub kernel_gs_base: u64,
    #[serde(default)]
    pub tsc_adjust: u64,
    #[serde(default)]
    pub tsc_aux: u32,
    #[serde(default = "default_misc_enable")]
    pub misc_enable: u64,
    #[serde(default = "default_pat")]
    pub pat: u64,
    #[serde(default)]
    pub umwait_control: u64,
    pub pkru: u32,
    #[serde(default = "default_mxcsr")]
    pub mxcsr: u32,
    pub halted: bool,
    /// Emulator-private STI interrupt shadow.
    #[serde(default)]
    pub interrupt_inhibit: bool,
}

fn default_mxcsr() -> u32 {
    0x1F80
}

fn default_misc_enable() -> u64 {
    IA32_MISC_ENABLE_RESET
}

fn default_pat() -> u64 {
    IA32_PAT_RESET
}

impl Default for EmulatorState {
    fn default() -> Self {
        EmulatorState {
            fpu: FpuSnapshot::default(),
            lazy_flags: LazyFlagsSnapshot::default(),
            kernel_gs_base: 0,
            tsc_adjust: 0,
            tsc_aux: 0,
            misc_enable: default_misc_enable(),
            pat: default_pat(),
            umwait_control: 0,
            pkru: 0,
            mxcsr: default_mxcsr(),
            halted: false,
            interrupt_inhibit: false,
        }
    }
}
