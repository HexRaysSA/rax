/// Privilege level of the hart. Native code stores its number as a byte.
#[derive(
    Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, serde::Serialize, serde::Deserialize,
)]
#[repr(u8)]
pub enum Priv {
    /// User mode.
    User = 0,
    /// Supervisor mode.
    Supervisor = 1,
    /// Machine mode.
    Machine = 3,
}

/// Standard RISC-V trap cause codes.
pub mod cause {
    /// Instruction address misaligned.
    pub const INSTR_MISALIGNED: u64 = 0;
    /// Instruction access fault.
    pub const INSTR_ACCESS_FAULT: u64 = 1;
    /// Illegal instruction.
    pub const ILLEGAL_INSTR: u64 = 2;
    /// Breakpoint.
    pub const BREAKPOINT: u64 = 3;
    /// Load address misaligned.
    pub const LOAD_MISALIGNED: u64 = 4;
    /// Load access fault.
    pub const LOAD_ACCESS_FAULT: u64 = 5;
    /// Store/AMO address misaligned.
    pub const STORE_MISALIGNED: u64 = 6;
    /// Store/AMO access fault.
    pub const STORE_ACCESS_FAULT: u64 = 7;
    /// Environment call from U-mode.
    pub const ECALL_U: u64 = 8;
    /// Environment call from S-mode.
    pub const ECALL_S: u64 = 9;
    /// Environment call from M-mode.
    pub const ECALL_M: u64 = 11;
    /// Instruction page fault.
    pub const INSTR_PAGE_FAULT: u64 = 12;
    /// Load page fault.
    pub const LOAD_PAGE_FAULT: u64 = 13;
    /// Store or AMO page fault.
    pub const STORE_PAGE_FAULT: u64 = 15;
    /// Machine software interrupt.
    pub const INT_M_SOFTWARE: u64 = 3;
    /// Machine timer interrupt.
    pub const INT_M_TIMER: u64 = 7;
    /// Machine external interrupt.
    pub const INT_M_EXTERNAL: u64 = 11;
    /// Supervisor software interrupt.
    pub const INT_S_SOFTWARE: u64 = 1;
    /// Supervisor timer interrupt.
    pub const INT_S_TIMER: u64 = 5;
    /// Supervisor external interrupt.
    pub const INT_S_EXTERNAL: u64 = 9;
}

/// A trap raised while executing an instruction or accepting an interrupt.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Trap {
    /// Cause code (see [`cause`]).
    pub cause: u64,
    /// Trap value (`mtval`): faulting address or instruction bits.
    pub tval: u64,
}

impl Trap {
    /// Illegal instruction carrying the offending encoding in `tval`.
    pub fn illegal(raw: u32) -> Self {
        Trap {
            cause: cause::ILLEGAL_INSTR,
            tval: raw as u64,
        }
    }
}

/// How control left an executed instruction.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RiscVExit {
    /// Instruction retired normally; continue execution.
    Continue,
    /// `ECALL` executed; the embedder services the environment call.
    Ecall,
    /// `EBREAK` executed.
    Ebreak,
    /// `WFI` executed (treated as a hint).
    Wfi,
    /// A trap was raised and delivered to the trap vector.
    Trap(Trap),
}
