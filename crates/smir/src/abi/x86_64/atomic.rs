//! Internal scalar atomic-transaction callback ABI.

/// Operation numbers passed to [`super::GuestRegs::atomic_rmw_fn`]. These are
/// explicit ABI values, not the discriminants of the SMIR `AtomicOp` enum.
#[repr(u32)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum X86AtomicRmwOp {
    Add = 0,
    Or = 1,
    And = 2,
    Sub = 3,
    Xor = 4,
    Swap = 5,
    Neg = 6,
    Nand = 7,
    Max = 8,
    Min = 9,
    Umax = 10,
    Umin = 11,
}

impl X86AtomicRmwOp {
    pub const fn from_raw(value: u32) -> Option<Self> {
        match value {
            0 => Some(Self::Add),
            1 => Some(Self::Or),
            2 => Some(Self::And),
            3 => Some(Self::Sub),
            4 => Some(Self::Xor),
            5 => Some(Self::Swap),
            6 => Some(Self::Neg),
            7 => Some(Self::Nand),
            8 => Some(Self::Max),
            9 => Some(Self::Min),
            10 => Some(Self::Umax),
            11 => Some(Self::Umin),
            _ => None,
        }
    }

    const fn sign_extend(value: u64, shift: u32) -> i64 {
        ((value << shift) as i64) >> shift
    }

    /// Compute a replacement element modulo 2^(8 * size), with `size` in
    /// bytes. This pure arithmetic helper supplies no synchronization itself.
    pub const fn apply(self, old: u64, operand: u64, size: u32) -> Option<u64> {
        let (mask, shift) = match size {
            1 => (u8::MAX as u64, 56u32),
            2 => (u16::MAX as u64, 48u32),
            4 => (u32::MAX as u64, 32u32),
            8 => (u64::MAX, 0u32),
            _ => return None,
        };
        let old_m = old & mask;
        let op_m = operand & mask;
        let value = match self {
            Self::Add => old_m.wrapping_add(op_m),
            Self::Or => old_m | op_m,
            Self::And => old_m & op_m,
            Self::Sub => old_m.wrapping_sub(op_m),
            Self::Xor => old_m ^ op_m,
            Self::Swap => op_m,
            Self::Neg => 0u64.wrapping_sub(old_m),
            Self::Nand => !(old_m & op_m),
            Self::Max => {
                if Self::sign_extend(old_m, shift) >= Self::sign_extend(op_m, shift) {
                    old_m
                } else {
                    op_m
                }
            }
            Self::Min => {
                if Self::sign_extend(old_m, shift) <= Self::sign_extend(op_m, shift) {
                    old_m
                } else {
                    op_m
                }
            }
            Self::Umax => {
                if old_m >= op_m {
                    old_m
                } else {
                    op_m
                }
            }
            Self::Umin => {
                if old_m <= op_m {
                    old_m
                } else {
                    op_m
                }
            }
        };
        Some(value & mask)
    }
}

/// SysV two-eightbyte integer return: original zero-extended memory element
/// in RAX, success in RDX. On failure (`ok == 0`), the callback must not have
/// written guest memory or committed any architectural state.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct X86AtomicRmwRet {
    pub old_value: u64,
    pub ok: u64,
}

/// Exactly one sequentially consistent read-modify-write transaction over
/// `size` bytes at `addr`. Concurrent backends must synchronize this transaction
/// with every overlapping access; the canonical vCPU relies on its existing
/// serial MMU execution contract. A callback must not unwind across this ABI.
/// `operand` is the SMIR source value: a folded immediate materializer is
/// truncated to its declared width, whereas a GPR source retains all 64 bits.
/// The selected operation reduces its result modulo 2^(8 * size).
pub type X86AtomicRmwFn = unsafe extern "C" fn(
    ctx: *mut core::ffi::c_void,
    addr: u64,
    operand: u64,
    size: u32,
    operation: u32,
) -> X86AtomicRmwRet;

/// SysV two-eightbyte integer return for atomic compare-and-swap:
/// - `old_value`: zero-extended pre-CAS memory element in RAX
/// - `status`: in RDX — `0` = fault/code-page/non-RAM deopt (no state commit),
///   `1` = access completed & compare MISSED (`success = 0`),
///   `2` = access completed & compare MATCHED (`success = 1`).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct X86AtomicCasRet {
    pub old_value: u64,
    pub status: u64,
}

/// One sequentially consistent compare-and-swap over `size` bytes at `addr`
/// (`size` in `{1, 2, 4, 8}`).
pub type X86AtomicCasFn = unsafe extern "C" fn(
    ctx: *mut core::ffi::c_void,
    addr: u64,
    expected: u64,
    new_val: u64,
    size: u32,
) -> X86AtomicCasRet;
