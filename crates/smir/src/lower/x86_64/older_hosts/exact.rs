//! Fused operations for operands that the steps of [`super::fused`] do not cover.
//!
//! Native code calls [`entry`]. The function behind it has the results and exceptions of
//! the FMA instructions, with integer arithmetic.

use rax_model_riscv::float::{F32, F64, RoundingMode, fflags, sf_fma};

use super::fused::{ADDEND, CONTROL, Fused, MULTIPLICAND, MULTIPLIER, RESULT};

/// Slots that [`fused_lanes`] uses, up to its result.
const SLOTS: usize = RESULT as usize + 1;

// Bits of MXCSR.
const INVALID: u32 = 1 << 0;
const DENORMAL: u32 = 1 << 1;
const OVERFLOW: u32 = 1 << 3;
const UNDERFLOW: u32 = 1 << 4;
const INEXACT: u32 = 1 << 5;
const DENORMALS_ARE_ZERO: u32 = 1 << 6;
const FLUSH_TO_ZERO: u32 = 1 << 15;

/// Masks of the fields of a number.
#[derive(Clone, Copy)]
struct Format {
    sign: u64,
    exponent: u64,
    /// The highest bit of the fraction, which is clear in a signaling NaN.
    quiet: u64,
}

const SINGLE: Format = Format {
    sign: 1 << 31,
    exponent: 0xFF << 23,
    quiet: 1 << 22,
};
const DOUBLE: Format = Format {
    sign: 1 << 63,
    exponent: 0x7FF << 52,
    quiet: 1 << 51,
};

impl Format {
    fn magnitude(self, bits: u64) -> u64 {
        bits & (self.sign - 1)
    }

    fn is_nan(self, bits: u64) -> bool {
        self.magnitude(bits) > self.exponent
    }

    fn is_denormal(self, bits: u64) -> bool {
        bits & self.exponent == 0 && self.magnitude(bits) != 0
    }

    /// Smallest number that is no denormal.
    fn least_normal(self) -> u64 {
        self.exponent & self.exponent.wrapping_neg()
    }
}

/// `±first * second ± addend` with one rounding, and the exceptions in MXCSR.
///
/// See the Intel SDM, Vol. 1, 14.5.2 and 14.5.3, for the operand that gives a NaN.
fn fused(
    [mut first, second, mut addend]: [u64; 3],
    is_double: bool,
    [negates_product, subtracts]: [bool; 2],
    mxcsr: u32,
) -> (u64, u32) {
    let format = if is_double { DOUBLE } else { SINGLE };
    let operands = [first, second, addend];
    if let Some(nan) = operands.into_iter().find(|bits| format.is_nan(*bits)) {
        let is_signaling = |bits: &u64| format.is_nan(*bits) && bits & format.quiet == 0;
        let exceptions = u32::from(operands.iter().any(is_signaling)) * INVALID;
        return (nan | format.quiet, exceptions);
    }
    if negates_product {
        first ^= format.sign;
    }
    if subtracts {
        addend ^= format.sign;
    }
    let mut exceptions = 0;
    let operands = [first, second, addend].map(|bits| {
        if !format.is_denormal(bits) {
            return bits;
        }
        if mxcsr & DENORMALS_ARE_ZERO != 0 {
            return bits & format.sign;
        }
        exceptions |= DENORMAL;
        bits
    });
    let mode = match mxcsr >> 13 & 3 {
        0 => RoundingMode::Rne,
        1 => RoundingMode::Rdn,
        2 => RoundingMode::Rup,
        _ => RoundingMode::Rtz,
    };
    let [first, second, addend] = operands;
    let mut raised = 0;
    let size = if is_double { F64 } else { F32 };
    let mut result = sf_fma(size, first, second, addend, mode, &mut raised);
    if format.is_nan(result) {
        // The default NaN is negative. The exception for the operands comes first.
        return (format.sign | format.exponent | format.quiet, INVALID);
    }
    for (flag, exception) in [
        (fflags::OF, OVERFLOW),
        (fflags::UF, UNDERFLOW),
        (fflags::NX, INEXACT),
    ] {
        if raised & flag != 0 {
            exceptions |= exception;
        }
    }
    // A result that was tiny can be the smallest normal number after its rounding.
    let is_tiny = format.is_denormal(result)
        || exceptions & UNDERFLOW != 0 && format.magnitude(result) <= format.least_normal();
    if is_tiny && mxcsr & FLUSH_TO_ZERO != 0 {
        result &= format.sign;
        exceptions |= UNDERFLOW | INEXACT;
    }
    (result, exceptions)
}

/// Calculate the elements in the operand slots, with the MXCSR in its slot.
fn fused_lanes(slots: &mut [[u64; 2]; SLOTS], descriptor: u32) {
    let operation = Fused::from_descriptor(descriptor);
    let bits = if operation.is_double { 64 } else { 32 };
    let lanes = if operation.is_scalar { 1 } else { 128 / bits };
    let element = |slot: [u64; 2], lane: usize| {
        let value = slot[lane * bits / 64] >> (lane * bits % 64);
        if operation.is_double {
            value
        } else {
            value & u64::from(u32::MAX)
        }
    };
    let mxcsr = slots[CONTROL as usize][0] as u32;
    let mut result = [0u64; 2];
    let mut exceptions = 0;
    for lane in 0..lanes {
        let operands =
            [MULTIPLICAND, MULTIPLIER, ADDEND].map(|slot| element(slots[slot as usize], lane));
        let signs = [operation.negates_product, operation.subtracts[lane % 2]];
        let (value, raised) = fused(operands, operation.is_double, signs, mxcsr);
        result[lane * bits / 64] |= value << (lane * bits % 64);
        exceptions |= raised;
    }
    slots[RESULT as usize] = result;
    slots[CONTROL as usize][0] = u64::from(mxcsr | exceptions);
}

/// Address of the code that native code calls with the descriptor of the operation in
/// ECX and the slots behind the return address. It changes only RAX and the slots of
/// MXCSR and of the result, and keeps the flags.
pub(super) fn entry() -> u64 {
    #[cfg(target_arch = "x86_64")]
    {
        stub::entry as *const () as usize as u64
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        // This host does not execute the code.
        fused_lanes as *const () as usize as u64
    }
}

#[cfg(target_arch = "x86_64")]
mod stub {
    use super::{SLOTS, fused_lanes};

    /// [`fused_lanes`] for the calling convention of native code.
    ///
    /// # Safety
    ///
    /// `slots` must point to the slots of a sequence, which nothing else accesses during
    /// the call.
    unsafe extern "sysv64" fn call(slots: *mut [[u64; 2]; SLOTS], descriptor: u32) {
        // SAFETY: the caller guarantees that the slots are valid and exclusive. The stack
        // pointer of native code is a multiple of 8, which is their alignment.
        fused_lanes(unsafe { &mut *slots }, descriptor);
    }

    /// Save every register that a function may change, and call [`call`].
    ///
    /// # Safety
    ///
    /// The slots of a sequence must be behind the return address.
    #[unsafe(naked)]
    pub(super) unsafe extern "sysv64" fn entry() {
        core::arch::naked_asm!(
            "pushfq",
            "push rcx",
            "push rdx",
            "push rsi",
            "push rdi",
            "push r8",
            "push r9",
            "push r10",
            "push r11",
            // Behind nine registers and the return address.
            "lea rdi, [rsp + 80]",
            "mov esi, ecx",
            "mov rdx, rsp",
            "sub rsp, 272",
            "and rsp, -16",
            "mov [rsp + 256], rdx",
            "movaps [rsp], xmm0",
            "movaps [rsp + 16], xmm1",
            "movaps [rsp + 32], xmm2",
            "movaps [rsp + 48], xmm3",
            "movaps [rsp + 64], xmm4",
            "movaps [rsp + 80], xmm5",
            "movaps [rsp + 96], xmm6",
            "movaps [rsp + 112], xmm7",
            "movaps [rsp + 128], xmm8",
            "movaps [rsp + 144], xmm9",
            "movaps [rsp + 160], xmm10",
            "movaps [rsp + 176], xmm11",
            "movaps [rsp + 192], xmm12",
            "movaps [rsp + 208], xmm13",
            "movaps [rsp + 224], xmm14",
            "movaps [rsp + 240], xmm15",
            "cld",
            "call {call}",
            "movaps xmm0, [rsp]",
            "movaps xmm1, [rsp + 16]",
            "movaps xmm2, [rsp + 32]",
            "movaps xmm3, [rsp + 48]",
            "movaps xmm4, [rsp + 64]",
            "movaps xmm5, [rsp + 80]",
            "movaps xmm6, [rsp + 96]",
            "movaps xmm7, [rsp + 112]",
            "movaps xmm8, [rsp + 128]",
            "movaps xmm9, [rsp + 144]",
            "movaps xmm10, [rsp + 160]",
            "movaps xmm11, [rsp + 176]",
            "movaps xmm12, [rsp + 192]",
            "movaps xmm13, [rsp + 208]",
            "movaps xmm14, [rsp + 224]",
            "movaps xmm15, [rsp + 240]",
            "mov rsp, [rsp + 256]",
            "pop r11",
            "pop r10",
            "pop r9",
            "pop r8",
            "pop rdi",
            "pop rsi",
            "pop rdx",
            "pop rcx",
            "popfq",
            "ret",
            call = sym call,
        );
    }
}
