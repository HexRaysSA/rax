//! The floating-point exceptions that the host has recorded.
//!
//! Native code lets FPSR collect the exceptions of the guest, whose bits have
//! the same positions in the FPSCR. A service call leaves them there: an
//! access to FPSR waits for all earlier instructions, and most services do no
//! floating-point arithmetic.

use core::arch::asm;

/// Returns the recorded exceptions, in their FPSCR positions, and clears the
/// record.
pub(in super::super) fn take_exceptions() -> u32 {
    let raised: u64;
    // SAFETY: the instruction reads FPSR and has no other effect.
    unsafe {
        asm!("mrs {}, fpsr", out(reg) raised, options(nostack, preserves_flags));
    }
    if raised != 0 {
        // SAFETY: the instruction clears FPSR. An `asm` block without
        // `preserves_flags` may change it.
        unsafe {
            asm!("msr fpsr, xzr", options(nostack));
        }
    }
    raised as u32
}
