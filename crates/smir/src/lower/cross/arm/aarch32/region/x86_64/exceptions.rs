//! The floating-point exceptions that the host has recorded.
//!
//! Native code lets MXCSR collect the exceptions of the guest. A service call
//! leaves them there, since most services do no floating-point arithmetic.

use core::arch::asm;

/// The exception flags of MXCSR.
pub(super) const MXCSR_FLAGS: u32 = 0x3f;

/// Returns the recorded exceptions, in their FPSCR positions, and clears the
/// record.
pub(in super::super) fn take_exceptions() -> u32 {
    let mut control = 0_u32;
    // SAFETY: the instruction stores the four bytes of MXCSR to `control`.
    unsafe {
        asm!("stmxcsr [{}]", in(reg) &raw mut control, options(nostack, preserves_flags));
    }
    let raised = control & MXCSR_FLAGS;
    if raised != 0 {
        control &= !MXCSR_FLAGS;
        // SAFETY: the instruction loads MXCSR with its own value except for
        // the exception flags, which an `asm` block without `preserves_flags`
        // may change.
        unsafe {
            asm!("ldmxcsr [{}]", in(reg) &raw const control, options(nostack));
        }
    }
    // IE is in the position of IOC. ZE, OE, UE and PE are one above DZC, OFC,
    // UFC and IXC. The guest does not report the subnormal operands that DE
    // records.
    raised & 1 | raised >> 1 & 0x1e
}
