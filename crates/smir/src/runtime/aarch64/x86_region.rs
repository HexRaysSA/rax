//! Entry into native regions of an x86 guest.
//!
//! The regions keep RAX to R15 in X0 to X15, the parity and auxiliary flags in
//! X23 and X24, the translation tables in X25 and X26, the count of retired
//! instructions in X27 and the register file in X28. X16, X17, X19 to X22, X29
//! and X30 are scratch at the entry and at the exit. Vector regions move the
//! vector registers and the floating-point control state themselves, because a
//! run can pass through regions with and without vector code.

use core::mem::offset_of;

use super::super::executable_memory::ExecutableMemory;
use crate::abi::aarch64::Aarch64GuestRegs;

// Offsets in the code below.
const _: () = {
    assert!(offset_of!(Aarch64GuestRegs, x) == 0);
    assert!(offset_of!(Aarch64GuestRegs, nzcv) == 264);
    assert!(Aarch64GuestRegs::HOST_FPCR_OFFSET == 920);
};

// rax_a64_enter_x86_region(x0 = entry, x1 = *mut Aarch64GuestRegs):
//   Frame of 160 bytes: X19 to X30 at 0, D8 to D15 at 96. The region returns
//   with the host value in FPCR.
core::arch::global_asm!(
    ".text",
    ".p2align 2",
    ".globl _rax_a64_enter_x86_region",
    ".globl rax_a64_enter_x86_region",
    "_rax_a64_enter_x86_region:",
    "rax_a64_enter_x86_region:",
    "sub sp, sp, #160",
    "stp x19, x20, [sp, #0]",
    "stp x21, x22, [sp, #16]",
    "stp x23, x24, [sp, #32]",
    "stp x25, x26, [sp, #48]",
    "stp x27, x28, [sp, #64]",
    "stp x29, x30, [sp, #80]",
    "stp d8, d9, [sp, #96]",
    "stp d10, d11, [sp, #112]",
    "stp d12, d13, [sp, #128]",
    "stp d14, d15, [sp, #144]",
    "mov x28, x1",
    "mov x16, x0",
    "mrs x9, fpcr",
    "str x9, [x28, #920]",
    "ldr x9, [x28, #264]",
    "msr nzcv, x9",
    "ldp x0, x1, [x28, #0]",
    "ldp x2, x3, [x28, #16]",
    "ldp x4, x5, [x28, #32]",
    "ldp x6, x7, [x28, #48]",
    "ldp x8, x9, [x28, #64]",
    "ldp x10, x11, [x28, #80]",
    "ldp x12, x13, [x28, #96]",
    "ldp x14, x15, [x28, #112]",
    "ldp x23, x24, [x28, #184]",
    "ldp x25, x26, [x28, #200]",
    "ldr x27, [x28, #216]",
    "blr x16",
    "stp x0, x1, [x28, #0]",
    "stp x2, x3, [x28, #16]",
    "stp x4, x5, [x28, #32]",
    "stp x6, x7, [x28, #48]",
    "stp x8, x9, [x28, #64]",
    "stp x10, x11, [x28, #80]",
    "stp x12, x13, [x28, #96]",
    "stp x14, x15, [x28, #112]",
    "stp x23, x24, [x28, #184]",
    "str x27, [x28, #216]",
    "mrs x9, nzcv",
    "str x9, [x28, #264]",
    "ldp x19, x20, [sp, #0]",
    "ldp x21, x22, [sp, #16]",
    "ldp x23, x24, [sp, #32]",
    "ldp x25, x26, [sp, #48]",
    "ldp x27, x28, [sp, #64]",
    "ldp x29, x30, [sp, #80]",
    "ldp d8, d9, [sp, #96]",
    "ldp d10, d11, [sp, #112]",
    "ldp d12, d13, [sp, #128]",
    "ldp d14, d15, [sp, #144]",
    "add sp, sp, #160",
    "ret",
);

unsafe extern "C" {
    fn rax_a64_enter_x86_region(entry: *const u8, regs: *mut Aarch64GuestRegs);
}

impl ExecutableMemory {
    /// Enter a region of [`lower_x86_region`](crate::lower::aarch64::lower_x86_region)
    /// whose callbacks reach the register file through their own pointers.
    ///
    /// # Safety
    /// `entry_offset` must be the entry offset of such a region in this mapping.
    /// `regs` must be valid, followed by its extension state, and hold pointers
    /// to callbacks and tables that stay valid during the call. No reference to
    /// the register file may be live during the call.
    pub unsafe fn run_x86_region(&self, entry_offset: usize, regs: *mut Aarch64GuestRegs) {
        // SAFETY: the caller guarantees the entry contract.
        unsafe { rax_a64_enter_x86_region(self.as_ptr().add(entry_offset), regs) };
    }
}
