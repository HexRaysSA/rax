//! Entry point for RISC-V blocks emitted by the native lowerers.

use super::executable_memory::ExecutableMemory;
use crate::abi::riscv::registers::RiscVGuestRegs;

#[cfg(target_arch = "x86_64")]
type Entry = unsafe extern "sysv64" fn(*mut RiscVGuestRegs);

#[cfg(target_arch = "aarch64")]
type Entry = unsafe extern "C" fn(*mut RiscVGuestRegs);

impl ExecutableMemory {
    /// Enter a block at the offset returned by the host RISC-V lowerer.
    ///
    /// # Safety
    /// The offset must identify a native block in this mapping that follows
    /// the guest register ABI. Its helper pointers must be valid for the call.
    pub unsafe fn run_riscv(&self, entry_offset: usize, regs: &mut RiscVGuestRegs) {
        // The lowerer emits a function taking the live register file as its
        // sole argument and the mapping remains executable throughout the call.
        unsafe {
            let address = self.as_ptr().add(entry_offset);
            let entry: Entry = core::mem::transmute(address);
            entry(regs);
        }
        if core::mem::take(&mut regs.floats_active) != 0 {
            regs.fcsr |= sticky_flags::finish();
        }
    }
}

/// Floating-point flags of the guest in FPSR. Native code clears the flags that
/// `fcsr` lacks when it begins to use them.
#[cfg(target_arch = "aarch64")]
mod sticky_flags {
    use core::arch::asm;

    /// Underflow in `fflags`. The host detects it before rounding, so native
    /// code adds it to `fcsr` itself.
    const UNDERFLOW: u64 = 1 << 1;

    /// Flags to add to `fcsr`. Restores the control bits that the host expects,
    /// because native code selected default NaNs.
    pub(super) fn finish() -> u64 {
        let fpsr: u64;
        // SAFETY: EL0 may access both registers. FPSR has no control bits, and
        // host code runs with the default value of FPCR, which is 0.
        unsafe {
            asm!(
                "mrs {fpsr}, fpsr",
                "msr fpcr, xzr",
                fpsr = out(reg) fpsr,
                options(nomem, nostack, preserves_flags),
            );
        }
        // FPSR has the flags in the reverse order in bits 4:0.
        u64::from((fpsr as u32).reverse_bits() >> 27) & !UNDERFLOW
    }
}

/// Floating-point flags of the guest in MXCSR. Native code clears them when it
/// begins to use them.
#[cfg(target_arch = "x86_64")]
mod sticky_flags {
    use core::arch::asm;

    use crate::abi::riscv::fflags_of_mxcsr;

    /// Flags to add to `fcsr`. The control bits have the values that the host
    /// expects, and the ABI leaves the flags to every function.
    pub(super) fn finish() -> u64 {
        let mut mxcsr = 0u32;
        // SAFETY: The operand is 4 writable bytes with their natural alignment.
        unsafe {
            asm!(
                "stmxcsr [{mxcsr}]",
                mxcsr = in(reg) &raw mut mxcsr,
                options(nostack, preserves_flags),
            );
        }
        u64::from(fflags_of_mxcsr(mxcsr))
    }
}
