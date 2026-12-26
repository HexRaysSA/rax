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
        #[cfg(target_arch = "aarch64")]
        sticky_flags::enter(regs.fcsr);
        // The lowerer emits a function taking the live register file as its
        // sole argument and the mapping remains executable throughout the call.
        unsafe {
            let address = self.as_ptr().add(entry_offset);
            let entry: Entry = core::mem::transmute(address);
            entry(regs);
        }
        #[cfg(target_arch = "aarch64")]
        {
            regs.fcsr |= sticky_flags::leave();
        }
    }
}

/// Floating-point flags of the guest in FPSR. While native code runs, every
/// sticky flag of the host is one of the guest that `fcsr` contains or lacks
/// yet.
#[cfg(target_arch = "aarch64")]
mod sticky_flags {
    use core::arch::asm;

    /// Underflow in `fflags`. The host reports it before rounding, so native
    /// code leaves it to the runtime.
    const UNDERFLOW: u64 = 1 << 1;

    /// The sticky flags in the format of `fflags`.
    fn read() -> u64 {
        let fpsr: u64;
        // SAFETY: Reading FPSR is available at EL0 and has no other effect.
        unsafe {
            asm!(
                "mrs {fpsr}, fpsr",
                fpsr = out(reg) fpsr,
                options(nomem, nostack, preserves_flags),
            );
        }
        // FPSR has the flags in the reverse order in bits 4:0.
        u64::from((fpsr as u32).reverse_bits() >> 27)
    }

    /// Clear the flags unless the guest has all of them. A write that changes
    /// FPSR takes longer than most entries of native code.
    pub(super) fn enter(fcsr: u64) {
        if read() & !(fcsr & !UNDERFLOW) == 0 {
            return;
        }
        // SAFETY: FPSR contains no control bits. Function calls do not preserve
        // its flags, so no caller depends on them.
        unsafe {
            asm!("msr fpsr, xzr", options(nomem, nostack));
        }
    }

    /// Flags to add to `fcsr`.
    pub(super) fn leave() -> u64 {
        read() & !UNDERFLOW
    }
}
