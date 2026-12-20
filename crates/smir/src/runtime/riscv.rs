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
    }
}
