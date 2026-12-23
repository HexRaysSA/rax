//! Entry point for Hexagon packet leaves emitted by the native lowerers.

use super::executable_memory::ExecutableMemory;

#[cfg(target_arch = "x86_64")]
type Entry = unsafe extern "sysv64" fn(*mut u64);

#[cfg(target_arch = "aarch64")]
type Entry = unsafe extern "C" fn(*mut u64);

impl ExecutableMemory {
    /// Invoke a single Hexagon packet leaf at offset zero.
    ///
    /// # Safety
    /// The caller must own the output of the current host's Hexagon
    /// lowerer and supply its entire initialized slot array. No entry
    /// offsets, guest pointers or runtime call targets are accepted.
    pub(crate) unsafe fn run_hexagon(&self, slots: &mut [u64]) {
        // SAFETY: the owner verifies the code and frame as a pair before
        // mapping. Neither emitter saves the pointer beyond this call.
        let entry: Entry = unsafe { core::mem::transmute(self.as_ptr()) };
        unsafe { entry(slots.as_mut_ptr()) };
    }
}
