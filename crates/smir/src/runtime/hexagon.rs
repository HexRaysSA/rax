//! Entry point for Hexagon packet leaves emitted by the native lowerers.

use super::executable_memory::ExecutableMemory;

#[cfg(target_arch = "x86_64")]
type Entry = unsafe extern "sysv64" fn(*mut u64);

#[cfg(target_arch = "aarch64")]
type Entry = unsafe extern "C" fn(*mut u64);

#[cfg(target_arch = "x86_64")]
type RegionEntry = unsafe extern "sysv64" fn(*mut u64, *const u8, i64) -> u64;

#[cfg(target_arch = "aarch64")]
type RegionEntry = unsafe extern "C" fn(*mut u64, *const u8, i64) -> u64;

impl ExecutableMemory {
    /// Run a region from the packet at `offset` with a budget in packets.
    /// Returns the number of the exit.
    ///
    /// # Safety
    /// The caller must own the output of the current host's region lowerer,
    /// `offset` must be one of its packet starts, and `frame` must be a
    /// whole region frame whose page table only names accessible pages.
    pub(crate) unsafe fn run_hexagon_region(
        &self,
        frame: &mut [u64],
        offset: usize,
        budget: i64,
    ) -> u64 {
        // SAFETY: the prologue at offset zero has this signature. It saves
        // the callee-saved registers and jumps to the packet inside of the
        // same mapping, which outlives the call.
        unsafe {
            let entry: RegionEntry = core::mem::transmute(self.as_ptr());
            entry(frame.as_mut_ptr(), self.as_ptr().add(offset), budget)
        }
    }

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
