//! The local exclusive monitor that native code uses without the memory system.

/// The last load-exclusive that native code executed inline: its virtual address,
/// its size and what it loaded. The store-exclusive writes if the memory still
/// has that value.
///
/// Architecturally, a store of the same value by another observer clears the
/// monitor too. Code for a CPU with peers on the same memory therefore uses the
/// exclusive monitor of an AArch64 host processor, which notices every store,
/// and does not record the value. On other hosts, it uses the monitor of the
/// memory system. Only one of the monitors is armed at a time.
///
/// The monitor of the host does not last while the runtime executes. The runtime
/// sets `size` to [`Self::LOST`] then, which fails the store.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct A64ExclusiveMonitor {
    /// Number of loaded bytes, or 0 if this monitor is not armed.
    pub size: u64,
    pub address: u64,
    /// The first and, for 16 bytes, the second doubleword. Shorter values are
    /// zero-extended.
    pub value: [u64; 2],
    /// Not 0 if the monitor of the memory system may be armed. Native code then
    /// lets the CPU execute exclusive accesses.
    pub in_memory: u64,
    /// Failures of the monitor of the host since a store-exclusive succeeded with
    /// it. After [`Self::FAILURE_LIMIT`] of them, the monitor of the memory system
    /// guarantees that one succeeds.
    pub failures: u64,
}

impl A64ExclusiveMonitor {
    /// A `size` that no store-exclusive has.
    pub const LOST: u64 = u64::MAX;
    /// A power of two. Other processors that store to the same location cause
    /// some failures in a row.
    pub const FAILURE_LIMIT: u64 = 256;

    pub const SIZE_OFFSET: i32 = 0;
    pub const ADDRESS_OFFSET: i32 = 8;
    pub const VALUE_OFFSET: i32 = 16;
    pub const IN_MEMORY_OFFSET: i32 = 32;
    pub const FAILURES_OFFSET: i32 = 40;
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::mem::offset_of;

    #[test]
    fn fields_have_the_offsets_that_native_code_uses() {
        for (offset, expected) in [
            (
                offset_of!(A64ExclusiveMonitor, size),
                A64ExclusiveMonitor::SIZE_OFFSET,
            ),
            (
                offset_of!(A64ExclusiveMonitor, address),
                A64ExclusiveMonitor::ADDRESS_OFFSET,
            ),
            (
                offset_of!(A64ExclusiveMonitor, value),
                A64ExclusiveMonitor::VALUE_OFFSET,
            ),
            (
                offset_of!(A64ExclusiveMonitor, in_memory),
                A64ExclusiveMonitor::IN_MEMORY_OFFSET,
            ),
            (
                offset_of!(A64ExclusiveMonitor, failures),
                A64ExclusiveMonitor::FAILURES_OFFSET,
            ),
        ] {
            assert_eq!(offset, expected as usize);
        }
    }
}
