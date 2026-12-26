//! The local exclusive monitor that native code uses without the memory system.

/// The last load-exclusive that native code executed inline: its virtual address,
/// its size and what it loaded. The store-exclusive writes if the memory still
/// has that value.
///
/// Architecturally, a store of the same value by another observer clears the
/// monitor too. A CPU with peers on the same memory therefore uses the monitor
/// of the memory system. Only one of the two monitors is armed at a time.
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
}

impl A64ExclusiveMonitor {
    pub const SIZE_OFFSET: i32 = 0;
    pub const ADDRESS_OFFSET: i32 = 8;
    pub const VALUE_OFFSET: i32 = 16;
    pub const IN_MEMORY_OFFSET: i32 = 32;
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
        ] {
            assert_eq!(offset, expected as usize);
        }
    }
}
