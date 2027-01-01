//! The local exclusive monitors that native code uses without the memory system.

/// The last load-exclusive that native code executed inline: its virtual address,
/// its size and what it loaded. The store-exclusive writes if the memory still
/// has that value.
///
/// Architecturally, a store of the same value by another observer clears the
/// monitor too. Code for a CPU with peers on the same memory therefore uses the
/// exclusive monitor of an AArch64 host processor, which notices every store,
/// and does not record the value. Only one of the monitors is armed at a time.
/// Code for an x86-64 host has an [`A64FrameMonitor`] instead.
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

/// The monitor in the frame of native code for an x86-64 host, which
/// `Aarch64GuestRegs::pass_on_monitor_fn` gets.
///
/// A load-exclusive records what it has loaded, and the store-exclusive compares that with
/// the memory. If the CPU has peers and accesses memory in between, the granule has to be
/// open instead, and the monitor has the version that the load-exclusive has found, see
/// `rax_memory::reservations::OpenGranule`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct A64FrameMonitor {
    /// Number of loaded bytes, or 0 if this monitor is not armed.
    pub size: u64,
    pub address: u64,
    /// As in [`A64ExclusiveMonitor`].
    pub value: [u64; 2],
    /// Host address of the location if its granule was open, otherwise 0.
    pub host: u64,
    /// Version of the open granule.
    pub version: u64,
}

impl A64FrameMonitor {
    /// Added to the size that `Aarch64GuestRegs::store_excl_fn` gets if the function has
    /// load-exclusives that need an open granule. The runtime then opens the granule after
    /// it has stored.
    pub const OPEN_GRANULE: u64 = 1 << 8;

    pub const SIZE_OFFSET: i32 = 0;
    pub const ADDRESS_OFFSET: i32 = 8;
    pub const VALUE_OFFSET: i32 = 16;
    pub const HOST_OFFSET: i32 = 32;
    pub const VERSION_OFFSET: i32 = 40;
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::mem::offset_of;

    #[test]
    fn fields_of_the_frame_have_the_offsets_that_native_code_uses() {
        type Monitor = A64FrameMonitor;
        for (offset, expected) in [
            (offset_of!(Monitor, size), Monitor::SIZE_OFFSET),
            (offset_of!(Monitor, address), Monitor::ADDRESS_OFFSET),
            (offset_of!(Monitor, value), Monitor::VALUE_OFFSET),
            (offset_of!(Monitor, host), Monitor::HOST_OFFSET),
            (offset_of!(Monitor, version), Monitor::VERSION_OFFSET),
        ] {
            assert_eq!(offset, expected as usize);
        }
        assert_eq!(size_of::<Monitor>(), 48);
    }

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
