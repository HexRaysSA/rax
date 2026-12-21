//! CPU integration for the shared guest address space.

#[cfg(all(test, feature = "user-linux"))]
mod cpu_tests;

pub use rax_user_core::mm::{
    AddressSpace, Backing, BytesSource, CodeChanges, EXTENT, FaultClass, FrameArena,
    HostFileSource, HostMemory, Keep, Mapping, MmError, PAGE_SIZE, PageSource, Perms, SharedObject,
    SharedWords, SourceIdentity, SpaceConfig, Vma, VmaMap, anonymous_file, pagetable, set_retire,
};
