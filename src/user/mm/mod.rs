//! Process ownership and CPU integration for the shared guest address space.

#[cfg(any(unix, windows))]
pub(crate) mod process_lease;
#[cfg(unix)]
pub(crate) mod process_owner;

#[cfg(test)]
mod cpu_tests;

#[cfg(unix)]
pub(crate) use rax_user_core::mm::native_page_size;
pub use rax_user_core::mm::{
    AddressSpace, Backing, BytesSource, CodeChanges, EXTENT, FaultClass, FrameArena,
    HostFileSource, HostMemory, Keep, Mapping, MmError, PAGE_SIZE, PageSource, Perms, SharedObject,
    SharedWords, SourceIdentity, SpaceConfig, Vma, VmaMap, anonymous_file, pagetable, set_retire,
};
pub(crate) use rax_user_core::mm::{MappedFile, SharedFileExtent, WeakAddressSpace};
