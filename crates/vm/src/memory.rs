//! Guest RAM paths used by the VM and its embedders.

pub mod checkpoint {
    pub(crate) use rax_checkpoint::CheckpointBindings;
    pub use rax_checkpoint::{CheckpointPublication, CpuPublication};
}

pub use rax_memory::guest::GuestMemoryWrapper;
pub use rax_memory::layout::{
    GUEST_MEMORY_PADDING, MAX_GUEST_MEMORY_BYTES, PAGE_SIZE, align_down, align_up,
    validate_guest_memory_size,
};
pub use rax_memory::pc::{KVM_TSS_IDENTITY_GAP_END, KVM_TSS_IDENTITY_GAP_START};
pub(crate) use rax_memory::read_checkpoint_memory;
pub use rax_memory::reservations::{MappingReservation, write as write_guest_memory};
pub use rax_memory::{FlatTranslation, atomic_ram, code_pages, ordering, reservations};

/// Re-exports of the `vm_memory` types that appear in RAX's public backend API
/// (vCPU construction, physical memory access). External crates such as the C
/// API can name these without taking a direct, version-coupled dependency on
/// `vm_memory`, guaranteeing they use the exact same types as the engine.
pub mod vm {
    pub use vm_memory::{
        Address, Bytes, GuestAddress, GuestMemory, GuestMemoryError, GuestMemoryMmap,
        GuestMemoryRegion, GuestRegionMmap, MmapRegion,
    };
}
