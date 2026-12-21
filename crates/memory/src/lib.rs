//! Shared memory operations used by CPUs, devices and the VM.

pub mod access;
pub mod arm_virt;
pub mod atomic_ram;
pub mod code_pages;
pub mod guest;
pub mod layout;
pub mod mmio;
pub mod pc;
pub mod reservations;
pub mod riscv;
mod translation;

pub use translation::FlatTranslation;
#[cfg(windows)]
pub mod windows_backing;

/// Read RAM at the caller's stopped-writer snapshot boundary. Private Windows
/// reservations can supply untouched zeros without committing their padding.
pub fn read_checkpoint_memory(
    memory: &vm_memory::GuestMemoryMmap,
    address: u64,
    output: &mut [u8],
) -> std::result::Result<(), vm_memory::GuestMemoryError> {
    #[cfg(windows)]
    if let Some(result) = windows_backing::read(memory, address, output) {
        return result;
    }
    use vm_memory::Bytes;
    memory.read_slice(output, vm_memory::GuestAddress(address))
}
