//! Shared memory operations used by CPUs, devices and the VM.

pub mod access;
pub mod atomic_ram;
pub mod code_pages;
pub mod guest;
pub mod layout;
pub mod log;
pub mod mmio;
pub mod ordering;
pub mod pc;
mod quadword;
pub mod reservations;
pub mod riscv;
mod translation;

#[cfg(target_os = "macos")]
mod untouched;

pub use translation::FlatTranslation;
#[cfg(windows)]
pub mod windows_backing;

/// Read RAM at the caller's stopped-writer snapshot boundary. Private Windows
/// reservations can supply untouched zeros without committing their padding, and
/// untouched pages of macOS remain without memory. Linux maps its zero page for
/// the read of such a page.
pub fn read_checkpoint_memory(
    memory: &vm_memory::GuestMemoryMmap,
    address: u64,
    output: &mut [u8],
) -> std::result::Result<(), vm_memory::GuestMemoryError> {
    #[cfg(windows)]
    if let Some(result) = windows_backing::read(memory, address, output) {
        return result;
    }
    #[cfg(target_os = "macos")]
    if untouched::is_untouched(memory, address, output.len()) {
        output.fill(0);
        return Ok(());
    }
    use vm_memory::Bytes;
    memory.read_slice(output, vm_memory::GuestAddress(address))
}
