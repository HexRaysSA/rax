pub mod checkpoint;
pub mod reservations;
#[cfg(windows)]
mod windows_backing;

pub use rax_memory::{atomic_ram, code_pages};
pub use reservations::MappingReservation;

/// Write physical RAM while invalidating registered software exclusive monitors.
/// Raw mmap aliases require callers to provide equivalent writer coordination.
pub fn write_guest_memory(
    memory: &vm_memory::GuestMemoryMmap,
    address: u64,
    bytes: &[u8],
) -> std::result::Result<(), vm_memory::GuestMemoryError> {
    reservations::write(memory, address, bytes)
}

/// Read RAM at the caller's stopped-writer snapshot boundary. Private Windows
/// reservations can supply untouched zeros without committing their padding.
pub(crate) fn read_checkpoint_memory(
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

use crate::error::Result;
#[cfg(all(feature = "kvm", target_os = "linux", target_arch = "x86_64"))]
use kvm_bindings::kvm_userspace_memory_region;
#[cfg(all(feature = "kvm", target_os = "linux", target_arch = "x86_64"))]
use kvm_ioctls::VmFd;
use tracing::info;
#[cfg(all(feature = "kvm", target_os = "linux", target_arch = "x86_64"))]
use vm_memory::{Address, GuestAddress, GuestMemory, GuestMemoryMmap, GuestMemoryRegion};
#[cfg(not(all(feature = "kvm", target_os = "linux", target_arch = "x86_64")))]
use vm_memory::{GuestAddress, GuestMemoryMmap};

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

pub const PAGE_SIZE: u64 = 4096;
pub const GUEST_MEMORY_PADDING: u64 = 4 * 1024 * 1024 * 1024u64;
pub const MAX_GUEST_MEMORY_BYTES: u64 = 64 * 1024 * 1024 * 1024u64;

/// Start of the gap for KVM's TSS and identity map (must not be registered as guest memory)
/// This is in the MMIO gap below 4GB. KVM needs space for TSS (3 pages) + identity map pages.
/// We leave a generous gap of 1MB to be safe. Located at 3GB mark to avoid any MMIO conflicts.
pub const KVM_TSS_IDENTITY_GAP_START: u64 = 0xC0000000; // 3GB
/// End of the gap (exclusive) - 1MB gap
pub const KVM_TSS_IDENTITY_GAP_END: u64 = 0xC0100000; // 3GB + 1MB

pub fn align_up(value: u64, align: u64) -> u64 {
    if align == 0 {
        return value;
    }
    let mask = align - 1;
    (value + mask) & !mask
}

fn checked_align_up(value: u64, align: u64) -> Option<u64> {
    if align == 0 {
        return Some(value);
    }
    let mask = align.checked_sub(1)?;
    value.checked_add(mask).map(|v| v & !mask)
}

pub fn align_down(value: u64, align: u64) -> u64 {
    if align == 0 {
        return value;
    }
    value & !(align - 1)
}

pub fn validate_guest_memory_size(size_bytes: u64) -> Result<()> {
    let _ = checked_guest_memory_sizes(size_bytes)?;
    Ok(())
}

pub(crate) fn checked_guest_memory_sizes(size_bytes: u64) -> Result<(u64, u64)> {
    let reported_size = checked_align_up(size_bytes, PAGE_SIZE).ok_or_else(|| {
        crate::error::Error::InvalidConfig("guest memory size overflow".to_string())
    })?;

    if reported_size > MAX_GUEST_MEMORY_BYTES {
        return Err(crate::error::Error::InvalidConfig(format!(
            "guest memory must not exceed {} GiB",
            MAX_GUEST_MEMORY_BYTES >> 30
        )));
    }

    let padded = reported_size
        .checked_add(GUEST_MEMORY_PADDING)
        .ok_or_else(|| {
            crate::error::Error::InvalidConfig("guest memory size overflow".to_string())
        })?;
    let actual_size = checked_align_up(padded, PAGE_SIZE).ok_or_else(|| {
        crate::error::Error::InvalidConfig("guest memory size overflow".to_string())
    })?;

    if actual_size > usize::MAX as u64 {
        return Err(crate::error::Error::InvalidConfig(
            "guest memory does not fit in host address size".to_string(),
        ));
    }

    Ok((reported_size, actual_size))
}

pub struct GuestMemoryWrapper {
    mem: GuestMemoryMmap,
    /// The size reported to the guest via e820
    reported_size: u64,
    /// The actual allocated size (includes reserved backing padding)
    actual_size: u64,
}

impl GuestMemoryWrapper {
    #[cfg(all(test, unix))]
    pub(crate) fn with_test_backing(mem: GuestMemoryMmap, size: u64) -> Self {
        Self {
            mem,
            reported_size: size,
            actual_size: size,
        }
    }

    pub fn new(size_bytes: u64) -> Result<Self> {
        let (reported_size, actual_size) = checked_guest_memory_sizes(size_bytes)?;

        // Retain the historical backing allocation independently of the RAM
        // advertised through E820. Extra physical backing does not create a
        // guest virtual mapping: the software MMU always follows guest page
        // tables, including for Linux direct-map addresses.
        Self::allocate(reported_size, actual_size)
    }

    /// Use the configured RAM extent as the physical decode window. Extra
    /// PC backing would make holes and device addresses appear to be RAM.
    pub(crate) fn new_unpadded(size_bytes: u64) -> Result<Self> {
        let (size, _) = checked_guest_memory_sizes(size_bytes)?;
        Self::allocate(size, size)
    }

    fn allocate(reported_size: u64, actual_size: u64) -> Result<Self> {
        info!(
            reported_bytes = reported_size,
            actual_bytes = actual_size,
            padding_bytes = actual_size - reported_size,
            "allocating guest memory"
        );
        #[cfg(not(windows))]
        let mem = GuestMemoryMmap::from_ranges(&[(GuestAddress(0), actual_size as usize)])?;
        #[cfg(windows)]
        let mem = windows_backing::allocate(actual_size as usize)?;
        Ok(GuestMemoryWrapper {
            mem,
            reported_size,
            actual_size,
        })
    }

    /// Register the PC RAM intervals in a caller-owned native VM.
    ///
    /// Prefer `KvmVm::register_memory`, which retains the backing automatically.
    ///
    /// # Safety
    /// The caller must retain every registered mapping until the VM and all
    /// native CPU references are destroyed or the slots are removed. Backing
    /// must remain readable/writable for the native slot permissions.
    /// A borrowed `VmFd` does not retain this wrapper or its backing.
    ///
    /// ```compile_fail
    /// fn register(mem: &rax::vm::memory::GuestMemoryWrapper, vm: &kvm_ioctls::VmFd) {
    ///     mem.register(vm).unwrap();
    /// }
    /// ```
    #[cfg(all(feature = "kvm", target_os = "linux", target_arch = "x86_64"))]
    pub unsafe fn register(&self, vm_fd: &VmFd) -> Result<()> {
        use crate::machine::pc::ram;
        let layout = ram::Layout::new(self.reported_size)?;
        // Preserve historical lower padding while leaving the entire PC device
        // window unmapped. Only configured overflow RAM is mapped above4GiB;
        // the rest of the allocation remains backing, not additional RAM.
        let ranges = std::iter::once(0..ram::LOW_END).chain(layout.high());
        let mut slot = 0u32;
        for planned in ranges {
            for region in self.mem.iter() {
                let region_start = region.start_addr().raw_value();
                let region_end = region_start + region.len();
                let start = region_start.max(planned.start);
                let end = region_end.min(planned.end);
                if start >= end {
                    continue;
                }
                let host_address = region.as_ptr() as u64 + (start - region_start);
                let descriptor = kvm_userspace_memory_region {
                    slot,
                    guest_phys_addr: start,
                    memory_size: end - start,
                    userspace_addr: host_address,
                    flags: 0,
                };
                // SAFETY: the intersection is inside this retained mmap and its
                // checked page-aligned PC interval. The matching host offset
                // preserves alignment/provenance. The caller retains backing
                // through all native users with the slot's access permissions;
                // the synchronous ioctl retains no Rust reference.
                unsafe { vm_fd.set_user_memory_region(descriptor)? };
                slot += 1;
            }
        }
        Ok(())
    }

    pub fn memory(&self) -> &GuestMemoryMmap {
        &self.mem
    }

    /// Returns the size reported to the guest via e820.
    /// This excludes any extra backing padding.
    pub fn size(&self) -> u64 {
        self.reported_size
    }

    /// Returns the actual allocated size including padding.
    #[allow(dead_code)]
    pub fn actual_size(&self) -> u64 {
        self.actual_size
    }

    /// Infallible convenience capture of the legacy reported-length prefix.
    /// Panics if complete capture is impossible; checkpoint paths should use
    /// `try_read_all` to return allocation/backing/I/O failures to their caller.
    pub fn read_all(&self) -> Vec<u8> {
        self.try_read_all()
            .expect("failed to capture complete reported guest RAM")
    }

    /// Capture the contiguous reported-length prefix with checked allocation.
    /// The legacy base format omits physical RAM outside this prefix. Complete
    /// snapshot bundles separately retain every mapped backing region.
    pub fn try_read_all(&self) -> Result<Vec<u8>> {
        use vm_memory::Bytes;
        let size = usize::try_from(self.reported_size).map_err(|_| {
            crate::error::Error::InvalidConfig(
                "reported RAM does not fit host address size".to_string(),
            )
        })?;
        self.validate_restore_len(size)?;
        let mut bytes = Vec::new();
        bytes.try_reserve_exact(size).map_err(|e| {
            crate::error::Error::Emulator(format!("Failed to allocate checkpoint RAM: {e}"))
        })?;
        bytes.resize(size, 0);
        self.mem
            .read_slice(&mut bytes, GuestAddress(0))
            .map_err(|e| {
                crate::error::Error::Emulator(format!("Failed to read checkpoint RAM: {e}"))
            })?;
        Ok(bytes)
    }
    fn validate_restore_len(&self, length: usize) -> Result<()> {
        use vm_memory::GuestMemory;
        if length as u64 != self.reported_size {
            return Err(crate::error::Error::InvalidConfig(format!(
                "checkpoint RAM length mismatch: expected {} bytes, got {}",
                self.reported_size, length
            )));
        }
        if !self.mem.check_range(GuestAddress(0), length) {
            return Err(crate::error::Error::InvalidConfig(
                "checkpoint RAM range is not completely backed".to_string(),
            ));
        }
        Ok(())
    }

    /// Admit the complete reported RAM prefix before publishing any checkpoint owner.
    pub(crate) fn validate_restore_target(&self, length: usize) -> Result<()> {
        self.validate_restore_len(length)?;
        reservations::preflight_write(&self.mem, 0, length).map_err(|error| {
            crate::error::Error::InvalidConfig(format!(
                "checkpoint RAM destination is not writable: {error}"
            ))
        })
    }

    /// Restore the legacy contiguous prefix; reject length mismatches before writes.
    pub fn write_all(&self, data: &[u8]) -> Result<()> {
        use vm_memory::Bytes;
        self.validate_restore_len(data.len())?;
        reservations::write(&self.mem, 0, data)
            .map_err(|e| crate::error::Error::Emulator(format!("Failed to write memory: {e}")))
    }
}

/// Linear-address translation supplied by a process-level (user-mode)
/// emulator.
///
/// A vCPU with a flat translation installed does not walk guest paging
/// structures. Each guest linear access is translated by this object, which
/// also enforces per-page read, write, and execute permission, and the
/// returned address indexes the vCPU's guest memory. The translation is
/// consulted one page at a time: `linear` and the returned address share the
/// same offset within the 4 KiB page, so the caller splits page-crossing
/// accesses.
///
/// Implementations must be internally synchronized (`Sync`): several vCPUs of
/// one guest process share a translation.
pub trait FlatTranslation: Send + Sync {
    /// Translates `linear` for an access of kind `access`, returning the
    /// guest-memory address or the fault an ordinary user access would raise.
    fn translate(
        &self,
        linear: u64,
        access: crate::error::MemoryAccessKind,
    ) -> std::result::Result<u64, crate::error::GuestMemoryFault>;

    /// Return a direct host pointer to the 4 KiB RAM page at `va_page`
    /// (`va_page & 0xFFF == 0`) when the page is already populated, permitted,
    /// and (for writes) not COW, not executable, and not private-copy-tracked.
    /// Returns `None` by default (fail closed) so callers fall back to
    /// [`FlatTranslation::translate`].
    fn jit_ram_page_host_ptr(&self, _va_page: u64, _write: bool) -> Option<*mut u8> {
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fallible_capture_and_restore_reject_unbacked_reported_extent() {
        use vm_memory::Bytes;
        let mem = GuestMemoryMmap::from_ranges(&[(GuestAddress(0), 4096)]).unwrap();
        mem.write_slice(&[0xa5; 4096], GuestAddress(0)).unwrap();
        let wrapper = GuestMemoryWrapper {
            mem,
            reported_size: 8192,
            actual_size: 4096,
        };
        assert!(wrapper.try_read_all().is_err());
        assert!(
            std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| wrapper.read_all())).is_err()
        );
        assert!(wrapper.write_all(&[0x33; 8192]).is_err());
        let mut actual = [0; 4096];
        wrapper
            .mem
            .read_slice(&mut actual, GuestAddress(0))
            .unwrap();
        assert_eq!(actual, [0xa5; 4096]);
    }

    #[test]
    fn align_up_down() {
        assert_eq!(align_up(1, 4096), 4096);
        assert_eq!(align_down(4097, 4096), 4096);
    }

    #[test]
    fn guest_memory_size_checks_overflow_before_padding() {
        let err = validate_guest_memory_size(u64::MAX).unwrap_err();
        assert!(err.to_string().contains("guest memory size overflow"));
    }

    #[test]
    fn guest_memory_size_rejects_values_above_cap() {
        let err = validate_guest_memory_size(MAX_GUEST_MEMORY_BYTES + PAGE_SIZE).unwrap_err();
        assert!(err.to_string().contains("guest memory must not exceed"));
    }

    #[test]
    fn guest_memory_size_allows_configured_cap() {
        let (reported, actual) = checked_guest_memory_sizes(MAX_GUEST_MEMORY_BYTES).unwrap();
        assert_eq!(reported, MAX_GUEST_MEMORY_BYTES);
        assert_eq!(actual, MAX_GUEST_MEMORY_BYTES + GUEST_MEMORY_PADDING);
    }
}
