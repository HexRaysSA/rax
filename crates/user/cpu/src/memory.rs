//! Storage contract shared by the user-mode CPU adapters.

use std::sync::Arc;

use vm_memory::GuestMemoryMmap;

use rax_core::error::{GuestMemoryFault, MemoryAccessKind};
use rax_memory::FlatTranslation;
use rax_user_core::mm::{AddressSpace, CodeChanges};

/// An authoritative mapping description for memory-access tracing.
pub type TraceMapping = (u64, u64, u8, Option<String>);

/// User storage with real physical backing. Implementations must admit CPU
/// entry before cached physical pointers can be used and preserve fatal host
/// failures separately from architectural guest faults.
pub trait CpuAddressSpace: A32AddressSpace + FlatTranslation + Send + Sync + 'static {
    fn physical_memory(&self) -> &Arc<GuestMemoryMmap>;
    fn code_epoch(&self) -> u64;
    fn code_changes_since(&self, epoch: u64) -> (CodeChanges, u64);
    fn probe(
        &self,
        address: u64,
        len: usize,
        access: MemoryAccessKind,
    ) -> Result<(), GuestMemoryFault>;
    fn trace_mappings(&self) -> Vec<TraceMapping>;
}

impl CpuAddressSpace for AddressSpace {
    fn physical_memory(&self) -> &Arc<GuestMemoryMmap> {
        AddressSpace::physical_memory(self)
    }

    fn code_epoch(&self) -> u64 {
        AddressSpace::code_epoch(self)
    }

    fn code_changes_since(&self, epoch: u64) -> (CodeChanges, u64) {
        AddressSpace::code_changes_since(self, epoch)
    }

    fn probe(
        &self,
        address: u64,
        len: usize,
        access: MemoryAccessKind,
    ) -> Result<(), GuestMemoryFault> {
        AddressSpace::probe(self, address, len, access)
    }

    fn trace_mappings(&self) -> Vec<TraceMapping> {
        self.vma_snapshot()
            .into_iter()
            .map(|vma| {
                (
                    vma.start,
                    vma.end,
                    vma.perms.bits(),
                    vma.name.as_ref().map(|name| name.to_string()),
                )
            })
            .collect()
    }
}

/// Memory operations required by the AArch32 user-mode executor. Embedders
/// may supply their own mapped storage while retaining the same CPU semantics.
pub trait A32AddressSpace: Clone + std::fmt::Debug {
    /// Whether execution may use this memory. Custom storage defaults to live.
    fn available(&self) -> bool {
        true
    }
    /// Execution generation for this CPU consumer. Imported storage changes
    /// it after another worker or CPU has run.
    fn execution_epoch(&self, _consumer: u64) -> Result<u64, String> {
        if self.available() {
            Ok(0)
        } else {
            Err("guest memory arena is inaccessible".into())
        }
    }
    /// A fatal host failure overrides architectural guest-fault reporting.
    fn fatal_error(&self) -> Option<String> {
        None
    }
    fn read(&self, addr: u64, bytes: &mut [u8]) -> Result<(), GuestMemoryFault>;
    /// Validate the complete span before writing, including across page boundaries.
    fn write(&self, addr: u64, bytes: &[u8]) -> Result<(), GuestMemoryFault>;
    fn fetch(&self, addr: u64, bytes: &mut [u8]) -> Result<(), GuestMemoryFault>;

    /// Monotonic code-modification generation counter for native JIT coherence.
    #[doc(hidden)]
    fn a32_code_epoch(&self) -> u64 {
        0
    }

    /// Code-page mutations since `epoch` (`CodeChanges::None` for uncached custom spaces).
    #[doc(hidden)]
    fn a32_code_changes_since(&self, epoch: u64) -> (rax_user_core::mm::CodeChanges, u64) {
        (rax_user_core::mm::CodeChanges::None, epoch)
    }

    /// Direct 4 KiB host RAM pointer for inline fast-TLB population when the
    /// guest page is resident, permission-admitted, and free of COW/watch traps.
    #[doc(hidden)]
    fn a32_jit_ram_page_host_ptr(&self, _va_page: u64, _write: bool) -> Option<*mut u8> {
        None
    }

    /// Physical backing RAM for cross-thread exclusive monitors and host atomics.
    #[doc(hidden)]
    fn a32_physical_memory(&self) -> Option<std::sync::Arc<vm_memory::GuestMemoryMmap>> {
        None
    }

    /// Translate `addr` for `access` to a physical offset inside [`Self::a32_physical_memory`].
    #[doc(hidden)]
    fn a32_translate_pa(
        &self,
        _addr: u64,
        _access: MemoryAccessKind,
    ) -> Result<Option<u64>, GuestMemoryFault> {
        Ok(None)
    }

    /// Atomic 32-bit compare-and-exchange (used by Linux `__kuser_cmpxchg`).
    #[doc(hidden)]
    fn a32_compare_exchange_u32(
        &self,
        addr: u64,
        expected: u32,
        desired: u32,
    ) -> Result<Result<u32, u32>, GuestMemoryFault> {
        let mut buf = [0u8; 4];
        self.read(addr, &mut buf)?;
        let old = u32::from_le_bytes(buf);
        if old == expected {
            self.write(addr, &desired.to_le_bytes())?;
            Ok(Ok(old))
        } else {
            Ok(Err(old))
        }
    }
}

impl A32AddressSpace for AddressSpace {
    fn available(&self) -> bool {
        AddressSpace::available(self)
    }
    fn read(&self, addr: u64, bytes: &mut [u8]) -> Result<(), GuestMemoryFault> {
        AddressSpace::read(self, addr, bytes)
    }
    fn write(&self, addr: u64, bytes: &[u8]) -> Result<(), GuestMemoryFault> {
        AddressSpace::write(self, addr, bytes)
    }
    fn fetch(&self, addr: u64, bytes: &mut [u8]) -> Result<(), GuestMemoryFault> {
        AddressSpace::fetch(self, addr, bytes)
    }
    fn a32_code_epoch(&self) -> u64 {
        AddressSpace::code_epoch(self)
    }
    fn a32_code_changes_since(&self, epoch: u64) -> (rax_user_core::mm::CodeChanges, u64) {
        AddressSpace::code_changes_since(self, epoch)
    }
    fn a32_jit_ram_page_host_ptr(&self, va_page: u64, write: bool) -> Option<*mut u8> {
        rax_memory::FlatTranslation::jit_ram_page_host_ptr(self, va_page, write)
    }
    fn a32_physical_memory(&self) -> Option<std::sync::Arc<vm_memory::GuestMemoryMmap>> {
        Some(AddressSpace::physical_memory(self).clone())
    }
    fn a32_translate_pa(
        &self,
        addr: u64,
        access: MemoryAccessKind,
    ) -> Result<Option<u64>, GuestMemoryFault> {
        AddressSpace::translate(self, addr, access).map(Some)
    }
    fn a32_compare_exchange_u32(
        &self,
        addr: u64,
        expected: u32,
        desired: u32,
    ) -> Result<Result<u32, u32>, GuestMemoryFault> {
        AddressSpace::compare_exchange_u32(self, addr, expected, desired)
    }
}
