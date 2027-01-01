//! Storage contract shared by the user-mode CPU adapters.

use std::sync::Arc;
use std::sync::atomic::AtomicU64;

use vm_memory::GuestMemoryMmap;

use rax_core::error::{GuestMemoryFault, MemoryAccessKind};
use rax_core::sync::VcpuKick;
use rax_memory::FlatTranslation;
use rax_memory::reservations::Monitor;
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

    /// Raise [`kick_bits::TLB`](rax_core::sync::kick_bits::TLB) in `kick` when
    /// mappings change while a CPU can use pointers into them. Storage that
    /// does not do so changes mappings only between runs.
    fn register_kick(&self, _kick: &Arc<VcpuKick>) {}

    /// The handle for all accesses of the CPU with this kick, so that changes of
    /// pages that the CPU does not use need not concern it.
    fn for_cpu(&self, _kick: &Arc<VcpuKick>) -> Self {
        self.clone()
    }

    /// While this number stays the same, page pointers of an earlier run remain
    /// valid, see [`AddressSpace::mapping_epoch`]. `None` limits them to one run.
    fn mapping_epoch(&self) -> Option<u64> {
        None
    }

    /// States that the CPU of this handle has dropped all page pointers.
    fn forget_held_pages(&self) {}

    /// Whether [`Self::code_changes_since`] reports every change of executable
    /// memory. A CPU otherwise compares its compiled code with memory before it
    /// uses it in another run.
    fn reports_code_changes(&self) -> bool {
        false
    }

    /// The word with [`Self::code_epoch`], while
    /// [`Self::reports_code_changes`]. It stays where it is as long as the
    /// storage exists.
    fn code_epoch_counter(&self) -> Option<&AtomicU64> {
        None
    }

    /// Whether a fetch from `address` leaves the page as it is. The first
    /// access to other pages gives them memory.
    fn is_resident(&self, _address: u64) -> bool {
        true
    }

    /// Host address of the page at `page` for direct stores of the CPU that
    /// owns `monitor`, between [`Monitor::begin_direct_stores`] and
    /// [`Monitor::end_direct_stores`].
    fn direct_store_page(&self, page: u64, _monitor: &Monitor) -> Option<*mut u8> {
        self.jit_ram_page_host_ptr(page, true)
    }

    /// Host address of the page at `page` for the exclusive accesses of native code,
    /// which use [`Monitor::open_granule`].
    fn writable_page(&self, page: u64) -> Option<*mut u8> {
        self.jit_ram_page_host_ptr(page, true)
    }

    /// Store `bytes` for the CPU that owns `monitor`.
    fn store(
        &self,
        address: u64,
        bytes: &[u8],
        _monitor: &Monitor,
    ) -> Result<(), GuestMemoryFault> {
        self.write(address, bytes)
    }
}

impl CpuAddressSpace for AddressSpace {
    fn register_kick(&self, kick: &Arc<VcpuKick>) {
        AddressSpace::register_kick(self, kick);
    }

    fn for_cpu(&self, kick: &Arc<VcpuKick>) -> Self {
        AddressSpace::for_cpu(self, kick)
    }

    fn mapping_epoch(&self) -> Option<u64> {
        Some(AddressSpace::mapping_epoch(self))
    }

    fn forget_held_pages(&self) {
        AddressSpace::forget_held_pages(self);
    }

    fn reports_code_changes(&self) -> bool {
        !self.has_shared_code()
    }

    fn code_epoch_counter(&self) -> Option<&AtomicU64> {
        CpuAddressSpace::reports_code_changes(self).then(|| AddressSpace::code_epoch_counter(self))
    }

    fn is_resident(&self, address: u64) -> bool {
        AddressSpace::is_resident(self, address)
    }

    fn direct_store_page(&self, page: u64, monitor: &Monitor) -> Option<*mut u8> {
        AddressSpace::direct_store_page(self, page, monitor)
    }

    fn writable_page(&self, page: u64) -> Option<*mut u8> {
        AddressSpace::writable_page(self, page)
    }

    fn store(&self, address: u64, bytes: &[u8], monitor: &Monitor) -> Result<(), GuestMemoryFault> {
        if (address & 4095) as usize + bytes.len() > 4096 {
            return AddressSpace::write(self, address, bytes);
        }
        let physical = self.translate(address, MemoryAccessKind::Write)?;
        monitor
            .write(AddressSpace::physical_memory(self), physical, bytes)
            .map_err(|_| {
                GuestMemoryFault::unmapped(address, bytes.len(), MemoryAccessKind::Write)
            })?;
        self.note_stored(address, bytes.len());
        Ok(())
    }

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

    /// Whether [`Self::a32_code_changes_since`] reports every change of
    /// executable memory. The CPU otherwise watches its own stores and checks
    /// its compiled code against memory at each entry and after each ISB.
    #[doc(hidden)]
    fn a32_reports_code_changes(&self) -> bool {
        false
    }

    /// Direct 4 KiB host RAM pointer for inline fast-TLB population when the
    /// guest page is resident, permission-admitted, and free of COW/watch traps.
    #[doc(hidden)]
    fn a32_jit_ram_page_host_ptr(&self, _va_page: u64, _write: bool) -> Option<*mut u8> {
        None
    }

    /// See [`CpuAddressSpace::direct_store_page`].
    #[doc(hidden)]
    fn a32_direct_store_page(&self, va_page: u64, _monitor: &Monitor) -> Option<*mut u8> {
        self.a32_jit_ram_page_host_ptr(va_page, true)
    }

    /// Whether loads or stores anywhere in a guest page are permitted and
    /// affect nothing but RAM and compiled code, even if they may not use a
    /// host address of the page now.
    #[doc(hidden)]
    fn a32_is_ram(&self, _va_page: u64, _write: bool) -> bool {
        false
    }

    /// See [`CpuAddressSpace::store`].
    #[doc(hidden)]
    fn a32_store(
        &self,
        addr: u64,
        bytes: &[u8],
        _monitor: &Monitor,
    ) -> Result<(), GuestMemoryFault> {
        self.write(addr, bytes)
    }

    /// See [`CpuAddressSpace::register_kick`].
    #[doc(hidden)]
    fn a32_register_kick(&self, _kick: &Arc<VcpuKick>) {}

    /// See [`CpuAddressSpace::for_cpu`].
    #[doc(hidden)]
    fn a32_for_cpu(&self, _kick: &Arc<VcpuKick>) -> Self {
        self.clone()
    }

    /// See [`CpuAddressSpace::mapping_epoch`].
    #[doc(hidden)]
    fn a32_mapping_epoch(&self) -> Option<u64> {
        None
    }

    /// See [`CpuAddressSpace::forget_held_pages`].
    #[doc(hidden)]
    fn a32_forget_held_pages(&self) {}

    /// The address space whose mappings a recording can report.
    #[doc(hidden)]
    fn a32_recorded_space(&self) -> Option<&AddressSpace> {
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

    /// Reports a completed access to [`Self::a32_physical_memory`] that the CPU
    /// made without [`Self::read`] and [`Self::write`]: an exclusive access or
    /// a swap.
    #[doc(hidden)]
    fn a32_note_access(&self, _addr: u64, _bytes: &[u8], _access: MemoryAccessKind) {}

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
    fn a32_reports_code_changes(&self) -> bool {
        CpuAddressSpace::reports_code_changes(self)
    }
    fn a32_note_access(&self, addr: u64, bytes: &[u8], access: MemoryAccessKind) {
        if access == MemoryAccessKind::Write {
            self.note_stored(addr, bytes.len());
        }
    }
    fn a32_jit_ram_page_host_ptr(&self, va_page: u64, write: bool) -> Option<*mut u8> {
        rax_memory::FlatTranslation::jit_ram_page_host_ptr(self, va_page, write)
    }
    fn a32_direct_store_page(&self, va_page: u64, monitor: &Monitor) -> Option<*mut u8> {
        CpuAddressSpace::direct_store_page(self, va_page, monitor)
    }
    fn a32_is_ram(&self, va_page: u64, write: bool) -> bool {
        let access = if write {
            MemoryAccessKind::Write
        } else {
            MemoryAccessKind::Read
        };
        AddressSpace::translate(self, va_page, access).is_ok()
    }
    fn a32_store(
        &self,
        addr: u64,
        bytes: &[u8],
        monitor: &Monitor,
    ) -> Result<(), GuestMemoryFault> {
        CpuAddressSpace::store(self, addr, bytes, monitor)
    }
    fn a32_register_kick(&self, kick: &Arc<VcpuKick>) {
        AddressSpace::register_kick(self, kick);
    }
    fn a32_for_cpu(&self, kick: &Arc<VcpuKick>) -> Self {
        AddressSpace::for_cpu(self, kick)
    }
    fn a32_mapping_epoch(&self) -> Option<u64> {
        CpuAddressSpace::mapping_epoch(self)
    }
    fn a32_forget_held_pages(&self) {
        AddressSpace::forget_held_pages(self);
    }
    #[inline]
    fn a32_recorded_space(&self) -> Option<&AddressSpace> {
        Some(self)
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
