//! Host layout of guest memory, as native code accesses it.

use std::sync::Arc;

use rax_memory::code_pages::CodePageDirectory;
use rax_memory::reservations::{self, MemoryDomain};
use vm_memory::{GuestMemory, GuestMemoryMmap, GuestMemoryRegion};

/// Segments that address bits 32 and up select in an SBPF address space.
pub const SEGMENTS: usize = 8;

/// One contiguous guest range with contiguous host backing.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct HostRegion {
    guest: u64,
    len: u64,
    /// Exposed address of the first byte.
    host: usize,
    writable: bool,
}

impl HostRegion {
    /// Describe `len` bytes at guest address `guest` that live at `host`.
    ///
    /// # Safety
    ///
    /// `host` must be valid for reads of `len` bytes, and for writes when
    /// `writable`, until the memory that filled the view is dropped, resized
    /// or replaced. Writes through it must be all that a guest store to the
    /// range does: no monitor, observer or cache may depend on them, apart
    /// from those that [`MemoryView::shared`] names.
    pub unsafe fn new(guest: u64, len: u64, host: *mut u8, writable: bool) -> Self {
        Self {
            guest,
            len,
            host: host.expose_provenance(),
            writable,
        }
    }

    /// Guest address of the first byte.
    pub fn guest(&self) -> u64 {
        self.guest
    }

    /// Length in bytes.
    pub fn len(&self) -> u64 {
        self.len
    }

    /// Whether the region has no bytes.
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Host address of the first byte.
    pub fn host(&self) -> *mut u8 {
        std::ptr::with_exposed_provenance_mut(self.host)
    }

    /// Whether guest stores may use the host address.
    pub fn writable(&self) -> bool {
        self.writable
    }
}

/// Identity of instructions that no store changes. Two views with the same
/// identity have the same instructions at the same addresses.
#[derive(Clone, Debug)]
pub struct FixedText(Arc<()>);

impl FixedText {
    /// The identity of a new text.
    pub fn new() -> Self {
        Self(Arc::new(()))
    }
}

impl Default for FixedText {
    fn default() -> Self {
        Self::new()
    }
}

impl PartialEq for FixedText {
    fn eq(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.0, &other.0)
    }
}

impl Eq for FixedText {}

/// Who has to hear about stores to a shared RAM.
#[derive(Debug)]
struct Observers {
    domain: Arc<MemoryDomain>,
    pages: Arc<CodePageDirectory>,
    /// Guest address, length and host address of every mapping. `domain`
    /// keeps them mapped, so equal addresses name the same RAM.
    mappings: Vec<(u64, u64, usize)>,
}

/// RAM that other threads and helpers may write behind the exclusive borrow.
/// It stays mapped for as long as this exists.
#[derive(Clone, Debug)]
pub struct SharedRam(Arc<Observers>);

/// Permission to store to shared RAM without telling anyone. Threads that
/// start to observe stores wait until it is dropped.
#[derive(Debug)]
pub struct DirectWrites<'a> {
    _domain: reservations::DirectWrites<'a>,
    _pages: rax_memory::code_pages::DirectCodeWrites<'a>,
}

fn mapping(region: &impl GuestMemoryRegion, host: *mut u8) -> (u64, u64, usize) {
    let host = host.expose_provenance();
    (region.start_addr().0, region.len(), host)
}

impl SharedRam {
    /// The observers of `memory`. Every access looks them up, and creates
    /// them again unless something keeps them, as this does.
    pub fn new(memory: &GuestMemoryMmap) -> Self {
        let mappings = memory
            .iter()
            .map(|region| mapping(region, region.as_ptr()))
            .collect();
        Self(Arc::new(Observers {
            domain: MemoryDomain::for_memory(memory),
            pages: CodePageDirectory::for_memory(memory),
            mappings,
        }))
    }

    /// Whether these are the observers of `memory`.
    fn belongs_to(&self, memory: &GuestMemoryMmap) -> bool {
        memory
            .iter()
            .map(|region| mapping(region, region.as_ptr()))
            .eq(self.0.mappings.iter().copied())
    }

    /// Start stores that nobody hears about. Returns `None` while an exclusive
    /// monitor, a write watch, a checkpoint or compiled code has to.
    pub fn begin_direct_writes(&self) -> Option<DirectWrites<'_>> {
        Some(DirectWrites {
            _pages: self.0.pages.begin_direct_writes()?,
            _domain: self.0.domain.begin_direct_writes()?,
        })
    }
}

/// What native code may assume about a memory.
///
/// A view asserts that a store at a guest address changes only what a fetch
/// or load at the same address returns. Unless the memory is `shared`,
/// nothing else changes it while native code holds it exclusively.
#[derive(Clone, Debug, Default)]
pub struct MemoryView {
    /// Disjoint ranges that native code accesses directly. Accesses anywhere
    /// else use the [`super::EbpfMemory`] methods.
    pub regions: Vec<HostRegion>,
    /// Whether address bits 32 to 34 select a region, as in the SBPF address
    /// space.
    pub segmented: bool,
    /// Backing and frame size of a stack with a gap after each frame.
    pub gapped_stack: Option<(HostRegion, u64)>,
    /// The instructions, when fetches never see guest stores.
    pub text: Option<FixedText>,
    /// Observers of stores to shared RAM. Native code can hold a permission
    /// from [`SharedRam::begin_direct_writes`] while it uses the methods of the
    /// memory, so these must not start to observe stores.
    pub shared: Option<SharedRam>,
}

impl MemoryView {
    /// Forget everything but the allocation of the regions.
    pub fn clear(&mut self) {
        self.regions.clear();
        self.segmented = false;
        self.gapped_stack = None;
        self.text = None;
        self.shared = None;
    }
}

/// Describe shared RAM. `view` can still hold the description of the last
/// call, which then supplies the observers.
pub(super) fn shared_ram(memory: &GuestMemoryMmap, view: &mut MemoryView) {
    let known = view.shared.take();
    view.clear();
    let shared = known
        .filter(|shared| shared.belongs_to(memory))
        .unwrap_or_else(|| SharedRam::new(memory));
    view.shared = Some(shared);
    // Windows commits RAM pages in the access path of the mapping.
    if cfg!(windows) {
        return;
    }
    for region in memory.iter() {
        let start = region.start_addr().0;
        // SAFETY: the region maps `len` readable and writable bytes for as
        // long as `memory` lives, and `shared` names all observers of stores.
        let region = unsafe { HostRegion::new(start, region.len(), region.as_ptr(), true) };
        view.regions.push(region);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::EbpfMemory;
    use vm_memory::GuestAddress;

    /// Windows has no direct regions, because it commits pages on access.
    #[test]
    fn shared_ram_shows_every_region() {
        let ranges = [(GuestAddress(0), 0x1000), (GuestAddress(0x10000), 0x4000)];
        let mut memory = GuestMemoryMmap::from_ranges(&ranges).unwrap();
        let mut view = MemoryView {
            segmented: true,
            text: Some(FixedText::new()),
            ..MemoryView::default()
        };
        assert!(memory.native_view(&mut view));
        assert!(!view.segmented && view.text.is_none() && view.gapped_stack.is_none());
        let found: Vec<_> = view
            .regions
            .iter()
            .map(|region| (region.guest(), region.len(), region.writable()))
            .collect();
        let expected: &[_] = if cfg!(windows) {
            &[]
        } else {
            &[(0, 0x1000, true), (0x10000, 0x4000, true)]
        };
        assert_eq!(found, expected);
        assert!(view.regions.iter().all(|region| !region.is_empty()));
        assert!(view.shared.is_some());
    }

    #[test]
    fn a_view_keeps_the_observers_of_the_same_ram_only() {
        let ranges = [(GuestAddress(0), 0x1000)];
        let mut memory = GuestMemoryMmap::from_ranges(&ranges).unwrap();
        let mut view = MemoryView::default();
        assert!(memory.native_view(&mut view));
        let first = view.shared.clone().unwrap();
        assert!((&memory.clone()).native_view(&mut view));
        assert!(Arc::ptr_eq(&first.0, &view.shared.as_ref().unwrap().0));

        let mut other = GuestMemoryMmap::from_ranges(&ranges).unwrap();
        assert!(other.native_view(&mut view));
        assert!(!Arc::ptr_eq(&first.0, &view.shared.as_ref().unwrap().0));
    }

    #[test]
    fn observers_end_direct_writes() {
        let ranges = [(GuestAddress(0), 0x1000)];
        let memory = GuestMemoryMmap::from_ranges(&ranges).unwrap();
        let shared = SharedRam::new(&memory);
        assert!(shared.begin_direct_writes().is_some());

        let pages = CodePageDirectory::for_memory(&memory);
        let host = memory.get_host_address(GuestAddress(0)).unwrap() as usize;
        pages.mark_code_page(host, None);
        assert!(shared.begin_direct_writes().is_none());
        pages.unmark_code_page(host);
        assert!(shared.begin_direct_writes().is_some());

        let monitor = MemoryDomain::for_memory(&memory).register();
        assert!(shared.begin_direct_writes().is_none());
        drop(monitor);
    }
}
