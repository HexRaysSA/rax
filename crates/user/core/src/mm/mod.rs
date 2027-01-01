//! Guest address spaces for process-level emulation.
//!
//! An [`AddressSpace`] is the complete user virtual memory of one guest
//! process, shared by all of its threads. It combines:
//!
//! - a [`VmaMap`] that is the source of truth for which ranges are mapped,
//!   with what permissions and contents;
//! - a lock-free [`pagetable`] caching the frames of pages that have been
//!   touched, so a CPU's translation is a few atomic loads;
//! - a [`FrameArena`] of host-backed 4 KiB frames addressed as guest-physical
//!   memory, and of extents where shared objects are attached.
//!
//! Pages are populated on first touch, as with demand paging: an access to
//! a mapped but unpopulated page allocates a zeroed frame and fills it from
//! the range's [`Backing`]; a page of a shared object is instead the
//! object's own page, in an extent of the object attached to the arena and
//! shared by every page (of any mapping) that lies in it. Explicit private file
//! views remain coherent until their first write copies a page into a private
//! frame. Faults are classified exactly as Linux does:
//! an address outside every VMA is *unmapped* (`SEGV_MAPERR`), an access the
//! VMA's permissions forbid is a *permission* fault (`SEGV_ACCERR`), and a
//! file-backed page wholly past end of file is a bus error (`SIGBUS`).
//!
//! # Concurrency
//!
//! Translation reads are lock-free. The VMA lock serializes mapping,
//! unmapping, protection changes, page population, and first-write copying.
//! Parallel workers pin the arena's reclamation epoch while executing guest
//! code. The arena defers frame reuse until readers that could still hold
//! the old translation have left their pinned sections.
//!
//! Compiled code uses host pointers of pages. A change that takes a populated
//! page or one of its accesses away advances [`AddressSpace::mapping_epoch`],
//! kicks the CPUs that run at the time, and returns when they have dropped
//! their pointers. The caller must not be needed by a running CPU: no lock that
//! guest execution takes may be held during such a change. Other changes, such
//! as a new mapping or an additional access, disturb nobody. A CPU that uses a
//! handle of its own, see [`AddressSpace::for_cpu`], is also not disturbed by
//! changes of data pages that it has not used.
//!
//! # Code invalidation
//!
//! CPU models cache decoded or compiled guest code. The address space logs
//! every event that can make such a cache stale — removal of execute
//! permission, unmapping or replacing executable pages, and writes (by any
//! vCPU or by the host) to executable pages — with a monotonically increasing
//! epoch. Each CPU adapter applies [`AddressSpace::code_changes_since`]
//! before it resumes guest execution. An adapter that compares its code with
//! memory needs the report of a store after the new bytes are visible, so
//! stores are logged again when they are finished.

mod arena;
mod backing;
mod copy_tracking;
mod file_cow;
mod held_pages;
mod mapped_file;
pub mod pagetable;
#[cfg(unix)]
pub mod physical;
mod private_copy;
mod process_snapshot;
mod shared;
mod shared_words;
mod shootdown;
mod source;
mod vma;
#[cfg(windows)]
mod windows_arena;
#[cfg(windows)]
mod windows_file;
#[cfg(any(windows, test))]
mod windows_identity;
#[cfg(windows)]
mod windows_section;

#[cfg(test)]
mod tests;

pub use arena::{EXTENT, FrameArena};
pub use backing::Backing;
pub use mapped_file::{Keep, MappedFile, set_retire};
pub use shared::SharedFileExtent;
pub use shared::{HostMemory, SharedObject, anonymous_file};
pub use shared_words::SharedWords;
pub use source::{BytesSource, HostFileSource, PageSource, SourceIdentity};
pub use vma::{Vma, VmaMap, WrittenImage};

use std::collections::{BTreeMap, HashMap, VecDeque};
use std::fmt;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, OnceLock, Weak};

use vm_memory::GuestMemoryMmap;

use held_pages::HeldPages;
use pagetable::{
    PTE_COPY_STATE, PTE_COW, PTE_FRAME, PTE_PRIVATE, PTE_TRACK_PRIVATE, PTE_VALID, PageTable,
    make_pte,
};
use rax_core::error::{GuestMemoryFault, MemoryAccessKind, MemoryFaultKind};
use rax_core::sync::kick_bits;
use rax_memory::FlatTranslation;
use shootdown::{Shootdown, SpaceCpu, direct_accesses};

/// Guest page size in bytes.
pub const PAGE_SIZE: u64 = 4096;
const PAGE_MASK: u64 = PAGE_SIZE - 1;

/// Maximum code-invalidation log length before consumers must flush all.
const CODE_LOG_CAPACITY: usize = 4096;

bitflags::bitflags! {
    /// Effective page permissions.
    #[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Default)]
    pub struct Perms: u8 {
        /// Data reads.
        const READ = 1;
        /// Data writes.
        const WRITE = 2;
        /// Instruction fetches.
        const EXEC = 4;
    }
}

impl Perms {
    /// Whether an access of kind `access` is permitted.
    #[inline]
    pub fn allows(self, access: MemoryAccessKind) -> bool {
        self.contains(Self::required(access))
    }

    /// The permission an access of kind `access` requires.
    #[inline]
    pub fn required(access: MemoryAccessKind) -> Perms {
        match access {
            MemoryAccessKind::Read => Perms::READ,
            MemoryAccessKind::Write => Perms::WRITE,
            MemoryAccessKind::Fetch => Perms::EXEC,
        }
    }
}

/// Address-space operation errors.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum MmError {
    /// Misaligned or zero-length request, or an invalid configuration value.
    InvalidArgument(&'static str),
    /// The range extends beyond the address-space limit.
    OutOfRange,
    /// Part of the range is not mapped; `addr` is the first unmapped byte.
    NotMapped { addr: u64 },
    /// The frame arena is exhausted.
    OutOfMemory,
}

impl fmt::Display for MmError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            MmError::InvalidArgument(what) => write!(f, "invalid argument: {what}"),
            MmError::OutOfRange => f.write_str("range exceeds the address-space limit"),
            MmError::NotMapped { addr } => write!(f, "address {addr:#x} is not mapped"),
            MmError::OutOfMemory => f.write_str("guest memory arena exhausted"),
        }
    }
}

impl std::error::Error for MmError {}

/// Linux-style classification of a failed access.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FaultClass {
    /// No VMA covers the address (`SEGV_MAPERR`).
    Unmapped,
    /// A VMA covers the address but forbids the access (`SEGV_ACCERR`).
    Protection,
    /// The page is backed by a source that ends before it (`SIGBUS`,
    /// `BUS_ADRERR`).
    BeyondSource,
    /// The access is allowed but no frame could be allocated.
    OutOfMemory,
}

/// Address-space construction parameters.
#[derive(Clone, Debug)]
pub struct SpaceConfig {
    /// Exclusive upper bound of user virtual addresses; at most 2^48.
    pub va_limit: u64,
    /// Capacity of the frame arena in bytes.
    pub arena_bytes: u64,
    /// Guest-physical ranges the arena must never allocate.
    pub reserved_phys: Vec<(u64, u64)>,
}

/// Attributes of a new mapping.
#[derive(Clone, Debug)]
pub struct Mapping {
    /// Effective permissions.
    pub perms: Perms,
    /// Initial contents.
    pub backing: Backing,
    /// `MAP_SHARED` rather than private.
    pub shared: bool,
    /// Label for diagnostics (`[stack]`, a path, ...).
    pub name: Option<Arc<str>>,
    /// Personality-defined flags carried with the VMA.
    pub flags: u32,
}

impl Mapping {
    /// Private anonymous memory with `perms`.
    pub fn anonymous(perms: Perms) -> Self {
        Mapping {
            perms,
            backing: Backing::Anonymous,
            shared: false,
            name: None,
            flags: 0,
        }
    }

    /// Sets the diagnostic name.
    pub fn named(mut self, name: impl Into<Arc<str>>) -> Self {
        self.name = Some(name.into());
        self
    }
}

/// Pending code-cache invalidations for a consumer.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum CodeChanges {
    /// Nothing changed since the consumer's epoch.
    None,
    /// These `(start, len)` ranges changed.
    Ranges(Vec<(u64, u64)>),
    /// Too much changed to enumerate; discard every cached translation.
    All,
}

#[derive(Clone, Debug)]
struct CodeLog {
    /// Epoch of the entry before `entries[0]`.
    base: u64,
    entries: VecDeque<(u64, u64)>,
}

/// An object extent attached to the arena.
#[derive(Clone, Debug)]
struct Attached {
    /// The object's identity and the extent's offset in it.
    key: (u64, u64, u64),
    /// The object (kept open while attached).
    object: Arc<SharedObject>,
    /// Pages pointing into the extent.
    refs: u64,
    /// Attached for writing.
    writable: bool,
    /// Bytes physically attached within the arena extent. Windows file views
    /// stop at page-rounded EOF and must be replaced after the file grows.
    len: u64,
}

/// The attached extents: by object extent, and by arena address.
#[derive(Clone, Debug, Default)]
struct Extents {
    by_key: HashMap<(u64, u64, u64), u64>,
    at: BTreeMap<u64, Attached>,
    /// Pages pointing into any extent.
    pages: u64,
}

struct Inner {
    /// See [`AddressSpace::number`].
    number: u64,
    va_limit: u64,
    arena: FrameArena,
    table: PageTable,
    vmas: Mutex<VmaMap>,
    /// See [`AddressSpace::layout_epoch`].
    layout_epoch: AtomicU64,
    code: Mutex<CodeLog>,
    epoch: AtomicU64,
    /// See [`AddressSpace::mapping_epoch`].
    mapping_epoch: AtomicU64,
    /// See [`AddressSpace::has_shared_code`].
    shared_code: AtomicBool,
    extents: Mutex<Extents>,
    residency: OnceLock<Residency>,
    cpus: Mutex<Vec<SpaceCpu>>,
}

fn next_number() -> u64 {
    static NEXT: AtomicU64 = AtomicU64::new(1);
    NEXT.fetch_add(1, Ordering::Relaxed)
}

#[derive(Default)]
struct Residency {
    peak_pages: AtomicU64,
    resolved_faults: AtomicU32,
}

/// A guest process's user address space. Clones share the same space.
#[derive(Clone)]
pub struct AddressSpace {
    inner: Arc<Inner>,
    /// The notes of the CPU that uses this handle, see
    /// [`AddressSpace::for_cpu`].
    held: Option<Arc<HeldPages>>,
}

/// An address-space reference that does not keep the process's mappings alive.
#[derive(Clone)]
pub struct WeakAddressSpace(Weak<Inner>);

impl WeakAddressSpace {
    pub fn upgrade(&self) -> Option<AddressSpace> {
        self.0
            .upgrade()
            .map(|inner| AddressSpace { inner, held: None })
    }
}

impl fmt::Debug for AddressSpace {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("AddressSpace")
            .field("va_limit", &self.inner.va_limit)
            .field("vmas", &self.inner.vmas.lock().unwrap().len())
            .finish_non_exhaustive()
    }
}

#[inline]
fn fault(addr: u64, access: MemoryAccessKind, kind: MemoryFaultKind) -> GuestMemoryFault {
    GuestMemoryFault {
        address: addr,
        size: 1,
        access,
        kind,
    }
}

/// Validates a page-aligned, non-empty `[start, start + len)` below `limit`.
fn check_range(start: u64, len: u64, limit: u64) -> Result<u64, MmError> {
    if start & PAGE_MASK != 0 || len & PAGE_MASK != 0 {
        return Err(MmError::InvalidArgument("range is not page-aligned"));
    }
    if len == 0 {
        return Err(MmError::InvalidArgument("empty range"));
    }
    let end = start.checked_add(len).ok_or(MmError::OutOfRange)?;
    if end > limit {
        return Err(MmError::OutOfRange);
    }
    Ok(end)
}

impl AddressSpace {
    pub fn downgrade(&self) -> WeakAddressSpace {
        WeakAddressSpace(Arc::downgrade(&self.inner))
    }

    /// Creates an empty address space.
    pub fn new(config: SpaceConfig) -> Result<Self, MmError> {
        if config.va_limit == 0
            || config.va_limit & PAGE_MASK != 0
            || config.va_limit > 1 << (pagetable::VPN_BITS + 12)
        {
            return Err(MmError::InvalidArgument("va_limit"));
        }
        Ok(AddressSpace {
            inner: Arc::new(Inner {
                number: next_number(),
                va_limit: config.va_limit,
                arena: FrameArena::new(config.arena_bytes, &config.reserved_phys)?,
                table: PageTable::new(),
                vmas: Mutex::new(VmaMap::new()),
                layout_epoch: AtomicU64::new(0),
                code: Mutex::new(CodeLog {
                    base: 0,
                    entries: VecDeque::new(),
                }),
                epoch: AtomicU64::new(0),
                mapping_epoch: AtomicU64::new(0),
                shared_code: AtomicBool::new(false),
                extents: Mutex::new(Extents::default()),
                residency: OnceLock::new(),
                cpus: Mutex::new(Vec::new()),
            }),
            held: None,
        })
    }

    /// Distinguishes this address space from all others that this host process
    /// has created.
    pub fn number(&self) -> u64 {
        self.inner.number
    }

    /// Exclusive upper bound of user virtual addresses.
    pub fn va_limit(&self) -> u64 {
        self.inner.va_limit
    }

    /// Epoch reclamation domain guarding concurrent frame/extent reuse.
    #[inline]
    pub fn ebr_domain(&self) -> &Arc<rax_core::sync::EpochDomain> {
        self.inner.arena.ebr_domain()
    }

    /// Whether a page of a shared object was ever executable. Such a page can be
    /// written through another mapping or by another process, which
    /// [`Self::code_changes_since`] does not report.
    #[inline]
    pub fn has_shared_code(&self) -> bool {
        self.inner.shared_code.load(Ordering::Acquire)
    }

    fn note_shared_code(&self, backing: &Backing, perms: Perms) {
        if perms.contains(Perms::EXEC) && matches!(backing, Backing::Shared { .. }) {
            self.inner.shared_code.store(true, Ordering::Release);
        }
    }

    /// Whether other threads or a write watch can observe direct stores.
    fn observes_stores(&self) -> bool {
        self.inner.arena.ebr_domain().has_participants()
            || rax_memory::reservations::write_watches_active()
    }

    /// Atomically load an aligned 32-bit guest word (for futex/ulock/kuser).
    pub fn read_atomic_u32(&self, va: u64) -> Result<u32, GuestMemoryFault> {
        if va & 3 != 0 {
            let mut b = [0u8; 4];
            self.read(va, &mut b)?;
            return Ok(u32::from_le_bytes(b));
        }
        let pa = self.translate(va, MemoryAccessKind::Read)?;
        Ok(self.inner.arena.read_atomic_u32(pa))
    }

    /// Atomically store an aligned 32-bit guest word (for futex/ulock/kuser).
    pub fn write_atomic_u32(&self, va: u64, val: u32) -> Result<(), GuestMemoryFault> {
        if va & 3 != 0 {
            return self.write(va, &val.to_le_bytes());
        }
        let pa = self.translate(va, MemoryAccessKind::Write)?;
        self.inner.arena.write_atomic_u32(pa, val);
        self.note_stored(va, 4);
        Ok(())
    }

    /// Atomically compare-and-exchange an aligned 32-bit guest word.
    pub fn compare_exchange_u32(
        &self,
        va: u64,
        expected: u32,
        desired: u32,
    ) -> Result<Result<u32, u32>, GuestMemoryFault> {
        if va & 3 != 0 {
            return Err(fault(va, MemoryAccessKind::Write, MemoryFaultKind::Other));
        }
        let pa = self.translate(va, MemoryAccessKind::Write)?;
        let result = self.inner.arena.compare_exchange_u32(pa, expected, desired);
        if result.is_ok() {
            self.note_stored(va, 4);
        }
        Ok(result)
    }

    /// The guest-physical memory holding every frame (for CPU models that
    /// address memory physically).
    pub fn physical_memory(&self) -> &Arc<GuestMemoryMmap> {
        self.inner.arena.memory()
    }

    /// Pages currently populated: private frames and pages of attached
    /// shared objects.
    pub fn resident_pages(&self) -> u64 {
        self.inner.arena.frames_in_use() + self.inner.extents.lock().unwrap().pages
    }

    pub fn track_residency(&self) {
        self.inner.residency.get_or_init(|| Residency {
            peak_pages: AtomicU64::new(self.resident_pages()),
            ..Residency::default()
        });
    }

    /// Current and peak populated pages and successful demand/COW faults.
    pub fn residency(&self) -> (u64, u64, u32) {
        let pages = self.resident_pages();
        self.inner
            .residency
            .get()
            .map_or((pages, pages, 0), |history| {
                (
                    pages,
                    history.peak_pages.load(Ordering::Relaxed),
                    history.resolved_faults.load(Ordering::Relaxed),
                )
            })
    }

    fn record_resolved_fault(&self) {
        if let Some(history) = self.inner.residency.get() {
            history.resolved_faults.fetch_add(1, Ordering::Relaxed);
            history
                .peak_pages
                .fetch_max(self.resident_pages(), Ordering::Relaxed);
        }
    }

    /// Counts resident pages in private allocations and copied mapped pages.
    /// Iterates the sparse resident table without creating or touching pages.
    pub fn private_resident_pages(&self, mut private_allocation: impl FnMut(u64) -> bool) -> u64 {
        let mut private = 0;
        self.inner
            .table
            .for_each_populated(0, self.inner.va_limit >> 12, |vpn, slot| {
                let pte = slot.load(Ordering::Acquire);
                if pte & PTE_VALID != 0 && (pte & PTE_PRIVATE != 0 || private_allocation(vpn << 12))
                {
                    private += 1;
                }
            });
        private
    }

    /// Host extents attached for shared objects.
    pub fn attached_extents(&self) -> usize {
        self.inner.extents.lock().unwrap().at.len()
    }

    /// Whether two handles refer to the same address space.
    pub fn same_space(&self, other: &AddressSpace) -> bool {
        Arc::ptr_eq(&self.inner, &other.inner)
    }

    fn vmas(&self) -> MutexGuard<'_, VmaMap> {
        self.inner.vmas.lock().unwrap()
    }

    /// Announces a change that [`Self::layout`] shows. The caller still has the
    /// lock of the VMAs.
    fn layout_changed(&self) {
        self.inner.layout_epoch.fetch_add(1, Ordering::Release);
    }

    // ------------------------------------------------------------------
    // Mapping changes
    // ------------------------------------------------------------------

    /// Maps `[start, start + len)` with `mapping`, replacing anything mapped
    /// there (Linux `MAP_FIXED` semantics). Replaced pages are discarded.
    pub fn map(&self, start: u64, len: u64, mapping: Mapping) -> Result<(), MmError> {
        self.map_with_copy(start, len, mapping, false)
    }

    fn map_with_copy(
        &self,
        start: u64,
        len: u64,
        mapping: Mapping,
        copy: bool,
    ) -> Result<(), MmError> {
        let end = check_range(start, len, self.inner.va_limit)?;
        if let Backing::Shared { object, .. } = &mapping.backing {
            object.track(self);
        }
        let mut vmas = self.vmas();
        self.note_shared_code(&mapping.backing, mapping.perms);
        let is_zero = has_zeros(&mapping.backing, mapping.shared);
        vmas.insert(Vma {
            start,
            end,
            perms: mapping.perms,
            backing: mapping.backing,
            shared: mapping.shared,
            name: mapping.name,
            flags: mapping.flags,
        });
        let released = self.release_pages(start, end);
        if is_zero {
            self.contents_cleared(start, end);
        }
        if copy {
            vmas.enable_shared_cow(start, end);
        }
        vmas.coalesce(start, end);
        self.layout_changed();
        drop(vmas);
        self.complete(released);
        Ok(())
    }

    /// Unmaps `[start, start + len)`. Unmapped holes inside the range are not
    /// an error (Linux `munmap`).
    pub fn unmap(&self, start: u64, len: u64) -> Result<(), MmError> {
        let end = check_range(start, len, self.inner.va_limit)?;
        let mut vmas = self.vmas();
        vmas.remove(start, end);
        let released = self.release_pages(start, end);
        self.layout_changed();
        drop(vmas);
        self.complete(released);
        Ok(())
    }

    /// Changes the permissions of `[start, start + len)`. Every byte must be
    /// mapped; otherwise nothing changes and the first hole is reported
    /// (Linux `mprotect` fails with `ENOMEM`).
    pub fn protect(&self, start: u64, len: u64, perms: Perms) -> Result<(), MmError> {
        let end = check_range(start, len, self.inner.va_limit)?;
        let mut vmas = self.vmas();
        if let Some(hole) = first_hole(&vmas, start, end) {
            return Err(MmError::NotMapped { addr: hole });
        }
        vmas.update(start, end, |v| {
            self.note_shared_code(&v.backing, perms);
            v.perms = perms;
        });
        let mut change = Shootdown::default();
        self.inner
            .table
            .for_each_populated(start >> 12, end >> 12, |_, slot| {
                // A store of another thread can acquire the private copy of the
                // page now, without the lock.
                change.note_update(slot, |pte| {
                    let is_shared_copy = pte & PTE_COW != 0;
                    let perms = if is_shared_copy {
                        perms & !Perms::WRITE
                    } else {
                        perms
                    };
                    Some(make_pte(pte & PTE_FRAME, perms) | (pte & PTE_COPY_STATE))
                });
            });
        self.publish(&mut change, start, len);
        vmas.coalesce(start, end);
        self.layout_changed();
        drop(vmas);
        self.complete(change);
        Ok(())
    }

    /// Replaces the `mask` bits of the OS-personality flags of
    /// `[start, start + len)` with those of `bits`, splitting VMAs at the
    /// range ends. Every byte must be mapped; otherwise nothing changes and
    /// the first hole is reported.
    pub fn set_flags(&self, start: u64, len: u64, mask: u32, bits: u32) -> Result<(), MmError> {
        let end = check_range(start, len, self.inner.va_limit)?;
        let mut vmas = self.vmas();
        if let Some(hole) = first_hole(&vmas, start, end) {
            return Err(MmError::NotMapped { addr: hole });
        }
        vmas.update(start, end, |v| v.flags = (v.flags & !mask) | (bits & mask));
        vmas.coalesce(start, end);
        Ok(())
    }

    /// Moves the mapped range `[old, old + len)` to `[new, new + len)`,
    /// keeping page contents without copying, and replacing anything mapped
    /// at the destination (Linux `mremap` with `MREMAP_FIXED`). The source
    /// must be entirely mapped and the ranges must not overlap.
    pub fn remap(&self, old: u64, len: u64, new: u64) -> Result<(), MmError> {
        let old_end = check_range(old, len, self.inner.va_limit)?;
        let new_end = check_range(new, len, self.inner.va_limit)?;
        if old < new_end && new < old_end {
            return Err(MmError::InvalidArgument("overlapping remap"));
        }
        let mut vmas = self.vmas();
        if let Some(hole) = first_hole(&vmas, old, old_end) {
            return Err(MmError::NotMapped { addr: hole });
        }
        vmas.remove(new, new_end);
        let mut change = self.release_pages(new, new_end);
        let tracked = vmas.private_copy_ranges(old, old_end);
        let copied = vmas.shared_cow_ranges(old, old_end);
        for mut piece in vmas.remove(old, old_end) {
            piece.start = piece.start - old + new;
            piece.end = piece.end - old + new;
            vmas.insert(piece);
        }
        for (start, end) in tracked {
            vmas.track_private_copy(start - old + new, end - old + new);
        }
        for (start, end) in copied {
            vmas.enable_shared_cow(start - old + new, end - old + new);
        }
        let table = &self.inner.table;
        let delta_vpn = (new >> 12).wrapping_sub(old >> 12);
        let mut moved = Vec::new();
        let mut removed = Shootdown::default();
        table.for_each_populated(old >> 12, old_end >> 12, |vpn, slot| {
            let pte = slot.swap(0, Ordering::AcqRel);
            removed.note_removed(pte);
            moved.push((vpn, pte));
        });
        self.publish(&mut removed, old, len);
        self.contents_lost(old, len, !moved.is_empty());
        change |= removed;
        for (vpn, pte) in moved {
            table
                .slot(vpn.wrapping_add(delta_vpn))
                .store(pte, Ordering::Release);
        }
        vmas.coalesce(new, new_end);
        self.contents_moved(&vmas, new, new_end);
        self.layout_changed();
        drop(vmas);
        self.complete(change);
        Ok(())
    }

    /// Discards the contents of `[start, start + len)` without unmapping it:
    /// the next access sees fresh pages from the backing (zero for anonymous
    /// memory, the original contents for a private file mapping). This is
    /// `madvise(MADV_DONTNEED)` on private mappings. Every byte must be
    /// mapped.
    pub fn discard(&self, start: u64, len: u64) -> Result<(), MmError> {
        let end = check_range(start, len, self.inner.va_limit)?;
        let vmas = self.vmas();
        if let Some(hole) = first_hole(&vmas, start, end) {
            return Err(MmError::NotMapped { addr: hole });
        }
        let released = self.release_pages(start, end);
        for vma in vmas.overlapping(start, end) {
            if has_zeros(&vma.backing, vma.shared) {
                self.contents_cleared(vma.start.max(start), vma.end.min(end));
            }
        }
        drop(vmas);
        self.complete(released);
        Ok(())
    }

    /// `access_ok`: whether `[addr, addr + len)` lies below the limit.
    pub fn range_ok(&self, addr: u64, len: u64) -> bool {
        addr.checked_add(len)
            .is_some_and(|end| end <= self.inner.va_limit)
    }

    /// Whether the page containing `addr` holds a frame.
    pub fn is_resident(&self, addr: u64) -> bool {
        addr < self.inner.va_limit && self.inner.table.get(addr >> 12) & PTE_VALID != 0
    }

    /// The parts of `[start, end)` whose pages hold frames, in ascending order
    /// and without parts that touch each other. Takes time for each of these
    /// pages, but not for the others.
    pub fn resident_ranges(&self, start: u64, end: u64) -> Vec<(u64, u64)> {
        let mut ranges: Vec<(u64, u64)> = Vec::new();
        let (first, last) = (start >> 12, end.div_ceil(PAGE_SIZE));
        self.inner
            .table
            .for_each_populated(first, last, |vpn, slot| {
                if slot.load(Ordering::Acquire) & PTE_VALID == 0 {
                    return;
                }
                let page = vpn << 12;
                match ranges.last_mut() {
                    Some(range) if range.1 == page => range.1 += PAGE_SIZE,
                    _ => ranges.push((page, page + PAGE_SIZE)),
                }
            });
        ranges
    }

    /// Frees every populated frame in `[start, end)`, and drops the pages'
    /// references to attached extents. The caller holds the VMA lock and calls
    /// [`Self::complete`] when it has released it.
    fn release_pages(&self, start: u64, end: u64) -> Shootdown {
        let arena = &self.inner.arena;
        let mut shared = Vec::new();
        let mut private = Vec::new();
        let mut released = Shootdown::default();
        self.inner
            .table
            .for_each_populated(start >> 12, end >> 12, |_, slot| {
                let pte = slot.swap(0, Ordering::AcqRel);
                if pte & PTE_VALID != 0 {
                    released.note_removed(pte);
                    let frame = pte & PTE_FRAME;
                    if arena.is_extent(frame) {
                        shared.push(frame & !(EXTENT - 1));
                    } else {
                        private.push(frame);
                    }
                }
            });
        self.publish(&mut released, start, end - start);
        let had_pages = !private.is_empty() || !shared.is_empty();
        self.contents_lost(start, end - start, had_pages);
        arena.free_all(private);
        if !shared.is_empty() {
            let mut ext = self.inner.extents.lock().unwrap();
            for base in shared {
                self.unref_extent(&mut ext, base);
            }
        }
        released
    }

    /// Drops one page's reference to the extent at `base`, detaching it
    /// when none is left.
    fn unref_extent(&self, ext: &mut Extents, base: u64) {
        ext.pages -= 1;
        let Some(a) = ext.at.get_mut(&base) else {
            return;
        };
        a.refs -= 1;
        if a.refs == 0 {
            let key = a.key;
            ext.at.remove(&base);
            ext.by_key.remove(&key);
            #[cfg(any(unix, windows))]
            self.inner.arena.detach(base);
            self.inner.arena.free_extent(base);
        }
    }

    /// The arena address of the extent of `object` holding byte `offset`,
    /// attached if it is not yet (and re-attached for writing if the object
    /// can be written and was attached read-only), with a page's reference
    /// added.
    fn ref_extent(&self, object: &Arc<SharedObject>, offset: u64) -> Result<u64, MmError> {
        let id = object.identity();
        let start = offset & !(EXTENT - 1);
        let key = (id.dev, id.ino, start);
        let mut ext = self.inner.extents.lock().unwrap();
        let arena = &self.inner.arena;
        if let Some(&base) = ext.by_key.get(&key) {
            let a = ext.at.get_mut(&base).expect("keyed extents are attached");
            if object.writable() && !a.writable || offset - start >= a.len {
                // A read-only alias of a grown file must not downgrade an
                // extent already used by a shared writable alias.
                let source = if a.writable { &a.object } else { object };
                let len = attach(arena, base, source, start)?;
                a.object = source.clone();
                a.writable = a.object.writable();
                a.len = len;
            }
            a.refs += 1;
            ext.pages += 1;
            return Ok(base);
        }
        let base = arena.alloc_extent()?;
        let len = match attach(arena, base, object, start) {
            Ok(len) => len,
            Err(e) => {
                arena.free_extent(base);
                return Err(e);
            }
        };
        ext.by_key.insert(key, base);
        ext.at.insert(
            base,
            Attached {
                key,
                object: object.clone(),
                refs: 1,
                writable: object.writable(),
                len,
            },
        );
        ext.pages += 1;
        Ok(base)
    }

    /// Object `id` was truncated to `size` bytes: the pages of shared
    /// mappings of it that now lie wholly past its end are dropped, so the
    /// next access is a bus error, as after Linux's `truncate_pagecache`
    /// (and never a touch of a host page the object no longer has).
    pub fn truncated(&self, id: SourceIdentity, size: u64) {
        let vmas = self.vmas();
        let gone: Vec<(u64, u64)> = vmas
            .iter()
            .filter_map(|v| match &v.backing {
                Backing::Shared { object, offset } if object.identity() == id => {
                    let keep = object.page_end(size);
                    let first = if *offset >= keep {
                        v.start
                    } else {
                        v.start.saturating_add(keep - offset)
                    };
                    (first < v.end).then_some((first, v.end))
                }
                _ => None,
            })
            .collect();
        let mut released = Shootdown::default();
        for (start, end) in gone {
            released |= self.release_pages(start, end);
        }
        drop(vmas);
        self.complete(released);
    }

    /// Writes the modified pages of the shared objects mapped in
    /// `[start, start + len)` to them (`msync` with `MS_SYNC`).
    pub fn sync(&self, start: u64, len: u64) -> std::io::Result<()> {
        let end = start.saturating_add(len).min(self.inner.va_limit);
        let arena = &self.inner.arena;
        let mut bases = std::collections::BTreeSet::new();
        self.inner
            .table
            .for_each_populated(start >> 12, end.div_ceil(PAGE_SIZE), |_, slot| {
                let pte = slot.load(Ordering::Acquire);
                if pte & PTE_VALID != 0 && arena.is_extent(pte & PTE_FRAME) {
                    bases.insert((pte & PTE_FRAME) & !(EXTENT - 1));
                }
            });
        #[cfg(any(unix, windows))]
        for base in bases {
            arena.sync(base)?;
        }
        Ok(())
    }

    // ------------------------------------------------------------------
    // Queries
    // ------------------------------------------------------------------

    /// A number that changes whenever [`Self::layout`] does. Read it before the
    /// layout, so that a change in between is noticed the next time.
    #[inline]
    pub fn layout_epoch(&self) -> u64 {
        self.inner.layout_epoch.load(Ordering::Acquire)
    }

    /// Copies of every VMA in ascending order, and the images that
    /// [`Self::note_image`] has announced in memory that is still mapped.
    pub fn layout(&self) -> (Vec<Vma>, Vec<WrittenImage>) {
        let vmas = self.vmas();
        (vmas.iter().cloned().collect(), vmas.images().to_vec())
    }

    /// Notes that a loader has written `image` into mapped memory. The note
    /// lasts until the first byte of the image is unmapped or replaced.
    pub fn note_image(&self, image: WrittenImage) {
        let mut vmas = self.vmas();
        vmas.note_image(image);
        self.layout_changed();
    }

    /// A copy of the VMA containing `addr`.
    pub fn vma_at(&self, addr: u64) -> Option<Vma> {
        self.vmas().find(addr).cloned()
    }

    /// Copies of every VMA in ascending order.
    pub fn vma_snapshot(&self) -> Vec<Vma> {
        self.vmas().iter().cloned().collect()
    }

    /// Copies of the VMAs intersecting `[lo, hi)`.
    pub fn vmas_in(&self, lo: u64, hi: u64) -> Vec<Vma> {
        self.vmas().overlapping(lo, hi).cloned().collect()
    }

    /// Whether no byte of `[start, start + len)` is mapped.
    pub fn is_free(&self, start: u64, len: u64) -> bool {
        match start.checked_add(len) {
            Some(end) => self.vmas().is_free(start, end),
            None => false,
        }
    }

    /// First unmapped byte of `[start, start + len)`, if any.
    pub fn first_unmapped(&self, start: u64, len: u64) -> Option<u64> {
        let end = start.saturating_add(len);
        first_hole(&self.vmas(), start, end)
    }

    /// Highest free `align`-aligned range of `len` bytes within `[low, high)`.
    pub fn find_free_top_down(&self, len: u64, align: u64, low: u64, high: u64) -> Option<u64> {
        self.vmas()
            .find_free_top_down(len, align, low, high.min(self.inner.va_limit))
    }

    /// Lowest free `align`-aligned range of `len` bytes within `[low, high)`.
    pub fn find_free_bottom_up(&self, len: u64, align: u64, low: u64, high: u64) -> Option<u64> {
        self.vmas()
            .find_free_bottom_up(len, align, low, high.min(self.inner.va_limit))
    }

    /// Classifies why an access of kind `access` at `addr` fails (or would
    /// fail), following Linux's signal selection.
    pub fn classify_fault(&self, addr: u64, access: MemoryAccessKind) -> FaultClass {
        let vmas = self.vmas();
        let Some(vma) = vmas.find(addr) else {
            return FaultClass::Unmapped;
        };
        if !vma.perms.allows(access) {
            return FaultClass::Protection;
        }
        if let Some(end) = vma.backing.end() {
            let file_offset = vma.backing.offset() + ((addr & !PAGE_MASK) - vma.start);
            if file_offset >= end {
                return FaultClass::BeyondSource;
            }
        }
        FaultClass::OutOfMemory
    }

    // ------------------------------------------------------------------
    // Translation
    // ------------------------------------------------------------------

    /// Translates `addr` for an access of kind `access`, populating the page
    /// on first touch. Returns the guest-physical address in the arena.
    #[inline]
    pub fn translate(&self, addr: u64, access: MemoryAccessKind) -> Result<u64, GuestMemoryFault> {
        if !self.available() {
            return Err(fault(addr, access, MemoryFaultKind::Other));
        }
        if addr >= self.inner.va_limit {
            return Err(fault(addr, access, MemoryFaultKind::Unmapped));
        }
        self.note_held(addr);
        let pte = self.inner.table.get(addr >> 12);
        if pte & PTE_VALID != 0 {
            if access == MemoryAccessKind::Write && pte & PTE_COW != 0 {
                return self.copy_shared_page(addr, false);
            }
            let need = u64::from(Perms::required(access).bits());
            if pte & need == 0 {
                return Err(fault(addr, access, MemoryFaultKind::Permission));
            }
            if access == MemoryAccessKind::Write
                && pte & (u64::from(Perms::EXEC.bits()) | PTE_TRACK_PRIVATE) != 0
            {
                if pte & u64::from(Perms::EXEC.bits()) != 0 {
                    self.log_code_change(addr & !PAGE_MASK, PAGE_SIZE);
                }
                if pte & PTE_TRACK_PRIVATE != 0 {
                    self.acquire_private_copy(addr);
                }
            }
            return Ok((pte & PTE_FRAME) | (addr & PAGE_MASK));
        }
        let physical = self.populate(addr, access, false)?;
        if access == MemoryAccessKind::Write {
            self.acquire_private_copy(addr);
        }
        Ok(physical)
    }

    /// Return a direct host pointer to the 4 KiB RAM page mapped at `va_page`
    /// (`va_page & 0xFFF == 0`) when the page is populated and a CPU can keep
    /// the access: not to a page before its first-write copy, and for writes
    /// not to code or a page whose private copy is tracked. Returns `None`
    /// otherwise so the caller falls back to full translation.
    pub fn jit_ram_page_host_ptr(&self, va_page: u64, write: bool) -> Option<*mut u8> {
        if write {
            if rax_memory::reservations::write_watches_active() {
                return None;
            }
            // When parallel workers share an address space with LL/SC exclusive
            // monitors (AArch64/AArch32/Thumb/RISC-V), plain stores must pass
            // through `FrameArena::write` so overlapping reservations are
            // invalidated rather than bypassed by cached direct write pointers.
            if self.inner.arena.ebr_domain().has_participants()
                && self.inner.arena.has_registered_monitors()
            {
                return None;
            }
        }
        self.permitted_host_page(va_page, write)
    }

    /// Like [`Self::jit_ram_page_host_ptr`] for stores of a processor that
    /// announces its direct stores to its `monitor`, see
    /// [`Monitor::begin_direct_stores`]. Other threads can use the memory at
    /// the same time.
    ///
    /// [`Monitor::begin_direct_stores`]: rax_memory::reservations::Monitor::begin_direct_stores
    pub fn direct_store_page(
        &self,
        va_page: u64,
        monitor: &rax_memory::reservations::Monitor,
    ) -> Option<*mut u8> {
        let host = self.permitted_host_page(va_page, true)?;
        if self.observes_stores() {
            return monitor.admits_direct_stores(host as usize).then_some(host);
        }
        // Nobody else runs now. Granules that are still open would not notice the stores.
        monitor.readmit_direct_stores(host as usize);
        Some(host)
    }

    /// The host address of the page at `va_page` for stores that `monitor` knows about,
    /// whatever else is reserved in the page. See [`Monitor::open_granule`].
    ///
    /// [`Monitor::open_granule`]: rax_memory::reservations::Monitor::open_granule
    pub fn writable_page(&self, va_page: u64) -> Option<*mut u8> {
        self.permitted_host_page(va_page, true)
    }

    fn permitted_host_page(&self, va_page: u64, write: bool) -> Option<*mut u8> {
        use vm_memory::{GuestAddress, GuestMemory};
        if !self.available() || va_page & PAGE_MASK != 0 || va_page >= self.inner.va_limit {
            return None;
        }
        self.note_held(va_page);
        let pte = self.inner.table.get(va_page >> 12);
        let access = if write { Perms::WRITE } else { Perms::READ };
        if !direct_accesses(pte).contains(access) {
            return None;
        }
        let frame = pte & PTE_FRAME;
        self.inner
            .arena
            .memory()
            .get_host_address(GuestAddress(frame))
            .ok()
    }

    /// Translates ignoring page permissions (loader and debugger access).
    /// The address must still be mapped.
    pub fn translate_raw(
        &self,
        addr: u64,
        access: MemoryAccessKind,
    ) -> Result<u64, GuestMemoryFault> {
        if !self.available() {
            return Err(fault(addr, access, MemoryFaultKind::Other));
        }
        if addr >= self.inner.va_limit {
            return Err(fault(addr, access, MemoryFaultKind::Unmapped));
        }
        let pte = self.inner.table.get(addr >> 12);
        if pte & PTE_VALID != 0 {
            if access == MemoryAccessKind::Write && pte & PTE_COW != 0 {
                return self.copy_shared_page(addr, true);
            }
            if access == MemoryAccessKind::Write {
                self.check_raw_write(addr, pte & PTE_FRAME)?;
                if pte & PTE_TRACK_PRIVATE != 0 {
                    self.acquire_private_copy(addr);
                }
                if pte & u64::from(Perms::EXEC.bits()) != 0 {
                    self.log_code_change(addr & !PAGE_MASK, PAGE_SIZE);
                }
            }
            return Ok((pte & PTE_FRAME) | (addr & PAGE_MASK));
        }
        let pa = self.populate(addr, access, true)?;
        if access == MemoryAccessKind::Write {
            self.check_raw_write(addr, pa & !PAGE_MASK)?;
            self.acquire_private_copy(addr);
        }
        Ok(pa)
    }

    /// A write ignoring permissions still cannot store into a shared
    /// object attached read-only (a file not open for writing): as a
    /// forced write to such a mapping, it is refused.
    fn check_raw_write(&self, addr: u64, frame: u64) -> Result<(), GuestMemoryFault> {
        if !self.inner.arena.is_extent(frame) {
            return Ok(());
        }
        let ext = self.inner.extents.lock().unwrap();
        match ext.at.get(&(frame & !(EXTENT - 1))) {
            Some(a) if !a.writable => Err(fault(
                addr,
                MemoryAccessKind::Write,
                MemoryFaultKind::Permission,
            )),
            _ => Ok(()),
        }
    }

    #[cold]
    fn populate(
        &self,
        addr: u64,
        access: MemoryAccessKind,
        ignore_perms: bool,
    ) -> Result<u64, GuestMemoryFault> {
        let vmas = self.vmas();
        let Some(vma) = vmas.find(addr) else {
            return Err(fault(addr, access, MemoryFaultKind::Unmapped));
        };
        if !ignore_perms && !vma.perms.allows(access) {
            return Err(fault(addr, access, MemoryFaultKind::Permission));
        }
        let page = addr & !PAGE_MASK;
        let copy_state = if vmas.tracks_private_copy(page) {
            PTE_TRACK_PRIVATE
        } else {
            0
        };
        let slot = self.inner.table.slot(addr >> 12);
        // Populated while this thread waited for the lock.
        let existing = slot.load(Ordering::Acquire);
        if existing & PTE_VALID != 0 {
            if access == MemoryAccessKind::Write && existing & PTE_COW != 0 {
                return self.private_shared_frame(vma, addr, existing);
            }
            return Ok((existing & PTE_FRAME) | (addr & PAGE_MASK));
        }
        let arena = &self.inner.arena;
        if let Backing::Shared { object, offset } = &vma.backing {
            let file_offset = offset + (page - vma.start);
            if vma.backing.end().is_some_and(|end| file_offset >= end) {
                return Err(fault(addr, access, MemoryFaultKind::Other));
            }
            let copy = vmas.copies_shared_page(page);
            if copy && access == MemoryAccessKind::Write {
                return self.private_shared_frame(vma, addr, 0);
            }
            let base = self
                .ref_extent(object, file_offset)
                .map_err(|_| fault(addr, access, MemoryFaultKind::Other))?;
            let frame = base + (file_offset & (EXTENT - 1));
            let (perms, flags) = if copy {
                (vma.perms & !Perms::WRITE, copy_state | PTE_COW)
            } else {
                (vma.perms, copy_state)
            };
            slot.store(make_pte(frame, perms) | flags, Ordering::Release);
            self.record_resolved_fault();
            if access == MemoryAccessKind::Write && vma.perms.contains(Perms::EXEC) {
                self.log_code_change(page, PAGE_SIZE);
            }
            return Ok(frame | (addr & PAGE_MASK));
        }
        let frame = arena
            .alloc_page(page)
            .map_err(|_| fault(addr, access, MemoryFaultKind::Other))?;
        if let Backing::Source { .. } = vma.backing {
            let mut buf = [0u8; PAGE_SIZE as usize];
            match vma.backing.fill_page(page - vma.start, &mut buf) {
                Ok(true) => arena.write(frame, &buf),
                Ok(false) | Err(_) => {
                    arena.free(frame);
                    return Err(fault(addr, access, MemoryFaultKind::Other));
                }
            }
            if !vma.shared {
                self.contents_loaded(page, &buf);
            }
        }
        slot.store(make_pte(frame, vma.perms) | copy_state, Ordering::Release);
        self.record_resolved_fault();
        if access == MemoryAccessKind::Write && vma.perms.contains(Perms::EXEC) {
            self.log_code_change(page, PAGE_SIZE);
        }
        Ok(frame | (addr & PAGE_MASK))
    }

    // ------------------------------------------------------------------
    // Host access
    // ------------------------------------------------------------------

    /// Walks `[addr, addr + len)` page by page, translating each chunk before
    /// any data moves so a fault leaves memory untouched.
    fn chunks(
        &self,
        addr: u64,
        len: usize,
        access: MemoryAccessKind,
        raw: bool,
    ) -> Result<Vec<(u64, usize)>, GuestMemoryFault> {
        let mut out = Vec::with_capacity(len / PAGE_SIZE as usize + 2);
        let mut cur = addr;
        let mut left = len;
        while left > 0 {
            let chunk = ((PAGE_SIZE - (cur & PAGE_MASK)) as usize).min(left);
            let pa = if raw {
                self.translate_raw(cur, access)?
            } else {
                self.translate(cur, access)?
            };
            out.push((pa, chunk));
            left -= chunk;
            cur = cur
                .checked_add(chunk as u64)
                .ok_or_else(|| fault(u64::MAX, access, MemoryFaultKind::Unmapped))?;
        }
        Ok(out)
    }

    fn copy_out(&self, chunks: &[(u64, usize)], buf: &mut [u8]) {
        let mut off = 0;
        for &(pa, n) in chunks {
            self.inner.arena.read(pa, &mut buf[off..off + n]);
            off += n;
        }
    }

    fn copy_in(&self, chunks: &[(u64, usize)], data: &[u8]) {
        let mut off = 0;
        for &(pa, n) in chunks {
            self.inner.arena.write(pa, &data[off..off + n]);
            off += n;
        }
    }

    /// Whether `[addr, addr + len)` is non-empty and lies in one page: the
    /// common case of a CPU's access, which [`AddressSpace::chunks`] would
    /// walk as a single chunk, translated here without building the list.
    #[inline]
    fn in_one_page(addr: u64, len: usize) -> bool {
        len != 0 && (addr & PAGE_MASK) as usize + len <= PAGE_SIZE as usize
    }

    /// Reads guest memory with user-access permission checks.
    #[inline]
    pub fn read(&self, addr: u64, buf: &mut [u8]) -> Result<(), GuestMemoryFault> {
        if Self::in_one_page(addr, buf.len()) {
            let pa = self.translate(addr, MemoryAccessKind::Read)?;
            self.inner.arena.read(pa, buf);
            return Ok(());
        }
        let chunks = self.chunks(addr, buf.len(), MemoryAccessKind::Read, false)?;
        self.copy_out(&chunks, buf);
        Ok(())
    }

    /// Writes guest memory with user-access permission checks. On a fault no
    /// byte is written.
    #[inline]
    pub fn write(&self, addr: u64, data: &[u8]) -> Result<(), GuestMemoryFault> {
        if Self::in_one_page(addr, data.len()) {
            let pa = self.translate(addr, MemoryAccessKind::Write)?;
            self.inner.arena.write(pa, data);
            self.note_stored(addr, data.len());
            return Ok(());
        }
        let chunks = self.chunks(addr, data.len(), MemoryAccessKind::Write, false)?;
        self.copy_in(&chunks, data);
        self.note_stored(addr, data.len());
        Ok(())
    }

    /// Reads instruction bytes, requiring execute permission.
    #[inline]
    pub fn fetch(&self, addr: u64, buf: &mut [u8]) -> Result<(), GuestMemoryFault> {
        if Self::in_one_page(addr, buf.len()) {
            let pa = self.translate(addr, MemoryAccessKind::Fetch)?;
            self.inner.arena.read(pa, buf);
            return Ok(());
        }
        let chunks = self.chunks(addr, buf.len(), MemoryAccessKind::Fetch, false)?;
        self.copy_out(&chunks, buf);
        Ok(())
    }

    /// Checks that an access of kind `access` to `[addr, addr + len)` would
    /// succeed, populating pages as the access would, without moving data.
    /// The pages are walked as [`AddressSpace::chunks`] walks them, but
    /// nothing is kept: `len` may describe far more memory than exists (a
    /// guest's vector length), so the first fault ends the walk at no cost
    /// proportional to `len`.
    pub fn probe(
        &self,
        addr: u64,
        len: usize,
        access: MemoryAccessKind,
    ) -> Result<(), GuestMemoryFault> {
        let mut cur = addr;
        let mut left = len;
        while left > 0 {
            let chunk = ((PAGE_SIZE - (cur & PAGE_MASK)) as usize).min(left);
            self.translate(cur, access)?;
            left -= chunk;
            cur = cur
                .checked_add(chunk as u64)
                .ok_or_else(|| fault(u64::MAX, access, MemoryFaultKind::Unmapped))?;
        }
        Ok(())
    }

    /// Reads mapped memory ignoring permissions.
    pub fn read_raw(&self, addr: u64, buf: &mut [u8]) -> Result<(), GuestMemoryFault> {
        let chunks = self.chunks(addr, buf.len(), MemoryAccessKind::Read, true)?;
        self.copy_out(&chunks, buf);
        Ok(())
    }

    /// Writes mapped memory ignoring permissions.
    pub fn write_raw(&self, addr: u64, data: &[u8]) -> Result<(), GuestMemoryFault> {
        let chunks = self.chunks(addr, data.len(), MemoryAccessKind::Write, true)?;
        self.copy_in(&chunks, data);
        self.note_stored(addr, data.len());
        Ok(())
    }

    /// Reads a NUL-terminated string of at most `max` bytes (excluding the
    /// NUL) with user-access checks. Returns `Ok(None)` when no NUL occurs
    /// within `max + 1` bytes.
    pub fn read_cstr(&self, addr: u64, max: usize) -> Result<Option<Vec<u8>>, GuestMemoryFault> {
        let mut out = Vec::new();
        let mut cur = addr;
        loop {
            let chunk = (PAGE_SIZE - (cur & PAGE_MASK)) as usize;
            let mut buf = vec![0u8; chunk];
            self.read(cur, &mut buf)?;
            if let Some(nul) = buf.iter().position(|&b| b == 0) {
                out.extend_from_slice(&buf[..nul]);
                return Ok((out.len() <= max).then_some(out));
            }
            out.extend_from_slice(&buf);
            if out.len() > max {
                return Ok(None);
            }
            cur = cur.checked_add(chunk as u64).ok_or_else(|| {
                fault(u64::MAX, MemoryAccessKind::Read, MemoryFaultKind::Unmapped)
            })?;
        }
    }

    /// Loads bytes at a guest-physical address from [`AddressSpace::translate`].
    /// The range must not cross the translated page.
    #[inline]
    pub fn load_phys(&self, pa: u64, buf: &mut [u8]) {
        self.inner.arena.read(pa, buf);
    }

    /// Stores bytes at a guest-physical address from [`AddressSpace::translate`].
    /// The range must not cross the translated page.
    #[inline]
    pub fn store_phys(&self, pa: u64, data: &[u8]) {
        self.inner.arena.write(pa, data);
    }

    // ------------------------------------------------------------------
    // Code invalidation
    // ------------------------------------------------------------------

    /// Reports a finished store of `len` bytes at `addr` again if it is in an
    /// executable page. [`Self::translate`] reports it before it happens, and
    /// another CPU can compare its compiled code with the memory in between. A
    /// recording also gets the contents, unless an instruction has stored them.
    #[inline]
    pub fn note_stored(&self, addr: u64, len: usize) {
        rax_record::session::changed(self.number(), addr, len as u64, |bytes| {
            self.read_raw(addr, bytes).is_ok()
        });
        let mut page = addr & !PAGE_MASK;
        let last = addr.saturating_add((len as u64).saturating_sub(1));
        while page <= last && page < self.inner.va_limit {
            let pte = self.inner.table.get(page >> 12);
            if pte & PTE_VALID != 0 && pte & u64::from(Perms::EXEC.bits()) != 0 {
                self.log_code_change(page, PAGE_SIZE);
            }
            page += PAGE_SIZE;
        }
    }

    /// Tells a recording that `[start, start + len)` no longer has the contents
    /// that it had. Only `had_pages` tells whether the guest can have seen others
    /// than those of its backing.
    fn contents_lost(&self, start: u64, len: u64, had_pages: bool) {
        rax_record::session::unmapped(self.number(), start, len, had_pages);
    }

    /// Tells a recording what a page of a file has. From now on, only this address
    /// space can change it.
    fn contents_loaded(&self, page: u64, bytes: &[u8]) {
        rax_record::session::loaded(self.number(), page, bytes);
    }

    /// Tells a recording that `[start, end)` has only zeros.
    fn contents_cleared(&self, start: u64, end: u64) {
        rax_record::session::cleared(self.number(), start, end - start);
    }

    /// Tells a recording what `[start, end)` has after pages have moved there.
    fn contents_moved(&self, vmas: &VmaMap, start: u64, end: u64) {
        if !rax_record::session::has_memory() {
            return;
        }
        for vma in vmas.overlapping(start, end) {
            // Others can change the pages of a shared object at any time.
            if vma.shared || matches!(vma.backing, Backing::Shared { .. }) {
                continue;
            }
            let (mut last, end) = (vma.start.max(start), vma.end.min(end));
            let is_zero = has_zeros(&vma.backing, vma.shared);
            for (first, next) in self.resident_ranges(last, end) {
                if is_zero {
                    self.contents_cleared(last, first);
                }
                if rax_record::session::has_checkpoints() {
                    let mut bytes = [0; PAGE_SIZE as usize];
                    for page in (first..next).step_by(bytes.len()) {
                        self.load_phys(self.inner.table.get(page >> 12) & PTE_FRAME, &mut bytes);
                        self.contents_loaded(page, &bytes);
                    }
                }
                last = next;
            }
            if is_zero {
                self.contents_cleared(last, end);
            }
        }
    }

    /// Records a store to code and lets running CPUs notice it. The CPU that
    /// stores can be one of them, so this does not wait. The other processor has
    /// to synchronize in order to execute the new code on real machines, too.
    fn log_code_change(&self, start: u64, len: u64) {
        self.record_code_change(start, len);
        self.request(kick_bits::SMC);
    }

    fn record_code_change(&self, start: u64, len: u64) {
        let mut log = self.inner.code.lock().unwrap();
        if log.entries.len() == CODE_LOG_CAPACITY {
            log.entries.pop_front();
            log.base += 1;
        }
        log.entries.push_back((start, len));
        self.inner
            .epoch
            .store(log.base + log.entries.len() as u64, Ordering::Release);
    }

    /// Whether the physical arena remains accessible after host mapping operations.
    /// CPU adapters must check this before using cached host pointers.
    #[inline]
    pub fn available(&self) -> bool {
        self.inner.arena.available()
    }

    /// Publish explicit instruction-cache synchronization by a personality.
    /// Consumers invalidate this range at their next user-entry boundary, and
    /// CPUs in the guest have done it when this returns.
    /// The caller validates its architectural address range first.
    pub fn synchronize_code(&self, start: u64, len: u64) {
        if len != 0 {
            self.record_code_change(start, len);
            self.interrupt_cpus(kick_bits::SMC);
        }
    }

    /// The current code-change epoch.
    #[inline]
    pub fn code_epoch(&self) -> u64 {
        self.inner.epoch.load(Ordering::Acquire)
    }

    /// Code changes after `epoch`, and the epoch they bring a consumer to.
    pub fn code_changes_since(&self, epoch: u64) -> (CodeChanges, u64) {
        let log = self.inner.code.lock().unwrap();
        let now = log.base + log.entries.len() as u64;
        if epoch >= now {
            return (CodeChanges::None, now);
        }
        if epoch < log.base {
            return (CodeChanges::All, now);
        }
        let skip = (epoch - log.base) as usize;
        let mut ranges: Vec<_> = log.entries.iter().skip(skip).copied().collect();
        // A store is reported before and after it happens.
        ranges.dedup();
        (CodeChanges::Ranges(ranges), now)
    }
}

#[cfg(unix)]
pub fn native_page_size() -> u64 {
    // SAFETY: sysconf takes an integer argument.
    let page = unsafe { libc::sysconf(libc::_SC_PAGESIZE) };
    if page > 0 { page as u64 } else { PAGE_SIZE }
}

/// Attaches the extent of `object` at `start` over arena extent `base`.
fn attach(
    arena: &FrameArena,
    base: u64,
    object: &SharedObject,
    start: u64,
) -> Result<u64, MmError> {
    #[cfg(unix)]
    {
        use std::os::fd::AsRawFd;
        let host_page = native_page_size();
        let len = object.extent_len(start, arena::EXTENT, host_page);
        if len == 0 {
            return Err(MmError::OutOfMemory);
        }
        let attached = match (object.host_file(), object.memory()) {
            (Some(f), _) => arena.attach(base, f.as_raw_fd(), start, len, object.writable()),
            (None, Some(m)) => arena.attach_memory(base, m.as_ref(), start, len, object.writable()),
            (None, None) => return Err(MmError::OutOfMemory),
        };
        attached.map_err(|_| MmError::OutOfMemory)?;
        Ok(len)
    }
    #[cfg(windows)]
    {
        if let Some(memory) = object.memory() {
            let len = object.extent_len(start, arena::EXTENT, PAGE_SIZE);
            if len == 0 {
                return Err(MmError::OutOfMemory);
            }
            arena
                .attach_memory_keeping(base, memory, start, len, object.writable())
                .map_err(|_| MmError::OutOfMemory)?;
            return Ok(len);
        }
        let file = object.host_file().ok_or(MmError::OutOfMemory)?;
        // Unlike a POSIX mmap, a Windows section view cannot extend past the
        // section's page-rounded size. Keep the rest of the arena extent private;
        // the backing's end check rejects guest pages beyond the actual file.
        let remaining = file
            .metadata()
            .map_err(|_| MmError::OutOfMemory)?
            .len()
            .saturating_sub(start);
        let file_span = remaining.div_ceil(PAGE_SIZE).saturating_mul(PAGE_SIZE);
        let len = object
            .extent_len(start, arena::EXTENT, PAGE_SIZE)
            .min(file_span);
        arena
            .attach(base, file, start, len, object.writable())
            .map_err(|_| MmError::OutOfMemory)?;
        Ok(len)
    }
    #[cfg(not(any(unix, windows)))]
    {
        let _ = (arena, base, object, start);
        Err(MmError::OutOfMemory)
    }
}

/// Whether pages of such a mapping have only zeros until this address space
/// writes to them.
fn has_zeros(backing: &Backing, shared: bool) -> bool {
    matches!(backing, Backing::Anonymous) && !shared
}

fn first_hole(vmas: &VmaMap, start: u64, end: u64) -> Option<u64> {
    let mut cursor = start;
    for v in vmas.overlapping(start, end) {
        if v.start > cursor {
            return Some(cursor);
        }
        cursor = v.end;
        if cursor >= end {
            return None;
        }
    }
    (cursor < end).then_some(cursor)
}

impl FlatTranslation for AddressSpace {
    #[inline]
    fn translate(&self, linear: u64, access: MemoryAccessKind) -> Result<u64, GuestMemoryFault> {
        AddressSpace::translate(self, linear, access)
    }

    #[inline]
    fn jit_ram_page_host_ptr(&self, va_page: u64, write: bool) -> Option<*mut u8> {
        AddressSpace::jit_ram_page_host_ptr(self, va_page, write)
    }
}
