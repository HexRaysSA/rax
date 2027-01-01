//! Host-backed physical frame arena.
//!
//! Guest pages live in one contiguous anonymous host mapping, exposed as a
//! single-region [`GuestMemoryMmap`] at guest-physical address zero so that
//! CPU models built around guest-physical memory (the x86-64 MMU) can use it
//! directly. On Unix, host pages are backed on demand. On Windows with
//! placeholder APIs, the arena commits a 256 KiB extent when it is first
//! allocated. The arena size bounds guest memory without committing it up front.
//!
//! Frames are handed out by a bump pointer, then recycled through a free
//! list. Recycled frames are zeroed before reuse. Reserved physical ranges
//! (for example the x86-64 local-APIC window that the x86 MMU shadows) are
//! never handed out. The pages of 64 KiB of guest memory get frames that follow
//! each other if there are enough of them (`neighbours.rs`).
//!
//! Shared mappings take *extents* instead: [`EXTENT`]-sized, host-page
//! aligned stretches handed out from the top of the arena down, over which
//! [`FrameArena::attach`] lays a host `MAP_SHARED` mapping of a file's
//! extent, so the guest-physical pages there are the host object's pages.
//! [`FrameArena::detach`] lays anonymous memory back. The two allocators
//! meet in the middle; neither passes the other.

use std::sync::{Arc, Mutex};

use vm_memory::{GuestAddress, GuestMemoryMmap};

use super::{MmError, PAGE_SIZE};

mod neighbours;
#[cfg(unix)]
mod process_backing;

#[derive(Clone, Debug)]
struct ArenaState {
    /// Next frame that is not used and does not wait for a page.
    bump: u64,
    /// Frames that wait for the neighbours of a page.
    neighbours: neighbours::Neighbours,
    /// Frames returned by `free`, reused LIFO.
    free: Vec<u64>,
    /// Frames currently allocated.
    in_use: u64,
    /// Lowest extent ever handed out (the arena's end before any); frames
    /// stay below it.
    top: u64,
    /// Extents returned by `free_extent`.
    free_extents: Vec<u64>,
}

impl ArenaState {
    /// The state of an arena of `size` bytes without an allocated frame.
    fn new(size: u64) -> Self {
        Self {
            bump: 0,
            neighbours: neighbours::Neighbours::default(),
            free: Vec::new(),
            in_use: 0,
            top: size,
            free_extents: Vec::new(),
        }
    }
}

/// Bytes of a shared object attached at once: 256 KiB, a multiple of every
/// host page size (4, 16, or 64 KiB), so host-page-aligned in the arena and
/// in the object.
pub const EXTENT: u64 = 256 << 10;

/// A fixed-size pool of 4 KiB guest frames.
#[derive(Debug)]
pub struct FrameArena {
    mem: Arc<GuestMemoryMmap>,
    domain: Arc<rax_memory::reservations::MemoryDomain>,
    #[cfg(unix)]
    process_backing: Option<process_backing::ProcessBacking>,
    #[cfg(windows)]
    windows: Option<Arc<super::windows_arena::WindowsArena>>,
    size: u64,
    reserved: Vec<(u64, u64)>,
    state: Arc<Mutex<ArenaState>>,
    ebr: Arc<rax_core::sync::EpochDomain>,
}

impl FrameArena {
    /// Whether this host provides the fixed-address shared-file mapping API.
    /// This reports OS capability, not whether a particular allocation fits.
    pub fn supports_shared_mappings() -> bool {
        #[cfg(windows)]
        {
            super::windows_arena::WindowsArena::supported()
        }
        #[cfg(unix)]
        {
            true
        }
        #[cfg(not(any(unix, windows)))]
        {
            false
        }
    }

    /// Creates an arena of `size` bytes (rounded down to whole pages) that
    /// never allocates frames overlapping any `(start, len)` in `reserved`.
    pub fn new(size: u64, reserved: &[(u64, u64)]) -> Result<Self, MmError> {
        let size = size & !(PAGE_SIZE - 1);
        if size < PAGE_SIZE || size > usize::MAX as u64 {
            return Err(MmError::InvalidArgument("arena size"));
        }
        #[cfg(windows)]
        let windows = super::windows_arena::WindowsArena::new(size as usize)
            .map_err(|_| MmError::OutOfMemory)?;
        #[cfg(windows)]
        let mem = if let Some(owner) = &windows {
            // SAFETY: owner retains the entire reservation through all memory
            // clones. Mapping changes are serialized with guest execution;
            // failed rollback revokes both checked access and CPU entry.
            let region = unsafe {
                vm_memory::MmapRegion::<()>::from_raw_with_access(
                    owner.as_ptr(),
                    size as usize,
                    owner.clone(),
                    owner.clone(),
                )
            }
            .map_err(|_| MmError::OutOfMemory)?;
            let region = vm_memory::GuestRegionMmap::new(region, GuestAddress(0))
                .ok_or(MmError::OutOfMemory)?;
            GuestMemoryMmap::from_regions(vec![region]).map_err(|_| MmError::OutOfMemory)?
        } else {
            GuestMemoryMmap::<()>::from_ranges(&[(GuestAddress(0), size as usize)])
                .map_err(|_| MmError::OutOfMemory)?
        };
        #[cfg(not(windows))]
        let mem = GuestMemoryMmap::<()>::from_ranges(&[(GuestAddress(0), size as usize)])
            .map_err(|_| MmError::OutOfMemory)?;
        let mem = Arc::new(mem);
        let domain = rax_memory::reservations::MemoryDomain::for_memory(&mem);
        Ok(FrameArena {
            mem,
            domain,
            #[cfg(unix)]
            process_backing: None,
            #[cfg(windows)]
            windows,
            size,
            reserved: reserved.to_vec(),
            state: Arc::new(Mutex::new(ArenaState::new(size))),
            ebr: Arc::new(rax_core::sync::EpochDomain::new()),
        })
    }

    /// Make distinct physical storage with the same frame/extent allocation
    /// geometry. The caller copies populated private pages and reattaches
    /// shared objects before publishing the resulting address space.
    pub(crate) fn snapshot_storage(&self) -> Result<Self, MmError> {
        #[cfg(unix)]
        let snapshot = Self::new_process_shared(self.size, &self.reserved)?;
        #[cfg(not(unix))]
        let snapshot = Self::new(self.size, &self.reserved)?;
        *snapshot.state.lock().map_err(|_| {
            MmError::InvalidArgument("snapshot arena allocation metadata poisoned")
        })? = self
            .state
            .lock()
            .map_err(|_| MmError::InvalidArgument("arena allocation metadata poisoned"))?
            .clone();
        Ok(snapshot)
    }

    /// Epoch reclamation domain guarding concurrent frame/extent recycling.
    #[inline]
    pub fn ebr_domain(&self) -> &Arc<rax_core::sync::EpochDomain> {
        &self.ebr
    }

    /// Whether any exclusive LL/SC monitor has been registered on this arena's
    /// physical memory domain.
    #[inline]
    pub(crate) fn has_registered_monitors(&self) -> bool {
        self.domain.has_registered_monitors()
    }

    /// Attempt to advance the EBR epoch and recycle matured frames/extents.
    #[inline]
    pub fn try_reclaim(&self) {
        let _ = self.ebr.try_advance();
    }

    /// The guest-physical memory holding every frame.
    pub fn memory(&self) -> &Arc<GuestMemoryMmap> {
        &self.mem
    }

    /// False only when a host mapping replacement could not be restored.
    #[inline]
    pub fn available(&self) -> bool {
        #[cfg(windows)]
        {
            self.windows.as_ref().is_none_or(|owner| owner.available())
        }
        #[cfg(unix)]
        {
            self.process_backing
                .as_ref()
                .is_none_or(process_backing::ProcessBacking::available)
        }
        #[cfg(not(any(windows, unix)))]
        {
            true
        }
    }

    #[cfg(all(windows, any(test, feature = "test-instrumentation")))]
    pub(super) fn windows_owner(&self) -> &Arc<super::windows_arena::WindowsArena> {
        self.windows
            .as_ref()
            .expect("native test requires placeholder APIs")
    }

    /// Arena capacity in bytes.
    pub fn size(&self) -> u64 {
        self.size
    }

    /// Frames currently allocated.
    pub fn frames_in_use(&self) -> u64 {
        self.state.lock().unwrap().in_use
    }

    fn is_reserved(&self, frame: u64) -> bool {
        self.reserved
            .iter()
            .any(|&(start, len)| frame < start.saturating_add(len) && frame + PAGE_SIZE > start)
    }

    /// Makes storage available before a frame or extent becomes visible.
    pub(super) fn prepare_storage(&self, _pa: u64) -> Result<(), MmError> {
        #[cfg(windows)]
        if let Some(owner) = &self.windows {
            owner
                .commit_private(_pa as usize)
                .map_err(|_| MmError::OutOfMemory)?;
        }
        Ok(())
    }

    /// Allocates a zero-filled frame and returns its guest-physical address.
    pub fn alloc_zeroed(&self) -> Result<u64, MmError> {
        if !self.available() {
            return Err(MmError::OutOfMemory);
        }
        for attempt in 0..2 {
            let mut st = self.state.lock().unwrap();
            if let Some(&frame) = st.free.last() {
                self.prepare_storage(frame)?;
                st.free.pop();
                st.in_use += 1;
                drop(st);
                self.write(frame, &[0u8; PAGE_SIZE as usize]);
                return Ok(frame);
            }
            loop {
                let frame = st.bump;
                if frame + PAGE_SIZE > st.top {
                    st.free = st.neighbours.release();
                    if !st.free.is_empty() {
                        drop(st);
                        return self.alloc_zeroed();
                    }
                    drop(st);
                    if attempt == 0 && self.ebr.try_advance() > 0 {
                        break;
                    }
                    return Err(MmError::OutOfMemory);
                }
                if self.is_reserved(frame) {
                    st.bump += PAGE_SIZE;
                    continue;
                }
                self.prepare_storage(frame)?;
                // Never-used frames of an anonymous mapping are already zero.
                st.bump += PAGE_SIZE;
                st.in_use += 1;
                return Ok(frame);
            }
        }
        Err(MmError::OutOfMemory)
    }

    /// Returns `frame` to the pool, see [`Self::free_all`].
    pub fn free(&self, frame: u64) {
        self.free_all(vec![frame]);
    }

    /// Returns `frames` to the pool. When parallel reader threads are active on
    /// this arena's [`EpochDomain`](rax_core::sync::EpochDomain), recycling is deferred until every pinned
    /// reader passes a quiescent point.
    pub fn free_all(&self, frames: Vec<u64>) {
        debug_assert!(
            frames
                .iter()
                .all(|frame| frame & (PAGE_SIZE - 1) == 0 && *frame < self.size)
        );
        if frames.is_empty() {
            return;
        }
        {
            let mut st = self.state.lock().unwrap();
            st.in_use -= frames.len() as u64;
            if !self.ebr.has_participants() {
                st.free.extend(frames);
                return;
            }
        }
        let state = self.state.clone();
        self.ebr.defer(move || {
            if let Ok(mut st) = state.lock() {
                st.free.extend(frames);
            }
        });
    }

    /// Allocates an extent for a shared mapping and returns its
    /// guest-physical address (a multiple of [`EXTENT`]).
    pub fn alloc_extent(&self) -> Result<u64, MmError> {
        if !self.available() {
            return Err(MmError::OutOfMemory);
        }
        for attempt in 0..2 {
            let mut st = self.state.lock().unwrap();
            if let Some(&pa) = st.free_extents.last() {
                self.prepare_storage(pa)?;
                st.free_extents.pop();
                return Ok(pa);
            }
            loop {
                let pa = st.top.saturating_sub(EXTENT) & !(EXTENT - 1);
                if st.top < EXTENT || pa < st.bump {
                    drop(st);
                    if attempt == 0 && self.ebr.try_advance() > 0 {
                        break;
                    }
                    return Err(MmError::OutOfMemory);
                }
                if self
                    .reserved
                    .iter()
                    .any(|&(start, len)| pa < start.saturating_add(len) && pa + EXTENT > start)
                {
                    st.top = pa;
                    continue;
                }
                self.prepare_storage(pa)?;
                st.top = pa;
                return Ok(pa);
            }
        }
        Err(MmError::OutOfMemory)
    }

    /// Returns extent `pa`, detached, to the pool (deferred via EBR when
    /// parallel reader threads are registered).
    pub fn free_extent(&self, pa: u64) {
        debug_assert_eq!(pa & (EXTENT - 1), 0);
        if !self.ebr.has_participants() {
            self.state.lock().unwrap().free_extents.push(pa);
            return;
        }
        let state = self.state.clone();
        self.ebr.defer(move || {
            if let Ok(mut st) = state.lock() {
                st.free_extents.push(pa);
            }
        });
    }

    /// Whether guest-physical `pa` lies in the extents (above every frame).
    pub fn is_extent(&self, pa: u64) -> bool {
        pa >= self.state.lock().unwrap().top
    }

    /// The host address of guest-physical `pa`.
    fn host_address(&self, pa: u64) -> *mut u8 {
        use vm_memory::GuestMemory;
        self.mem
            .get_host_address(GuestAddress(pa))
            .expect("arena address lies inside the arena")
    }

    /// Lays `len` bytes (at most [`EXTENT`], a multiple of the host page)
    /// of the host file `fd` from `offset` (a multiple of [`EXTENT`]) over
    /// extent `pa`, shared, writable when `writable`; the rest of the extent
    /// is left as it was.
    #[cfg(unix)]
    pub fn attach(
        &self,
        pa: u64,
        fd: std::os::fd::RawFd,
        offset: u64,
        len: u64,
        writable: bool,
    ) -> std::io::Result<()> {
        debug_assert_eq!(pa & (EXTENT - 1), 0);
        debug_assert_eq!(offset & (EXTENT - 1), 0);
        debug_assert!(len > 0 && len <= EXTENT);
        let prot = libc::PROT_READ | if writable { libc::PROT_WRITE } else { 0 };
        let offset = libc::off_t::try_from(offset)
            .map_err(|_| std::io::Error::from_raw_os_error(libc::EOVERFLOW))?;
        // SAFETY: the extent is EXTENT bytes of the arena's own mapping,
        // host-page aligned (the arena starts on a host page and EXTENT is
        // a multiple of every host page size), and `len` bytes of it lie
        // inside it; no frame, and no reference into the arena, covers it
        // (the extent allocator hands it out once, and every access copies
        // through vm-memory); MAP_FIXED replaces exactly those bytes; `fd`
        // is open for the call.
        let p = unsafe {
            libc::mmap(
                self.host_address(pa).cast(),
                len as usize,
                prot,
                libc::MAP_SHARED | libc::MAP_FIXED,
                fd,
                offset,
            )
        };
        if p == libc::MAP_FAILED {
            return Err(std::io::Error::last_os_error());
        }
        Ok(())
    }

    /// Attaches a file view while retaining the arena's virtual reservation.
    #[cfg(windows)]
    pub fn attach(
        &self,
        pa: u64,
        file: &std::fs::File,
        offset: u64,
        len: u64,
        writable: bool,
    ) -> std::io::Result<()> {
        self.windows
            .as_ref()
            .ok_or(std::io::ErrorKind::Unsupported)?
            .attach(
                usize::try_from(pa).map_err(|_| std::io::ErrorKind::InvalidInput)?,
                file,
                offset,
                usize::try_from(len).map_err(|_| std::io::ErrorKind::InvalidInput)?,
                writable,
            )
    }

    /// Restores private pages. Failed restoration quarantines the arena.
    #[cfg(windows)]
    pub fn detach(&self, pa: u64) {
        if let Some(owner) = &self.windows {
            // A restored old view is still reserved and replaceable. A failed
            // rollback makes available() false and prevents allocator reuse.
            let _ = owner.detach(pa as usize);
        }
    }

    /// Flushes the mapped shared portions of this extent.
    #[cfg(windows)]
    pub fn sync(&self, pa: u64) -> std::io::Result<()> {
        self.windows
            .as_ref()
            .ok_or(std::io::ErrorKind::Unsupported)?
            .sync(pa as usize)
    }

    /// Lays `len` bytes (at most [`EXTENT`], a multiple of the host page)
    /// of host memory `memory` from `offset` (a multiple of [`EXTENT`])
    /// over extent `pa`, as [`FrameArena::attach`] lays a file's.
    pub fn attach_memory(
        &self,
        pa: u64,
        memory: &dyn super::HostMemory,
        offset: u64,
        len: u64,
        writable: bool,
    ) -> std::io::Result<()> {
        debug_assert_eq!(pa & (EXTENT - 1), 0);
        debug_assert_eq!(offset & (EXTENT - 1), 0);
        debug_assert!(len > 0 && len <= EXTENT);
        // SAFETY: as for `attach`: the extent is EXTENT host-page-aligned
        // bytes of the arena's own mapping that no frame and no reference
        // into the arena covers, and `len` bytes of it lie inside it.
        unsafe { memory.map_at(self.host_address(pa), offset, len, writable) }
    }

    /// Retain a Windows view's memory owner through placeholder replacement,
    /// rollback, and any independently retained GuestMemoryMmap clone.
    #[cfg(windows)]
    pub(crate) fn attach_memory_keeping(
        &self,
        pa: u64,
        memory: &std::sync::Arc<dyn super::HostMemory>,
        offset: u64,
        len: u64,
        writable: bool,
    ) -> std::io::Result<()> {
        self.windows
            .as_ref()
            .ok_or(std::io::ErrorKind::Unsupported)?
            .attach_memory(
                usize::try_from(pa).map_err(|_| std::io::ErrorKind::InvalidInput)?,
                memory.clone(),
                offset,
                usize::try_from(len).map_err(|_| std::io::ErrorKind::InvalidInput)?,
                writable,
            )
    }

    /// Lays anonymous memory back over extent `pa`.
    #[cfg(unix)]
    pub fn detach(&self, pa: u64) {
        if let Some(backing) = &self.process_backing {
            backing.restore(self.host_address(pa), pa);
            return;
        }
        // SAFETY: as for `attach`: the extent is the arena's own memory and
        // no longer referenced by any page; fresh private anonymous memory
        // replaces the shared mapping. Failure leaves the shared mapping,
        // which the next attach replaces.
        unsafe {
            libc::mmap(
                self.host_address(pa).cast(),
                EXTENT as usize,
                libc::PROT_READ | libc::PROT_WRITE,
                libc::MAP_PRIVATE | libc::MAP_ANONYMOUS | libc::MAP_FIXED,
                -1,
                0,
            );
        }
    }

    /// Writes extent `pa`'s modified pages to its object (`msync`
    /// `MS_SYNC`).
    #[cfg(unix)]
    pub fn sync(&self, pa: u64) -> std::io::Result<()> {
        // SAFETY: msync of an attached extent of the arena's own mapping.
        let rc =
            unsafe { libc::msync(self.host_address(pa).cast(), EXTENT as usize, libc::MS_SYNC) };
        if rc != 0 {
            return Err(std::io::Error::last_os_error());
        }
        Ok(())
    }

    /// Reads `buf.len()` bytes at guest-physical `pa` using data-race-free
    /// atomic byte/word loads. The range must lie in one allocated frame.
    #[inline]
    pub fn read(&self, pa: u64, buf: &mut [u8]) {
        debug_assert!((pa & (PAGE_SIZE - 1)) + buf.len() as u64 <= PAGE_SIZE);
        let ptr = self.host_address(pa);
        // SAFETY: `pa..pa+buf.len()` lies within one allocated arena frame.
        unsafe {
            rax_memory::atomic_ram::read_bytes_relaxed_ptr(ptr, buf);
        }
    }

    /// Writes `data` at guest-physical `pa`. The range must lie in one
    /// allocated frame.
    #[inline]
    pub fn write(&self, pa: u64, data: &[u8]) {
        debug_assert!((pa & (PAGE_SIZE - 1)) + data.len() as u64 <= PAGE_SIZE);
        let ptr = self.host_address(pa);
        self.domain
            .with_coherent_host_write(ptr as usize, data.len(), || {
                // SAFETY: `pa..pa+data.len()` lies within one allocated arena frame.
                unsafe {
                    rax_memory::atomic_ram::write_bytes_relaxed_ptr(ptr, data);
                }
            });
    }

    /// Atomically load a 4-byte-aligned little-endian `u32` at guest-physical `pa`.
    #[inline]
    pub fn read_atomic_u32(&self, pa: u64) -> u32 {
        debug_assert_eq!(pa & 3, 0);
        let ptr = self.host_address(pa);
        // SAFETY: 4-byte aligned address inside an allocated arena frame.
        unsafe {
            rax_memory::atomic_ram::atomic_load_le_ptr(ptr, 4, std::sync::atomic::Ordering::Acquire)
                as u32
        }
    }

    /// Atomically store a 4-byte-aligned little-endian `u32` at guest-physical `pa`
    /// and invalidate any exclusive reservations on its granule.
    #[inline]
    pub fn write_atomic_u32(&self, pa: u64, val: u32) {
        debug_assert_eq!(pa & 3, 0);
        let ptr = self.host_address(pa);
        self.domain.with_coherent_host_write(ptr as usize, 4, || {
            // SAFETY: 4-byte aligned address inside an allocated arena frame.
            unsafe {
                rax_memory::atomic_ram::atomic_store_le_ptr(
                    ptr,
                    4,
                    u64::from(val),
                    std::sync::atomic::Ordering::Release,
                );
            }
        });
    }

    /// Atomically compare-and-exchange a 4-byte-aligned little-endian `u32` at
    /// guest-physical `pa`, invalidating exclusive reservations on success.
    #[inline]
    pub fn compare_exchange_u32(&self, pa: u64, expected: u32, desired: u32) -> Result<u32, u32> {
        debug_assert_eq!(pa & 3, 0);
        let ptr = self.host_address(pa);
        let (old, ok) = self.domain.with_coherent_host_write(ptr as usize, 4, || {
            // SAFETY: 4-byte aligned address inside an allocated arena frame.
            unsafe {
                rax_memory::atomic_ram::atomic_cas_le_ptr(
                    ptr,
                    4,
                    u64::from(expected),
                    u64::from(desired),
                    std::sync::atomic::Ordering::AcqRel,
                    std::sync::atomic::Ordering::Acquire,
                )
            }
        });
        if ok { Ok(old as u32) } else { Err(old as u32) }
    }
}
