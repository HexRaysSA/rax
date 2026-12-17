//! Thread-safe 2 MiB chunked W^X executable slab allocator for multi-threaded
//! JIT code emission.
//!
//! Replaces per-block `mmap`/`mprotect` with pooled 2 MiB slabs divided into
//! 64-byte-aligned power-of-two size classes (`256 B ..= 64 KiB`):
//! - **Linux**: dual-mapped anonymous `memfd_create` — one `PROT_READ|PROT_WRITE`
//!   mapping for code emission and one permanently `PROT_READ|PROT_EXEC` mapping
//!   for execution. Emitting new code performs **zero `mprotect` syscalls and
//!   zero cross-CPU TLB shootdowns**, while strictly preserving W^X!
//! - **Apple Silicon macOS**: 2 MiB `MAP_JIT` slabs; only the compiling thread
//!   briefly toggles thread-local `pthread_jit_write_protect_np(0/1)` around
//!   the copy and calls `sys_icache_invalidate`.
//! - **FIFO free-list recycling**: released slots enter the tail of their size
//!   class queue so recently executed RX addresses age before reuse.
//! - **Fallback**: blocks exceeding 64 KiB, Rosetta on x86-64 macOS, Windows,
//!   or sandboxes where `memfd_create` is blocked transparently fall back to
//!   dedicated allocations.

use std::collections::VecDeque;
use std::sync::OnceLock;
use std::sync::atomic::{Ordering, fence};

use crate::vm::sync::lock_order::{LockRank, RankedMutex};

/// Size of each chunked slab (2 MiB).
const SLAB_SIZE: usize = 2 * 1024 * 1024;
/// Maximum allocation size served from the slab pool (64 KiB).
const MAX_SLAB_SLOT_SIZE: usize = 64 * 1024;
/// Minimum slot size (256 B, 64-byte cache-line aligned).
const MIN_SLAB_SLOT_SIZE: usize = 256;
/// Number of power-of-two size classes (`256, 512, 1K, 2K, 4K, 8K, 16K, 32K, 64K`).
const NUM_CLASSES: usize = 9;

#[inline]
fn class_index_for(len: usize) -> Option<(usize, usize)> {
    if len == 0 || len > MAX_SLAB_SLOT_SIZE {
        return None;
    }
    let rounded = len.max(MIN_SLAB_SLOT_SIZE).next_power_of_two();
    let idx = (rounded.trailing_zeros() - MIN_SLAB_SLOT_SIZE.trailing_zeros()) as usize;
    debug_assert!(idx < NUM_CLASSES);
    Some((idx, rounded))
}

/// Handle to one live slot allocated out of the global [`ExecSlabPool`].
pub(super) struct SlabAllocation {
    pub(super) rx_ptr: *mut u8,
    pub(super) slot_len: usize,
    slab_idx: usize,
    offset: usize,
    class_idx: usize,
    owner_pid: u32,
}

// SAFETY: `rx_ptr` points into an immortal RX slab mapping; slot lifetime is
// governed by `ExecSlabPool` ownership.
unsafe impl Send for SlabAllocation {}
unsafe impl Sync for SlabAllocation {}

struct SlabBacking {
    rw_base: *mut u8,
    rx_base: *mut u8,
    len: usize,
    cursor: usize,
    owner_pid: u32,
}

// SAFETY: Access to `SlabBacking` is serialized by `ExecSlabPool`'s rank-8
// mutex during allocation/copy; `rx_base` is immutable RX memory during exec.
unsafe impl Send for SlabBacking {}

struct FreeSlot {
    slab_idx: usize,
    offset: usize,
}

struct PoolInner {
    slabs: Vec<SlabBacking>,
    free_lists: [VecDeque<FreeSlot>; NUM_CLASSES],
    /// PID that created the active slabs and free lists. If a host `fork(2)`
    /// runs, the child inherits `MAP_SHARED` Linux `memfd` mappings; writing
    /// into a parent-owned slab would corrupt the parent's live executable
    /// pages. Detecting a PID change freezes inherited slabs and clears free
    /// lists so the child allocates fresh private `memfd` slabs.
    owner_pid: u32,
    /// Disabled permanently if the host kernel rejects slab backing (e.g. strict seccomp).
    disabled: bool,
}

impl PoolInner {
    fn new() -> Self {
        Self {
            slabs: Vec::new(),
            free_lists: std::array::from_fn(|_| VecDeque::new()),
            owner_pid: std::process::id(),
            disabled: false,
        }
    }

    fn handle_fork_if_needed(&mut self, pid: u32) {
        if self.owner_pid != pid {
            for q in &mut self.free_lists {
                q.clear();
            }
            for s in &mut self.slabs {
                // Freeze parent-owned slabs so the child never writes to their
                // shared `rw_base`, while keeping `rx_base` valid for any
                // inherited ExecMem until it is dropped.
                s.cursor = s.len;
            }
            self.owner_pid = pid;
        }
    }
}

/// Process-wide chunked W^X slab pool (lock rank: [`LockRank::CodeCache`]).
pub(super) struct ExecSlabPool {
    inner: RankedMutex<PoolInner>,
}

impl ExecSlabPool {
    fn global() -> &'static Self {
        static POOL: OnceLock<ExecSlabPool> = OnceLock::new();
        POOL.get_or_init(|| Self {
            inner: RankedMutex::new(
                PoolInner::new(),
                LockRank::CodeCacheOrSlab,
                0,
                "exec_slab_pool",
            ),
        })
    }

    /// Try to allocate a slab slot and populate it with `code`.
    /// Returns `None` if the size exceeds 64 KiB or the platform prefers
    /// dedicated mappings (caller falls back to `ExecMem::map_code`).
    pub(super) fn try_alloc(code: &[u8]) -> Option<SlabAllocation> {
        let (class_idx, slot_len) = class_index_for(code.len())?;

        // Platforms using the chunked slab pool:
        // - Linux (dual-mapped memfd_create RW + RX)
        // - Apple Silicon macOS (MAP_JIT 2 MiB slabs)
        #[cfg(not(any(
            target_os = "linux",
            all(target_arch = "aarch64", target_os = "macos")
        )))]
        {
            let _ = (class_idx, slot_len);
            return None;
        }

        #[cfg(any(
            target_os = "linux",
            all(target_arch = "aarch64", target_os = "macos")
        ))]
        {
            let pid = std::process::id();
            let pool = Self::global();
            let mut inner = pool.inner.lock().unwrap_or_else(|e| e.into_inner());
            inner.handle_fork_if_needed(pid);
            if inner.disabled {
                return None;
            }

            // Prefer FIFO-aged recycled slots when available; otherwise bump-allocate.
            let (slab_idx, offset) = if let Some(slot) = inner.free_lists[class_idx].pop_front() {
                (slot.slab_idx, slot.offset)
            } else {
                // Try to bump-allocate from the most recent slab owned by this PID.
                let found = inner.slabs.iter_mut().enumerate().rev().find_map(|(i, s)| {
                    if s.owner_pid != pid {
                        return None;
                    }
                    let aligned = (s.cursor + slot_len - 1) & !(slot_len - 1);
                    if aligned.checked_add(slot_len)? <= s.len {
                        s.cursor = aligned + slot_len;
                        Some((i, aligned))
                    } else {
                        None
                    }
                });
                if let Some(pair) = found {
                    pair
                } else {
                    match Self::map_new_slab(SLAB_SIZE) {
                        Some(mut slab) => {
                            slab.cursor = slot_len;
                            let idx = inner.slabs.len();
                            inner.slabs.push(slab);
                            (idx, 0)
                        }
                        None => {
                            inner.disabled = true;
                            return None;
                        }
                    }
                }
            };

            let slab = &inner.slabs[slab_idx];
            let rw_ptr = unsafe { slab.rw_base.add(offset) };
            let rx_ptr = unsafe { slab.rx_base.add(offset) };

            Self::write_slot_bytes(rw_ptr, rx_ptr, slot_len, code);
            // Publish freshly written instruction bytes before any thread can
            // jump to `rx_ptr`.
            fence(Ordering::Release);

            Some(SlabAllocation {
                rx_ptr,
                slot_len,
                slab_idx,
                offset,
                class_idx,
                owner_pid: pid,
            })
        }
    }

    /// Return a slab slot to its FIFO free list on [`ExecMem::drop`].
    pub(super) fn free(slot: &SlabAllocation) {
        let pid = std::process::id();
        let pool = Self::global();
        let mut inner = pool.inner.lock().unwrap_or_else(|e| e.into_inner());
        inner.handle_fork_if_needed(pid);
        if slot.owner_pid != pid {
            return;
        }
        if slot.slab_idx < inner.slabs.len()
            && inner.slabs[slot.slab_idx].owner_pid == pid
            && slot.class_idx < NUM_CLASSES
        {
            inner.free_lists[slot.class_idx].push_back(FreeSlot {
                slab_idx: slot.slab_idx,
                offset: slot.offset,
            });
        }
    }

    /// Diagnostic counter: number of 2 MiB slabs currently mapped.
    #[cfg(test)]
    pub(super) fn slab_count() -> usize {
        Self::global()
            .inner
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .slabs
            .len()
    }

    #[cfg(target_os = "linux")]
    fn map_new_slab(len: usize) -> Option<SlabBacking> {
        unsafe {
            let fd = libc::syscall(
                libc::SYS_memfd_create,
                c"rax-jit-slab".as_ptr(),
                libc::MFD_CLOEXEC as libc::c_uint,
            ) as libc::c_int;
            if fd < 0 {
                return None;
            }
            if libc::ftruncate(fd, len as libc::off_t) != 0 {
                libc::close(fd);
                return None;
            }
            let rw = libc::mmap(
                core::ptr::null_mut(),
                len,
                libc::PROT_READ | libc::PROT_WRITE,
                libc::MAP_SHARED,
                fd,
                0,
            );
            if rw == libc::MAP_FAILED {
                libc::close(fd);
                return None;
            }
            let rx = libc::mmap(
                core::ptr::null_mut(),
                len,
                libc::PROT_READ | libc::PROT_EXEC,
                libc::MAP_SHARED,
                fd,
                0,
            );
            libc::close(fd);
            if rx == libc::MAP_FAILED {
                libc::munmap(rw, len);
                return None;
            }
            Some(SlabBacking {
                rw_base: rw as *mut u8,
                rx_base: rx as *mut u8,
                len,
                cursor: 0,
                owner_pid: std::process::id(),
            })
        }
    }

    #[cfg(all(target_arch = "aarch64", target_os = "macos"))]
    fn map_new_slab(len: usize) -> Option<SlabBacking> {
        unsafe {
            let ptr = libc::mmap(
                core::ptr::null_mut(),
                len,
                libc::PROT_READ | libc::PROT_WRITE | libc::PROT_EXEC,
                libc::MAP_PRIVATE | libc::MAP_ANON | libc::MAP_JIT,
                -1,
                0,
            );
            if ptr == libc::MAP_FAILED {
                return None;
            }
            let base = ptr as *mut u8;
            Some(SlabBacking {
                rw_base: base,
                rx_base: base,
                len,
                cursor: 0,
                owner_pid: std::process::id(),
            })
        }
    }

    #[cfg(target_os = "linux")]
    fn write_slot_bytes(rw_ptr: *mut u8, rx_ptr: *mut u8, slot_len: usize, code: &[u8]) {
        unsafe {
            core::ptr::copy_nonoverlapping(code.as_ptr(), rw_ptr, code.len());
            // Fill trailing padding in the slot with trap/nop bytes so stray
            // control flow can never fall into stale code from a prior occupant.
            if code.len() < slot_len {
                #[cfg(target_arch = "x86_64")]
                core::ptr::write_bytes(rw_ptr.add(code.len()), 0xCC, slot_len - code.len());
                #[cfg(not(target_arch = "x86_64"))]
                core::ptr::write_bytes(rw_ptr.add(code.len()), 0x00, slot_len - code.len());
            }
            #[cfg(target_arch = "aarch64")]
            {
                super::__clear_cache(
                    rx_ptr as *mut core::ffi::c_char,
                    rx_ptr.add(slot_len) as *mut core::ffi::c_char,
                );
            }
            #[cfg(not(target_arch = "aarch64"))]
            let _ = rx_ptr;
        }
    }

    #[cfg(all(target_arch = "aarch64", target_os = "macos"))]
    fn write_slot_bytes(rw_ptr: *mut u8, rx_ptr: *mut u8, slot_len: usize, code: &[u8]) {
        unsafe {
            libc::pthread_jit_write_protect_np(0);
            core::ptr::copy_nonoverlapping(code.as_ptr(), rw_ptr, code.len());
            if code.len() < slot_len {
                core::ptr::write_bytes(rw_ptr.add(code.len()), 0x00, slot_len - code.len());
            }
            libc::pthread_jit_write_protect_np(1);
            super::sys_icache_invalidate(rx_ptr as *mut core::ffi::c_void, slot_len);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::smir::lower::runtime::ExecMem;

    #[test]
    fn slab_pool_allocates_executes_and_recycles_concurrently() {
        #[cfg(target_arch = "x86_64")]
        let code: &[u8] = &[0xC3]; // ret
        #[cfg(target_arch = "aarch64")]
        let code: &[u8] = &0xd65f_03c0u32.to_le_bytes(); // ret
        #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
        return;

        std::thread::scope(|s| {
            for _ in 0..4 {
                s.spawn(|| {
                    for _ in 0..200 {
                        let mem = ExecMem::new(code).expect("slab alloc");
                        assert!(mem.len >= code.len());
                        #[cfg(target_arch = "x86_64")]
                        unsafe {
                            let f: extern "C" fn() = core::mem::transmute(mem.ptr);
                            f();
                        }
                        #[cfg(target_arch = "aarch64")]
                        unsafe {
                            let f: extern "C" fn() = core::mem::transmute(mem.ptr);
                            f();
                        }
                        drop(mem);
                    }
                });
            }
        });

        #[cfg(target_os = "linux")]
        assert!(
            ExecSlabPool::slab_count() <= 2,
            "800 allocations across 4 threads should fit inside 1-2 shared slabs, got {}",
            ExecSlabPool::slab_count()
        );
    }
}
