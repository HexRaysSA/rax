//! Executable-code allocation and platform mapping ownership.

mod dump;
#[cfg(any(target_os = "linux", all(target_arch = "aarch64", target_os = "macos")))]
mod slab;

// Invalidate the instruction cache after writing Apple Silicon JIT pages.
#[cfg(all(target_arch = "aarch64", target_os = "macos"))]
unsafe extern "C" {
    fn sys_icache_invalidate(start: *mut core::ffi::c_void, len: usize);
}

#[cfg(all(target_arch = "x86_64", target_os = "macos"))]
pub fn running_under_rosetta() -> bool {
    static TRANSLATED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *TRANSLATED.get_or_init(|| {
        let mut translated = 0i32;
        let mut size = core::mem::size_of_val(&translated);
        let result = unsafe {
            libc::sysctlbyname(
                c"sysctl.proc_translated".as_ptr(),
                (&mut translated as *mut i32).cast(),
                &mut size,
                core::ptr::null_mut(),
                0,
            )
        };
        result == 0 && translated == 1
    })
}

// Linux AArch64 uses the compiler runtime for instruction cache maintenance.
#[cfg(all(target_arch = "aarch64", target_os = "linux"))]
unsafe extern "C" {
    fn __clear_cache(start: *mut core::ffi::c_char, end: *mut core::ffi::c_char);
}

/// Owns an immutable block of native code in a slab slot or dedicated mapping.
/// Dropping the owner recycles the slot or releases the mapping. Rosetta keeps
/// the virtual address reserved to prevent stale translated-code aliasing.
pub struct ExecutableMemory {
    ptr: *mut u8,
    len: usize,
    #[cfg(any(target_os = "linux", all(target_arch = "aarch64", target_os = "macos")))]
    slab: Option<slab::SlabAllocation>,
}

#[cfg(windows)]
mod windows;

impl ExecutableMemory {
    /// Start of the executable mapping. The pointer expires with this owner.
    pub fn as_ptr(&self) -> *const u8 {
        self.ptr.cast_const()
    }

    /// Map `code` into a fresh W^X region and make it executable.
    ///
    /// The mechanism is host-specific: x86-64 (and any non-aarch64 unix) map RW,
    /// copy, then `mprotect` to RX. Apple-Silicon macOS uses a `MAP_JIT` region
    /// with `pthread_jit_write_protect_np` toggling plus an explicit I-cache
    /// invalidate. Linux/aarch64 maps RW→RX and flushes via `__clear_cache`.
    /// Windows allocates RW pages, protects them RX and flushes its instruction
    /// cache. Other non-Unix hosts reject native execution.
    pub fn new(code: &[u8]) -> Result<Self, ExecMemError> {
        if code.is_empty() {
            return Err(ExecMemError::Empty);
        }
        #[cfg(any(target_os = "linux", all(target_arch = "aarch64", target_os = "macos")))]
        if let Some(slot) = slab::ExecSlabPool::try_alloc(code) {
            dump::record(slot.rx_ptr, code);
            return Ok(ExecutableMemory {
                ptr: slot.rx_ptr,
                len: slot.slot_len,
                slab: Some(slot),
            });
        }
        let len = (code.len() + 0xFFF) & !0xFFF;
        let ptr = Self::map_code(code, len)?;
        dump::record(ptr, code);
        Ok(ExecutableMemory {
            ptr,
            len,
            #[cfg(any(target_os = "linux", all(target_arch = "aarch64", target_os = "macos")))]
            slab: None,
        })
    }

    /// Address range of the executable mapping, for async-signal-safe JIT
    /// crash diagnostics. The returned span includes page-alignment padding.
    pub fn mapping_bounds(&self) -> (*const u8, usize) {
        (self.ptr.cast_const(), self.len)
    }

    /// RW map → copy → `mprotect` RX. Used on x86-64 and any non-aarch64 Unix.
    #[cfg(all(not(target_arch = "aarch64"), unix))]
    fn map_code(code: &[u8], len: usize) -> Result<*mut u8, ExecMemError> {
        let ptr = unsafe {
            libc::mmap(
                core::ptr::null_mut(),
                len,
                libc::PROT_READ | libc::PROT_WRITE,
                libc::MAP_PRIVATE | libc::MAP_ANONYMOUS,
                -1,
                0,
            )
        };
        if ptr == libc::MAP_FAILED {
            return Err(ExecMemError::Mmap);
        }
        let ptr = ptr as *mut u8;
        unsafe { core::ptr::copy_nonoverlapping(code.as_ptr(), ptr, code.len()) };
        if unsafe {
            libc::mprotect(
                ptr as *mut libc::c_void,
                len,
                libc::PROT_READ | libc::PROT_EXEC,
            )
        } != 0
        {
            unsafe { libc::munmap(ptr as *mut libc::c_void, len) };
            return Err(ExecMemError::Mprotect);
        }
        Ok(ptr)
    }

    #[cfg(windows)]
    fn map_code(code: &[u8], len: usize) -> Result<*mut u8, ExecMemError> {
        windows::map(code, len)
    }

    /// Hosts without an executable mapping cannot run lowered native code.
    /// Reject before allocating so interpretation stays the semantic path.
    /// `wasm32-wasip2` is in this set: its `mmap` is not a W^X JIT heap.
    #[cfg(not(any(unix, windows)))]
    fn map_code(_code: &[u8], _len: usize) -> Result<*mut u8, ExecMemError> {
        Err(ExecMemError::Unsupported)
    }

    /// Apple-Silicon macOS: a `MAP_JIT` RWX region. Writing it requires the
    /// calling thread to be in *write* mode (`pthread_jit_write_protect_np(0)`);
    /// after the copy we flip back to *execute* mode and invalidate the I-cache
    /// for the written range. The thread is left in execute mode, so even if a
    /// different thread later runs the block (`ExecutableMemory` is `Send`/`Sync`) it sees
    /// executable pages. The toggle is thread-local; a thread that never wrote
    /// JIT memory is already in execute mode by default.
    #[cfg(all(target_arch = "aarch64", target_os = "macos"))]
    fn map_code(code: &[u8], len: usize) -> Result<*mut u8, ExecMemError> {
        let ptr = unsafe {
            libc::mmap(
                core::ptr::null_mut(),
                len,
                libc::PROT_READ | libc::PROT_WRITE | libc::PROT_EXEC,
                libc::MAP_PRIVATE | libc::MAP_ANON | libc::MAP_JIT,
                -1,
                0,
            )
        };
        if ptr == libc::MAP_FAILED {
            return Err(ExecMemError::Mmap);
        }
        let ptr = ptr as *mut u8;
        unsafe {
            libc::pthread_jit_write_protect_np(0);
            core::ptr::copy_nonoverlapping(code.as_ptr(), ptr, code.len());
            libc::pthread_jit_write_protect_np(1);
            sys_icache_invalidate(ptr as *mut core::ffi::c_void, len);
        }
        Ok(ptr)
    }

    /// Linux/aarch64: RW map → copy → `mprotect` RX → `__clear_cache`.
    #[cfg(all(target_arch = "aarch64", target_os = "linux"))]
    fn map_code(code: &[u8], len: usize) -> Result<*mut u8, ExecMemError> {
        let ptr = unsafe {
            libc::mmap(
                core::ptr::null_mut(),
                len,
                libc::PROT_READ | libc::PROT_WRITE,
                libc::MAP_PRIVATE | libc::MAP_ANONYMOUS,
                -1,
                0,
            )
        };
        if ptr == libc::MAP_FAILED {
            return Err(ExecMemError::Mmap);
        }
        let ptr = ptr as *mut u8;
        unsafe { core::ptr::copy_nonoverlapping(code.as_ptr(), ptr, code.len()) };
        if unsafe {
            libc::mprotect(
                ptr as *mut libc::c_void,
                len,
                libc::PROT_READ | libc::PROT_EXEC,
            )
        } != 0
        {
            unsafe { libc::munmap(ptr as *mut libc::c_void, len) };
            return Err(ExecMemError::Mprotect);
        }
        unsafe {
            __clear_cache(
                ptr as *mut core::ffi::c_char,
                ptr.add(len) as *mut core::ffi::c_char,
            )
        };
        Ok(ptr)
    }
}

impl Drop for ExecutableMemory {
    fn drop(&mut self) {
        #[cfg(any(target_os = "linux", all(target_arch = "aarch64", target_os = "macos")))]
        if let Some(ref slot) = self.slab {
            slab::ExecSlabPool::free(slot);
            return;
        }
        #[cfg(unix)]
        {
            #[cfg(all(target_arch = "x86_64", target_os = "macos"))]
            if running_under_rosetta() {
                // Rosetta can retain a translated block after munmap and reuse it
                // if another thread immediately receives the same executable
                // virtual address. Keep the address reserved for this process while
                // releasing its physical pages, which prevents stale-code aliasing.
                // `MADV_DONTNEED` would leave them to the process on macOS.
                //
                // SAFETY: the range is the mapping of `self`, which nobody uses
                // any more. The new mapping replaces it at the same address.
                let reserved = unsafe {
                    libc::mmap(
                        self.ptr as *mut libc::c_void,
                        self.len,
                        libc::PROT_NONE,
                        libc::MAP_PRIVATE | libc::MAP_ANON | libc::MAP_FIXED,
                        -1,
                        0,
                    )
                };
                debug_assert_eq!(reserved, self.ptr as *mut libc::c_void);
                return;
            }
            unsafe { libc::munmap(self.ptr as *mut libc::c_void, self.len) };
        }
        #[cfg(windows)]
        unsafe {
            windows::release(self.ptr)
        };
        #[cfg(not(any(unix, windows)))]
        {
            // `map_code` rejects before any allocation, so there is no mapping
            // to release. Touch the fields so an unused-field lint stays quiet.
            let _ = (self.ptr, self.len);
        }
    }
}

// SAFETY: an ExecutableMemory owns a private W^X mapping of immutable native code. After
// construction the bytes never change, and execution only reads them; the
// owning vcpu is the sole accessor. Sending the mapping to another thread (when
// a vcpu migrates) or sharing &ExecutableMemory for read-only execution is therefore
// sound. The raw pointer alone makes ExecutableMemory !Send/!Sync by default.
unsafe impl Send for ExecutableMemory {}
unsafe impl Sync for ExecutableMemory {}

/// Errors mapping/executing a lowered block.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ExecMemError {
    /// Empty code buffer.
    Empty,
    /// `mmap` failed.
    Mmap,
    /// `mprotect` to RX failed.
    Mprotect,
    /// A Windows executable-memory operation failed with its native error.
    Windows { operation: &'static str, code: u32 },
    /// This host cannot create executable memory. Native execution is unused.
    Unsupported,
}

impl core::fmt::Display for ExecMemError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            ExecMemError::Empty => write!(f, "empty code buffer"),
            ExecMemError::Mmap => write!(f, "mmap failed"),
            ExecMemError::Mprotect => write!(f, "mprotect to RX failed"),
            ExecMemError::Windows { operation, code } => {
                write!(f, "{operation} failed with Windows error {code}")
            }
            ExecMemError::Unsupported => {
                write!(f, "executable memory is not available on this host")
            }
        }
    }
}

impl std::error::Error for ExecMemError {}

#[cfg(test)]
mod tests {
    use super::*;

    // `ExecutableMemory` owns a mapping and has no `PartialEq`/`Debug`; match the error.
    #[test]
    fn empty_code_is_rejected_before_mapping() {
        assert!(matches!(
            ExecutableMemory::new(&[]),
            Err(ExecMemError::Empty)
        ));
    }

    #[cfg(not(any(unix, windows)))]
    #[test]
    fn executable_mapping_is_unsupported() {
        assert!(matches!(
            ExecutableMemory::new(&[0xC3]),
            Err(ExecMemError::Unsupported)
        ));
    }
}

#[cfg(all(
    test,
    any(unix, windows),
    any(target_arch = "x86_64", target_arch = "aarch64")
))]
mod concurrency_tests {
    use super::ExecutableMemory;
    #[cfg(target_os = "linux")]
    use super::slab::ExecSlabPool;

    #[test]
    fn slab_pool_allocates_executes_and_recycles_concurrently() {
        #[cfg(target_arch = "x86_64")]
        let code: &[u8] = &[0xC3]; // ret
        #[cfg(target_arch = "aarch64")]
        let code: &[u8] = &0xd65f_03c0u32.to_le_bytes(); // ret

        std::thread::scope(|s| {
            for _ in 0..4 {
                s.spawn(|| {
                    for _ in 0..200 {
                        let mem = ExecutableMemory::new(code).expect("slab alloc");
                        assert!(mem.len >= code.len());
                        // SAFETY: the live mapping contains only the host's return
                        // instruction, with no arguments, frame or return value.
                        unsafe {
                            let entry: unsafe extern "C" fn() = core::mem::transmute(mem.as_ptr());
                            entry();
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

    /// The pages of `range` that occupy memory, as the kernel counts them.
    #[cfg(all(target_arch = "x86_64", target_os = "macos"))]
    fn resident_pages((start, length): (*const u8, usize)) -> usize {
        let mut states = vec![0u8; length.div_ceil(0x1000)];
        // SAFETY: `mincore` writes one byte for each page of at least 4 KiB and
        // does not access the pages.
        let status = unsafe {
            libc::mincore(
                start.cast::<libc::c_void>(),
                length,
                states.as_mut_ptr().cast(),
            )
        };
        assert_eq!(status, 0, "{}", std::io::Error::last_os_error());
        let is_resident = |state: &&u8| **state & libc::MINCORE_INCORE as u8 != 0;
        states.iter().filter(is_resident).count()
    }

    #[cfg(all(target_arch = "x86_64", target_os = "macos"))]
    #[test]
    fn dropped_code_occupies_no_memory_at_its_reserved_address() {
        if !super::running_under_rosetta() {
            eprintln!("skipped: the address is only reserved under Rosetta");
            return;
        }
        let code = ExecutableMemory::new(&[0xC3; 0x10_0000]).unwrap();
        let mapping = code.mapping_bounds();
        assert_ne!(resident_pages(mapping), 0);
        drop(code);
        assert_eq!(resident_pages(mapping), 0);
    }
}
