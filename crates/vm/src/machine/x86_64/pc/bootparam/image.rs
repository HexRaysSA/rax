//! Kernel and initrd files, and their transfer into guest memory.

use std::fs::File;
use std::io::{self, Read, Seek, SeekFrom};
use std::ops::Range;
use std::path::Path;

use rax_core::error::{Error, Result};
#[cfg(any(test, not(unix)))]
use vm_memory::Bytes;
use vm_memory::bitmap::BitmapSlice;
use vm_memory::{
    GuestAddress, GuestMemory, GuestMemoryError, GuestMemoryMmap, ReadVolatile,
    VolatileMemoryError, VolatileSlice,
};

use super::require_ram;

/// A file that boot code reads in parts and copies into guest memory.
pub enum BootImage {
    /// A regular file, read in place.
    File { file: File, len: u64 },
    /// The contents of a file that has no length or offsets, such as a pipe.
    Bytes(Vec<u8>),
}

impl BootImage {
    pub fn open(path: &Path) -> io::Result<Self> {
        let mut file = File::open(path)?;
        let metadata = file.metadata()?;
        // Files in /proc and similar file systems report a length of zero and
        // still have contents.
        if metadata.is_file() && metadata.len() != 0 {
            return Ok(Self::File {
                file,
                len: metadata.len(),
            });
        }

        let mut bytes = Vec::new();
        file.read_to_end(&mut bytes)?;
        Ok(Self::Bytes(bytes))
    }

    pub fn len(&self) -> u64 {
        match self {
            Self::File { len, .. } => *len,
            Self::Bytes(bytes) => bytes.len() as u64,
        }
    }

    /// Fills `buffer` from `offset`, or fails when the image ends before that.
    pub fn read_at(&self, offset: u64, buffer: &mut [u8]) -> io::Result<()> {
        match self {
            Self::File { file, .. } => {
                let mut file = file;
                file.seek(SeekFrom::Start(offset))?;
                file.read_exact(buffer)
            }
            Self::Bytes(bytes) => {
                let mut rest = usize::try_from(offset)
                    .ok()
                    .and_then(|offset| bytes.get(offset..))
                    .unwrap_or_default();
                rest.read_exact(buffer)
            }
        }
    }

    /// Whether the image holds `magic` at `offset`. A shorter image does not.
    pub fn has_magic(&self, offset: u64, magic: [u8; 4]) -> io::Result<bool> {
        if self.len() < offset + magic.len() as u64 {
            return Ok(false);
        }
        let mut found = [0; 4];
        self.read_at(offset, &mut found)?;
        Ok(found == magic)
    }

    /// The whole image in host memory.
    ///
    /// The length of a sparse file can exceed any amount of memory, so a failed
    /// allocation is an `OutOfMemory` error and does not abort the process.
    pub fn into_bytes(self) -> io::Result<Vec<u8>> {
        match self {
            Self::File { mut file, len } => {
                file.seek(SeekFrom::Start(0))?;
                let len = usize::try_from(len).map_err(|_| io::ErrorKind::OutOfMemory)?;
                let mut bytes = Vec::new();
                bytes.try_reserve_exact(len)?;
                file.read_to_end(&mut bytes)?;
                Ok(bytes)
            }
            Self::Bytes(bytes) => Ok(bytes),
        }
    }

    /// Copies `source`, a range of image offsets, to `address`. `what` names
    /// the data in errors.
    ///
    /// A range that does not fit in RAM fails before the first write. A read
    /// error can leave a prefix behind.
    pub fn copy_to_guest(
        &self,
        source: Range<u64>,
        mem: &GuestMemoryMmap,
        address: GuestAddress,
        what: &str,
    ) -> Result<()> {
        let count = source.end.saturating_sub(source.start);
        let count = require_ram(mem, address, count, what)?;
        self.fill_guest_from(source.start, mem, address, count)
            .map_err(|error| {
                Error::KernelLoad(format!("failed to copy {what} to guest memory: {error}"))
            })
    }

    fn fill_guest_from(
        &self,
        offset: u64,
        mem: &GuestMemoryMmap,
        address: GuestAddress,
        count: usize,
    ) -> std::result::Result<(), GuestMemoryError> {
        match self {
            Self::File { file, .. } => {
                let mut position = file;
                position
                    .seek(SeekFrom::Start(offset))
                    .map_err(GuestMemoryError::IOError)?;
                #[cfg(unix)]
                let mut reader = DirectReader(file);
                #[cfg(not(unix))]
                let mut reader = BufferedReader::new(file);
                fill_guest(mem, address, count, &mut reader)
            }
            Self::Bytes(bytes) => {
                let mut rest = usize::try_from(offset)
                    .ok()
                    .and_then(|offset| bytes.get(offset..))
                    .unwrap_or_default();
                fill_guest(mem, address, count, &mut rest)
            }
        }
    }
}

/// Fills `count` bytes at `address`, which may span adjacent memory regions.
pub(super) fn fill_guest(
    mem: &GuestMemoryMmap,
    address: GuestAddress,
    count: usize,
    source: &mut impl ReadVolatile,
) -> std::result::Result<(), GuestMemoryError> {
    for slice in mem.get_slices(address, count) {
        source.read_exact_volatile(&mut slice?)?;
    }
    Ok(())
}

/// Reads a file into guest memory without an intermediate buffer, which halves
/// the time needed to load a large image.
///
/// `vm-memory` offers the same behind its `rawfd` feature. The workspace leaves
/// that feature off because it does not build on Windows.
#[cfg(unix)]
pub(super) struct DirectReader<'a>(pub(super) &'a File);

#[cfg(unix)]
impl DirectReader<'_> {
    /// Darwin rejects a single `read` of more than `INT_MAX` bytes.
    const MAX_READ: usize = 1 << 30;
}

#[cfg(unix)]
impl ReadVolatile for DirectReader<'_> {
    fn read_volatile<B: BitmapSlice>(
        &mut self,
        buf: &mut VolatileSlice<B>,
    ) -> std::result::Result<usize, VolatileMemoryError> {
        use std::os::fd::AsRawFd;

        let wanted = buf.len().min(Self::MAX_READ);
        let guard = buf.ptr_guard_mut();
        // SAFETY: a `VolatileSlice` covers `buf.len()` mapped, writable bytes,
        // `guard` keeps them accessible for the duration of the call, and
        // `wanted` does not exceed that length. Bytes have no alignment or
        // validity requirement. The kernel writes through the raw pointer, so
        // no Rust reference to guest memory exists. The borrowed `File` keeps
        // the descriptor open. `read` does not unwind.
        let count = unsafe {
            libc::read(
                self.0.as_raw_fd(),
                guard.as_ptr().cast::<libc::c_void>(),
                wanted,
            )
        };
        let count = usize::try_from(count)
            .map_err(|_| VolatileMemoryError::IOError(io::Error::last_os_error()))?;
        buf.bitmap().mark_dirty(0, count);
        Ok(count)
    }
}

/// Reads a file into guest memory through a buffer that fits in the CPU cache,
/// for hosts without a `read` that takes a raw pointer.
#[cfg(any(test, not(unix)))]
pub(super) struct BufferedReader<'a> {
    file: &'a File,
    buffer: Vec<u8>,
}

#[cfg(any(test, not(unix)))]
impl<'a> BufferedReader<'a> {
    pub(super) const BUFFER_BYTES: usize = 256 * 1024;

    pub(super) fn new(file: &'a File) -> Self {
        Self {
            file,
            buffer: vec![0; Self::BUFFER_BYTES],
        }
    }
}

#[cfg(any(test, not(unix)))]
impl ReadVolatile for BufferedReader<'_> {
    fn read_volatile<B: BitmapSlice>(
        &mut self,
        buf: &mut VolatileSlice<B>,
    ) -> std::result::Result<usize, VolatileMemoryError> {
        let wanted = buf.len().min(self.buffer.len());
        let count = self
            .file
            .read(&mut self.buffer[..wanted])
            .map_err(VolatileMemoryError::IOError)?;
        buf.write_slice(&self.buffer[..count], 0)?;
        Ok(count)
    }
}
