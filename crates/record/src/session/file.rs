//! The file of a recording, to which several processes can append.

use super::control::Control;
use crate::file::{Closing, Directory};
use crate::wire::{FormatError, Result};
use std::fs::{File, OpenOptions};
use std::ops::Deref;
use std::path::Path;
use std::sync::atomic::Ordering;
use std::sync::{Mutex, MutexGuard, PoisonError};

/// The [`Control`] of a recording. After a fork, both processes use the same
/// one.
pub(super) struct Shared(&'static Control);

impl Shared {
    #[cfg(unix)]
    pub fn new() -> Result<Self> {
        // SAFETY: an anonymous mapping at an address that the kernel chooses
        // replaces nothing.
        let page = unsafe {
            libc::mmap(
                std::ptr::null_mut(),
                size_of::<Control>(),
                libc::PROT_READ | libc::PROT_WRITE,
                libc::MAP_SHARED | libc::MAP_ANON,
                -1,
                0,
            )
        };
        if page == libc::MAP_FAILED {
            return Err(std::io::Error::last_os_error().into());
        }
        // SAFETY: the mapping is large enough, aligned to a page and never
        // unmapped. Its bytes are zero, which is a valid `Control`, and all
        // fields are atomic, so any number of processes can use it.
        Ok(Self(unsafe { &*page.cast::<Control>() }))
    }

    /// Without `fork`, no other process can take part.
    #[cfg(not(unix))]
    pub fn new() -> Result<Self> {
        Ok(Self(Box::leak(Box::default())))
    }
}

impl Deref for Shared {
    type Target = Control;

    fn deref(&self) -> &Control {
        self.0
    }
}

/// Creates the file of a recording. An existing file is replaced and not
/// truncated, because a reader may have mapped it and would then lose the
/// bytes that it is looking at.
pub(super) fn create(path: &Path) -> std::io::Result<File> {
    if let Ok(target) = path.canonicalize()
        && target.is_file()
    {
        // Without the permission to remove it, the file is truncated below.
        let _ = std::fs::remove_file(target);
    }
    OpenOptions::new()
        .read(true)
        .write(true)
        .create(true)
        .truncate(true)
        .open(path)
}

/// Appends pages. Bytes count only from the moment when [`Control::end`]
/// includes them, so a process that dies while it writes leaves nothing
/// behind that others could trip over.
pub(super) struct Output {
    file: Mutex<File>,
    /// Bytes that the finished file may have.
    limit: Option<u64>,
}

/// What a lane has reserved for its last pages in a file with a limit.
#[derive(Default)]
pub(super) struct Reserve(Closing);

impl Output {
    pub fn new(file: File, limit: Option<u64>) -> Self {
        Self {
            file: Mutex::new(file),
            limit,
        }
    }

    /// Whether [`Self::offer`] can refuse pages.
    pub fn has_limit(&self) -> bool {
        self.limit.is_some()
    }

    /// Appends pages without regard to the limit. The last pages of a lane use
    /// what it has reserved.
    pub fn append(&self, control: &Control, pages: &[Vec<u8>], reserve: Reserve) -> Result<()> {
        let file = self.lock();
        let _other_processes = ProcessLock::new(&file)?;
        let reserved = control.reserved.load(Ordering::Acquire);
        let listed = control.pages.load(Ordering::Acquire);
        control
            .reserved
            .store(reserved - reserve.0.bytes, Ordering::Release);
        control.pages.store(
            listed - reserve.0.pages + pages.len() as u64,
            Ordering::Release,
        );
        write(&file, control, pages)
    }

    /// Appends pages unless the file could not be finished within its limit
    /// then. `closing` is what the lane needs for its last pages after these.
    pub fn offer(
        &self,
        control: &Control,
        pages: &[Vec<u8>],
        reserve: &mut Reserve,
        closing: Closing,
    ) -> Result<bool> {
        let file = self.lock();
        let _other_processes = ProcessLock::new(&file)?;
        let length: u64 = pages.iter().map(|page| page.len() as u64).sum();
        let end = control.end.load(Ordering::Acquire) + length;
        let reserved = control.reserved.load(Ordering::Acquire) - reserve.0.bytes + closing.bytes;
        let listed = control.pages.load(Ordering::Acquire) - reserve.0.pages
            + pages.len() as u64
            + closing.pages;
        let needed = (end + reserved).saturating_add(Directory::bound(listed));
        if self.limit.is_some_and(|limit| needed > limit) {
            return Ok(false);
        }
        write(&file, control, pages)?;
        control.reserved.store(reserved, Ordering::Release);
        control.pages.store(listed, Ordering::Release);
        *reserve = Reserve(closing);
        Ok(true)
    }

    /// Bytes of the file at the moment.
    pub fn size(&self) -> Result<u64> {
        Ok(self.lock().metadata()?.len())
    }

    /// Adds the directory once all processes have finished their lanes.
    pub fn finish(&self, control: &Control) -> Result<()> {
        let file = self.lock();
        let _other_processes = ProcessLock::new(&file)?;
        let end = control.end.load(Ordering::Acquire);
        let directory = Directory::scan(end, |offset, buffer| read_at(&file, buffer, offset))?;
        if directory.end != end {
            return Err(FormatError::Invalid("page of this recorder"));
        }
        let bytes = directory.encode()?;
        write_at(&file, &bytes, end)?;
        // A process that died may have left more bytes than that.
        file.set_len(end + bytes.len() as u64)?;
        Ok(())
    }

    fn lock(&self) -> MutexGuard<'_, File> {
        self.file.lock().unwrap_or_else(PoisonError::into_inner)
    }
}

/// Writes pages at the end of the file, which nobody else may use.
fn write(file: &File, control: &Control, pages: &[Vec<u8>]) -> Result<()> {
    let bytes = pages.concat();
    let end = control.end.load(Ordering::Acquire);
    write_at(file, &bytes, end)?;
    control
        .end
        .store(end + bytes.len() as u64, Ordering::Release);
    Ok(())
}

#[cfg(unix)]
fn write_at(file: &File, bytes: &[u8], offset: u64) -> std::io::Result<()> {
    std::os::unix::fs::FileExt::write_all_at(file, bytes, offset)
}

#[cfg(unix)]
fn read_at(file: &File, bytes: &mut [u8], offset: u64) -> Result<()> {
    Ok(std::os::unix::fs::FileExt::read_exact_at(
        file, bytes, offset,
    )?)
}

#[cfg(not(unix))]
fn write_at(mut file: &File, bytes: &[u8], offset: u64) -> std::io::Result<()> {
    use std::io::{Seek, SeekFrom, Write};
    file.seek(SeekFrom::Start(offset))?;
    file.write_all(bytes)
}

#[cfg(not(unix))]
fn read_at(mut file: &File, bytes: &mut [u8], offset: u64) -> Result<()> {
    use std::io::{Read, Seek, SeekFrom};
    file.seek(SeekFrom::Start(offset))?;
    Ok(file.read_exact(bytes)?)
}

/// Keeps other processes from appending. The kernel releases the lock when a
/// process ends in any way.
#[cfg(unix)]
struct ProcessLock<'a>(&'a File);

#[cfg(unix)]
impl<'a> ProcessLock<'a> {
    fn new(file: &'a File) -> std::io::Result<Self> {
        set_lock(file, libc::F_WRLCK as libc::c_short)?;
        Ok(Self(file))
    }
}

#[cfg(unix)]
impl Drop for ProcessLock<'_> {
    fn drop(&mut self) {
        // Unlocking a range that this process has locked does not fail.
        let _ = set_lock(self.0, libc::F_UNLCK as libc::c_short);
    }
}

#[cfg(unix)]
fn set_lock(file: &File, kind: libc::c_short) -> std::io::Result<()> {
    use std::os::fd::AsRawFd;
    // SAFETY: `flock` is plain data for which zero is valid. Zero for the
    // start and the length selects the whole file.
    let mut lock: libc::flock = unsafe { std::mem::zeroed() };
    lock.l_type = kind;
    lock.l_whence = libc::SEEK_SET as libc::c_short;
    loop {
        // SAFETY: the descriptor is open and `lock` is initialized.
        let result = unsafe { libc::fcntl(file.as_raw_fd(), libc::F_SETLKW, &lock) };
        if result != -1 {
            return Ok(());
        }
        let error = std::io::Error::last_os_error();
        if error.kind() != std::io::ErrorKind::Interrupted {
            return Err(error);
        }
    }
}

#[cfg(not(unix))]
struct ProcessLock;

#[cfg(not(unix))]
impl ProcessLock {
    fn new(_: &File) -> std::io::Result<Self> {
        Ok(Self)
    }
}
