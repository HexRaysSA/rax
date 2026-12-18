//! File-backed, byte-addressable board media. Offsets and capacities are bytes.
use sha2::{Digest, Sha256};
use std::fs::{File, OpenOptions};
use std::io::{self, Read, Seek, SeekFrom, Write};
use std::path::Path;
mod qcow;
pub use qcow::Qcow2;

pub trait BlockBackend: Send {
    fn capacity(&self) -> u64;
    fn read_only(&self) -> bool;
    fn read_at(&mut self, offset: u64, data: &mut [u8]) -> io::Result<()>;
    fn write_at(&mut self, offset: u64, data: &[u8]) -> io::Result<()>;
    fn flush(&mut self) -> io::Result<()>;

    /// Hash the logical disk, independent of file layout or sparse allocation.
    fn identity(&mut self) -> io::Result<[u8; 32]> {
        let mut hash = Sha256::new();
        let mut buf = vec![0; 65536];
        let mut pos = 0;
        while pos < self.capacity() {
            let n = (self.capacity() - pos).min(buf.len() as u64) as usize;
            self.read_at(pos, &mut buf[..n])?;
            hash.update(&buf[..n]);
            pos += n as u64;
        }
        Ok(hash.finalize().into())
    }
    /// Preserve a private raw generation for a stopped VM. Never overwrite.
    fn snapshot(&mut self, path: &Path) -> io::Result<[u8; 32]> {
        self.flush()?;
        let mut out = File::create_new(path)?;
        let mut hash = Sha256::new();
        let mut buf = vec![0; 65536];
        let mut pos = 0;
        while pos < self.capacity() {
            let n = (self.capacity() - pos).min(buf.len() as u64) as usize;
            self.read_at(pos, &mut buf[..n])?;
            hash.update(&buf[..n]);
            out.write_all(&buf[..n])?;
            pos += n as u64;
        }
        out.sync_all()?;
        Ok(hash.finalize().into())
    }
}

fn extent(size: u64, offset: u64, len: usize) -> io::Result<()> {
    if offset.checked_add(len as u64).is_none_or(|end| end > size) {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "block access outside medium",
        ));
    }
    Ok(())
}

pub struct Raw {
    file: File,
    size: u64,
    read_only: bool,
}
impl Raw {
    pub fn open(path: &Path, read_only: bool) -> io::Result<Self> {
        let file = OpenOptions::new().read(true).write(!read_only).open(path)?;
        if read_only {
            file.try_lock_shared()?;
        } else {
            file.try_lock()?;
        }
        let size = file.metadata()?.len();
        Ok(Self {
            file,
            size,
            read_only,
        })
    }
}
impl BlockBackend for Raw {
    fn capacity(&self) -> u64 {
        self.size
    }
    fn read_only(&self) -> bool {
        self.read_only
    }
    fn read_at(&mut self, offset: u64, data: &mut [u8]) -> io::Result<()> {
        extent(self.size, offset, data.len())?;
        self.file.seek(SeekFrom::Start(offset))?;
        self.file.read_exact(data)
    }
    fn write_at(&mut self, offset: u64, data: &[u8]) -> io::Result<()> {
        if self.read_only {
            return Err(io::ErrorKind::PermissionDenied.into());
        }
        extent(self.size, offset, data.len())?;
        self.file.seek(SeekFrom::Start(offset))?;
        self.file.write_all(data)
    }
    fn flush(&mut self) -> io::Result<()> {
        if self.read_only {
            Ok(())
        } else {
            self.file.sync_all()
        }
    }
}
