//! Page-content sources for mapped ranges.

use std::fmt;
use std::sync::Arc;

/// Identity of a mapped object, shown in `/proc/self/maps`.
/// Windows file identities use a process-local token that remains stable
/// while any mapping source of that file lives; native 192-bit identities
/// are compared in full, rather than truncated into these two words.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SourceIdentity {
    /// Device number (`st_dev` on Unix), or a synthetic identity namespace.
    pub dev: u64,
    /// Inode number (`st_ino` on Unix), or the namespace's object token.
    pub ino: u64,
}

/// A file-like object whose bytes back a mapping.
///
/// Reads happen on first touch of each page, as with demand paging. A page
/// whose file offset lies at or beyond the end of the object rounded up to a
/// page is inaccessible (Linux raises `SIGBUS` for it); bytes past the end
/// inside the final partial page read as zero.
pub trait PageSource: Send + Sync + fmt::Debug {
    /// Current size of the object in bytes.
    fn len(&self) -> u64;

    /// Whether the object is empty.
    fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Reads up to `buf.len()` bytes at `offset`; returns the count read,
    /// short only at end of object.
    fn read_at(&self, offset: u64, buf: &mut [u8]) -> std::io::Result<usize>;

    /// Device/inode identity for diagnostics.
    fn identity(&self) -> SourceIdentity {
        SourceIdentity::default()
    }
}

/// An in-memory byte buffer used as a mapping source.
#[derive(Clone)]
pub struct BytesSource {
    bytes: Arc<[u8]>,
}

impl BytesSource {
    /// Wraps `bytes`.
    pub fn new(bytes: Arc<[u8]>) -> Self {
        BytesSource { bytes }
    }
}

impl fmt::Debug for BytesSource {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "BytesSource({} bytes)", self.bytes.len())
    }
}

impl PageSource for BytesSource {
    fn len(&self) -> u64 {
        self.bytes.len() as u64
    }

    fn read_at(&self, offset: u64, buf: &mut [u8]) -> std::io::Result<usize> {
        let len = self.bytes.len() as u64;
        if offset >= len {
            return Ok(0);
        }
        let n = ((len - offset) as usize).min(buf.len());
        buf[..n].copy_from_slice(&self.bytes[offset as usize..offset as usize + n]);
        Ok(n)
    }
}

/// A host file used as a mapping source.
#[derive(Debug)]
pub struct HostFileSource {
    file: super::MappedFile,
    identity: SourceIdentity,
    #[cfg(target_os = "macos")]
    darwin_installed: bool,
}

impl HostFileSource {
    /// Wraps an open host file.
    pub fn new(file: std::fs::File) -> std::io::Result<Self> {
        Self::keeping(file, None)
    }

    /// Retained file for narrowly scoped native metadata operations.
    pub fn file(&self) -> &std::fs::File {
        &self.file
    }

    /// Mark a Darwin runtime file for host metadata queries on macOS.
    pub fn for_darwin_installed(self) -> Self {
        #[cfg(target_os = "macos")]
        {
            Self {
                darwin_installed: true,
                ..self
            }
        }
        #[cfg(not(target_os = "macos"))]
        {
            self
        }
    }

    #[cfg(target_os = "macos")]
    /// Return the selected runtime file when the mapping carries that provenance.
    pub fn darwin_installed_file(&self) -> Option<&std::fs::File> {
        self.darwin_installed.then(|| self.file())
    }

    /// [`HostFileSource::new`], keeping `keep` while it lives.
    pub fn keeping(file: std::fs::File, keep: Option<super::Keep>) -> std::io::Result<Self> {
        let file = super::MappedFile::keeping(file, keep);
        let identity = file.identity()?;
        Ok(HostFileSource {
            file,
            identity,
            #[cfg(target_os = "macos")]
            darwin_installed: false,
        })
    }
}

impl PageSource for HostFileSource {
    fn len(&self) -> u64 {
        self.file.metadata().map(|m| m.len()).unwrap_or(0)
    }

    fn read_at(&self, offset: u64, buf: &mut [u8]) -> std::io::Result<usize> {
        self.file.read_at(offset, buf)
    }

    fn identity(&self) -> SourceIdentity {
        self.identity
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn short_reads_leave_the_unused_buffer_untouched() {
        let source = BytesSource::new(Arc::from(&b"abc"[..]));
        let mut buffer = [0xff; 4];

        assert_eq!(source.read_at(1, &mut buffer).unwrap(), 2);
        assert_eq!(buffer, [b'b', b'c', 0xff, 0xff]);

        for offset in [source.len(), u64::MAX] {
            assert_eq!(source.read_at(offset, &mut buffer).unwrap(), 0);
            assert_eq!(buffer, [b'b', b'c', 0xff, 0xff]);
        }
    }
}
