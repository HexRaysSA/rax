//! Physical backing exported by a process owner to its workers.

use std::fs::File;
use std::io;

use super::{AddressSpace, EXTENT};

/// A worker can map file extents, but cannot import host-only memory.
pub enum PhysicalBacking {
    Private,
    HostMemory,
    File {
        file: File,
        base: u64,
        len: u64,
        offset: u64,
        writable: bool,
        identity: [u64; 2],
    },
}

impl AddressSpace {
    /// Duplicate the arena descriptor without transferring allocator ownership.
    pub fn process_arena(&self) -> io::Result<(File, u64)> {
        let arena = &self.inner.arena;
        let file = arena.process_file().ok_or_else(unavailable)?;

        Ok((file.try_clone()?, arena.size()))
    }

    /// Keep the attachment locked until the worker descriptor has been duplicated.
    pub fn physical_backing(&self, address: u64) -> io::Result<PhysicalBacking> {
        let base = address & !(EXTENT - 1);
        let extents = self.inner.extents.lock().map_err(|_| unavailable())?;

        let Some(extent) = extents.at.get(&base) else {
            return Ok(PhysicalBacking::Private);
        };
        let Some(file) = extent.object.host_file() else {
            return Ok(PhysicalBacking::HostMemory);
        };
        let (device, inode, offset) = extent.key;

        Ok(PhysicalBacking::File {
            file: file.try_clone()?,
            base,
            len: extent.len,
            offset,
            writable: extent.writable,
            identity: [device, inode],
        })
    }
}

fn unavailable() -> io::Error {
    io::Error::other("owner physical storage unavailable")
}
