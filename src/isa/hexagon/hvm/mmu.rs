//! Hexagon Virtual Machine Specification 80-NB419-3 Rev A, chapter 9.
//! Page-table reads use logical addresses, never the active guest mapping.
//! This walker does not cache translations, so vmclrmap is synchronous.

use crate::config::Endianness;
use crate::error::MemoryAccessKind;
use serde::{Deserialize, Serialize};

const FIRST_RESERVED_VA: u32 = 0xff00_0000;
const SEGMENT_SHIFT: u32 = 22;
const SEGMENT_MASK: u32 = (1 << SEGMENT_SHIFT) - 1;
const USER: u32 = 1 << 5;
const READ: u32 = 1 << 9;
const WRITE: u32 = 1 << 10;
const EXECUTE: u32 = 1 << 11;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub(crate) enum AddressSpace {
    /// The board supplies an initial identity map for the kernel bootstrap.
    #[default]
    Bootstrap,
    Linear(u32),
    Table(u32),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Translation {
    pub(crate) logical: u32,
    pub(crate) page_shift: u32,
    pub(crate) cache: u8,
}

impl Translation {
    /// Bytes in this translation, including the requested byte.
    pub(crate) fn remaining(self) -> usize {
        let size = 1 << self.page_shift;
        (size - (self.logical & (size - 1))) as usize
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Fault {
    /// Table 7-1. Retain the virtual address even for fetch faults, for
    /// which the architectural GBADVA is unspecified.
    Access { address: u32, cause: u8 },
    /// Table 7-2, machine check 0x03. The descriptor itself was unusable.
    InvalidMap { descriptor: u32 },
}

#[derive(Clone, Copy)]
struct Request {
    address: u32,
    access: MemoryAccessKind,
    user: bool,
}

impl Request {
    fn denied(self, user: bool) -> Fault {
        use MemoryAccessKind::*;
        let cause = match (self.access, user) {
            (Fetch, false) => 0x11,
            (Read, false) => 0x22,
            (Write, false) => 0x23,
            (Fetch, true) => 0x14,
            (Read, true) => 0x24,
            (Write, true) => 0x25,
        };
        Fault::Access {
            address: self.address,
            cause,
        }
    }

    fn resolve(
        self,
        shift: u32,
        page: u32,
        permissions: u32,
        cache: u8,
    ) -> Result<Translation, Fault> {
        // With XWR all zero the mapping is invalid even for a guest access.
        if permissions & (READ | WRITE | EXECUTE) == 0 {
            return Err(self.denied(false));
        }
        if self.user && permissions & USER == 0 {
            return Err(self.denied(true));
        }
        let required = match self.access {
            MemoryAccessKind::Read => READ,
            MemoryAccessKind::Write => WRITE,
            MemoryAccessKind::Fetch => EXECUTE,
        };
        if permissions & required == 0 {
            return Err(self.denied(false));
        }
        // Table 9-4: ignore low LPN bits not needed for this page size.
        let mask = (1 << shift) - 1;
        Ok(Translation {
            logical: (page & !mask) | (self.address & mask),
            page_shift: shift,
            cache,
        })
    }
}

/// A descriptor is read as one unit. The backing implementation must
/// reject holes, device accesses and out-of-range spans without side effects.
struct Walker<F> {
    endian: Endianness,
    read: F,
}

impl<F: FnMut(u32, &mut [u8]) -> bool> Walker<F> {
    fn descriptor<const N: usize>(&mut self, address: u32) -> Result<[u8; N], Fault> {
        let mut bytes = [0; N];
        if address & 3 != 0
            || address.checked_add(N as u32 - 1).is_none()
            || !(self.read)(address, &mut bytes)
        {
            return Err(Fault::InvalidMap {
                descriptor: address,
            });
        }
        Ok(bytes)
    }

    fn word(&mut self, address: u32) -> Result<u32, Fault> {
        let bytes = self.descriptor(address)?;
        Ok(match self.endian {
            Endianness::Little => u32::from_le_bytes(bytes),
            Endianness::Big => u32::from_be_bytes(bytes),
        })
    }

    fn table(&mut self, root: u32, request: Request) -> Result<Translation, Fault> {
        // 1020 entries of 4 bytes, one per 4 MiB segment. A 16 MiB
        // mapping must be replicated by the guest in four adjacent slots.
        let offset = (request.address >> SEGMENT_SHIFT) * 4;
        let address = root
            .checked_add(offset)
            .ok_or(Fault::InvalidMap { descriptor: root })?;
        let directory = self.word(address)?;
        let size = directory & 7;
        if size == 7 {
            return Err(request.denied(false));
        }
        // S = 0..6 selects 4 KiB * 4^S = 2^(12 + 2*S) bytes.
        let shift = 12 + 2 * size;
        let pte = if shift >= SEGMENT_SHIFT {
            directory
        } else {
            // Each second-level table contains 2^(22-shift) entries of
            // 4 bytes and is aligned to its own size, not to the page size.
            let table_bytes = 4 << (SEGMENT_SHIFT - shift);
            let base = directory & !(table_bytes - 1);
            let index = (request.address & SEGMENT_MASK) >> shift;
            self.word(base | (index * 4))?
        };
        request.resolve(shift, pte, pte, ((pte >> 6) & 7) as u8)
    }

    fn linear(&mut self, root: u32, request: Request) -> Result<Translation, Fault> {
        let mut cursor = root;
        // Brent's cycle detection follows only the requested search path.
        // Lookahead would fault on a bad link *after* a successful match.
        let mut anchor = root;
        let mut power = 1u64;
        let mut distance = 0;
        loop {
            let bytes = self.descriptor(cursor)?;
            let entry = match self.endian {
                Endianness::Little => u64::from_le_bytes(bytes),
                Endianness::Big => u64::from_be_bytes(bytes),
            };
            if entry == 0 {
                return Err(request.denied(false));
            }
            let low = entry as u32;
            let high = (entry >> 32) as u32;
            if high >> 31 != 0 {
                // All other fields in a link are ignored (Table 9-1).
                cursor = low;
            } else {
                let size = (high >> 20) & 7;
                if size == 7 {
                    return Err(Fault::InvalidMap { descriptor: cursor });
                }
                let shift = 12 + 2 * size;
                if (high << 12) >> shift == request.address >> shift {
                    // List XWRU occupy bits 31..28, table XWR bits 11..9
                    // and U bit 5. Cache is the full list field 27..24.
                    let permissions =
                        ((low >> 20) & (EXECUTE | WRITE | READ)) | ((low >> 23) & USER);
                    return request.resolve(
                        shift,
                        low << 12,
                        permissions,
                        ((low >> 24) & 15) as u8,
                    );
                }
                cursor = cursor
                    .checked_add(8)
                    .ok_or(Fault::InvalidMap { descriptor: cursor })?;
            }
            distance += 1;
            if cursor == anchor {
                return Err(Fault::InvalidMap { descriptor: cursor });
            }
            if distance == power {
                anchor = cursor;
                distance = 0;
                power = power.saturating_mul(2);
            }
        }
    }
}

impl AddressSpace {
    /// VMNEWMAP (Appendix A.2.6). Unknown types and unusable root
    /// alignments leave the active address space intact. Mapping contents
    /// are checked on use, as permitted by §9.5.
    pub(crate) fn new_map(&mut self, root: u32, kind: u32) -> u32 {
        if root & 3 != 0 {
            return u32::MAX;
        }
        *self = match kind {
            0 => Self::Linear(root),
            1 => Self::Table(root),
            _ => return u32::MAX,
        };
        0
    }

    pub(crate) fn valid(self) -> bool {
        match self {
            Self::Bootstrap => true,
            Self::Linear(root) | Self::Table(root) => root & 3 == 0,
        }
    }

    /// A.2.1. VMCACHE does not access the target data or dirty a page.
    /// A write-protection exception names the first inaccessible byte.
    /// Walk each mapping once and stop before the 32-bit reserved window
    /// can wrap around. An empty interval needs no translation at all.
    pub(super) fn check_cache_range(
        self,
        mut address: u32,
        mut length: u32,
        endian: Endianness,
        mut read: impl FnMut(u32, &mut [u8]) -> bool,
    ) -> Result<(), Fault> {
        while length != 0 {
            let page =
                self.translate(address, MemoryAccessKind::Write, false, endian, &mut read)?;
            let mut chunk = length.min(page.remaining() as u32);
            if matches!(self, Self::Table(_)) {
                // A 16 MiB page occupies four independently read
                // directory slots. Revalidate each replica (§9.4.2).
                chunk = chunk.min((SEGMENT_MASK + 1) - (address & SEGMENT_MASK));
            }
            length -= chunk;
            address = address.wrapping_add(chunk);
        }
        Ok(())
    }

    pub(crate) fn translate(
        self,
        address: u32,
        access: MemoryAccessKind,
        user: bool,
        endian: Endianness,
        read: impl FnMut(u32, &mut [u8]) -> bool,
    ) -> Result<Translation, Fault> {
        let request = Request {
            address,
            access,
            user,
        };
        if address >= FIRST_RESERVED_VA {
            return Err(request.denied(false));
        }
        let mut walker = Walker { endian, read };
        match self {
            Self::Bootstrap => request.resolve(22, address, READ | WRITE | EXECUTE, 7),
            Self::Linear(root) => walker.linear(root, request),
            Self::Table(root) => walker.table(root, request),
        }
    }
}
