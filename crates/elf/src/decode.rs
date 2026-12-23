//! Class- and byte-order-aware structure decoding.

use crate::types::*;

/// A read that extends past the end of the file.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Truncated {
    /// File length the read requires, or `u64::MAX` if its end overflows.
    pub needed: u64,
    pub available: u64,
}

/// Reasons a file header cannot be decoded.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HeaderError {
    Truncated(Truncated),
    /// `EI_MAG0..EI_MAG3` is not `\x7fELF`.
    BadMagic,
}

impl From<Truncated> for HeaderError {
    fn from(error: Truncated) -> Self {
        HeaderError::Truncated(error)
    }
}

/// Endian-aware field reader over a bounds-checked slice.
#[derive(Clone, Copy, Debug)]
pub struct Reader<'a> {
    pub bytes: &'a [u8],
    pub data: ElfData,
}

impl<'a> Reader<'a> {
    pub fn slice(&self, off: u64, len: u64) -> Result<&'a [u8], Truncated> {
        let available = self.bytes.len() as u64;
        match off.checked_add(len) {
            Some(end) if end <= available => Ok(&self.bytes[off as usize..end as usize]),
            Some(end) => Err(Truncated {
                needed: end,
                available,
            }),
            None => Err(Truncated {
                needed: u64::MAX,
                available,
            }),
        }
    }

    pub fn u16(&self, off: u64) -> Result<u16, Truncated> {
        let b: [u8; 2] = self.slice(off, 2)?.try_into().expect("length checked");
        Ok(match self.data {
            ElfData::Lsb => u16::from_le_bytes(b),
            ElfData::Msb => u16::from_be_bytes(b),
        })
    }

    pub fn u32(&self, off: u64) -> Result<u32, Truncated> {
        let b: [u8; 4] = self.slice(off, 4)?.try_into().expect("length checked");
        Ok(match self.data {
            ElfData::Lsb => u32::from_le_bytes(b),
            ElfData::Msb => u32::from_be_bytes(b),
        })
    }

    pub fn u64(&self, off: u64) -> Result<u64, Truncated> {
        let b: [u8; 8] = self.slice(off, 8)?.try_into().expect("length checked");
        Ok(match self.data {
            ElfData::Lsb => u64::from_le_bytes(b),
            ElfData::Msb => u64::from_be_bytes(b),
        })
    }

    /// Reads an `ElfN_Addr`/`ElfN_Off`-class field.
    pub fn word(&self, class: ElfClass, off: u64) -> Result<u64, Truncated> {
        match class {
            ElfClass::Elf32 => self.u32(off).map(u64::from),
            ElfClass::Elf64 => self.u64(off),
        }
    }
}

/// Checks `EI_MAG0..EI_MAG3`.
pub fn check_magic(bytes: &[u8]) -> Result<(), HeaderError> {
    if bytes.len() < 4 {
        return Err(HeaderError::Truncated(Truncated {
            needed: 4,
            available: bytes.len() as u64,
        }));
    }
    if bytes[..4] != ELF_MAGIC {
        return Err(HeaderError::BadMagic);
    }
    Ok(())
}

/// Decodes the file header in the given class and byte order, whatever
/// `EI_CLASS` and `EI_DATA` say.
pub fn file_header(bytes: &[u8], class: ElfClass, data: ElfData) -> Result<ElfHeader, HeaderError> {
    check_magic(bytes)?;
    let r = Reader { bytes, data };
    r.slice(0, class.header_size() as u64)?;
    // Offsets of the class-dependent tail of ElfN_Ehdr (gABI figure 4-3).
    let (entry, phoff, shoff, flags) = match class {
        ElfClass::Elf32 => (24, 28, 32, 36),
        ElfClass::Elf64 => (24, 32, 40, 48),
    };
    let tail = flags + 4;
    Ok(ElfHeader {
        class,
        data,
        osabi: bytes[EI_OSABI],
        abi_version: bytes[EI_ABIVERSION],
        e_type: r.u16(16)?,
        e_machine: r.u16(18)?,
        e_version: r.u32(20)?,
        e_entry: r.word(class, entry)?,
        e_phoff: r.word(class, phoff)?,
        e_shoff: r.word(class, shoff)?,
        e_flags: r.u32(flags)?,
        e_ehsize: r.u16(tail)?,
        e_phentsize: r.u16(tail + 2)?,
        e_phnum: r.u16(tail + 4)?,
        e_shentsize: r.u16(tail + 6)?,
        e_shnum: r.u16(tail + 8)?,
        e_shstrndx: r.u16(tail + 10)?,
    })
}

/// Decodes the `e_phnum` program headers at `e_phoff`, spaced by the native
/// structure size. `e_phentsize` is left for the caller to judge.
pub fn program_headers(bytes: &[u8], header: &ElfHeader) -> Result<Vec<ProgramHeader>, Truncated> {
    let count = u64::from(header.e_phnum);
    if count == 0 {
        return Ok(Vec::new());
    }
    let stride = header.class.phdr_size() as u64;
    let file = Reader {
        bytes,
        data: header.data,
    };
    let table = Reader {
        bytes: file.slice(header.e_phoff, count * stride)?,
        data: header.data,
    };
    (0..count)
        .map(|index| program_header(&table, header.class, index * stride))
        .collect()
}

fn program_header(r: &Reader<'_>, class: ElfClass, base: u64) -> Result<ProgramHeader, Truncated> {
    Ok(match class {
        // Elf32_Phdr: type, offset, vaddr, paddr, filesz, memsz, flags, align.
        ElfClass::Elf32 => ProgramHeader {
            p_type: r.u32(base)?,
            p_offset: u64::from(r.u32(base + 4)?),
            p_vaddr: u64::from(r.u32(base + 8)?),
            p_paddr: u64::from(r.u32(base + 12)?),
            p_filesz: u64::from(r.u32(base + 16)?),
            p_memsz: u64::from(r.u32(base + 20)?),
            p_flags: r.u32(base + 24)?,
            p_align: u64::from(r.u32(base + 28)?),
        },
        // Elf64_Phdr: type, flags, offset, vaddr, paddr, filesz, memsz, align.
        ElfClass::Elf64 => ProgramHeader {
            p_type: r.u32(base)?,
            p_flags: r.u32(base + 4)?,
            p_offset: r.u64(base + 8)?,
            p_vaddr: r.u64(base + 16)?,
            p_paddr: r.u64(base + 24)?,
            p_filesz: r.u64(base + 32)?,
            p_memsz: r.u64(base + 40)?,
            p_align: r.u64(base + 48)?,
        },
    })
}
