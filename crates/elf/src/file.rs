//! The self-described ELF reader used by machine loaders.

use std::fmt;

use crate::decode::{self, HeaderError, Reader, Truncated};
use crate::types::*;

/// Reasons a file has no usable header or program header table.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FileError {
    Truncated(Truncated),
    BadMagic,
    /// `EI_CLASS` is neither `ELFCLASS32` nor `ELFCLASS64`.
    BadClass(u8),
    /// `EI_DATA` is neither `ELFDATA2LSB` nor `ELFDATA2MSB`.
    BadData(u8),
    /// The program header table lies partly or wholly outside the file.
    ProgramHeadersOutOfFile {
        offset: u64,
        count: u16,
    },
}

impl fmt::Display for FileError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            FileError::Truncated(Truncated { needed, available }) => write!(
                f,
                "file header needs {needed} bytes, but the file has {available}"
            ),
            FileError::BadMagic => f.write_str("bad magic number"),
            FileError::BadClass(class) => write!(f, "invalid file class {class}"),
            FileError::BadData(data) => write!(f, "invalid data encoding {data}"),
            FileError::ProgramHeadersOutOfFile { offset, count } => write!(
                f,
                "{count} program headers at offset {offset:#x} extend past the end of the file"
            ),
        }
    }
}

impl std::error::Error for FileError {}

impl From<HeaderError> for FileError {
    fn from(error: HeaderError) -> Self {
        match error {
            HeaderError::Truncated(error) => FileError::Truncated(error),
            HeaderError::BadMagic => FileError::BadMagic,
        }
    }
}

/// An ELF file decoded in the class and byte order its identification names.
///
/// Parsing requires only a valid identification, file header and program
/// header table. Loaders decide which types, machines and segments to admit.
/// Damage elsewhere does not fail the parse: see
/// [`metadata_defects`](ElfFile::metadata_defects).
#[derive(Clone, Debug)]
pub struct ElfFile<'a> {
    pub(crate) reader: Reader<'a>,
    header: ElfHeader,
    program_headers: Vec<ProgramHeader>,
}

impl<'a> ElfFile<'a> {
    pub fn parse(bytes: &'a [u8]) -> Result<Self, FileError> {
        decode::check_magic(bytes)?;
        let Some(ident) = bytes.first_chunk::<EI_NIDENT>() else {
            return Err(FileError::Truncated(Truncated {
                needed: EI_NIDENT as u64,
                available: bytes.len() as u64,
            }));
        };
        let class = match ident[EI_CLASS] {
            1 => ElfClass::Elf32,
            2 => ElfClass::Elf64,
            class => return Err(FileError::BadClass(class)),
        };
        let data = match ident[EI_DATA] {
            1 => ElfData::Lsb,
            2 => ElfData::Msb,
            data => return Err(FileError::BadData(data)),
        };

        let header = decode::file_header(bytes, class, data)?;
        let program_headers = decode::program_headers(bytes, &header).map_err(|_| {
            FileError::ProgramHeadersOutOfFile {
                offset: header.e_phoff,
                count: header.e_phnum,
            }
        })?;
        Ok(Self {
            reader: Reader { bytes, data },
            header,
            program_headers,
        })
    }

    pub fn header(&self) -> &ElfHeader {
        &self.header
    }

    /// The raw `EI_VERSION` byte, which [`ElfHeader`] does not carry.
    pub fn ident_version(&self) -> u8 {
        self.reader.bytes[EI_VERSION]
    }

    pub fn is_64(&self) -> bool {
        self.header.class == ElfClass::Elf64
    }

    pub fn little_endian(&self) -> bool {
        self.header.data == ElfData::Lsb
    }

    pub fn entry(&self) -> u64 {
        self.header.e_entry
    }

    /// All program headers in file order.
    pub fn program_headers(&self) -> &[ProgramHeader] {
        &self.program_headers
    }

    /// `PT_LOAD` program headers in file order.
    pub fn load_segments(&self) -> impl Iterator<Item = &ProgramHeader> {
        self.program_headers.iter().filter(|p| p.p_type == PT_LOAD)
    }
}
