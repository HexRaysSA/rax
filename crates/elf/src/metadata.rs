//! Sections, symbols and strings.
//!
//! No loader needs these to place an image in memory, so they are read on
//! demand and damage is reported as a [`Defect`].

use std::fmt;

use crate::decode::{Reader, Truncated};
use crate::file::ElfFile;
use crate::types::*;

/// `SHN_UNDEF`.
pub const SHN_UNDEF: u16 = 0;
/// `SHN_XINDEX`: the index is in `sh_link` of section header 0.
pub const SHN_XINDEX: u16 = 0xffff;

/// `SHT_NULL`.
pub const SHT_NULL: u32 = 0;
/// `SHT_SYMTAB`.
pub const SHT_SYMTAB: u32 = 2;
/// `SHT_STRTAB`.
pub const SHT_STRTAB: u32 = 3;
/// `SHT_NOBITS`: the section occupies no file space.
pub const SHT_NOBITS: u32 = 8;

/// Decoded section header (`ElfN_Shdr`), widened to 64-bit fields.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SectionHeader {
    pub sh_name: u32,
    pub sh_type: u32,
    pub sh_flags: u64,
    pub sh_addr: u64,
    pub sh_offset: u64,
    pub sh_size: u64,
    pub sh_link: u32,
    pub sh_info: u32,
    pub sh_addralign: u64,
    pub sh_entsize: u64,
}

/// Decoded symbol (`ElfN_Sym`), widened to 64-bit fields.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Symbol {
    pub st_name: u32,
    pub st_info: u8,
    pub st_other: u8,
    pub st_shndx: u16,
    pub st_value: u64,
    pub st_size: u64,
}

/// Damage outside the file header and program header table.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Defect {
    /// `e_phentsize` is not the native structure size.
    ProgramHeaderSize(u16),
    /// `e_shentsize` is not the native structure size.
    SectionHeaderSize(u16),
    /// The section header table lies partly or wholly outside the file.
    SectionHeaders { offset: u64, count: u64 },
    /// A section's contents lie partly or wholly outside the file.
    SectionContents {
        index: usize,
        offset: u64,
        size: u64,
    },
    /// The section name table index names no section.
    SectionNames(u32),
    /// The `PT_DYNAMIC` segment lies partly or wholly outside the file.
    Dynamic { offset: u64, size: u64 },
    /// `sh_entsize` of the symbol table is not the native structure size.
    SymbolSize(u64),
    /// `sh_link` of the symbol table names no `SHT_STRTAB` section.
    SymbolNames(u32),
}

impl fmt::Display for Defect {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Defect::ProgramHeaderSize(size) => write!(f, "invalid program header size {size}"),
            Defect::SectionHeaderSize(size) => write!(f, "invalid section header size {size}"),
            Defect::SectionHeaders { offset, count } => write!(
                f,
                "{count} section headers at offset {offset:#x} extend past the end of the file"
            ),
            Defect::SectionContents {
                index,
                offset,
                size,
            } => write!(
                f,
                "section {index} ({size:#x} bytes at offset {offset:#x}) extends past the end of the file"
            ),
            Defect::SectionNames(index) => {
                write!(f, "section name table index {index} is out of range")
            }
            Defect::Dynamic { offset, size } => write!(
                f,
                "dynamic segment ({size:#x} bytes at offset {offset:#x}) extends past the end of the file"
            ),
            Defect::SymbolSize(size) => write!(f, "invalid symbol table entry size {size}"),
            Defect::SymbolNames(index) => {
                write!(f, "symbol table link {index} does not name a string table")
            }
        }
    }
}

impl std::error::Error for Defect {}

/// The bytes of a string table from `offset`, unless the offset is outside it.
/// Any offset within a string is valid, so names can share tails.
fn string_tail(table: &[u8], offset: u32) -> Option<&[u8]> {
    let tail = table.get(offset as usize..)?;
    (!tail.is_empty()).then_some(tail)
}

/// Reads the NUL-terminated string at `offset`. A final string may omit its
/// terminator.
fn string_at(table: &[u8], offset: u32) -> Option<&[u8]> {
    let tail = string_tail(table, offset)?;
    let length = tail.iter().position(|&b| b == 0).unwrap_or(tail.len());
    Some(&tail[..length])
}

/// The section header table and its names.
#[derive(Clone, Debug)]
pub struct Sections<'a> {
    pub headers: Vec<SectionHeader>,
    names: &'a [u8],
}

impl<'a> Sections<'a> {
    pub fn name(&self, section: &SectionHeader) -> Option<&'a [u8]> {
        string_at(self.names, section.sh_name)
    }
}

/// A symbol table and its names. Symbols are decoded as they are visited.
#[derive(Clone, Copy, Debug)]
pub struct Symbols<'a> {
    table: Reader<'a>,
    class: ElfClass,
    names: &'a [u8],
}

impl<'a> Symbols<'a> {
    /// Symbols in file order, starting with the null symbol.
    pub fn iter(&self) -> impl Iterator<Item = Symbol> + use<'a> {
        let Self { table, class, .. } = *self;
        let stride = symbol_size(class);
        // The count comes from the table's length, so no read can fail.
        let count = table.bytes.len() as u64 / stride;
        (0..count).map_while(move |index| symbol(&table, class, index * stride).ok())
    }

    pub fn name(&self, symbol: &Symbol) -> Option<&'a [u8]> {
        string_at(self.names, symbol.st_name)
    }

    /// Symbols whose whole name is `name`, in file order.
    ///
    /// The cost per symbol is at most the length of `name`. Measuring each
    /// symbol's own name would let a file repeat one long string many times.
    pub fn named<'n>(&self, name: &'n [u8]) -> impl Iterator<Item = Symbol> + use<'a, 'n> {
        let names = self.names;
        self.iter().filter(move |symbol| {
            string_tail(names, symbol.st_name)
                .and_then(|tail| tail.strip_prefix(name))
                .is_some_and(|rest| matches!(rest.first(), None | Some(0)))
        })
    }
}

impl<'a> ElfFile<'a> {
    /// Section headers with their names. Empty when the file has no table.
    pub fn sections(&self) -> Result<Sections<'a>, Defect> {
        let headers = self.section_headers()?;
        let names = match self.section_names_index(&headers) {
            0 => &[][..],
            index => {
                let section = headers
                    .get(index as usize)
                    .ok_or(Defect::SectionNames(index))?;
                self.contents(index as usize, section)?
            }
        };
        Ok(Sections { headers, names })
    }

    /// The last `SHT_SYMTAB` section, or `None` when there is none.
    pub fn symbols(&self) -> Result<Option<Symbols<'a>>, Defect> {
        self.symbol_table(&self.section_headers()?)
    }

    fn symbol_table(&self, headers: &[SectionHeader]) -> Result<Option<Symbols<'a>>, Defect> {
        let Some((index, table)) = headers
            .iter()
            .enumerate()
            .rfind(|(_, section)| section.sh_type == SHT_SYMTAB)
        else {
            return Ok(None);
        };

        let class = self.header().class;
        if table.sh_entsize != symbol_size(class) {
            return Err(Defect::SymbolSize(table.sh_entsize));
        }
        let names = headers
            .get(table.sh_link as usize)
            .filter(|section| section.sh_type == SHT_STRTAB)
            .ok_or(Defect::SymbolNames(table.sh_link))?;
        Ok(Some(Symbols {
            table: Reader {
                bytes: self.contents(index, table)?,
                data: self.reader.data,
            },
            class,
            names: self.contents(table.sh_link as usize, names)?,
        }))
    }

    /// Bounds-checks everything that [`parse`](Self::parse) does not. The
    /// contents of strings, relocations and dynamic entries are not examined.
    pub fn metadata_defects(&self) -> Vec<Defect> {
        let mut defects = Vec::new();
        let header = self.header();
        if header.e_phnum != 0 && usize::from(header.e_phentsize) != header.class.phdr_size() {
            defects.push(Defect::ProgramHeaderSize(header.e_phentsize));
        }
        if header.e_shoff != 0 && usize::from(header.e_shentsize) != header.class.shdr_size() {
            defects.push(Defect::SectionHeaderSize(header.e_shentsize));
        }

        let dynamic = self
            .program_headers()
            .iter()
            .find(|p| p.p_type == PT_DYNAMIC);
        if let Some(ph) = dynamic
            && ph.p_filesz != 0
            && self.reader.slice(ph.p_offset, ph.p_filesz).is_err()
        {
            defects.push(Defect::Dynamic {
                offset: ph.p_offset,
                size: ph.p_filesz,
            });
        }

        let headers = match self.section_headers() {
            Ok(headers) => headers,
            Err(defect) => {
                defects.push(defect);
                return defects;
            }
        };
        let names = self.section_names_index(&headers);
        if names != 0 && names as usize >= headers.len() {
            defects.push(Defect::SectionNames(names));
        }
        for (index, section) in headers.iter().enumerate() {
            if let Err(defect) = self.contents(index, section) {
                defects.push(defect);
            }
        }
        // Out-of-file symbols and strings are already in the list.
        if let Err(defect @ (Defect::SymbolSize(_) | Defect::SymbolNames(_))) =
            self.symbol_table(&headers)
        {
            defects.push(defect);
        }
        defects
    }

    fn section_headers(&self) -> Result<Vec<SectionHeader>, Defect> {
        let header = self.header();
        if header.e_shoff == 0 {
            return Ok(Vec::new());
        }
        let class = header.class;
        let stride = class.shdr_size() as u64;
        let mut count = u64::from(header.e_shnum);
        let defect = |count| {
            move |_: Truncated| Defect::SectionHeaders {
                offset: header.e_shoff,
                count,
            }
        };

        if count == 0 {
            // gABI extended numbering keeps the real count in section 0.
            let first = Reader {
                bytes: self
                    .reader
                    .slice(header.e_shoff, stride)
                    .map_err(defect(count))?,
                data: header.data,
            };
            count = section_header(&first, class, 0)
                .map_err(defect(count))?
                .sh_size;
        }
        let table = Reader {
            bytes: self
                .reader
                .slice(header.e_shoff, count.saturating_mul(stride))
                .map_err(defect(count))?,
            data: header.data,
        };
        (0..count)
            .map(|i| section_header(&table, class, i * stride).map_err(defect(count)))
            .collect()
    }

    fn section_names_index(&self, headers: &[SectionHeader]) -> u32 {
        match (self.header().e_shstrndx, headers.first()) {
            (SHN_XINDEX, Some(first)) => first.sh_link,
            (_, None) => 0,
            (index, _) => u32::from(index),
        }
    }

    fn contents(&self, index: usize, section: &SectionHeader) -> Result<&'a [u8], Defect> {
        // An SHT_NULL header describes no section. The size in header 0 may be
        // the extended section count. An empty section occupies no file bytes,
        // wherever its offset points.
        if section.sh_size == 0 || matches!(section.sh_type, SHT_NULL | SHT_NOBITS) {
            return Ok(&[]);
        }
        self.reader
            .slice(section.sh_offset, section.sh_size)
            .map_err(|_| Defect::SectionContents {
                index,
                offset: section.sh_offset,
                size: section.sh_size,
            })
    }
}

fn section_header(r: &Reader<'_>, class: ElfClass, base: u64) -> Result<SectionHeader, Truncated> {
    // Both classes order the fields alike; `ElfN_Addr`-sized ones differ.
    let word = class.addr_size() as u64;
    let link = base + 8 + 4 * word;
    Ok(SectionHeader {
        sh_name: r.u32(base)?,
        sh_type: r.u32(base + 4)?,
        sh_flags: r.word(class, base + 8)?,
        sh_addr: r.word(class, base + 8 + word)?,
        sh_offset: r.word(class, base + 8 + 2 * word)?,
        sh_size: r.word(class, base + 8 + 3 * word)?,
        sh_link: r.u32(link)?,
        sh_info: r.u32(link + 4)?,
        sh_addralign: r.word(class, link + 8)?,
        sh_entsize: r.word(class, link + 8 + word)?,
    })
}

/// Size of `ElfN_Sym` in bytes.
const fn symbol_size(class: ElfClass) -> u64 {
    match class {
        ElfClass::Elf32 => 16,
        ElfClass::Elf64 => 24,
    }
}

fn symbol(r: &Reader<'_>, class: ElfClass, base: u64) -> Result<Symbol, Truncated> {
    Ok(match class {
        // Elf32_Sym: name, value, size, info, other, shndx.
        ElfClass::Elf32 => Symbol {
            st_name: r.u32(base)?,
            st_value: u64::from(r.u32(base + 4)?),
            st_size: u64::from(r.u32(base + 8)?),
            st_info: r.slice(base + 12, 1)?[0],
            st_other: r.slice(base + 13, 1)?[0],
            st_shndx: r.u16(base + 14)?,
        },
        // Elf64_Sym: name, info, other, shndx, value, size.
        ElfClass::Elf64 => Symbol {
            st_name: r.u32(base)?,
            st_info: r.slice(base + 4, 1)?[0],
            st_other: r.slice(base + 5, 1)?[0],
            st_shndx: r.u16(base + 6)?,
            st_value: r.u64(base + 8)?,
            st_size: r.u64(base + 16)?,
        },
    })
}
