use crate::decode::Truncated;
use crate::metadata::*;
use crate::*;

const LAYOUTS: [(ElfClass, ElfData); 4] = [
    (ElfClass::Elf32, ElfData::Lsb),
    (ElfClass::Elf32, ElfData::Msb),
    (ElfClass::Elf64, ElfData::Lsb),
    (ElfClass::Elf64, ElfData::Msb),
];

const PHDR: usize = 0x40;
const STRINGS: usize = 0x100;
const SYMBOLS: usize = 0x140;
const SECTIONS: usize = 0x200;
const NAMES: &[u8] = b"\0.text\0.symtab\0xtohost\0";
const TOHOST: u32 = 16;

/// Writes gABI structures in either class and byte order.
struct Image {
    bytes: Vec<u8>,
    class: ElfClass,
    data: ElfData,
}

impl Image {
    fn put(&mut self, at: usize, size: usize, value: u64) {
        let field = &mut self.bytes[at..at + size];
        match self.data {
            ElfData::Lsb => field.copy_from_slice(&value.to_le_bytes()[..size]),
            ElfData::Msb => field.copy_from_slice(&value.to_be_bytes()[8 - size..]),
        }
    }

    /// Writes consecutive fields; size 0 stands for the class's word size.
    fn fields(&mut self, mut at: usize, fields: &[(usize, u64)]) {
        for &(size, value) in fields {
            let size = if size == 0 {
                self.class.addr_size()
            } else {
                size
            };
            self.put(at, size, value);
            at += size;
        }
    }

    fn section(
        &mut self,
        index: usize,
        kind: u32,
        offset: usize,
        size: u64,
        link: u64,
        entry: u64,
    ) {
        let at = SECTIONS + index * self.class.shdr_size();
        self.fields(
            at,
            &[
                (4, 1),
                (4, u64::from(kind)),
                (0, 0x6),
                (0, 0x8000),
                (0, offset as u64),
                (0, size),
                (4, link),
                (4, 0x77),
                (0, 4),
                (0, entry),
            ],
        );
    }

    fn header(&mut self, name: &str, value: u64) {
        let wide = self.class == ElfClass::Elf64;
        let (at, size) = match (name, wide) {
            ("e_phnum", false) => (44, 2),
            ("e_phnum", true) => (56, 2),
            ("e_phentsize", false) => (42, 2),
            ("e_phentsize", true) => (54, 2),
            ("e_shoff", false) => (32, 4),
            ("e_shoff", true) => (40, 8),
            ("e_shentsize", false) => (46, 2),
            ("e_shentsize", true) => (58, 2),
            ("e_shnum", false) => (48, 2),
            ("e_shnum", true) => (60, 2),
            ("e_shstrndx", false) => (50, 2),
            ("e_shstrndx", true) => (62, 2),
            _ => unreachable!("{name}"),
        };
        self.put(at, size, value);
    }

    fn parse(&self) -> ElfFile<'_> {
        ElfFile::parse(&self.bytes).unwrap()
    }
}

/// Sections: null, strings, one symbol table with `tohost` = 0x9000.
fn image(class: ElfClass, data: ElfData) -> Image {
    let mut image = Image {
        bytes: vec![0; 0x400],
        class,
        data,
    };
    let (phdr, shdr) = (class.phdr_size() as u64, class.shdr_size() as u64);
    let wide = class == ElfClass::Elf64;
    image.bytes[..4].copy_from_slice(&ELF_MAGIC);
    image.bytes[EI_CLASS] = if wide { 2 } else { 1 };
    image.bytes[EI_DATA] = if data == ElfData::Lsb { 1 } else { 2 };
    image.bytes[EI_VERSION] = 1;
    image.fields(
        16,
        &[
            (2, u64::from(ET_EXEC)),
            (2, u64::from(EM_ARM)),
            (4, 1),
            (0, 0x8010),
            (0, PHDR as u64),
            (0, SECTIONS as u64),
            (4, 0x0500_0000),
            (2, class.header_size() as u64),
            (2, phdr),
            (2, 1),
            (2, shdr),
            (2, 3),
            (2, 1),
        ],
    );
    if wide {
        image.fields(
            PHDR,
            &[
                (4, 1),
                (4, 5),
                (8, 0x100),
                (8, 0x8000),
                (8, 0x9000),
                (8, 16),
                (8, 32),
                (8, 4),
            ],
        );
    } else {
        image.fields(
            PHDR,
            &[
                (4, 1),
                (4, 0x100),
                (4, 0x8000),
                (4, 0x9000),
                (4, 16),
                (4, 32),
                (4, 5),
                (4, 4),
            ],
        );
    }
    image.bytes[STRINGS..STRINGS + NAMES.len()].copy_from_slice(NAMES);
    let entry = symbol_size(class);
    image.section(1, 3, STRINGS, NAMES.len() as u64, 0, 0);
    image.section(2, SHT_SYMTAB, SYMBOLS, 2 * entry as u64, 1, entry as u64);
    put_symbol(&mut image, SYMBOLS + entry, TOHOST, 0x9000);
    image
}

fn symbol_size(class: ElfClass) -> usize {
    if class == ElfClass::Elf64 { 24 } else { 16 }
}

fn put_symbol(image: &mut Image, at: usize, name: u32, value: u64) {
    let name = u64::from(name);
    match image.class {
        ElfClass::Elf32 => image.fields(
            at,
            &[(4, name), (4, value), (4, 8), (1, 0x11), (1, 2), (2, 1)],
        ),
        ElfClass::Elf64 => image.fields(
            at,
            &[(4, name), (1, 0x11), (1, 2), (2, 1), (8, value), (8, 8)],
        ),
    }
}

fn tohost(file: &ElfFile<'_>) -> Vec<u64> {
    let symbols = file.symbols().unwrap().unwrap();
    symbols.named(b"tohost").map(|s| s.st_value).collect()
}

#[test]
fn decodes_every_class_and_byte_order() {
    for (class, data) in LAYOUTS {
        let image = image(class, data);
        let file = image.parse();
        assert_eq!(file.is_64(), class == ElfClass::Elf64);
        assert_eq!(file.little_endian(), data == ElfData::Lsb);
        assert_eq!(file.entry(), 0x8010);
        assert_eq!(file.ident_version(), 1);
        let header = file.header();
        assert_eq!((header.e_machine, header.e_flags), (EM_ARM, 0x0500_0000));
        assert_eq!(usize::from(header.e_ehsize), class.header_size());
        assert_eq!(
            file.load_segments().collect::<Vec<_>>(),
            [&ProgramHeader {
                p_type: PT_LOAD,
                p_flags: PF_R | PF_X,
                p_offset: 0x100,
                p_vaddr: 0x8000,
                p_paddr: 0x9000,
                p_filesz: 16,
                p_memsz: 32,
                p_align: 4,
            }]
        );

        let sections = file.sections().unwrap();
        assert_eq!(sections.headers.len(), 3);
        assert_eq!(
            sections.headers[1],
            SectionHeader {
                sh_name: 1,
                sh_type: 3,
                sh_flags: 6,
                sh_addr: 0x8000,
                sh_offset: STRINGS as u64,
                sh_size: NAMES.len() as u64,
                sh_link: 0,
                sh_info: 0x77,
                sh_addralign: 4,
                sh_entsize: 0,
            }
        );
        assert_eq!(sections.name(&sections.headers[1]), Some(&b".text"[..]));

        // The name is a suffix of "xtohost".
        assert_eq!(tohost(&file), [0x9000]);
        let symbols: Vec<_> = file.symbols().unwrap().unwrap().iter().collect();
        assert_eq!(
            symbols,
            [
                Symbol::default(),
                Symbol {
                    st_name: TOHOST,
                    st_info: 0x11,
                    st_other: 2,
                    st_shndx: 1,
                    st_value: 0x9000,
                    st_size: 8,
                }
            ]
        );
        assert_eq!(file.metadata_defects(), []);
    }
}

#[test]
fn every_truncation_is_an_error_or_a_defect() {
    for (class, data) in LAYOUTS {
        let image = image(class, data);
        let phdrs_end = PHDR + class.phdr_size();
        let sections_end = SECTIONS + 3 * class.shdr_size();
        for length in 0..sections_end {
            let parsed = ElfFile::parse(&image.bytes[..length]);
            if length < phdrs_end {
                assert!(parsed.is_err(), "{class:?} {length}");
                continue;
            }
            let file = parsed.unwrap();
            assert!(file.sections().is_err() && file.symbols().is_err());
            assert_eq!(
                file.metadata_defects(),
                [Defect::SectionHeaders {
                    offset: SECTIONS as u64,
                    count: 3
                }]
            );
        }
        let whole = ElfFile::parse(&image.bytes[..sections_end]).unwrap();
        assert_eq!(whole.metadata_defects(), []);
    }
}

#[test]
fn rejects_invalid_identification() {
    let good = image(ElfClass::Elf64, ElfData::Lsb).bytes;
    let with = |at: usize, value: u8| {
        let mut bytes = good.clone();
        bytes[at] = value;
        ElfFile::parse(&bytes).unwrap_err()
    };
    assert_eq!(with(0, 0), FileError::BadMagic);
    assert_eq!(with(EI_CLASS, 0), FileError::BadClass(0));
    assert_eq!(with(EI_CLASS, 3), FileError::BadClass(3));
    assert_eq!(with(EI_DATA, 0), FileError::BadData(0));
    assert_eq!(
        ElfFile::parse(&good[..63]).unwrap_err(),
        FileError::Truncated(Truncated {
            needed: 64,
            available: 63
        })
    );
}

#[test]
fn table_offsets_that_overflow_are_out_of_file() {
    let mut image = image(ElfClass::Elf64, ElfData::Lsb);
    image.header("e_shoff", u64::MAX - 8);
    assert!(image.parse().sections().is_err());
    image.put(32, 8, u64::MAX - 8);
    assert!(matches!(
        ElfFile::parse(&image.bytes),
        Err(FileError::ProgramHeadersOutOfFile { .. })
    ));
    // A count of zero makes the offset irrelevant.
    image.header("e_phnum", 0);
    assert_eq!(image.parse().program_headers(), []);
}

#[test]
fn a_file_without_sections_has_no_symbols() {
    for (class, data) in LAYOUTS {
        let mut image = image(class, data);
        image.header("e_shoff", 0);
        let file = image.parse();
        assert!(file.sections().unwrap().headers.is_empty());
        assert!(file.symbols().unwrap().is_none());
        assert_eq!(file.metadata_defects(), []);
    }
}

#[test]
fn extended_section_numbering() {
    for (class, data) in LAYOUTS {
        let mut image = image(class, data);
        image.section(0, SHT_NULL, 0, 3, 1, 0);
        image.header("e_shnum", 0);
        image.header("e_shstrndx", u64::from(SHN_XINDEX));
        let file = image.parse();
        let sections = file.sections().unwrap();
        assert_eq!(sections.headers.len(), 3);
        assert_eq!(sections.name(&sections.headers[1]), Some(&b".text"[..]));
        assert_eq!(tohost(&file), [0x9000]);
        assert_eq!(file.metadata_defects(), []);

        // A hostile count must not size an allocation.
        image.section(0, SHT_NULL, 0, u64::from(u32::MAX), 1, 0);
        assert!(image.parse().sections().is_err());
    }
}

#[test]
fn the_last_symbol_table_wins() {
    for (class, data) in LAYOUTS {
        let mut image = image(class, data);
        let entry = symbol_size(class);
        let second = SYMBOLS + 2 * entry;
        put_symbol(&mut image, second, TOHOST, 0xa000);
        image.section(3, SHT_SYMTAB, second, entry as u64, 1, entry as u64);
        image.header("e_shnum", 4);
        assert_eq!(tohost(&image.parse()), [0xa000]);
    }
}

#[test]
fn damaged_metadata_leaves_the_segments_readable() {
    let cases: [(&str, fn(&mut Image), Defect); 7] = [
        (
            "program header size",
            |i| i.header("e_phentsize", 1),
            Defect::ProgramHeaderSize(1),
        ),
        (
            "section header size",
            |i| i.header("e_shentsize", 1),
            Defect::SectionHeaderSize(1),
        ),
        (
            "section contents",
            |i| i.section(1, 3, 0x3ff, 2, 0, 0),
            Defect::SectionContents {
                index: 1,
                offset: 0x3ff,
                size: 2,
            },
        ),
        (
            "section names",
            |i| i.header("e_shstrndx", 9),
            Defect::SectionNames(9),
        ),
        (
            "symbol size",
            |i| i.section(2, SHT_SYMTAB, SYMBOLS, 48, 1, 0),
            Defect::SymbolSize(0),
        ),
        (
            "symbol names",
            |i| i.section(2, SHT_SYMTAB, SYMBOLS, 48, 7, 24),
            Defect::SymbolNames(7),
        ),
        (
            "dynamic segment",
            |i| {
                i.header("e_phnum", 2);
                let at = PHDR + 56;
                i.fields(
                    at,
                    &[
                        (4, 2),
                        (4, 4),
                        (8, 0x3f8),
                        (8, 0),
                        (8, 0),
                        (8, 16),
                        (8, 16),
                        (8, 8),
                    ],
                );
            },
            Defect::Dynamic {
                offset: 0x3f8,
                size: 16,
            },
        ),
    ];
    for (name, damage, expected) in cases {
        let mut image = image(ElfClass::Elf64, ElfData::Lsb);
        damage(&mut image);
        let file = image.parse();
        assert_eq!(file.load_segments().count(), 1, "{name}");
        assert_eq!(file.metadata_defects(), [expected], "{name}");
    }
}

#[test]
fn inactive_sections_have_no_contents() {
    for (class, data) in LAYOUTS {
        let mut image = image(class, data);
        // gABI leaves every other field of an SHT_NULL header undefined, and
        // the offset of an SHT_NOBITS section is only conceptual.
        image.section(0, SHT_NULL, 0x3ff, 2, 0, 0);
        image.section(3, SHT_NOBITS, 0x3ff, 2, 0, 0);
        image.header("e_shnum", 4);
        image.header("e_shstrndx", 0);
        let file = image.parse();
        assert_eq!(file.metadata_defects(), []);
        let sections = file.sections().unwrap();
        assert_eq!(sections.name(&sections.headers[1]), None);
        assert_eq!(tohost(&file), [0x9000]);
    }
}

#[test]
fn empty_extents_lie_in_the_file_at_any_offset() {
    const SHT_PROGBITS: u32 = 1;
    let mut image = image(ElfClass::Elf64, ElfData::Lsb);
    image.section(3, SHT_PROGBITS, 0x9000, 0, 0, 0);
    image.header("e_shnum", 4);
    image.header("e_phnum", 2);
    let fields = [
        (4, u64::from(PT_DYNAMIC)),
        (4, 4),
        (8, 0x9000),
        (8, 0),
        (8, 0),
        (8, 0),
        (8, 0),
        (8, 8),
    ];
    image.fields(PHDR + 56, &fields);

    let file = image.parse();
    assert_eq!(file.program_headers()[1].p_type, PT_DYNAMIC);
    assert_eq!(file.sections().unwrap().headers[3].sh_offset, 0x9000);
    assert_eq!(file.metadata_defects(), []);
    assert_eq!(tohost(&file), [0x9000]);
}

#[test]
fn symbol_names_come_only_from_a_string_table() {
    const SHT_PROGBITS: u32 = 1;
    for (class, data) in LAYOUTS {
        let entry = symbol_size(class) as u64;
        // Section 1 holds the names under every type. Links 0 and 2 select the
        // null section and the symbol table itself.
        for (kind, link) in [
            (SHT_STRTAB, 0),
            (SHT_STRTAB, 2),
            (SHT_NULL, 1),
            (SHT_NOBITS, 1),
            (SHT_PROGBITS, 1),
        ] {
            let mut image = image(class, data);
            image.section(1, kind, STRINGS, NAMES.len() as u64, 0, 0);
            image.section(2, SHT_SYMTAB, SYMBOLS, 2 * entry, u64::from(link), entry);
            let file = image.parse();
            let defect = Defect::SymbolNames(link);
            let context = format!("{class:?} {data:?} type {kind} link {link}");
            assert_eq!(file.symbols().err(), Some(defect), "{context}");
            assert_eq!(file.metadata_defects(), [defect], "{context}");
        }
    }
}

#[test]
fn a_foreign_section_header_size_is_listed_and_not_used_as_the_stride() {
    for (class, data) in LAYOUTS {
        // 40 and 64 are the native sizes of the two classes.
        for size in [0, 1, 40, 64, 128, u16::MAX] {
            if usize::from(size) == class.shdr_size() {
                continue;
            }
            let mut image = image(class, data);
            image.header("e_shentsize", u64::from(size));
            let file = image.parse();
            assert_eq!(file.metadata_defects(), [Defect::SectionHeaderSize(size)]);
            assert_eq!(tohost(&file), [0x9000]);

            // A file without sections may leave the field unset.
            image.header("e_shoff", 0);
            assert_eq!(image.parse().metadata_defects(), []);
        }
    }
}

#[test]
fn every_symbol_table_error_is_a_listed_defect() {
    for (class, data) in LAYOUTS {
        let entry = symbol_size(class) as u64;
        for (offset, link, entry_size) in [
            (0x3ff, 1, entry),
            (u32::MAX as usize, 1, entry),
            (SYMBOLS, 9, entry),
            (SYMBOLS, 1, entry + 1),
            (SYMBOLS, 1, 0),
        ] {
            let mut image = image(class, data);
            image.section(2, SHT_SYMTAB, offset, 2 * entry, link, entry_size);
            let file = image.parse();
            assert_eq!(file.metadata_defects(), [file.symbols().unwrap_err()]);
        }

        let mut image = image(class, data);
        image.section(1, 3, 0x3ff, 2, 0, 0);
        let file = image.parse();
        assert_eq!(file.metadata_defects(), [file.symbols().unwrap_err()]);
    }
}

#[test]
fn symbol_lookup_compares_whole_names() {
    let mut image = image(ElfClass::Elf64, ElfData::Lsb);
    let file = image.parse();
    let symbols = file.symbols().unwrap().unwrap();
    assert_eq!(symbols.named(b"tohost").count(), 1);
    assert_eq!(symbols.named(b"tohos").count(), 0);
    assert_eq!(symbols.named(b"tohostx").count(), 0);
    // The null symbol names the empty string at offset 0.
    assert_eq!(symbols.named(b"").count(), 1);

    // The last string of a table may omit its terminator.
    let unterminated = NAMES.len() as u64 - 1;
    image.section(1, 3, STRINGS, unterminated, 0, 0);
    assert_eq!(tohost(&image.parse()), [0x9000]);
    image.section(1, 3, STRINGS, unterminated - 1, 0, 0);
    assert_eq!(tohost(&image.parse()), []);
    // An empty table names nothing, not even the null symbol.
    image.section(1, 3, STRINGS, 0, 0, 0);
    let file = image.parse();
    let symbols = file.symbols().unwrap().unwrap();
    assert_eq!(symbols.named(b"").count(), 0);
}

#[test]
fn string_offsets_outside_the_table_have_no_name() {
    let mut image = image(ElfClass::Elf32, ElfData::Lsb);
    put_symbol(&mut image, SYMBOLS, NAMES.len() as u32, 0);
    put_symbol(&mut image, SYMBOLS + 16, NAMES.len() as u32 - 1, 0);
    let file = image.parse();
    let symbols = file.symbols().unwrap().unwrap();
    let names: Vec<_> = symbols.iter().map(|s| symbols.name(&s)).collect();
    assert_eq!(names, [None, Some(&b""[..])]);
}
