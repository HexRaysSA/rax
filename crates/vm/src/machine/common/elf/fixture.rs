//! Little-endian ELF images whose segments are intact and whose metadata may
//! not be, and a recorder for the warnings that loading them logs.

use std::cell::RefCell;
use std::fmt;
use std::sync::Once;

use rax_elf::metadata::{SHT_NOBITS, SHT_NULL, SHT_STRTAB, SHT_SYMTAB};
use rax_elf::{ELF_MAGIC, ET_EXEC, ElfClass, PF_R, PF_X, PT_DYNAMIC, PT_LOAD, PT_NULL};
use tracing::field::{Field, Visit};
use tracing::span::{Attributes, Id, Record};
use tracing::{Event, Level, Metadata, Subscriber};

/// Contents of the only `PT_LOAD` segment.
pub(crate) const CODE: [u8; 16] = *b"segment contents";
/// `p_memsz` of the only `PT_LOAD` segment.
pub(crate) const MEMORY_SIZE: u64 = 32;
/// Value of the `tohost` symbol.
pub(crate) const TOHOST: u64 = 0x2000;

const PROGRAM_HEADERS: usize = 0x40;
const SEGMENT: usize = 0x100;
const STRINGS: usize = 0x140;
const SYMBOLS: usize = 0x180;
const SECTION_HEADERS: usize = 0x200;
const OUTSIDE: usize = 0x10_0000;

const NAMES: &[u8] = b"\0tohost\0";

/// Metadata that no loader needs to place the segment.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Damage {
    /// The file header declares a section header size of zero.
    SectionHeaderSize,
    /// The section header table is outside the file.
    SectionHeaders,
    /// The section name table index names no section.
    SectionNames,
    /// The string table is outside the file.
    Strings,
    /// The string table has this section type instead.
    StringsType(u32),
    /// The symbol table is outside the file.
    Symbols,
    /// The symbol table declares an entry size of zero.
    SymbolSize,
    /// The symbol table's string table index is this one instead.
    SymbolNames(u32),
    /// The `PT_DYNAMIC` segment is outside the file.
    Dynamic,
}

impl Damage {
    pub(crate) const ALL: [Damage; 12] = [
        Damage::SectionHeaderSize,
        Damage::SectionHeaders,
        Damage::SectionNames,
        Damage::Strings,
        Damage::StringsType(SHT_NULL),
        Damage::StringsType(SHT_NOBITS),
        Damage::Symbols,
        Damage::SymbolSize,
        // The null section, the symbol table itself and no section.
        Damage::SymbolNames(0),
        Damage::SymbolNames(2),
        Damage::SymbolNames(9),
        Damage::Dynamic,
    ];
}

struct Writer {
    bytes: Vec<u8>,
    class: ElfClass,
}

impl Writer {
    fn u16(&mut self, value: u16) {
        self.bytes.extend_from_slice(&value.to_le_bytes());
    }

    fn u32(&mut self, value: u32) {
        self.bytes.extend_from_slice(&value.to_le_bytes());
    }

    /// Writes an `ElfN_Addr`/`ElfN_Off`-sized field.
    fn word(&mut self, value: u64) {
        let size = self.class.addr_size();
        self.bytes.extend_from_slice(&value.to_le_bytes()[..size]);
    }

    fn pad_to(&mut self, offset: usize) {
        assert!(self.bytes.len() <= offset);
        self.bytes.resize(offset, 0);
    }

    fn program_header(&mut self, kind: u32, offset: usize, address: u64, memory_size: u64) {
        let flags = PF_R | PF_X;
        self.u32(kind);
        if self.class == ElfClass::Elf64 {
            self.u32(flags);
        }
        self.word(offset as u64);
        self.word(address);
        self.word(address);
        self.word(CODE.len() as u64);
        self.word(memory_size);
        if self.class == ElfClass::Elf32 {
            self.u32(flags);
        }
        self.word(4);
    }

    fn section_header(&mut self, kind: u32, offset: usize, size: usize, link: u32, entry: usize) {
        self.u32(0);
        self.u32(kind);
        self.word(0);
        self.word(0);
        self.word(offset as u64);
        self.word(size as u64);
        self.u32(link);
        self.u32(0);
        self.word(1);
        self.word(entry as u64);
    }

    fn symbol(&mut self, name: u32, section: u16, value: u64) {
        self.u32(name);
        match self.class {
            ElfClass::Elf32 => {
                self.word(value);
                self.word(0);
                self.u16(0);
                self.u16(section);
            }
            ElfClass::Elf64 => {
                self.u16(0);
                self.u16(section);
                self.word(value);
                self.word(0);
            }
        }
    }
}

/// An image that loads [`CODE`] at `address` and enters it there.
pub(crate) fn image(
    class: ElfClass,
    machine: u16,
    address: u64,
    damage: Option<Damage>,
) -> Vec<u8> {
    let choose = |kind: Damage, damaged: usize, intact: usize| {
        if damage == Some(kind) {
            damaged
        } else {
            intact
        }
    };
    let mut out = Writer {
        bytes: ELF_MAGIC.to_vec(),
        class,
    };
    let class_byte = match class {
        ElfClass::Elf32 => 1,
        ElfClass::Elf64 => 2,
    };
    // ELFDATA2LSB and EV_CURRENT.
    out.bytes.extend_from_slice(&[class_byte, 1, 1]);
    out.pad_to(16);
    out.u16(ET_EXEC);
    out.u16(machine);
    out.u32(1);
    out.word(address);
    out.word(PROGRAM_HEADERS as u64);
    out.word(choose(Damage::SectionHeaders, OUTSIDE, SECTION_HEADERS) as u64);
    out.u32(0);
    out.u16(class.header_size() as u16);
    out.u16(class.phdr_size() as u16);
    out.u16(2);
    out.u16(choose(Damage::SectionHeaderSize, 0, class.shdr_size()) as u16);
    out.u16(3);
    out.u16(choose(Damage::SectionNames, 9, 1) as u16);

    out.pad_to(PROGRAM_HEADERS);
    out.program_header(PT_LOAD, SEGMENT, address, MEMORY_SIZE);
    if damage == Some(Damage::Dynamic) {
        out.program_header(PT_DYNAMIC, OUTSIDE, address, CODE.len() as u64);
    } else {
        out.program_header(PT_NULL, 0, 0, 0);
    }

    out.pad_to(SEGMENT);
    out.bytes.extend_from_slice(&CODE);
    out.pad_to(STRINGS);
    out.bytes.extend_from_slice(NAMES);
    out.pad_to(SYMBOLS);
    out.symbol(0, 0, 0);
    let symbol_size = out.bytes.len() - SYMBOLS;
    out.symbol(1, 1, TOHOST);

    out.pad_to(SECTION_HEADERS);
    out.section_header(SHT_NULL, 0, 0, 0, 0);
    let strings_type = match damage {
        Some(Damage::StringsType(kind)) => kind,
        _ => SHT_STRTAB,
    };
    let strings = choose(Damage::Strings, OUTSIDE, STRINGS);
    out.section_header(strings_type, strings, NAMES.len(), 0, 0);
    let symbol_names = match damage {
        Some(Damage::SymbolNames(index)) => index,
        _ => 1,
    };
    out.section_header(
        SHT_SYMTAB,
        choose(Damage::Symbols, OUTSIDE, SYMBOLS),
        2 * symbol_size,
        symbol_names,
        choose(Damage::SymbolSize, 0, symbol_size),
    );
    out.bytes
}

thread_local! {
    /// The warnings of this thread's call to [`warnings`], during that call.
    static LOGGED: RefCell<Option<Vec<String>>> = const { RefCell::new(None) };
}

/// Runs `action` and returns the fields of every warning that it logs on this
/// thread.
pub(crate) fn warnings<T>(action: impl FnOnce() -> T) -> (T, Vec<String>) {
    install_recorder();
    LOGGED.set(Some(Vec::new()));
    let result = action();
    (result, LOGGED.take().unwrap())
}

/// Installs one recorder for every thread of the test process.
///
/// `tracing` caches for the whole process whether a call site is enabled. If a
/// thread without a subscriber logs first, the site stays disabled for threads
/// that record. [`parse`](super::parse) therefore installs the recorder too.
pub(super) fn install_recorder() {
    static INSTALLED: Once = Once::new();
    INSTALLED.call_once(|| tracing::subscriber::set_global_default(Recorder).unwrap());
}

struct Recorder;

impl Subscriber for Recorder {
    fn enabled(&self, metadata: &Metadata<'_>) -> bool {
        *metadata.level() == Level::WARN
    }

    fn new_span(&self, _: &Attributes<'_>) -> Id {
        Id::from_u64(1)
    }

    fn record(&self, _: &Id, _: &Record<'_>) {}

    fn record_follows_from(&self, _: &Id, _: &Id) {}

    fn event(&self, event: &Event<'_>) {
        let mut fields = Fields(String::new());
        event.record(&mut fields);
        LOGGED.with_borrow_mut(|logged| {
            if let Some(logged) = logged {
                logged.push(fields.0);
            }
        });
    }

    fn enter(&self, _: &Id) {}

    fn exit(&self, _: &Id) {}
}

struct Fields(String);

impl Visit for Fields {
    fn record_debug(&mut self, field: &Field, value: &dyn fmt::Debug) {
        self.0.push_str(&format!("{}={value:?};", field.name()));
    }
}
