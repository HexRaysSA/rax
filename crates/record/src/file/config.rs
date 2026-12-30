//! What a recording captures and how it was made.

use crate::arch::Architecture;
use crate::page::{Page, PageBuilder, PageKind};
use crate::wire::{Cursor, FormatError, Result, put_varint};

mod stream {
    pub const ARCHITECTURE: u16 = 1;
    pub const CAPTURE: u16 = 2;
    pub const PROPERTIES: u16 = 3;
}

/// How much a recording was asked to capture. [`Capabilities`] tell what it
/// really contains.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "cli", derive(clap::ValueEnum))]
#[repr(u8)]
pub enum Profile {
    /// Addresses and the order of execution.
    Coverage = 1,
    /// Also the bytes of each instruction.
    Instructions = 2,
    /// Also registers and memory accesses, as far as the CPU reports them.
    #[default]
    Standard = 3,
    /// Also vector registers and [checkpoints](Capabilities::CHECKPOINTS).
    Full = 4,
}

impl Profile {
    pub const ALL: [Self; 4] = [
        Self::Coverage,
        Self::Instructions,
        Self::Standard,
        Self::Full,
    ];

    pub fn name(self) -> &'static str {
        match self {
            Self::Coverage => "coverage",
            Self::Instructions => "instructions",
            Self::Standard => "standard",
            Self::Full => "full",
        }
    }
}

/// Kinds of information that a recording contains. A reader must present
/// everything else as unavailable, never as absent from the execution.
#[derive(Clone, Copy, Default, PartialEq, Eq, Hash)]
pub struct Capabilities(pub u64);

macro_rules! capabilities {
    ($($(#[$doc:meta])* $name:ident = $bit:literal, $text:literal;)*) => {
        impl Capabilities {
            $($(#[$doc])* pub const $name: Self = Self(1 << $bit);)*
            /// Every known capability with its name.
            pub const NAMES: &'static [(Self, &'static str)] = &[$((Self::$name, $text)),*];
        }
    };
}

capabilities! {
    /// The bytes of every instruction are those that were executed.
    INSTRUCTION_BYTES = 0, "instruction-bytes";
    /// Every change of a scalar register.
    REGISTERS = 1, "registers";
    /// Every change of the status flags.
    FLAGS = 2, "flags";
    /// Every change of a vector register.
    VECTORS = 3, "vectors";
    /// Address and contents of every read.
    READS = 4, "memory-reads";
    /// Address and contents of every write.
    WRITES = 5, "memory-writes";
    /// Everything else that changes the memory between the recorded
    /// instructions of a lane is reported, except in shared mappings.
    EXTERNAL_WRITES = 6, "external-writes";
    /// Addresses of memory accesses are physical.
    PHYSICAL_ADDRESSES = 7, "physical-addresses";
    /// Loaded images and their identity.
    MODULES = 8, "modules";
    /// Changes of the address space.
    MAPPINGS = 9, "mappings";
    /// Calls of the operating system.
    SYSTEM_CALLS = 10, "system-calls";
    /// Faults, interrupts and signals.
    EXCEPTIONS = 11, "exceptions";
    /// The lanes ran one after the other, so epochs order them exactly.
    SERIALIZED = 12, "serialized";
    /// Instructions that did not simply retire have an outcome.
    OUTCOMES = 13, "outcomes";
    /// An instruction followed the previous one of its context directly,
    /// unless a gap or a window lies between them.
    TRANSITIONS = 14, "transitions";
    /// Registers that change outside the recorded instructions are reported.
    EXTERNAL_REGISTERS = 15, "external-registers";
    /// The privilege and the translation tables of every instruction.
    DOMAINS = 16, "domains";
    /// Threads that start or end, and the end of processes. For a machine, the
    /// CPUs that start or stop.
    LIFECYCLE = 17, "lifecycle";
    /// The physical page behind each address of a load or store. Changes of the
    /// memory from outside have physical addresses.
    TRANSLATIONS = 18, "translations";
    /// The contents of the whole memory at the start of each window, or right
    /// after its first instruction. For a machine, also the system registers.
    CHECKPOINTS = 19, "checkpoints";
}

impl Capabilities {
    pub fn contains(self, other: Self) -> bool {
        self.0 & other.0 == other.0
    }

    pub fn with(self, other: Self) -> Self {
        Self(self.0 | other.0)
    }
}

impl std::fmt::Debug for Capabilities {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let present = Self::NAMES.iter().filter(|known| self.contains(known.0));
        f.debug_set().entries(present.map(|known| known.1)).finish()
    }
}

/// The first page of a recording.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Config {
    pub architecture: Architecture,
    pub profile: Profile,
    pub capabilities: Capabilities,
    /// Instructions of a full chunk.
    pub chunk_instructions: u32,
    /// Names and values for people, such as the recorded program. They have
    /// no influence on how the recording is read.
    pub properties: Vec<(String, String)>,
}

impl Config {
    pub fn property(&self, name: &str) -> Option<&str> {
        let found = self.properties.iter().find(|property| property.0 == name)?;
        Some(&found.1)
    }

    pub fn encode(&self) -> PageBuilder {
        let mut page = PageBuilder::new(PageKind::Config, 0, 0);
        page.stream(stream::ARCHITECTURE, self.architecture.encode());
        let mut capture = vec![self.profile as u8];
        put_varint(&mut capture, self.capabilities.0);
        put_varint(&mut capture, self.chunk_instructions.into());
        page.stream(stream::CAPTURE, capture);
        let mut properties = Vec::new();
        for text in self
            .properties
            .iter()
            .flat_map(|(name, value)| [name, value])
        {
            put_varint(&mut properties, text.len() as u64);
            properties.extend_from_slice(text.as_bytes());
        }
        page.stream(stream::PROPERTIES, properties);
        page
    }

    pub fn decode(page: &Page<'_>) -> Result<Self> {
        let capture = page.stream(stream::CAPTURE)?;
        let mut capture = Cursor::new(&capture);
        let code = capture.u8()?;
        let profile = Profile::ALL.into_iter().find(|known| *known as u8 == code);
        let profile = profile.ok_or(FormatError::Invalid("recording profile"))?;
        let capabilities = Capabilities(capture.varint()?);
        let chunk_instructions = capture.below(1 << 32, "size of a chunk")? as u32;
        capture.finish()?;
        let bytes = page.stream(stream::PROPERTIES)?;
        let mut cursor = Cursor::new(&bytes);
        let mut properties = Vec::new();
        while !cursor.is_empty() {
            properties.push((text(&mut cursor)?, text(&mut cursor)?));
        }
        Ok(Self {
            architecture: Architecture::decode(&page.stream(stream::ARCHITECTURE)?)?,
            profile,
            capabilities,
            chunk_instructions,
            properties,
        })
    }
}

fn text(cursor: &mut Cursor<'_>) -> Result<String> {
    let length = cursor.count(1)?;
    let bytes = cursor.take(length)?.to_vec();
    String::from_utf8(bytes).map_err(|_| FormatError::Invalid("text that is not UTF-8"))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::page::Compression;

    #[test]
    fn configurations_round_trip() {
        let config = Config {
            architecture: Architecture::aarch64(),
            profile: Profile::Full,
            capabilities: Capabilities::REGISTERS.with(Capabilities::READS),
            chunk_instructions: 1 << 18,
            properties: vec![("program".into(), "/bin/größe".into()), Default::default()],
        };
        let page = config.encode().seal(Compression::Balanced).unwrap();
        let decoded = Config::decode(&Page::parse(&page).unwrap()).unwrap();
        assert_eq!(decoded, config);
        assert_eq!(decoded.property("program"), Some("/bin/größe"));
        assert!(!decoded.capabilities.contains(Capabilities::FLAGS));
        let shown = format!("{:?}", decoded.capabilities);
        assert_eq!(shown, r#"{"registers", "memory-reads"}"#);
    }
}
