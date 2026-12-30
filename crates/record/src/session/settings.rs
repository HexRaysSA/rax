//! What the user wants to record.

use super::{CHUNK_INSTRUCTIONS, Context, Plan};
use crate::arch::{Architecture, Class};
use crate::file::{Capabilities, Profile};
use crate::page::Compression;
use crate::system::Module;
use crate::wire::{FormatError, Result};
use std::path::PathBuf;

/// The contexts to record. An empty list selects all.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Filter {
    pub processes: Vec<u32>,
    /// Numbers of guest threads or virtual CPUs.
    pub contexts: Vec<u64>,
}

impl Filter {
    pub(super) fn selects(&self, context: Context) -> bool {
        fn is_in<T: PartialEq>(list: &[T], number: T) -> bool {
            list.is_empty() || list.contains(&number)
        }
        is_in(&self.processes, context.process) && is_in(&self.contexts, context.number)
    }
}

/// Something that a recording can have about each instruction. A [`Profile`]
/// selects some of them.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "cli", derive(clap::ValueEnum))]
pub enum Feature {
    /// The bytes of the instruction.
    Bytes,
    /// The changes of the general registers and of the status flags.
    Registers,
    /// The changes of the vector registers. This includes `registers`.
    Vectors,
    /// The contents of loads and stores, and what else changes the memory.
    Memory,
    /// The whole memory at the start of each window, also where no instruction
    /// uses it, and the system registers of a machine. This includes `memory`.
    Checkpoints,
}

impl Feature {
    pub const ALL: [Self; 5] = [
        Self::Bytes,
        Self::Registers,
        Self::Vectors,
        Self::Memory,
        Self::Checkpoints,
    ];

    /// What the recording lacks without it.
    fn describe(self) -> &'static str {
        match self {
            Self::Bytes => "the bytes of instructions",
            Self::Registers => "registers",
            Self::Vectors => "vector registers",
            Self::Memory => "memory accesses",
            Self::Checkpoints => "checkpoints of the memory",
        }
    }

    /// The feature without which this one has no use.
    fn base(self) -> Option<Self> {
        match self {
            Self::Vectors => Some(Self::Registers),
            Self::Checkpoints => Some(Self::Memory),
            _ => None,
        }
    }

    fn is_in(self, profile: Profile) -> bool {
        match self {
            Self::Bytes => profile != Profile::Coverage,
            Self::Registers | Self::Memory => matches!(profile, Profile::Standard | Profile::Full),
            Self::Vectors | Self::Checkpoints => profile == Profile::Full,
        }
    }

    /// What the CPUs of the guest must be able to tell.
    fn source(self) -> Capabilities {
        match self {
            Self::Bytes => Capabilities::default(),
            Self::Registers => Capabilities::REGISTERS,
            Self::Vectors => Capabilities::VECTORS,
            Self::Memory => Capabilities::READS.with(Capabilities::WRITES),
            // Other threads could change the memory while it is copied, and later
            // without telling it.
            Self::Checkpoints => Self::Memory.source().with(Capabilities::EXTERNAL_WRITES),
        }
    }
}

#[derive(Clone, Debug)]
pub struct Settings {
    pub path: PathBuf,
    pub profile: Profile,
    /// What to record in addition to the profile. The recording does not start
    /// if the CPUs of the guest cannot tell it.
    pub with: Vec<Feature>,
    /// What to leave out of the profile.
    pub without: Vec<Feature>,
    pub plan: Plan,
    pub filter: Filter,
    pub compression: Compression,
    /// Instructions between two copies of all registers. This is the length of a
    /// chunk.
    pub chunk_instructions: u32,
    /// Whether each chunk also begins with a checkpoint of the memory, if the
    /// recording has any.
    pub repeats_checkpoints: bool,
    /// Bytes that the finished file may have, at least
    /// [`MIN_SIZE`](super::MIN_SIZE). The recording ends before the first chunk
    /// that has no room.
    pub max_size: Option<u64>,
    /// Start of the module to which offsets refer, if that is not the program
    /// of each process.
    pub base: Option<u64>,
    /// Name or path of the module to which offsets refer. They have no meaning
    /// while it is not loaded. [`Self::base`] takes precedence.
    pub module: Option<String>,
    /// An image that a machine has in its memory from the start. The guest can
    /// have others, which nobody knows.
    pub image: Option<Module>,
    /// What the CPUs of the guest tell about their instructions, among
    /// `REGISTERS`, `VECTORS`, `READS`, `WRITES` and `TRANSLATIONS`, and
    /// whether everything else that changes the memory is reported,
    /// `EXTERNAL_WRITES`.
    pub sources: Capabilities,
    /// What this process tells about the guest apart from its instructions.
    pub reports: Capabilities,
    /// See [`Config::properties`](crate::file::Config::properties).
    pub properties: Vec<(String, String)>,
}

/// What the lanes of a recording store about each instruction.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Selection {
    pub has_bytes: bool,
    /// Number of register cells.
    pub cells: usize,
    pub has_memory: bool,
    /// Whether the physical pages of loads and stores are recorded.
    pub has_translations: bool,
    /// Changes of the memory from outside that are longer have no contents.
    pub longest: u64,
    /// Whether each window begins with the memory of the program that has only
    /// zeros because nobody has used it.
    pub has_zeros: bool,
    /// Whether it begins with the whole memory.
    pub has_checkpoints: bool,
    /// Whether it begins with the system registers. A program has none.
    pub has_system_registers: bool,
}

impl Settings {
    /// Records every instruction with the standard profile. A guest still has to
    /// add its [sources](Self::sources).
    pub fn new(path: PathBuf) -> Self {
        Self {
            path,
            profile: Profile::default(),
            with: Vec::new(),
            without: Vec::new(),
            plan: Plan::default(),
            filter: Filter::default(),
            compression: Compression::default(),
            chunk_instructions: CHUNK_INSTRUCTIONS,
            repeats_checkpoints: false,
            max_size: None,
            base: None,
            module: None,
            image: None,
            sources: Capabilities::default(),
            reports: Capabilities::default(),
            properties: Vec::new(),
        }
    }

    /// Whether the user wants `feature`.
    fn selects(&self, feature: Feature) -> bool {
        let is_in_profile = feature.is_in(self.profile) && !self.without.contains(&feature);
        let is_included =
            |other: &Feature| *other == feature || other.base().is_some_and(|base| base == feature);
        match feature.base() {
            Some(base) if self.without.contains(&base) => false,
            _ => is_in_profile || self.with.iter().any(is_included),
        }
    }

    /// Whether the CPUs of a guest with this architecture tell `feature`.
    fn has_source(&self, feature: Feature, architecture: &Architecture) -> bool {
        let has_cells = match feature {
            Feature::Registers => architecture.scalars() != 0,
            Feature::Vectors => architecture.scalars() != architecture.cells,
            Feature::Bytes | Feature::Memory | Feature::Checkpoints => true,
        };
        has_cells && self.sources.contains(feature.source())
    }

    /// Decides what a recording of a guest with this architecture has. Returns
    /// also what the user should know about it.
    pub(super) fn select(
        &self,
        architecture: &Architecture,
    ) -> Result<(Selection, Capabilities, Option<String>)> {
        if let Some(feature) = self.with.iter().find(|feature| !self.selects(**feature)) {
            let base = feature.base().unwrap_or(*feature);
            return Err(FormatError::Unsupported(format!(
                "a recording with {} that leaves out {}",
                feature.describe(),
                base.describe()
            )));
        }
        let mut missing = Vec::new();
        let mut has = |feature: Feature| {
            let is_available = self.has_source(feature, architecture);
            if self.selects(feature) && !is_available {
                missing.push(feature);
            }
            self.selects(feature) && is_available
        };
        let [
            has_bytes,
            has_registers,
            has_vectors,
            has_memory,
            has_checkpoints,
        ] = Feature::ALL.map(&mut has);
        // If the CPU tells its accesses, only their order is missing.
        let needs_turns = |feature: &Feature| *feature == Feature::Checkpoints && has_memory;
        if let Some(feature) = missing.iter().find(|feature| self.with.contains(feature)) {
            return Err(FormatError::Unsupported(match needs_turns(feature) {
                true => NEEDS_TURNS.into(),
                false => format!("the CPU of this guest cannot report {}", feature.describe()),
            }));
        }
        let mut capabilities = Capabilities::OUTCOMES
            .with(Capabilities::TRANSITIONS)
            .with(self.reports);
        let mut add = |is_recorded: bool, capability: Capabilities| {
            if is_recorded {
                capabilities = capabilities.with(capability);
            }
        };
        add(has_bytes, Capabilities::INSTRUCTION_BYTES);
        add(has_registers, Capabilities::REGISTERS);
        add(has_registers, Capabilities::EXTERNAL_REGISTERS);
        let has_flags = has_registers && architecture.flags.is_some();
        add(has_flags, Capabilities::FLAGS);
        add(has_vectors, Capabilities::VECTORS);
        add(has_memory, Capabilities::READS.with(Capabilities::WRITES));
        add(has_checkpoints, Capabilities::CHECKPOINTS);
        for optional in [Capabilities::EXTERNAL_WRITES, Capabilities::TRANSLATIONS] {
            add(has_memory && self.sources.contains(optional), optional);
        }
        let has_translations = capabilities.contains(Capabilities::TRANSLATIONS);
        let is_machine = self.reports.contains(Capabilities::DOMAINS);
        let selection = Selection {
            has_translations,
            has_bytes,
            cells: match (has_registers, has_vectors) {
                (false, _) => 0,
                (true, false) => architecture.scalars(),
                (true, true) => architecture.cells,
            },
            has_memory,
            longest: match self.profile {
                Profile::Full => u64::MAX,
                _ => LONGEST_CHANGE,
            },
            // Otherwise another thread could write there at the same moment.
            has_zeros: has_memory
                && !is_machine
                && self.sources.contains(Capabilities::EXTERNAL_WRITES),
            has_checkpoints,
            has_system_registers: has_registers && is_machine && self.selects(Feature::Checkpoints),
        };
        let has_turns = !missing.iter().any(needs_turns);
        let missing = missing.into_iter().map(Feature::describe);
        let missing: Vec<&str> = missing.collect();
        let advice = match (missing.is_empty(), has_turns) {
            (true, _) => None,
            (false, false) => Some(NEEDS_TURNS.into()),
            (false, true) => Some(format!(
                "the CPU of this guest cannot report {}, so the recording lacks them",
                missing.join(" and ")
            )),
        };
        Ok((selection, capabilities, advice))
    }
}

/// If the memory is available, this is the only feature that can be missing.
const NEEDS_TURNS: &str =
    "checkpoints of the memory are only possible while the threads or CPUs of the guest take turns";

/// Most bytes of a change from outside that only the full profile exceeds. A
/// program that copies files should not store all of their contents.
const LONGEST_CHANGE: u64 = 64 << 10;

impl Architecture {
    /// Number of cells in front of the vector registers.
    fn scalars(&self) -> usize {
        let mut registers = self.registers.iter();
        let first = registers.find(|register| register.class == Class::Vector);
        first.map_or(self.cells, |register| register.cell.into())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use Feature::*;

    fn settings(profile: Profile, with: &[Feature], without: &[Feature]) -> Settings {
        let sources = [Registers, Vectors, Memory].map(Feature::source);
        Settings {
            profile,
            with: with.into(),
            without: without.into(),
            sources: sources
                .into_iter()
                .fold(Capabilities::EXTERNAL_WRITES, Capabilities::with),
            ..Settings::new(PathBuf::new())
        }
    }

    /// The number of cells, and whether there are bytes and memory.
    fn selected(profile: Profile, with: &[Feature], without: &[Feature]) -> (usize, bool, bool) {
        let settings = settings(profile, with, without);
        let result = settings.select(&Architecture::x86_64()).unwrap();
        assert_eq!(result.2, None);
        (result.0.cells, result.0.has_bytes, result.0.has_memory)
    }

    #[test]
    fn features_change_a_profile() {
        assert_eq!(selected(Profile::Coverage, &[], &[]), (0, false, false));
        assert_eq!(selected(Profile::Instructions, &[], &[]), (0, true, false));
        assert_eq!(selected(Profile::Standard, &[], &[]), (19, true, true));
        assert_eq!(selected(Profile::Full, &[], &[]), (83, true, true));
        let (with, without) = ([Vectors], [Memory, Bytes]);
        let found = selected(Profile::Standard, &with, &without);
        assert_eq!(found, (83, false, false));
        let found = selected(Profile::Coverage, &with, &[]);
        assert_eq!(found, (83, false, false));
        let found = selected(Profile::Full, &[], &[Registers]);
        assert_eq!(found, (0, true, true));
        let has_checkpoints = |profile, with: &[Feature], without: &[Feature]| {
            let selected = settings(profile, with, without).select(&Architecture::x86_64());
            selected.map(|(selection, ..)| (selection.has_checkpoints, selection.has_memory))
        };
        let expected = Ok((true, true));
        assert_eq!(has_checkpoints(Profile::Full, &[], &[]), expected);
        let found = has_checkpoints(Profile::Coverage, &[Checkpoints], &[]);
        assert_eq!(found, expected);
        let found = has_checkpoints(Profile::Full, &[], &[Checkpoints]);
        assert_eq!(found, Ok((false, true)));
        let found = has_checkpoints(Profile::Full, &[], &[Memory]);
        assert_eq!(found, Ok((false, false)));
        assert!(has_checkpoints(Profile::Full, &[Vectors], &[Registers]).is_err());
        let error = has_checkpoints(Profile::Full, &[Checkpoints], &[Memory]).unwrap_err();
        assert!(error.to_string().contains("leaves out memory accesses"));
    }

    #[test]
    fn capabilities_are_those_of_the_guest() {
        let base = Capabilities::OUTCOMES.with(Capabilities::TRANSITIONS);
        let bytes = base.with(Capabilities::INSTRUCTION_BYTES);
        let registers = Capabilities::REGISTERS.with(Capabilities::EXTERNAL_REGISTERS);
        let memory = Capabilities::READS
            .with(Capabilities::WRITES)
            .with(Capabilities::EXTERNAL_WRITES);
        let mut settings = settings(Profile::Standard, &[], &[]);
        let found = settings.select(&Architecture::x86_64()).unwrap().1;
        let all = bytes.with(registers).with(memory);
        assert_eq!(found, all.with(Capabilities::FLAGS));
        // RISC-V has no flags.
        let found = settings.select(&Architecture::riscv64()).unwrap().1;
        assert_eq!(found, all);

        settings.sources = Capabilities::REGISTERS;
        let (selection, found, advice) = settings.select(&Architecture::riscv64()).unwrap();
        assert_eq!(found, bytes.with(registers));
        assert_eq!((selection.cells, selection.has_memory), (31, false));
        assert!(advice.unwrap().contains("cannot report memory accesses"));
        settings.with = vec![Memory];
        assert!(settings.select(&Architecture::riscv64()).is_err());

        settings.with.clear();
        settings.profile = Profile::Full;
        settings.sources = Capabilities::default();
        let hexagon = Architecture::of(rax_core::guest::ArchKind::Hexagon);
        let (_, found, advice) = settings.select(&hexagon).unwrap();
        assert_eq!(found, bytes);
        let expected = "registers and vector registers and memory accesses";
        assert!(advice.unwrap().contains(expected));

        // A machine can lack only the memory. CPUs that run at the same time do
        // not know when others change it.
        settings.reports = Capabilities::DOMAINS;
        settings.sources = Capabilities::REGISTERS
            .with(Capabilities::VECTORS)
            .with(Capabilities::READS)
            .with(Capabilities::WRITES);
        let (selection, found, advice) = settings.select(&Architecture::riscv64()).unwrap();
        assert!(selection.has_system_registers && selection.has_memory);
        assert!(!selection.has_checkpoints && !found.contains(Capabilities::CHECKPOINTS));
        assert!(!selection.has_zeros);
        assert_eq!(advice.as_deref(), Some(NEEDS_TURNS));
        settings.with = vec![Checkpoints];
        let error = settings.select(&Architecture::riscv64()).unwrap_err();
        assert!(error.to_string().contains(NEEDS_TURNS));
    }
}
