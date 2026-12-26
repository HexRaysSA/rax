//! Monitor instruction cache maintenance. Store only nonzero array
//! entries, in set/way order. The index is a selector, never a VA to walk.
use super::{Hardware, version::Version};
use crate::decode::{Cache, IcacheCommand, L2GlobalCommand};
use serde::{Deserialize, Serialize};

mod fetch;

pub use fetch::{InstructionLine, InstructionPage};

const VALID: u32 = 2;

#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct Line {
    // Set in bits 13:5 and way in 1:0. A tag is stored in ICTAGR format.
    key: u16,
    tag: u32,
    data: [u32; 8],
}

impl Line {
    fn occupied(&self) -> bool {
        self.tag != 0 || self.data != [0; 8]
    }
}

#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct Array {
    /// Only this module changes them, together with `version`.
    pub lines: Vec<Line>,
    /// Full physical line origins for demand-filled ways, sorted by key.
    origins: Vec<(u16, u64)>,
    #[serde(skip, default = "Version::next")]
    pub(super) version: Version,
}

#[derive(Clone, Copy)]
pub struct Selection {
    index: u32,
    mask: u32,
}

impl Selection {
    pub fn matches(self, address: u32) -> bool {
        (self.index ^ address) & self.mask == 0
    }
}

#[derive(Clone, Copy)]
pub enum Change {
    All(Cache),
    Global {
        command: L2GlobalCommand,
        mask: u32,
        compare: u32,
    },
    Tag(super::tags::TagWrite),
    InstructionSet(u32),
    Invalidate(Selection),
    WriteTag {
        key: u16,
        tag: u32,
    },
    WriteData {
        key: u16,
        word: u8,
        value: u32,
    },
}

impl Change {
    pub fn global(command: L2GlobalCommand, [mask, compare]: [u32; 2]) -> Self {
        Self::Global {
            command,
            mask: mask & 0x00ff_ffff,
            compare: compare & 0x00ff_ffff,
        }
    }

    pub fn starts_global(self) -> bool {
        matches!(self, Self::All(Cache::Unified) | Self::Global { .. })
    }

    /// An array write can change instruction bytes or their identity.
    /// Evict host code conservatively even when the line was invalid.
    pub fn selection(self) -> Option<Selection> {
        Some(match self {
            Self::All(Cache::Instruction) => Selection { index: 0, mask: 0 },
            Self::Global { .. } | Self::Tag(_) | Self::All(_) => return None,
            Self::InstructionSet(index) => Selection { index, mask: 0xfe0 },
            Self::Invalidate(selection) => selection,
            Self::WriteTag { key, .. } | Self::WriteData { key, .. } => Selection {
                index: u32::from(key),
                mask: 0xfe0,
            },
        })
    }
}

/// 32 KiB monitor configuration. Some revisions specify different
/// selectors for the read, write and invalidate ports. Do not feed one
/// instruction's unmodified index to a different port.
struct Layout(u8);

impl Layout {
    fn key(&self, command: IcacheCommand, index: u32) -> u16 {
        use IcacheCommand::*;
        let (sets, ways) = match self.0 {
            0x65 if command == ReadData => (0x0fe0, 3),
            0x66 if matches!(command, ReadData | WriteData) => (0x03e0, 3),
            0x65 | 0x66 | 0x69 => (0x1fe0, 3),
            0x67 | 0x68 if command == ReadTag => (0x1fe0, 1),
            _ => (0x3fe0, 1),
        };
        (index as u16) & (sets | ways)
    }

    fn invalidate(&self, index: u32) -> Selection {
        let (index, mask) = match self.0 {
            0x65 | 0x69 => (index, 0x1fe0),
            0x66 => (index >> 1, 0x1fe0),
            0x67 | 0x68 => (index, 0x3fc0),
            _ => (index, 0x3fe0),
        };
        Selection { index, mask }
    }

    fn tag(&self, value: u32) -> u32 {
        // V62 and V69 include G, ASID and VA[31:12]. At this geometry
        // VA[11] in the V69 read port is hardwired to zero.
        let payload = match self.0 {
            0x65 => (value & 0x007f_ffff) << 9,
            0x66..=0x68 => (value & 0x001f_ffff) << 10,
            _ => (value & 0x0fff_ffff) << 4,
        };
        payload | ((value >> 30) & 1) << 1 | (value >> 31)
    }
}

impl Array {
    pub fn maintained(lines: Vec<Line>) -> Self {
        Self {
            lines,
            origins: Vec::new(),
            version: Version::next(),
        }
    }

    pub fn present(&self) -> bool {
        !self.lines.is_empty()
    }

    fn get(&self, key: u16) -> Option<&Line> {
        self.lines
            .binary_search_by_key(&key, |l| l.key)
            .ok()
            .map(|pos| &self.lines[pos])
    }

    fn update(&mut self, key: u16, write: impl FnOnce(&mut Line)) {
        let pos = match self.lines.binary_search_by_key(&key, |l| l.key) {
            Ok(pos) => pos,
            Err(pos) => {
                self.lines.insert(
                    pos,
                    Line {
                        key,
                        ..Default::default()
                    },
                );
                pos
            }
        };
        write(&mut self.lines[pos]);
        if !self.lines[pos].occupied() {
            self.lines.remove(pos);
        }
        self.version = Version::next();
    }

    fn invalidate(&mut self, set: Selection) {
        self.origins.retain(|(key, _)| !set.matches((*key).into()));
        self.lines.retain_mut(|line| {
            if set.matches(line.key.into()) {
                line.tag &= !VALID;
            }
            line.occupied()
        });
        self.version = Version::next();
    }

    pub(super) fn valid(&self, revision: u8) -> bool {
        let layout = Layout(revision);
        let tag_mask = layout.tag(u32::MAX);
        // Reject duplicate and out-of-order array locations. There are
        // at most 32 KiB / 32 B = 1024 physically distinct lines.
        self.lines.len() <= 1024
            && self.lines.windows(2).all(|pair| pair[0].key < pair[1].key)
            && self.lines.iter().all(|l| {
                l.occupied()
                    && l.key == layout.key(IcacheCommand::WriteTag, l.key.into())
                    && l.tag & !tag_mask == 0
            })
            && self.valid_origins(&layout)
    }
}

impl Hardware {
    pub fn supports_icache(&self, command: IcacheCommand) -> bool {
        command != IcacheCommand::WriteData || (self.get(29) as u8) >= 0x66
    }

    pub fn request_icache(
        &self,
        command: IcacheCommand,
        index: u32,
        value: u32,
    ) -> (u32, Option<Change>) {
        use IcacheCommand::*;
        let layout = Layout(self.get(29) as u8);
        let key = layout.key(command, index);
        let word = ((index >> 2) & 7) as u8;
        let change = match command {
            ReadTag => return (self.icache.get(key).map_or(0, |l| l.tag), None),
            ReadData => {
                return (
                    self.icache
                        .get(key)
                        .map_or(0, |l| l.data[usize::from(word)]),
                    None,
                );
            }
            WriteTag => Change::WriteTag {
                key,
                tag: layout.tag(value),
            },
            WriteData => Change::WriteData { key, word, value },
            InvalidateIndex => Change::Invalidate(layout.invalidate(index)),
        };
        (0, Some(change))
    }

    pub fn publish_cache(&mut self, change: Change) {
        use crate::decode::TagArray;
        match change {
            Change::Global {
                command,
                mask,
                compare,
            } => self.tags.global(command, mask, compare),
            Change::Tag(write) => self.tags.publish(write),
            Change::All(Cache::Data) => self.tags.kill(TagArray::Data),
            Change::All(Cache::Unified) => self.tags.kill(TagArray::L2),
            Change::WriteTag { key, tag } => {
                self.icache.remove_origin(key);
                self.icache.update(key, |l| l.tag = tag);
            }
            Change::WriteData { key, word, value } => self
                .icache
                .update(key, |l| l.data[usize::from(word)] = value),
            _ => {
                if let Some(set) = change.selection() {
                    self.icache.invalidate(set);
                }
            }
        }
    }
}
