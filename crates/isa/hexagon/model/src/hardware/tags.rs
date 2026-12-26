//! Diagnostic and indexed maintenance ports for the data and unified caches.
//! V68 PRM Data cache maintenance monitor instructions, L2 cache operations
//! by index and L2 tag read/write. See also V69 PRM pp.315, 328 and 332.
use super::{Hardware, icache::Change, version::Version};
use crate::decode::{L2GlobalCommand, TagAction, TagArray, TagCommand};
use serde::{Deserialize, Serialize};

const D_STATE: u32 = 3 << 29;
const L2_STATE: u32 = 7;
const L2_LOCK: u32 = 1 << 4;
const L2_RESERVE: u32 = 1 << 3;
const L2_ADDRESS: u32 = 0x1fff_ff00;
const L2_SETS: u32 = 1024;
const L2_WAYS: u32 = 8;

/// The board has a write-through data path. These rows hold the state
/// exposed by the diagnostic ports, never independent copies of guest RAM.
/// O(log n) reads and O(n) inserts, bounded by the implemented geometry.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct Tags {
    data: Vec<(u16, u32)>,
    l2: Vec<(u16, u32)>,
    #[serde(skip, default = "Version::next")]
    pub(super) version: Version,
}

#[derive(Clone, Copy)]
pub struct TagWrite {
    array: TagArray,
    key: u16,
    value: u32,
}

fn capacity(array: TagArray, revision: u8) -> u32 {
    match array {
        TagArray::Data if revision < 0x66 => 128 * 8,
        TagArray::Data => 64 * 4,
        TagArray::L2 => L2_SETS * L2_WAYS,
    }
}

fn key(command: TagCommand, revision: u8, index: u32) -> Option<u16> {
    let n = match command.array {
        TagArray::Data if revision < 0x66 => ((index >> 5) & 0x7f) * 8 + (index & 7),
        TagArray::Data => ((index >> 5) & 0x3f) * 4 + (index & 3),
        TagArray::L2 => {
            // Tag ports consume all of Rs, unlike maintenance commands.
            // Nonexistent sets and ways are undefined. Ignore the write
            // and return zero instead of aliasing an implemented line.
            if (command.reads_array() || command.has_input())
                && (index >> 8 >= L2_SETS || index & 255 >= L2_WAYS)
            {
                return None;
            }
            ((index >> 8) & (L2_SETS - 1)) * L2_WAYS + (index & (L2_WAYS - 1))
        }
    };
    Some(n as u16)
}

fn port_value(array: TagArray, revision: u8, value: u32) -> u32 {
    match array {
        TagArray::Data => {
            let tag = value & 0x00ff_ffff;
            let state = value & D_STATE;
            // V62 and V65 expose both clean encodings. Later WT parts
            // have no dirty state. V68/69 explicitly map 11 to 01.
            tag | if revision >= 0x66 && state == D_STATE {
                1 << 29
            } else {
                state
            }
        }
        // A1,A0, PA[35:15], lock, reserve, state. Bits 29 and 7:5
        // are outside the L2 tag read/write port.
        TagArray::L2 => value & 0xdfff_ff1f,
    }
}

fn clean_l2(value: u32) -> u32 {
    if value & L2_STATE == 6 {
        (value & !L2_STATE) | 4
    } else {
        value
    }
}

fn invalidated(array: TagArray, value: u32) -> u32 {
    value
        & !match array {
            TagArray::Data => D_STATE,
            TagArray::L2 => L2_STATE,
        }
}

impl Tags {
    pub fn present(&self) -> bool {
        !self.data.is_empty() || !self.l2.is_empty()
    }

    fn rows(&self, array: TagArray) -> &[(u16, u32)] {
        match array {
            TagArray::Data => &self.data,
            TagArray::L2 => &self.l2,
        }
    }
    fn rows_mut(&mut self, array: TagArray) -> &mut Vec<(u16, u32)> {
        self.version = Version::next();
        match array {
            TagArray::Data => &mut self.data,
            TagArray::L2 => &mut self.l2,
        }
    }

    pub(super) fn valid(&self, revision: u8) -> bool {
        [TagArray::Data, TagArray::L2].into_iter().all(|array| {
            let rows = self.rows(array);
            let limit = capacity(array, revision);
            rows.len() <= limit as usize
                && rows.windows(2).all(|p| p[0].0 < p[1].0)
                && rows.iter().all(|&(key, value)| {
                    u32::from(key) < limit
                        && value != 0
                        && port_value(array, revision, value) == value
                })
        })
    }

    pub(super) fn publish(&mut self, write: TagWrite) {
        let TagWrite { array, key, value } = write;
        let rows = self.rows_mut(array);
        match rows.binary_search_by_key(&key, |row| row.0) {
            Ok(i) if value == 0 => {
                rows.remove(i);
            }
            Ok(i) => rows[i].1 = value,
            Err(i) if value != 0 => rows.insert(i, (key, value)),
            Err(_) => {}
        }
    }

    /// V69 PRM pp.329-332. Only PA[35:15] comes from the tag.
    /// Each set step covers 128 bytes, so set[7:5] supplies PA[14:12].
    /// O(populated lines), constant auxiliary space. A missing row is
    /// unchanged by every global operation.
    pub(super) fn global(&mut self, command: L2GlobalCommand, mask: u32, compare: u32) {
        self.rows_mut(TagArray::L2).retain_mut(|(key, value)| {
            let set = u32::from(*key) / L2_WAYS;
            let ppn = ((*value >> 8) & 0x1f_ffff) << 3 | (set >> 5) & 7;
            if ppn & mask == compare {
                *value = match command {
                    L2GlobalCommand::Unlock => *value & !L2_LOCK,
                    L2GlobalCommand::Clean => clean_l2(*value),
                    L2GlobalCommand::CleanInvalidate => invalidated(TagArray::L2, *value),
                };
            }
            *value != 0
        });
    }

    pub(super) fn kill(&mut self, array: TagArray) {
        self.rows_mut(array).retain_mut(|(_, value)| {
            *value = invalidated(array, *value);
            *value != 0
        });
    }
}

impl Hardware {
    /// V69 PRM p.331. Probe all ways before claiming a victim. A hit
    /// succeeds even when the remaining ways are unavailable. The board
    /// has coherent backing so a fill changes only the diagnostic row.
    pub fn l2_address(&self, physical: u64, lock: bool) -> (u8, Option<Change>) {
        let set = ((physical >> 7) as u32) & (L2_SETS - 1);
        let tag = ((physical >> 15) as u32) << 8;
        let first = (set * L2_WAYS) as u16;
        let rows = &self.tags.l2;
        let mut i = rows.partition_point(|row| row.0 < first);
        let mut invalid = None;
        let mut replaceable = None;
        let update = |key, value| {
            Some(Change::Tag(TagWrite {
                array: TagArray::L2,
                key,
                value,
            }))
        };
        for key in first..first + L2_WAYS as u16 {
            let value = if let Some(&(_, value)) = rows.get(i).filter(|row| row.0 == key) {
                i += 1;
                value
            } else {
                0
            };
            let state = value & L2_STATE;
            if matches!(state, 4 | 6) && (value & L2_ADDRESS) == tag {
                let next = if lock {
                    value | L2_LOCK
                } else {
                    value & !L2_LOCK
                };
                return (0xff, update(key, next));
            }
            if value & (L2_LOCK | L2_RESERVE) == 0 {
                if state == 0 {
                    invalid.get_or_insert(key);
                } else if matches!(state, 4 | 6) {
                    replaceable.get_or_insert(key);
                }
            }
        }
        if lock && let Some(key) = invalid.or(replaceable) {
            return (0xff, update(key, tag | L2_LOCK | 4));
        }
        (0, None)
    }

    pub fn request_tag(
        &self,
        command: TagCommand,
        index: u32,
        value: u32,
    ) -> (u32, Option<Change>) {
        use TagAction::*;
        let revision = self.get(29) as u8;
        let array = command.array;
        let Some(key) = key(command, revision, index) else {
            return (0, None);
        };
        let rows = self.tags.rows(array);
        let old = rows
            .binary_search_by_key(&key, |row| row.0)
            .map_or(0, |i| rows[i].1);
        let next = match command.action {
            Read => return (old, None),
            Write => port_value(array, revision, value),
            Clean if array == TagArray::L2 => clean_l2(old),
            Clean => old,
            Invalidate | CleanInvalidate => invalidated(array, old),
        };
        (
            0,
            Some(Change::Tag(TagWrite {
                array,
                key,
                value: next,
            })),
        )
    }
}
