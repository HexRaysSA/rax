//! What happens between or around recorded instructions.

use crate::wire::{Cursor, FormatError, Result, put_varint};

/// Codes below this change how a chunk is read. A reader must know them all.
pub const FIRST_OPTIONAL: u16 = 64;

/// How an instruction ended when it did not simply retire.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum Outcome {
    /// A fault prevented the instruction.
    Faulted = 1,
    /// Some of the effects happened before a fault.
    Partial = 2,
    /// The operating-system layer carried out the instruction.
    Emulated = 3,
    /// The effects were undone and the instruction runs again.
    Rewound = 4,
}

impl Outcome {
    /// Whether the guest went on after the instruction.
    pub fn has_retired(self) -> bool {
        self == Self::Emulated
    }
}

/// The numbers of contexts are below this.
pub const CONTEXTS: u64 = 1 << 63;

/// Stands for contexts that the source of a recording did not tell apart.
/// Consecutive instructions need not belong together.
pub const UNKNOWN_CONTEXT: u64 = CONTEXTS - 1;

pub(super) fn read_context(cursor: &mut Cursor<'_>) -> Result<u64> {
    let context = cursor.varint()?;
    match context < CONTEXTS {
        true => Ok(context),
        false => Err(FormatError::Invalid("context")),
    }
}

/// Applies before the instruction at its position. Transfers (see
/// [`Event::is_transfer`]) and [`Event::Outcome`] describe that instruction
/// itself; transfers follow all other events of the same position.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Event {
    /// Another context continues.
    Switch {
        /// Below [`CONTEXTS`].
        context: u64,
    },
    /// Register cells changed outside the recorded instructions.
    Registers(Vec<(u16, u64)>),
    /// Memory changed outside the recorded instructions.
    Memory {
        address: u64,
        bytes: Vec<u8>,
    },
    /// Memory changed, but the new contents were not observed.
    MemoryUnknown {
        address: u64,
        length: u64,
    },
    /// An access that is too large, or one of too many, for a form.
    Transfer {
        write: bool,
        address: u64,
        bytes: Vec<u8>,
    },
    /// A read that returned what the chunk already knew.
    KnownTransfer {
        address: u64,
        length: u64,
    },
    /// An access, or a part of one, whose contents were not observed.
    UnknownTransfer {
        write: bool,
        address: u64,
        length: u64,
    },
    /// Another recording window begins. Memory is unknown again.
    Window {
        number: u64,
    },
    /// Execution inside a window that was left out. Memory is unknown again.
    Gap {
        /// Number of instructions, where the recorder has counted them.
        instructions: Option<u64>,
    },
    Outcome(Outcome),
    /// An event without influence on registers and memory.
    Other {
        code: u16,
        payload: Vec<u8>,
    },
}

impl Event {
    /// Whether this is an access of the instruction at its position.
    pub fn is_transfer(&self) -> bool {
        matches!(
            self,
            Self::Transfer { .. } | Self::KnownTransfer { .. } | Self::UnknownTransfer { .. }
        )
    }

    /// The code of the event in a chunk.
    pub fn code(&self) -> u16 {
        match self {
            Self::Switch { .. } => 1,
            Self::Registers(_) => 2,
            Self::Memory { .. } => 3,
            Self::MemoryUnknown { .. } => 4,
            Self::Transfer { write, .. } => 5 + u16::from(*write),
            Self::KnownTransfer { .. } => 7,
            Self::Window { .. } => 8,
            Self::Outcome(_) => 9,
            Self::Gap { .. } => 10,
            Self::UnknownTransfer { write, .. } => 11 + u16::from(*write),
            Self::Other { code, .. } => *code,
        }
    }

    /// Appends the payload.
    pub(super) fn encode(&self, out: &mut Vec<u8>) {
        match self {
            Self::Switch { context } => put_varint(out, *context),
            Self::Registers(cells) => {
                for (cell, value) in cells {
                    put_varint(out, u64::from(*cell));
                    out.extend_from_slice(&value.to_le_bytes());
                }
            }
            Self::Memory { address, bytes } | Self::Transfer { address, bytes, .. } => {
                put_varint(out, *address);
                out.extend_from_slice(bytes);
            }
            Self::MemoryUnknown { address, length }
            | Self::KnownTransfer { address, length }
            | Self::UnknownTransfer {
                address, length, ..
            } => {
                put_varint(out, *address);
                put_varint(out, *length);
            }
            Self::Window { number } => put_varint(out, *number),
            Self::Outcome(outcome) => out.push(*outcome as u8),
            Self::Gap { instructions } => {
                if let Some(instructions) = instructions {
                    put_varint(out, *instructions);
                }
            }
            Self::Other { payload, .. } => out.extend_from_slice(payload),
        }
    }

    pub(super) fn decode(code: u16, payload: &[u8], cells: usize) -> Result<Self> {
        let mut cursor = Cursor::new(payload);
        let event = match code {
            1 => Self::Switch {
                context: read_context(&mut cursor)?,
            },
            2 => {
                let mut changes = Vec::new();
                while !cursor.is_empty() {
                    let cell = cursor.below(cells, "register cell")? as u16;
                    changes.push((cell, cursor.u64()?));
                }
                Self::Registers(changes)
            }
            3 | 5 | 6 => {
                let address = cursor.varint()?;
                let bytes = cursor.take(cursor.remaining())?.to_vec();
                match code {
                    3 => Self::Memory { address, bytes },
                    _ => Self::Transfer {
                        write: code == 6,
                        address,
                        bytes,
                    },
                }
            }
            4 | 7 | 11 | 12 => {
                let address = cursor.varint()?;
                let length = cursor.varint()?;
                match code {
                    4 => Self::MemoryUnknown { address, length },
                    7 => Self::KnownTransfer { address, length },
                    _ => Self::UnknownTransfer {
                        write: code == 12,
                        address,
                        length,
                    },
                }
            }
            8 => Self::Window {
                number: cursor.varint()?,
            },
            9 => Self::Outcome(match cursor.u8()? {
                1 => Outcome::Faulted,
                2 => Outcome::Partial,
                3 => Outcome::Emulated,
                4 => Outcome::Rewound,
                _ => return Err(FormatError::Invalid("outcome of an instruction")),
            }),
            10 => Self::Gap {
                instructions: match cursor.is_empty() {
                    true => None,
                    false => Some(cursor.varint()?),
                },
            },
            FIRST_OPTIONAL.. => Self::Other {
                code,
                payload: cursor.take(cursor.remaining())?.to_vec(),
            },
            _ => return Err(FormatError::Unsupported(format!("event {code}"))),
        };
        cursor.finish()?;
        Ok(event)
    }

    /// Approximate bytes that the event occupies in memory.
    pub(super) fn weight(&self) -> usize {
        32 + match self {
            Self::Registers(cells) => cells.len() * 16,
            Self::Memory { bytes, .. } | Self::Transfer { bytes, .. } => bytes.len(),
            Self::Other { payload, .. } => payload.len(),
            _ => 0,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn events_round_trip() {
        let bytes = vec![1, 2, 3];
        let events = [
            Event::Switch {
                context: CONTEXTS - 1,
            },
            Event::Registers(vec![(0, u64::MAX), (7, 0)]),
            Event::Memory {
                address: u64::MAX,
                bytes: bytes.clone(),
            },
            Event::MemoryUnknown {
                address: 5,
                length: u64::MAX,
            },
            Event::Transfer {
                write: false,
                address: 9,
                bytes: Vec::new(),
            },
            Event::Transfer {
                write: true,
                address: 9,
                bytes: bytes.clone(),
            },
            Event::KnownTransfer {
                address: 1,
                length: 2,
            },
            Event::UnknownTransfer {
                write: false,
                address: u64::MAX,
                length: 0,
            },
            Event::UnknownTransfer {
                write: true,
                address: 1,
                length: 2,
            },
            Event::Window { number: 3 },
            Event::Gap { instructions: None },
            Event::Gap {
                instructions: Some(0),
            },
            Event::Outcome(Outcome::Rewound),
            Event::Other {
                code: FIRST_OPTIONAL + 5,
                payload: bytes,
            },
        ];
        for event in events {
            let mut payload = Vec::new();
            event.encode(&mut payload);
            assert_eq!(Event::decode(event.code(), &payload, 8), Ok(event));
        }
    }

    #[test]
    fn unknown_events_that_matter_are_rejected() {
        let error = Event::decode(FIRST_OPTIONAL - 1, &[], 8);
        assert!(matches!(error, Err(FormatError::Unsupported(_))));
        assert!(Event::decode(2, &[8, 0, 0, 0, 0, 0, 0, 0, 0], 8).is_err());
    }
}
