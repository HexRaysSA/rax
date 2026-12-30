//! What the system around the recorded instructions does: which process and
//! address space they belong to, and what is loaded there.
//!
//! These are events with codes from [`FIRST_OPTIONAL`] on. They do not change
//! how a chunk is read. The state that they describe holds from their position
//! until another event changes it, also in the chunks that follow and in lanes
//! that separate from this one.

use crate::chunk::{Event, FIRST_OPTIONAL};
use crate::image::Format;
use crate::wire::{Cursor, FormatError, Result, put_varint};

/// Codes of the events.
mod code {
    use super::FIRST_OPTIONAL;

    pub const PROCESS: u16 = FIRST_OPTIONAL;
    pub const LOADED: u16 = FIRST_OPTIONAL + 3;
    pub const UNLOADED: u16 = FIRST_OPTIONAL + 4;
    pub const MAPPED: u16 = FIRST_OPTIONAL + 5;
    pub const UNMAPPED: u16 = FIRST_OPTIONAL + 6;
    pub const PROTECTED: u16 = FIRST_OPTIONAL + 7;
}

/// What can be done with mapped memory.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct Access(pub u8);

impl Access {
    pub const READ: Self = Self(1);
    pub const WRITE: Self = Self(2);
    pub const EXECUTE: Self = Self(4);
    /// Other processes can see what is written.
    pub const SHARED: Self = Self(8);
    const ALL: u64 = 15;

    pub fn contains(self, other: Self) -> bool {
        self.0 & other.0 == other.0
    }

    #[must_use]
    pub fn with(self, other: Self) -> Self {
        Self(self.0 | other.0)
    }
}

/// An image that is loaded in the current address space.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Module {
    /// No other module of the lane has this number, not even the same image
    /// that is loaded again.
    pub number: u64,
    /// Address of the first byte.
    pub base: u64,
    /// Bytes from the first to the last one. Parts of the range can belong to
    /// something else.
    pub size: u64,
    /// Address of the first byte for which the image was linked.
    pub preferred: u64,
    /// Whether this is the program that the process runs.
    pub is_program: bool,
    pub format: Format,
    /// See [`crate::image::Image::identity`].
    pub identity: Vec<u8>,
    /// SHA-256 of the file.
    pub digest: Option<[u8; 32]>,
    pub path: String,
}

/// Memory that was mapped into the current address space, instead of what was
/// there before.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Mapping {
    pub address: u64,
    pub length: u64,
    pub access: Access,
    /// Position of the first byte in the file that is mapped.
    pub offset: Option<u64>,
    /// Path of the file, or the purpose of the memory. Empty if it has none.
    pub name: String,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum SystemEvent {
    /// The instructions that follow belong to this process and this address
    /// space of an emulated operating system. No other address space of the
    /// lane has the same number, not even a later one of the same process.
    Process {
        process: u64,
        space: u64,
    },
    Loaded(Module),
    Unloaded {
        module: u64,
    },
    Mapped(Mapping),
    Unmapped {
        address: u64,
        length: u64,
    },
    /// Mapped memory can be used in another way.
    Protected {
        address: u64,
        length: u64,
        access: Access,
    },
}

impl SystemEvent {
    pub fn code(&self) -> u16 {
        match self {
            Self::Process { .. } => code::PROCESS,
            Self::Loaded(_) => code::LOADED,
            Self::Unloaded { .. } => code::UNLOADED,
            Self::Mapped(_) => code::MAPPED,
            Self::Unmapped { .. } => code::UNMAPPED,
            Self::Protected { .. } => code::PROTECTED,
        }
    }

    /// The event as a chunk stores it.
    pub fn encode(&self) -> Event {
        let mut payload = Vec::new();
        let mut put = |numbers: &[u64]| {
            for number in numbers {
                put_varint(&mut payload, *number);
            }
        };
        match self {
            Self::Process { process, space } => put(&[*process, *space]),
            Self::Loaded(module) => {
                put(&[module.number, module.base, module.size, module.preferred]);
                put(&[module.is_program.into(), module.format as u64]);
                put_bytes(&mut payload, &module.identity);
                let digest = module.digest.as_ref();
                put_bytes(&mut payload, digest.map_or(&[], |digest| &digest[..]));
                put_bytes(&mut payload, module.path.as_bytes());
            }
            Self::Unloaded { module } => put(&[*module]),
            Self::Mapped(mapping) => {
                put(&[mapping.address, mapping.length, mapping.access.0.into()]);
                match mapping.offset {
                    Some(offset) => put(&[1, offset]),
                    None => put(&[0]),
                }
                put_bytes(&mut payload, mapping.name.as_bytes());
            }
            Self::Unmapped { address, length } => put(&[*address, *length]),
            Self::Protected {
                address,
                length,
                access,
            } => put(&[*address, *length, access.0.into()]),
        }
        Event::Other {
            code: self.code(),
            payload,
        }
    }

    /// Reads an event, or returns `None` if its code is not known here. Later
    /// versions of the format can add fields, which are skipped.
    pub fn decode(code: u16, payload: &[u8]) -> Result<Option<Self>> {
        let mut cursor = Cursor::new(payload);
        let cursor = &mut cursor;
        Ok(Some(match code {
            code::PROCESS => Self::Process {
                process: cursor.varint()?,
                space: cursor.varint()?,
            },
            code::LOADED => Self::Loaded(Module {
                number: cursor.varint()?,
                base: cursor.varint()?,
                size: cursor.varint()?,
                preferred: cursor.varint()?,
                is_program: cursor.varint()? & 1 != 0,
                format: Format::of(cursor.varint()?),
                identity: bytes(cursor)?.to_vec(),
                digest: match bytes(cursor)? {
                    [] => None,
                    digest => Some(
                        digest
                            .try_into()
                            .map_err(|_| FormatError::Invalid("digest of a module"))?,
                    ),
                },
                path: text(cursor)?,
            }),
            code::UNLOADED => Self::Unloaded {
                module: cursor.varint()?,
            },
            code::MAPPED => Self::Mapped(Mapping {
                address: cursor.varint()?,
                length: cursor.varint()?,
                access: access(cursor)?,
                offset: optional(cursor)?,
                name: text(cursor)?,
            }),
            code::UNMAPPED => Self::Unmapped {
                address: cursor.varint()?,
                length: cursor.varint()?,
            },
            code::PROTECTED => Self::Protected {
                address: cursor.varint()?,
                length: cursor.varint()?,
                access: access(cursor)?,
            },
            _ => return Ok(None),
        }))
    }
}

fn put_bytes(out: &mut Vec<u8>, bytes: &[u8]) {
    put_varint(out, bytes.len() as u64);
    out.extend_from_slice(bytes);
}

fn bytes<'a>(cursor: &mut Cursor<'a>) -> Result<&'a [u8]> {
    let length = cursor.count(1)?;
    cursor.take(length)
}

fn text(cursor: &mut Cursor<'_>) -> Result<String> {
    let bytes = bytes(cursor)?.to_vec();
    String::from_utf8(bytes).map_err(|_| FormatError::Invalid("text that is not UTF-8"))
}

fn access(cursor: &mut Cursor<'_>) -> Result<Access> {
    Ok(Access((cursor.varint()? & Access::ALL) as u8))
}

fn optional(cursor: &mut Cursor<'_>) -> Result<Option<u64>> {
    match cursor.varint()? {
        0 => Ok(None),
        1 => cursor.varint().map(Some),
        _ => Err(FormatError::Invalid("optional number")),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn events() -> Vec<SystemEvent> {
        let module = Module {
            number: 3,
            base: 0x7fff_0000_0000,
            size: 0x20_0000,
            preferred: 0,
            is_program: true,
            format: Format::Elf,
            identity: vec![1, 2, 3],
            digest: Some([7; 32]),
            path: "/lib/größe.so".into(),
        };
        let mapping = Mapping {
            address: 0x1000,
            length: 0x2000,
            access: Access::READ.with(Access::SHARED),
            offset: Some(0x3000),
            name: "[heap]".into(),
        };
        vec![
            SystemEvent::Process {
                process: 5,
                space: u64::MAX,
            },
            SystemEvent::Loaded(Module {
                digest: None,
                is_program: false,
                ..module.clone()
            }),
            SystemEvent::Loaded(module),
            SystemEvent::Unloaded { module: 9 },
            SystemEvent::Mapped(Mapping::default()),
            SystemEvent::Mapped(mapping),
            SystemEvent::Unmapped {
                address: 0x1000,
                length: 1,
            },
            SystemEvent::Protected {
                address: 0,
                length: 0x1000,
                access: Access::EXECUTE,
            },
        ]
    }

    #[test]
    fn system_events_round_trip() {
        for event in events() {
            let Event::Other { code, mut payload } = event.encode() else {
                panic!("a system event has a code of its own");
            };
            assert_eq!(code, event.code());
            assert_eq!(SystemEvent::decode(code, &payload), Ok(Some(event.clone())));
            for length in 0..payload.len() {
                assert!(SystemEvent::decode(code, &payload[..length]).is_err());
            }
            // Later versions can have more to say.
            payload.push(1);
            assert_eq!(SystemEvent::decode(code, &payload), Ok(Some(event)));
        }
        assert_eq!(SystemEvent::decode(u16::MAX, &[1]), Ok(None));
    }

    #[test]
    fn damaged_events_are_errors() {
        // A digest of one byte, and text that is not UTF-8.
        let decode = |payload: &[u8]| SystemEvent::decode(code::LOADED, payload);
        assert!(decode(&[0, 0, 0, 0, 0, 1, 0, 1, 9, 0]).is_err());
        assert!(decode(&[0, 0, 0, 0, 0, 1, 0, 0, 1, 0xff]).is_err());
        let formats = decode(&[0, 0, 0, 0, 0, 99, 0, 0, 0]).unwrap();
        let Some(SystemEvent::Loaded(module)) = formats else {
            panic!("{formats:?}");
        };
        assert_eq!(module.format, Format::Unknown);
    }
}
