//! What the system around the recorded instructions does: which process and
//! address space they belong to, what is loaded there, and what happens between
//! two instructions.
//!
//! These are events with codes from [`FIRST_OPTIONAL`] on. They do not change
//! how a chunk is read. A process, its modules and its mappings, and the
//! privilege, the translation tables and the known pages of a CPU, are a state:
//! they hold from the position of an event until another one changes them, also in
//! the chunks that follow and in lanes that separate from this one.

use crate::chunk::{Event, FIRST_OPTIONAL};
use crate::image::Format;
use crate::wire::{Cursor, FormatError, Result, put_varint};
use rax_core::attempt::Frame;
pub use rax_core::attempt::{Change, PAGE_BITS, Reach, Tables};

/// Codes of the events.
pub mod code {
    use super::FIRST_OPTIONAL;

    pub const PROCESS: u16 = FIRST_OPTIONAL;
    pub const SPACE: u16 = FIRST_OPTIONAL + 1;
    pub const PRIVILEGE: u16 = FIRST_OPTIONAL + 2;
    pub const LOADED: u16 = FIRST_OPTIONAL + 3;
    pub const UNLOADED: u16 = FIRST_OPTIONAL + 4;
    pub const MAPPED: u16 = FIRST_OPTIONAL + 5;
    pub const UNMAPPED: u16 = FIRST_OPTIONAL + 6;
    pub const PROTECTED: u16 = FIRST_OPTIONAL + 7;
    pub const CALLED: u16 = FIRST_OPTIONAL + 8;
    pub const RETURNED: u16 = FIRST_OPTIONAL + 9;
    pub const EXCEPTION: u16 = FIRST_OPTIONAL + 10;
    pub const RESUMED: u16 = FIRST_OPTIONAL + 11;
    pub const THREAD: u16 = FIRST_OPTIONAL + 12;
    pub const ENDED: u16 = FIRST_OPTIONAL + 13;
    pub const CPU: u16 = FIRST_OPTIONAL + 14;
    pub const TRANSLATED: u16 = FIRST_OPTIONAL + 15;
    pub const STORED: u16 = FIRST_OPTIONAL + 16;
    pub const CONTENTS: u16 = FIRST_OPTIONAL + 17;
    pub const REGISTERS: u16 = FIRST_OPTIONAL + 18;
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
#[derive(Clone, Debug, Default, PartialEq, Eq)]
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
    /// Whether this is the program that the process runs, or the image that was
    /// named for a machine.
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

/// A call of something that the emulator does itself instead of running guest
/// instructions: the operating system, or a function of a library that it
/// provides.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Call {
    pub context: u64,
    /// `None` for a function of a library.
    pub number: Option<u64>,
    /// Empty if there is no name for the number.
    pub name: String,
    /// The registers for arguments, or as many of them as the call uses.
    pub arguments: Vec<u64>,
}

/// The end of a call.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Return {
    pub context: u64,
    /// That of the call, if it is known. A forked process does not have the event
    /// of the call.
    pub number: Option<u64>,
    /// The result as the program finds it.
    pub value: u64,
    /// Whether the value is known to be an error.
    pub has_failed: bool,
}

/// Why a context continued somewhere else.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Cause {
    /// One that this version does not know.
    #[default]
    Unknown = 0,
    /// The last instruction of the context raised an exception.
    Instruction = 1,
    /// A device or another CPU interrupted it.
    Interrupt = 2,
    /// The operating system called a signal handler.
    Signal = 3,
    /// The last call of the context raised an exception.
    Call = 4,
}

impl Cause {
    fn of(number: u64) -> Self {
        match number {
            1 => Self::Instruction,
            2 => Self::Interrupt,
            3 => Self::Signal,
            4 => Self::Call,
            _ => Self::Unknown,
        }
    }
}

/// A context was interrupted and continues with a handler, if there is one.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Exception {
    pub context: u64,
    pub cause: Cause,
    /// Vector, cause, status or signal.
    pub number: u64,
    /// Can be empty.
    pub name: String,
    /// More about the reason: error code, syndrome or the code of a signal.
    pub detail: u64,
    /// The address whose access failed.
    pub address: Option<u64>,
    /// Where the context was interrupted.
    pub source: u64,
}

/// A thread or a process has come to its end.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum End {
    /// It ended with this status.
    Exited(u64),
    /// This signal or exception ended it.
    Killed(u64),
}

/// Where a virtual page is.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct Page {
    /// The physical address without its lowest [`PAGE_BITS`] bits.
    pub frame: u64,
    /// Whether something else than memory answers there, for example a device.
    pub is_device: bool,
}

impl Page {
    pub(crate) fn of(frame: Frame) -> Self {
        Self {
            frame: frame.number,
            is_device: frame.is_device,
        }
    }
}

/// What was stored in physical memory.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Stored {
    Bytes(Vec<u8>),
    /// This many bytes, whose contents are not known.
    Unknown(u64),
}

/// Where the recording has [contents of memory](crate::file::contents).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct Kept {
    /// The lane that has written them, which can be an origin of this one.
    pub lane: u32,
    /// Bytes before them among the contents of that lane.
    pub offset: u64,
}

/// A register that the instructions of a program do not see.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct SystemRegister {
    /// The name that the manual of the processor uses, in lower case.
    pub name: String,
    /// The contents, lowest byte first. Their number is the width.
    pub bytes: Vec<u8>,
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
    /// The CPU of a machine reads the instructions that follow through these
    /// tables, or without translation. An operating system can use the same
    /// tables for several processes, and later for another one.
    Space(Option<Tables>),
    /// The instructions that follow have this privilege, see
    /// [`Domain::privilege`](rax_core::attempt::Domain::privilege).
    Privilege {
        level: u64,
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
    /// The last instruction of a context has called the system.
    Called(Call),
    /// The context goes on after its call.
    Returned(Return),
    Exception(Exception),
    /// The handler of the last exception of the context is done, and the
    /// context goes on where it was interrupted, unless the handler has changed
    /// that.
    Resumed {
        context: u64,
    },
    ThreadStarted {
        context: u64,
    },
    ThreadEnded {
        context: u64,
        end: End,
    },
    /// The process has ended with all its threads.
    ProcessEnded {
        process: u64,
        end: End,
    },
    /// The machine has done something with one of its CPUs.
    Cpu {
        number: u64,
        change: Change,
    },
    /// The tables of the CPU put a virtual page somewhere else than before, or
    /// nowhere.
    Translated {
        /// The virtual address without its lowest [`PAGE_BITS`] bits.
        number: u64,
        reach: Reach,
        page: Option<Page>,
    },
    /// Something else than an instruction has changed physical memory: a device,
    /// the CPU while it delivers an exception, or when it sets a status bit in its
    /// tables.
    Stored {
        address: u64,
        stored: Stored,
    },
    /// The memory has these contents here. This is no change, but it can tell
    /// what nothing else has told yet. The address is physical if the recording
    /// has [`Capabilities::TRANSLATIONS`](crate::file::Capabilities::TRANSLATIONS),
    /// and otherwise one of the current address space.
    Contents {
        address: u64,
        length: u64,
        /// All bytes are zero without a place.
        kept: Option<Kept>,
    },
    /// The system registers that a context has here.
    Registers {
        context: u64,
        registers: Vec<SystemRegister>,
    },
}

impl SystemEvent {
    pub fn code(&self) -> u16 {
        match self {
            Self::Process { .. } => code::PROCESS,
            Self::Space(_) => code::SPACE,
            Self::Privilege { .. } => code::PRIVILEGE,
            Self::Loaded(_) => code::LOADED,
            Self::Unloaded { .. } => code::UNLOADED,
            Self::Mapped(_) => code::MAPPED,
            Self::Unmapped { .. } => code::UNMAPPED,
            Self::Protected { .. } => code::PROTECTED,
            Self::Called(_) => code::CALLED,
            Self::Returned(_) => code::RETURNED,
            Self::Exception(_) => code::EXCEPTION,
            Self::Resumed { .. } => code::RESUMED,
            Self::ThreadStarted { .. } | Self::ThreadEnded { .. } => code::THREAD,
            Self::ProcessEnded { .. } => code::ENDED,
            Self::Cpu { .. } => code::CPU,
            Self::Translated { .. } => code::TRANSLATED,
            Self::Stored { .. } => code::STORED,
            Self::Contents { .. } => code::CONTENTS,
            Self::Registers { .. } => code::REGISTERS,
        }
    }

    /// The context to which something has happened, unless the event is about
    /// the whole process. The number of a CPU is its context.
    pub fn context(&self) -> Option<u64> {
        match self {
            Self::Called(call) => Some(call.context),
            Self::Returned(value) => Some(value.context),
            Self::Exception(exception) => Some(exception.context),
            Self::Resumed { context }
            | Self::ThreadStarted { context }
            | Self::ThreadEnded { context, .. }
            | Self::Registers { context, .. }
            | Self::Cpu {
                number: context, ..
            } => Some(*context),
            _ => None,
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
            Self::Space(None) => put(&[0]),
            Self::Space(Some(tables)) => put(&[1, tables.root, tables.upper, tables.tag]),
            Self::Privilege { level } => put(&[*level]),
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
                put_optional(&mut payload, mapping.offset);
                put_bytes(&mut payload, mapping.name.as_bytes());
            }
            Self::Unmapped { address, length } => put(&[*address, *length]),
            Self::Protected {
                address,
                length,
                access,
            } => put(&[*address, *length, access.0.into()]),
            Self::Called(call) => {
                put(&[call.context]);
                put_optional(&mut payload, call.number);
                put_bytes(&mut payload, call.name.as_bytes());
                put_varint(&mut payload, call.arguments.len() as u64);
                for argument in &call.arguments {
                    put_varint(&mut payload, *argument);
                }
            }
            Self::Returned(result) => {
                put(&[result.context]);
                put_optional(&mut payload, result.number);
                put_varint(&mut payload, result.has_failed.into());
                put_varint(&mut payload, result.value);
            }
            Self::Exception(exception) => {
                let cause = exception.cause as u64;
                put(&[exception.context, cause, exception.number, exception.detail]);
                put_optional(&mut payload, exception.address);
                put_varint(&mut payload, exception.source);
                put_bytes(&mut payload, exception.name.as_bytes());
            }
            Self::Resumed { context } => put(&[*context]),
            Self::ThreadStarted { context } => put(&[*context, STARTED]),
            Self::ThreadEnded { context, end } => put(&[*context, end.code(), end.status()]),
            Self::ProcessEnded { process, end } => put(&[*process, end.code(), end.status()]),
            Self::Cpu { number, change } => {
                let known = CHANGES.iter().find(|known| known.1 == *change);
                put(&[*number, known.map_or(0, |known| known.0)]);
            }
            Self::Translated {
                number,
                reach,
                page,
            } => {
                let flags = page.map_or(0, |page| MAPPED | u64::from(page.is_device) * DEVICE);
                put(&[*number, *reach as u64 | flags]);
                if let Some(page) = page {
                    put(&[page.frame]);
                }
            }
            Self::Stored { address, stored } => {
                let (length, bytes) = match stored {
                    Stored::Bytes(bytes) => (bytes.len() as u64, &bytes[..]),
                    Stored::Unknown(length) => (*length, &[][..]),
                };
                put(&[*address, length]);
                put_bytes(&mut payload, bytes);
            }
            Self::Contents {
                address,
                length,
                kept,
            } => {
                put(&[*address, *length]);
                match kept {
                    None => put(&[0]),
                    Some(kept) => put(&[u64::from(kept.lane) + 1, kept.offset]),
                }
            }
            Self::Registers { context, registers } => {
                put(&[*context, registers.len() as u64]);
                for register in registers {
                    put_bytes(&mut payload, register.name.as_bytes());
                    put_bytes(&mut payload, &register.bytes);
                }
            }
        }
        Event::Other {
            code: self.code(),
            payload,
        }
    }

    /// Reads an event, or returns `None` if its kind is not known here. Later
    /// versions of the format can add fields, which are skipped.
    pub fn decode(code: u16, payload: &[u8]) -> Result<Option<Self>> {
        let mut cursor = Cursor::new(payload);
        let cursor = &mut cursor;
        Ok(Some(match code {
            code::PROCESS => Self::Process {
                process: cursor.varint()?,
                space: cursor.varint()?,
            },
            code::SPACE => Self::Space(match cursor.varint()? {
                0 => None,
                1 => Some(Tables {
                    root: cursor.varint()?,
                    upper: cursor.varint()?,
                    tag: cursor.varint()?,
                }),
                _ => return Err(FormatError::Invalid("translation tables")),
            }),
            code::PRIVILEGE => Self::Privilege {
                level: cursor.varint()?,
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
            code::CALLED => Self::Called(Call {
                context: cursor.varint()?,
                number: optional(cursor)?,
                name: text(cursor)?,
                arguments: {
                    let count = cursor.count(1)?;
                    let arguments = (0..count).map(|_| cursor.varint());
                    arguments.collect::<Result<_>>()?
                },
            }),
            code::RETURNED => Self::Returned(Return {
                context: cursor.varint()?,
                number: optional(cursor)?,
                has_failed: cursor.varint()? & 1 != 0,
                value: cursor.varint()?,
            }),
            code::EXCEPTION => Self::Exception(Exception {
                context: cursor.varint()?,
                cause: Cause::of(cursor.varint()?),
                number: cursor.varint()?,
                detail: cursor.varint()?,
                address: optional(cursor)?,
                source: cursor.varint()?,
                name: text(cursor)?,
            }),
            code::RESUMED => Self::Resumed {
                context: cursor.varint()?,
            },
            code::THREAD => {
                let context = cursor.varint()?;
                match cursor.varint()? {
                    STARTED => Self::ThreadStarted { context },
                    code => Self::ThreadEnded {
                        context,
                        end: End::of(code, cursor.varint()?)?,
                    },
                }
            }
            code::ENDED => Self::ProcessEnded {
                process: cursor.varint()?,
                end: End::of(cursor.varint()?, cursor.varint()?)?,
            },
            code::CPU => {
                let (number, code) = (cursor.varint()?, cursor.varint()?);
                let Some((_, change)) = CHANGES.iter().find(|known| known.0 == code) else {
                    return Ok(None);
                };
                Self::Cpu {
                    number,
                    change: *change,
                }
            }
            code::TRANSLATED => {
                let (number, flags) = (cursor.varint()?, cursor.varint()?);
                let reach = [Reach::Root, Reach::Upper, Reach::Everywhere];
                let reach = reach.get((flags % MAPPED) as usize);
                let page = match flags & MAPPED {
                    0 => None,
                    _ => Some(Page {
                        frame: cursor.varint()?,
                        is_device: flags & DEVICE != 0,
                    }),
                };
                Self::Translated {
                    number,
                    reach: *reach.ok_or(FormatError::Invalid("translation"))?,
                    page,
                }
            }
            code::STORED => {
                let (address, length) = (cursor.varint()?, cursor.varint()?);
                let bytes = bytes(cursor)?;
                let stored = match bytes.len() as u64 {
                    known if known == length => Stored::Bytes(bytes.to_vec()),
                    0 => Stored::Unknown(length),
                    _ => return Err(FormatError::Invalid("contents of memory")),
                };
                Self::Stored { address, stored }
            }
            code::CONTENTS => Self::Contents {
                address: cursor.varint()?,
                length: cursor.varint()?,
                kept: match cursor.varint()? {
                    0 => None,
                    lane => Some(Kept {
                        lane: u32::try_from(lane - 1).map_err(|_| FormatError::Invalid("lane"))?,
                        offset: cursor.varint()?,
                    }),
                },
            },
            code::REGISTERS => Self::Registers {
                context: cursor.varint()?,
                registers: {
                    let count = cursor.count(2)?;
                    let registers = (0..count).map(|_| {
                        Ok(SystemRegister {
                            name: text(cursor)?,
                            bytes: bytes(cursor)?.to_vec(),
                        })
                    });
                    registers.collect::<Result<_>>()?
                },
            },
            _ => return Ok(None),
        }))
    }
}

/// Flag of a translation, whose lower bits are its [`Reach`]: there is a page.
const MAPPED: u64 = 4;
/// See [`Page::is_device`].
const DEVICE: u64 = 8;

/// Codes for what happens to a CPU.
const CHANGES: [(u64, Change); 4] = [
    (1, Change::Started),
    (2, Change::Stopped),
    (3, Change::Reset),
    (4, Change::Saved),
];

/// Stands for a thread that starts where others have the code of an [`End`].
const STARTED: u64 = 0;

impl End {
    fn code(self) -> u64 {
        match self {
            Self::Exited(_) => 1,
            Self::Killed(_) => 2,
        }
    }

    fn status(self) -> u64 {
        match self {
            Self::Exited(status) | Self::Killed(status) => status,
        }
    }

    fn of(code: u64, status: u64) -> Result<Self> {
        match code {
            1 => Ok(Self::Exited(status)),
            2 => Ok(Self::Killed(status)),
            _ => Err(FormatError::Invalid("end of a thread or process")),
        }
    }
}

fn put_bytes(out: &mut Vec<u8>, bytes: &[u8]) {
    put_varint(out, bytes.len() as u64);
    out.extend_from_slice(bytes);
}

fn put_optional(out: &mut Vec<u8>, number: Option<u64>) {
    put_varint(out, number.is_some().into());
    if let Some(number) = number {
        put_varint(out, number);
    }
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
            SystemEvent::Called(Call {
                context: 1000,
                number: Some(257),
                name: "openat".into(),
                arguments: vec![u64::MAX, 0x7fff_0000, 0],
            }),
            SystemEvent::Called(Call::default()),
            SystemEvent::Returned(Return {
                context: 1000,
                number: Some(u64::MAX),
                value: u64::MAX - 1,
                has_failed: true,
            }),
            SystemEvent::Returned(Return::default()),
            SystemEvent::Exception(Exception {
                context: 1,
                cause: Cause::Signal,
                number: 11,
                name: "SIGSEGV".into(),
                detail: 2,
                address: Some(0x10),
                source: 0x40_1000,
            }),
            SystemEvent::Exception(Exception::default()),
            SystemEvent::Resumed { context: 300 },
            SystemEvent::ThreadStarted { context: 7 },
            SystemEvent::ThreadEnded {
                context: 7,
                end: End::Exited(0),
            },
            SystemEvent::ProcessEnded {
                process: 5,
                end: End::Killed(9),
            },
            SystemEvent::Space(None),
            SystemEvent::Space(Some(Tables {
                root: 0x4000_1000,
                upper: 0,
                tag: 7,
            })),
            SystemEvent::Privilege { level: 3 },
            SystemEvent::Cpu {
                number: 2,
                change: Change::Started,
            },
            SystemEvent::Cpu {
                number: 0,
                change: Change::Saved,
            },
            SystemEvent::Translated {
                number: u64::MAX >> PAGE_BITS,
                reach: Reach::Everywhere,
                page: None,
            },
            SystemEvent::Translated {
                number: 0,
                reach: Reach::Upper,
                page: Some(Page {
                    frame: 0xfee00,
                    is_device: true,
                }),
            },
            SystemEvent::Translated {
                number: 5,
                reach: Reach::Root,
                page: Some(Page::default()),
            },
            SystemEvent::Stored {
                address: 0x1234,
                stored: Stored::Bytes(vec![1, 2, 3]),
            },
            SystemEvent::Stored {
                address: 0x1234,
                stored: Stored::Unknown(1 << 40),
            },
            SystemEvent::Contents {
                address: 0x1000,
                length: 1 << 40,
                kept: None,
            },
            SystemEvent::Contents {
                address: u64::MAX,
                length: 1,
                kept: Some(Kept {
                    lane: u32::MAX,
                    offset: 1 << 33,
                }),
            },
            SystemEvent::Registers {
                context: 1,
                registers: vec![
                    SystemRegister {
                        name: "cr3".into(),
                        bytes: vec![0, 0x90, 0, 0, 0, 0, 0, 0],
                    },
                    SystemRegister::default(),
                ],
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
        // Neither started nor ended.
        assert!(SystemEvent::decode(code::THREAD, &[1, 3, 0]).is_err());
        assert!(SystemEvent::decode(code::ENDED, &[1, 0, 0]).is_err());
        assert!(SystemEvent::decode(code::SPACE, &[2, 0, 0, 0]).is_err());
        // An unknown kind of tables, and fewer bytes than the length.
        assert!(SystemEvent::decode(code::TRANSLATED, &[1, 7, 1]).is_err());
        assert!(SystemEvent::decode(code::STORED, &[1, 3, 2, 0, 0]).is_err());
        // Later versions can know more about a CPU.
        assert_eq!(SystemEvent::decode(code::CPU, &[1, 9]), Ok(None));
        let interrupt = SystemEvent::decode(code::EXCEPTION, &[1, 9, 0, 0, 0, 0, 0]);
        let expected = Exception {
            context: 1,
            ..Exception::default()
        };
        assert_eq!(interrupt, Ok(Some(SystemEvent::Exception(expected))));
    }
}
