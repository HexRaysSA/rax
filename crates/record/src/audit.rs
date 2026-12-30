//! Restores what each instruction of a recording finds, and compares its loads
//! with what the memory must contain.
//!
//! A recording that claims to have every change of the memory must not have a
//! load that finds anything else than what was there before. Otherwise a reader
//! would restore wrong contents for other places as well.

use crate::chunk::{Event, Registers, Replay};
use crate::file::{Capabilities, Lane, Recording};
use crate::form::{AccessShape, Form, Slot};
use crate::shadow::{READ, Shadow, WRITTEN};
use crate::system::{Access, SystemEvent};
use crate::wire::Result;
use std::collections::HashMap;

/// A byte that a load has found, although the recording says something else.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Contradiction {
    pub lane: u32,
    /// Position of the instruction in its lane.
    pub instruction: u64,
    pub address: u64,
    pub expected: u8,
    pub found: u8,
}

/// The result of [`audit`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Audit {
    /// Bytes that loads have found.
    pub loaded: u64,
    /// Those that were known before.
    pub known: u64,
    pub contradictions: u64,
    pub first: Option<Contradiction>,
}

/// The memory of one address space.
#[derive(Default)]
struct Space {
    contents: Shadow,
    /// Mappings that others can change, as half-open ranges.
    shared: Vec<(u64, u64)>,
}

impl Space {
    /// Something else is mapped from `start` to `end`.
    fn map(&mut self, (start, end): (u64, u64), is_shared: bool) {
        let mut shared = Vec::new();
        for (first, last) in self.shared.drain(..) {
            let parts = [(first, last.min(start)), (first.max(end), last)];
            shared.extend(parts.into_iter().filter(|part| part.0 < part.1));
        }
        if is_shared {
            shared.push((start, end));
        }
        self.shared = shared;
    }

    fn is_shared(&self, address: u64) -> bool {
        let mut shared = self.shared.iter();
        shared.any(|range| (range.0..range.1).contains(&address))
    }
}

/// The memory of all address spaces of a lane.
#[derive(Default)]
struct Memory {
    spaces: HashMap<(u64, u64), Space>,
    /// The process that runs, and its address space.
    place: (u64, u64),
    /// What the current instruction has stored so far.
    stored: Vec<(u64, u64)>,
    audit: Audit,
    /// Number of the lane, and position of the current instruction.
    at: (u32, u64),
}

impl Memory {
    fn space(&mut self) -> &mut Space {
        self.spaces.entry(self.place).or_default()
    }

    fn load(&mut self, address: u64, bytes: &[u8]) {
        let place = self.place;
        let space = self.spaces.entry(place).or_default();
        for (address, found) in (0..).map(|index| address.wrapping_add(index)).zip(bytes) {
            self.audit.loaded += 1;
            let Some(expected) = space.contents.byte(address) else {
                continue;
            };
            self.audit.known += 1;
            if expected != *found && !space.is_shared(address) {
                self.audit.contradictions += 1;
                self.audit.first.get_or_insert(Contradiction {
                    lane: self.at.0,
                    instruction: self.at.1,
                    address,
                    expected,
                    found: *found,
                });
            }
        }
        space.contents.write(address, bytes, READ);
    }

    fn store(&mut self, address: u64, bytes: &[u8]) {
        self.space().contents.write(address, bytes, WRITTEN);
    }

    fn forget(&mut self, address: u64, length: u64) {
        match length {
            u64::MAX => self.space().contents.clear(),
            _ => self.space().contents.forget(address, length),
        }
    }

    /// Applies an event in front of the next instruction, or one of its
    /// accesses.
    fn apply(&mut self, event: &Event, replay: &mut Replay<'_>) -> Result<()> {
        match event {
            Event::Memory { address, bytes } => self.store(*address, bytes),
            Event::MemoryUnknown { address, length }
            | Event::UnknownTransfer {
                write: true,
                address,
                length,
            } => self.forget(*address, *length),
            Event::Transfer {
                write,
                address,
                bytes,
            } => match write {
                true => {
                    self.store(*address, bytes);
                    self.stored.push((*address, bytes.len() as u64));
                }
                false => self.load(*address, bytes),
            },
            Event::KnownTransfer { address, length } => {
                let addresses = (0..*length).map(|index| address.wrapping_add(index));
                for address in addresses {
                    // The chunk does not know yet what this instruction stores.
                    let is_new = |stored: &(u64, u64)| address.wrapping_sub(stored.0) < stored.1;
                    if self.stored.iter().any(is_new) {
                        continue;
                    }
                    if let Some(byte) = replay.memory(address) {
                        self.load(address, &[byte]);
                    }
                }
            }
            Event::Window { .. } | Event::Gap { .. } => {
                let spaces = self.spaces.values_mut();
                spaces.for_each(|space| space.contents.clear());
            }
            Event::Other { code, payload } => match SystemEvent::decode(*code, payload)? {
                Some(SystemEvent::Process { process, space }) => self.place = (process, space),
                Some(SystemEvent::Mapped(mapping)) => {
                    let end = mapping.address.saturating_add(mapping.length);
                    let is_shared = mapping.access.contains(Access::SHARED);
                    self.space().map((mapping.address, end), is_shared);
                }
                Some(SystemEvent::Unmapped { address, length }) => {
                    let end = address.saturating_add(length);
                    self.space().map((address, end), false);
                }
                _ => {}
            },
            Event::Switch { .. }
            | Event::Registers(_)
            | Event::UnknownTransfer { .. }
            | Event::Outcome(_) => {}
        }
        Ok(())
    }
}

/// The accesses of a form, and the position of the address of each one among
/// its values.
fn accesses(form: &Form) -> Vec<(usize, AccessShape)> {
    let slots = form.slots().into_iter().enumerate();
    slots
        .filter_map(|(position, slot)| match slot {
            Slot::Address { access } => Some((position, form.accesses[usize::from(access)])),
            _ => None,
        })
        .collect()
}

/// What an instruction finds, see [`states`].
pub struct State<'s, 'a> {
    position: u64,
    replay: &'s mut Replay<'a>,
    space: &'s mut Space,
}

impl State<'_, '_> {
    /// Position of the instruction in its lane.
    pub fn position(&self) -> u64 {
        self.position
    }

    /// Number of the context that executes it.
    pub fn context(&self) -> u64 {
        self.replay.context()
    }

    /// The registers of this context.
    pub fn registers(&mut self) -> &Registers {
        self.replay.registers()
    }

    /// The byte at an address of the current address space, if the recording
    /// tells it. It does not for a shared mapping, whose contents can change
    /// through other mappings and in other processes.
    pub fn byte(&mut self, address: u64) -> Option<u8> {
        match self.space.is_shared(address) {
            true => None,
            false => self.space.contents.byte(address),
        }
    }
}

/// Walks through a lane. `visit` sees the state that each instruction finds.
fn follow(
    recording: &Recording<'_>,
    lane: &Lane,
    memory: &mut Memory,
    mut visit: impl FnMut(&mut State<'_, '_>),
) -> Result<()> {
    let forms = recording.forms(lane)?;
    for number in 0..lane.chunks() {
        let chunk = recording.chunk(lane, number)?;
        let known = chunk.forms.iter().map(|form| forms.get(*form as usize));
        let shapes: Vec<_> = known
            .map(|form| form.map_or(Vec::new(), accesses))
            .collect();
        let mut replay = chunk.replay(&forms, &recording.config.architecture)?;
        let mut events = chunk.events.iter().peekable();
        loop {
            let position = replay.position();
            replay.prepare()?;
            memory.stored.clear();
            memory.at = (lane.id, chunk.base() + u64::from(position));
            let mut show = |memory: &mut Memory, replay: &mut Replay<'_>| {
                visit(&mut State {
                    position: memory.at.1,
                    replay,
                    space: memory.space(),
                });
            };
            let mut is_visited = position == chunk.instructions;
            while let Some((_, event)) = events.next_if(|event| event.0 == position) {
                if event.is_transfer() && !is_visited {
                    is_visited = true;
                    show(memory, &mut replay);
                }
                memory.apply(event, &mut replay)?;
            }
            if !is_visited {
                show(memory, &mut replay);
            }
            let Some(step) = replay.step()? else {
                break;
            };
            for (at, shape) in &shapes[step.form as usize] {
                let words = &step.values[at + 1..at + 1 + shape.lanes()];
                let mut bytes = [0; 128];
                for (part, word) in bytes.chunks_exact_mut(8).zip(words) {
                    part.copy_from_slice(&word.to_le_bytes());
                }
                let bytes = &bytes[..usize::from(shape.size)];
                match shape.write {
                    true => memory.store(step.values[*at], bytes),
                    false => memory.load(step.values[*at], bytes),
                }
            }
        }
    }
    Ok(())
}

/// Checks the loads of a recording. Returns `None` if it does not claim to have
/// everything that changes the memory.
pub fn audit(recording: &Recording<'_>) -> Result<Option<Audit>> {
    let needed = Capabilities::READS
        .with(Capabilities::WRITES)
        .with(Capabilities::EXTERNAL_WRITES);
    if !recording.config.capabilities.contains(needed) {
        return Ok(None);
    }
    let mut result = Audit::default();
    for lane in &recording.lanes {
        // A lane that continues another one finds memory that the other one
        // knows, but this makes no contradiction.
        let mut memory = Memory {
            audit: result,
            ..Memory::default()
        };
        follow(recording, lane, &mut memory, |_| {})?;
        result = memory.audit;
    }
    Ok(Some(result))
}

/// Shows `visit` what every instruction of a lane finds, from the first one to
/// the last. What a lane continues from another one is unknown, except for its
/// registers.
pub fn states(
    recording: &Recording<'_>,
    lane: &Lane,
    visit: impl FnMut(&mut State<'_, '_>),
) -> Result<()> {
    follow(recording, lane, &mut Memory::default(), visit)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mappings_replace_shared_memory() {
        let mut space = Space::default();
        space.map((0x1000, 0x5000), true);
        space.map((0x2000, 0x3000), false);
        let found = [0xfff, 0x1000, 0x1fff, 0x2000, 0x2fff, 0x3000, 0x5000];
        let found = found.map(|address| space.is_shared(address));
        assert_eq!(found, [false, true, true, false, false, true, false]);
        space.map((0x4000, 0x6000), true);
        assert_eq!(
            space.shared,
            [(0x1000, 0x2000), (0x3000, 0x4000), (0x4000, 0x6000)]
        );
        space.map((0, u64::MAX), false);
        assert!(space.shared.is_empty());
    }
}
