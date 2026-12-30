//! A canonical serialization of what a recording restores.
//!
//! Two readers agree about a recording when the digests of its transcript
//! agree. The transcript covers the configuration, the forms, every restored
//! value, samples of the registers and of the known memory, contents of memory,
//! and the index. The specification of the format defines it in its section on
//! conformance.

use crate::arch::Architecture;
use crate::chunk::{Chunk, Event, Registers};
use crate::file::{Index, Lane, Posting, Recording, contents};
use crate::form::{Form, Slot};
use crate::wire::{Result, put_varint};
use rax_digest::Sha256;

/// Instructions between two samples of the registers.
const SAMPLE: u32 = 64;
/// Bytes that are collected before they are passed on.
const BUFFER: usize = 1 << 16;

struct Transcript<F> {
    bytes: Vec<u8>,
    sink: F,
}

impl<F: FnMut(&[u8])> Transcript<F> {
    fn tag(&mut self, tag: u8) {
        if self.bytes.len() >= BUFFER {
            self.flush();
        }
        self.bytes.push(tag);
    }

    fn flush(&mut self) {
        (self.sink)(&self.bytes);
        self.bytes.clear();
    }

    fn number(&mut self, value: impl Into<u64>) {
        put_varint(&mut self.bytes, value.into());
    }

    fn word(&mut self, value: u64) {
        self.bytes.extend_from_slice(&value.to_le_bytes());
    }

    fn data(&mut self, bytes: &[u8]) {
        self.number(bytes.len() as u64);
        self.bytes.extend_from_slice(bytes);
    }

    /// Zero for nothing, otherwise one and the number.
    fn optional(&mut self, value: Option<u64>) {
        self.number(value.is_some());
        if let Some(value) = value {
            self.number(value);
        }
    }

    fn head(&mut self, recording: &Recording<'_>) {
        let config = &recording.config;
        let architecture = &config.architecture;
        self.tag(b'H');
        self.number(architecture.isa as u8);
        self.optional(architecture.flags.map(u64::from));
        self.number(architecture.registers.len() as u64);
        for register in &architecture.registers {
            self.data(register.name.as_bytes());
            self.number(register.class as u8);
            self.number(register.cell);
            self.number(register.bits);
        }
        self.number(config.profile as u8);
        self.number(config.capabilities.0);
        self.number(config.chunk_instructions);
        self.number(config.properties.len() as u64);
        for (name, value) in &config.properties {
            self.data(name.as_bytes());
            self.data(value.as_bytes());
        }
        let directory = &recording.directory;
        self.number(directory.finished);
        self.number(directory.pages.len() as u64);
        self.number(directory.end);
        self.bytes.extend_from_slice(&directory.identity);
    }

    fn lane(&mut self, recording: &Recording<'_>, lane: &Lane) -> Result<()> {
        self.tag(b'L');
        self.number(lane.id);
        self.data(lane.start.name.as_bytes());
        self.number(lane.start.origin.is_some());
        if let Some(origin) = &lane.start.origin {
            self.number(origin.lane);
            self.number(origin.instruction);
            self.number(origin.forms);
        }
        let forms = recording.forms(lane)?;
        self.number(forms.len() as u64);
        forms.iter().for_each(|form| self.form(form));
        for number in 0..lane.chunks() {
            let chunk = recording.chunk(lane, number)?;
            self.chunk(&chunk, &forms, &recording.config.architecture)?;
        }
        contents::walk(recording, lane, |offset, block| {
            self.tag(b'M');
            self.number(offset);
            self.data(block);
        })?;
        for index in &recording.index(lane)? {
            self.index(index);
        }
        self.tag(b'Z');
        self.number(lane.end.is_some());
        if let Some(end) = &lane.end {
            self.number(end.reason as u8);
            self.number(end.instructions);
            self.number(end.forms);
            self.number(end.chunks);
            self.optional(end.omitted);
            self.data(end.detail.as_bytes());
        }
        Ok(())
    }

    fn form(&mut self, form: &Form) {
        self.tag(b'F');
        self.number(form.site.address);
        self.number(form.site.mode);
        self.number(form.site.flow as u8);
        self.data(&form.site.bytes);
        self.number(form.accesses.len() as u64);
        for access in &form.accesses {
            self.number(access.write);
            self.number(access.size);
        }
        self.number(form.cells.len() as u64);
        form.cells.iter().for_each(|cell| self.number(*cell));
    }

    fn chunk(
        &mut self,
        chunk: &Chunk<'_>,
        forms: &[Form],
        architecture: &Architecture,
    ) -> Result<()> {
        self.tag(b'C');
        self.number(chunk.base());
        self.number(chunk.instructions);
        self.number(chunk.epoch);
        self.number(chunk.window);
        self.number(chunk.barrier);
        let mut replay = chunk.replay(forms, architecture)?;
        // For each value of a form the size of the access whose address it is.
        let sizes = |form: &u32| {
            let form = &forms[*form as usize];
            let size = |slot: &Slot| match *slot {
                Slot::Address { access } => Some(form.accesses[usize::from(access)].size),
                _ => None,
            };
            form.slots().iter().map(size).collect()
        };
        let sizes: Vec<Vec<Option<u8>>> = chunk.forms.iter().map(sizes).collect();
        let mut events = chunk.events.iter().peekable();
        let mut probes = Vec::new();
        loop {
            let position = replay.position();
            while let Some((_, event)) = events.next_if(|event| event.0 == position) {
                self.event(event);
            }
            replay.prepare()?;
            if position.is_multiple_of(SAMPLE) || position == chunk.instructions {
                self.tag(b'R');
                self.number(replay.context());
                self.number(replay.window());
                self.registers(replay.registers(), architecture.cells);
            }
            let Some(step) = replay.step()? else {
                break;
            };
            self.tag(b'I');
            self.number(chunk.forms[step.form as usize]);
            probes.clear();
            for (value, size) in step.values.iter().zip(&sizes[step.form as usize]) {
                self.word(*value);
                if let Some(size) = size {
                    probes.extend([*value, value.wrapping_add(u64::from(*size))]);
                }
            }
            for address in &probes {
                self.optional(replay.memory(*address).map(u64::from));
            }
        }
        replay.finish()?;
        let pages = chunk.pages()?;
        self.tag(b'P');
        self.number(pages.len() as u64);
        for (page, uses) in pages {
            self.number(page);
            self.number(uses);
        }
        Ok(())
    }

    fn registers(&mut self, registers: &Registers, cells: usize) {
        for cell in 0..cells as u16 {
            let value = registers.get(cell);
            self.number(value.is_some());
            if let Some(value) = value {
                self.word(value);
            }
        }
    }

    fn event(&mut self, event: &Event) {
        self.tag(b'E');
        self.number(event.code());
        match event {
            Event::Switch { context } => self.number(*context),
            Event::Registers(changes) => {
                self.number(changes.len() as u64);
                for (cell, value) in changes {
                    self.number(*cell);
                    self.word(*value);
                }
            }
            Event::Memory { address, bytes } | Event::Transfer { address, bytes, .. } => {
                self.number(*address);
                self.data(bytes);
            }
            Event::MemoryUnknown { address, length }
            | Event::KnownTransfer { address, length }
            | Event::UnknownTransfer {
                address, length, ..
            } => {
                self.number(*address);
                self.number(*length);
            }
            Event::Window { number } => self.number(*number),
            Event::Gap { instructions } => self.optional(*instructions),
            Event::Outcome(outcome) => self.number(*outcome as u8),
            Event::Other { payload, .. } => self.data(payload),
        }
    }

    fn index(&mut self, index: &Index) {
        self.tag(b'X');
        self.number(index.first);
        self.number(index.chunks.len() as u64);
        for chunk in &index.chunks {
            self.number(chunk.instructions);
            self.number(chunk.epoch);
            self.number(chunk.window);
            self.number(chunk.barrier);
        }
        self.number(index.forms.len() as u64);
        for (form, executions, chunks) in &index.forms {
            self.number(*form);
            self.number(*executions);
            self.posting(chunks);
        }
        self.number(index.pages.len() as u64);
        for page in &index.pages {
            self.number(page.number);
            self.posting(&page.reads);
            self.posting(&page.writes);
            for list in 0..page.reads.union(&page.writes).len() {
                let spans = page.spans.get(list);
                self.number(spans.len() as u64);
                for (begin, end) in spans {
                    self.number(*begin);
                    self.number(*end);
                }
            }
        }
        self.number(index.contexts.len() as u64);
        for (context, chunks) in &index.contexts {
            self.number(*context);
            self.posting(chunks);
        }
    }

    fn posting(&mut self, chunks: &Posting) {
        self.number(chunks.len() as u64);
        chunks.iter().for_each(|chunk| self.number(chunk as u64));
    }
}

/// Passes the transcript to `sink` in parts.
pub fn write(recording: &Recording<'_>, sink: impl FnMut(&[u8])) -> Result<()> {
    let mut transcript = Transcript {
        bytes: Vec::with_capacity(2 * BUFFER),
        sink,
    };
    transcript.head(recording);
    for lane in &recording.lanes {
        transcript.lane(recording, lane)?;
    }
    transcript.flush();
    Ok(())
}

/// The SHA-256 of the transcript.
pub fn digest(recording: &Recording<'_>) -> Result<[u8; 32]> {
    let mut digest = Sha256::new();
    write(recording, |part| digest.update(part))?;
    Ok(digest.finalize())
}
