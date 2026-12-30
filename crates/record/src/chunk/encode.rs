//! Turns captured execution into a chunk and the forms that it introduces.

use super::capture::Capture;
use super::event::Event;
use super::fit::{Fitter, Fitting};
use super::rows::Before;
use super::state::Registers;
use super::write::{Followers, put_events, put_pages, put_path, put_values};
use super::{MAX_INSTRUCTIONS, stream};
use crate::arch::Architecture;
use crate::form;
use crate::page::{PageBuilder, PageKind};
use crate::spans::Span;
use crate::wire::{FormatError, Result, put_varint};
use std::collections::HashMap;

/// What a chunk did with a memory page.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct PageUse {
    pub number: u64,
    /// [`crate::shadow::READ`] and [`crate::shadow::WRITTEN`].
    pub uses: u8,
    /// The used bytes, and possibly others. None stand for all of them.
    pub spans: Vec<Span>,
}

/// What an index needs to know about a chunk.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Summary {
    pub instructions: u32,
    pub epoch: u64,
    /// Recording window at the start.
    pub window: u64,
    /// Contexts that ran, in ascending order.
    pub contexts: Vec<u64>,
    /// Forms in ascending order with their number of executions.
    pub forms: Vec<(u32, u32)>,
    /// Memory pages in ascending order.
    pub pages: Vec<PageUse>,
    /// Memory that the chunk did not observe may have changed.
    pub barrier: bool,
}

/// The pages of one capture. The code page, if any, precedes the chunk.
#[derive(Debug)]
pub struct Encoded {
    pub code: Option<PageBuilder>,
    pub chunk: PageBuilder,
    pub summary: Summary,
}

/// Memory that an encoder uses for one capture after the other. A copy of the
/// encoder gets its own.
#[derive(Default)]
struct Scratch {
    fitting: Fitting,
    followers: Followers,
}

impl Clone for Scratch {
    fn clone(&self) -> Self {
        Self::default()
    }
}

/// Encodes the captures of one lane in their order.
#[derive(Clone)]
pub struct Encoder {
    lane: u32,
    fitter: Fitter,
    contexts: HashMap<u64, Registers>,
    active: u64,
    window: u64,
    instructions: u64,
    scratch: Scratch,
}

impl Encoder {
    pub fn new(lane: u32, architecture: &Architecture) -> Self {
        Self {
            lane,
            fitter: Fitter::new(architecture),
            contexts: HashMap::new(),
            active: 0,
            window: 0,
            instructions: 0,
            scratch: Scratch::default(),
        }
    }

    /// Continues with the same contexts and forms in another lane, whose
    /// instructions count from zero.
    pub fn separate(self, lane: u32) -> Self {
        Self {
            lane,
            instructions: 0,
            ..self
        }
    }

    /// Instructions encoded so far.
    pub fn instructions(&self) -> u64 {
        self.instructions
    }

    /// Forms defined so far.
    pub fn forms(&self) -> usize {
        self.fitter.catalog.len()
    }

    /// Encodes a capture. `epoch` orders chunks of different lanes.
    pub fn encode(&mut self, mut capture: Capture, epoch: u64) -> Result<Encoded> {
        if capture.len() >= MAX_INSTRUCTIONS {
            return Err(FormatError::Invalid("number of instructions"));
        }
        self.fitter.sites.append(&mut capture.new_sites);
        self.enter(&mut capture.events);
        let Scratch { fitting, followers } = &mut self.scratch;
        fitting.recall.run(&capture);
        let before = Before {
            contexts: &self.contexts,
            active: self.active,
            window: self.window,
            cells: self.fitter.cells(),
        };
        let base = self.fitter.catalog.len() as u64;
        let (contents, new) = self.fitter.run(&capture, &before, fitting)?;
        for (event, known) in capture.events.iter_mut().zip(&fitting.recall.known) {
            if let (Event::Transfer { address, bytes, .. }, true) = (&event.1, known) {
                event.1 = Event::KnownTransfer {
                    address: *address,
                    length: bytes.len() as u64,
                };
            }
        }

        let code = (!new.is_empty()).then(|| form::encode(self.lane, base, &new));
        let mut chunk = PageBuilder::new(PageKind::Chunk, self.lane, self.instructions);
        // A reader numbers the forms of a chunk in ascending order.
        let forms = fitting.fits.iter().map(|fit| fit.form);
        let mut order: Vec<(u32, u32)> = forms.zip(0..).collect();
        order.sort_unstable();
        let mut local = vec![0; order.len()];
        for (number, (_, group)) in (0..).zip(&order) {
            local[*group as usize] = number;
        }
        let groups = &fitting.survey.groups;
        let count = |(form, group): &(u32, u32)| (*form, groups[*group as usize].count);
        let mut contexts: Vec<u64> = contents.states.iter().map(|state| state.0).collect();
        contexts.sort_unstable();
        let pages = fitting.recall.take_pages();
        chunk.stream(stream::PAGES, put_pages(&pages));
        let summary = Summary {
            instructions: capture.len() as u32,
            epoch,
            window: self.window,
            contexts,
            forms: order.iter().map(count).collect(),
            pages,
            barrier: fitting.recall.barrier,
        };
        let path = &fitting.survey.path;
        let first = path.first().map_or(0, |group| local[*group as usize]);
        put_path(&mut chunk, followers, &order, &local, path);
        put_events(&mut chunk, &capture.events);
        put_values(&mut chunk, fitting, &order);
        let mut state = Vec::new();
        for (context, registers) in &contents.states {
            put_varint(&mut state, *context);
            registers.encode(&mut state);
        }
        chunk.stream(stream::STATE, state);
        let mut meta = Vec::new();
        for value in [
            capture.len() as u64,
            u64::from(first),
            epoch,
            self.window,
            contents.states.len() as u64,
            capture.events.len() as u64,
            u64::from(summary.barrier),
        ] {
            put_varint(&mut meta, value);
        }
        chunk.stream(stream::META, meta);

        self.contexts.extend(contents.contexts);
        self.active = contents.active;
        self.window = contents.window;
        self.instructions += capture.len() as u64;
        Ok(Encoded {
            code,
            chunk,
            summary,
        })
    }

    /// Takes the context and the window in which the chunk starts from the
    /// events before its first instruction. Otherwise the chunk would also
    /// name those of the previous chunk, in which none of its instructions ran.
    fn enter(&mut self, events: &mut Vec<(u32, Event)>) {
        let mut leading = 0;
        for (position, event) in events.iter() {
            match event {
                _ if *position != 0 => break,
                Event::Switch { context } => self.active = *context,
                Event::Window { number } => self.window = *number,
                _ => break,
            }
            leading += 1;
        }
        events.drain(..leading);
    }
}
