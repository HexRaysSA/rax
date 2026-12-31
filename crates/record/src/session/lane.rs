//! Records what one host thread runs.

use super::contents::{Contents, GuestMemory};
use super::control::Verdict;
use super::layout::{Layout, Match, Region};
use super::memory::Memory;
use super::pages::{Pages, Translation};
use super::plan::{Point, Points};
use super::queue::{Receiver, Sender, queue};
use super::registers::Registers;
use super::track::Track;
use super::{Context, Here, LONGEST, LaneKind, Session, Skip, lock};
use crate::arch::Isa;
use crate::chunk::{Capture, Event, Outcome};
use crate::file::EndReason;
use crate::flow;
use crate::form::Site;
use crate::system::{PAGE_BITS, Stored, SystemEvent, SystemRegister};
use crate::translation::{in_pages, offset};
use crate::wire::{FormatError, Result};
use rax_core::attempt::{Domain, Flush};
use std::collections::{HashMap, HashSet};
use std::sync::Arc;
use std::sync::atomic::Ordering;
use std::thread::JoinHandle;

/// A chunk ends early when its captured values need this many bytes.
const MAX_WEIGHT: usize = 64 << 20;
/// Captures that wait for the encoder. A guest that runs faster than they are
/// encoded has to wait, so that memory stays bounded.
const WAITING: usize = 2;
/// Fewer instructions run faster one by one than after a start of native code.
const SHORTEST_SKIP: u64 = 16;

/// What an encoder writes.
enum Job {
    /// A chunk with its epoch.
    Chunk(Capture, u64),
    /// Contents of memory and their offset in those of the lane.
    Contents(u64, Vec<u8>),
}

impl Job {
    fn write(self, session: &Session, track: &mut Track) -> Result<()> {
        match self {
            Self::Chunk(capture, epoch) => track.write(session, capture, epoch),
            Self::Contents(offset, bytes) => track.write_contents(session, offset, &bytes),
        }
    }
}

enum Encoder {
    /// Nothing has been recorded, so the lane is not in the file. The same
    /// holds for the next state.
    Unopened,
    /// The lane of the process from which this one was forked.
    Forked(Box<Track>),
    Idle(Box<Track>),
    /// A thread encodes chunks while the guest goes on.
    Busy(Sender<Job>, JoinHandle<Result<Box<Track>>>),
    /// A chunk could not be written.
    Failed,
}

/// What happens to the current instruction.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Action {
    Record {
        site: u32,
        window: u64,
    },
    /// It runs before the window opens.
    Wait,
    /// It is part of the window, but the ranges exclude it.
    Exclude,
    /// Its context is not selected.
    Ignore,
}

/// Parts of a checkpoint.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct Due {
    memory: bool,
    registers: bool,
}

pub(super) struct Lane {
    session: Arc<Session>,
    encoder: Encoder,
    /// Its number, once the file has its first page.
    number: u32,
    capture: Capture,
    sites: Sites,
    points: Points,
    /// Start of the module to which offsets refer, if it is loaded.
    base: Option<u64>,
    context: Context,
    is_selected: bool,
    /// Address spaces by their number.
    spaces: HashMap<u64, Layout>,
    /// Number for the next module.
    modules: u64,
    /// Process and address space of the last recorded instruction.
    place: Option<(u32, u64)>,
    /// Whether the next recorded instruction finds another system than the last
    /// one.
    has_news: bool,
    /// Contexts whose last instruction is a recorded system call that has not
    /// returned.
    calls: HashSet<u64>,
    /// Whether the last instruction of the context is recorded, if it has run
    /// one in this process.
    is_recorded: Option<bool>,
    /// The same for the other contexts that have run instructions.
    others: HashMap<u64, bool>,
    /// What the lane knows about the CPU that runs the last recorded
    /// instruction.
    domain: Option<Domain>,
    registers: Registers,
    memory: Memory,
    pages: Pages,
    contents: Contents,
    /// Contexts whose system registers are recorded since the last window began.
    described: HashSet<u64>,
    /// What the checkpoint of the current instruction still needs.
    due: Due,
    /// Window and context of the last recorded instruction.
    last: Option<(u64, u64)>,
    /// Instructions of the window that were excluded since then.
    gap: u64,
    omitted: u64,
    /// Why the recording could not continue here, if this lane has ended it.
    obstacle: String,
    action: Action,
}

impl Lane {
    pub fn new(session: Arc<Session>, context: Context) -> Self {
        let selection = session.selection;
        let elsewhere = session.elsewhere.clone();
        let mut lane = Self {
            points: session.settings.plan.points(None),
            base: None,
            is_selected: session.settings.filter.selects(context),
            encoder: Encoder::Unopened,
            number: 0,
            capture: Capture::default(),
            sites: Sites::default(),
            context,
            spaces: HashMap::new(),
            modules: 0,
            place: None,
            has_news: session.has_processes() || session.settings.image.is_some(),
            calls: HashSet::new(),
            is_recorded: None,
            others: HashMap::new(),
            domain: None,
            registers: Registers::new(selection.cells),
            memory: Memory::new(selection.has_memory, selection.longest, elsewhere),
            pages: Pages::new(
                selection.has_translations,
                // Another CPU can change the tables at any time. A RISC-V CPU and a
                // 32-bit ARM CPU also use new ones that the guest has not announced
                // to them.
                session.lanes == LaneKind::Cpu
                    || matches!(session.architecture.isa, Isa::Riscv64 | Isa::Aarch32),
            ),
            contents: Contents::default(),
            described: HashSet::new(),
            due: Due::default(),
            last: None,
            gap: 0,
            omitted: 0,
            obstacle: String::new(),
            action: Action::Ignore,
            session,
        };
        lane.locate();
        lane
    }

    pub fn session(&self) -> &Session {
        &self.session
    }

    /// `context` runs next.
    pub fn enter(&mut self, context: Context) {
        if self.context == context {
            return;
        }
        let previous = std::mem::replace(&mut self.context, context);
        if previous.number != context.number {
            let is_recorded = self.others.remove(&context.number);
            let last = std::mem::replace(&mut self.is_recorded, is_recorded);
            self.others.extend(last.map(|last| (previous.number, last)));
        }
        self.is_selected = self.session.settings.filter.selects(context);
        if previous.space != context.space {
            self.sites.forget();
        }
        if (previous.space, previous.program) != (context.space, context.program) {
            self.locate();
        }
        self.has_news |= self.session.has_processes()
            && (previous.process, previous.space) != (context.process, context.space);
    }

    /// The address space `space` is in the state `version`, which `read` can
    /// describe.
    pub fn observe(&mut self, space: u64, version: u64, read: impl FnOnce() -> Vec<Region>) {
        let layout = self.spaces.entry(space).or_default();
        if layout.version() != Some(version) {
            layout.update(version, read());
            self.has_news = true;
            self.locate();
        }
    }

    /// Finds the module to which offsets refer.
    fn locate(&mut self) {
        let settings = &self.session.settings;
        let base = match (settings.base, &settings.module) {
            (Some(base), _) => Some(base),
            (None, None) => self.context.program,
            (None, Some(name)) => {
                let layout = self.spaces.get(&self.context.space);
                let found = layout.map_or(Match::None, |layout| layout.find(name));
                self.session.control.found(found);
                match found {
                    Match::None => None,
                    Match::One(base) | Match::Several(base) => Some(base),
                }
            }
        };
        if self.base != base {
            self.base = base;
            self.points = settings.plan.points(base);
        }
    }

    /// Prepares for the instruction at `here`. Returns whether the recording
    /// continues. `fetch` reads the instruction and returns its length.
    #[inline]
    pub fn begin(
        &mut self,
        here: Here<'_>,
        fetch: impl FnOnce(&mut [u8; LONGEST]) -> usize,
    ) -> bool {
        self.is_recorded = Some(false);
        let (control, plan) = (&self.session.control, &self.session.settings.plan);
        let verdict = match self.is_selected {
            true => control.begin(plan, &self.points, here.address),
            false => control.observe(),
        };
        self.action = match verdict {
            Verdict::Over => return false,
            Verdict::Inside(_) if here.isa != self.session.architecture.isa => {
                self.obstacle = format!("the next instruction is one of {}", here.isa.name());
                control.stop(EndReason::Unsupported);
                return false;
            }
            Verdict::Inside(window) => {
                if matches!(self.encoder, Encoder::Unopened | Encoder::Forked(_)) {
                    self.announce();
                }
                self.is_recorded = Some(true);
                self.connect(window, self.context.number);
                if here.domain != self.domain.as_ref() {
                    self.describe(here.domain.copied());
                }
                let site = self.site(here, fetch);
                Action::Record { site, window }
            }
            _ if !self.is_selected => Action::Ignore,
            Verdict::Outside => Action::Wait,
            Verdict::Excluded(_) => Action::Exclude,
        };
        if !self.records() {
            self.memory.lose();
        }
        true
    }

    /// Writes the first page of the lane before its first instruction. If the
    /// process is killed, the file shows that the lane was interrupted.
    #[cold]
    fn announce(&mut self) {
        let encoder = std::mem::replace(&mut self.encoder, Encoder::Failed);
        match self.open(encoder) {
            Ok(track) => {
                self.number = track.lane();
                self.encoder = Encoder::Idle(track);
            }
            Err(error) => self.session.fail(&error),
        }
    }

    /// Reports how what `context` does next relates to the last recorded
    /// instruction.
    #[inline]
    fn connect(&mut self, window: u64, context: u64) {
        let now = Some((window, context));
        if self.last == now && self.gap == 0 && !self.has_news && !self.memory.is_lost() {
            return;
        }
        if self.last.map(|last| last.0) != Some(window) {
            self.capture.event(Event::Window { number: window });
            self.memory.forget();
            self.pages.forget();
            self.contents.expire();
            self.described.clear();
        } else if self.gap != 0 {
            let instructions = Some(self.gap);
            self.capture.event(Event::Gap { instructions });
            self.memory.forget();
            self.pages.forget();
        }
        if self.last.map(|last| last.1) != Some(context) {
            self.capture.event(Event::Switch { context });
        }
        self.gap = 0;
        self.last = now;
        if std::mem::take(&mut self.has_news) {
            self.report();
        }
        if let Some(event) = self.memory.resume(self.context.space) {
            self.capture.event(event);
            self.pages.forget();
        }
        self.schedule();
    }

    /// Finds out what the checkpoint of the current instruction needs.
    fn schedule(&mut self) {
        let selection = &self.session.selection;
        self.due = Due {
            memory: (selection.has_checkpoints || selection.has_zeros)
                && !self.contents.is_done(self.context.space),
            registers: selection.has_system_registers
                && !self.described.contains(&self.context.number),
        };
    }

    /// Whether [`Self::checkpoint`] has something to do.
    #[inline]
    pub fn is_due(&self) -> bool {
        self.records() && self.due != Due::default()
    }

    /// See [`super::Step::checkpoint`].
    pub fn checkpoint(
        &mut self,
        memory: &dyn GuestMemory,
        registers: impl FnOnce() -> Vec<SystemRegister>,
    ) {
        if !self.is_due() {
            return;
        }
        let due = std::mem::take(&mut self.due);
        let (context, space) = (self.context.number, self.context.space);
        if due.registers && self.described.insert(context) {
            let registers = registers();
            let event = SystemEvent::Registers { context, registers };
            self.capture.event(event.encode());
        }
        if !due.memory {
            return;
        }
        let mut extents = memory.extents();
        if !self.session.selection.has_checkpoints {
            extents.retain(|extent| extent.is_zero);
        }
        let mut contents = std::mem::take(&mut self.contents);
        let place = (self.number, space);
        let events = contents.save(place, memory, &extents, |(offset, bytes)| {
            self.submit(Job::Contents(offset, bytes));
        });
        self.contents = contents;
        for event in events {
            if let SystemEvent::Contents {
                address,
                length,
                kept: None,
            } = event
            {
                self.memory.told_zeros(space, (address, length));
            }
            self.capture.event(event.encode());
        }
    }

    /// The last recorded instruction was the last one of its CPU, which has given
    /// up `flushes` since it began. Reports what this has changed.
    #[inline]
    pub fn settle_pages(&mut self, flushes: &[Flush], translation: &dyn Translation) {
        let tables = translation.tables();
        if let Some(domain) = self.domain.filter(|domain| domain.tables != tables) {
            self.describe(Some(Domain { tables, ..domain }));
        }
        self.pages.flush(flushes);
        let tell = |event: SystemEvent| self.capture.event(event.encode());
        self.pages.refresh(translation, tell);
    }

    /// See [`super::flushed`].
    pub fn flushed(&mut self, flushes: &[Flush]) {
        self.pages.flush(flushes);
    }

    /// See [`super::Step::find_pages`].
    #[inline]
    pub fn find_pages(&mut self, can_change: bool, translation: &dyn Translation) {
        let tell = |event: SystemEvent| self.capture.event(event.encode());
        self.pages.catch_up(can_change, translation, tell);
    }

    /// See [`super::Step::use_code`].
    #[inline]
    pub fn use_code(&mut self, place: (u64, u64), translation: &dyn Translation) {
        let tell = |event: SystemEvent| self.capture.event(event.encode());
        self.pages.use_code(place, translation, tell);
    }

    /// See [`super::Step::use_pages`].
    #[inline]
    pub fn use_pages(
        &mut self,
        is_write: bool,
        (address, length): (u64, u64),
        translation: &dyn Translation,
    ) {
        for (address, _) in in_pages(address, length) {
            let tell = |event: SystemEvent| self.capture.event(event.encode());
            // A store to an unknown place can have changed any memory.
            if !self.pages.use_page(address, translation, tell) && is_write {
                self.memory.lose();
            }
        }
    }

    /// See [`super::stored`].
    pub fn stored(&mut self, (address, length): (u64, u64), read: impl FnOnce(&mut [u8]) -> bool) {
        if length == u64::MAX {
            self.memory.lose();
            return;
        }
        let place = (self.context.space, self.records());
        let has_room = self.capture.weight() < MAX_WEIGHT;
        let read = |bytes: &mut [u8]| has_room && read(bytes);
        let stored = match self.memory.change(place, (address, length), read) {
            Some(Event::Memory { bytes, .. }) => Stored::Bytes(bytes),
            Some(_) => Stored::Unknown(length),
            None => return,
        };
        let event = SystemEvent::Stored { address, stored };
        self.capture.event(event.encode());
    }

    /// See [`super::delivered`].
    pub fn delivered(&mut self, address: u64, bytes: &[u8], translation: &dyn Translation) {
        let mut rest = bytes;
        for (address, length) in in_pages(address, bytes.len() as u64) {
            let (part, others) = rest.split_at(length as usize);
            rest = others;
            match translation.find(address) {
                Some(frame) if frame.is_device => {}
                Some(frame) => {
                    let physical = frame.number << PAGE_BITS | offset(address);
                    self.stored((physical, length), |bytes| {
                        bytes.copy_from_slice(part);
                        true
                    });
                }
                None => self.memory.lose(),
            }
        }
    }

    /// See [`super::changed`].
    pub fn changed(
        &mut self,
        space: u64,
        (address, length): (u64, u64),
        read: impl FnOnce(&mut [u8]) -> bool,
    ) {
        let is_current = self.is_current(space);
        // The chunk ends with an instruction, so that its size has to stay
        // bounded without one.
        let has_room = self.capture.weight() < MAX_WEIGHT;
        let read = |bytes: &mut [u8]| has_room && read(bytes);
        let event = self
            .memory
            .change((space, is_current), (address, length), read);
        event
            .into_iter()
            .for_each(|event| self.capture.event(event));
    }

    /// Whether an event about the memory of `space` is about that of the last
    /// recorded instruction. Events in front of the next one still belong to it.
    fn is_current(&self, space: u64) -> bool {
        self.records() && self.place.is_none_or(|place| place.1 == space)
    }

    /// See [`super::cleared`].
    pub fn cleared(&mut self, space: u64, (address, length): (u64, u64)) {
        let place = (space, self.is_current(space));
        if self.memory.clear(place, (address, length)) {
            let event = SystemEvent::Contents {
                address,
                length,
                kept: None,
            };
            self.capture.event(event.encode());
        }
    }

    /// See [`super::loaded`].
    pub fn loaded(&mut self, space: u64, address: u64, bytes: &[u8]) {
        if !self.memory.knows((space, self.is_current(space))) {
            return;
        }
        let (kept, page) = self.contents.keep(self.number, bytes);
        if let Some((offset, bytes)) = page {
            self.submit(Job::Contents(offset, bytes));
        }
        let event = SystemEvent::Contents {
            address,
            length: bytes.len() as u64,
            kept,
        };
        self.capture.event(event.encode());
    }

    /// See [`super::unmapped`].
    pub fn unmapped(&mut self, space: u64, range: (u64, u64), had_pages: bool) {
        let place = (space, self.is_current(space));
        let released = self.memory.release(place, range);
        let event = match had_pages {
            true => self.memory.change(place, range, |_| false),
            false => released,
        };
        event
            .into_iter()
            .for_each(|event| self.capture.event(event));
    }

    /// Whether the recording has the contents of the memory.
    #[inline]
    pub fn has_memory(&self) -> bool {
        self.session.selection.has_memory
    }

    /// Whether it has all of the memory at some places.
    #[inline]
    pub fn has_checkpoints(&self) -> bool {
        self.session.selection.has_checkpoints
    }

    /// Whether it also has the physical addresses of loads and stores.
    #[inline]
    pub fn has_translations(&self) -> bool {
        self.session.selection.has_translations
    }

    /// The accesses of the current instruction belong here if it is recorded.
    #[inline]
    pub fn capture(&mut self) -> &mut Capture {
        &mut self.capture
    }

    /// See [`super::Step::before`].
    #[inline]
    pub fn before(&mut self, read: impl FnOnce(&mut [u64])) {
        let context = self.context.number;
        self.registers.before(context, &mut self.capture, read);
    }

    /// See [`super::Step::after`].
    #[inline]
    pub fn after(&mut self, read: impl FnOnce(&mut [u64])) {
        self.registers.after(&mut self.capture, read);
    }

    /// Reports what is different for the CPU that runs the next instruction.
    #[cold]
    fn describe(&mut self, domain: Option<Domain>) {
        let last = std::mem::replace(&mut self.domain, domain);
        let Some(domain) = domain else {
            return;
        };
        if last.map(|last| last.tables) != Some(domain.tables) {
            let event = SystemEvent::Space(domain.tables);
            self.capture.event(event.encode());
            self.pages.activate(domain.tables);
        }
        if last.map(|last| last.privilege) != Some(domain.privilege) {
            let level = domain.privilege.into();
            let event = SystemEvent::Privilege { level };
            self.capture.event(event.encode());
        }
    }

    /// Reports the process and what has changed in its address space.
    #[cold]
    fn report(&mut self) {
        if !self.session.has_processes() {
            // This happens once, for the first instruction.
            let image = self.session.settings.image.clone();
            let event = image.map(|image| SystemEvent::Loaded(image).encode());
            event
                .into_iter()
                .for_each(|event| self.capture.event(event));
            return;
        }
        let (process, space) = (self.context.process, self.context.space);
        if self.place.replace((process, space)) != Some((process, space)) {
            let process = process.into();
            let event = SystemEvent::Process { process, space };
            self.capture.event(event.encode());
        }
        if let Some(layout) = self.spaces.get_mut(&space) {
            let tell = |event: SystemEvent| self.capture.event(event.encode());
            layout.report(&mut self.modules, self.context.program, tell);
        }
    }

    /// Adds something that has happened to a context after its last instruction,
    /// if that is recorded. The end of a recorded call is always recorded. A
    /// context that has not run is different, see [`Self::first_window`].
    /// `is_recording` tells whether the last instruction of this host thread is
    /// recorded.
    pub fn tell(&mut self, event: SystemEvent, is_recording: bool) {
        let is_answer = match &event {
            SystemEvent::Returned(result) => self.calls.remove(&result.context),
            _ => false,
        };
        let number = event.context().unwrap_or(self.context.number);
        let is_recorded = match number == self.context.number {
            true => self.is_recorded,
            false => self.others.get(&number).copied(),
        };
        let first = match is_recorded {
            Some(false) if !is_answer => return,
            Some(_) => None,
            None => match self.first_window(number, is_recording) {
                Some(window) => Some(window),
                None if is_answer => None,
                None => return,
            },
        };
        if let Some(window) = first {
            let is_unopened = matches!(self.encoder, Encoder::Unopened | Encoder::Forked(_));
            if is_unopened {
                self.announce();
            }
            if is_unopened || self.last.map(|last| last.0) != Some(window) {
                let context = match self.is_selected {
                    true => self.context.number,
                    false => number,
                };
                self.connect(window, context);
            }
        }
        match &event {
            SystemEvent::Called(call) => {
                self.calls.insert(call.context);
            }
            // Another thread can get its number.
            SystemEvent::ThreadEnded { context, .. } => {
                self.others.remove(context);
                self.registers.forget(*context);
            }
            _ => {}
        }
        self.capture.event(event.encode());
    }

    /// The window that has what happens to a context before its first
    /// instruction: that of the last instruction of this host thread if that
    /// is recorded, because it was the reason. Otherwise only a window without
    /// ranges has it.
    #[cold]
    fn first_window(&self, number: u64, is_recording: bool) -> Option<u64> {
        let context = Context {
            number,
            ..self.context
        };
        if !self.session.settings.filter.selects(context) {
            return None;
        }
        let last = self.last.filter(|_| is_recording);
        if let Some((window, _)) = last {
            return Some(window);
        }
        match self.session.control.observe() {
            Verdict::Excluded(window) if self.session.settings.plan.ranges.is_empty() => {
                Some(window)
            }
            _ => None,
        }
    }

    fn site(&mut self, here: Here<'_>, fetch: impl FnOnce(&mut [u8; LONGEST]) -> usize) -> u32 {
        let keeps_bytes = self.session.selection.has_bytes;
        let (site, new) = self.sites.find(here, fetch, |bytes| Site {
            address: here.address,
            mode: here.mode,
            flow: flow::classify(here.isa, here.mode, bytes),
            bytes: if keeps_bytes {
                bytes.into()
            } else {
                Vec::new()
            },
        });
        if let Some(new) = new {
            self.capture.site(new);
        }
        site
    }

    /// Finishes the instruction. Without an outcome, it simply retired. Returns
    /// [`Self::is_due`].
    #[inline]
    pub fn end(&mut self, outcome: Option<Outcome>) -> bool {
        let has_retired = outcome.is_none_or(Outcome::has_retired);
        let (control, plan) = (&self.session.control, &self.session.settings.plan);
        if let Action::Record { site, window } = self.action {
            let outcome = match outcome {
                Some(Outcome::Faulted) if self.capture.has_effects() => Some(Outcome::Partial),
                outcome => outcome,
            };
            if let Some(outcome) = outcome {
                self.capture.event(Event::Outcome(outcome));
            }
            self.capture.finish(site);
            match has_retired {
                true => control.retire(plan, window),
                false => control.give_back(plan, window),
            }
            if self.capture.len() >= self.session.settings.chunk_instructions as usize
                || self.capture.weight() >= MAX_WEIGHT
            {
                self.jobs().for_each(|job| self.submit(job));
                if self.session.settings.repeats_checkpoints {
                    self.contents.expire();
                    self.described.clear();
                    self.schedule();
                }
            }
        } else if has_retired {
            self.omit(1);
        }
        self.is_due()
    }

    /// Whether the current instruction is recorded.
    pub fn records(&self) -> bool {
        matches!(self.action, Action::Record { .. })
    }

    /// What can run without [`Self::begin`], starting at `address`.
    pub fn skip(&mut self, address: u64, budget: u64) -> Option<Skip> {
        let (control, plan) = (&self.session.control, &self.session.settings.plan);
        let (points, delay) = (&self.points, control.delay(plan));
        let relevant = || points.relevant.clone();
        let (action, count, stops) = match control.observe() {
            Verdict::Over | Verdict::Inside(_) => return None,
            _ if !self.is_selected => (Action::Ignore, budget, Arc::default()),
            Verdict::Excluded(_) => (Action::Exclude, budget, relevant()?),
            Verdict::Outside if delay == 0 && points.start == Point::Always => return None,
            // Nobody else can begin a window in the meantime.
            Verdict::Outside if self.session.is_alone() => match delay {
                0 => (Action::Wait, budget, Arc::clone(&points.starts)),
                _ => (Action::Wait, budget.min(delay), Arc::default()),
            },
            Verdict::Outside if delay == 0 => (Action::Wait, budget, relevant()?),
            Verdict::Outside => return None,
        };
        if count < SHORTEST_SKIP || stops.contains(address) {
            return None;
        }
        self.is_recorded = Some(false);
        self.action = action;
        self.memory.lose();
        Some(Skip { count, stops })
    }

    /// Accounts for instructions that have retired without being recorded.
    pub fn omit(&mut self, count: u64) {
        self.omitted += count;
        let session = &self.session;
        match self.action {
            Action::Wait => session.control.wait(&session.settings.plan, count),
            Action::Exclude => self.gap += count,
            Action::Ignore | Action::Record { .. } => {}
        }
    }

    /// Hands a job to the encoder thread.
    fn submit(&mut self, job: Job) {
        let encoder = std::mem::replace(&mut self.encoder, Encoder::Failed);
        self.encoder = match self.dispatch(encoder, job) {
            Ok(encoder) => encoder,
            Err(error) => {
                self.session.fail(&error);
                Encoder::Failed
            }
        };
    }

    /// The captured instructions as a chunk, after the contents that it names.
    fn jobs(&mut self) -> impl Iterator<Item = Job> + use<> {
        let contents = self.contents.take();
        let contents = contents.map(|(offset, bytes)| Job::Contents(offset, bytes));
        let epoch = self.session.control.epoch.fetch_add(1, Ordering::AcqRel);
        let chunk = Job::Chunk(std::mem::take(&mut self.capture), epoch);
        contents.into_iter().chain([chunk])
    }

    fn dispatch(&self, encoder: Encoder, job: Job) -> Result<Encoder> {
        let (jobs, thread) = match encoder {
            Encoder::Failed => return Ok(Encoder::Failed),
            Encoder::Busy(jobs, thread) => (jobs, thread),
            encoder => {
                let track = self.open(encoder)?;
                let (sender, receiver) = queue(WAITING);
                let session = Arc::clone(&self.session);
                let thread = without_signals(|| {
                    std::thread::Builder::new()
                        .name("recording".into())
                        .spawn(move || encode(&session, track, receiver))
                });
                (sender, thread?)
            }
        };
        match self.session.control.waiting.measure(|| jobs.send(job)) {
            true => Ok(Encoder::Busy(jobs, thread)),
            // The thread has stopped because of an error.
            false => join(thread).map(Encoder::Idle),
        }
    }

    /// Writes the first page of the lane if there is none.
    fn open(&self, encoder: Encoder) -> Result<Box<Track>> {
        let session = &self.session;
        let name = session.lane_name(self.context);
        let track = match encoder {
            Encoder::Idle(track) => return Ok(track),
            Encoder::Busy(jobs, thread) => {
                drop(jobs);
                return join(thread);
            }
            Encoder::Forked(track) => track.separate(session, &name)?,
            Encoder::Unopened => Track::new(session, &name)?,
            Encoder::Failed => unreachable!("a lane that failed writes nothing"),
        };
        Ok(Box::new(track))
    }

    /// Writes everything that has been captured, without another thread.
    /// Returns the track of the lane if it has one.
    fn settle(&mut self) -> Result<Option<Box<Track>>> {
        let session = Arc::clone(&self.session);
        session.control.waiting.measure(|| self.settle_now())
    }

    fn settle_now(&mut self) -> Result<Option<Box<Track>>> {
        let encoder = std::mem::replace(&mut self.encoder, Encoder::Failed);
        if matches!(encoder, Encoder::Unopened | Encoder::Forked(_)) {
            self.encoder = encoder;
            return Ok(None);
        }
        if matches!(encoder, Encoder::Failed) {
            return Ok(None);
        }
        let mut track = self.open(encoder)?;
        if !self.capture.is_empty() {
            for job in self.jobs() {
                job.write(&self.session, &mut track)?;
            }
        }
        Ok(Some(track))
    }

    /// Makes the process ready for a fork: no other thread runs, and the
    /// file contains everything so far.
    pub fn before_fork(&mut self) {
        match self.settle() {
            Ok(Some(track)) => self.encoder = Encoder::Idle(track),
            Ok(None) => {}
            Err(error) => self.session.fail(&error),
        }
    }

    /// Continues in the child of a fork.
    pub fn forked(&mut self) {
        self.omitted = 0;
        self.is_recorded = None;
        self.others.clear();
        self.calls.clear();
        // A reader does not take over the memory from the other lane.
        self.contents.separate();
        self.schedule();
        let encoder = std::mem::replace(&mut self.encoder, Encoder::Failed);
        self.encoder = match encoder {
            Encoder::Idle(track) => Encoder::Forked(track),
            encoder => encoder,
        };
    }

    /// Ends the lane.
    pub fn finish(mut self, reason: EndReason) {
        let track = self.settle();
        let control = &self.session.control;
        control.omitted.fetch_add(self.omitted, Ordering::AcqRel);
        let result = track.and_then(|track| {
            let Some(track) = track else {
                return Ok(());
            };
            control.omitted.fetch_add(track.refused(), Ordering::AcqRel);
            let detail = match reason {
                EndReason::Unsupported => std::mem::take(&mut self.obstacle),
                EndReason::Failed => lock(&self.session.error).clone().unwrap_or_default(),
                _ => String::new(),
            };
            let instructions = track.finish(&self.session, (reason, &detail), self.omitted)?;
            control
                .instructions
                .fetch_add(instructions, Ordering::AcqRel);
            Ok(())
        });
        if let Err(error) = result {
            self.session.fail(&error);
        }
    }
}

fn encode(session: &Session, mut track: Box<Track>, jobs: Receiver<Job>) -> Result<Box<Track>> {
    for job in jobs {
        job.write(session, &mut track)?;
    }
    Ok(track)
}

fn join(thread: JoinHandle<Result<Box<Track>>>) -> Result<Box<Track>> {
    let failed = |_| Err(FormatError::Io("the encoder has failed".into()));
    thread.join().unwrap_or_else(failed)
}

/// Calls `spawn` so that its new thread blocks all signals. Signals of the
/// host are for the guest, whose threads expect to be interrupted by them.
#[cfg(unix)]
fn without_signals<T>(spawn: impl FnOnce() -> T) -> T {
    // SAFETY: `sigfillset` initializes the first set, and `pthread_sigmask`
    // the second one, before they are read.
    let old = unsafe {
        let mut all: libc::sigset_t = std::mem::zeroed();
        let mut old: libc::sigset_t = std::mem::zeroed();
        libc::sigfillset(&mut all);
        libc::pthread_sigmask(libc::SIG_SETMASK, &all, &mut old);
        old
    };
    let result = spawn();
    // SAFETY: `old` is the mask that `pthread_sigmask` has returned.
    unsafe { libc::pthread_sigmask(libc::SIG_SETMASK, &old, std::ptr::null_mut()) };
    result
}

#[cfg(not(unix))]
fn without_signals<T>(spawn: impl FnOnce() -> T) -> T {
    spawn()
}

/// Number of entries of [`Sites::recent`], a power of two.
const RECENT: usize = 1 << 13;

/// A static instruction that ran recently.
#[derive(Clone, Copy, Default)]
struct Recent {
    address: u64,
    /// Version of the code at which the bytes were read.
    code: Option<u64>,
    site: u32,
    mode: u8,
    /// Number of bytes, plus one so that zero marks an unused entry.
    length: u8,
    bytes: [u8; LONGEST],
}

/// The static instructions of a lane.
#[derive(Default)]
struct Sites {
    numbers: HashMap<Site, u32>,
    recent: Vec<Recent>,
}

impl Sites {
    /// The number of the instruction at `here`, and the instruction if it is
    /// new. `make` describes it from its bytes.
    #[inline]
    fn find(
        &mut self,
        here: Here<'_>,
        fetch: impl FnOnce(&mut [u8; LONGEST]) -> usize,
        make: impl FnOnce(&[u8]) -> Site,
    ) -> (u32, Option<Site>) {
        if self.recent.is_empty() {
            self.recent.resize(RECENT, Recent::default());
        }
        let hash = here.address.wrapping_mul(0x9e37_79b9_7f4a_7c15) >> 32;
        let recent = &mut self.recent[hash as usize % RECENT];
        let is_same =
            recent.length != 0 && (recent.address, recent.mode) == (here.address, here.mode);
        if is_same && here.code.is_some() && recent.code == here.code {
            return (recent.site, None);
        }
        let mut bytes = [0; LONGEST];
        let length = fetch(&mut bytes).min(LONGEST);
        // Bytes after the instruction must not distinguish it.
        bytes[length..].fill(0);
        let marked = length as u8 + 1;
        if is_same && (recent.bytes, recent.length) == (bytes, marked) {
            recent.code = here.code;
            return (recent.site, None);
        }
        let next = self.numbers.len() as u32;
        let site = make(&bytes[..length]);
        let (number, new) = match self.numbers.get(&site) {
            Some(number) => (*number, None),
            None => {
                self.numbers.insert(site.clone(), next);
                (next, Some(site))
            }
        };
        *recent = Recent {
            address: here.address,
            code: here.code,
            site: number,
            mode: here.mode,
            length: marked,
            bytes,
        };
        (number, new)
    }

    /// Versions of the code start again.
    fn forget(&mut self) {
        self.recent.clear();
    }
}
