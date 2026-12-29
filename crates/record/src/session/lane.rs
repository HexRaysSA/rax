//! Records what one host thread runs.

use super::control::Verdict;
use super::plan::Points;
use super::{Here, LONGEST, Session};
use crate::chunk::{Capture, Event, Outcome};
use crate::file::{EndReason, LaneWriter, Profile};
use crate::flow;
use crate::form::Site;
use crate::wire::{FormatError, Result};
use std::collections::HashMap;
use std::sync::Arc;
use std::sync::atomic::Ordering;
use std::sync::mpsc::{Receiver, SyncSender, sync_channel};
use std::thread::JoinHandle;

/// A chunk ends early when its captured values need this many bytes.
const MAX_WEIGHT: usize = 64 << 20;
/// Captures that wait for the encoder. A guest that runs faster than they are
/// encoded has to wait, so that memory stays bounded.
const WAITING: usize = 2;

/// An instruction and the epoch of its chunk.
type Job = (Capture, u64);

enum Encoder {
    /// Nothing has been recorded, so the lane is not in the file. The same
    /// holds for the next state.
    Unopened,
    /// The lane of the process from which this one was forked.
    Forked(Box<LaneWriter>),
    Idle(Box<LaneWriter>),
    /// A thread encodes chunks while the guest goes on.
    Busy(SyncSender<Job>, JoinHandle<Result<Box<LaneWriter>>>),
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

pub(super) struct Lane {
    session: Arc<Session>,
    encoder: Encoder,
    capture: Capture,
    sites: Sites,
    points: Points,
    /// [`Session::image`] for which `points` and `sites` are valid.
    image: u64,
    process: u32,
    context: u32,
    is_selected: bool,
    /// Window and context of the last recorded instruction.
    last: Option<(u64, u32)>,
    /// Instructions of the window that were excluded since then.
    gap: u64,
    omitted: u64,
    action: Action,
}

impl Lane {
    pub fn new(session: Arc<Session>, process: u32, context: u32) -> Self {
        let image = session.image.load(Ordering::Acquire);
        Self {
            points: session.points(),
            is_selected: session.filter.selects(process, context),
            encoder: Encoder::Unopened,
            capture: Capture::default(),
            sites: Sites::default(),
            image,
            process,
            context,
            last: None,
            gap: 0,
            omitted: 0,
            action: Action::Ignore,
            session,
        }
    }

    pub fn session(&self) -> &Session {
        &self.session
    }

    /// `context` of `process` runs next.
    pub fn enter(&mut self, process: u32, context: u32) {
        if (self.process, self.context) != (process, context) {
            self.is_selected = self.session.filter.selects(process, context);
            (self.process, self.context) = (process, context);
        }
        let image = self.session.image.load(Ordering::Acquire);
        if self.image != image {
            self.image = image;
            self.points = self.session.points();
            self.sites.forget();
        }
    }

    /// Prepares for the instruction at `here`. Returns whether the recording
    /// continues. `fetch` reads the instruction and returns its length.
    #[inline]
    pub fn begin(&mut self, here: Here, fetch: impl FnOnce(&mut [u8; LONGEST]) -> usize) -> bool {
        let (control, plan) = (&self.session.control, &self.session.plan);
        let verdict = match self.is_selected {
            true => control.begin(plan, &self.points, here.address),
            false => control.observe(),
        };
        self.action = match verdict {
            Verdict::Over => return false,
            Verdict::Inside(window) => {
                if matches!(self.encoder, Encoder::Unopened | Encoder::Forked(_)) {
                    self.announce();
                }
                self.connect(window);
                let site = self.site(here, fetch);
                Action::Record { site, window }
            }
            _ if !self.is_selected => Action::Ignore,
            Verdict::Outside => Action::Wait,
            Verdict::Excluded(_) => Action::Exclude,
        };
        true
    }

    /// Writes the first page of the lane before its first instruction. If the
    /// process is killed, the file shows that the lane was interrupted.
    #[cold]
    fn announce(&mut self) {
        let encoder = std::mem::replace(&mut self.encoder, Encoder::Failed);
        match self.open(encoder) {
            Ok(writer) => self.encoder = Encoder::Idle(writer),
            Err(error) => self.session.fail(&error),
        }
    }

    /// Reports how the next instruction relates to the last recorded one.
    #[inline]
    fn connect(&mut self, window: u64) {
        let now = Some((window, self.context));
        if self.last == now && self.gap == 0 {
            return;
        }
        if self.last.map(|last| last.0) != Some(window) {
            self.capture.event(Event::Window { number: window });
        } else if self.gap != 0 {
            let instructions = Some(self.gap);
            self.capture.event(Event::Gap { instructions });
        }
        if self.last.map(|last| last.1) != Some(self.context) {
            let context = self.context;
            self.capture.event(Event::Switch { context });
        }
        self.gap = 0;
        self.last = now;
    }

    fn site(&mut self, here: Here, fetch: impl FnOnce(&mut [u8; LONGEST]) -> usize) -> u32 {
        let isa = self.session.architecture.isa;
        let keeps_bytes = self.session.profile != Profile::Coverage;
        let (site, new) = self.sites.find(here, fetch, |bytes| Site {
            address: here.address,
            mode: here.mode,
            flow: flow::classify(isa, here.mode, bytes),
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

    /// Finishes the instruction. Without an outcome, it simply retired.
    #[inline]
    pub fn end(&mut self, outcome: Option<Outcome>) {
        let has_retired = matches!(outcome, None | Some(Outcome::Emulated));
        let (control, plan) = (&self.session.control, &self.session.plan);
        if let Action::Record { site, window } = self.action {
            if let Some(outcome) = outcome {
                self.capture.event(Event::Outcome(outcome));
            }
            self.capture.finish(site);
            match has_retired {
                true => control.retire(plan, window),
                false => control.give_back(plan, window),
            }
            if self.capture.len() >= self.session.chunk_instructions
                || self.capture.weight() >= MAX_WEIGHT
            {
                self.submit();
            }
        } else if has_retired {
            self.omitted += 1;
            match self.action {
                Action::Wait => control.wait(plan),
                Action::Exclude => self.gap += 1,
                _ => {}
            }
        }
    }

    /// Hands the captured instructions to the encoder thread.
    fn submit(&mut self) {
        let job = self.job();
        let encoder = std::mem::replace(&mut self.encoder, Encoder::Failed);
        self.encoder = match self.dispatch(encoder, job) {
            Ok(encoder) => encoder,
            Err(error) => {
                self.session.fail(&error);
                Encoder::Failed
            }
        };
    }

    fn job(&mut self) -> Job {
        let epoch = self.session.control.epoch.fetch_add(1, Ordering::AcqRel);
        (std::mem::take(&mut self.capture), epoch)
    }

    fn dispatch(&self, encoder: Encoder, job: Job) -> Result<Encoder> {
        let (jobs, thread) = match encoder {
            Encoder::Failed => return Ok(Encoder::Failed),
            Encoder::Busy(jobs, thread) => (jobs, thread),
            encoder => {
                let writer = self.open(encoder)?;
                let (sender, receiver) = sync_channel(WAITING);
                let session = Arc::clone(&self.session);
                let thread = without_signals(|| {
                    std::thread::Builder::new()
                        .name("recording".into())
                        .spawn(move || encode(&session, writer, &receiver))
                });
                (sender, thread?)
            }
        };
        match jobs.send(job) {
            Ok(()) => Ok(Encoder::Busy(jobs, thread)),
            // The thread has stopped because of an error.
            Err(_) => join(thread).map(Encoder::Idle),
        }
    }

    /// Writes the first page of the lane if there is none.
    fn open(&self, encoder: Encoder) -> Result<Box<LaneWriter>> {
        let session = &self.session;
        let number = || session.control.lanes.fetch_add(1, Ordering::AcqRel);
        let name = session.lane_name(self.process, self.context);
        let (writer, pages) = match encoder {
            Encoder::Idle(writer) => return Ok(writer),
            Encoder::Busy(jobs, thread) => {
                drop(jobs);
                return join(thread);
            }
            Encoder::Forked(writer) => writer.separate(number(), &name)?,
            Encoder::Unopened => {
                LaneWriter::new(number(), &name, &session.architecture, session.compression)?
            }
            Encoder::Failed => unreachable!("a lane that failed writes nothing"),
        };
        session.output.append(&session.control, &pages)?;
        Ok(Box::new(writer))
    }

    /// Writes everything that has been captured, without another thread.
    /// Returns the writer of the lane if it is in the file.
    fn settle(&mut self) -> Result<Option<Box<LaneWriter>>> {
        let encoder = std::mem::replace(&mut self.encoder, Encoder::Failed);
        if matches!(encoder, Encoder::Unopened | Encoder::Forked(_)) {
            self.encoder = encoder;
            return Ok(None);
        }
        if matches!(encoder, Encoder::Failed) {
            return Ok(None);
        }
        let mut writer = self.open(encoder)?;
        if !self.capture.is_empty() {
            let (capture, epoch) = self.job();
            let pages = writer.write(capture, epoch)?;
            self.session.output.append(&self.session.control, &pages)?;
        }
        Ok(Some(writer))
    }

    /// Makes the process ready for a fork: no other thread runs, and the
    /// file contains everything so far.
    pub fn before_fork(&mut self) {
        match self.settle() {
            Ok(Some(writer)) => self.encoder = Encoder::Idle(writer),
            Ok(None) => {}
            Err(error) => self.session.fail(&error),
        }
    }

    /// Continues in the child of a fork.
    pub fn forked(&mut self) {
        self.omitted = 0;
        let encoder = std::mem::replace(&mut self.encoder, Encoder::Failed);
        self.encoder = match encoder {
            Encoder::Idle(writer) => Encoder::Forked(writer),
            encoder => encoder,
        };
    }

    /// Ends the lane.
    pub fn finish(mut self, reason: EndReason) {
        let control = &self.session.control;
        control.omitted.fetch_add(self.omitted, Ordering::AcqRel);
        let result = self.settle().and_then(|writer| {
            let Some(writer) = writer else {
                return Ok(());
            };
            let instructions = writer.instructions();
            let pages = writer.finish(reason, Some(self.omitted), "")?;
            self.session.output.append(&self.session.control, &pages)?;
            let total = &self.session.control.instructions;
            total.fetch_add(instructions, Ordering::AcqRel);
            Ok(())
        });
        if let Err(error) = result {
            self.session.fail(&error);
        }
    }
}

fn encode(
    session: &Session,
    mut writer: Box<LaneWriter>,
    jobs: &Receiver<Job>,
) -> Result<Box<LaneWriter>> {
    for (capture, epoch) in jobs {
        let pages = writer.write(capture, epoch)?;
        session.output.append(&session.control, &pages)?;
    }
    Ok(writer)
}

fn join(thread: JoinHandle<Result<Box<LaneWriter>>>) -> Result<Box<LaneWriter>> {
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
        here: Here,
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
