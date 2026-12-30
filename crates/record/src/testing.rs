//! A small guest for tests. It keeps its own log of what happened, which the
//! tests compare with what a recording says.

use crate::arch::{Architecture, Class};
use crate::chunk::{Capture, Event, Outcome, PageUse, Registers, put_events, put_pages, stream};
use crate::form::{Flow, Site};
use crate::page::{PageBuilder, PageKind};
use crate::wire::put_varint;
use std::collections::HashMap;

/// A chunk that runs each of the first `count` forms once, in their order. It
/// stores no values, so the rules of the forms have to supply them. `pages` are
/// those of the memory that it uses.
pub fn straight_chunk(
    count: usize,
    context: u64,
    registers: &Registers,
    events: &[(u32, Event)],
    pages: &[PageUse],
    barrier: bool,
) -> PageBuilder {
    let mut page = PageBuilder::new(PageKind::Chunk, 0, 0);
    let mut meta = Vec::new();
    let events_count = events.len() as u64;
    // Instructions, first form, epoch, window, contexts, events, barrier.
    for value in [count as u64, 0, 0, 0, 1, events_count, barrier.into()] {
        put_varint(&mut meta, value);
    }
    page.stream(stream::META, meta);
    page.stream(stream::PAGES, put_pages(pages));
    let mut forms = Vec::new();
    put_varint(&mut forms, count as u64);
    forms.resize(forms.len() + count, 0);
    page.stream(stream::FORMS, forms);
    page.stream(stream::EDGES, vec![0; count]);
    let mut state = Vec::new();
    put_varint(&mut state, context);
    registers.encode(&mut state);
    page.stream(stream::STATE, state);
    put_events(&mut page, events);
    page
}

/// A deterministic source of numbers.
#[derive(Clone, Debug)]
pub struct Random(pub u64);

impl Random {
    pub fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mixed = (self.0 ^ self.0 >> 30).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        let mixed = (mixed ^ mixed >> 27).wrapping_mul(0x94d0_49bb_1331_11eb);
        mixed ^ mixed >> 31
    }

    pub fn below(&mut self, limit: usize) -> usize {
        (self.next() % limit as u64) as usize
    }

    pub fn pick<T: Copy>(&mut self, from: &[T]) -> T {
        from[self.below(from.len())]
    }
}

/// What an instruction of the guest does.
#[derive(Clone, Copy, Debug)]
enum Work {
    /// `d = x + y + constant`
    Add {
        d: u16,
        x: u16,
        y: u16,
        constant: u64,
    },
    /// `d` gets a number that nothing explains.
    Noise {
        d: u16,
    },
    /// `d` changes only in some executions.
    Rarely {
        d: u16,
    },
    Load {
        d: u16,
        base: u16,
        offset: u64,
        size: u8,
    },
    Store {
        s: u16,
        base: u16,
        offset: u64,
        size: u8,
    },
    /// Reads or writes more than a form can hold.
    Block {
        base: u16,
        length: usize,
        write: bool,
    },
    /// Reads many words.
    Gather {
        base: u16,
        count: usize,
    },
    Nothing,
}

/// One executed instruction as the guest saw it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Entry {
    pub address: u64,
    pub context: u64,
    pub window: u64,
    /// Every register before the instruction.
    pub before: Vec<u64>,
    /// Direction, address and contents of the accesses.
    pub accesses: Vec<(bool, u64, Vec<u8>)>,
    /// Registers that the instruction wrote, with the new value.
    pub changes: Vec<(u16, u64)>,
    /// Some memory before the instruction.
    pub memory: Vec<(u64, u8)>,
}

pub struct Guest {
    pub architecture: Architecture,
    program: Vec<(Site, Work)>,
    /// Where each instruction may continue.
    followers: Vec<Vec<usize>>,
    announced: Vec<Option<u32>>,
    sites: u32,
    random: Random,
    contexts: HashMap<u64, (Vec<u64>, usize)>,
    pub active: u64,
    window: u64,
    memory: HashMap<u64, u8>,
    recent: Vec<u64>,
    /// How many instructions pass between events, on average.
    pub quiet: usize,
}

impl Guest {
    pub fn new(architecture: Architecture, seed: u64, instructions: usize) -> Self {
        let mut random = Random(seed);
        let classes = architecture.classes();
        let of = |wanted: Class| -> Vec<u16> {
            let cells =
                (0..classes.len() as u16).filter(|cell| classes[usize::from(*cell)] == wanted);
            cells.collect()
        };
        let scalars = of(Class::Scalar);
        let all: Vec<u16> = (0..classes.len() as u16).collect();
        let mut program = Vec::new();
        let mut followers = Vec::new();
        let mut address = 0x40_1000;
        for index in 0..instructions {
            let d = random.pick(&all);
            let base = random.pick(&scalars);
            let offset = random.next() % 64;
            let size = random.pick(&[1, 2, 3, 4, 8, 8]);
            let work = match random.below(16) {
                0..6 => Work::Add {
                    d,
                    x: random.pick(&all),
                    y: random.pick(&scalars),
                    constant: random.next() % 100,
                },
                6..9 => Work::Load {
                    d,
                    base,
                    offset,
                    size,
                },
                9..12 => Work::Store {
                    s: random.pick(&all),
                    base,
                    offset,
                    size,
                },
                12 => Work::Noise { d },
                13 => Work::Rarely { d },
                14 if index % 3 == 0 => Work::Block {
                    base,
                    length: 65 + random.below(200),
                    write: random.next() & 1 == 0,
                },
                14 => Work::Gather {
                    base,
                    count: 2 + random.below(9),
                },
                _ => Work::Nothing,
            };
            let length = 1 + random.below(8);
            let bytes = (0..length).map(|_| random.next() as u8).collect();
            let flow = random.pick(&[Flow::Sequential, Flow::Call, Flow::Return]);
            program.push((
                Site {
                    address,
                    mode: 64,
                    flow,
                    bytes,
                },
                work,
            ));
            address += length as u64;
            followers.push(match random.below(8) {
                0 => (0..4).map(|_| random.below(instructions)).collect(),
                1 => vec![random.below(instructions)],
                _ => vec![(index + 1) % instructions],
            });
        }
        let mut guest = Self {
            architecture,
            announced: vec![None; program.len()],
            program,
            followers,
            sites: 0,
            random,
            contexts: HashMap::new(),
            active: 0,
            window: 0,
            memory: HashMap::new(),
            recent: vec![0x1000],
            quiet: 200,
        };
        let first = guest.fresh_context();
        guest.contexts.insert(0, first);
        guest
    }

    fn fresh_context(&mut self) -> (Vec<u64>, usize) {
        // Small numbers, so that accesses often meet.
        let registers = (0..self.architecture.cells).map(|_| self.random.next() % 5000);
        (registers.collect(), self.random.below(self.program.len()))
    }

    /// Lets the first `count` instructions of the program run from another
    /// place next, so that more forms appear.
    pub fn jump(&mut self) {
        let to = self.random.below(self.program.len());
        self.contexts.get_mut(&self.active).unwrap().1 = to;
    }

    fn read(&mut self, address: u64, length: usize) -> Vec<u8> {
        self.recent.push(address);
        let random = &mut self.random;
        let mut byte = |index: usize| {
            let address = address.wrapping_add(index as u64);
            // The first look at a byte decides what it contains.
            *self
                .memory
                .entry(address)
                .or_insert_with(|| random.next() as u8 & 3)
        };
        (0..length).map(&mut byte).collect()
    }

    fn write(&mut self, address: u64, bytes: &[u8]) {
        self.recent.push(address);
        for (index, byte) in bytes.iter().enumerate() {
            self.memory
                .insert(address.wrapping_add(index as u64), *byte);
        }
    }

    /// Puts the registers of the active context into `capture`, as a recorder
    /// does before the first instruction of a context.
    pub fn introduce(&mut self, capture: &mut Capture) {
        let registers = &self.contexts[&self.active].0;
        let cells = registers.iter().copied().enumerate();
        capture.event(Event::Registers(
            cells.map(|(cell, value)| (cell as u16, value)).collect(),
        ));
    }

    fn disturb(&mut self, capture: &mut Capture) {
        let address = self.random.pick(&self.recent);
        let cells = self.architecture.cells;
        match self.random.below(8) {
            0 | 1 => {
                self.active = self.random.below(3) as u64;
                capture.event(Event::Switch {
                    context: self.active,
                });
                if !self.contexts.contains_key(&self.active) {
                    let context = self.fresh_context();
                    self.contexts.insert(self.active, context);
                    self.introduce(capture);
                }
            }
            2 => {
                let change = (self.random.below(cells) as u16, self.random.next());
                self.contexts.get_mut(&self.active).unwrap().0[usize::from(change.0)] = change.1;
                capture.event(Event::Registers(vec![change]));
            }
            3 => {
                let bytes: Vec<u8> = (0..self.random.below(40)).map(|byte| byte as u8).collect();
                self.write(address, &bytes);
                capture.event(Event::Memory { address, bytes });
            }
            4 => {
                let length = self.random.next() % 9000;
                for index in 0..length {
                    if let Some(byte) = self.memory.get_mut(&address.wrapping_add(index)) {
                        *byte = byte.wrapping_add(1);
                    }
                }
                capture.event(Event::MemoryUnknown { address, length });
            }
            5 => {
                for byte in self.memory.values_mut() {
                    *byte ^= 0x40;
                }
                if self.random.next() & 1 == 0 {
                    self.window += 1;
                    capture.event(Event::Window {
                        number: self.window,
                    });
                } else {
                    capture.event(Event::Gap {
                        instructions: Some(5),
                    });
                }
            }
            6 => capture.event(Event::Other {
                code: 64 + self.random.below(1000) as u16,
                payload: vec![1, 2, 3],
            }),
            _ => capture.event(Event::Outcome(Outcome::Emulated)),
        }
    }

    /// Runs `count` instructions and returns what the guest saw.
    pub fn run(&mut self, count: usize, capture: &mut Capture) -> Vec<Entry> {
        let mut log = Vec::with_capacity(count);
        for _ in 0..count {
            if self.quiet > 0 && self.random.below(self.quiet) == 0 {
                self.disturb(capture);
            }
            log.push(self.step(capture));
            let excess = self.recent.len().saturating_sub(16);
            self.recent.drain(..excess);
        }
        log
    }

    fn step(&mut self, capture: &mut Capture) -> Entry {
        let (before, at) = self.contexts[&self.active].clone();
        let memory = self.recent.iter().rev().take(4).map(|address| {
            let byte = self.memory.get(address).copied();
            (*address, byte.unwrap_or(0))
        });
        let memory = memory.collect();
        let (site, work) = self.program[at].clone();
        let mut accesses = Vec::new();
        let mut changes: Vec<(u16, u64)> = Vec::new();
        let register = |cell: u16| before[usize::from(cell)];
        match work {
            Work::Add { d, x, y, constant } => {
                let sum = register(x).wrapping_add(register(y)).wrapping_add(constant);
                changes.push((d, sum % 100_000));
            }
            Work::Noise { d } => changes.push((d, self.random.next())),
            Work::Rarely { d } => {
                if self.random.below(20) == 0 {
                    changes.push((d, self.random.next() % 9));
                }
            }
            Work::Load {
                d,
                base,
                offset,
                size,
            } => {
                let address = register(base).wrapping_add(offset);
                let bytes = self.read(address, size.into());
                let mut word = [0; 8];
                word[..bytes.len()].copy_from_slice(&bytes);
                changes.push((d, u64::from_le_bytes(word)));
                accesses.push((false, address, bytes));
            }
            Work::Store {
                s,
                base,
                offset,
                size,
            } => {
                let address = register(base).wrapping_add(offset);
                let bytes = register(s).to_le_bytes()[..usize::from(size)].to_vec();
                self.write(address, &bytes);
                accesses.push((true, address, bytes));
            }
            Work::Block {
                base,
                length,
                write,
            } => {
                let address = register(base);
                let bytes = match write {
                    true => (0..length).map(|index| index as u8).collect(),
                    false => self.read(address, length),
                };
                if write {
                    self.write(address, &bytes);
                }
                accesses.push((write, address, bytes));
            }
            Work::Gather { base, count } => {
                for index in 0..count {
                    let address = register(base).wrapping_add(24 * index as u64);
                    accesses.push((false, address, self.read(address, 4)));
                }
            }
            Work::Nothing => {}
        }
        let number = *self.announced[at].get_or_insert_with(|| {
            capture.site(site.clone());
            self.sites += 1;
            self.sites - 1
        });
        for (write, address, bytes) in &accesses {
            capture.access(*write, *address, bytes);
        }
        for (cell, value) in &changes {
            capture.cell(*cell, *value);
        }
        capture.finish(number);
        let next = self.random.next() as usize;
        let context = self.contexts.get_mut(&self.active).unwrap();
        for (cell, value) in &changes {
            context.0[usize::from(*cell)] = *value;
        }
        let followers = &self.followers[at];
        context.1 = followers[next % followers.len()];
        Entry {
            address: site.address,
            context: self.active,
            window: self.window,
            before,
            accesses,
            changes,
            memory,
        }
    }
}
