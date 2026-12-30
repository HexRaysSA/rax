//! Recordings that have everything that changes registers and memory: two
//! processes with threads, whose memory also changes through the system, in a
//! mapping that they share, and while nobody recorded them.

use crate::arch::Architecture;
use crate::chunk::{Capture, Event};
use crate::file::{Capabilities, Config, EndReason, LaneWriter, Profile, Writer};
use crate::flow::classify;
use crate::form::Site;
use crate::page::Compression;
use crate::system::{Access, Kept, Mapping, SystemEvent};
use crate::testing::Random;
use std::collections::HashMap;

const STACK: u64 = 0x7fc0;
/// So many separate parts of this page are used that an index joins them.
const TABLE: u64 = 0x2_0000;
const SHARED: u64 = 0x3_0000;

struct Program {
    random: Random,
    capture: Capture,
    /// The contents of each address space.
    memory: HashMap<(u64, u64), u8>,
    /// The running process, which has an address space with the same number.
    process: u64,
    /// The registers of each thread.
    threads: HashMap<u64, Vec<u64>>,
    thread: u64,
}

impl Program {
    fn tell(&mut self, event: SystemEvent) {
        self.capture.event(event.encode());
    }

    fn enter(&mut self, process: u64) {
        self.process = process;
        self.tell(SystemEvent::Process {
            process: 100 + process,
            space: process,
        });
    }

    /// Continues a thread, or starts it.
    fn run_thread(&mut self, thread: u64) {
        if !self.threads.is_empty() {
            self.capture.event(Event::Switch { context: thread });
        }
        self.thread = thread;
        if !self.threads.contains_key(&thread) {
            let cells = Architecture::x86_64().cells;
            let registers: Vec<u64> = (0..cells).map(|_| self.random.next() % 9000).collect();
            let cells = registers.iter().copied().enumerate();
            let known = cells.map(|(cell, value)| (cell as u16, value));
            self.capture.event(Event::Registers(known.collect()));
            self.threads.insert(thread, registers);
        }
    }

    fn read(&mut self, address: u64, length: u64) -> Vec<u8> {
        let mut bytes = Vec::new();
        for address in address..address + length {
            let place = (self.process, address);
            let random = &mut self.random;
            bytes.push(
                *self
                    .memory
                    .entry(place)
                    .or_insert_with(|| random.next() as u8),
            );
        }
        bytes
    }

    fn write(&mut self, address: u64, bytes: &[u8]) {
        for (address, byte) in (address..).zip(bytes) {
            self.memory.insert((self.process, address), *byte);
        }
    }

    fn fresh(&mut self, length: u64) -> Vec<u8> {
        (0..length).map(|_| self.random.next() as u8).collect()
    }

    /// Nobody knows any more what the process has there.
    fn scramble(&mut self, address: u64, length: u64) {
        let process = self.process;
        self.memory
            .retain(|place, _| place.0 != process || place.1.wrapping_sub(address) >= length);
    }

    fn place(&mut self) -> u64 {
        match self.random.below(8) {
            0..5 => STACK + self.random.next() % 0x80,
            5 | 6 => TABLE + self.random.next() % 1000 * 4,
            _ => SHARED + self.random.next() % 0x40,
        }
    }

    /// Something between two instructions.
    fn disturb(&mut self) {
        let address = self.place();
        match self.random.below(20) {
            0..5 => {
                let thread = self.random.next() % 3;
                self.run_thread(thread);
            }
            5..9 => {
                let process = 1 + self.random.next() % 2;
                self.enter(process);
            }
            9..13 => {
                let length = 1 + self.random.next() % 60;
                let bytes = self.fresh(length);
                self.write(address, &bytes);
                self.capture.event(Event::Memory { address, bytes });
            }
            13..15 => {
                let length = 1 + self.random.next() % 60;
                self.scramble(address, length);
                self.capture.event(Event::MemoryUnknown { address, length });
            }
            15 => {
                let (address, length) = (SHARED, 0x1000);
                self.scramble(address, length);
                if self.random.below(3) == 0 {
                    self.tell(SystemEvent::Unmapped { address, length });
                } else {
                    let access = Access::READ.with(Access::WRITE);
                    self.tell(SystemEvent::Mapped(Mapping {
                        address,
                        length,
                        access: access.with(Access::SHARED),
                        offset: None,
                        name: String::new(),
                    }));
                }
                self.capture.event(Event::MemoryUnknown { address, length });
            }
            16 => {
                self.scramble(0, u64::MAX);
                self.capture.event(Event::MemoryUnknown {
                    address: 0,
                    length: u64::MAX,
                });
            }
            17 => {
                self.memory.clear();
                self.capture.event(Event::Gap {
                    instructions: Some(7),
                });
            }
            _ => {
                let change = (self.random.below(19) as u16, self.random.next());
                self.threads.get_mut(&self.thread).unwrap()[usize::from(change.0)] = change.1;
                self.capture.event(Event::Registers(vec![change]));
            }
        }
    }

    fn load(&mut self, address: u64, length: u64) {
        let bytes = self.read(address, length);
        self.capture.access(false, address, &bytes);
    }

    fn store(&mut self, address: u64, length: u64) {
        let bytes = self.fresh(length);
        self.write(address, &bytes);
        self.capture.access(true, address, &bytes);
    }

    /// Runs the instruction number `site`, which always does the same.
    fn step(&mut self, site: usize) {
        if self.random.below(12) == 0 {
            self.disturb();
        }
        let address = self.place();
        let size = 1 << (site / 8 % 4);
        match site % 8 {
            0 | 1 => self.load(address, size),
            2 => self.store(address, size),
            // An exchange.
            3 => {
                self.load(address, size);
                self.store(address, size);
            }
            4 if site < 16 => self.store(address, 32),
            4 => self.load(address, 100),
            // More accesses than a form can have.
            5 if site < 16 => (0..10).for_each(|index| {
                self.load(address + 3 * index, 2);
            }),
            5 => {
                self.scramble(address, size);
                self.capture.event(Event::UnknownTransfer {
                    write: true,
                    address,
                    length: size,
                });
            }
            _ => {}
        }
        if site.is_multiple_of(2) {
            let cell = (site % 19) as u16;
            let value = self.random.next() % 9000;
            self.threads.get_mut(&self.thread).unwrap()[usize::from(cell)] = value;
            self.capture.cell(cell, value);
        }
        self.capture.finish(site as u32);
    }
}

const COMPRESSION: Compression = Compression::Balanced;
const SITES: u64 = 32;

/// Starts a recording of a program, and its first lane.
fn start(seed: u64, others: Capabilities) -> (Writer<Vec<u8>>, LaneWriter, Program) {
    let architecture = Architecture::x86_64();
    let config = Config {
        architecture: architecture.clone(),
        profile: Profile::Standard,
        capabilities: Capabilities::INSTRUCTION_BYTES
            .with(Capabilities::REGISTERS)
            .with(Capabilities::FLAGS)
            .with(Capabilities::READS)
            .with(Capabilities::WRITES)
            .with(Capabilities::EXTERNAL_WRITES)
            .with(Capabilities::EXTERNAL_REGISTERS)
            .with(Capabilities::MAPPINGS)
            .with(Capabilities::TRANSITIONS)
            .with(others),
        chunk_instructions: 250,
        properties: Vec::new(),
    };
    let mut writer = Writer::new(Vec::new(), &config, COMPRESSION).unwrap();
    let (lane, pages) = LaneWriter::new(0, "", &architecture, COMPRESSION).unwrap();
    writer.append(&pages).unwrap();
    let mut program = Program {
        random: Random(seed),
        capture: Capture::default(),
        memory: HashMap::new(),
        process: 0,
        threads: HashMap::new(),
        thread: 0,
    };
    for site in 0..SITES {
        let bytes = vec![0x90];
        program.capture.site(Site {
            address: 0x40_0000 + site,
            mode: 64,
            flow: classify(architecture.isa, 64, &bytes),
            bytes,
        });
    }
    program.enter(1);
    program.run_thread(0);
    (writer, lane, program)
}

/// Records eight chunks.
pub fn memory(seed: u64) -> Vec<u8> {
    let (mut writer, mut lane, mut program) = start(seed, Capabilities::default());
    for epoch in 0..8 {
        while program.capture.len() < 250 {
            let site = program.random.below(SITES as usize);
            program.step(site);
        }
        let capture = std::mem::take(&mut program.capture);
        writer.append(&lane.write(capture, epoch).unwrap()).unwrap();
    }
    let end = lane.finish(EndReason::Completed, Some(0), "");
    writer.append(&end.unwrap()).unwrap();
    writer.finish().unwrap().0
}

/// Memory that no instruction uses, although a checkpoint has it. It needs more
/// than one block.
const UNUSED: (u64, u64) = (0xe000, 70_000);
/// Length of memory that a process only reserves.
const RESERVED: u64 = 1 << 33;
/// All addresses that instructions use are in front of this one.
const END: u64 = SHARED + 0x1000;

/// What the file has of the memory apart from the chunks.
struct Stored {
    /// The contents of each lane, by its number. The last lane continues.
    lanes: Vec<Vec<u8>>,
    /// How many bytes of the last lane are in the file.
    written: usize,
}

impl Stored {
    fn new() -> Self {
        Self {
            lanes: vec![Vec::new()],
            written: 0,
        }
    }

    fn keep(&mut self, bytes: &[u8]) -> Kept {
        let lane = self.lanes.len() as u32 - 1;
        let contents = self.lanes.last_mut().unwrap();
        let offset = contents.len() as u64;
        contents.extend(bytes);
        Kept { lane, offset }
    }

    /// Tells what some memory has, or what new memory has.
    fn describe(&mut self, program: &mut Program) {
        let address = program.place();
        let mut length = 1 + program.random.next() % 200;
        let mut replace = |program: &mut Program, length, bytes: &[u8]| {
            program.scramble(address, length);
            let event = Event::MemoryUnknown { address, length };
            program.capture.event(event);
            program.write(address, bytes);
        };
        let kept = match program.random.below(4) {
            // The next instructions need not have found it.
            0 | 1 => {
                let bytes = program.read(address, length);
                Some(self.keep(&bytes))
            }
            // Most of this will never be used.
            2 if address >= TABLE => {
                length = RESERVED;
                replace(program, length, &vec![0; (END - address) as usize]);
                None
            }
            2 => {
                replace(program, length, &vec![0; length as usize]);
                None
            }
            // It is the same as somewhere else at another time.
            _ => {
                let lane = program.random.below(self.lanes.len());
                let contents = &self.lanes[lane];
                length = length.min(contents.len() as u64);
                let offset = program.random.below(contents.len() - length as usize + 1);
                replace(program, length, &contents[offset..][..length as usize]);
                Some(Kept {
                    lane: lane as u32,
                    offset: offset as u64,
                })
            }
        };
        if length != 0 {
            program.tell(SystemEvent::Contents {
                address,
                length,
                kept,
            });
        }
    }
}

/// Records four chunks, and two others in the lane of a child. The memory of
/// other places than those that the instructions use is known as well.
pub fn contents(seed: u64) -> Vec<u8> {
    let (mut writer, mut lane, mut program) = start(seed, Capabilities::CHECKPOINTS);
    let mut stored = Stored::new();
    let bytes: Vec<u8> = (0..UNUSED.1).map(|at| (at / 7 % 251) as u8).collect();
    let kept = stored.keep(&bytes);
    program.tell(SystemEvent::Contents {
        address: UNUSED.0,
        length: UNUSED.1,
        kept: Some(kept),
    });
    for epoch in 0..6 {
        if epoch == 4 {
            let (child, pages) = lane.clone().separate(1, "child").unwrap();
            writer.append(&pages).unwrap();
            let end = lane.finish(EndReason::Completed, Some(0), "");
            writer.append(&end.unwrap()).unwrap();
            lane = child;
            stored.lanes.push(Vec::new());
            stored.written = 0;
            program.enter(1);
        }
        while program.capture.len() < 250 {
            if program.random.below(20) == 0 {
                stored.describe(&mut program);
            }
            let site = program.random.below(SITES as usize);
            program.step(site);
        }
        let contents = stored.lanes.last().unwrap();
        let page = lane.contents(stored.written as u64, &contents[stored.written..]);
        writer.append(&[page.unwrap()]).unwrap();
        stored.written = contents.len();
        let capture = std::mem::take(&mut program.capture);
        writer.append(&lane.write(capture, epoch).unwrap()).unwrap();
    }
    let end = lane.finish(EndReason::Completed, Some(0), "");
    writer.append(&end.unwrap()).unwrap();
    writer.finish().unwrap().0
}
