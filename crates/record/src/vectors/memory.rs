//! A recording that has everything that changes registers and memory: two
//! processes with threads, whose memory also changes through the system, in a
//! mapping that they share, and while nobody recorded them.

use crate::arch::Architecture;
use crate::chunk::{Capture, Event};
use crate::file::{Capabilities, Config, EndReason, LaneWriter, Profile, Writer};
use crate::flow::classify;
use crate::form::Site;
use crate::page::Compression;
use crate::system::{Access, Mapping, SystemEvent};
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

/// Records eight chunks.
pub fn memory(seed: u64) -> Vec<u8> {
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
            .with(Capabilities::TRANSITIONS),
        chunk_instructions: 250,
        properties: Vec::new(),
    };
    let compression = Compression::Balanced;
    let mut writer = Writer::new(Vec::new(), &config, compression).unwrap();
    let (mut lane, pages) = LaneWriter::new(0, "", &architecture, compression).unwrap();
    writer.append(&pages).unwrap();
    let mut program = Program {
        random: Random(seed),
        capture: Capture::default(),
        memory: HashMap::new(),
        process: 0,
        threads: HashMap::new(),
        thread: 0,
    };
    let sites = 32;
    for site in 0..sites {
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
    for epoch in 0..8 {
        while program.capture.len() < 250 {
            let site = program.random.below(sites as usize);
            program.step(site);
        }
        let capture = std::mem::take(&mut program.capture);
        writer.append(&lane.write(capture, epoch).unwrap()).unwrap();
    }
    let end = lane.finish(EndReason::Completed, Some(0), "");
    writer.append(&end.unwrap()).unwrap();
    writer.finish().unwrap().0
}
