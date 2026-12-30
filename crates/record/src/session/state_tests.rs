//! These tests compare registers and memory in a recording with those of the
//! guest, which they play themselves.

use super::tests::{Test, enter_space};
use super::*;
use crate::audit::{Audit, audit, states};
use crate::chunk::Event;
use crate::file::{Capabilities, Profile, Recording};
use std::collections::HashMap;

/// Number of register cells of RISC-V, and of those that are not in a vector
/// register.
const CELLS: usize = 64;
const SCALARS: usize = 31;

pub(super) fn record_state(settings: &mut Settings) {
    settings.profile = Profile::Standard;
    settings.sources = Capabilities::REGISTERS
        .with(Capabilities::VECTORS)
        .with(Capabilities::READS)
        .with(Capabilities::WRITES)
        .with(Capabilities::EXTERNAL_WRITES);
}

pub(super) struct Noise(pub u64);

impl Noise {
    pub fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }

    pub fn below(&mut self, end: u64) -> u64 {
        self.next() % end
    }
}

/// What an instruction has found: the context, its registers, and the memory of
/// its address space.
type Found = (u64, [u64; CELLS], HashMap<u64, u8>);

/// A guest with several threads and address spaces.
struct Guest {
    noise: Noise,
    registers: HashMap<u64, [u64; CELLS]>,
    memory: HashMap<u64, HashMap<u64, u8>>,
    context: u64,
    space: u64,
    /// What each recorded instruction has found.
    found: Vec<Found>,
}

/// Start of the memory that the guest uses. It has two pages.
const BASE: u64 = 0x1_0000 - 0x1000;
const LENGTH: u64 = 0x2000;

impl Guest {
    fn new(seed: u64) -> Self {
        Self {
            noise: Noise(seed),
            registers: HashMap::new(),
            memory: HashMap::new(),
            context: 0,
            space: 0,
            found: Vec::new(),
        }
    }

    fn enter(&mut self, context: u64, space: u64) {
        (self.context, self.space) = (context, space);
        enter_space(space as u32, context, space);
    }

    fn registers(&mut self) -> &mut [u64; CELLS] {
        self.registers.entry(self.context).or_insert([0; CELLS])
    }

    fn write(&mut self, address: u64, bytes: &[u8]) {
        let memory = self.memory.entry(self.space).or_default();
        memory.extend((address..).zip(bytes.iter().copied()));
    }

    fn read(&mut self, address: u64, length: u64) -> Vec<u8> {
        let memory = self.memory.entry(self.space).or_default();
        let addresses = address..address + length;
        let byte = |address| *memory.entry(address).or_insert(0);
        addresses.map(byte).collect()
    }

    /// An address of the memory in front of `length` bytes.
    fn place(&mut self, length: u64) -> u64 {
        BASE + self.noise.below(LENGTH - length)
    }

    fn bytes(&mut self, length: u64) -> Vec<u8> {
        (0..length).map(|_| self.noise.next() as u8).collect()
    }

    /// Runs one instruction. Each address has one kind of instruction.
    fn step(&mut self) {
        let kind = self.noise.below(6);
        let here = Here {
            isa: Isa::Riscv64,
            address: 0x100 + 4 * kind,
            mode: 0,
            code: Some(0),
            domain: None,
        };
        let fetch = |buffer: &mut [u8; LONGEST]| {
            buffer[0] = 0x13;
            4
        };
        let mut step = begin(here, fetch).expect("the recording goes on");
        let mut registers = *self.registers();
        if step.is_recorded() {
            let memory = self.memory.entry(self.space).or_default().clone();
            self.found.push((self.context, registers, memory));
        }
        step.before(|cells| cells.copy_from_slice(&registers[..cells.len()]));
        let mut outcome = None;
        match kind {
            0 => registers[3] = registers[3].wrapping_add(8),
            1 => {
                let size = 1 << self.noise.below(4);
                let address = self.place(size);
                let mut word = [0; 8];
                word[..size as usize].copy_from_slice(&self.read(address, size));
                registers[4] = u64::from_le_bytes(word);
                registers[5] = address;
                step.word(false, address, size as u8, registers[4]);
            }
            2 => {
                let address = self.place(8);
                self.write(address, &registers[4].to_le_bytes());
                step.word(true, address, 8, registers[4]);
            }
            // A vector register is loaded and stored.
            3 => {
                let (source, target) = (self.place(32), self.place(32));
                let bytes = self.read(source, 32);
                step.bytes(false, source, &bytes);
                self.write(target, &bytes);
                step.bytes(true, target, &bytes);
                registers[SCALARS + 1] = u64::from_le_bytes(bytes[..8].try_into().unwrap());
            }
            // A copy, byte by byte. The areas can overlap.
            4 => {
                let length = 1 + self.noise.below(100);
                let (source, target) = (self.place(length), self.place(length));
                let is_down = self.noise.below(2) == 0;
                for index in 0..length {
                    let index = if is_down { length - 1 - index } else { index };
                    let byte = self.read(source + index, 1);
                    step.word(false, source + index, 1, byte[0].into());
                    self.write(target + index, &byte);
                    step.bytes(true, target + index, &byte);
                }
            }
            // This one fails after a store.
            _ => {
                let address = self.place(4);
                let bytes = self.bytes(4);
                self.write(address, &bytes);
                step.bytes(true, address, &bytes);
                outcome = Some(Outcome::Faulted);
            }
        }
        step.after(|cells| cells.copy_from_slice(&registers[..cells.len()]));
        *self.registers() = registers;
        step.end(outcome);
    }

    /// The system does something between two instructions.
    fn interrupt(&mut self, spaces: u64) {
        let space = self.noise.below(spaces);
        let length = 1 + self.noise.below(64);
        let address = self.place(length);
        let bytes = self.bytes(length);
        match self.noise.below(6) {
            0 => {
                let context = self.noise.below(3);
                self.enter(context, context.min(spaces - 1));
            }
            1 => self.registers()[7] = address,
            // It changes any address space.
            2 | 3 => {
                let current = std::mem::replace(&mut self.space, space);
                self.write(address, &bytes);
                self.space = current;
                changed(space, address, length, |buffer| {
                    buffer.copy_from_slice(&bytes);
                    true
                });
            }
            // It does not tell the new contents.
            4 => {
                self.write(address, &bytes);
                changed(self.space, address, length, |_| false);
            }
            // Another thread writes, which has no lane.
            _ => {
                self.write(address, &bytes);
                let space = self.space;
                let write = || changed(space, address, length, |_| unreachable!());
                std::thread::scope(|scope| {
                    scope.spawn(write);
                });
            }
        }
    }
}

/// Compares the recording with the guest, and returns the number of bytes of
/// memory that it knew.
fn compare(bytes: &[u8], guest: &Guest, cells: usize) -> u64 {
    let recording = Recording::open(bytes).unwrap();
    recording.verify(|_| true).unwrap();
    let mut known = 0;
    let mut count = 0;
    states(&recording, &recording.lanes[0], |state| {
        let position = state.position();
        let (context, registers, memory) = &guest.found[position as usize];
        assert_eq!(state.context(), *context);
        let found = state.registers();
        for (cell, value) in (0..).zip(registers) {
            let expected = (usize::from(cell) < cells).then_some(*value);
            assert_eq!(found.get(cell), expected, "cell {cell} at {position}");
        }
        for address in BASE..BASE + LENGTH {
            if let Some(byte) = state.byte(address) {
                known += 1;
                assert_eq!(
                    memory.get(&address),
                    Some(&byte),
                    "{address:x} at {position}"
                );
            }
        }
        count += 1;
    })
    .unwrap();
    assert_eq!(count, guest.found.len());
    known
}

fn check_memory(bytes: &[u8]) -> Audit {
    let recording = Recording::open(bytes).unwrap();
    let audit = audit(&recording).unwrap().unwrap();
    assert_eq!((audit.contradictions, audit.first), (0, None));
    audit
}

#[test]
fn registers_and_memory_are_those_of_the_guest() {
    for (seed, spaces) in [(1, 1), (2, 1), (3, 2), (4, 3)] {
        let test = Test::new("state", |settings| {
            record_state(settings);
            settings.chunk_instructions = 100;
            if seed == 2 {
                settings.with = vec![Feature::Vectors];
            }
        });
        let mut guest = Guest::new(seed);
        guest.enter(0, 0);
        for _ in 0..1000 {
            guest.step();
            if guest.noise.below(8) == 0 {
                guest.interrupt(spaces);
            }
        }
        detach().unwrap().unwrap();
        let bytes = test.read();
        let cells = if seed == 2 { CELLS } else { SCALARS };
        assert!(compare(&bytes, &guest, cells) > 10_000);
        let audit = check_memory(&bytes);
        assert!(audit.loaded > 1000 && audit.known > 0);
    }
}

#[test]
fn nothing_is_known_about_what_is_left_out() {
    // The guest runs instructions that the recording does not have.
    let test = Test::new("state-gaps", |settings| {
        record_state(settings);
        settings.filter.contexts = vec![0, 1];
        settings.plan.ranges = vec!["0x104:0x118".parse().unwrap()];
    });
    let mut guest = Guest::new(5);
    guest.enter(0, 0);
    for _ in 0..1000 {
        guest.step();
        if guest.noise.below(16) == 0 {
            guest.interrupt(2);
        }
    }
    detach().unwrap().unwrap();
    let bytes = test.read();
    assert!(compare(&bytes, &guest, SCALARS) > 1000);
    check_memory(&bytes);
}

fn outcomes(bytes: &[u8]) -> Vec<(u32, Outcome)> {
    let recording = Recording::open(bytes).unwrap();
    let chunk = recording.chunk(&recording.lanes[0], 0).unwrap();
    let events = chunk.events.iter();
    let outcome = |(position, event): &(u32, Event)| match event {
        Event::Outcome(outcome) => Some((*position, *outcome)),
        _ => None,
    };
    events.filter_map(outcome).collect()
}

#[test]
fn a_fault_after_a_change_is_partial() {
    let test = Test::new("state-partial", record_state);
    enter_space(1, 1, 1);
    let run = |change: &dyn Fn(&mut super::Step), register: u64| {
        let here = Here {
            isa: Isa::Riscv64,
            address: 0x100,
            mode: 0,
            code: None,
            domain: None,
        };
        let mut step = begin(here, |_| 4).unwrap();
        step.before(|cells| cells.fill(0));
        change(&mut step);
        step.after(|cells| cells.fill(register));
        step.end(Some(Outcome::Faulted));
    };
    run(&|_| {}, 0);
    run(&|step| step.word(false, 0x1000, 8, 5), 0);
    run(&|step| step.word(true, 0x1000, 8, 5), 0);
    run(&|_| {}, 1);
    detach().unwrap().unwrap();
    let expected = [
        (0, Outcome::Faulted),
        (1, Outcome::Faulted),
        (2, Outcome::Partial),
        (3, Outcome::Partial),
    ];
    assert_eq!(outcomes(&test.read()), expected);
}

#[test]
fn an_unreported_change_is_found() {
    let test = Test::new("state-unreported", record_state);
    enter_space(1, 1, 1);
    for value in [7, 7, 0x0107] {
        let here = Here {
            isa: Isa::Riscv64,
            address: 0x100,
            mode: 0,
            code: None,
            domain: None,
        };
        let mut step = begin(here, |_| 4).unwrap();
        step.before(|cells| cells.fill(0));
        step.word(false, 0x1000, 2, value);
        step.after(|cells| cells.fill(0));
        step.end(None);
    }
    detach().unwrap().unwrap();
    let bytes = test.read();
    let found = audit(&Recording::open(&bytes).unwrap()).unwrap().unwrap();
    assert_eq!((found.loaded, found.known, found.contradictions), (6, 4, 1));
    let first = found.first.unwrap();
    assert_eq!((first.instruction, first.address), (2, 0x1001));
    assert_eq!((first.expected, first.found), (0, 1));
}

/// Contents of files that a program copies would be most of a recording.
#[test]
fn only_the_full_profile_has_long_changes() {
    for (profile, expected) in [(Profile::Standard, [3, 4]), (Profile::Full, [3, 3])] {
        let test = Test::new("state-long", |settings| {
            record_state(settings);
            settings.profile = profile;
        });
        let mut guest = Guest::new(6);
        guest.enter(1, 1);
        guest.step();
        for length in [1 << 16, 1 + (1 << 16)] {
            changed(1, 0x10_0000, length, |buffer| {
                buffer.fill(1);
                true
            });
        }
        guest.step();
        detach().unwrap().unwrap();
        let bytes = test.read();
        let recording = Recording::open(&bytes).unwrap();
        let chunk = recording.chunk(&recording.lanes[0], 0).unwrap();
        let codes = chunk.events.iter().map(|event| event.1.code());
        let codes: Vec<u16> = codes.filter(|code| [3, 4].contains(code)).collect();
        assert_eq!(codes, expected);
    }
}
